//! Generate text bytes with a native CRA checkpoint and its saved tokenizer.
use cra_general::lm::generation::{GenerationSampling, generate_with_sampling};
use std::env;
use std::io::{self, Write};
use std::process::ExitCode;

fn run() -> Result<(), String> {
    const USAGE: &str = "usage: generate-text CHECKPOINT PROMPT MAX_NEW_TOKENS [--device cpu|cuda:N] [--low-memory] [--cached [--streaming-prefill]] [--sample [--temperature T] [--top-k K] [--seed N]] [--cuda-budget BYTES] [--trusted-pair-select-ptx PATH | --trusted-pair-select-partitioned-ptx PATH]";
    let mut args = env::args().skip(1);
    let checkpoint = args.next().ok_or(USAGE)?;
    if checkpoint == "--help" || checkpoint == "-h" {
        println!("{USAGE}");
        return Ok(());
    }
    let prompt = args.next().ok_or(USAGE)?;
    let count: usize = args
        .next()
        .ok_or(USAGE)?
        .parse()
        .map_err(|_| "invalid MAX_NEW_TOKENS")?;
    let mut device = "cpu".to_owned();
    let mut budget = 1usize << 30;
    let mut low_memory = false;
    let mut cached = false;
    let mut streaming_prefill = false;
    let mut trusted_pair_ptx = None;
    let mut partitioned_pair_ptx = None;
    let mut sample = false;
    let mut temperature: Option<f64> = None;
    let mut top_k: Option<usize> = None;
    let mut sample_seed: Option<u64> = None;
    while let Some(option) = args.next() {
        match option.as_str() {
            "--low-memory" => low_memory = true,
            "--cached" => cached = true,
            "--streaming-prefill" => streaming_prefill = true,
            "--sample" => sample = true,
            "--temperature" => {
                temperature = Some(
                    args.next()
                        .ok_or("--temperature requires a value")?
                        .parse()
                        .map_err(|_| "invalid --temperature")?,
                )
            }
            "--top-k" => {
                top_k = Some(
                    args.next()
                        .ok_or("--top-k requires a value")?
                        .parse()
                        .map_err(|_| "invalid --top-k")?,
                )
            }
            "--seed" => {
                sample_seed = Some(
                    args.next()
                        .ok_or("--seed requires a value")?
                        .parse()
                        .map_err(|_| "invalid --seed")?,
                )
            }
            "--device" => device = args.next().ok_or("--device requires cpu or cuda:N")?,
            "--cuda-budget" => {
                budget = args
                    .next()
                    .ok_or("--cuda-budget requires bytes")?
                    .parse()
                    .map_err(|_| "invalid --cuda-budget")?
            }
            "--trusted-pair-select-ptx" => {
                trusted_pair_ptx = Some(
                    args.next()
                        .ok_or("--trusted-pair-select-ptx requires a path")?,
                );
            }
            "--trusted-pair-select-partitioned-ptx" => {
                partitioned_pair_ptx = Some(
                    args.next()
                        .ok_or("--trusted-pair-select-partitioned-ptx requires a path")?,
                );
            }
            _ => return Err(format!("unknown argument {option}")),
        }
    }
    if trusted_pair_ptx.is_some() && partitioned_pair_ptx.is_some() {
        return Err("pair selector PTX flags are mutually exclusive".into());
    }
    if trusted_pair_ptx.is_some() && (!low_memory || !device.starts_with("cuda:")) {
        return Err("--trusted-pair-select-ptx requires --device cuda:N and --low-memory".into());
    }
    if partitioned_pair_ptx.is_some() && (!low_memory || !device.starts_with("cuda:")) {
        return Err(
            "--trusted-pair-select-partitioned-ptx requires --device cuda:N and --low-memory"
                .into(),
        );
    }
    if cached && device != "cpu" {
        return Err("--cached requires --device cpu".into());
    }
    if streaming_prefill && !cached {
        return Err("--streaming-prefill requires --cached and --device cpu".into());
    }
    if !sample && (temperature.is_some() || top_k.is_some() || sample_seed.is_some()) {
        return Err("--temperature, --top-k and --seed require --sample".into());
    }
    let sampling = if sample {
        let temperature = temperature.unwrap_or(1.0);
        if !temperature.is_finite() || temperature <= 0.0 || top_k == Some(0) {
            return Err(
                "sampling requires a positive finite --temperature and positive --top-k".into(),
            );
        }
        GenerationSampling::Sample {
            temperature,
            top_k,
            seed: sample_seed.unwrap_or(0),
        }
    } else {
        GenerationSampling::Greedy
    };
    let (model, tokenizer) =
        cra_general::inference_checkpoint::load_any(checkpoint).map_err(|e| e.to_string())?;
    if model.config().vocab_size != tokenizer.vocab_size() {
        return Err("checkpoint model and tokenizer vocabularies do not match".into());
    }
    let ids = tokenizer.encode(&prompt);
    let result = if device == "cpu" {
        if streaming_prefill {
            cra_general::lm::cache_generation::generate_cached_streaming_prefill_with_sampling(
                &model, &ids, count, None, sampling,
            )
            .map_err(|e| e.to_string())?
        } else if cached {
            cra_general::lm::cache_generation::generate_cached_with_sampling(
                &model, &ids, count, None, sampling,
            )
            .map_err(|e| e.to_string())?
        } else {
            generate_with_sampling(&model, &ids, count, None, low_memory, sampling)
                .map_err(|e| e.to_string())?
        }
    } else if let Some(ordinal) = device.strip_prefix("cuda:") {
        let ordinal: i32 = ordinal.parse().map_err(|_| "invalid CUDA device ordinal")?;
        #[cfg(all(feature = "cuda", unix))]
        {
            let cuda = if let Some(path) = partitioned_pair_ptx.as_deref() {
                let bytes =
                    std::fs::read(path).map_err(|e| format!("cannot read pair PTX: {e}"))?;
                let ptx = std::ffi::CString::new(bytes)
                    .map_err(|_| "pair PTX contains an embedded NUL byte")?;
                // This flag asserts the experimental PTX came from the
                // repository kernel with its documented strict FP64 ABI.
                let trusted =
                    unsafe { cra_general::gpu::TrustedGeneralPairPartitionedPtx::new(ptx) };
                cra_general::gpu::CudaBackend::open_with_experimental_pair_select_ptx(
                    ordinal, budget, &trusted,
                )
                .map_err(|e| e.to_string())?
            } else if let Some(path) = trusted_pair_ptx.as_deref() {
                let bytes =
                    std::fs::read(path).map_err(|e| format!("cannot read pair PTX: {e}"))?;
                let ptx = std::ffi::CString::new(bytes)
                    .map_err(|_| "pair PTX contains an embedded NUL byte")?;
                // This explicit flag asserts that the user compiled the repository
                // kernel with its documented ABI and strict floating-point flags.
                let trusted = unsafe { cra_general::gpu::TrustedGeneralPairPtx::new(ptx) };
                cra_general::gpu::CudaBackend::open_with_pair_select_ptx(ordinal, budget, &trusted)
                    .map_err(|e| e.to_string())?
            } else {
                cra_general::gpu::CudaBackend::open(ordinal, budget).map_err(|e| e.to_string())?
            };
            cra_general::lm::generation::generate_cuda_with_sampling(
                &model, &ids, count, None, &cuda, low_memory, sampling,
            )
            .map_err(|e| e.to_string())?
        }
        #[cfg(not(all(feature = "cuda", unix)))]
        {
            let _ = (ordinal, budget, trusted_pair_ptx, partitioned_pair_ptx);
            return Err("CUDA requires the cuda feature on a supported Unix host".into());
        }
    } else {
        return Err("--device must be cpu or cuda:N".into());
    };
    let bytes = tokenizer
        .decode_bytes(&result)
        .map_err(|error| error.to_string())?;
    io::stdout()
        .lock()
        .write_all(&bytes)
        .map_err(|e| e.to_string())?;
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}
