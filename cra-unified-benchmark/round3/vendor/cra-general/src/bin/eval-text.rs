//! Evaluate a saved native CRA LM on separate text/JSONL documents.
use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use cra_general::data::{BatchConfig, DocumentFormat, LmBatchStream};
use cra_general::lm::{GeneralCraLm, TokenBatch};

enum Device {
    Cpu,
    #[cfg(all(feature = "cuda", unix))]
    Cuda(cra_general::gpu::CudaBackend),
}

impl Device {
    fn open(
        spec: &str,
        budget: usize,
        trusted_pair_ptx: Option<&str>,
        partitioned_pair_ptx: Option<&str>,
    ) -> Result<Self, String> {
        if spec == "cpu" {
            return Ok(Self::Cpu);
        }
        let ordinal: i32 = spec
            .strip_prefix("cuda:")
            .ok_or("--device must be cpu or cuda:N")?
            .parse()
            .map_err(|_| "invalid CUDA device ordinal")?;
        #[cfg(all(feature = "cuda", unix))]
        {
            let cuda = if let Some(path) = partitioned_pair_ptx {
                let bytes =
                    std::fs::read(path).map_err(|e| format!("cannot read pair PTX: {e}"))?;
                let ptx = std::ffi::CString::new(bytes)
                    .map_err(|_| "pair PTX contains an embedded NUL byte")?;
                // The flag asserts trusted output from the experimental
                // repository kernel with its documented strict FP64 ABI.
                let trusted =
                    unsafe { cra_general::gpu::TrustedGeneralPairPartitionedPtx::new(ptx) };
                cra_general::gpu::CudaBackend::open_with_experimental_pair_select_ptx(
                    ordinal, budget, &trusted,
                )
            } else if let Some(path) = trusted_pair_ptx {
                let bytes =
                    std::fs::read(path).map_err(|e| format!("cannot read pair PTX: {e}"))?;
                let ptx = std::ffi::CString::new(bytes)
                    .map_err(|_| "pair PTX contains an embedded NUL byte")?;
                // The flag asserts compilation from the repository kernel using
                // its documented ABI and strict floating-point flags.
                let trusted = unsafe { cra_general::gpu::TrustedGeneralPairPtx::new(ptx) };
                cra_general::gpu::CudaBackend::open_with_pair_select_ptx(ordinal, budget, &trusted)
            } else {
                cra_general::gpu::CudaBackend::open(ordinal, budget)
            };
            Ok(Self::Cuda(cuda.map_err(|error| error.to_string())?))
        }
        #[cfg(not(all(feature = "cuda", unix)))]
        {
            let _ = (ordinal, budget, trusted_pair_ptx, partitioned_pair_ptx);
            Err("CUDA requires the cuda feature on a supported Unix host".into())
        }
    }

    fn evaluate(
        &self,
        model: &GeneralCraLm,
        batch: &TokenBatch,
        low_memory: bool,
    ) -> cra_general::Result<(f64, usize)> {
        match (self, low_memory) {
            (Self::Cpu, low_memory_pairs) => model.next_token_loss_chunked(batch, low_memory_pairs),
            #[cfg(all(feature = "cuda", unix))]
            (Self::Cuda(cuda), low_memory_pairs) => {
                model.next_token_loss_cuda_chunked(batch, cuda, low_memory_pairs)
            }
        }
    }
}

fn run() -> Result<(), String> {
    const USAGE: &str = "usage: eval-text CHECKPOINT --data PATH [--data PATH ...] [--data-format auto|text|jsonl] [--text-key KEY] [--batch N] [--seq-len N] [--max-batches N] [--device cpu|cuda:N] [--cuda-budget BYTES] [--low-memory] [--trusted-pair-select-ptx PATH | --trusted-pair-select-partitioned-ptx PATH]";
    let mut args = env::args().skip(1);
    let checkpoint = args.next().ok_or(USAGE)?;
    if checkpoint == "--help" || checkpoint == "-h" {
        println!("{USAGE}");
        return Ok(());
    }
    let mut data = Vec::<PathBuf>::new();
    let mut batch = 1usize;
    let mut seq_len = None;
    let mut max_batches = None;
    let mut device = "cpu".to_owned();
    let mut budget = 1usize << 30;
    let mut low_memory = false;
    let mut trusted_pair_ptx = None;
    let mut partitioned_pair_ptx = None;
    let mut data_format = DocumentFormat::Auto;
    let mut text_key = "text".to_owned();
    while let Some(key) = args.next() {
        if key == "--low-memory" {
            low_memory = true;
            continue;
        }
        let value = args
            .next()
            .ok_or_else(|| format!("{key} requires a value"))?;
        match key.as_str() {
            "--data" => data.push(PathBuf::from(value)),
            "--data-format" => {
                data_format = match value.as_str() {
                    "auto" => DocumentFormat::Auto,
                    "text" => DocumentFormat::Text,
                    "jsonl" => DocumentFormat::Jsonl,
                    _ => return Err("--data-format must be auto, text, or jsonl".into()),
                };
            }
            "--text-key" => text_key = value,
            "--batch" => batch = value.parse().map_err(|_| "invalid --batch")?,
            "--seq-len" => seq_len = Some(value.parse().map_err(|_| "invalid --seq-len")?),
            "--max-batches" => {
                max_batches = Some(value.parse().map_err(|_| "invalid --max-batches")?)
            }
            "--device" => device = value,
            "--cuda-budget" => budget = value.parse().map_err(|_| "invalid --cuda-budget")?,
            "--trusted-pair-select-ptx" => trusted_pair_ptx = Some(value),
            "--trusted-pair-select-partitioned-ptx" => partitioned_pair_ptx = Some(value),
            _ => return Err(format!("unknown argument {key}")),
        }
    }
    if data.is_empty() || batch == 0 || max_batches == Some(0usize) {
        return Err("--data is required; --batch and --max-batches must be positive".into());
    }
    if text_key.is_empty() {
        return Err("--text-key must not be empty".into());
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
    let (model, tokenizer) = cra_general::inference_checkpoint::load_any(checkpoint)
        .map_err(|error| error.to_string())?;
    if model.config().vocab_size != tokenizer.vocab_size() {
        return Err("checkpoint model and tokenizer vocabularies do not match".into());
    }
    let seq_len: usize = seq_len.unwrap_or(model.config().max_tokens);
    if seq_len < 2 || seq_len > model.config().max_tokens {
        return Err("--seq-len must be between 2 and the model's max_tokens".into());
    }
    let mut options = BatchConfig::new(batch, seq_len).map_err(|error| error.to_string())?;
    options.file_format = data_format;
    options.text_key = text_key;
    let stream = LmBatchStream::from_paths_with_tokenizer(data, options, tokenizer)
        .map_err(|error| error.to_string())?;
    let device = Device::open(
        &device,
        budget,
        trusted_pair_ptx.as_deref(),
        partitioned_pair_ptx.as_deref(),
    )?;
    let mut total_nll = 0.0f64;
    let mut total_tokens = 0usize;
    let mut batches = 0usize;
    for batch in stream.take(max_batches.unwrap_or(usize::MAX)) {
        let batch = batch.map_err(|error| error.to_string())?;
        let (mean_nll, count) = device
            .evaluate(&model, &batch, low_memory)
            .map_err(|error| error.to_string())?;
        total_nll += mean_nll * count as f64;
        total_tokens = total_tokens
            .checked_add(count)
            .ok_or("evaluation token count overflow")?;
        batches += 1;
    }
    if total_tokens == 0 {
        return Err("evaluation data contains no supervised next-token pairs".into());
    }
    let mean = total_nll / total_tokens as f64;
    if !mean.is_finite() {
        return Err("evaluation loss is not finite".into());
    }
    println!(
        "batches {batches} supervised {total_tokens} mean_nll {mean:.12} perplexity {:.12}",
        mean.exp()
    );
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
