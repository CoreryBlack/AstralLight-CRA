//! Train the native general CRA LM on line-oriented UTF-8 documents.
use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use cra_general::data::{
    BatchConfig, BatchShuffleConfig, BpeSampleStrategy, BytePairTokenizer,
    DEFAULT_BPE_SAMPLE_BYTES, DocumentFormat, TextTokenizer, TrainingBatchStream,
};
use cra_general::lm::GeneralCraLm;
use cra_general::run_checkpoint::{self, CosineSchedule, PairSelectorMode};
use cra_general::train::{TrainConfig, Trainer};
use cra_general::{LmConfig, MAX_LM_ROUNDS, init_lm_with_layers};

#[path = "train_text/device.rs"]
mod device;

struct Options {
    data: Vec<PathBuf>,
    checkpoint: Option<PathBuf>,
    resume: Option<PathBuf>,
    steps: usize,
    batch: usize,
    batch_explicit: bool,
    seq_len: usize,
    seq_len_explicit: bool,
    width: usize,
    width_explicit: bool,
    slots: usize,
    slots_explicit: bool,
    pairs: usize,
    pairs_explicit: bool,
    layers: Option<usize>,
    rounds: Option<usize>,
    accumulation: usize,
    accumulation_explicit: bool,
    checkpoint_every: usize,
    seed: u64,
    seed_explicit: bool,
    shuffle_buffer_batches: Option<usize>,
    lr: Option<f64>,
    lr_schedule: Option<String>,
    schedule_steps: Option<u64>,
    warmup_steps: Option<u64>,
    min_lr: Option<f64>,
    device: String,
    trusted_adamw_ptx: Option<PathBuf>,
    trusted_pair_select_ptx: Option<PathBuf>,
    trusted_partitioned_pair_select_ptx: Option<PathBuf>,
    cuda_budget: usize,
    low_memory: bool,
    low_memory_explicit: bool,
    tokenizer: Option<String>,
    tokenizer_vocab_size: Option<usize>,
    tokenizer_sample_bytes: usize,
    tokenizer_sample_strategy: Option<BpeSampleStrategy>,
    data_format: Option<DocumentFormat>,
    text_key: Option<String>,
}

fn options() -> Result<Options, String> {
    let mut data = Vec::new();
    let mut checkpoint = None;
    let mut resume = None;
    let (
        mut steps,
        mut batch,
        mut seq_len,
        mut width,
        mut slots,
        mut pairs,
        mut accumulation,
        mut checkpoint_every,
    ) = (10, 1, 8, 8, 1, 2, 1, 0);
    let mut seed = 0;
    let (mut batch_explicit, mut seq_len_explicit, mut accumulation_explicit) =
        (false, false, false);
    let (mut width_explicit, mut slots_explicit, mut pairs_explicit) = (false, false, false);
    let mut layers = None;
    let mut rounds = None;
    let mut seed_explicit = false;
    let mut shuffle_buffer_batches = None;
    let mut lr = None;
    let mut lr_schedule = None;
    let mut schedule_steps = None;
    let mut warmup_steps = None;
    let mut min_lr = None;
    let mut device = "cpu".to_owned();
    let mut trusted_adamw_ptx = None;
    let mut trusted_pair_select_ptx = None;
    let mut trusted_partitioned_pair_select_ptx = None;
    let mut cuda_budget = 1usize << 30;
    let mut low_memory = false;
    let mut low_memory_explicit = false;
    let mut tokenizer = None;
    let mut tokenizer_vocab_size = None;
    let mut tokenizer_sample_bytes = DEFAULT_BPE_SAMPLE_BYTES;
    let mut tokenizer_sample_strategy = None;
    let mut data_format = None;
    let mut text_key = None;
    let mut args = env::args().skip(1);
    while let Some(key) = args.next() {
        if key == "--help" || key == "-h" {
            println!(
                "usage: train-text --data PATH [--data PATH ...] [--data-format auto|text|jsonl] [--text-key KEY] [--tokenizer byte|bpe] [--tokenizer-vocab-size N] [--tokenizer-sample-bytes N] [--tokenizer-sample-strategy prefix|reservoir] [--steps N] [--batch N] [--seq-len N] [--width N] [--slots N] [--pairs N] [--layers N] [--rounds N] [--accumulation N] [--lr F] [--lr-schedule constant|cosine --schedule-steps N --warmup-steps N --min-lr F] [--seed N] [--shuffle-buffer BATCHES] [--device cpu|cuda:N] [--cuda-budget BYTES] [--trusted-adamw-ptx PATH] [--trusted-pair-select-ptx PATH] [--trusted-pair-select-partitioned-ptx PATH] [--low-memory|--no-low-memory] [--checkpoint PATH] [--checkpoint-every N] [--resume PATH]\nNew runs use the dynamic core. Explicit --slots or --pairs selects the fixed layout. --layers controls untied core layers, --rounds controls shared-parameter refinement passes (defaults to 1, max 16). Both are inherited from the checkpoint on resume and explicit values must match it. --shuffle-buffer opts into a seeded local shuffle over a bounded batch buffer, not a full-corpus permutation; its PRNG, epoch, pending batches and source cursor are checkpointed. BPE sampling defaults to the historical prefix; reservoir samples bounded prefixes from documents across all sources. The sampling strategy applies only when fitting a new BPE tokenizer; resume always reuses the checkpoint tokenizer. CUDA is hybrid. --trusted-adamw-ptx opts into GPU FP32 AdamW. --trusted-pair-select-ptx opts into the FP64 CUDA pair selector; --trusted-pair-select-partitioned-ptx separately opts into the experimental partitioned selector. Each requires --device cuda:N and --low-memory, is mutually exclusive with the other selector flag, asserts PTX compilation from the corresponding repository kernel with its documented ABI and strict math flags, and must be provided again when resuming."
            );
            std::process::exit(0);
        }
        if key == "--low-memory" || key == "--no-low-memory" {
            let requested = key == "--low-memory";
            if low_memory_explicit && low_memory != requested {
                return Err("--low-memory and --no-low-memory conflict".into());
            }
            low_memory = requested;
            low_memory_explicit = true;
            continue;
        }
        let value = args
            .next()
            .ok_or_else(|| format!("{key} requires a value"))?;
        match key.as_str() {
            "--data" => data.push(PathBuf::from(value)),
            "--data-format" => {
                data_format = Some(match value.as_str() {
                    "auto" => DocumentFormat::Auto,
                    "text" => DocumentFormat::Text,
                    "jsonl" => DocumentFormat::Jsonl,
                    _ => return Err("--data-format must be auto, text, or jsonl".into()),
                });
            }
            "--text-key" => text_key = Some(value),
            "--checkpoint" => checkpoint = Some(PathBuf::from(value)),
            "--resume" => resume = Some(PathBuf::from(value)),
            "--steps" => steps = value.parse().map_err(|_| "invalid --steps")?,
            "--batch" => {
                batch = value.parse().map_err(|_| "invalid --batch")?;
                batch_explicit = true;
            }
            "--seq-len" => {
                seq_len = value.parse().map_err(|_| "invalid --seq-len")?;
                seq_len_explicit = true;
            }
            "--width" => {
                width = value.parse().map_err(|_| "invalid --width")?;
                width_explicit = true;
            }
            "--slots" => {
                slots = value.parse().map_err(|_| "invalid --slots")?;
                slots_explicit = true;
            }
            "--pairs" => {
                pairs = value.parse().map_err(|_| "invalid --pairs")?;
                pairs_explicit = true;
            }
            "--layers" => layers = Some(value.parse().map_err(|_| "invalid --layers")?),
            "--rounds" => rounds = Some(value.parse().map_err(|_| "invalid --rounds")?),
            "--accumulation" => {
                accumulation = value.parse().map_err(|_| "invalid --accumulation")?;
                accumulation_explicit = true;
            }
            "--checkpoint-every" => {
                checkpoint_every = value.parse().map_err(|_| "invalid --checkpoint-every")?
            }
            "--seed" => {
                seed = value.parse().map_err(|_| "invalid --seed")?;
                seed_explicit = true;
            }
            "--shuffle-buffer" => {
                shuffle_buffer_batches =
                    Some(value.parse().map_err(|_| "invalid --shuffle-buffer")?)
            }
            "--lr" => lr = Some(value.parse().map_err(|_| "invalid --lr")?),
            "--lr-schedule" => lr_schedule = Some(value),
            "--schedule-steps" => {
                schedule_steps = Some(value.parse().map_err(|_| "invalid --schedule-steps")?)
            }
            "--warmup-steps" => {
                warmup_steps = Some(value.parse().map_err(|_| "invalid --warmup-steps")?)
            }
            "--min-lr" => min_lr = Some(value.parse().map_err(|_| "invalid --min-lr")?),
            "--device" => device = value,
            "--trusted-adamw-ptx" => trusted_adamw_ptx = Some(PathBuf::from(value)),
            "--trusted-pair-select-ptx" => trusted_pair_select_ptx = Some(PathBuf::from(value)),
            "--trusted-pair-select-partitioned-ptx" => {
                trusted_partitioned_pair_select_ptx = Some(PathBuf::from(value))
            }
            "--cuda-budget" => cuda_budget = value.parse().map_err(|_| "invalid --cuda-budget")?,
            "--tokenizer" => tokenizer = Some(value),
            "--tokenizer-vocab-size" => {
                tokenizer_vocab_size = Some(
                    value
                        .parse()
                        .map_err(|_| "invalid --tokenizer-vocab-size")?,
                )
            }
            "--tokenizer-sample-bytes" => {
                tokenizer_sample_bytes = value
                    .parse()
                    .map_err(|_| "invalid --tokenizer-sample-bytes")?
            }
            "--tokenizer-sample-strategy" => {
                tokenizer_sample_strategy = Some(match value.as_str() {
                    "prefix" => BpeSampleStrategy::Prefix,
                    "reservoir" => BpeSampleStrategy::Reservoir,
                    _ => {
                        return Err(
                            "--tokenizer-sample-strategy must be prefix or reservoir".to_owned()
                        );
                    }
                });
            }
            _ => return Err(format!("unknown argument {key}")),
        }
    }
    if tokenizer
        .as_deref()
        .is_some_and(|value| value != "byte" && value != "bpe")
    {
        return Err("--tokenizer must be byte or bpe".into());
    }
    if tokenizer_vocab_size.is_some() && tokenizer.as_deref() != Some("bpe") {
        return Err("--tokenizer-vocab-size requires --tokenizer bpe".into());
    }
    if tokenizer_sample_strategy.is_some() && tokenizer.as_deref() != Some("bpe") {
        return Err("--tokenizer-sample-strategy requires --tokenizer bpe".into());
    }
    if tokenizer_sample_strategy.is_some() && resume.is_some() {
        return Err(
            "--tokenizer-sample-strategy only applies when fitting a new BPE tokenizer; resume reuses the checkpoint tokenizer".into(),
        );
    }
    if lr_schedule
        .as_deref()
        .is_some_and(|kind| kind != "constant" && kind != "cosine")
    {
        return Err("--lr-schedule must be constant or cosine".into());
    }
    if steps == 0
        || batch == 0
        || seq_len < 2
        || width == 0
        || slots == 0
        || pairs == 0
        || layers == Some(0)
        || rounds.is_some_and(|value| value == 0 || value > MAX_LM_ROUNDS)
        || accumulation == 0
        || checkpoint_every > 0 && checkpoint.is_none()
        || lr.is_some_and(|value: f64| !value.is_finite() || value <= 0.0)
        || min_lr.is_some_and(|value: f64| !value.is_finite() || value <= 0.0)
    {
        return Err("sizes and learning rate must be positive; --seq-len must be at least 2; --checkpoint-every requires --checkpoint".into());
    }
    if data.is_empty() {
        return Err("--data is required".into());
    }
    if text_key.as_deref() == Some("") {
        return Err("--text-key must not be empty".into());
    }
    validate_pair_selector_options(
        &device,
        low_memory,
        low_memory_explicit,
        resume.is_some(),
        trusted_pair_select_ptx.is_some(),
        trusted_partitioned_pair_select_ptx.is_some(),
    )?;
    Ok(Options {
        data,
        checkpoint,
        resume,
        steps,
        batch,
        batch_explicit,
        seq_len,
        seq_len_explicit,
        width,
        width_explicit,
        slots,
        slots_explicit,
        pairs,
        pairs_explicit,
        layers,
        rounds,
        accumulation,
        accumulation_explicit,
        checkpoint_every,
        seed,
        seed_explicit,
        shuffle_buffer_batches,
        lr,
        lr_schedule,
        schedule_steps,
        warmup_steps,
        min_lr,
        device,
        trusted_adamw_ptx,
        trusted_pair_select_ptx,
        trusted_partitioned_pair_select_ptx,
        cuda_budget,
        low_memory,
        low_memory_explicit,
        tokenizer,
        tokenizer_vocab_size,
        tokenizer_sample_bytes,
        tokenizer_sample_strategy,
        data_format,
        text_key,
    })
}

fn new_schedule(options: &Options, base_lr: f64) -> Result<Option<CosineSchedule>, String> {
    match options.lr_schedule.as_deref().unwrap_or("constant") {
        "constant" => {
            if options.schedule_steps.is_some()
                || options.warmup_steps.is_some()
                || options.min_lr.is_some()
            {
                return Err("schedule parameters require --lr-schedule cosine".into());
            }
            Ok(None)
        }
        "cosine" => {
            let schedule = CosineSchedule {
                total_steps: options
                    .schedule_steps
                    .ok_or("--schedule-steps is required for cosine decay")?,
                warmup_steps: options.warmup_steps.unwrap_or(0),
                min_lr: options.min_lr.unwrap_or(base_lr * 0.1),
            };
            schedule
                .validate(base_lr)
                .map_err(|error| error.to_string())?;
            Ok(Some(schedule))
        }
        _ => unreachable!("schedule kind is checked in options"),
    }
}

fn check_resume_schedule(options: &Options, saved: Option<&CosineSchedule>) -> Result<(), String> {
    let expected_kind = if saved.is_some() {
        "cosine"
    } else {
        "constant"
    };
    if options
        .lr_schedule
        .as_deref()
        .is_some_and(|kind| kind != expected_kind)
        || options
            .schedule_steps
            .is_some_and(|value| saved.is_none_or(|s| s.total_steps != value))
        || options
            .warmup_steps
            .is_some_and(|value| saved.is_none_or(|s| s.warmup_steps != value))
        || options
            .min_lr
            .is_some_and(|value| saved.is_none_or(|s| s.min_lr.to_bits() != value.to_bits()))
    {
        return Err("learning-rate schedule must match the run checkpoint".into());
    }
    Ok(())
}

fn validate_pair_selector_options(
    device: &str,
    low_memory: bool,
    low_memory_explicit: bool,
    resuming: bool,
    legacy_ptx_provided: bool,
    partitioned_ptx_provided: bool,
) -> Result<(), String> {
    if legacy_ptx_provided && partitioned_ptx_provided {
        return Err("choose only one trusted pair-selector PTX mode".into());
    }
    if legacy_ptx_provided || partitioned_ptx_provided {
        let flag = if partitioned_ptx_provided {
            "--trusted-pair-select-partitioned-ptx"
        } else {
            "--trusted-pair-select-ptx"
        };
        if !device.starts_with("cuda:") {
            return Err(format!("{flag} requires --device cuda:N"));
        }
        if !low_memory && (!resuming || low_memory_explicit) {
            return Err(format!("{flag} requires --low-memory"));
        }
    }
    Ok(())
}

fn pair_selector_mode(options: &Options) -> PairSelectorMode {
    if options.trusted_partitioned_pair_select_ptx.is_some() {
        PairSelectorMode::CudaFp64Partitioned
    } else if options.trusted_pair_select_ptx.is_some() {
        PairSelectorMode::CudaFp64
    } else {
        PairSelectorMode::Host
    }
}

fn run() -> Result<(), String> {
    let mut options = options()?;
    let device = device::TrainingDevice::open(
        &options.device,
        options.cuda_budget,
        options.trusted_pair_select_ptx.as_deref(),
        options.trusted_partitioned_pair_select_ptx.as_deref(),
    )?;
    let mut batch_config =
        BatchConfig::new(options.batch, options.seq_len).map_err(|error| error.to_string())?;
    batch_config.file_format = options.data_format.unwrap_or(DocumentFormat::Auto);
    batch_config.text_key = options.text_key.as_deref().unwrap_or("text").to_owned();
    let (mut trainer, mut stream, learning_rate, tokenizer_vocab_size, lr_schedule, shuffle_config) =
        if let Some(path) = &options.resume {
            let (trainer, cursor, settings) = device.load_checkpoint(
                path,
                options.trusted_adamw_ptx.as_deref(),
                options.trusted_pair_select_ptx.as_deref(),
                options.trusted_partitioned_pair_select_ptx.as_deref(),
            )?;
            if !options.batch_explicit {
                options.batch = cursor.batch_config().batch_size;
            }
            if !options.seq_len_explicit {
                options.seq_len = cursor.batch_config().seq_len;
            }
            if !options.accumulation_explicit {
                options.accumulation = settings.accumulation;
            }
            if !options.low_memory_explicit {
                options.low_memory = settings.low_memory;
            }
            if pair_selector_mode(&options).uses_cuda() && !options.low_memory {
                return Err("CUDA pair selectors require --low-memory".into());
            }
            batch_config = BatchConfig::new(options.batch, options.seq_len)
                .map_err(|error| error.to_string())?;
            batch_config.file_format = options.data_format.unwrap_or(DocumentFormat::Auto);
            batch_config.text_key = options.text_key.as_deref().unwrap_or("text").to_owned();
            if options.data_format.is_none() {
                batch_config.file_format = cursor.batch_config().file_format;
            }
            if options.text_key.is_none() {
                batch_config
                    .text_key
                    .clone_from(&cursor.batch_config().text_key);
            }
            let config = trainer.model().config();
            if options
                .layers
                .is_some_and(|layers| layers != trainer.model().layer_count())
            {
                return Err(format!(
                    "--layers must match the run checkpoint ({})",
                    trainer.model().layer_count()
                ));
            }
            if options
                .rounds
                .is_some_and(|rounds| rounds != trainer.model().round_count())
            {
                return Err(format!(
                    "--rounds must match the run checkpoint ({})",
                    trainer.model().round_count()
                ));
            }
            if options.width_explicit && options.width != config.width
                || options.slots_explicit && options.slots != config.slots
                || options.pairs_explicit && options.pairs != config.pair_cap
            {
                return Err("--width, --slots and --pairs must match the run checkpoint".into());
            }
            if config.vocab_size != cursor.tokenizer().vocab_size()
                || config.max_tokens != options.seq_len
            {
                return Err(
                "run checkpoint tokenizer and model vocabulary do not match, or --seq-len differs"
                    .into(),
            );
            }
            if options
                .tokenizer
                .as_deref()
                .is_some_and(|requested| requested != cursor.tokenizer().kind())
            {
                return Err(format!(
                    "--tokenizer must match the run checkpoint ({})",
                    cursor.tokenizer().kind()
                ));
            }
            if options
                .tokenizer_vocab_size
                .is_some_and(|requested| Some(requested) != settings.tokenizer_vocab_size)
            {
                return Err(format!(
                    "--tokenizer-vocab-size must match the original fit request ({})",
                    settings
                        .tokenizer_vocab_size
                        .map_or_else(|| "none".to_owned(), |size| size.to_string())
                ));
            }
            if cursor.tokenizer().kind() == "bpe" && settings.tokenizer_vocab_size.is_none() {
                return Err("run checkpoint is missing the saved BPE vocabulary request".into());
            }
            if options.accumulation != settings.accumulation {
                return Err(format!(
                    "--accumulation must match the run checkpoint ({})",
                    settings.accumulation
                ));
            }
            if options.device != settings.device || options.low_memory != settings.low_memory {
                return Err(format!(
                    "--device and --low-memory must match the run checkpoint (device={}, low_memory={})",
                    settings.device, settings.low_memory
                ));
            }
            if options
                .lr
                .is_some_and(|rate| rate.to_bits() != trainer.config().lr.to_bits())
            {
                return Err(format!(
                    "--lr must match the run checkpoint ({})",
                    trainer.config().lr
                ));
            }
            check_resume_schedule(&options, settings.lr_schedule.as_ref())?;
            let shuffle_config = match cursor.batch_shuffle_config() {
                Some(saved) => {
                    if options
                        .shuffle_buffer_batches
                        .is_some_and(|requested| requested != saved.buffer_batches)
                    {
                        return Err(format!(
                            "--shuffle-buffer must match the run checkpoint ({})",
                            saved.buffer_batches
                        ));
                    }
                    if options.seed_explicit && options.seed != saved.seed {
                        return Err(
                            "--seed must match the shuffle seed in the run checkpoint".into()
                        );
                    }
                    Some(saved)
                }
                None => {
                    if options.shuffle_buffer_batches.is_some() {
                        return Err("--shuffle-buffer does not match the run checkpoint".into());
                    }
                    None
                }
            };
            let learning_rate = trainer.config().lr;
            let tokenizer_vocab_size = settings.tokenizer_vocab_size;
            let lr_schedule = settings.lr_schedule;
            let stream = TrainingBatchStream::resume_with(
                cursor,
                options.data.clone(),
                &batch_config,
                shuffle_config,
            )
            .map_err(|error| error.to_string())?;
            (
                trainer,
                stream,
                learning_rate,
                tokenizer_vocab_size,
                lr_schedule,
                shuffle_config,
            )
        } else {
            let learning_rate = options.lr.unwrap_or(0.001);
            let lr_schedule = new_schedule(&options, learning_rate)?;
            let shuffle_config =
                options
                    .shuffle_buffer_batches
                    .map(|buffer_batches| BatchShuffleConfig {
                        buffer_batches,
                        seed: options.seed,
                    });
            let (tokenizer, tokenizer_vocab_size) =
                match options.tokenizer.as_deref().unwrap_or("byte") {
                    "byte" => (TextTokenizer::Byte, None),
                    "bpe" => {
                        let vocab_size = options.tokenizer_vocab_size.unwrap_or(512);
                        let bpe = BytePairTokenizer::train_from_paths_with_strategy(
                            options.data.clone(),
                            batch_config.file_format,
                            &batch_config.text_key,
                            vocab_size,
                            options.tokenizer_sample_bytes,
                            options
                                .tokenizer_sample_strategy
                                .unwrap_or(BpeSampleStrategy::Prefix),
                        )
                        .map_err(|error| error.to_string())?;
                        (TextTokenizer::Bpe(bpe), Some(vocab_size))
                    }
                    _ => unreachable!("tokenizer kind was validated in options"),
                };
            let config = if options.slots_explicit || options.pairs_explicit {
                LmConfig::new(
                    tokenizer.vocab_size(),
                    options.width,
                    options.slots,
                    options.pairs,
                    options.seq_len,
                )
            } else {
                LmConfig::dynamic(tokenizer.vocab_size(), options.width, options.seq_len)
            }
            .map_err(|e| e.to_string())?;
            let layers = options.layers.unwrap_or(1);
            let rounds = options.rounds.unwrap_or(1);
            let weights =
                init_lm_with_layers(&config, layers, options.seed).map_err(|e| e.to_string())?;
            let model = GeneralCraLm::new_with_layers_and_rounds(config, weights, layers, rounds)
                .map_err(|e| e.to_string())?;
            let mut trainer = Trainer::new(
                model,
                TrainConfig {
                    lr: learning_rate,
                    beta1: 0.9,
                    beta2: 0.95,
                    epsilon: 1e-8,
                    weight_decay: 0.01,
                    max_grad_norm: 1.0,
                },
            )
            .map_err(|e| e.to_string())?;
            device.configure_optimizer(&mut trainer, options.trusted_adamw_ptx.as_deref())?;
            let stream = TrainingBatchStream::from_paths_with_tokenizer(
                options.data.clone(),
                batch_config.clone(),
                tokenizer,
                shuffle_config,
            )
            .map_err(|error| error.to_string())?;
            (
                trainer,
                stream,
                learning_rate,
                tokenizer_vocab_size,
                lr_schedule,
                shuffle_config,
            )
        };
    let tokenizer = stream.tokenizer().clone();
    for local_step in 0..options.steps {
        let step_lr = match &lr_schedule {
            Some(schedule) => schedule
                .next_rate(learning_rate, trainer.step_count())
                .map_err(|error| error.to_string())?,
            None => learning_rate,
        };
        let microbatches = (0..options.accumulation).map(|_| -> cra_general::Result<_> {
            let batch = match stream.next() {
                Some(batch) => batch,
                None => {
                    if shuffle_config.is_some() {
                        return Err(cra_general::Error::Value(
                            "dataset contains no trainable document windows".into(),
                        ));
                    }
                    stream = TrainingBatchStream::from_paths_with_tokenizer(
                        options.data.clone(),
                        batch_config.clone(),
                        tokenizer.clone(),
                        None,
                    )
                    .map_err(|e| cra_general::Error::Value(e.to_string()))?;
                    stream.next().ok_or_else(|| {
                        cra_general::Error::Value(
                            "dataset contains no trainable document windows".into(),
                        )
                    })?
                }
            };
            batch.map_err(|e| cra_general::Error::Value(e.to_string()))
        });
        let report = device.step(&mut trainer, microbatches, step_lr, options.low_memory)?;
        println!(
            "step {} loss {:.8} supervised {} grad_norm {:.8} lr {:.10}",
            report.step, report.loss, report.supervised, report.grad_norm, step_lr
        );
        if options.checkpoint_every > 0
            && local_step + 1 < options.steps
            && report.step % options.checkpoint_every == 0
        {
            if let Some(path) = &options.checkpoint {
                let cursor = stream.cursor().map_err(|error| error.to_string())?;
                run_checkpoint::save(
                    &trainer,
                    &cursor,
                    run_checkpoint::RunSettings {
                        accumulation: options.accumulation,
                        device: options.device.clone(),
                        low_memory: options.low_memory,
                        tokenizer_vocab_size,
                        lr_schedule: lr_schedule.clone(),
                        pair_selector: pair_selector_mode(&options),
                    },
                    path,
                )
                .map_err(|error| error.to_string())?;
            }
        }
    }
    if let Some(path) = &options.checkpoint {
        let cursor = stream.cursor().map_err(|error| error.to_string())?;
        run_checkpoint::save(
            &trainer,
            &cursor,
            run_checkpoint::RunSettings {
                accumulation: options.accumulation,
                device: options.device.clone(),
                low_memory: options.low_memory,
                tokenizer_vocab_size,
                lr_schedule,
                pair_selector: pair_selector_mode(&options),
            },
            path,
        )
        .map_err(|error| error.to_string())?;
    }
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

#[cfg(test)]
mod tests {
    use super::validate_pair_selector_options;

    #[test]
    fn partitioned_selector_is_explicit_and_has_the_same_device_constraints() {
        assert!(validate_pair_selector_options("cuda:0", true, true, false, false, true).is_ok());
        assert!(validate_pair_selector_options("cpu", true, true, false, false, true).is_err());
        assert!(
            validate_pair_selector_options("cuda:0", false, false, false, false, true).is_err()
        );
        assert!(validate_pair_selector_options("cuda:0", true, true, false, true, true).is_err());
        assert!(validate_pair_selector_options("cuda:0", true, true, false, true, false).is_ok());
    }
}
