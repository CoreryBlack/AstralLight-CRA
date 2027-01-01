//! Atomic model-plus-data checkpoints for the native text-training CLI.
//!
//! A run checkpoint bundles the existing checksummed `Trainer` checkpoint and
//! a checksummed `LmBatchCursor` in one file. A single rename commits both
//! pieces together, so resume cannot pair optimizer state from one update with
//! a cursor from another.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::checkpoint;
use crate::data::{
    BYTE_VOCAB_SIZE, DataError, LmBatchCursor, MAX_BPE_VOCAB_SIZE, MAX_SHUFFLE_CURSOR_BYTES,
    TextTokenizer,
};
use crate::error::{Error, Result};
use crate::train::Trainer;

const MAGIC: &[u8; 8] = b"CRARUN02";
// Older readers ignore unknown JSON fields. A new envelope version prevents
// them from silently resuming a scheduled run at a constant learning rate.
const SCHEDULED_MAGIC: &[u8; 8] = b"CRARUN03";
// This envelope adds an explicitly trusted device pair-selector mode. Older
// readers reject it instead of resuming with the host selector.
const CUDA_PAIR_SELECTOR_MAGIC: &[u8; 8] = b"CRARUN04";
// Shuffled runs persist a bounded pending-batch buffer in the data cursor.
const SHUFFLE_MAGIC: &[u8; 8] = b"CRARUN05";
// Experimental partitioned selector modes have their own envelopes so older
// readers cannot resume them with the default selector. Keep shuffle state in
// the envelope version too, both for validation and the shuffle size bound.
const CUDA_PAIR_PARTITIONED_MAGIC: &[u8; 8] = b"CRARUN06";
const CUDA_PAIR_PARTITIONED_SHUFFLE_MAGIC: &[u8; 8] = b"CRARUN07";
const MAX_SHUFFLE_SETTINGS_BYTES: u64 = 1024 * 1024;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PairSelectorMode {
    #[default]
    Host,
    CudaFp64,
    CudaFp64Partitioned,
}

impl PairSelectorMode {
    pub fn is_host(&self) -> bool {
        matches!(self, Self::Host)
    }

    pub fn uses_cuda(&self) -> bool {
        matches!(self, Self::CudaFp64 | Self::CudaFp64Partitioned)
    }

    pub fn is_partitioned(&self) -> bool {
        matches!(self, Self::CudaFp64Partitioned)
    }
}

/// Trainer-loop settings that affect the next optimizer update.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunSettings {
    pub accumulation: usize,
    pub device: String,
    pub low_memory: bool,
    /// Requested BPE vocabulary cap, retained even if the corpus has fewer
    /// repeatable pairs and therefore produces a smaller actual vocabulary.
    #[serde(default)]
    pub tokenizer_vocab_size: Option<usize>,
    /// Optional learning-rate schedule, indexed by committed optimizer steps.
    /// Missing on older run checkpoints, which used a constant rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lr_schedule: Option<CosineSchedule>,
    /// Pair selector used for this run. CUDA modes are explicit FP64 PTX
    /// opt-ins and must be reauthorized with the matching PTX when resuming.
    #[serde(default, skip_serializing_if = "PairSelectorMode::is_host")]
    pub pair_selector: PairSelectorMode,
}

/// Linear warmup followed by cosine decay to a positive minimum rate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CosineSchedule {
    pub total_steps: u64,
    pub warmup_steps: u64,
    pub min_lr: f64,
}

impl CosineSchedule {
    fn structurally_valid(&self) -> bool {
        self.total_steps > 0
            && self.warmup_steps < self.total_steps
            && self.min_lr.is_finite()
            && self.min_lr > 0.0
    }

    /// Validate schedule parameters against the optimizer's base rate.
    pub fn validate(&self, base_lr: f64) -> Result<()> {
        if !self.structurally_valid()
            || !base_lr.is_finite()
            || base_lr <= 0.0
            || self.min_lr > base_lr
        {
            return Err(Error::Config(
                "cosine schedule requires 0 <= warmup < total and 0 < min_lr <= base_lr".into(),
            ));
        }
        Ok(())
    }

    /// Rate for the next update after `completed_steps` committed updates.
    /// Without warmup, the first update uses `base_lr`. For a schedule of at
    /// least two updates, the last and subsequent updates use `min_lr`. A
    /// one-step schedule uses `base_lr` once, then holds `min_lr`.
    pub fn next_rate(&self, base_lr: f64, completed_steps: u64) -> Result<f64> {
        self.validate(base_lr)?;
        let step = completed_steps
            .checked_add(1)
            .ok_or_else(|| Error::Overflow("learning-rate schedule step overflows u64".into()))?;
        let rate = if self.total_steps == 1 && step == 1 {
            base_lr
        } else if step >= self.total_steps {
            self.min_lr
        } else if step <= self.warmup_steps {
            base_lr * (step as f64 / self.warmup_steps as f64)
        } else {
            let progress = if self.warmup_steps == 0 {
                (step - 1) as f64 / (self.total_steps - 1) as f64
            } else {
                (step - self.warmup_steps) as f64 / (self.total_steps - self.warmup_steps) as f64
            };
            self.min_lr
                + (base_lr - self.min_lr) * (0.5 + 0.5 * (std::f64::consts::PI * progress).cos())
        };
        if !rate.is_finite() || rate <= 0.0 {
            return Err(Error::Config(
                "scheduled learning rate is not positive and finite".into(),
            ));
        }
        Ok(rate)
    }
}

#[cfg(test)]
mod schedule_tests {
    use super::{
        CUDA_PAIR_PARTITIONED_MAGIC, CUDA_PAIR_PARTITIONED_SHUFFLE_MAGIC, CUDA_PAIR_SELECTOR_MAGIC,
        CosineSchedule, MAGIC, PairSelectorMode, RunSettings, SCHEDULED_MAGIC, SHUFFLE_MAGIC,
        run_magic, settings_match_magic, valid_pair_selector_settings,
    };

    #[test]
    fn legacy_settings_without_a_schedule_use_constant_rate() {
        let settings: RunSettings = serde_json::from_str(
            r#"{"accumulation":1,"device":"cpu","low_memory":false,"tokenizer_vocab_size":null}"#,
        )
        .unwrap();
        assert!(settings.lr_schedule.is_none());
        assert_eq!(settings.pair_selector, PairSelectorMode::Host);
    }

    #[test]
    fn cosine_schedule_uses_committed_step_for_warmup_decay_and_resume() {
        let schedule = CosineSchedule {
            total_steps: 4,
            warmup_steps: 2,
            min_lr: 0.01,
        };
        assert_eq!(schedule.next_rate(0.1, 0).unwrap(), 0.05);
        assert_eq!(schedule.next_rate(0.1, 1).unwrap(), 0.1);
        assert!((schedule.next_rate(0.1, 2).unwrap() - 0.055).abs() < 1e-15);
        assert_eq!(schedule.next_rate(0.1, 3).unwrap(), 0.01);
        assert_eq!(schedule.next_rate(0.1, 100).unwrap(), 0.01);
        assert!(schedule.next_rate(0.1, u64::MAX).is_err());
        assert!(
            CosineSchedule {
                warmup_steps: 4,
                ..schedule.clone()
            }
            .validate(0.1)
            .is_err()
        );
        assert!(
            CosineSchedule {
                min_lr: f64::NAN,
                ..schedule.clone()
            }
            .validate(0.1)
            .is_err()
        );
        assert!(
            CosineSchedule {
                min_lr: 0.2,
                ..schedule
            }
            .validate(0.1)
            .is_err()
        );
    }

    #[test]
    fn no_warmup_starts_at_base_and_handles_one_step() {
        let schedule = CosineSchedule {
            total_steps: 4,
            warmup_steps: 0,
            min_lr: 0.01,
        };
        assert_eq!(schedule.next_rate(0.1, 0).unwrap(), 0.1);
        assert_eq!(schedule.next_rate(0.1, 3).unwrap(), 0.01);
        let single = CosineSchedule {
            total_steps: 1,
            ..schedule
        };
        assert_eq!(single.next_rate(0.1, 0).unwrap(), 0.1);
        assert_eq!(single.next_rate(0.1, 1).unwrap(), 0.01);
    }

    #[test]
    fn run_magic_preserves_old_modes_and_fails_closed_for_cuda_selector() {
        let mut settings: RunSettings = serde_json::from_str(
            r#"{"accumulation":1,"device":"cpu","low_memory":false,"tokenizer_vocab_size":null}"#,
        )
        .unwrap();
        assert_eq!(
            serde_json::to_vec(&settings).unwrap(),
            br#"{"accumulation":1,"device":"cpu","low_memory":false,"tokenizer_vocab_size":null}"#
        );
        assert_eq!(run_magic(&settings, false), MAGIC);
        assert!(settings_match_magic(&settings, false, MAGIC));
        assert!(!settings_match_magic(&settings, false, SCHEDULED_MAGIC));

        settings.lr_schedule = Some(CosineSchedule {
            total_steps: 4,
            warmup_steps: 0,
            min_lr: 0.001,
        });
        assert_eq!(run_magic(&settings, false), SCHEDULED_MAGIC);
        assert!(settings_match_magic(&settings, false, SCHEDULED_MAGIC));
        assert!(!settings_match_magic(&settings, false, MAGIC));

        settings.pair_selector = PairSelectorMode::CudaFp64;
        settings.device = "cuda:0".into();
        settings.low_memory = true;
        assert_eq!(run_magic(&settings, false), CUDA_PAIR_SELECTOR_MAGIC);
        assert_eq!(
            serde_json::to_vec(&settings).unwrap(),
            br#"{"accumulation":1,"device":"cuda:0","low_memory":true,"tokenizer_vocab_size":null,"lr_schedule":{"total_steps":4,"warmup_steps":0,"min_lr":0.001},"pair_selector":"CudaFp64"}"#
        );
        assert!(settings_match_magic(
            &settings,
            false,
            CUDA_PAIR_SELECTOR_MAGIC
        ));
        assert!(!settings_match_magic(&settings, false, MAGIC));
        assert!(!settings_match_magic(&settings, false, SCHEDULED_MAGIC));

        assert_eq!(run_magic(&settings, true), SHUFFLE_MAGIC);
        assert!(settings_match_magic(&settings, true, SHUFFLE_MAGIC));
        assert!(!settings_match_magic(
            &settings,
            true,
            CUDA_PAIR_SELECTOR_MAGIC
        ));

        settings.pair_selector = PairSelectorMode::CudaFp64Partitioned;
        assert_eq!(run_magic(&settings, false), CUDA_PAIR_PARTITIONED_MAGIC);
        assert!(settings_match_magic(
            &settings,
            false,
            CUDA_PAIR_PARTITIONED_MAGIC
        ));
        assert!(!settings_match_magic(
            &settings,
            false,
            CUDA_PAIR_SELECTOR_MAGIC
        ));
        assert!(!settings_match_magic(&settings, false, MAGIC));
        assert!(!settings_match_magic(
            &settings,
            true,
            CUDA_PAIR_PARTITIONED_MAGIC
        ));
        assert!(!settings_match_magic(
            &settings,
            false,
            CUDA_PAIR_PARTITIONED_SHUFFLE_MAGIC
        ));
        assert_eq!(
            run_magic(&settings, true),
            CUDA_PAIR_PARTITIONED_SHUFFLE_MAGIC
        );
        assert!(settings_match_magic(
            &settings,
            true,
            CUDA_PAIR_PARTITIONED_SHUFFLE_MAGIC
        ));
        assert!(!settings_match_magic(&settings, true, SHUFFLE_MAGIC));
    }

    #[test]
    fn cuda_pair_selector_settings_require_cuda_and_low_memory() {
        assert!(valid_pair_selector_settings(
            PairSelectorMode::CudaFp64,
            "cuda:1",
            true
        ));
        assert!(!valid_pair_selector_settings(
            PairSelectorMode::CudaFp64,
            "cpu",
            true
        ));
        assert!(!valid_pair_selector_settings(
            PairSelectorMode::CudaFp64,
            "cuda:0",
            false
        ));
        assert!(valid_pair_selector_settings(
            PairSelectorMode::CudaFp64Partitioned,
            "cuda:0",
            true
        ));
        assert!(!valid_pair_selector_settings(
            PairSelectorMode::CudaFp64Partitioned,
            "cpu",
            true
        ));
        assert!(!valid_pair_selector_settings(
            PairSelectorMode::CudaFp64Partitioned,
            "cuda:0",
            false
        ));
    }
}

/// Save the trainer and its next-data-batch cursor as one atomic file.
pub fn save(
    trainer: &Trainer,
    cursor: &LmBatchCursor,
    settings: RunSettings,
    path: impl AsRef<Path>,
) -> Result<()> {
    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);
    let path = path.as_ref();
    cursor.tokenizer().validate().map_err(data_error)?;
    if trainer.model().config().vocab_size != cursor.tokenizer().vocab_size() {
        return Err(Error::Value(
            "run checkpoint model and tokenizer vocabularies do not match".into(),
        ));
    }
    let model_len = checkpoint::encoded_len(trainer)?;
    let cursor_write = cursor.prepare_streaming_write().map_err(data_error)?;
    let cursor_len = cursor_write.encoded_len();
    let bounded_cursor = cursor.batch_shuffle_config().is_some()
        || settings.pair_selector == PairSelectorMode::CudaFp64Partitioned;
    if bounded_cursor && cursor_len > MAX_SHUFFLE_CURSOR_BYTES as u64 {
        return Err(Error::Value(format!(
            "run cursor exceeds the {MAX_SHUFFLE_CURSOR_BYTES}-byte checkpoint limit"
        )));
    }
    if settings.accumulation == 0
        || !valid_device_spec(&settings.device)
        || trainer.checkpoint_backend_cuda() && !settings.device.starts_with("cuda:")
        || !valid_tokenizer_settings(cursor.tokenizer(), settings.tokenizer_vocab_size)
        || settings
            .lr_schedule
            .as_ref()
            .is_some_and(|schedule| schedule.validate(trainer.config().lr).is_err())
        || !valid_pair_selector_settings(
            settings.pair_selector,
            &settings.device,
            settings.low_memory,
        )
    {
        return Err(Error::Value("invalid trainer run settings".into()));
    }
    let settings_bytes = serde_json::to_vec(&settings)
        .map_err(|error| Error::Value(format!("cannot encode run settings: {error}")))?;
    if bounded_cursor && settings_bytes.len() as u64 > MAX_SHUFFLE_SETTINGS_BYTES {
        return Err(Error::Value(
            "run settings exceed the checkpoint size limit".into(),
        ));
    }
    let settings_len = u64::try_from(settings_bytes.len())
        .map_err(|_| Error::Overflow("settings byte length exceeds u64".into()))?;
    let total_len = 32u64
        .checked_add(model_len)
        .and_then(|length| length.checked_add(cursor_len))
        .and_then(|length| length.checked_add(settings_len))
        .and_then(|length| length.checked_add(8))
        .ok_or_else(|| Error::Overflow("run checkpoint size overflows u64".into()))?;

    let temporary = temporary_path(path, "run", NEXT_TEMP.fetch_add(1, Ordering::Relaxed))?;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .map_err(|error| io_error(&temporary, error))?;
    let result = (|| {
        let mut outer = FnvWriter::new(&mut file);
        outer
            .write_all(run_magic(
                &settings,
                cursor.batch_shuffle_config().is_some(),
            ))
            .map_err(io_error_unknown)?;
        outer
            .write_all(&model_len.to_le_bytes())
            .map_err(io_error_unknown)?;
        outer
            .write_all(&cursor_len.to_le_bytes())
            .map_err(io_error_unknown)?;
        outer
            .write_all(&settings_len.to_le_bytes())
            .map_err(io_error_unknown)?;
        let written_model = checkpoint::write_to(trainer, &mut outer)?;
        if written_model != model_len {
            return Err(Error::Value(format!(
                "model checkpoint length changed while writing ({written_model} != {model_len})"
            )));
        }
        let written_cursor = cursor_write.write_to(&mut outer).map_err(data_error)?;
        if written_cursor != cursor_len {
            return Err(Error::Value(format!(
                "data cursor length changed while writing ({written_cursor} != {cursor_len})"
            )));
        }
        outer.write_all(&settings_bytes).map_err(io_error_unknown)?;
        let (file, checksum, written) = outer.into_parts();
        if written + 8 != total_len {
            return Err(Error::Value(
                "run checkpoint length mismatch while writing".into(),
            ));
        }
        file.write_all(&checksum.to_le_bytes())
            .map_err(io_error_unknown)?;
        Ok(())
    })();
    if let Err(error) = result {
        drop(file);
        let _ = fs::remove_file(&temporary);
        return Err(error);
    }
    if let Err(error) = file.sync_all() {
        drop(file);
        let _ = fs::remove_file(&temporary);
        return Err(io_error(&temporary, error));
    }
    drop(file);
    if let Err(error) = fs::rename(&temporary, path) {
        let _ = fs::remove_file(&temporary);
        return Err(io_error(path, error));
    }
    Ok(())
}

/// Load and validate the model and data cursor from one atomic run checkpoint.
pub fn load(path: impl AsRef<Path>) -> Result<(Trainer, LmBatchCursor, RunSettings)> {
    let path = path.as_ref();
    let (mut file, model_len, cursor_len, settings_len, magic) = open_validated_bundle(path)?;
    file.seek(SeekFrom::Start(32)).map_err(io_error_unknown)?;
    let trainer = checkpoint::decode_reader(&mut file, model_len)?;
    let cursor = LmBatchCursor::from_reader(&mut file, cursor_len).map_err(data_error)?;
    let settings_bytes = read_segment(&mut file, settings_len)?;
    cursor.tokenizer().validate().map_err(data_error)?;
    if trainer.model().config().vocab_size != cursor.tokenizer().vocab_size() {
        return Err(Error::Value(
            "run checkpoint model and tokenizer vocabularies do not match".into(),
        ));
    }
    let settings: RunSettings = serde_json::from_slice(&settings_bytes)
        .map_err(|error| Error::Value(format!("invalid run settings: {error}")))?;
    if settings.accumulation == 0
        || !settings_match_magic(&settings, cursor.batch_shuffle_config().is_some(), &magic)
        || !valid_device_spec(&settings.device)
        || trainer.checkpoint_backend_cuda() && !settings.device.starts_with("cuda:")
        || !valid_tokenizer_settings(cursor.tokenizer(), settings.tokenizer_vocab_size)
        || settings
            .lr_schedule
            .as_ref()
            .is_some_and(|schedule| schedule.validate(trainer.config().lr).is_err())
        || !valid_pair_selector_settings(
            settings.pair_selector,
            &settings.device,
            settings.low_memory,
        )
    {
        return Err(Error::Value(
            "run checkpoint has invalid trainer settings".into(),
        ));
    }
    Ok((trainer, cursor, settings))
}

/// Load a run bundle and explicitly restore a device FP32 optimizer checkpoint.
#[cfg(all(feature = "cuda", unix))]
pub fn load_cuda(
    path: impl AsRef<Path>,
    cuda: &crate::gpu::CudaBackend,
    ptx: &crate::gpu::TrustedGeneralAdamwPtx,
) -> Result<(Trainer, LmBatchCursor, RunSettings)> {
    let path = path.as_ref();
    let (mut file, model_len, cursor_len, settings_len, magic) = open_validated_bundle(path)?;
    file.seek(SeekFrom::Start(32)).map_err(io_error_unknown)?;
    let trainer = checkpoint::decode_reader_cuda(&mut file, model_len, cuda, ptx)?;
    let cursor = LmBatchCursor::from_reader(&mut file, cursor_len).map_err(data_error)?;
    let settings_bytes = read_segment(&mut file, settings_len)?;
    cursor.tokenizer().validate().map_err(data_error)?;
    if trainer.model().config().vocab_size != cursor.tokenizer().vocab_size() {
        return Err(Error::Value(
            "run checkpoint model and tokenizer vocabularies do not match".into(),
        ));
    }
    let settings: RunSettings = serde_json::from_slice(&settings_bytes)
        .map_err(|error| Error::Value(format!("invalid run settings: {error}")))?;
    if settings.accumulation == 0
        || !settings_match_magic(&settings, cursor.batch_shuffle_config().is_some(), &magic)
        || !valid_device_spec(&settings.device)
        || trainer.checkpoint_backend_cuda() && !settings.device.starts_with("cuda:")
        || !valid_tokenizer_settings(cursor.tokenizer(), settings.tokenizer_vocab_size)
        || settings
            .lr_schedule
            .as_ref()
            .is_some_and(|schedule| schedule.validate(trainer.config().lr).is_err())
        || !valid_pair_selector_settings(
            settings.pair_selector,
            &settings.device,
            settings.low_memory,
        )
    {
        return Err(Error::Value(
            "run checkpoint has invalid trainer settings".into(),
        ));
    }
    Ok((trainer, cursor, settings))
}

fn valid_device_spec(device: &str) -> bool {
    device == "cpu"
        || device.strip_prefix("cuda:").is_some_and(|ordinal| {
            !ordinal.is_empty() && ordinal.bytes().all(|byte| byte.is_ascii_digit())
        })
}

fn valid_tokenizer_settings(
    tokenizer: &TextTokenizer,
    requested_vocab_size: Option<usize>,
) -> bool {
    match (tokenizer.kind(), requested_vocab_size) {
        ("byte", None) => true,
        ("bpe", Some(requested)) => {
            (BYTE_VOCAB_SIZE..=MAX_BPE_VOCAB_SIZE).contains(&requested)
                && requested >= tokenizer.vocab_size()
        }
        _ => false,
    }
}

/// Load a CPU trainer from either a host-selector run bundle or a legacy
/// model-only file. CUDA-selector runs require explicit device setup and PTX
/// for resumed training; use [`load_inference_model_with_tokenizer`] for
/// inference without restoring a trainer.
pub fn load_model(path: impl AsRef<Path>) -> Result<Trainer> {
    Ok(load_model_with_tokenizer(path)?.0)
}

/// Load a model together with the tokenizer saved in its run checkpoint.
/// Legacy model-only checkpoints use the byte tokenizer.
pub fn load_model_with_tokenizer(path: impl AsRef<Path>) -> Result<(Trainer, TextTokenizer)> {
    let path = path.as_ref();
    let mut file = File::open(path).map_err(|error| io_error(path, error))?;
    let mut magic = [0u8; 8];
    file.read_exact(&mut magic).map_err(io_error_unknown)?;
    if !is_run_magic(&magic) {
        return Ok((Trainer::load_checkpoint(path)?, TextTokenizer::default()));
    }
    let (trainer, cursor, settings) = load(path)?;
    if settings.pair_selector.uses_cuda() {
        return Err(Error::Value(
            "CUDA pair-selector run requires explicit device and trusted PTX when resuming; use load_inference_model_with_tokenizer for inference".into(),
        ));
    }
    Ok((trainer, cursor.tokenizer().clone()))
}

/// Load only model weights and tokenizer for inference.
///
/// Unlike [`load_model_with_tokenizer`], this does not construct a CPU Trainer
/// from a checkpoint whose optimizer backend is CUDA FP32. It verifies the
/// full nested model checkpoint, including its checksum and serialized state,
/// then discards optimizer moments and returns only the model.
pub fn load_inference_model_with_tokenizer(
    path: impl AsRef<Path>,
) -> Result<(crate::lm::GeneralCraLm, TextTokenizer)> {
    let path = path.as_ref();
    let mut file = File::open(path).map_err(|error| io_error(path, error))?;
    let mut magic = [0u8; 8];
    file.read_exact(&mut magic).map_err(io_error_unknown)?;
    if !is_run_magic(&magic) {
        return Ok((checkpoint::load_model(path)?, TextTokenizer::default()));
    }
    let (mut file, model_len, cursor_len, settings_len, magic) = open_validated_bundle(path)?;
    file.seek(SeekFrom::Start(32)).map_err(io_error_unknown)?;
    let model = checkpoint::decode_model_reader(&mut file, model_len)?;
    let cursor = LmBatchCursor::from_reader(&mut file, cursor_len).map_err(data_error)?;
    let settings_bytes = read_segment(&mut file, settings_len)?;
    cursor.tokenizer().validate().map_err(data_error)?;
    if model.config().vocab_size != cursor.tokenizer().vocab_size() {
        return Err(Error::Value(
            "run checkpoint model and tokenizer vocabularies do not match".into(),
        ));
    }
    let settings: RunSettings = serde_json::from_slice(&settings_bytes)
        .map_err(|error| Error::Value(format!("invalid run settings: {error}")))?;
    if settings.accumulation == 0
        || !settings_match_magic(&settings, cursor.batch_shuffle_config().is_some(), &magic)
        || !valid_device_spec(&settings.device)
        || !valid_tokenizer_settings(cursor.tokenizer(), settings.tokenizer_vocab_size)
        || settings
            .lr_schedule
            .as_ref()
            .is_some_and(|schedule| !schedule.structurally_valid())
        || !valid_pair_selector_settings(
            settings.pair_selector,
            &settings.device,
            settings.low_memory,
        )
    {
        return Err(Error::Value(
            "run checkpoint has invalid trainer settings".into(),
        ));
    }
    Ok((model, cursor.tokenizer().clone()))
}

fn open_validated_bundle(path: &Path) -> Result<(File, u64, u64, u64, [u8; 8])> {
    let mut file = File::open(path).map_err(|error| io_error(path, error))?;
    let file_len = file
        .metadata()
        .map_err(|error| io_error(path, error))?
        .len();
    if file_len < 32 + 8 {
        return Err(Error::Value("run checkpoint is truncated".into()));
    }
    let mut header = [0u8; 32];
    file.read_exact(&mut header).map_err(io_error_unknown)?;
    let magic: [u8; 8] = header[..8].try_into().unwrap();
    if !is_run_magic(&magic) {
        return Err(Error::Value("run checkpoint magic mismatch".into()));
    }
    let model_len = u64::from_le_bytes(header[8..16].try_into().unwrap());
    let cursor_len = u64::from_le_bytes(header[16..24].try_into().unwrap());
    let settings_len = u64::from_le_bytes(header[24..32].try_into().unwrap());
    if (magic == *SHUFFLE_MAGIC
        || magic == *CUDA_PAIR_PARTITIONED_MAGIC
        || magic == *CUDA_PAIR_PARTITIONED_SHUFFLE_MAGIC)
        && (cursor_len > MAX_SHUFFLE_CURSOR_BYTES as u64
            || settings_len > MAX_SHUFFLE_SETTINGS_BYTES)
    {
        return Err(Error::Value(
            "run checkpoint cursor or settings exceed the size limit".into(),
        ));
    }
    let expected_len = 32u64
        .checked_add(model_len)
        .and_then(|value| value.checked_add(cursor_len))
        .and_then(|value| value.checked_add(settings_len))
        .and_then(|value| value.checked_add(8))
        .ok_or_else(|| Error::Overflow("run checkpoint length overflows u64".into()))?;
    if expected_len != file_len {
        return Err(Error::Value(
            "run checkpoint has invalid payload lengths".into(),
        ));
    }
    file.seek(SeekFrom::Start(0)).map_err(io_error_unknown)?;
    let mut remaining = file_len - 8;
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut chunk = [0u8; 64 * 1024];
    while remaining > 0 {
        let count = usize::try_from(remaining.min(chunk.len() as u64)).unwrap();
        file.read_exact(&mut chunk[..count])
            .map_err(io_error_unknown)?;
        hash = fnv1a64_continue(hash, &chunk[..count]);
        remaining -= count as u64;
    }
    let mut checksum = [0u8; 8];
    file.read_exact(&mut checksum).map_err(io_error_unknown)?;
    if hash != u64::from_le_bytes(checksum) {
        return Err(Error::Value("run checkpoint checksum mismatch".into()));
    }
    Ok((file, model_len, cursor_len, settings_len, magic))
}

fn is_run_magic(magic: &[u8; 8]) -> bool {
    magic == MAGIC
        || magic == SCHEDULED_MAGIC
        || magic == CUDA_PAIR_SELECTOR_MAGIC
        || magic == SHUFFLE_MAGIC
        || magic == CUDA_PAIR_PARTITIONED_MAGIC
        || magic == CUDA_PAIR_PARTITIONED_SHUFFLE_MAGIC
}

fn run_magic(settings: &RunSettings, shuffled: bool) -> &'static [u8; 8] {
    if settings.pair_selector.is_partitioned() && shuffled {
        CUDA_PAIR_PARTITIONED_SHUFFLE_MAGIC
    } else if settings.pair_selector.is_partitioned() {
        CUDA_PAIR_PARTITIONED_MAGIC
    } else if shuffled {
        SHUFFLE_MAGIC
    } else if settings.pair_selector.uses_cuda() {
        CUDA_PAIR_SELECTOR_MAGIC
    } else if settings.lr_schedule.is_some() {
        SCHEDULED_MAGIC
    } else {
        MAGIC
    }
}

fn settings_match_magic(settings: &RunSettings, shuffled: bool, magic: &[u8; 8]) -> bool {
    if settings.pair_selector.is_partitioned() && shuffled {
        magic == CUDA_PAIR_PARTITIONED_SHUFFLE_MAGIC
    } else if settings.pair_selector.is_partitioned() {
        magic == CUDA_PAIR_PARTITIONED_MAGIC
    } else if shuffled {
        magic == SHUFFLE_MAGIC
    } else if settings.pair_selector.uses_cuda() {
        magic == CUDA_PAIR_SELECTOR_MAGIC
    } else if settings.lr_schedule.is_some() {
        magic == SCHEDULED_MAGIC
    } else {
        magic == MAGIC
    }
}

fn valid_pair_selector_settings(mode: PairSelectorMode, device: &str, low_memory: bool) -> bool {
    match mode {
        PairSelectorMode::Host => true,
        PairSelectorMode::CudaFp64 | PairSelectorMode::CudaFp64Partitioned => {
            device.starts_with("cuda:") && low_memory
        }
    }
}

fn read_segment(file: &mut File, length: u64) -> Result<Vec<u8>> {
    let length = usize::try_from(length)
        .map_err(|_| Error::Value("checkpoint segment exceeds usize".into()))?;
    let mut bytes = vec![0u8; length];
    file.read_exact(&mut bytes).map_err(io_error_unknown)?;
    Ok(bytes)
}

fn temporary_path(path: &Path, label: &str, sequence: u64) -> Result<PathBuf> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let file_name = path
        .file_name()
        .ok_or_else(|| Error::Value("checkpoint path must include a file name".into()))?;
    let mut name = file_name.to_os_string();
    name.push(format!(".{label}.{}.{}.tmp", std::process::id(), sequence));
    Ok(parent.join(name))
}

fn io_error(path: &Path, error: io::Error) -> Error {
    Error::Value(format!(
        "checkpoint I/O error at {}: {error}",
        path.display()
    ))
}

fn data_error(error: DataError) -> Error {
    Error::Value(format!("data cursor error: {error}"))
}

fn fnv1a64_continue(mut hash: u64, bytes: &[u8]) -> u64 {
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

struct FnvWriter<'a, W> {
    inner: &'a mut W,
    hash: u64,
    bytes: u64,
}

impl<'a, W> FnvWriter<'a, W> {
    fn new(inner: &'a mut W) -> Self {
        Self {
            inner,
            hash: 0xcbf2_9ce4_8422_2325_u64,
            bytes: 0,
        }
    }

    fn into_parts(self) -> (&'a mut W, u64, u64) {
        (self.inner, self.hash, self.bytes)
    }
}

impl<W: Write> Write for FnvWriter<'_, W> {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        let written = self.inner.write(buffer)?;
        self.hash = fnv1a64_continue(self.hash, &buffer[..written]);
        self.bytes = self
            .bytes
            .checked_add(written as u64)
            .ok_or_else(|| io::Error::other("run checkpoint output exceeds u64"))?;
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

fn io_error_unknown(error: io::Error) -> Error {
    Error::Value(format!("checkpoint I/O error: {error}"))
}
