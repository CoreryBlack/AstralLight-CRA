use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use cra_general::data::{BatchConfig, LmBatchCursor, LmBatchStream};
use cra_general::lm::GeneralCraLm;
use cra_general::run_checkpoint;
use cra_general::train::{TrainConfig, Trainer};
use cra_general::{LmConfig, init_lm};

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let sequence = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "cra-cursor-{}-{nonce}-{sequence}",
            std::process::id()
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn trainer() -> Trainer {
    let config = LmConfig::new(256, 2, 1, 2, 4).unwrap();
    let model = GeneralCraLm::new(config, init_lm(&config, 4)).unwrap();
    Trainer::new(
        model,
        TrainConfig {
            lr: 0.001,
            beta1: 0.9,
            beta2: 0.95,
            epsilon: 1e-8,
            weight_decay: 0.01,
            max_grad_norm: 1.0,
        },
    )
    .unwrap()
}

#[test]
fn cursor_round_trip_resumes_exact_remaining_batches() {
    let temp = TempDir::new();
    let first = temp.0.join("first.txt");
    let second = temp.0.join("second.txt");
    fs::write(&first, "abcdefghijk\nxy\n").unwrap();
    fs::write(&second, "0123456789\nlast\n").unwrap();
    let config = BatchConfig::new(2, 4).unwrap();
    let mut uninterrupted = LmBatchStream::from_paths([&first, &second], config.clone()).unwrap();
    uninterrupted.next().unwrap().unwrap();
    let cursor = uninterrupted.cursor().unwrap();
    assert_eq!(cursor.yielded_batches(), 1);
    let encoded = cursor.to_bytes().unwrap();
    let cursor = LmBatchCursor::from_bytes(&encoded).unwrap();
    let expected: Vec<_> = uninterrupted.map(Result::unwrap).collect();
    let mut resumed = LmBatchStream::resume_with(cursor, [&first, &second], &config).unwrap();
    let actual: Vec<_> = resumed.by_ref().map(Result::unwrap).collect();
    assert_eq!(actual, expected);
    assert_eq!(resumed.yielded_batches(), 1 + actual.len() as u64);
}

#[test]
fn cursor_rejects_changed_sources_and_mismatched_stream_contract() {
    let temp = TempDir::new();
    let path = temp.0.join("corpus.txt");
    fs::write(&path, "abcdefghijk\nsecond document\n").unwrap();
    let config = BatchConfig::new(1, 4).unwrap();
    let mut stream = LmBatchStream::from_path(&path, config.clone()).unwrap();
    stream.next().unwrap().unwrap();
    let cursor = stream.cursor().unwrap();
    assert!(
        LmBatchStream::resume_with(cursor.clone(), [&path], &BatchConfig::new(2, 4).unwrap())
            .is_err()
    );
    fs::write(&path, "abcdefghijk changed\nsecond document\n").unwrap();
    assert!(LmBatchStream::from_cursor(cursor).is_err());
}

#[test]
fn combined_checkpoint_keeps_model_optimizer_and_cursor_in_one_file() {
    let temp = TempDir::new();
    let corpus = temp.0.join("corpus.txt");
    let checkpoint = temp.0.join("run.bin");
    fs::write(&corpus, "abcdefghijk\nsecond document\n").unwrap();
    let config = BatchConfig::new(1, 4).unwrap();
    let mut stream = LmBatchStream::from_path(&corpus, config).unwrap();
    let first = stream.next().unwrap().unwrap();
    let mut model = trainer();
    model.train_step(&first, 0.001).unwrap();
    let cursor = stream.cursor().unwrap();
    run_checkpoint::save(
        &model,
        &cursor,
        run_checkpoint::RunSettings {
            accumulation: 1,
            device: "cpu".to_owned(),
            low_memory: false,
            tokenizer_vocab_size: None,
            lr_schedule: None,
            pair_selector: run_checkpoint::PairSelectorMode::Host,
        },
        &checkpoint,
    )
    .unwrap();
    assert_eq!(&fs::read(&checkpoint).unwrap()[..8], b"CRARUN02");

    let (resumed_model, cursor, settings) = run_checkpoint::load(&checkpoint).unwrap();
    assert_eq!(settings.accumulation, 1);
    assert_eq!(settings.device, "cpu");
    assert!(!settings.low_memory);
    let expected_model = temp.0.join("expected-model.bin");
    let actual_model = temp.0.join("actual-model.bin");
    model.save_checkpoint(&expected_model).unwrap();
    resumed_model.save_checkpoint(&actual_model).unwrap();
    assert_eq!(
        fs::read(expected_model).unwrap(),
        fs::read(actual_model).unwrap()
    );
    let expected: Vec<_> = stream.map(Result::unwrap).collect();
    let mut resumed = LmBatchStream::from_cursor(cursor).unwrap();
    let actual: Vec<_> = resumed.by_ref().map(Result::unwrap).collect();
    assert_eq!(actual, expected);
    assert_eq!(resumed.yielded_batches(), 1 + actual.len() as u64);
    assert!(run_checkpoint::load_model(&checkpoint).is_ok());
}

#[test]
fn cursor_file_detects_corruption() {
    let temp = TempDir::new();
    let corpus = temp.0.join("corpus.txt");
    let cursor_path = temp.0.join("stream.cursor");
    fs::write(&corpus, "abcdef\n").unwrap();
    let mut stream = LmBatchStream::from_path(&corpus, BatchConfig::new(1, 4).unwrap()).unwrap();
    stream.next().unwrap().unwrap();
    stream.cursor().unwrap().save_to(&cursor_path).unwrap();
    let mut bytes = fs::read(&cursor_path).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(&cursor_path, bytes).unwrap();
    assert!(LmBatchCursor::load_from(&cursor_path).is_err());
}

#[test]
fn run_checkpoint_detects_corruption_before_resume_or_inference() {
    let temp = TempDir::new();
    let corpus = temp.0.join("corpus.txt");
    let checkpoint = temp.0.join("run.bin");
    let corrupted = temp.0.join("run-corrupted.bin");
    fs::write(&corpus, "abcdefghijk\nsecond document\n").unwrap();
    let mut stream = LmBatchStream::from_path(&corpus, BatchConfig::new(1, 4).unwrap()).unwrap();
    stream.next().unwrap().unwrap();
    run_checkpoint::save(
        &trainer(),
        &stream.cursor().unwrap(),
        run_checkpoint::RunSettings {
            accumulation: 1,
            device: "cpu".to_owned(),
            low_memory: false,
            tokenizer_vocab_size: None,
            lr_schedule: None,
            pair_selector: run_checkpoint::PairSelectorMode::Host,
        },
        &checkpoint,
    )
    .unwrap();

    let mut bytes = fs::read(&checkpoint).unwrap();
    let corrupt_at = bytes.len() / 2;
    bytes[corrupt_at] ^= 1;
    fs::write(&corrupted, bytes).unwrap();
    assert!(run_checkpoint::load(&corrupted).is_err());
    assert!(run_checkpoint::load_model(&corrupted).is_err());
}
