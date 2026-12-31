use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use cra_general::data::{
    BatchConfig, BatchShuffleConfig, MAX_SHUFFLE_BUFFER_BATCHES, TextTokenizer, TrainingBatchStream,
};
use cra_general::error::Error;
use cra_general::lm::GeneralCraLm;
use cra_general::run_checkpoint::{self, PairSelectorMode, RunSettings};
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
            "cra-shuffle-training-{}-{nonce}-{sequence}",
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
    let config = LmConfig::new(256, 2, 1, 2, 2).unwrap();
    let model = GeneralCraLm::new(config, init_lm(&config, 18)).unwrap();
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

fn corpus(path: &PathBuf, count: usize) {
    let contents = (0..count)
        .map(|index| {
            let byte = b'!' + u8::try_from(index).unwrap();
            format!("{}{}\n", char::from(byte), char::from(byte))
        })
        .collect::<String>();
    fs::write(path, contents).unwrap();
}

fn wide_corpus(path: &PathBuf, count: usize, document_bytes: usize) {
    let document = "a".repeat(document_bytes);
    let contents = std::iter::repeat_n(document, count)
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(path, contents).unwrap();
}

fn shuffle_config() -> BatchShuffleConfig {
    BatchShuffleConfig {
        buffer_batches: 3,
        seed: 2_026,
    }
}

fn run_updates(
    trainer: &mut Trainer,
    stream: &mut TrainingBatchStream,
    steps: usize,
    accumulation: usize,
) {
    for _ in 0..steps {
        let batches = stream
            .by_ref()
            .take(accumulation)
            .map(|batch| batch.map_err(|error| Error::Value(error.to_string())));
        trainer
            .train_accumulated_stream(batches, 0.001, false)
            .unwrap();
    }
}

fn settings() -> RunSettings {
    RunSettings {
        accumulation: 2,
        device: "cpu".into(),
        low_memory: false,
        tokenizer_vocab_size: None,
        lr_schedule: None,
        pair_selector: PairSelectorMode::Host,
    }
}

#[test]
fn shuffled_resume_matches_continuous_training_across_accumulated_epoch_boundaries() {
    let temp = TempDir::new();
    let data = temp.0.join("corpus.txt");
    corpus(&data, 5);
    let batch_config = BatchConfig::new(1, 2).unwrap();
    let shuffle = shuffle_config();
    let make_stream = || {
        TrainingBatchStream::from_paths_with_tokenizer(
            [&data],
            batch_config.clone(),
            TextTokenizer::Byte,
            Some(shuffle),
        )
        .unwrap()
    };

    let mut continuous_trainer = trainer();
    let mut continuous_stream = make_stream();
    run_updates(&mut continuous_trainer, &mut continuous_stream, 6, 2);
    let continuous_final = temp.0.join("continuous.bin");
    run_checkpoint::save(
        &continuous_trainer,
        &continuous_stream.cursor().unwrap(),
        settings(),
        &continuous_final,
    )
    .unwrap();

    let mut interrupted_trainer = trainer();
    let mut interrupted_stream = make_stream();
    run_updates(&mut interrupted_trainer, &mut interrupted_stream, 2, 2);
    let midrun = temp.0.join("midrun.bin");
    run_checkpoint::save(
        &interrupted_trainer,
        &interrupted_stream.cursor().unwrap(),
        settings(),
        &midrun,
    )
    .unwrap();
    assert_eq!(&fs::read(&midrun).unwrap()[..8], b"CRARUN05");

    let (mut resumed_trainer, cursor, saved_settings) = run_checkpoint::load(&midrun).unwrap();
    assert_eq!(saved_settings.accumulation, 2);
    assert_eq!(cursor.batch_shuffle_config(), Some(shuffle));
    let mut resumed_stream =
        TrainingBatchStream::resume_with(cursor, [&data], &batch_config, Some(shuffle)).unwrap();
    run_updates(&mut resumed_trainer, &mut resumed_stream, 4, 2);
    let resumed_final = temp.0.join("resumed.bin");
    run_checkpoint::save(
        &resumed_trainer,
        &resumed_stream.cursor().unwrap(),
        saved_settings,
        &resumed_final,
    )
    .unwrap();

    assert_eq!(
        fs::read(continuous_final).unwrap(),
        fs::read(resumed_final).unwrap()
    );
}

#[test]
fn prefetch_error_aborts_accumulated_step_without_optimizer_commit() {
    let temp = TempDir::new();
    let data = temp.0.join("invalid-utf8.txt");
    fs::write(&data, b"!!\n@@\n##\n\xff\n").unwrap();
    let config = BatchConfig::new(1, 2).unwrap();
    let mut stream = TrainingBatchStream::from_paths_with_tokenizer(
        [&data],
        config,
        TextTokenizer::Byte,
        Some(BatchShuffleConfig {
            buffer_batches: 1,
            seed: 5,
        }),
    )
    .unwrap();
    let mut trainer = trainer();
    let before = temp.0.join("before.bin");
    trainer.save_checkpoint(&before).unwrap();
    let batches = (0..3).map(|_| {
        stream
            .next()
            .expect("source error should be yielded during accumulation")
            .map_err(|error| Error::Value(error.to_string()))
    });
    assert!(
        trainer
            .train_accumulated_stream(batches, 0.001, false)
            .is_err()
    );
    assert_eq!(trainer.step_count(), 0);
    let after = temp.0.join("after.bin");
    trainer.save_checkpoint(&after).unwrap();
    assert_eq!(fs::read(before).unwrap(), fs::read(after).unwrap());
    assert!(stream.cursor().is_err());
}

#[test]
fn maximum_batch_count_buffer_saves_loads_and_resumes() {
    let temp = TempDir::new();
    let data = temp.0.join("many-docs.txt");
    let checkpoint = temp.0.join("maximum-buffer.bin");
    fs::write(&data, "!!\n".repeat(MAX_SHUFFLE_BUFFER_BATCHES + 1)).unwrap();
    let batch_config = BatchConfig::new(1, 2).unwrap();
    let shuffle = BatchShuffleConfig {
        buffer_batches: MAX_SHUFFLE_BUFFER_BATCHES,
        seed: 4,
    };
    let mut stream = TrainingBatchStream::from_paths_with_tokenizer(
        [&data],
        batch_config.clone(),
        TextTokenizer::Byte,
        Some(shuffle),
    )
    .unwrap();
    let first = stream.next().unwrap().unwrap();
    let mut model = trainer();
    model.train_step(&first, 0.001).unwrap();
    let cursor = stream.cursor().unwrap();
    run_checkpoint::save(&model, &cursor, settings(), &checkpoint).unwrap();
    let (resumed_model, cursor, _) = run_checkpoint::load(&checkpoint).unwrap();
    assert_eq!(cursor.batch_shuffle_config(), Some(shuffle));
    let mut resumed =
        TrainingBatchStream::resume_with(cursor, [&data], &batch_config, Some(shuffle)).unwrap();
    assert_eq!(
        stream.next().unwrap().unwrap(),
        resumed.next().unwrap().unwrap()
    );
    assert_eq!(model.step_count(), resumed_model.step_count());
}

#[test]
fn maximum_raw_shuffle_buffer_saves_loads_and_resumes() {
    let temp = TempDir::new();
    let data = temp.0.join("wide-corpus.txt");
    let checkpoint = temp.0.join("maximum-raw-buffer.bin");
    const SEQ_LEN: usize = 1_799;
    wide_corpus(&data, MAX_SHUFFLE_BUFFER_BATCHES + 1, SEQ_LEN);
    let batch_config = BatchConfig::new(1, SEQ_LEN).unwrap();
    let shuffle = BatchShuffleConfig {
        buffer_batches: MAX_SHUFFLE_BUFFER_BATCHES,
        seed: 73,
    };
    shuffle.validate(&batch_config).unwrap();
    let mut stream = TrainingBatchStream::from_paths_with_tokenizer(
        [&data],
        batch_config.clone(),
        TextTokenizer::Byte,
        Some(shuffle),
    )
    .unwrap();
    stream.next().unwrap().unwrap();
    let cursor = stream.cursor().unwrap();
    run_checkpoint::save(&trainer(), &cursor, settings(), &checkpoint).unwrap();

    let (_, cursor, _) = run_checkpoint::load(&checkpoint).unwrap();
    let mut resumed =
        TrainingBatchStream::resume_with(cursor, [&data], &batch_config, Some(shuffle)).unwrap();
    assert_eq!(
        stream.next().unwrap().unwrap(),
        resumed.next().unwrap().unwrap()
    );
}

#[test]
fn streaming_checkpoint_write_failure_removes_temporary_file() {
    let temp = TempDir::new();
    let data = temp.0.join("corpus.txt");
    corpus(&data, 8);
    let destination = temp.0.join("existing-directory");
    fs::create_dir(&destination).unwrap();
    fs::write(destination.join("keep.txt"), "keep").unwrap();

    let mut stream = TrainingBatchStream::from_paths_with_tokenizer(
        [&data],
        BatchConfig::new(1, 2).unwrap(),
        TextTokenizer::Byte,
        Some(shuffle_config()),
    )
    .unwrap();
    stream.next().unwrap().unwrap();
    let cursor = stream.cursor().unwrap();
    assert!(run_checkpoint::save(&trainer(), &cursor, settings(), &destination).is_err());
    assert!(destination.is_dir());
    assert_eq!(fs::read(destination.join("keep.txt")).unwrap(), b"keep");
    let leftovers = fs::read_dir(&temp.0)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .filter(|name| {
            name.to_string_lossy()
                .starts_with("existing-directory.run.")
        })
        .collect::<Vec<_>>();
    assert!(
        leftovers.is_empty(),
        "temporary checkpoint leaked: {leftovers:?}"
    );
}

fn train_text(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_train-text"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn shuffled_cli_resume_reuses_omitted_config_and_checks_explicit_values() {
    let temp = TempDir::new();
    let data = temp.0.join("corpus.txt");
    let checkpoint = temp.0.join("run.bin");
    corpus(&data, 8);
    let data = data.to_str().unwrap();
    let checkpoint = checkpoint.to_str().unwrap();
    let initial = train_text(&[
        "--data",
        data,
        "--seq-len",
        "2",
        "--steps",
        "1",
        "--shuffle-buffer",
        "3",
        "--seed",
        "2026",
        "--checkpoint",
        checkpoint,
    ]);
    assert!(
        initial.status.success(),
        "{}",
        String::from_utf8_lossy(&initial.stderr)
    );

    let resumed = train_text(&[
        "--data",
        data,
        "--seq-len",
        "2",
        "--steps",
        "1",
        "--resume",
        checkpoint,
    ]);
    assert!(
        resumed.status.success(),
        "{}",
        String::from_utf8_lossy(&resumed.stderr)
    );

    let wrong_buffer = train_text(&[
        "--data",
        data,
        "--seq-len",
        "2",
        "--steps",
        "1",
        "--shuffle-buffer",
        "4",
        "--resume",
        checkpoint,
    ]);
    assert!(!wrong_buffer.status.success());

    let wrong_seed = train_text(&[
        "--data",
        data,
        "--seq-len",
        "2",
        "--steps",
        "1",
        "--seed",
        "8",
        "--resume",
        checkpoint,
    ]);
    assert!(!wrong_seed.status.success());
}
