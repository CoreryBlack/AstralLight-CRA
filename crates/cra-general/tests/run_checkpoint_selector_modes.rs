use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use cra_general::data::{
    BatchConfig, BatchShuffleConfig, LmBatchStream, TextTokenizer, TrainingBatchStream,
};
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
            "cra-pair-selector-run-checkpoint-{}-{nonce}-{sequence}",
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

fn partitioned_settings() -> RunSettings {
    RunSettings {
        accumulation: 1,
        device: "cuda:0".into(),
        low_memory: true,
        tokenizer_vocab_size: None,
        lr_schedule: None,
        pair_selector: PairSelectorMode::CudaFp64Partitioned,
    }
}

#[test]
fn partitioned_envelopes_reject_oversized_cursor_before_decoding() {
    let temp = TempDir::new();
    for magic in [b"CRARUN06", b"CRARUN07"] {
        let path = temp.0.join(std::str::from_utf8(magic).unwrap());
        let mut header = Vec::from(magic.as_slice());
        header.extend_from_slice(&0u64.to_le_bytes());
        header.extend_from_slice(&((256u64 * 1024 * 1024) + 1).to_le_bytes());
        header.extend_from_slice(&0u64.to_le_bytes());
        header.extend_from_slice(&0u64.to_le_bytes());
        fs::write(&path, header).unwrap();
        let error = match run_checkpoint::load(&path) {
            Ok(_) => panic!("oversized cursor was accepted"),
            Err(error) => error,
        };
        assert!(
            error.to_string().contains("exceed the size limit"),
            "{error}"
        );
    }
}

#[test]
fn partitioned_selector_envelopes_round_trip_with_the_matching_cursor_layout() {
    let temp = TempDir::new();
    let data = temp.0.join("corpus.txt");
    let ordered_checkpoint = temp.0.join("ordered.bin");
    let shuffled_checkpoint = temp.0.join("shuffled.bin");
    fs::write(&data, "abcdefghijk\nsecond document\nthird document\n").unwrap();
    let batch_config = BatchConfig::new(1, 4).unwrap();

    let mut ordered = LmBatchStream::from_path(&data, batch_config.clone()).unwrap();
    ordered.next().unwrap().unwrap();
    run_checkpoint::save(
        &trainer(),
        &ordered.cursor().unwrap(),
        partitioned_settings(),
        &ordered_checkpoint,
    )
    .unwrap();
    assert_eq!(&fs::read(&ordered_checkpoint).unwrap()[..8], b"CRARUN06");
    let (_, ordered_cursor, ordered_settings) = run_checkpoint::load(&ordered_checkpoint).unwrap();
    assert!(ordered_cursor.batch_shuffle_config().is_none());
    assert_eq!(
        ordered_settings.pair_selector,
        PairSelectorMode::CudaFp64Partitioned
    );
    assert!(run_checkpoint::load_model_with_tokenizer(&ordered_checkpoint).is_err());
    assert!(run_checkpoint::load_inference_model_with_tokenizer(&ordered_checkpoint).is_ok());

    let shuffle = BatchShuffleConfig {
        buffer_batches: 2,
        seed: 42,
    };
    let mut shuffled = TrainingBatchStream::from_paths_with_tokenizer(
        [&data],
        batch_config,
        TextTokenizer::Byte,
        Some(shuffle),
    )
    .unwrap();
    shuffled.next().unwrap().unwrap();
    run_checkpoint::save(
        &trainer(),
        &shuffled.cursor().unwrap(),
        partitioned_settings(),
        &shuffled_checkpoint,
    )
    .unwrap();
    assert_eq!(&fs::read(&shuffled_checkpoint).unwrap()[..8], b"CRARUN07");
    let (_, shuffled_cursor, shuffled_settings) =
        run_checkpoint::load(&shuffled_checkpoint).unwrap();
    assert_eq!(shuffled_cursor.batch_shuffle_config(), Some(shuffle));
    assert_eq!(
        shuffled_settings.pair_selector,
        PairSelectorMode::CudaFp64Partitioned
    );
    assert!(run_checkpoint::load_inference_model_with_tokenizer(&shuffled_checkpoint).is_ok());
}
