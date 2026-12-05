//! Checkpoint round-trip and resume equivalence.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use cra_general::lm::{GeneralCraLm, TokenBatch};
use cra_general::train::{TrainConfig, Trainer};
use cra_general::{LmConfig, Mask, init_lm};

static COUNTER: AtomicU64 = AtomicU64::new(0);

const VOCAB: usize = 8;
const WIDTH: usize = 8;
const SLOTS: usize = 1;
const PAIR_CAP: usize = 2;
const TOKENS: usize = 8;
const SEQUENCES: usize = 4;
const LR: f64 = 0.05;

fn temp_path(label: &str) -> PathBuf {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "cra-general-checkpoint-{}-{id}-{label}.bin",
        std::process::id()
    ))
}

fn model_config() -> LmConfig {
    LmConfig::new(VOCAB, WIDTH, SLOTS, PAIR_CAP, TOKENS).expect("model config")
}

fn train_config() -> TrainConfig {
    TrainConfig {
        lr: LR,
        beta1: 0.9,
        beta2: 0.95,
        epsilon: 1e-8,
        weight_decay: 0.0,
        max_grad_norm: 1.0,
    }
}

fn fresh_model(seed: u64) -> GeneralCraLm {
    let config = model_config();
    GeneralCraLm::new(config, init_lm(&config, seed)).expect("fresh model")
}

fn batch() -> TokenBatch {
    let mut ids = Vec::with_capacity(SEQUENCES * TOKENS);
    for offset in 0..SEQUENCES {
        for position in 0..TOKENS {
            ids.push(((offset + 3 * position) % VOCAB) as i64);
        }
    }
    let shape = vec![SEQUENCES, TOKENS];
    let mask = Mask::new(shape.clone(), vec![true; ids.len()]).expect("all-true mask");
    TokenBatch::from_i64(shape, ids, Some(mask)).expect("batch")
}

#[test]
fn checkpoint_round_trip_and_resume_match_bit_for_bit() {
    let path = temp_path("resume");
    let batch = batch();
    let mut original = Trainer::new(fresh_model(0), train_config()).expect("trainer");
    for _ in 0..6 {
        original.train_step(&batch, LR).expect("warm-up step");
    }
    original.save_checkpoint(&path).expect("save checkpoint");

    let mut resumed = Trainer::load_checkpoint(&path).expect("load checkpoint");
    assert_eq!(
        original.model().weights(),
        resumed.model().weights(),
        "loaded weights must match the saved weights"
    );

    for expected_step in 7..=10 {
        let left = original.train_step(&batch, LR).expect("original step");
        let right = resumed.train_step(&batch, LR).expect("resumed step");
        assert_eq!(left.step, expected_step);
        assert_eq!(right.step, expected_step);
        assert_eq!(
            left.loss.to_bits(),
            right.loss.to_bits(),
            "step {expected_step} loss differs after resume"
        );
        assert_eq!(
            left.grad_norm.to_bits(),
            right.grad_norm.to_bits(),
            "step {expected_step} gradient norm differs after resume"
        );
        assert_eq!(
            left.clipping_scale.to_bits(),
            right.clipping_scale.to_bits(),
            "step {expected_step} clipping scale differs after resume"
        );
    }
    assert_eq!(
        original.model().weights(),
        resumed.model().weights(),
        "weights after resumed training must match"
    );

    let _ = fs::remove_file(&path);
}

#[test]
fn checkpoint_rejects_checksum_and_truncation() {
    let path = temp_path("corrupt");
    let corrupt = temp_path("corrupt-copy");
    let truncated = temp_path("truncated");
    let batch = batch();
    let mut trainer = Trainer::new(fresh_model(1), train_config()).expect("trainer");
    trainer.train_step(&batch, LR).expect("step");
    trainer.save_checkpoint(&path).expect("save checkpoint");

    let mut bytes = fs::read(&path).expect("read checkpoint");
    let last = bytes.len() - 1;
    bytes[last] ^= 0xFF;
    fs::write(&corrupt, &bytes).expect("write corrupt checkpoint");
    let error = Trainer::load_checkpoint(&corrupt).expect_err("checksum must fail");
    assert!(
        error.to_string().contains("checksum"),
        "unexpected checksum error: {error}"
    );

    fs::write(&truncated, &bytes[..10]).expect("write truncated checkpoint");
    let error = Trainer::load_checkpoint(&truncated).expect_err("truncation must fail");
    assert!(
        error.to_string().contains("truncated"),
        "unexpected truncation error: {error}"
    );

    let _ = fs::remove_file(&path);
    let _ = fs::remove_file(&corrupt);
    let _ = fs::remove_file(&truncated);
}
