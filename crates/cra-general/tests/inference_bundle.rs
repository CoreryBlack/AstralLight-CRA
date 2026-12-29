use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use cra_general::inference_checkpoint;
use cra_general::lm::{GeneralCraLm, generation::greedy_generate_low_memory};
use cra_general::train::{TrainConfig, Trainer};
use cra_general::{LmConfig, Tensor, TextTokenizer, init_lm};

fn directory() -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let sequence = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "cra-inference-{}-{nonce}-{sequence}",
        std::process::id()
    ));
    fs::create_dir(&dir).unwrap();
    dir
}

fn rehash(bytes: &mut [u8]) {
    let end = bytes.len() - 8;
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in &bytes[..end] {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    bytes[end..].copy_from_slice(&hash.to_le_bytes());
}

#[test]
fn bundle_round_trips_model_and_rejects_corruption_and_existing_output() {
    let dir = directory();
    let path = dir.join("model.bin");
    let config = LmConfig::new(256, 4, 2, 2, 8).unwrap();
    let model = GeneralCraLm::new(config, init_lm(&config, 42)).unwrap();
    let tokenizer = TextTokenizer::Byte;
    inference_checkpoint::save_new(&path, &model, &tokenizer).unwrap();
    let original = fs::read(&path).unwrap();
    let (loaded, loaded_tokenizer) = inference_checkpoint::load_any(&path).unwrap();
    assert_eq!(loaded.config(), model.config());
    assert_eq!(loaded.weights(), model.weights());
    assert_eq!(loaded_tokenizer, tokenizer);
    assert_eq!(
        greedy_generate_low_memory(&loaded, &[1, 2], 4, None).unwrap(),
        greedy_generate_low_memory(&model, &[1, 2], 4, None).unwrap()
    );
    assert!(inference_checkpoint::save_new(&path, &model, &tokenizer).is_err());
    assert_eq!(fs::read(&path).unwrap(), original);

    let mut malformed = model.clone();
    *malformed.weights_mut().tensor_mut("lm_head.bias").unwrap() = Tensor::zeros(vec![1]).unwrap();
    let invalid_output = dir.join("invalid.bin");
    assert!(inference_checkpoint::save_new(&invalid_output, &malformed, &tokenizer).is_err());
    assert!(!invalid_output.exists());

    let corrupted = dir.join("corrupted.bin");
    let mut bytes = original.clone();
    bytes[20] ^= 1;
    fs::write(&corrupted, &bytes).unwrap();
    assert!(
        inference_checkpoint::load(&corrupted)
            .unwrap_err()
            .to_string()
            .contains("checksum")
    );
    fs::write(&corrupted, &original[..original.len() - 1]).unwrap();
    assert!(inference_checkpoint::load(&corrupted).is_err());

    let mut invalid_dimensions = original.clone();
    invalid_dimensions[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
    rehash(&mut invalid_dimensions);
    fs::write(&corrupted, invalid_dimensions).unwrap();
    assert!(inference_checkpoint::load(&corrupted).is_err());

    let mut nonfinite = original.clone();
    let last_value = nonfinite.len() - 16;
    nonfinite[last_value..last_value + 8].copy_from_slice(&f64::NAN.to_bits().to_le_bytes());
    rehash(&mut nonfinite);
    fs::write(&corrupted, nonfinite).unwrap();
    assert!(inference_checkpoint::load(&corrupted).is_err());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn export_accepts_legacy_model_checkpoint_with_byte_tokenizer() {
    let dir = directory();
    let source = dir.join("trainer.bin");
    let bundle = dir.join("infer.bin");
    let config = LmConfig::new(256, 4, 1, 2, 8).unwrap();
    let model = GeneralCraLm::new(config, init_lm(&config, 29)).unwrap();
    let train_config = TrainConfig {
        lr: 0.001,
        beta1: 0.9,
        beta2: 0.999,
        epsilon: 1e-8,
        weight_decay: 0.0,
        max_grad_norm: 1.0,
    };
    Trainer::new(model.clone(), train_config)
        .unwrap()
        .save_checkpoint(&source)
        .unwrap();
    let (loaded, tokenizer) = inference_checkpoint::load_any(&source).unwrap();
    assert_eq!(loaded.weights(), model.weights());
    assert_eq!(tokenizer, TextTokenizer::Byte);
    let exported = Command::new(env!("CARGO_BIN_EXE_export-inference"))
        .args([source.to_str().unwrap(), bundle.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        exported.status.success(),
        "{}",
        String::from_utf8_lossy(&exported.stderr)
    );
    let (loaded, tokenizer) = inference_checkpoint::load(&bundle).unwrap();
    assert_eq!(loaded.weights(), model.weights());
    assert_eq!(tokenizer, TextTokenizer::Byte);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn export_cli_preserves_bpe_generation_and_evaluation() {
    let dir = directory();
    let corpus = dir.join("corpus.txt");
    let checkpoint = dir.join("train.bin");
    let bundle = dir.join("infer.bin");
    fs::write(&corpus, "你好世界 hello world\n你好世界 hello friend\n").unwrap();
    let train = Command::new(env!("CARGO_BIN_EXE_train-text"))
        .args([
            "--data",
            corpus.to_str().unwrap(),
            "--seq-len",
            "8",
            "--width",
            "4",
            "--tokenizer",
            "bpe",
            "--tokenizer-vocab-size",
            "280",
            "--steps",
            "1",
            "--checkpoint",
            checkpoint.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        train.status.success(),
        "{}",
        String::from_utf8_lossy(&train.stderr)
    );
    let export = Command::new(env!("CARGO_BIN_EXE_export-inference"))
        .args([checkpoint.to_str().unwrap(), bundle.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        export.status.success(),
        "{}",
        String::from_utf8_lossy(&export.stderr)
    );
    assert!(fs::metadata(&bundle).unwrap().len() < fs::metadata(&checkpoint).unwrap().len());
    let generate = |path: &PathBuf| {
        Command::new(env!("CARGO_BIN_EXE_generate-text"))
            .args([
                path.to_str().unwrap(),
                "你",
                "3",
                "--cached",
                "--sample",
                "--seed",
                "42",
                "--top-k",
                "5",
            ])
            .output()
            .unwrap()
    };
    let before = generate(&checkpoint);
    let after = generate(&bundle);
    assert!(
        before.status.success(),
        "{}",
        String::from_utf8_lossy(&before.stderr)
    );
    assert!(
        after.status.success(),
        "{}",
        String::from_utf8_lossy(&after.stderr)
    );
    assert_eq!(before.stdout, after.stdout);
    let streaming = Command::new(env!("CARGO_BIN_EXE_generate-text"))
        .args([
            bundle.to_str().unwrap(),
            "你",
            "3",
            "--cached",
            "--streaming-prefill",
            "--sample",
            "--seed",
            "42",
            "--top-k",
            "5",
        ])
        .output()
        .unwrap();
    assert!(
        streaming.status.success(),
        "{}",
        String::from_utf8_lossy(&streaming.stderr)
    );
    assert_eq!(after.stdout, streaming.stdout);
    let missing_cached = Command::new(env!("CARGO_BIN_EXE_generate-text"))
        .args([bundle.to_str().unwrap(), "你", "1", "--streaming-prefill"])
        .output()
        .unwrap();
    assert!(!missing_cached.status.success());
    assert!(String::from_utf8_lossy(&missing_cached.stderr).contains("requires --cached"));
    let resume = Command::new(env!("CARGO_BIN_EXE_train-text"))
        .args([
            "--data",
            corpus.to_str().unwrap(),
            "--resume",
            bundle.to_str().unwrap(),
            "--steps",
            "1",
        ])
        .output()
        .unwrap();
    assert!(
        !resume.status.success(),
        "inference bundles must not resume training"
    );
    let evaluate = |path: &PathBuf| {
        Command::new(env!("CARGO_BIN_EXE_eval-text"))
            .args([
                path.to_str().unwrap(),
                "--data",
                corpus.to_str().unwrap(),
                "--seq-len",
                "8",
                "--low-memory",
            ])
            .output()
            .unwrap()
    };
    let before = evaluate(&checkpoint);
    let after = evaluate(&bundle);
    assert!(
        before.status.success(),
        "{}",
        String::from_utf8_lossy(&before.stderr)
    );
    assert!(
        after.status.success(),
        "{}",
        String::from_utf8_lossy(&after.stderr)
    );
    assert_eq!(before.stdout, after.stdout);
    fs::remove_dir_all(dir).unwrap();
}
