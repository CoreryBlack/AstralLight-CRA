use std::fs;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use cra_general::data::{BatchConfig, LmBatchStream};
use cra_general::run_checkpoint;

#[test]
fn evaluation_rejects_pair_ptx_without_cuda_low_memory() {
    for options in [
        vec!["--trusted-pair-select-ptx", "kernel.ptx"],
        vec!["--low-memory", "--trusted-pair-select-ptx", "kernel.ptx"],
        vec![
            "--device",
            "cuda:0",
            "--trusted-pair-select-ptx",
            "kernel.ptx",
        ],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_eval-text"))
            .args(["unused-checkpoint", "--data", "unused-data"])
            .args(options)
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(
            String::from_utf8_lossy(&output.stderr)
                .contains("--trusted-pair-select-ptx requires --device cuda:N and --low-memory")
        );
    }
}

#[test]
fn evaluation_rejects_partitioned_selector_invalid_or_conflicting_flags() {
    let flag = "--trusted-pair-select-partitioned-ptx";
    for options in [
        vec![flag, "experimental.ptx"],
        vec!["--low-memory", flag, "experimental.ptx"],
        vec!["--device", "cuda:0", flag, "experimental.ptx"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_eval-text"))
            .args(["unused-checkpoint", "--data", "unused-data"])
            .args(options)
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains(
            "--trusted-pair-select-partitioned-ptx requires --device cuda:N and --low-memory"
        ));
    }
    let output = Command::new(env!("CARGO_BIN_EXE_eval-text"))
        .args([
            "unused-checkpoint",
            "--data",
            "unused-data",
            "--device",
            "cuda:0",
            "--low-memory",
            "--trusted-pair-select-ptx",
            "old.ptx",
            flag,
            "experimental.ptx",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("mutually exclusive"));
    let valid_flags = Command::new(env!("CARGO_BIN_EXE_eval-text"))
        .args([
            "unused-checkpoint",
            "--data",
            "unused-data",
            "--device",
            "cuda:0",
            "--low-memory",
            flag,
            "experimental.ptx",
        ])
        .output()
        .unwrap();
    assert!(!valid_flags.status.success());
    assert!(String::from_utf8_lossy(&valid_flags.stderr).contains("I/O error"));
}

#[test]
fn evaluates_separate_corpus_with_token_weighting_and_batch_limit() {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("cra-eval-{}-{nonce}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let train = dir.join("train.txt");
    let eval = dir.join("eval.jsonl");
    let checkpoint = dir.join("model.bin");
    fs::write(&train, "a small training corpus\n").unwrap();
    // The third invalid record must not be read when --max-batches is 2.
    fs::write(&eval, "{\"text\":\"abcd\"}\n{\"text\":\"ef\"}\n{bad\n").unwrap();
    let trained = Command::new(env!("CARGO_BIN_EXE_train-text"))
        .args([
            "--data",
            train.to_str().unwrap(),
            "--seq-len",
            "4",
            "--width",
            "2",
            "--steps",
            "1",
            "--checkpoint",
            checkpoint.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        trained.status.success(),
        "{}",
        String::from_utf8_lossy(&trained.stderr)
    );
    let (model, tokenizer) =
        run_checkpoint::load_inference_model_with_tokenizer(&checkpoint).unwrap();
    let stream = LmBatchStream::from_paths_with_tokenizer(
        [&eval],
        BatchConfig::new(1, 4).unwrap(),
        tokenizer,
    )
    .unwrap();
    let mut expected_nll = 0.0;
    let mut expected_count = 0;
    for batch in stream.take(2) {
        let batch = batch.unwrap();
        let loss = model
            .forward_low_memory(&batch)
            .unwrap()
            .next_token_loss()
            .unwrap();
        expected_nll += loss.mean * loss.supervised as f64;
        expected_count += loss.supervised;
    }
    let output = Command::new(env!("CARGO_BIN_EXE_eval-text"))
        .args([
            checkpoint.to_str().unwrap(),
            "--data",
            eval.to_str().unwrap(),
            "--seq-len",
            "4",
            "--max-batches",
            "2",
            "--low-memory",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout).unwrap();
    let parts: Vec<_> = text.split_whitespace().collect();
    assert_eq!(&parts[..4], ["batches", "2", "supervised", "4"]);
    assert_eq!(expected_count, 4);
    assert_eq!(parts[4], "mean_nll");
    let reported: f64 = parts[5].parse().unwrap();
    assert!(
        (reported - expected_nll / expected_count as f64).abs() < 1e-11,
        "reported={reported} expected={}",
        expected_nll / expected_count as f64
    );
    assert_eq!(parts[6], "perplexity");
    let perplexity: f64 = parts[7].parse().unwrap();
    assert!((perplexity - reported.exp()).abs() < 1e-8);

    let unlimited = Command::new(env!("CARGO_BIN_EXE_eval-text"))
        .args([
            checkpoint.to_str().unwrap(),
            "--data",
            eval.to_str().unwrap(),
            "--seq-len",
            "4",
        ])
        .output()
        .unwrap();
    assert!(
        !unlimited.status.success(),
        "unlimited evaluation must report invalid input"
    );
    fs::remove_dir_all(dir).unwrap();
}
