//! Explicit device acceptance for experimental selector inference routing.
#![cfg(all(feature = "cuda", unix))]

use std::fs;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

#[test]
#[ignore = "requires CUDA and CRA_GPU_GENERAL_PAIR_SELECT_F64_PARTITIONED_PTX"]
fn partitioned_generation_and_evaluation_match_default_selector() {
    let ptx = std::env::var("CRA_GPU_GENERAL_PAIR_SELECT_F64_PARTITIONED_PTX")
        .expect("trusted experimental selector PTX path");
    let device = format!(
        "cuda:{}",
        std::env::var("CRA_GPU_TEST_ORDINAL").unwrap_or_else(|_| "0".into())
    );
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "cra-partitioned-infer-{}-{nonce}",
        std::process::id()
    ));
    fs::create_dir(&dir).unwrap();
    let corpus = dir.join("corpus.txt");
    let checkpoint = dir.join("model.bin");
    fs::write(
        &corpus,
        "a small corpus for training\na separate short sentence\n",
    )
    .unwrap();
    let trained = Command::new(env!("CARGO_BIN_EXE_train-text"))
        .args([
            "--data",
            corpus.to_str().unwrap(),
            "--seq-len",
            "8",
            "--width",
            "4",
            "--pairs",
            "2",
            "--low-memory",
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
    // The experimental PTX is built from a translation unit that contains
    // both the original selector entrypoint and the partitioned entrypoint.
    let generate = |flag: &str| {
        let result = Command::new(env!("CARGO_BIN_EXE_generate-text"))
            .args([
                checkpoint.to_str().unwrap(),
                "hi",
                "3",
                "--device",
                &device,
                "--low-memory",
                flag,
                &ptx,
            ])
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        result.stdout
    };
    assert_eq!(
        generate("--trusted-pair-select-ptx"),
        generate("--trusted-pair-select-partitioned-ptx")
    );
    let evaluate = |flag: &str| {
        let result = Command::new(env!("CARGO_BIN_EXE_eval-text"))
            .args([
                checkpoint.to_str().unwrap(),
                "--data",
                corpus.to_str().unwrap(),
                "--seq-len",
                "8",
                "--device",
                &device,
                "--low-memory",
                flag,
                &ptx,
            ])
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        result.stdout
    };
    assert_eq!(
        evaluate("--trusted-pair-select-ptx"),
        evaluate("--trusted-pair-select-partitioned-ptx")
    );
    fs::remove_dir_all(dir).unwrap();
}
