//! Opt-in partitioned pair-selector training and exact resume integration.
#![cfg(all(feature = "cuda", unix))]

use std::fs;
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

fn train(args: &[&str]) -> Output {
    let output = Command::new(env!("CARGO_BIN_EXE_train-text"))
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

#[test]
#[ignore = "requires a CUDA device and experimental partitioned selector PTX from the repository kernel"]
fn partitioned_selector_training_checkpoint_and_resume_are_exact() {
    let ptx = std::env::var("CRA_GPU_GENERAL_PAIR_SELECT_F64_PARTITIONED_PTX")
        .expect("experimental partitioned pair-selector PTX path");
    let ordinal = std::env::var("CRA_GPU_TEST_ORDINAL").unwrap_or_else(|_| "0".into());
    let device = format!("cuda:{ordinal}");
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "cra-cuda-partitioned-cli-{}-{nonce}",
        std::process::id()
    ));
    fs::create_dir(&dir).unwrap();
    let data = dir.join("corpus.txt");
    let full = dir.join("full.bin");
    let part = dir.join("part.bin");
    let resumed = dir.join("resumed.bin");
    fs::write(
        &data,
        "first training sentence\nsecond training sentence\nthird training sentence\n",
    )
    .unwrap();
    let data_path = data.to_str().unwrap();
    let ptx_path = ptx.as_str();

    train(&[
        "--data",
        data_path,
        "--device",
        &device,
        "--trusted-pair-select-partitioned-ptx",
        ptx_path,
        "--seq-len",
        "4",
        "--width",
        "2",
        "--low-memory",
        "--shuffle-buffer",
        "2",
        "--steps",
        "2",
        "--checkpoint",
        full.to_str().unwrap(),
    ]);
    train(&[
        "--data",
        data_path,
        "--device",
        &device,
        "--trusted-pair-select-partitioned-ptx",
        ptx_path,
        "--seq-len",
        "4",
        "--width",
        "2",
        "--low-memory",
        "--shuffle-buffer",
        "2",
        "--steps",
        "1",
        "--checkpoint",
        part.to_str().unwrap(),
    ]);
    assert_eq!(&fs::read(&part).unwrap()[..8], b"CRARUN07");

    let missing_ptx = Command::new(env!("CARGO_BIN_EXE_train-text"))
        .args([
            "--data",
            data_path,
            "--device",
            &device,
            "--seq-len",
            "4",
            "--low-memory",
            "--steps",
            "1",
            "--resume",
            part.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!missing_ptx.status.success());
    assert!(
        String::from_utf8_lossy(&missing_ptx.stderr)
            .contains("requires --trusted-pair-select-partitioned-ptx")
    );

    train(&[
        "--data",
        data_path,
        "--device",
        &device,
        "--trusted-pair-select-partitioned-ptx",
        ptx_path,
        "--seq-len",
        "4",
        "--low-memory",
        "--shuffle-buffer",
        "2",
        "--steps",
        "1",
        "--resume",
        part.to_str().unwrap(),
        "--checkpoint",
        resumed.to_str().unwrap(),
    ]);
    assert_eq!(fs::read(&full).unwrap(), fs::read(&resumed).unwrap());
    fs::remove_dir_all(dir).unwrap();
}
