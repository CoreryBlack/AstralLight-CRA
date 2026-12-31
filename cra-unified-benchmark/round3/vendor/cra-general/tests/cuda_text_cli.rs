//! End-to-end CUDA optimizer checkpoint/resume and CPU inference test.
#![cfg(all(feature = "cuda", unix))]

use std::fs;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

#[test]
#[ignore = "requires a CUDA device"]
fn cuda_sampling_repeats_with_seed_and_top_one_matches_greedy() {
    let ordinal = std::env::var("CRA_GPU_TEST_ORDINAL").unwrap_or_else(|_| "0".into());
    let device = format!("cuda:{ordinal}");
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir =
        std::env::temp_dir().join(format!("cra-cuda-sampling-{}-{nonce}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let data = dir.join("corpus.txt");
    let checkpoint = dir.join("model.bin");
    let bundle = dir.join("inference.bin");
    fs::write(&data, "a sentence for training\nanother example\n").unwrap();
    let trained = Command::new(env!("CARGO_BIN_EXE_train-text"))
        .args([
            "--data",
            data.to_str().unwrap(),
            "--seq-len",
            "8",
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
    let exported = Command::new(env!("CARGO_BIN_EXE_export-inference"))
        .args([checkpoint.to_str().unwrap(), bundle.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        exported.status.success(),
        "{}",
        String::from_utf8_lossy(&exported.stderr)
    );
    let generate = |path: &std::path::Path, extra: &[&str]| {
        let result = Command::new(env!("CARGO_BIN_EXE_generate-text"))
            .args([
                path.to_str().unwrap(),
                "hi",
                "3",
                "--device",
                &device,
                "--low-memory",
            ])
            .args(extra)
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
        generate(&checkpoint, &[]),
        generate(&checkpoint, &["--sample", "--top-k", "1", "--seed", "42"])
    );
    let args = [
        "--sample",
        "--top-k",
        "5",
        "--temperature",
        "0.8",
        "--seed",
        "42",
    ];
    assert_eq!(generate(&checkpoint, &args), generate(&checkpoint, &args));
    assert_eq!(generate(&checkpoint, &args), generate(&bundle, &args));
    fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "requires a CUDA device and CRA_GPU_GENERAL_ADAMW_PTX built from the trusted repository kernel"]
fn cuda_adamw_resume_matches_uninterrupted_and_generates_on_cpu() {
    let ptx = std::env::var("CRA_GPU_GENERAL_ADAMW_PTX").expect("trusted AdamW PTX path");
    let ordinal = std::env::var("CRA_GPU_TEST_ORDINAL").unwrap_or_else(|_| "0".into());
    let device = format!("cuda:{ordinal}");
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("cra-cuda-cli-{}-{nonce}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let data = dir.join("corpus.txt");
    let full = dir.join("full.bin");
    let part = dir.join("part.bin");
    let resume = dir.join("resume.bin");
    let host_optimizer = dir.join("host-optimizer.bin");
    fs::write(&data, "hello world\nanother sentence\n").unwrap();
    let path = data.to_str().unwrap();
    let invoke = |args: &[&str]| {
        let result = Command::new(env!("CARGO_BIN_EXE_train-text"))
            .args(args)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
    };
    invoke(&[
        "--data",
        path,
        "--device",
        &device,
        "--trusted-adamw-ptx",
        &ptx,
        "--seq-len",
        "4",
        "--width",
        "2",
        "--low-memory",
        "--steps",
        "2",
        "--accumulation",
        "2",
        "--lr-schedule",
        "cosine",
        "--schedule-steps",
        "4",
        "--warmup-steps",
        "1",
        "--min-lr",
        "0.001",
        "--checkpoint",
        full.to_str().unwrap(),
    ]);
    invoke(&[
        "--data",
        path,
        "--device",
        &device,
        "--trusted-adamw-ptx",
        &ptx,
        "--seq-len",
        "4",
        "--width",
        "2",
        "--low-memory",
        "--steps",
        "1",
        "--accumulation",
        "2",
        "--lr-schedule",
        "cosine",
        "--schedule-steps",
        "4",
        "--warmup-steps",
        "1",
        "--min-lr",
        "0.001",
        "--checkpoint",
        part.to_str().unwrap(),
    ]);
    invoke(&[
        "--data",
        path,
        "--device",
        &device,
        "--trusted-adamw-ptx",
        &ptx,
        "--seq-len",
        "4",
        "--low-memory",
        "--steps",
        "1",
        "--accumulation",
        "2",
        "--lr-schedule",
        "cosine",
        "--schedule-steps",
        "4",
        "--warmup-steps",
        "1",
        "--min-lr",
        "0.001",
        "--resume",
        part.to_str().unwrap(),
        "--checkpoint",
        resume.to_str().unwrap(),
    ]);
    assert_eq!(fs::read(&full).unwrap(), fs::read(&resume).unwrap());
    let missing_ptx = Command::new(env!("CARGO_BIN_EXE_train-text"))
        .args([
            "--data",
            path,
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
    assert!(
        !missing_ptx.status.success(),
        "device checkpoint must not resume as host AdamW"
    );
    invoke(&[
        "--data",
        path,
        "--device",
        &device,
        "--seq-len",
        "4",
        "--width",
        "2",
        "--low-memory",
        "--steps",
        "1",
        "--checkpoint",
        host_optimizer.to_str().unwrap(),
    ]);
    let incompatible = Command::new(env!("CARGO_BIN_EXE_train-text"))
        .args([
            "--data",
            path,
            "--device",
            &device,
            "--trusted-adamw-ptx",
            &ptx,
            "--seq-len",
            "4",
            "--low-memory",
            "--steps",
            "1",
            "--resume",
            host_optimizer.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        !incompatible.status.success(),
        "host checkpoint must not silently ignore explicit CUDA optimizer"
    );
    assert!(String::from_utf8_lossy(&incompatible.stderr).contains("explicit migration"));
    let generated = Command::new(env!("CARGO_BIN_EXE_generate-text"))
        .args([full.to_str().unwrap(), "hi", "1"])
        .output()
        .unwrap();
    assert!(
        generated.status.success(),
        "{}",
        String::from_utf8_lossy(&generated.stderr)
    );
    assert_eq!(generated.stdout.len(), 3);
    assert_eq!(&generated.stdout[..2], b"hi");
    fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "requires a CUDA device and CRA_GPU_GENERAL_PAIR_SELECT_F64_PTX built from the trusted repository kernel"]
fn cuda_pair_selector_train_resume_generate_and_eval() {
    let ptx = std::env::var("CRA_GPU_GENERAL_PAIR_SELECT_F64_PTX")
        .expect("trusted FP64 pair-selector PTX path");
    let ordinal = std::env::var("CRA_GPU_TEST_ORDINAL").unwrap_or_else(|_| "0".into());
    let device = format!("cuda:{ordinal}");
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir =
        std::env::temp_dir().join(format!("cra-cuda-pair-cli-{}-{nonce}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let data = dir.join("corpus.txt");
    let full = dir.join("full.bin");
    let part = dir.join("part.bin");
    let resumed = dir.join("resumed.bin");
    fs::write(&data, "hello world\nanother sentence\n").unwrap();
    let data_path = data.to_str().unwrap();
    let invoke = |args: &[&str]| {
        let result = Command::new(env!("CARGO_BIN_EXE_train-text"))
            .args(args)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
    };
    invoke(&[
        "--data",
        data_path,
        "--device",
        &device,
        "--trusted-pair-select-ptx",
        &ptx,
        "--seq-len",
        "4",
        "--width",
        "2",
        "--low-memory",
        "--steps",
        "2",
        "--checkpoint",
        full.to_str().unwrap(),
    ]);
    invoke(&[
        "--data",
        data_path,
        "--device",
        &device,
        "--trusted-pair-select-ptx",
        &ptx,
        "--seq-len",
        "4",
        "--width",
        "2",
        "--low-memory",
        "--steps",
        "1",
        "--checkpoint",
        part.to_str().unwrap(),
    ]);
    let no_ptx = Command::new(env!("CARGO_BIN_EXE_train-text"))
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
    assert!(!no_ptx.status.success());
    assert!(String::from_utf8_lossy(&no_ptx.stderr).contains("requires --trusted-pair-select-ptx"));

    invoke(&[
        "--data",
        data_path,
        "--device",
        &device,
        "--trusted-pair-select-ptx",
        &ptx,
        "--seq-len",
        "4",
        "--low-memory",
        "--steps",
        "1",
        "--resume",
        part.to_str().unwrap(),
        "--checkpoint",
        resumed.to_str().unwrap(),
    ]);
    assert_eq!(fs::read(&full).unwrap(), fs::read(&resumed).unwrap());
    assert_eq!(&fs::read(&full).unwrap()[..8], b"CRARUN04");

    let generated = Command::new(env!("CARGO_BIN_EXE_generate-text"))
        .args([
            full.to_str().unwrap(),
            "hi",
            "1",
            "--device",
            &device,
            "--low-memory",
            "--trusted-pair-select-ptx",
            &ptx,
        ])
        .output()
        .unwrap();
    assert!(
        generated.status.success(),
        "{}",
        String::from_utf8_lossy(&generated.stderr)
    );
    assert_eq!(generated.stdout.len(), 3);

    let evaluated = Command::new(env!("CARGO_BIN_EXE_eval-text"))
        .args([
            full.to_str().unwrap(),
            "--data",
            data_path,
            "--seq-len",
            "4",
            "--max-batches",
            "1",
            "--device",
            &device,
            "--low-memory",
            "--trusted-pair-select-ptx",
            &ptx,
        ])
        .output()
        .unwrap();
    assert!(
        evaluated.status.success(),
        "{}",
        String::from_utf8_lossy(&evaluated.stderr)
    );
    assert!(String::from_utf8_lossy(&evaluated.stdout).contains("mean_nll"));
    fs::remove_dir_all(dir).unwrap();
}
