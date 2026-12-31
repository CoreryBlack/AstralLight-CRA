//! Multi-layer CUDA text-training cursor/checkpoint acceptance.
//!
//! This device test is opt-in. It exercises the actual `train-text` run
//! checkpoint (model, optimizer, tokenizer, shuffle cursor and run settings),
//! then exports and evaluates the restored multilayer model on CUDA.
#![cfg(all(feature = "cuda", unix))]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new() -> Self {
        static NEXT_DIR: AtomicU64 = AtomicU64::new(0);
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system time after Unix epoch")
            .as_nanos();
        let id = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "cra-cuda-multilayer-cli-{}-{nonce}-{id}",
            std::process::id()
        ));
        fs::create_dir(&path).expect("create CUDA multilayer CLI scratch directory");
        Self(path)
    }

    fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run(program: &str, args: &[String]) -> Output {
    let output = Command::new(program)
        .args(args)
        .output()
        .expect("launch CUDA multilayer CLI");
    assert!(
        output.status.success(),
        "{} failed with {:?}\nstdout:\n{}\nstderr:\n{}",
        program,
        output.status.code(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

fn train_args(
    data: &Path,
    device: &str,
    checkpoint: &Path,
    steps: usize,
    resume: Option<&Path>,
    adamw_ptx: Option<&Path>,
    pair_ptx: Option<&Path>,
) -> Vec<String> {
    let mut args = vec![
        "--data".into(),
        data.display().to_string(),
        "--device".into(),
        device.into(),
        "--layers".into(),
        "2".into(),
        "--width".into(),
        "4".into(),
        "--slots".into(),
        "1".into(),
        "--pairs".into(),
        "2".into(),
        "--seq-len".into(),
        "8".into(),
        "--batch".into(),
        "1".into(),
        "--lr".into(),
        "0.001".into(),
        "--shuffle-buffer".into(),
        "3".into(),
        "--seed".into(),
        "42".into(),
        "--low-memory".into(),
        "--steps".into(),
        steps.to_string(),
        "--checkpoint".into(),
        checkpoint.display().to_string(),
    ];
    if let Some(path) = resume {
        args.extend(["--resume".into(), path.display().to_string()]);
    }
    if let Some(path) = adamw_ptx {
        args.extend(["--trusted-adamw-ptx".into(), path.display().to_string()]);
    }
    if let Some(path) = pair_ptx {
        args.extend([
            "--trusted-pair-select-ptx".into(),
            path.display().to_string(),
        ]);
    }
    args
}

fn eval_args(checkpoint: &Path, data: &Path, device: &str, pair_ptx: Option<&Path>) -> Vec<String> {
    let mut args = vec![
        checkpoint.display().to_string(),
        "--data".into(),
        data.display().to_string(),
        "--device".into(),
        device.into(),
        "--batch".into(),
        "1".into(),
        "--seq-len".into(),
        "8".into(),
        "--max-batches".into(),
        "2".into(),
        "--low-memory".into(),
    ];
    if let Some(path) = pair_ptx {
        args.extend([
            "--trusted-pair-select-ptx".into(),
            path.display().to_string(),
        ]);
    }
    args
}

fn cuda_path_environment(variable: &str) -> Option<PathBuf> {
    std::env::var_os(variable).map(PathBuf::from)
}

fn assert_steps(log: &str, expected: &[usize]) {
    let lines: Vec<&str> = log.lines().collect();
    assert_eq!(lines.len(), expected.len(), "training log lines: {log}");
    for (line, step) in lines.iter().zip(expected) {
        assert!(line.starts_with(&format!("step {step} ")), "{line}");
    }
}

#[test]
#[ignore = "requires 64-bit Linux CUDA with libcuda and cuBLAS; optional CRA_GPU_GENERAL_ADAMW_PTX and CRA_GPU_GENERAL_PAIR_SELECT_F64_PTX enable those device kernels"]
fn cuda_multilayer_text_shuffle_checkpoint_resume_export_and_eval() {
    let ordinal = std::env::var("CRA_GPU_TEST_ORDINAL").unwrap_or_else(|_| "0".into());
    let device = format!("cuda:{ordinal}");
    let adamw_ptx = cuda_path_environment("CRA_GPU_GENERAL_ADAMW_PTX");
    let pair_ptx = cuda_path_environment("CRA_GPU_GENERAL_PAIR_SELECT_F64_PTX");
    let scratch = ScratchDir::new();
    let train = scratch.join("train.txt");
    let heldout = scratch.join("heldout.txt");
    let uninterrupted = scratch.join("uninterrupted.run");
    let partial = scratch.join("partial.run");
    let resumed = scratch.join("resumed.run");
    let inference = scratch.join("model.infer");

    // Four documents each provide several windows, so the 3-batch shuffle
    // buffer stays live across the step-2 checkpoint and resume boundary.
    fs::write(
        &train,
        "the first short document provides useful language model training tokens\n\
         a second document keeps the bounded shuffle queue populated during training\n\
         another sequence gives the cursor several batches to resume from exactly\n\
         the final training document completes the deterministic shuffled corpus\n",
    )
    .expect("write training corpus");
    fs::write(
        &heldout,
        "a separate held out document supports evaluation after training\n\
         another evaluation example checks the exported model tokenizer\n",
    )
    .expect("write held-out corpus");

    let full = run(
        env!("CARGO_BIN_EXE_train-text"),
        &train_args(
            &train,
            &device,
            &uninterrupted,
            4,
            None,
            adamw_ptx.as_deref(),
            pair_ptx.as_deref(),
        ),
    );
    let first = run(
        env!("CARGO_BIN_EXE_train-text"),
        &train_args(
            &train,
            &device,
            &partial,
            2,
            None,
            adamw_ptx.as_deref(),
            pair_ptx.as_deref(),
        ),
    );
    let second = run(
        env!("CARGO_BIN_EXE_train-text"),
        &train_args(
            &train,
            &device,
            &resumed,
            2,
            Some(&partial),
            adamw_ptx.as_deref(),
            pair_ptx.as_deref(),
        ),
    );

    let full_log = String::from_utf8(full.stdout).expect("UTF-8 train log");
    let first_log = String::from_utf8(first.stdout).expect("UTF-8 partial train log");
    let second_log = String::from_utf8(second.stdout).expect("UTF-8 resumed train log");
    assert_steps(&full_log, &[1, 2, 3, 4]);
    assert_steps(&first_log, &[1, 2]);
    assert_steps(&second_log, &[3, 4]);
    assert_eq!(format!("{first_log}{second_log}"), full_log);
    assert_eq!(
        fs::read(&uninterrupted).expect("read uninterrupted run checkpoint"),
        fs::read(&resumed).expect("read resumed run checkpoint"),
        "2+2 CUDA training with a restored shuffle cursor must match 4 uninterrupted steps"
    );

    // Both the host selector and legacy trusted CUDA selector share the
    // shuffled run envelope; selector mode is checked inside its settings.
    // The separate CRARUN07 format is reserved for the partitioned selector.
    let magic = &fs::read(&uninterrupted).unwrap()[..8];
    assert_eq!(magic, b"CRARUN05");

    let export = run(
        env!("CARGO_BIN_EXE_export-inference"),
        &[
            uninterrupted.display().to_string(),
            inference.display().to_string(),
        ],
    );
    assert!(export.stderr.is_empty());
    assert_eq!(&fs::read(&inference).unwrap()[..8], b"CRAINF02");

    let generate_args = vec![
        inference.display().to_string(),
        "CRA".into(),
        "2".into(),
        "--device".into(),
        device.clone(),
        "--low-memory".into(),
    ];
    let mut generate_args = generate_args;
    if let Some(path) = pair_ptx.as_deref() {
        generate_args.extend([
            "--trusted-pair-select-ptx".into(),
            path.display().to_string(),
        ]);
    }
    let generated = run(env!("CARGO_BIN_EXE_generate-text"), &generate_args);
    assert_eq!(generated.stdout.len(), 5, "prompt plus two generated bytes");

    let evaluated = run(
        env!("CARGO_BIN_EXE_eval-text"),
        &eval_args(&inference, &heldout, &device, pair_ptx.as_deref()),
    );
    let evaluation_log = String::from_utf8(evaluated.stdout).expect("UTF-8 evaluation output");
    assert!(evaluation_log.contains("supervised "), "{evaluation_log}");
    assert!(evaluation_log.contains("mean_nll "), "{evaluation_log}");
}
