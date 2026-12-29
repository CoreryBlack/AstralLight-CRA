use std::fs;
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

fn ok(output: Output) -> Output {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

#[test]
fn multilayer_text_training_resume_and_inference_round_trip() {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir =
        std::env::temp_dir().join(format!("cra-multilayer-cli-{}-{nonce}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let data = dir.join("data.txt");
    let full = dir.join("full.bin");
    let partial = dir.join("partial.bin");
    let resumed = dir.join("resumed.bin");
    let inference = dir.join("inference.bin");
    fs::write(
        &data,
        "language model training text\nsecond sample for training\n",
    )
    .unwrap();
    let data = data.to_str().unwrap();
    let train = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_train-text"))
            .args(["--data", data])
            .args(args)
            .output()
            .unwrap()
    };
    let new_run = [
        "--layers",
        "2",
        "--seq-len",
        "4",
        "--width",
        "2",
        "--shuffle-buffer",
        "2",
        "--seed",
        "17",
        "--low-memory",
    ];
    ok(train(
        &[
            new_run.as_slice(),
            &["--steps", "4", "--checkpoint", full.to_str().unwrap()],
        ]
        .concat(),
    ));
    ok(train(
        &[
            new_run.as_slice(),
            &["--steps", "2", "--checkpoint", partial.to_str().unwrap()],
        ]
        .concat(),
    ));
    ok(train(&[
        "--steps",
        "2",
        "--resume",
        partial.to_str().unwrap(),
        "--checkpoint",
        resumed.to_str().unwrap(),
    ]));
    assert_eq!(fs::read(&full).unwrap(), fs::read(&resumed).unwrap());
    let mismatch = train(&[
        "--steps",
        "1",
        "--layers",
        "1",
        "--resume",
        partial.to_str().unwrap(),
    ]);
    assert!(!mismatch.status.success());
    assert!(String::from_utf8_lossy(&mismatch.stderr).contains("--layers must match"));
    ok(Command::new(env!("CARGO_BIN_EXE_export-inference"))
        .args([full.to_str().unwrap(), inference.to_str().unwrap()])
        .output()
        .unwrap());
    let generate = |path: &str, extra: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_generate-text"))
            .args([path, "hi", "1"])
            .args(extra)
            .output()
            .unwrap()
    };
    let original = ok(generate(full.to_str().unwrap(), &[]));
    let exported = ok(generate(inference.to_str().unwrap(), &[]));
    assert_eq!(original.stdout, exported.stdout);
    let cached = ok(generate(inference.to_str().unwrap(), &["--cached"]));
    assert_eq!(original.stdout, cached.stdout);
    let streaming = ok(generate(
        inference.to_str().unwrap(),
        &["--cached", "--streaming-prefill"],
    ));
    assert_eq!(original.stdout, streaming.stdout);
    ok(Command::new(env!("CARGO_BIN_EXE_eval-text"))
        .args([
            inference.to_str().unwrap(),
            "--data",
            data,
            "--seq-len",
            "4",
            "--max-batches",
            "1",
        ])
        .output()
        .unwrap());
    fs::remove_dir_all(dir).unwrap();
}
