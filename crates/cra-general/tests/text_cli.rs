use std::fs;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use cra_general::data::{BatchConfig, LmBatchStream};
use cra_general::lm::GeneralCraLm;
use cra_general::run_checkpoint::{self, PairSelectorMode, RunSettings};
use cra_general::train::{TrainConfig, Trainer};
use cra_general::{LmConfig, init_lm};

#[test]
fn custom_jsonl_field_and_format_survive_bpe_training_resume_and_evaluation() {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("cra-custom-jsonl-{}-{nonce}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    // The non-jsonl extension requires --data-format; there is no `text` key.
    let data = dir.join("corpus.data");
    fs::write(
        &data,
        "{\"content\":\"the cat sat on the mat\"}\n{\"content\":\"the cat sleeps\"}\n",
    )
    .unwrap();
    let full = dir.join("full.bin");
    let partial = dir.join("partial.bin");
    let resumed = dir.join("resumed.bin");
    let common = [
        "--data",
        data.to_str().unwrap(),
        "--seq-len",
        "4",
        "--width",
        "2",
    ];
    let run = |args: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_train-text"))
            .args(common)
            .args(args)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    };
    let initial = [
        "--data-format",
        "jsonl",
        "--text-key",
        "content",
        "--tokenizer",
        "bpe",
        "--tokenizer-vocab-size",
        "270",
    ];
    let full_args = initial
        .into_iter()
        .chain(["--steps", "2", "--checkpoint", full.to_str().unwrap()])
        .collect::<Vec<_>>();
    run(&full_args);
    let partial_args = initial
        .into_iter()
        .chain(["--steps", "1", "--checkpoint", partial.to_str().unwrap()])
        .collect::<Vec<_>>();
    run(&partial_args);
    // Omitted data options are restored from the cursor.
    run(&[
        "--steps",
        "1",
        "--resume",
        partial.to_str().unwrap(),
        "--checkpoint",
        resumed.to_str().unwrap(),
    ]);
    assert_eq!(fs::read(&full).unwrap(), fs::read(&resumed).unwrap());
    for changed in [["--text-key", "other"], ["--data-format", "text"]] {
        let mismatch = Command::new(env!("CARGO_BIN_EXE_train-text"))
            .args(common)
            .args(["--steps", "1", "--resume", partial.to_str().unwrap()])
            .args(changed)
            .output()
            .unwrap();
        assert!(!mismatch.status.success());
        assert!(String::from_utf8_lossy(&mismatch.stderr).contains("config"));
    }
    let evaluation = Command::new(env!("CARGO_BIN_EXE_eval-text"))
        .args([
            full.to_str().unwrap(),
            "--data",
            data.to_str().unwrap(),
            "--data-format",
            "jsonl",
            "--text-key",
            "content",
            "--seq-len",
            "4",
            "--max-batches",
            "1",
        ])
        .output()
        .unwrap();
    assert!(
        evaluation.status.success(),
        "{}",
        String::from_utf8_lossy(&evaluation.stderr)
    );
    assert!(String::from_utf8_lossy(&evaluation.stdout).contains("supervised"));
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn cosine_schedule_resumes_from_committed_optimizer_step() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("cra-lr-{}-{unique}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let data = dir.join("corpus.txt");
    let full = dir.join("full.bin");
    let partial = dir.join("partial.bin");
    let resumed = dir.join("resumed.bin");
    fs::write(&data, "language model training text\n").unwrap();
    let data = data.to_str().unwrap();
    let invoke = |args: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_train-text"))
            .args(args)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout).unwrap()
    };
    let full_output = invoke(&[
        "--data",
        data,
        "--seq-len",
        "4",
        "--width",
        "2",
        "--steps",
        "4",
        "--lr-schedule",
        "cosine",
        "--schedule-steps",
        "4",
        "--warmup-steps",
        "2",
        "--min-lr",
        "0.0001",
        "--checkpoint",
        full.to_str().unwrap(),
    ]);
    invoke(&[
        "--data",
        data,
        "--seq-len",
        "4",
        "--width",
        "2",
        "--steps",
        "2",
        "--lr-schedule",
        "cosine",
        "--schedule-steps",
        "4",
        "--warmup-steps",
        "2",
        "--min-lr",
        "0.0001",
        "--checkpoint",
        partial.to_str().unwrap(),
    ]);
    let continued = invoke(&[
        "--data",
        data,
        "--seq-len",
        "4",
        "--steps",
        "2",
        "--resume",
        partial.to_str().unwrap(),
        "--checkpoint",
        resumed.to_str().unwrap(),
    ]);
    assert_eq!(fs::read(&full).unwrap(), fs::read(&resumed).unwrap());
    assert_eq!(&fs::read(&full).unwrap()[..8], b"CRARUN03");
    assert!(full_output.contains("lr 0.0005000000"));
    assert!(continued.contains("lr 0.0005500000"));
    assert!(continued.contains("lr 0.0001000000"));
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
    let incompatible = Command::new(env!("CARGO_BIN_EXE_train-text"))
        .args([
            "--data",
            data,
            "--seq-len",
            "4",
            "--steps",
            "1",
            "--resume",
            partial.to_str().unwrap(),
            "--warmup-steps",
            "1",
        ])
        .output()
        .unwrap();
    assert!(!incompatible.status.success());
    assert!(String::from_utf8_lossy(&incompatible.stderr).contains("schedule must match"));
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn shared_round_training_cli_resumes_and_preserves_architecture() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("cra-rounds-{}-{unique}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let data = dir.join("corpus.txt");
    fs::write(&data, "recurrent slot state keeps useful context\n").unwrap();
    let data = data.to_str().unwrap();
    let invoke = |args: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_train-text"))
            .args(args)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    };
    for layers in [1usize, 2] {
        let layer_count = layers.to_string();
        let full = dir.join(format!("full-{layers}.bin"));
        let partial = dir.join(format!("partial-{layers}.bin"));
        let resumed = dir.join(format!("resumed-{layers}.bin"));
        let common = [
            "--data",
            data,
            "--seq-len",
            "4",
            "--width",
            "2",
            "--layers",
            layer_count.as_str(),
            "--rounds",
            "2",
        ];
        let mut full_args = common.to_vec();
        full_args.extend(["--steps", "2", "--checkpoint", full.to_str().unwrap()]);
        invoke(&full_args);
        let mut partial_args = common.to_vec();
        partial_args.extend(["--steps", "1", "--checkpoint", partial.to_str().unwrap()]);
        invoke(&partial_args);
        let mut resume_args = common.to_vec();
        resume_args.extend([
            "--steps",
            "1",
            "--resume",
            partial.to_str().unwrap(),
            "--checkpoint",
            resumed.to_str().unwrap(),
        ]);
        invoke(&resume_args);
        assert_eq!(fs::read(&full).unwrap(), fs::read(&resumed).unwrap());
        let (model, _) = run_checkpoint::load_inference_model_with_tokenizer(&full).unwrap();
        assert_eq!(model.round_count(), 2);
        assert_eq!(model.layer_count(), layers);

        let mismatch = Command::new(env!("CARGO_BIN_EXE_train-text"))
            .args([
                "--data",
                data,
                "--steps",
                "1",
                "--resume",
                partial.to_str().unwrap(),
                "--rounds",
                "1",
            ])
            .output()
            .unwrap();
        assert!(!mismatch.status.success());
        assert!(String::from_utf8_lossy(&mismatch.stderr).contains("--rounds must match"));
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn cpu_rejects_explicit_device_optimizer() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("cra-optimizer-{}-{unique}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let data = dir.join("data.txt");
    fs::write(&data, "sample text\n").unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_train-text"))
        .args([
            "--data",
            data.to_str().unwrap(),
            "--trusted-adamw-ptx",
            "not-used.ptx",
            "--seq-len",
            "4",
            "--width",
            "2",
            "--steps",
            "1",
        ])
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("requires a CUDA device"));
    assert!(result.stdout.is_empty());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn pair_selector_cli_constraints_and_cuda_run_resume_fail_closed_on_cpu() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("cra-pair-cli-{}-{unique}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let data = dir.join("data.txt");
    let checkpoint = dir.join("cuda-selector.bin");
    fs::write(&data, "sample text\n").unwrap();

    let no_device = Command::new(env!("CARGO_BIN_EXE_train-text"))
        .args([
            "--data",
            data.to_str().unwrap(),
            "--trusted-pair-select-ptx",
            "not-used.ptx",
            "--low-memory",
        ])
        .output()
        .unwrap();
    assert!(!no_device.status.success());
    assert!(String::from_utf8_lossy(&no_device.stderr).contains("requires --device cuda:N"));

    let no_low_memory = Command::new(env!("CARGO_BIN_EXE_train-text"))
        .args([
            "--data",
            data.to_str().unwrap(),
            "--device",
            "cuda:0",
            "--trusted-pair-select-ptx",
            "not-used.ptx",
        ])
        .output()
        .unwrap();
    assert!(!no_low_memory.status.success());
    assert!(String::from_utf8_lossy(&no_low_memory.stderr).contains("requires --low-memory"));

    // Construct the persisted mode on CPU so the resume guard is tested
    // without requiring a CUDA device or loading a PTX file.
    let config = BatchConfig::new(1, 4).unwrap();
    let mut stream = LmBatchStream::from_path(&data, config).unwrap();
    stream.next().unwrap().unwrap();
    let lm = LmConfig::new(256, 2, 1, 2, 4).unwrap();
    let model = GeneralCraLm::new(lm, init_lm(&lm, 0)).unwrap();
    let trainer = Trainer::new(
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
    .unwrap();
    run_checkpoint::save(
        &trainer,
        &stream.cursor().unwrap(),
        RunSettings {
            accumulation: 1,
            device: "cuda:0".into(),
            low_memory: true,
            tokenizer_vocab_size: None,
            lr_schedule: None,
            pair_selector: PairSelectorMode::CudaFp64,
        },
        &checkpoint,
    )
    .unwrap();
    let bytes = fs::read(&checkpoint).unwrap();
    assert_eq!(&bytes[..8], b"CRARUN04");
    assert!(
        !bytes
            .windows(b"not-used.ptx".len())
            .any(|w| w == b"not-used.ptx")
    );
    let (_, _, settings) = run_checkpoint::load(&checkpoint).unwrap();
    assert_eq!(settings.pair_selector, PairSelectorMode::CudaFp64);
    assert!(run_checkpoint::load_model(&checkpoint).is_err());
    assert!(run_checkpoint::load_model_with_tokenizer(&checkpoint).is_err());
    assert!(run_checkpoint::load_inference_model_with_tokenizer(&checkpoint).is_ok());

    let missing_authorization = Command::new(env!("CARGO_BIN_EXE_train-text"))
        .args([
            "--data",
            data.to_str().unwrap(),
            "--seq-len",
            "4",
            "--low-memory",
            "--steps",
            "1",
            "--resume",
            checkpoint.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!missing_authorization.status.success());
    assert!(
        String::from_utf8_lossy(&missing_authorization.stderr)
            .contains("requires --device cuda:N and --trusted-pair-select-ptx")
    );
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn multiple_data_shards_resume_across_file_boundary() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("cra-shards-{}-{unique}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let first = dir.join("first.txt");
    let second = dir.join("second.txt");
    let complete = dir.join("complete.bin");
    let partial = dir.join("partial.bin");
    let resumed = dir.join("resumed.bin");
    fs::write(&first, "abcd\n").unwrap();
    fs::write(&second, "wxyz\n").unwrap();
    let paths = [first.to_str().unwrap(), second.to_str().unwrap()];
    let run = |args: &[&str]| {
        let result = Command::new(env!("CARGO_BIN_EXE_train-text"))
            .args(args)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        result.stdout
    };
    run(&[
        "--data",
        paths[0],
        "--data",
        paths[1],
        "--seq-len",
        "4",
        "--width",
        "2",
        "--steps",
        "2",
        "--checkpoint",
        complete.to_str().unwrap(),
    ]);
    let shard_first_step = run(&[
        "--data",
        paths[0],
        "--data",
        paths[1],
        "--seq-len",
        "4",
        "--width",
        "2",
        "--steps",
        "1",
        "--checkpoint",
        partial.to_str().unwrap(),
    ]);
    let single_first_step = run(&[
        "--data",
        paths[0],
        "--seq-len",
        "4",
        "--width",
        "2",
        "--steps",
        "1",
    ]);
    assert_eq!(shard_first_step, single_first_step);
    run(&[
        "--data",
        paths[0],
        "--data",
        paths[1],
        "--seq-len",
        "4",
        "--steps",
        "1",
        "--resume",
        partial.to_str().unwrap(),
        "--checkpoint",
        resumed.to_str().unwrap(),
    ]);
    assert_eq!(fs::read(&complete).unwrap(), fs::read(&resumed).unwrap());
    let reversed = Command::new(env!("CARGO_BIN_EXE_train-text"))
        .args([
            "--data",
            paths[1],
            "--data",
            paths[0],
            "--seq-len",
            "4",
            "--steps",
            "1",
            "--resume",
            partial.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        !reversed.status.success(),
        "reordered shards must not resume"
    );
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn native_text_training_checkpoint_resume_and_generation() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("cra-text-{}-{unique}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let data = dir.join("corpus.txt");
    let checkpoint = dir.join("checkpoint.bin");
    fs::write(&data, "hello world\nanother document\n").unwrap();
    let train = Command::new(env!("CARGO_BIN_EXE_train-text"))
        .args([
            "--data",
            data.to_str().unwrap(),
            "--seq-len",
            "4",
            "--width",
            "2",
            "--steps",
            "1",
            "--accumulation",
            "2",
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
    assert!(String::from_utf8_lossy(&train.stdout).contains("step 1"));
    #[cfg(not(target_os = "linux"))]
    {
        let no_device = Command::new(env!("CARGO_BIN_EXE_train-text"))
            .args([
                "--data",
                data.to_str().unwrap(),
                "--seq-len",
                "4",
                "--steps",
                "1",
                "--device",
                "cuda:0",
            ])
            .output()
            .unwrap();
        assert!(!no_device.status.success());
        assert!(!String::from_utf8_lossy(&no_device.stdout).contains("step 1"));
    }
    let resume = Command::new(env!("CARGO_BIN_EXE_train-text"))
        .args([
            "--data",
            data.to_str().unwrap(),
            "--seq-len",
            "4",
            "--steps",
            "1",
            "--accumulation",
            "2",
            "--resume",
            checkpoint.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        resume.status.success(),
        "{}",
        String::from_utf8_lossy(&resume.stderr)
    );
    assert!(String::from_utf8_lossy(&resume.stdout).contains("step 2"));
    let generated = Command::new(env!("CARGO_BIN_EXE_generate-text"))
        .args([checkpoint.to_str().unwrap(), "hi", "1"])
        .output()
        .unwrap();
    assert!(
        generated.status.success(),
        "{}",
        String::from_utf8_lossy(&generated.stderr)
    );
    assert_eq!(generated.stdout.len(), 3);
    assert_eq!(&generated.stdout[..2], b"hi");
    #[cfg(not(target_os = "linux"))]
    {
        let unsupported = Command::new(env!("CARGO_BIN_EXE_generate-text"))
            .args([
                checkpoint.to_str().unwrap(),
                "hi",
                "1",
                "--device",
                "cuda:0",
            ])
            .output()
            .unwrap();
        assert!(!unsupported.status.success());
        assert!(unsupported.stdout.is_empty());
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn low_memory_training_resume_matches_uninterrupted_run() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("cra-low-{}-{unique}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let data = dir.join("train.txt");
    let complete = dir.join("complete.bin");
    let partial = dir.join("partial.bin");
    let resumed = dir.join("resumed.bin");
    fs::write(&data, "one long example\na second long example\n").unwrap();
    let invoke = |args: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_train-text"))
            .args(args)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    };
    let data = data.to_str().unwrap();
    invoke(&[
        "--data",
        data,
        "--seq-len",
        "4",
        "--batch",
        "2",
        "--accumulation",
        "2",
        "--width",
        "2",
        "--steps",
        "2",
        "--low-memory",
        "--checkpoint",
        complete.to_str().unwrap(),
    ]);
    invoke(&[
        "--data",
        data,
        "--seq-len",
        "4",
        "--batch",
        "2",
        "--accumulation",
        "2",
        "--width",
        "2",
        "--steps",
        "1",
        "--low-memory",
        "--checkpoint",
        partial.to_str().unwrap(),
    ]);
    invoke(&[
        "--data",
        data,
        "--steps",
        "1",
        "--resume",
        partial.to_str().unwrap(),
        "--checkpoint",
        resumed.to_str().unwrap(),
    ]);
    assert_eq!(fs::read(&complete).unwrap(), fs::read(&resumed).unwrap());
    let incompatible = Command::new(env!("CARGO_BIN_EXE_train-text"))
        .args([
            "--data",
            data,
            "--seq-len",
            "4",
            "--steps",
            "1",
            "--no-low-memory",
            "--resume",
            partial.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!incompatible.status.success());
    assert!(String::from_utf8_lossy(&incompatible.stderr).contains("--low-memory"));
    for changed in [
        ["--batch", "1"],
        ["--seq-len", "5"],
        ["--accumulation", "1"],
        ["--width", "3"],
        ["--slots", "2"],
        ["--pairs", "1"],
    ] {
        let mismatch = Command::new(env!("CARGO_BIN_EXE_train-text"))
            .args([
                "--data",
                data,
                "--steps",
                "1",
                "--resume",
                partial.to_str().unwrap(),
            ])
            .args(changed)
            .output()
            .unwrap();
        assert!(!mismatch.status.success(), "{changed:?}");
    }
    let generated = Command::new(env!("CARGO_BIN_EXE_generate-text"))
        .args([complete.to_str().unwrap(), "hi", "1", "--low-memory"])
        .output()
        .unwrap();
    assert!(
        generated.status.success(),
        "{}",
        String::from_utf8_lossy(&generated.stderr)
    );
    assert_eq!(generated.stdout.len(), 3);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn bpe_training_resume_and_generation_reuse_checkpoint_tokenizer() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("cra-bpe-{}-{unique}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let data = dir.join("corpus.txt");
    let checkpoint = dir.join("checkpoint.bin");
    let corpus = "你好世界你好世界\n".repeat(8);
    fs::write(&data, corpus).unwrap();
    let train = Command::new(env!("CARGO_BIN_EXE_train-text"))
        .args([
            "--data",
            data.to_str().unwrap(),
            "--tokenizer",
            "bpe",
            "--tokenizer-vocab-size",
            "260",
            "--tokenizer-sample-bytes",
            "4096",
            "--tokenizer-sample-strategy",
            "reservoir",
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
        train.status.success(),
        "{}",
        String::from_utf8_lossy(&train.stderr)
    );

    let changed_sample = Command::new(env!("CARGO_BIN_EXE_train-text"))
        .args([
            "--data",
            data.to_str().unwrap(),
            "--tokenizer",
            "bpe",
            "--tokenizer-sample-strategy",
            "prefix",
            "--seq-len",
            "8",
            "--steps",
            "1",
            "--resume",
            checkpoint.to_str().unwrap(),
            "--checkpoint",
            checkpoint.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!changed_sample.status.success());
    assert!(
        String::from_utf8_lossy(&changed_sample.stderr)
            .contains("resume reuses the checkpoint tokenizer")
    );

    let resume = Command::new(env!("CARGO_BIN_EXE_train-text"))
        .args([
            "--data",
            data.to_str().unwrap(),
            "--tokenizer",
            "bpe",
            "--tokenizer-vocab-size",
            "260",
            "--seq-len",
            "8",
            "--steps",
            "1",
            "--resume",
            checkpoint.to_str().unwrap(),
            "--checkpoint",
            checkpoint.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        resume.status.success(),
        "{}",
        String::from_utf8_lossy(&resume.stderr)
    );
    assert!(String::from_utf8_lossy(&resume.stdout).contains("step 2"));

    let generated = Command::new(env!("CARGO_BIN_EXE_generate-text"))
        .args([checkpoint.to_str().unwrap(), "你好", "1"])
        .output()
        .unwrap();
    assert!(
        generated.status.success(),
        "{}",
        String::from_utf8_lossy(&generated.stderr)
    );
    assert!(generated.stdout.starts_with("你好".as_bytes()));
    assert!(generated.stdout.len() > "你好".len());

    let reference = Command::new(env!("CARGO_BIN_EXE_generate-text"))
        .args([checkpoint.to_str().unwrap(), "你", "3", "--low-memory"])
        .output()
        .unwrap();
    let cached = Command::new(env!("CARGO_BIN_EXE_generate-text"))
        .args([checkpoint.to_str().unwrap(), "你", "3", "--cached"])
        .output()
        .unwrap();
    assert!(
        reference.status.success(),
        "{}",
        String::from_utf8_lossy(&reference.stderr)
    );
    assert!(
        cached.status.success(),
        "{}",
        String::from_utf8_lossy(&cached.stderr)
    );
    assert_eq!(cached.stdout, reference.stdout);

    let sample = |mode: &str| {
        Command::new(env!("CARGO_BIN_EXE_generate-text"))
            .args([
                checkpoint.to_str().unwrap(),
                "你",
                "3",
                mode,
                "--sample",
                "--temperature",
                "0.8",
                "--top-k",
                "5",
                "--seed",
                "42",
            ])
            .output()
            .unwrap()
    };
    let sampled = sample("--low-memory");
    let sampled_cached = sample("--cached");
    assert!(
        sampled.status.success(),
        "{}",
        String::from_utf8_lossy(&sampled.stderr)
    );
    assert!(
        sampled_cached.status.success(),
        "{}",
        String::from_utf8_lossy(&sampled_cached.stderr)
    );
    assert_eq!(sampled.stdout, sampled_cached.stdout);
    assert_eq!(sampled.stdout, sample("--low-memory").stdout);
    let invalid_sample = Command::new(env!("CARGO_BIN_EXE_generate-text"))
        .args([
            checkpoint.to_str().unwrap(),
            "你",
            "1",
            "--temperature",
            "1",
        ])
        .output()
        .unwrap();
    assert!(!invalid_sample.status.success());
    assert!(String::from_utf8_lossy(&invalid_sample.stderr).contains("require --sample"));

    let cached_cuda = Command::new(env!("CARGO_BIN_EXE_generate-text"))
        .args([
            checkpoint.to_str().unwrap(),
            "你",
            "1",
            "--cached",
            "--device",
            "cuda:0",
        ])
        .output()
        .unwrap();
    assert!(!cached_cuda.status.success());
    assert!(
        String::from_utf8_lossy(&cached_cuda.stderr).contains("--cached requires --device cpu")
    );

    let mismatch = Command::new(env!("CARGO_BIN_EXE_train-text"))
        .args([
            "--data",
            data.to_str().unwrap(),
            "--tokenizer",
            "byte",
            "--seq-len",
            "8",
            "--steps",
            "1",
            "--resume",
            checkpoint.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!mismatch.status.success());
    assert!(String::from_utf8_lossy(&mismatch.stderr).contains("--tokenizer"));

    // The corpus has no repeated adjacent pair, so BPE stops below its
    // requested vocabulary cap. The requested cap remains resumable.
    let small_data = dir.join("short.txt");
    let small_checkpoint = dir.join("short-checkpoint.bin");
    fs::write(&small_data, "abc\n").unwrap();
    let train_small = Command::new(env!("CARGO_BIN_EXE_train-text"))
        .args([
            "--data",
            small_data.to_str().unwrap(),
            "--tokenizer",
            "bpe",
            "--tokenizer-vocab-size",
            "512",
            "--seq-len",
            "2",
            "--width",
            "2",
            "--steps",
            "1",
            "--checkpoint",
            small_checkpoint.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        train_small.status.success(),
        "{}",
        String::from_utf8_lossy(&train_small.stderr)
    );
    let resume_small = Command::new(env!("CARGO_BIN_EXE_train-text"))
        .args([
            "--data",
            small_data.to_str().unwrap(),
            "--tokenizer",
            "bpe",
            "--tokenizer-vocab-size",
            "512",
            "--seq-len",
            "2",
            "--steps",
            "1",
            "--resume",
            small_checkpoint.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        resume_small.status.success(),
        "{}",
        String::from_utf8_lossy(&resume_small.stderr)
    );
    assert!(String::from_utf8_lossy(&resume_small.stdout).contains("step 2"));
    fs::remove_dir_all(dir).unwrap();
}
