use cra_general::lm::{
    GeneralCraLm,
    cache_generation::{
        generate_cached_streaming_prefill_with_sampling, generate_cached_with_sampling,
    },
    generation::{GenerationSampling, generate_with_sampling, greedy_generate},
};
use cra_general::{LmConfig, init_lm};

fn model() -> GeneralCraLm {
    let config = LmConfig::new(5, 2, 1, 2, 6).unwrap();
    let mut weights = init_lm(&config, 0);
    weights
        .tensor_mut("lm_head.weight")
        .unwrap()
        .data_mut()
        .fill(0.0);
    weights
        .tensor_mut("lm_head.bias")
        .unwrap()
        .data_mut()
        .copy_from_slice(&[0.0, 3.0, 3.0, 1.0, 0.0]);
    GeneralCraLm::new(config, weights).unwrap()
}

#[test]
fn greedy_generation_uses_lowest_id_on_ties_and_stops_at_eos() {
    let model = model();
    assert_eq!(
        greedy_generate(&model, &[2, 3], 3, None).unwrap(),
        vec![2, 3, 1, 1, 1]
    );
    assert_eq!(
        greedy_generate(&model, &[2, 3], 3, Some(1)).unwrap(),
        vec![2, 3, 1]
    );
    assert_eq!(
        greedy_generate(&model, &[2, 3], 0, None).unwrap(),
        vec![2, 3]
    );
}

#[test]
fn rejects_bad_prompt_ids_eos_and_overlong_generation() {
    let model = model();
    assert!(greedy_generate(&model, &[], 1, None).is_err());
    assert!(greedy_generate(&model, &[5], 0, None).is_err());
    assert!(greedy_generate(&model, &[1], 0, Some(-1)).is_err());
    assert!(greedy_generate(&model, &[1, 2], 5, None).is_err());
}

#[test]
fn seeded_sampling_matches_cached_generation_and_top_one_matches_greedy() {
    let model = model();
    let options = GenerationSampling::Sample {
        temperature: 0.7,
        top_k: Some(3),
        seed: 42,
    };
    let first = generate_with_sampling(&model, &[2], 5, None, true, options).unwrap();
    assert_eq!(
        first,
        generate_with_sampling(&model, &[2], 5, None, true, options).unwrap()
    );
    assert_eq!(
        first,
        generate_cached_with_sampling(&model, &[2], 5, None, options).unwrap()
    );
    let top_one = GenerationSampling::Sample {
        temperature: 0.7,
        top_k: Some(1),
        seed: 42,
    };
    assert_eq!(
        generate_with_sampling(&model, &[2], 5, None, false, top_one).unwrap(),
        greedy_generate(&model, &[2], 5, None).unwrap(),
    );
    assert_eq!(
        generate_cached_with_sampling(&model, &[2], 5, Some(1), top_one).unwrap(),
        vec![2, 1],
    );
    assert_eq!(
        generate_cached_streaming_prefill_with_sampling(&model, &[2], 5, Some(1), top_one).unwrap(),
        vec![2, 1],
    );
}

#[test]
fn generation_rejects_pair_ptx_without_cuda_low_memory() {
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
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_generate-text"))
            .args(["unused-checkpoint", "prompt", "1"])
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
fn generation_rejects_partitioned_selector_invalid_or_conflicting_flags() {
    let flag = "--trusted-pair-select-partitioned-ptx";
    for options in [
        vec![flag, "experimental.ptx"],
        vec!["--low-memory", flag, "experimental.ptx"],
        vec!["--device", "cuda:0", flag, "experimental.ptx"],
    ] {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_generate-text"))
            .args(["unused-checkpoint", "prompt", "1"])
            .args(options)
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains(
            "--trusted-pair-select-partitioned-ptx requires --device cuda:N and --low-memory"
        ));
    }
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_generate-text"))
        .args([
            "unused-checkpoint",
            "prompt",
            "1",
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
    let valid_flags = std::process::Command::new(env!("CARGO_BIN_EXE_generate-text"))
        .args([
            "unused-checkpoint",
            "prompt",
            "1",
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
