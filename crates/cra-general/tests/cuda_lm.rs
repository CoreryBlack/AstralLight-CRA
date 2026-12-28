#![cfg(all(feature = "cuda", unix))]

use std::ffi::CString;

use cra_general::gpu::CudaBackend;
use cra_general::lm::{GeneralCraLm, TokenBatch, generation::greedy_generate_cuda};
use cra_general::train::{TrainConfig, Trainer};
use cra_general::{LmConfig, Mask, init_lm};
use cra_gpu::TrustedGeneralPairPtx;

fn model() -> GeneralCraLm {
    let config = LmConfig::new(12, 4, 1, 2, 5).unwrap();
    GeneralCraLm::new(config, init_lm(&config, 42)).unwrap()
}
fn batch() -> TokenBatch {
    TokenBatch::from_i64(
        vec![2, 5],
        vec![1, 2, 3, 4, 5, 3, 4, 5, 0, 0],
        Some(
            Mask::new(
                vec![2, 5],
                vec![true, true, true, true, true, true, true, true, false, false],
            )
            .unwrap(),
        ),
    )
    .unwrap()
}

fn open_cuda_pair_selector() -> CudaBackend {
    let path = std::env::var_os("CRA_GPU_GENERAL_PAIR_SELECT_F64_PTX")
        .expect("set CRA_GPU_GENERAL_PAIR_SELECT_F64_PTX to trusted compiled PTX");
    let ptx = CString::new(std::fs::read(path).expect("read PTX")).expect("PTX has no NUL byte");
    // SAFETY: this ignored device test requires PTX compiled from the exact
    // embedded F64 selector source using its strict FP64 ABI and flags.
    let trusted = unsafe { TrustedGeneralPairPtx::new(ptx) };
    CudaBackend::open_with_pair_select_ptx(0, 512 << 20, &trusted)
        .expect("open CUDA backend with pair selector")
}
fn close(a: &[f64], b: &[f64], label: &str) {
    assert_eq!(a.len(), b.len());
    for (index, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() <= 2e-4 * (1.0 + y.abs()),
            "{label}[{index}]: {x} vs {y}"
        );
    }
}

fn close_scalar(actual: f64, expected: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= 2e-4 * (1.0 + expected.abs()),
        "{label}: {actual} vs {expected}"
    );
}

#[test]
#[ignore = "requires CUDA-capable 64-bit Linux with libcuda and cuBLAS"]
fn cuda_hybrid_lm_forward_gradients_train_and_generation() {
    let device = CudaBackend::open(0, 512 << 20).expect("CUDA must be available");
    let model = model();
    let batch = batch();
    let host = model.forward(&batch).unwrap();
    let gpu = model.forward_cuda(&batch, &device).unwrap();
    close(gpu.logits().data(), host.logits().data(), "logits");
    let (host_loss, host_grad) = host.loss_and_backward().unwrap();
    let (gpu_loss, gpu_grad) = gpu.loss_and_backward().unwrap();
    assert!((gpu_loss.mean - host_loss.mean).abs() < 2e-4);
    for (name, gradient) in host_grad.params() {
        close(gpu_grad.param(name).unwrap(), gradient, name);
    }
    let mut trainer = Trainer::new(
        model,
        TrainConfig {
            lr: 0.01,
            beta1: 0.9,
            beta2: 0.95,
            epsilon: 1e-8,
            weight_decay: 0.0,
            max_grad_norm: 1.0,
        },
    )
    .unwrap();
    let before = trainer
        .model()
        .forward_cuda(&batch, &device)
        .unwrap()
        .next_token_loss()
        .unwrap()
        .mean;
    for _ in 0..3 {
        trainer
            .train_accumulated_cuda([&batch], 0.01, &device)
            .unwrap();
    }
    let after = trainer
        .model()
        .forward_cuda(&batch, &device)
        .unwrap()
        .next_token_loss()
        .unwrap()
        .mean;
    assert!(after < before, "{before} -> {after}");
    assert_eq!(
        greedy_generate_cuda(trainer.model(), &[1, 2], 2, None, &device)
            .unwrap()
            .len(),
        4
    );
}

#[test]
#[ignore = "requires CUDA-capable 64-bit Linux with libcuda and cuBLAS"]
fn cuda_backend_reuses_resources_across_cloned_forward_and_vjp_calls() {
    let device = CudaBackend::open(0, 512 << 20).expect("CUDA must be available");
    let shared = device.clone();
    let model = model();
    let batch = batch();
    let host = model.forward(&batch).unwrap();
    let expected_logits = host.logits().data().to_vec();
    let (expected_loss, expected_gradients) = host.loss_and_backward().unwrap();

    for backend in [&device, &shared, &device, &shared] {
        let forward = model.forward_cuda(&batch, backend).unwrap();
        close(forward.logits().data(), &expected_logits, "logits");
        let (loss, gradients) = forward.loss_and_backward().unwrap();
        assert!((loss.mean - expected_loss.mean).abs() < 2e-4);
        for (name, expected) in expected_gradients.params() {
            close(gradients.param(name).unwrap(), expected, name);
        }
    }
}

#[test]
#[ignore = "requires CUDA-capable 64-bit Linux with libcuda and cuBLAS"]
fn cuda_low_memory_matches_cuda_materialized_forward_and_gradients() {
    let device = CudaBackend::open(0, 512 << 20).expect("CUDA must be available");
    let model = model();
    let batch = batch();
    let full = model.forward_cuda(&batch, &device).unwrap();
    let low = model.forward_cuda_low_memory(&batch, &device).unwrap();
    close(
        low.logits().data(),
        full.logits().data(),
        "low-memory logits",
    );
    let (_, full) = full.loss_and_backward().unwrap();
    let (_, low) = low.loss_and_backward().unwrap();
    for (name, expected) in full.params() {
        close(low.param(name).unwrap(), expected, name);
    }
    let mut trainer = Trainer::new(
        model,
        TrainConfig {
            lr: 0.01,
            beta1: 0.9,
            beta2: 0.95,
            epsilon: 1e-8,
            weight_decay: 0.0,
            max_grad_norm: 1.0,
        },
    )
    .unwrap();
    assert_eq!(
        trainer
            .train_accumulated_cuda_low_memory([&batch], 0.01, &device)
            .unwrap()
            .step,
        1
    );
}

#[test]
#[ignore = "requires CUDA-capable 64-bit Linux with libcuda and cuBLAS"]
fn cuda_multi_step_low_memory_streamed_endpoints_match_materialized_training() {
    // `open` has no trusted GPU pair-selector PTX. The low-memory training
    // method therefore exercises the LM's internal streamed endpoint path;
    // the explicit GPU pair-selector mode remains covered below.
    let device = CudaBackend::open(0, 512 << 20).expect("CUDA must be available");
    let batch = batch();
    let config = TrainConfig {
        lr: 0.01,
        beta1: 0.9,
        beta2: 0.95,
        epsilon: 1e-8,
        weight_decay: 0.0,
        max_grad_norm: 1.0,
    };
    let mut materialized = Trainer::new(model(), config).unwrap();
    let mut streamed = Trainer::new(model(), config).unwrap();

    for expected_step in 1..=4 {
        let materialized_report = materialized
            .train_accumulated_cuda([&batch, &batch], 0.01, &device)
            .unwrap();
        let streamed_report = streamed
            .train_accumulated_cuda_low_memory([&batch, &batch], 0.01, &device)
            .unwrap();

        assert_eq!(materialized_report.step, expected_step);
        assert_eq!(streamed_report.step, expected_step);
        assert_eq!(streamed_report.supervised, materialized_report.supervised);
        close_scalar(
            streamed_report.loss,
            materialized_report.loss,
            &format!("step {expected_step} loss"),
        );
        close_scalar(
            streamed_report.grad_norm,
            materialized_report.grad_norm,
            &format!("step {expected_step} gradient norm"),
        );

        for (name, expected) in materialized.model().weights().iter() {
            let actual = streamed
                .model()
                .weights()
                .tensor(name)
                .expect("streamed trainer keeps every model weight");
            close(
                actual.data(),
                expected.data(),
                &format!("step {expected_step} {name}"),
            );
        }
    }
}

#[test]
#[ignore = "requires CUDA and trusted FP64 pair-selection PTX in CRA_GPU_GENERAL_PAIR_SELECT_F64_PTX"]
fn cuda_low_memory_fp64_pair_selector_matches_explicit_host_pair_mode() {
    let host_pair_backend = CudaBackend::open(0, 512 << 20).expect("CUDA device");
    let gpu_pair_backend = open_cuda_pair_selector();
    let model = model();
    let batch = batch();
    let host_pair = model
        .forward_cuda_low_memory(&batch, &host_pair_backend)
        .unwrap();
    let gpu_pair = model
        .forward_cuda_low_memory(&batch, &gpu_pair_backend)
        .unwrap();
    close(
        gpu_pair.logits().data(),
        host_pair.logits().data(),
        "logits",
    );
    close(
        gpu_pair.value("core.selected_weights").unwrap().data(),
        host_pair.value("core.selected_weights").unwrap().data(),
        "selected weights",
    );
    let (_, host_gradients) = host_pair.loss_and_backward().unwrap();
    let (_, gpu_gradients) = gpu_pair.loss_and_backward().unwrap();
    for (name, expected) in host_gradients.params() {
        close(gpu_gradients.param(name).unwrap(), expected, name);
    }

    let mut trainer = Trainer::new(
        model,
        TrainConfig {
            lr: 0.01,
            beta1: 0.9,
            beta2: 0.95,
            epsilon: 1e-8,
            weight_decay: 0.0,
            max_grad_norm: 1.0,
        },
    )
    .unwrap();
    assert_eq!(
        trainer
            .train_accumulated_cuda_low_memory([&batch], 0.01, &gpu_pair_backend)
            .unwrap()
            .step,
        1
    );
}

#[cfg(not(target_os = "linux"))]
#[test]
fn cuda_backend_rejects_unsupported_host() {
    assert!(CudaBackend::open(0, 1 << 20).is_err());
}
