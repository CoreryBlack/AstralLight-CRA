#![cfg(all(feature = "cuda", unix))]

use cra_general::gpu::{CudaBackend, CudaWeightCacheConfig};
use cra_general::lm::{GeneralCraLm, TokenBatch};
use cra_general::train::{TrainConfig, Trainer};
use cra_general::{LmConfig, Mask, init_lm};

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

fn changed_batch() -> TokenBatch {
    TokenBatch::from_i64(
        vec![2, 5],
        vec![2, 3, 4, 5, 6, 4, 5, 6, 0, 0],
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

fn close(actual: &[f64], expected: &[f64], label: &str) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 5e-4 * (1.0 + expected.abs()),
            "{label}[{index}]: {actual} vs {expected}"
        );
    }
}

fn compare_forward_and_gradients(
    host: &GeneralCraLm,
    cuda_model: &GeneralCraLm,
    batch: &TokenBatch,
    backend: &CudaBackend,
) {
    let (host_loss, host_grad) = host.forward(batch).unwrap().loss_and_backward().unwrap();
    let (cuda_loss, cuda_grad) = cuda_model
        .forward_cuda(batch, backend)
        .unwrap()
        .loss_and_backward()
        .unwrap();
    assert!((cuda_loss.mean - host_loss.mean).abs() <= 5e-4 * (1.0 + host_loss.mean.abs()));
    assert_eq!(cuda_loss.supervised, host_loss.supervised);
    for (name, expected) in host_grad.params() {
        close(cuda_grad.param(name).unwrap(), expected, name);
    }
}

#[test]
#[ignore = "requires a CUDA-capable 64-bit Linux host with libcuda and cuBLAS"]
fn repeated_projection_inputs_reuse_upload_and_vjp_cache_stays_bounded() {
    let cache_config = CudaWeightCacheConfig {
        max_device_bytes: 1 << 20,
        max_host_bytes: 1 << 20,
    };
    let cuda = CudaBackend::open_with_cache_config(0, 512 << 20, cache_config)
        .expect("CUDA backend must be available");
    let effective = cuda.weight_cache_config();
    let host_model = model();
    let cuda_model = model();
    let batch = batch();

    let host_forward = host_model.forward(&batch).unwrap();
    let cuda_forward = cuda_model.forward_cuda(&batch, &cuda).unwrap();
    close(
        cuda_forward.logits().data(),
        host_forward.logits().data(),
        "CUDA forward logits",
    );
    let forward_cache = cuda.linear_input_cache_stats();
    assert!(
        forward_cache.hits >= 1,
        "shared core projection inputs should reuse a resident upload: {forward_cache:?}"
    );
    assert!(forward_cache.misses > 0);
    assert!(forward_cache.evictions > 0);
    assert!(forward_cache.cached_device_bytes <= effective.max_device_bytes);
    assert!(forward_cache.cached_host_bytes <= effective.max_host_bytes);

    let changed = changed_batch();
    let host_changed = host_model.forward(&changed).unwrap();
    let cuda_changed = cuda_model.forward_cuda(&changed, &cuda).unwrap();
    close(
        cuda_changed.logits().data(),
        host_changed.logits().data(),
        "CUDA forward after input change",
    );
    let changed_cache = cuda.linear_input_cache_stats();
    assert!(
        changed_cache.misses > forward_cache.misses,
        "different rows must evict the old activation before uploading: {changed_cache:?}"
    );

    let (host_loss, host_gradients) = host_forward.loss_and_backward().unwrap();
    let (cuda_loss, cuda_gradients) = cuda_forward.loss_and_backward().unwrap();
    assert!((cuda_loss.mean - host_loss.mean).abs() <= 5e-4 * (1.0 + host_loss.mean.abs()));
    assert_eq!(cuda_loss.supervised, host_loss.supervised);
    for (name, expected) in host_gradients.params() {
        close(cuda_gradients.param(name).unwrap(), expected, name);
    }

    let (host_changed_loss, host_changed_gradients) = host_changed.loss_and_backward().unwrap();
    let (cuda_changed_loss, cuda_changed_gradients) = cuda_changed.loss_and_backward().unwrap();
    assert!(
        (cuda_changed_loss.mean - host_changed_loss.mean).abs()
            <= 5e-4 * (1.0 + host_changed_loss.mean.abs())
    );
    assert_eq!(cuda_changed_loss.supervised, host_changed_loss.supervised);
    for (name, expected) in host_changed_gradients.params() {
        close(cuda_changed_gradients.param(name).unwrap(), expected, name);
    }

    let after_backward = cuda.linear_input_cache_stats();
    assert!(after_backward.cached_device_bytes <= effective.max_device_bytes);
    assert!(after_backward.cached_host_bytes <= effective.max_host_bytes);
}

#[test]
#[ignore = "requires a CUDA-capable 64-bit Linux host with libcuda and cuBLAS"]
fn exact_weight_cache_reuses_values_and_observes_updated_weights() {
    let requested = CudaWeightCacheConfig {
        max_device_bytes: 1 << 20,
        max_host_bytes: 1 << 20,
    };
    let cuda = CudaBackend::open_with_cache_config(0, 512 << 20, requested)
        .expect("CUDA backend must be available");
    let effective = cuda.weight_cache_config();
    assert!(effective.max_device_bytes <= requested.max_device_bytes);
    assert!(effective.max_host_bytes <= requested.max_host_bytes);

    let mut host_model = model();
    let mut cuda_model = model();
    let batch = batch();
    let host = host_model.forward(&batch).unwrap().logits().data().to_vec();
    let first = cuda_model
        .forward_cuda(&batch, &cuda)
        .unwrap()
        .logits()
        .data()
        .to_vec();
    close(&first, &host, "first forward");
    let after_first = cuda.weight_cache_stats();
    assert!(after_first.cached_device_bytes <= effective.max_device_bytes);
    assert!(after_first.cached_host_bytes <= effective.max_host_bytes);

    let second = cuda_model
        .forward_cuda(&batch, &cuda)
        .unwrap()
        .logits()
        .data()
        .to_vec();
    close(&second, &host, "cached forward");
    let after_reuse = cuda.weight_cache_stats();
    assert!(
        after_reuse.hits > after_first.hits,
        "second forward should reuse weights"
    );

    compare_forward_and_gradients(&host_model, &cuda_model, &batch, &cuda);

    host_model
        .weights_mut()
        .tensor_mut("lm_head.weight")
        .unwrap()
        .data_mut()[0] += 0.5;
    cuda_model
        .weights_mut()
        .tensor_mut("lm_head.weight")
        .unwrap()
        .data_mut()[0] += 0.5;
    let before_parameter_update = cuda.weight_cache_stats();
    compare_forward_and_gradients(&host_model, &cuda_model, &batch, &cuda);
    let after_update = cuda.weight_cache_stats();
    assert!(after_update.misses > before_parameter_update.misses);
    assert!(after_update.cached_device_bytes <= effective.max_device_bytes);
    assert!(after_update.cached_host_bytes <= effective.max_host_bytes);

    let train_config = TrainConfig {
        lr: 0.001,
        beta1: 0.9,
        beta2: 0.95,
        epsilon: 1e-8,
        weight_decay: 0.0,
        max_grad_norm: 1.0,
    };
    let mut host_trainer = Trainer::new(host_model, train_config).unwrap();
    let mut cuda_trainer = Trainer::new(cuda_model, train_config).unwrap();
    for expected_step in 1..=2 {
        let host_report = host_trainer.train_step(&batch, train_config.lr).unwrap();
        let cuda_report = cuda_trainer
            .train_accumulated_cuda([&batch], train_config.lr, &cuda)
            .unwrap();
        assert_eq!(host_report.step, expected_step);
        assert_eq!(cuda_report.step, expected_step);
        assert!(
            (cuda_report.loss - host_report.loss).abs() <= 5e-4 * (1.0 + host_report.loss.abs())
        );
        compare_forward_and_gradients(host_trainer.model(), cuda_trainer.model(), &batch, &cuda);
    }
}

#[test]
#[ignore = "requires a CUDA-capable 64-bit Linux host with libcuda and cuBLAS"]
fn small_explicit_budget_runs_without_weight_cache() {
    let cuda = CudaBackend::open_with_cache_config(
        0,
        64 << 10,
        CudaWeightCacheConfig {
            max_device_bytes: 0,
            max_host_bytes: 0,
        },
    )
    .expect("CUDA backend must be available");
    let model = model();
    let batch = batch();
    let host = model.forward(&batch).unwrap().logits().data().to_vec();
    let device = model
        .forward_cuda(&batch, &cuda)
        .unwrap()
        .logits()
        .data()
        .to_vec();
    close(&device, &host, "uncached small-budget forward");

    let mut trainer = Trainer::new(
        model,
        TrainConfig {
            lr: 0.001,
            beta1: 0.9,
            beta2: 0.95,
            epsilon: 1e-8,
            weight_decay: 0.0,
            max_grad_norm: 1.0,
        },
    )
    .unwrap();
    let report = trainer
        .train_accumulated_cuda([&batch], 0.001, &cuda)
        .unwrap();
    assert_eq!(report.step, 1);
    let stats = cuda.weight_cache_stats();
    assert_eq!(stats.hits, 0);
    assert_eq!(stats.cached_device_bytes, 0);
    assert_eq!(stats.cached_host_bytes, 0);
    let input_stats = cuda.linear_input_cache_stats();
    assert_eq!(input_stats.hits, 0);
    assert_eq!(input_stats.cached_device_bytes, 0);
    assert_eq!(input_stats.cached_host_bytes, 0);
}
