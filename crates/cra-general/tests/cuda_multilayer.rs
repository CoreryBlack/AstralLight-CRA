//! Two-layer CUDA acceptance for the native CRA language model.
//!
//! This test is intentionally ignored by default because it requires a CUDA
//! device. Optional pair-selector and AdamW PTX use the same explicit trust
//! tokens and environment variables as `cuda_lm` and `cuda_text_cli`.
#![cfg(all(feature = "cuda", unix))]

use std::ffi::CString;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use cra_general::gpu::CudaBackend;
use cra_general::inference_checkpoint;
use cra_general::lm::generation::greedy_generate_cuda_low_memory;
use cra_general::lm::{GeneralCraLm, TokenBatch};
use cra_general::train::{TrainConfig, Trainer};
use cra_general::weights::init_lm_with_layers;
use cra_general::{LmConfig, Mask, TextTokenizer};
use cra_gpu::{TrustedGeneralAdamwPtx, TrustedGeneralPairPtx};

const LAYERS: usize = 2;
const TOLERANCE: f64 = 1.0e-3;

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new() -> Self {
        static NEXT_DIR: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("cra-cuda-multilayer-{}-{id}", std::process::id()));
        fs::create_dir(&path).expect("create CUDA multilayer scratch directory");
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

fn config() -> LmConfig {
    LmConfig::new(256, 4, 1, 2, 5).expect("valid two-layer CUDA test configuration")
}

fn model() -> GeneralCraLm {
    let config = config();
    let weights = init_lm_with_layers(&config, LAYERS, 42).expect("initialize two layers");
    GeneralCraLm::new_with_layers(config, weights, LAYERS).expect("construct two-layer model")
}

fn batch() -> TokenBatch {
    let shape = vec![2, 5];
    let ids = vec![1, 2, 3, 4, -999, 3, 4, 5, -999, -999];
    let valid = Mask::new(
        shape.clone(),
        vec![
            true, true, true, true, false, true, true, true, false, false,
        ],
    )
    .expect("valid padding mask");
    TokenBatch::from_i64(shape, ids, Some(valid)).expect("valid padded token batch")
}

fn train_config() -> TrainConfig {
    TrainConfig {
        lr: 0.01,
        beta1: 0.9,
        beta2: 0.95,
        epsilon: 1e-8,
        weight_decay: 0.0,
        max_grad_norm: 1.0,
    }
}

fn read_trusted_ptx(variable: &str) -> Option<CString> {
    std::env::var_os(variable).map(|path| {
        CString::new(fs::read(path).expect("read trusted PTX"))
            .expect("trusted PTX contains no NUL byte")
    })
}

fn open_cuda() -> CudaBackend {
    let ordinal = std::env::var("CRA_GPU_TEST_ORDINAL").unwrap_or_else(|_| "0".into());
    let ordinal = ordinal.parse::<i32>().expect("valid CUDA device ordinal");
    if let Some(ptx) = read_trusted_ptx("CRA_GPU_GENERAL_PAIR_SELECT_F64_PTX") {
        // SAFETY: this opt-in PTX must be built from the repository's
        // general_pair_select_f64.cu with its documented ABI and strict FP64
        // flags. Arbitrary PTX can execute code on the device.
        let trusted = unsafe { TrustedGeneralPairPtx::new(ptx) };
        CudaBackend::open_with_pair_select_ptx(ordinal, 512 << 20, &trusted)
            .expect("open CUDA with trusted FP64 pair selector")
    } else {
        CudaBackend::open(ordinal, 512 << 20).expect("open CUDA device")
    }
}

fn close(actual: &[f64], expected: &[f64], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} length");
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= TOLERANCE * (1.0 + expected.abs()),
            "{label}[{index}]: CUDA {actual}, CPU {expected}"
        );
    }
}

fn assert_layer_updated(before: &GeneralCraLm, after: &GeneralCraLm) {
    assert_eq!(before.layer_count(), LAYERS);
    assert_eq!(after.layer_count(), LAYERS);
    for layer in 0..LAYERS {
        let prefix = format!("core.layers.{layer}.");
        let changed = before
            .weights()
            .iter()
            .filter(|(name, _)| name.starts_with(&prefix))
            .any(|(name, weight)| weight != after.weights().tensor(name).unwrap());
        assert!(changed, "CUDA training did not update layer {layer}");
    }
}

fn make_trainer(
    initial: &GeneralCraLm,
    cuda: &CudaBackend,
    adamw_ptx: Option<&TrustedGeneralAdamwPtx>,
) -> Trainer {
    let mut trainer = Trainer::new(initial.clone(), train_config()).expect("create trainer");
    if let Some(ptx) = adamw_ptx {
        trainer
            .enable_cuda_adamw(cuda, ptx)
            .expect("enable explicitly trusted CUDA AdamW");
    }
    trainer
}

fn restore_trainer(
    path: &Path,
    cuda: &CudaBackend,
    adamw_ptx: Option<&TrustedGeneralAdamwPtx>,
) -> Trainer {
    match adamw_ptx {
        Some(ptx) => Trainer::load_checkpoint_cuda(path, cuda, ptx)
            .expect("restore CUDA AdamW multilayer checkpoint"),
        None => Trainer::load_checkpoint(path).expect("restore host AdamW multilayer checkpoint"),
    }
}

#[test]
#[ignore = "requires 64-bit Linux CUDA with libcuda and cuBLAS; optional PTX variables enable CUDA pair selection and CUDA AdamW"]
fn cuda_two_layer_low_memory_training_checkpoint_and_inference() {
    let cuda = open_cuda();
    let adamw_ptx = read_trusted_ptx("CRA_GPU_GENERAL_ADAMW_PTX").map(|ptx| {
        // SAFETY: this opt-in PTX must be built from the repository's
        // general_adamw.cu with its documented ABI and strict FP32 flags.
        unsafe { TrustedGeneralAdamwPtx::new(ptx) }
    });
    let initial = model();
    let batch = batch();

    // Compare the complete low-memory forward and reverse path, including
    // named gradients from both untied layers.
    let cpu_forward = initial.forward_low_memory(&batch).unwrap();
    let cuda_forward = initial.forward_cuda_low_memory(&batch, &cuda).unwrap();
    close(
        cuda_forward.logits().data(),
        cpu_forward.logits().data(),
        "two-layer low-memory logits",
    );
    let (cpu_loss, cpu_gradients) = cpu_forward.loss_and_backward().unwrap();
    let (cuda_loss, cuda_gradients) = cuda_forward.loss_and_backward().unwrap();
    assert!(
        (cuda_loss.mean - cpu_loss.mean).abs() <= TOLERANCE * (1.0 + cpu_loss.mean.abs()),
        "CUDA loss {} differs from CPU loss {}",
        cuda_loss.mean,
        cpu_loss.mean
    );
    for (name, expected) in cpu_gradients.params() {
        close(
            cuda_gradients.param(name).expect("CUDA gradient key"),
            expected,
            name,
        );
    }
    for layer in 0..LAYERS {
        let prefix = format!("core.layers.{layer}.");
        assert!(
            cuda_gradients
                .params()
                .iter()
                .filter(|(name, _)| name.starts_with(&prefix))
                .any(|(_, values)| values.iter().any(|value| *value != 0.0)),
            "CUDA gradients did not reach layer {layer}"
        );
    }

    // Compare uninterrupted two-step training with save/restore after step
    // one. This also checks that both layers change in the CUDA training path.
    let scratch = ScratchDir::new();
    let full_path = scratch.join("full.bin");
    let partial_path = scratch.join("partial.bin");
    let resumed_path = scratch.join("resumed.bin");
    let mut full = make_trainer(&initial, &cuda, adamw_ptx.as_ref());
    full.train_accumulated_cuda_low_memory([&batch], 0.01, &cuda)
        .unwrap();
    full.train_accumulated_cuda_low_memory([&batch], 0.01, &cuda)
        .unwrap();
    full.save_checkpoint(&full_path).unwrap();

    let mut partial = make_trainer(&initial, &cuda, adamw_ptx.as_ref());
    partial
        .train_accumulated_cuda_low_memory([&batch], 0.01, &cuda)
        .unwrap();
    assert_layer_updated(&initial, partial.model());
    partial.save_checkpoint(&partial_path).unwrap();
    let mut resumed = restore_trainer(&partial_path, &cuda, adamw_ptx.as_ref());
    assert_eq!(resumed.model().layer_count(), LAYERS);
    assert_eq!(resumed.step_count(), 1);
    assert_eq!(resumed.model().weights(), partial.model().weights());
    resumed
        .train_accumulated_cuda_low_memory([&batch], 0.01, &cuda)
        .unwrap();
    resumed.save_checkpoint(&resumed_path).unwrap();
    assert_eq!(
        fs::read(full_path).unwrap(),
        fs::read(resumed_path).unwrap(),
        "resumed CUDA training must match uninterrupted training"
    );
    assert_layer_updated(&initial, resumed.model());

    // Exercise the multilayer inference bundle and CUDA low-memory generation.
    let bundle_path = scratch.join("model.infer");
    inference_checkpoint::save_new(&bundle_path, resumed.model(), &TextTokenizer::Byte).unwrap();
    let (loaded, tokenizer) = inference_checkpoint::load_any(&bundle_path).unwrap();
    assert_eq!(loaded.layer_count(), LAYERS);
    assert_eq!(tokenizer, TextTokenizer::Byte);
    let expected =
        greedy_generate_cuda_low_memory(resumed.model(), &[1, 2], 2, None, &cuda).unwrap();
    let actual = greedy_generate_cuda_low_memory(&loaded, &[1, 2], 2, None, &cuda).unwrap();
    assert_eq!(actual, expected);
}
