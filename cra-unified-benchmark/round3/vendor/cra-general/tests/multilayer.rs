//! Multi-layer causal-LM integration checks.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use cra_general::inference_checkpoint;
use cra_general::lm::cache_generation::{
    generate_cached_streaming_prefill_with_sampling, generate_cached_with_sampling,
    greedy_generate_cached,
};
use cra_general::lm::generation::{GenerationSampling, greedy_generate_low_memory};
use cra_general::lm::{GeneralCraLm, TokenBatch};
use cra_general::train::{TrainConfig, Trainer};
use cra_general::weights::init_lm_with_layers;
use cra_general::{LmConfig, Mask, TextTokenizer};

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(label: &str) -> Self {
        let id = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "cra-general-multilayer-{}-{id}-{label}",
            std::process::id()
        ));
        fs::create_dir(&path).expect("create scratch directory");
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
    LmConfig::new(256, 4, 1, 2, 6).expect("valid model configuration")
}

fn make_model(layers: usize, seed: u64) -> GeneralCraLm {
    let config = config();
    let weights = init_lm_with_layers(&config, layers, seed).expect("initialize layers");
    GeneralCraLm::new_with_layers(config, weights, layers).expect("construct model")
}

fn batch() -> TokenBatch {
    let shape = vec![2, 5];
    let ids = vec![0, 1, 2, 3, 4, 4, 2, 1, 3, 0];
    let valid = Mask::new(shape.clone(), vec![true; ids.len()]).expect("valid mask");
    TokenBatch::from_i64(shape, ids, Some(valid)).expect("token batch")
}

fn train_config() -> TrainConfig {
    TrainConfig {
        lr: 0.01,
        beta1: 0.9,
        beta2: 0.95,
        epsilon: 1e-8,
        weight_decay: 0.0,
        max_grad_norm: 10.0,
    }
}

fn rehash_checkpoint(bytes: &mut [u8]) {
    let checksum_offset = bytes.len() - 8;
    let mut checksum = 0xcbf2_9ce4_8422_2325u64;
    for &byte in &bytes[..checksum_offset] {
        checksum = (checksum ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    bytes[checksum_offset..].copy_from_slice(&checksum.to_le_bytes());
}

#[test]
fn multiple_layers_preserve_causality_and_ignore_padding_ids() {
    let model = make_model(2, 41);
    let shape = vec![1, 4];
    let valid = Mask::new(shape.clone(), vec![true, true, false, true]).unwrap();

    let first = TokenBatch::from_i64(shape.clone(), vec![1, 2, 7, 3], Some(valid.clone())).unwrap();
    let changed_padding =
        TokenBatch::from_i64(shape.clone(), vec![1, 2, -999, 3], Some(valid.clone())).unwrap();
    let changed_future = TokenBatch::from_i64(shape, vec![1, 2, 7, 5], Some(valid)).unwrap();

    let reference_logits = model.forward(&first).unwrap().logits().clone();
    let padding_logits = model.forward(&changed_padding).unwrap().logits().clone();
    let future_logits = model.forward(&changed_future).unwrap().logits().clone();
    let vocab = model.config().vocab_size;

    assert_eq!(reference_logits, padding_logits);
    assert!(
        reference_logits.data()[2 * vocab..3 * vocab]
            .iter()
            .all(|value| *value == 0.0)
    );
    assert_eq!(
        &reference_logits.data()[..2 * vocab],
        &future_logits.data()[..2 * vocab],
        "changing a future token must not alter earlier positions"
    );
}

#[test]
fn loss_gradients_reach_each_untied_core_layer() {
    let model = make_model(2, 7);
    assert_ne!(
        model
            .weights()
            .tensor("core.layers.0.output.weight")
            .unwrap(),
        model
            .weights()
            .tensor("core.layers.1.output.weight")
            .unwrap(),
        "the core layers must own independent parameters"
    );
    let forward = model.forward(&batch()).unwrap();
    let loss = forward.next_token_loss().unwrap();
    let gradients = forward.backward(&loss.cotangent).unwrap();

    assert!(loss.mean.is_finite());
    for layer in 0..2 {
        let prefix = format!("core.layers.{layer}.");
        let layer_gradients: Vec<_> = gradients
            .params()
            .iter()
            .filter(|(name, _)| name.starts_with(&prefix))
            .collect();
        assert!(
            !layer_gradients.is_empty(),
            "missing gradients for {prefix}"
        );
        assert!(
            layer_gradients
                .iter()
                .flat_map(|(_, values)| values.iter())
                .all(|value| value.is_finite())
        );
        assert!(
            layer_gradients
                .iter()
                .any(|(_, values)| values.iter().any(|value| *value != 0.0))
        );
    }
}

#[test]
fn multilayer_training_checkpoint_restores_optimizer_and_resumes_exactly() {
    let scratch = ScratchDir::new("resume");
    let checkpoint = scratch.join("train.bin");
    let mut original = Trainer::new(make_model(2, 23), train_config()).unwrap();
    let initial = original.model().weights().clone();
    let data = batch();

    let first_report = original.train_step(&data, 0.01).unwrap();
    assert_eq!(first_report.step, 1);
    for layer in 0..2 {
        let prefix = format!("core.layers.{layer}.");
        assert!(
            original
                .model()
                .weights()
                .iter()
                .filter(|(name, _)| name.starts_with(&prefix))
                .any(|(name, tensor)| tensor != initial.tensor(name).unwrap())
        );
    }

    original.save_checkpoint(&checkpoint).unwrap();
    let mut resumed = Trainer::load_checkpoint(&checkpoint).unwrap();
    assert_eq!(resumed.model().layer_count(), 2);
    assert_eq!(resumed.step_count(), 1);
    assert_eq!(original.model().weights(), resumed.model().weights());

    for expected_step in 2..=3 {
        let left = original.train_step(&data, 0.01).unwrap();
        let right = resumed.train_step(&data, 0.01).unwrap();
        assert_eq!(left.step, expected_step);
        assert_eq!(right.step, expected_step);
        assert_eq!(left.loss.to_bits(), right.loss.to_bits());
        assert_eq!(left.grad_norm.to_bits(), right.grad_norm.to_bits());
        assert_eq!(
            left.clipping_scale.to_bits(),
            right.clipping_scale.to_bits()
        );
        assert_eq!(original.model().weights(), resumed.model().weights());
    }
}

#[test]
fn multilayer_inference_bundle_and_cached_generation_round_trip() {
    let scratch = ScratchDir::new("inference");
    let path = scratch.join("model.bin");
    let model = make_model(2, 13);
    let tokenizer = TextTokenizer::Byte;

    inference_checkpoint::save_new(&path, &model, &tokenizer).unwrap();
    let (loaded, loaded_tokenizer) = inference_checkpoint::load_any(&path).unwrap();
    assert_eq!(loaded.layer_count(), 2);
    assert_eq!(loaded.weights(), model.weights());
    assert_eq!(loaded_tokenizer, tokenizer);
    assert_eq!(
        greedy_generate_low_memory(&loaded, &[1, 3], 3, None).unwrap(),
        greedy_generate_low_memory(&model, &[1, 3], 3, None).unwrap()
    );

    let expected = greedy_generate_low_memory(&loaded, &[1, 3], 3, None).unwrap();
    assert_eq!(
        greedy_generate_cached(&loaded, &[1, 3], 3, None).unwrap(),
        expected
    );
    assert_eq!(
        generate_cached_with_sampling(&loaded, &[1, 3], 3, None, GenerationSampling::Greedy)
            .unwrap(),
        expected
    );
    assert_eq!(
        generate_cached_streaming_prefill_with_sampling(
            &loaded,
            &[1, 3],
            3,
            None,
            GenerationSampling::Greedy
        )
        .unwrap(),
        expected
    );

    let single_layer = make_model(1, 13);
    assert_eq!(
        generate_cached_with_sampling(&loaded, &[1, 3], 0, None, GenerationSampling::Greedy)
            .unwrap(),
        vec![1, 3],
        "zero-token requests do not construct a cache"
    );
    assert_eq!(
        greedy_generate_cached(&single_layer, &[1, 3], 0, None).unwrap(),
        vec![1, 3]
    );
}

#[test]
fn checkpoint_loaders_reject_overflowing_model_dimensions() {
    let scratch = ScratchDir::new("overflowing-checkpoint");
    let checkpoint = scratch.join("train.bin");
    Trainer::new(make_model(1, 31), train_config())
        .unwrap()
        .save_checkpoint(&checkpoint)
        .unwrap();

    let mut bytes = fs::read(&checkpoint).unwrap();
    // CRAGEN01 version 2 layout: magic, version, optimizer backend, then the
    // five u64 model fields (vocab size before width).
    bytes[24..32].copy_from_slice(&u64::MAX.to_le_bytes());
    rehash_checkpoint(&mut bytes);
    fs::write(&checkpoint, bytes).unwrap();

    let training_error = Trainer::load_checkpoint(&checkpoint)
        .err()
        .expect("training loader rejects the overflowing model width");
    assert!(training_error.to_string().contains("overflow"));
    let inference_error = inference_checkpoint::load_any(&checkpoint)
        .err()
        .expect("inference loader rejects the overflowing model width");
    assert!(inference_error.to_string().contains("overflow"));

    let bundle = scratch.join("inference.bin");
    inference_checkpoint::save_new(&bundle, &make_model(1, 37), &TextTokenizer::Byte).unwrap();
    let mut bytes = fs::read(&bundle).unwrap();
    // CRAINF01 is followed directly by five u64 model fields.
    bytes[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
    rehash_checkpoint(&mut bytes);
    fs::write(&bundle, bytes).unwrap();
    let bundle_error = inference_checkpoint::load(&bundle)
        .err()
        .expect("inference bundle loader rejects the overflowing model width");
    assert!(bundle_error.to_string().contains("overflow"));
}
