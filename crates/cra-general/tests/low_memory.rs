use cra_general::core::{Batch, GeneralCra, Gradients};
use cra_general::lm::{GeneralCraLm, TokenBatch};
use cra_general::train::{TrainConfig, Trainer};
use cra_general::{CoreConfig, LmConfig, Mask, Tensor, init_core, init_lm};

fn batch() -> TokenBatch {
    let shape = vec![2, 5];
    TokenBatch::from_i64(
        shape.clone(),
        vec![0, 1, 2, 3, 4, 4, 2, 1, 0, 3],
        Some(
            Mask::new(
                shape,
                vec![true, true, true, true, true, true, true, true, false, false],
            )
            .unwrap(),
        ),
    )
    .unwrap()
}

fn model(seed: u64) -> GeneralCraLm {
    let config = LmConfig::new(5, 3, 2, 3, 5).unwrap();
    GeneralCraLm::new(config, init_lm(&config, seed)).unwrap()
}

fn assert_core_parity(tokens: usize, causal: bool, pair_cap: usize, valid: Vec<bool>, seed: u64) {
    let config = CoreConfig::new(3, 4, 2, pair_cap, tokens).unwrap();
    let core = GeneralCra::new(config, init_core(&config, seed)).unwrap();
    let x = Tensor::from_vec(
        vec![1, tokens, 3],
        (0..tokens * 3)
            .map(|index| (index as f64 - 7.0) / 13.0)
            .collect(),
    )
    .unwrap();
    let mask = Mask::new(vec![1, tokens], valid).unwrap();
    let batch = Batch::new(x, Some(mask));
    let full = core.forward(&batch, causal).unwrap();
    let compact = core.forward_low_memory(&batch, causal).unwrap();
    assert!(full.value("pair_scores").is_some());
    assert!(compact.value("pair_scores").is_none());
    assert_eq!(full.output(), compact.output());
    assert_eq!(full.selection(), compact.selection());
    let cotangent = Tensor::from_vec(
        vec![1, tokens, 3],
        (0..tokens * 3)
            .map(|index| (index as f64 - 4.0) / 17.0)
            .collect(),
    )
    .unwrap();
    let full_grad: Gradients = full.backward(&cotangent).unwrap();
    let compact_grad: Gradients = compact.backward(&cotangent).unwrap();
    for (name, expected) in full_grad.params() {
        assert_eq!(
            expected,
            compact_grad.param(name).unwrap(),
            "T={tokens}, causal={causal}, cap={pair_cap}, parameter {name}"
        );
    }
    assert_eq!(full_grad.input(), compact_grad.input());
}

#[test]
fn low_memory_core_matches_causal_noncausal_and_sparse_edges() {
    assert_core_parity(5, true, 64, vec![true; 5], 41);
    assert_core_parity(5, false, 64, vec![true; 5], 43);
    // A causal sequence of length two has sources but no legal ordered pairs.
    assert_core_parity(2, true, 8, vec![true; 2], 47);
    assert_core_parity(4, false, 5, vec![false; 4], 53);
}

#[test]
fn low_memory_mode_handles_moderate_noncausal_length() {
    assert_core_parity(16, false, 3, vec![true; 16], 59);
}

#[test]
fn low_memory_forward_and_backward_match_materialized_pair_grid() {
    let model = model(17);
    let batch = batch();
    let full = model.forward(&batch).unwrap();
    let low = model.forward_low_memory(&batch).unwrap();
    assert!(full.value("core.pair_scores").is_some());
    assert!(low.value("core.pair_scores").is_none());
    assert_eq!(
        full.value("core.selected_scores").unwrap(),
        low.value("core.selected_scores").unwrap()
    );
    assert_eq!(
        full.value("core.selected_weights").unwrap(),
        low.value("core.selected_weights").unwrap()
    );
    assert_eq!(full.logits(), low.logits());

    let cotangent = Tensor::from_vec(
        vec![2, 5, 5],
        (0..50).map(|i| (i as f64 - 17.0) / 31.0).collect(),
    )
    .unwrap();
    let full_grad = full.backward(&cotangent).unwrap();
    let low_grad = low.backward(&cotangent).unwrap();
    for (name, expected) in full_grad.params() {
        assert_eq!(expected, low_grad.param(name).unwrap(), "parameter {name}");
    }
    assert_eq!(full_grad.input(), low_grad.input());
}

#[test]
fn low_memory_training_matches_standard_update() {
    let config = TrainConfig {
        lr: 0.003,
        beta1: 0.9,
        beta2: 0.95,
        epsilon: 1e-8,
        weight_decay: 0.01,
        max_grad_norm: 1.0,
    };
    let mut full = Trainer::new(model(23), config).unwrap();
    let mut low = Trainer::new(model(23), config).unwrap();
    let batch = batch();
    let expected = full.train_step(&batch, config.lr).unwrap();
    let actual = low.train_step_low_memory(&batch, config.lr).unwrap();
    assert_eq!(expected, actual);
    for (name, tensor) in full.model().weights().iter() {
        assert_eq!(
            tensor,
            low.model().weights().tensor(name).unwrap(),
            "parameter {name}"
        );
    }
}

#[test]
fn low_memory_accumulation_matches_standard_accumulation() {
    let config = TrainConfig {
        lr: 0.003,
        beta1: 0.9,
        beta2: 0.95,
        epsilon: 1e-8,
        weight_decay: 0.01,
        max_grad_norm: 1.0,
    };
    let a = batch();
    let b = batch();
    let mut full = Trainer::new(model(31), config).unwrap();
    let mut low = Trainer::new(model(31), config).unwrap();
    let expected = full.train_accumulated([&a, &b], config.lr).unwrap();
    let actual = low
        .train_accumulated_low_memory([&a, &b], config.lr)
        .unwrap();
    assert_eq!(expected, actual);
    for (name, tensor) in full.model().weights().iter() {
        assert_eq!(
            tensor,
            low.model().weights().tensor(name).unwrap(),
            "parameter {name}"
        );
    }
}
