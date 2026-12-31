//! Contract tests for the numeric and error boundaries that the fixture cases
//! do not exercise directly.
//!
//! These pin configuration validation, input/mask messages, the relative
//! non-finite parameter name, the `address projection` / `content projection`
//! labels, LM token-validity rules, the zero-logits / non-adjacent-pair loss
//! contract, and the all-padding non-finite embedding/head behaviour.

mod support;

use cra_general::core::{Batch, GeneralCra};
use cra_general::lm::{GeneralCraLm, TokenBatch};
use cra_general::select::select;
use cra_general::{CoreConfig, Error, LmConfig, Mask, Tensor, Weights, init_core, init_lm};
use support::{assert_all_exact_zero, zero_core_weights};

const MASK_MESSAGE: &str = "valid_mask must be bool, colocated, and match token_ids";
const EMPTY_MESSAGE: &str = "token_ids batch and sequence must be nonempty and within max_tokens";
const VOCAB_MESSAGE: &str = "valid token IDs must be within the vocabulary";
const PAIR_MESSAGE: &str = "next-token loss requires at least one adjacent valid pair";

fn tiny_lm(
    vocab: usize,
    width: usize,
    slots: usize,
    pair_cap: usize,
    max_tokens: usize,
    seed: u64,
) -> GeneralCraLm {
    let config = LmConfig::new(vocab, width, slots, pair_cap, max_tokens).expect("LM config");
    GeneralCraLm::new(config, init_lm(&config, seed)).expect("LM model")
}

fn token_batch(shape: [usize; 2], ids: Vec<i64>, valid: Option<Vec<bool>>) -> TokenBatch {
    let mask = valid.map(|data| Mask::new(vec![shape[0], shape[1]], data).expect("mask"));
    TokenBatch::from_i64(vec![shape[0], shape[1]], ids, mask).expect("token batch")
}

fn tiny_core(config: CoreConfig) -> GeneralCra {
    GeneralCra::new(config, init_core(&config, 3)).expect("core model")
}

#[test]
fn core_and_lm_configs_reject_zero_fields_with_the_reference_field_names() {
    for (field, error) in [
        ("input_width", CoreConfig::new(0, 2, 1, 1, 1).unwrap_err()),
        ("width", CoreConfig::new(2, 0, 1, 1, 1).unwrap_err()),
        ("slots", CoreConfig::new(2, 2, 0, 1, 1).unwrap_err()),
        ("pair_cap", CoreConfig::new(2, 2, 1, 0, 1).unwrap_err()),
        ("max_tokens", CoreConfig::new(2, 2, 1, 1, 0).unwrap_err()),
    ] {
        assert_eq!(
            error,
            Error::Config(format!("{field} must be a positive integer")),
            "core field {field}"
        );
    }
    for (field, error) in [
        ("vocab_size", LmConfig::new(0, 2, 1, 1, 1).unwrap_err()),
        ("width", LmConfig::new(4, 0, 1, 1, 1).unwrap_err()),
        ("slots", LmConfig::new(4, 2, 0, 1, 1).unwrap_err()),
        ("pair_cap", LmConfig::new(4, 2, 1, 0, 1).unwrap_err()),
        ("max_tokens", LmConfig::new(4, 2, 1, 1, 0).unwrap_err()),
    ] {
        assert_eq!(
            error,
            Error::Config(format!("{field} must be a positive integer")),
            "LM field {field}"
        );
    }
}

#[test]
fn core_input_validation_messages_match_python() {
    let config = CoreConfig::new(2, 2, 1, 1, 2).expect("config");
    let model = tiny_core(config);

    let rank_two = Tensor::from_vec(vec![2, 2], vec![1.0; 4]).expect("tensor");
    assert_eq!(
        model
            .forward(&Batch::new(rank_two, None), false)
            .unwrap_err(),
        Error::Value("x must be a tensor with shape [B, T, D]".to_owned())
    );

    let empty_batch = Tensor::zeros(vec![0, 2, 2]).expect("tensor");
    assert_eq!(
        model
            .forward(&Batch::new(empty_batch, None), false)
            .unwrap_err(),
        Error::Value("batch and token dimensions must be positive".to_owned())
    );
    let empty_sequence = Tensor::zeros(vec![1, 0, 2]).expect("tensor");
    assert_eq!(
        model
            .forward(&Batch::new(empty_sequence, None), false)
            .unwrap_err(),
        Error::Value("batch and token dimensions must be positive".to_owned())
    );

    let wide = Tensor::zeros(vec![1, 2, 3]).expect("tensor");
    assert_eq!(
        model.forward(&Batch::new(wide, None), false).unwrap_err(),
        Error::Value("expected input width 2, got 3".to_owned())
    );

    let long = Tensor::zeros(vec![1, 3, 2]).expect("tensor");
    assert_eq!(
        model.forward(&Batch::new(long, None), false).unwrap_err(),
        Error::Value("sequence length 3 exceeds max_tokens=2".to_owned())
    );

    let x = Tensor::from_vec(vec![1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]).expect("tensor");
    let bad_mask = Mask::new(vec![1, 3], vec![true; 3]).expect("mask");
    assert_eq!(
        model
            .forward(&Batch::new(x.clone(), Some(bad_mask)), false)
            .unwrap_err(),
        Error::Value("valid_mask must have shape [B, T]".to_owned())
    );

    let nan = Tensor::from_vec(vec![1, 2, 2], vec![1.0, f64::NAN, 3.0, 4.0]).expect("tensor");
    let mask = Mask::new(vec![1, 2], vec![true, true]).expect("mask");
    assert_eq!(
        model
            .forward(&Batch::new(nan, Some(mask)), false)
            .unwrap_err(),
        Error::Value("valid tokens must contain only finite values".to_owned())
    );

    // Padding NaN is not inspected; it is overwritten with exact zeros.
    let padded_nan =
        Tensor::from_vec(vec![1, 2, 2], vec![1.0, 2.0, f64::NAN, 1e308]).expect("tensor");
    let mask = Mask::new(vec![1, 2], vec![true, false]).expect("mask");
    model
        .forward(&Batch::new(padded_nan, Some(mask)), true)
        .expect("padding-only non-finite input must be accepted");
}

#[test]
fn non_finite_parameters_use_the_relative_name_without_core_prefix() {
    let config = CoreConfig::new(1, 1, 1, 1, 2).expect("config");
    let mut weights = init_core(&config, 3);
    weights.tensor_mut("init_target.weight").unwrap().data_mut()[0] = f64::INFINITY;
    let model = GeneralCra::new(config, weights).expect("model");
    let x = Tensor::from_vec(vec![1, 2, 1], vec![1.0, 1.0]).expect("tensor");
    let error = model.forward(&Batch::new(x, None), false).unwrap_err();
    assert_eq!(
        error,
        Error::NonFiniteParam("init_target.weight".to_owned())
    );
    assert_eq!(
        error.to_string(),
        "non-finite values in parameter init_target.weight"
    );
    assert!(!error.to_string().contains("core."));
}

#[test]
fn address_and_content_projection_labels_are_reported() {
    let config = CoreConfig::new(1, 1, 1, 1, 2).expect("config");
    let x = Tensor::from_vec(vec![1, 2, 1], vec![2.0, 2.0]).expect("tensor");

    for (parameter, label) in [
        ("address.weight", "address projection"),
        ("content.weight", "content projection"),
    ] {
        let mut weights = zero_core_weights(&config);
        weights.tensor_mut(parameter).unwrap().data_mut()[0] = 1e308;
        let model = GeneralCra::new(config, weights).expect("model");
        let error = model
            .forward(&Batch::new(x.clone(), None), false)
            .unwrap_err();
        assert_eq!(error, Error::NonFinite(label.to_owned()));
        assert_eq!(error.to_string(), format!("non-finite values in {label}"));
    }
}

#[test]
fn lm_token_batch_and_forward_validation_messages_match_python() {
    let model = tiny_lm(5, 2, 1, 1, 4, 7);

    // `from_i64` checks only rank/layout; vocabulary bounds belong to forward.
    assert_eq!(
        TokenBatch::from_i64(vec![6], vec![0; 6], None).unwrap_err(),
        Error::Value("token_ids must have shape [B, T]".to_owned())
    );
    let wrong_mask = Mask::new(vec![3, 2], vec![true; 6]).expect("mask");
    assert_eq!(
        TokenBatch::from_i64(vec![2, 3], vec![0; 6], Some(wrong_mask)).unwrap_err(),
        Error::Value(MASK_MESSAGE.to_owned())
    );
    let out_of_vocab =
        TokenBatch::from_i64(vec![1, 2], vec![1, 99], None).expect("from_i64 must not range-check");
    assert_eq!(
        model.forward(&out_of_vocab).unwrap_err(),
        Error::Value(VOCAB_MESSAGE.to_owned())
    );

    let empty_batch = token_batch([0, 2], Vec::new(), Some(Vec::new()));
    assert_eq!(
        model.forward(&empty_batch).unwrap_err(),
        Error::Value(EMPTY_MESSAGE.to_owned())
    );
    let empty_sequence = token_batch([2, 0], Vec::new(), Some(Vec::new()));
    assert_eq!(
        model.forward(&empty_sequence).unwrap_err(),
        Error::Value(EMPTY_MESSAGE.to_owned())
    );
    let too_long = token_batch([1, 5], vec![0, 1, 2, 3, 4], None);
    assert_eq!(
        model.forward(&too_long).unwrap_err(),
        Error::Value(EMPTY_MESSAGE.to_owned())
    );

    let negative = token_batch([1, 2], vec![-1, 0], None);
    assert_eq!(
        model.forward(&negative).unwrap_err(),
        Error::Value(VOCAB_MESSAGE.to_owned())
    );

    // Padding IDs are never gathered or range-checked.
    let padding = token_batch([1, 2], vec![1, 12345], Some(vec![true, false]));
    let forward = model.forward(&padding).expect("padding ID accepted");
    assert_all_exact_zero(&forward.logits().data()[5..10], "padding token logits row");
}

#[test]
fn lm_loss_requires_adjacent_valid_pairs_and_counts_them_correctly() {
    let model = tiny_lm(5, 2, 1, 1, 4, 9);
    // Only (t=2, t=3) is an adjacent valid pair for [T, F, T, T].
    let one_pair = token_batch(
        [1, 4],
        vec![0, 1, 2, 3],
        Some(vec![true, false, true, true]),
    );
    let (mean, supervised) = model
        .next_token_loss(&one_pair)
        .expect("one supervised pair");
    assert_eq!(supervised, 1);
    assert!(mean.is_finite() && mean > 0.0);

    let no_pairs = token_batch(
        [1, 4],
        vec![0, 1, 2, 3],
        Some(vec![true, false, true, false]),
    );
    assert_eq!(
        model.next_token_loss(&no_pairs).unwrap_err(),
        Error::Value(PAIR_MESSAGE.to_owned())
    );
}

#[test]
fn lm_valid_embeddings_are_checked_but_padding_only_embeddings_are_not() {
    let config = LmConfig::new(5, 2, 1, 1, 4).expect("config");
    let mut weights = init_lm(&config, 3);
    weights
        .tensor_mut("token_embedding.weight")
        .unwrap()
        .data_mut()[0] = f64::INFINITY;
    let model = GeneralCraLm::new(config, weights).expect("model");
    let valid = token_batch([1, 2], vec![0, 1], None);
    assert_eq!(
        model.forward(&valid).unwrap_err(),
        Error::Value("valid tokens must contain only finite values".to_owned())
    );

    // The same infinite row is padding-only in this batch and must be ignored.
    let config = LmConfig::new(5, 2, 1, 1, 4).expect("config");
    let mut weights = init_lm(&config, 3);
    weights
        .tensor_mut("token_embedding.weight")
        .unwrap()
        .data_mut()[2 * 2] = f64::INFINITY;
    let model = GeneralCraLm::new(config, weights).expect("model");
    let padding_only = token_batch([1, 3], vec![0, 1, 2], Some(vec![true, true, false]));
    let forward = model
        .forward(&padding_only)
        .expect("padding-only inf accepted");
    assert_all_exact_zero(
        &forward.logits().data()[10..15],
        "padding-only embedding logits",
    );
}

#[test]
fn all_padding_with_infinite_embeddings_and_head_is_exact_zero() {
    let config = LmConfig::new(5, 2, 1, 2, 4).expect("config");
    let mut weights = init_lm(&config, 3);
    for value in weights
        .tensor_mut("token_embedding.weight")
        .unwrap()
        .data_mut()
    {
        *value = f64::INFINITY;
    }
    for value in weights.tensor_mut("lm_head.weight").unwrap().data_mut() {
        *value = f64::INFINITY;
    }
    let model = GeneralCraLm::new(config, weights).expect("model");
    let all_padding = token_batch([1, 3], vec![0, 1, 2], Some(vec![false; 3]));
    let forward = model
        .forward(&all_padding)
        .expect("all-padding forward must skip the head");
    assert_all_exact_zero(forward.logits().data(), "all-padding infinite-head logits");
    assert_eq!(
        forward.next_token_loss().unwrap_err(),
        Error::Value(PAIR_MESSAGE.to_owned())
    );
}

#[test]
fn selection_contract_is_min_cap_and_exact_zero_for_invalid_slots() {
    let selection = select(&[1.0, 2.0, 3.0], &[true, true, false], 1, 3, 7).expect("selection");
    assert_eq!(selection.k, 3);
    assert_eq!(selection.indices.len(), 3);
    assert_eq!(selection.valid, vec![true, true, false]);
    assert_eq!(selection.weights[2], 0.0);
    assert!((selection.weights[0] + selection.weights[1] - 1.0).abs() <= 1e-15);
}

#[test]
fn zero_core_weights_have_the_exact_reference_keyset() {
    let config = CoreConfig::new(2, 2, 1, 1, 2).expect("config");
    let weights: Weights = zero_core_weights(&config);
    assert_eq!(weights.len(), 27);
    weights.validate_core(&config).expect("keyset");
}

#[test]
fn pool_weights_accept_finite_scores_whose_max_shift_overflows() {
    // `torch.softmax([1e308, -1e308])` is `[1, 0]`; the overflowed shift is
    // `-Infinity` and its exponential is exactly zero. The reference core does
    // not reject this, and neither may the Rust pool softmax.
    let config = CoreConfig::new(1, 1, 2, 1, 2).expect("pool overflow config");
    let mut weights = zero_core_weights(&config);
    weights
        .tensor_mut("slot_ids")
        .expect("slot ids")
        .data_mut()
        .copy_from_slice(&[100.0, -100.0]);
    weights
        .tensor_mut("pool_query.weight")
        .expect("pool query")
        .data_mut()[0] = 1e154;
    weights
        .tensor_mut("pool_state.weight")
        .expect("pool state")
        .data_mut()[0] = 1e154;

    let model = GeneralCra::new(config, weights).expect("pool overflow model");
    let x = Tensor::from_vec(vec![1, 2, 1], vec![1.0, 1.0]).expect("input");
    let forward = model
        .forward(&Batch::new(x, None), true)
        .expect("finite pool scores must not be rejected");
    let pool = forward.value("pool_weights").expect("pool weights node");
    // `pool_weights` is the compact `[active rows, slots]` node; in causal
    // mode only target 1 has a source, so there is exactly one active row.
    assert_eq!(pool.shape(), &[1, 2]);
    for row in pool.data().chunks(2) {
        assert!(
            row.iter().all(|value| value.is_finite()),
            "pool weights must stay finite: {row:?}"
        );
        assert!(
            (row.iter().sum::<f64>() - 1.0).abs() <= 1e-15,
            "pool weights must normalise: {row:?}"
        );
        assert_eq!(row.iter().filter(|value| **value == 0.0).count(), 1);
    }
}
