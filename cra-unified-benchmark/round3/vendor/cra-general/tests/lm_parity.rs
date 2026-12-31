//! Causal-LM parity against the one-shot PyTorch `f64` fixtures.
//!
//! Compares `[B, T, V]` logits (padding exactly zero), the next-token loss and
//! supervised-pair count (`abs = 1e-12`), the CE logits cotangent, all 31
//! `state_dict` parameter gradients, and every differentiable core node
//! gradient. The all-padding case must succeed with exact-zero logits even
//! though the fixture's embedding/head weights are infinite, and its loss must
//! raise the exact reference `ValueError`.

mod support;

use std::collections::BTreeMap;
use std::fs;

use cra_general::lm::{GeneralCraLm, LmForward};
use cra_general::{LmConfig, Mask, Weights, init_lm};
use serde::Deserialize;
use support::{
    active_rows, assert_all_exact_zero, assert_any_nonzero, assert_close, assert_close_one,
    case_expected_error, case_lm_config, case_token_batch, case_weights, densify_rows,
    load_lm_cases, recompute_pair_selection,
};

const ABS_TOL: f64 = 1e-12;
const REL_TOL: f64 = 1e-11;

#[test]
fn lm_forward_loss_and_gradients_match_python() {
    let cases = load_lm_cases();
    assert_eq!(cases.len(), 4, "LM fixture case count");

    for case in &cases {
        let config: LmConfig = case_lm_config(case);
        let weights: Weights = case_weights(case);
        let model = GeneralCraLm::new(config, weights)
            .unwrap_or_else(|error| panic!("case {} model construction: {error}", case.case));
        let batch = case_token_batch(case);
        let forward = model
            .forward(&batch)
            .unwrap_or_else(|error| panic!("case {} LM forward failed: {error}", case.case));

        let expected_output = case
            .output
            .as_ref()
            .unwrap_or_else(|| panic!("case {} has no output", case.case));
        assert_eq!(
            forward.logits().shape(),
            expected_output.shape.as_slice(),
            "case {} logits shape",
            case.case
        );
        assert_close(
            forward.logits().data(),
            &expected_output.f64_data(),
            ABS_TOL,
            REL_TOL,
            &format!("{} logits", case.case),
        );
        assert_padding_logits_are_exact_zero(case, &forward, &batch.valid);
        compare_lm_nodes(case, &forward, &batch.valid);

        if let Some(expected_error) = case_expected_error(case) {
            let error = forward
                .next_token_loss()
                .expect_err("all-padding loss must fail");
            assert_eq!(
                error.to_string(),
                expected_error.message,
                "case {} loss error message",
                case.case
            );
            assert!(
                matches!(error, cra_general::Error::Value(_)),
                "case {} expected ValueError, got {error:?}",
                case.case
            );
            continue;
        }

        let loss = forward
            .next_token_loss()
            .unwrap_or_else(|error| panic!("case {} loss failed: {error}", case.case));
        let fixture_loss = case
            .loss
            .as_ref()
            .unwrap_or_else(|| panic!("case {} has no loss fixture", case.case));
        assert_eq!(
            loss.supervised, fixture_loss.supervised,
            "case {} supervised pair count",
            case.case
        );
        assert_close_one(
            loss.mean,
            fixture_loss.mean,
            ABS_TOL,
            ABS_TOL,
            &format!("{} next-token loss", case.case),
        );
        assert_close(
            loss.cotangent.data(),
            &fixture_loss.cotangent.f64_data(),
            ABS_TOL,
            REL_TOL,
            &format!("{} loss cotangent", case.case),
        );

        // The zero-logits case has loss = ln(vocab). Float equality is not
        // exact, so the contract permits 1e-15 and M in {1, 2, 4, 5}; here M
        // is recorded as `supervised` and checked against the fixture.
        if case.case == "lm03_lm_zero_logits_loss" {
            let ln_vocab = (case.lm.as_ref().unwrap().vocab_size as f64).ln();
            assert!(
                (loss.mean - ln_vocab).abs() <= 1e-15,
                "case {} zero-logits loss {:?} != ln(vocab) {ln_vocab:?}",
                case.case,
                loss.mean
            );
            assert!(
                [1usize, 2, 4, 5].contains(&loss.supervised),
                "case {} supervised count {} outside the zero-logits contract set",
                case.case,
                loss.supervised
            );
        }

        let gradients = forward
            .backward(&loss.cotangent)
            .unwrap_or_else(|error| panic!("case {} backward failed: {error}", case.case));
        compare_lm_parameter_gradients(case, &gradients);
        compare_lm_node_gradients(case, &gradients, &batch.valid);
        check_lm_zero_sets(case, &gradients);

        if case.case == "lm01_lm_forward_loss" {
            check_embedding_gradient_rows(case, &gradients);
        }
    }
}

fn assert_padding_logits_are_exact_zero(case: &support::Case, forward: &LmForward, valid: &Mask) {
    let shape = forward.logits().shape();
    let vocab = shape[2];
    for (position, is_valid) in valid.data().iter().enumerate() {
        if !*is_valid {
            assert_all_exact_zero(
                &forward.logits().data()[position * vocab..(position + 1) * vocab],
                &format!("case {} padding logits row {position}", case.case),
            );
        }
    }
}

fn compare_lm_nodes(case: &support::Case, forward: &LmForward, valid: &Mask) {
    let nodes = case
        .nodes
        .as_ref()
        .unwrap_or_else(|| panic!("case {} has no nodes", case.case));
    let shape = forward.logits().shape();
    let (batch, tokens, vocab) = (shape[0], shape[1], shape[2]);
    assert_eq!(batch, valid.shape()[0]);
    assert_eq!(tokens, valid.shape()[1]);

    let pair_scores = forward
        .value("core.pair_scores")
        .expect("core pair scores node");
    let selection = recompute_pair_selection(pair_scores, valid, true, case.config.pair_cap);
    let expected_k = case.config.pair_cap.min(tokens * tokens);
    assert_eq!(selection.k, expected_k, "case {} LM selection K", case.case);
    assert_eq!(
        selection.indices.len(),
        batch * tokens * case.config.slots * expected_k,
        "case {} LM selection size",
        case.case
    );

    let rows = active_rows(valid, true);
    let slots = case.config.slots;

    for (name, raw) in nodes {
        let context = format!("{} node {name}", case.case);
        match name.as_str() {
            "core.selected_indices" => {
                assert_eq!(
                    selection.indices,
                    raw.u32_data(),
                    "{context} selected indices"
                );
            }
            "core.selected_valid" => {
                assert_eq!(selection.valid, raw.bool_data(), "{context} selected valid");
            }
            "core.pool_weights" => {
                let compact = forward
                    .value(name)
                    .unwrap_or_else(|| panic!("{context} is not registered"));
                assert_eq!(
                    compact.shape(),
                    &[rows.len(), slots][..],
                    "{context} compact shape"
                );
                let dense = densify_rows(compact.data(), &rows, batch * tokens, slots);
                assert_eq!(
                    raw.shape,
                    vec![batch, tokens, slots],
                    "{context} fixture shape"
                );
                assert_close(&dense, &raw.f64_data(), ABS_TOL, REL_TOL, &context);
            }
            "logits" => {
                // The fixture node is the raw pre-mask head output; padding
                // entries may be non-finite. The forward output comparison
                // above already covers the masked layout, so compare the
                // valid rows that the reference actually uses.
                let actual = forward
                    .value("logits")
                    .unwrap_or_else(|| panic!("{context} is not registered"));
                let expected = raw.f64_data();
                let mut actual_valid = Vec::new();
                let mut expected_valid = Vec::new();
                for (position, is_valid) in valid.data().iter().enumerate() {
                    if *is_valid {
                        actual_valid.extend_from_slice(
                            &actual.data()[position * vocab..(position + 1) * vocab],
                        );
                        expected_valid
                            .extend_from_slice(&expected[position * vocab..(position + 1) * vocab]);
                    }
                }
                assert_close(&actual_valid, &expected_valid, ABS_TOL, REL_TOL, &context);
            }
            _ => {
                let value = forward
                    .value(name)
                    .unwrap_or_else(|| panic!("{context} is not registered"));
                assert_eq!(value.shape(), raw.shape.as_slice(), "{context} shape");
                assert_close(value.data(), &raw.f64_data(), ABS_TOL, REL_TOL, &context);
            }
        }
    }
}

fn compare_lm_parameter_gradients(case: &support::Case, gradients: &cra_general::core::Gradients) {
    let expected = case
        .gradients
        .as_ref()
        .unwrap_or_else(|| panic!("case {} has no gradients", case.case));
    assert_eq!(
        expected.parameters.len(),
        31,
        "case {} fixture parameter gradient count",
        case.case
    );
    assert_eq!(
        gradients.params().len(),
        31,
        "case {} Rust parameter gradient count",
        case.case
    );
    for (name, fixture) in &expected.parameters {
        let actual = gradients
            .param(name)
            .unwrap_or_else(|| panic!("case {} missing gradient {name}", case.case));
        assert_eq!(
            actual.len(),
            fixture.numel(),
            "case {} gradient {name} length",
            case.case
        );
        assert_close(
            actual,
            &fixture.f64_data(),
            ABS_TOL,
            REL_TOL,
            &format!("{} parameter gradient {name}", case.case),
        );
    }
}

fn compare_lm_node_gradients(
    case: &support::Case,
    gradients: &cra_general::core::Gradients,
    valid: &Mask,
) {
    let expected = case
        .gradients
        .as_ref()
        .unwrap_or_else(|| panic!("case {} has no gradients", case.case));
    let batch = valid.shape()[0];
    let tokens = valid.shape()[1];
    let slots = case.config.slots;
    let rows = active_rows(valid, true);
    for (name, fixture) in &expected.nodes {
        let context = format!("{} node gradient {name}", case.case);
        if name == "core.pool_weights" {
            let compact = gradients
                .node(name)
                .unwrap_or_else(|| panic!("{context} is not materialized"));
            assert_eq!(
                compact.len(),
                rows.len() * slots,
                "{context} compact length"
            );
            let dense = densify_rows(compact, &rows, batch * tokens, slots);
            assert_eq!(fixture.shape, vec![batch, tokens, slots], "{context} shape");
            assert_close(&dense, &fixture.f64_data(), ABS_TOL, REL_TOL, &context);
        } else {
            let actual = gradients
                .node(name)
                .unwrap_or_else(|| panic!("{context} is not materialized"));
            assert_eq!(actual.len(), fixture.numel(), "{context} length");
            assert_close(actual, &fixture.f64_data(), ABS_TOL, REL_TOL, &context);
        }
    }
}

fn check_lm_zero_sets(case: &support::Case, gradients: &cra_general::core::Gradients) {
    let Some(expect) = &case.expect else {
        return;
    };
    for name in &expect.zero_grad_parameters {
        let gradient = gradients
            .param(name)
            .unwrap_or_else(|| panic!("case {} missing zero gradient {name}", case.case));
        assert_all_exact_zero(gradient, &format!("{} zero gradient {name}", case.case));
    }
    for name in &expect.nonzero_grad_parameters {
        let gradient = gradients
            .param(name)
            .unwrap_or_else(|| panic!("case {} missing non-zero gradient {name}", case.case));
        assert_any_nonzero(gradient, &format!("{} non-zero gradient {name}", case.case));
    }
}

fn check_embedding_gradient_rows(case: &support::Case, gradients: &cra_general::core::Gradients) {
    // lm01 ids: [1, 5, 3, 6, 2] / [2, 4, 12345, -7, 999], mask
    // [1,1,1,1,1] / [1,1,0,0,0]. Vocab is 7 and valid ids cover 1..=6, so only
    // row 0 is unused and must receive an exact-zero gradient; id 2 is
    // repeated across the two sequences and receives a non-zero (accumulated)
    // gradient.
    let width = case.config.width;
    let token_gradient = gradients
        .param("token_embedding.weight")
        .expect("token embedding gradient");
    let vocab = case.lm.as_ref().unwrap().vocab_size;
    assert_eq!(token_gradient.len(), vocab * width);
    assert_all_exact_zero(
        &token_gradient[..width],
        "lm01 unused token-embedding row 0",
    );
    assert_any_nonzero(
        &token_gradient[2 * width..3 * width],
        "lm01 repeated token id 2 gradient",
    );
    assert_any_nonzero(
        &token_gradient[width..2 * width],
        "lm01 used token id 1 gradient",
    );

    let position_gradient = gradients
        .param("position_embedding.weight")
        .expect("position embedding gradient");
    assert_eq!(position_gradient.len(), case.config.max_tokens * width);
    assert_all_exact_zero(
        &position_gradient[5 * width..],
        "lm01 unused position-embedding rows 5..max_tokens",
    );
}

#[derive(Debug, Deserialize)]
struct InitConfig {
    vocab_size: usize,
    width: usize,
    slots: usize,
    pair_cap: usize,
    max_tokens: usize,
}

#[derive(Debug, Deserialize)]
struct InitFixture {
    format: String,
    encoding: String,
    dtype: String,
    config: InitConfig,
    seed: u64,
    tensors: BTreeMap<String, support::RawTensor>,
}

#[test]
fn init_lm_matches_the_python_initialization_fixture_bit_for_bit() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/lm_init.json");
    let text = fs::read_to_string(path).expect("read lm_init.json");
    let fixture: InitFixture = serde_json::from_str(&text).expect("parse lm_init.json");
    assert_eq!(fixture.format, "cra-general-lm-init-v1");
    assert_eq!(fixture.encoding, "f64-sentinel-v1");
    assert_eq!(fixture.dtype, "f64");

    let config = LmConfig::new(
        fixture.config.vocab_size,
        fixture.config.width,
        fixture.config.slots,
        fixture.config.pair_cap,
        fixture.config.max_tokens,
    )
    .expect("fixture configuration");
    let weights = init_lm(&config, fixture.seed);
    assert_eq!(weights.len(), 31);
    assert_eq!(fixture.tensors.len(), 31);

    for (name, expected) in &fixture.tensors {
        let tensor = weights
            .tensor(name)
            .unwrap_or_else(|| panic!("missing initialized tensor {name}"));
        assert_eq!(
            tensor.shape(),
            expected.shape.as_slice(),
            "fixture shape for {name}"
        );
        let expected_values = expected.f64_data();
        assert_eq!(
            tensor.data().len(),
            expected_values.len(),
            "fixture length for {name}"
        );
        for (index, (actual, expected)) in tensor.data().iter().zip(expected_values).enumerate() {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "initialization of {name}[{index}] differs from the Python fixture"
            );
        }
    }
}
