//! Forward parity against the one-shot PyTorch `f64` fixtures.
//!
//! Every value case compares the full `[B, T, D]` output and every exposed
//! activation node (position/pair scores and weights, selected scores/weights/
//! indices/valid, pair gate, pool weights) against the Python reference at
//! `abs = 1e-12`, `rel = 1e-11`. Error cases compare the exact Python message.
//! No test skips a fixture case and no tolerance is widened.

mod support;

use cra_general::core::{Batch, Forward, GeneralCra};
use cra_general::{CoreConfig, Error, Mask, Tensor, Weights};
use support::{
    active_rows, all_valid_mask, assert_all_exact_zero, assert_bitwise, assert_close, case_config,
    case_expected_error, case_input_x, case_mask, case_named, case_weights, densify_rows,
    load_forward_cases, selection_from_nodes,
};

// Local aliases keep the test call sites readable.
const ABS_TOL: f64 = 1e-12;
const REL_TOL: f64 = 1e-11;

#[test]
fn core_forward_outputs_and_nodes_match_python() {
    let cases = load_forward_cases();
    assert_eq!(cases.len(), 16, "forward fixture case count");

    for case in &cases {
        if case_expected_error(case).is_some() {
            check_forward_error(case);
            continue;
        }
        let model = build_model(case);
        let x = case_input_x(case);
        let mask = case_mask(case);
        let valid = mask.clone().unwrap_or_else(|| all_valid_mask(case));
        let forward = model
            .forward(&Batch::new(x.clone(), mask.clone()), case.causal)
            .unwrap_or_else(|error| panic!("case {} forward failed: {error}", case.case));

        let output = case
            .output
            .as_ref()
            .unwrap_or_else(|| panic!("case {} has no output", case.case));
        assert_eq!(
            forward.output().shape(),
            output.shape.as_slice(),
            "case {} output shape",
            case.case
        );
        assert_close(
            forward.output().data(),
            &output.f64_data(),
            ABS_TOL,
            REL_TOL,
            &format!("{} output", case.case),
        );

        compare_forward_nodes(case, &forward, &valid);
        check_selection_layout(case, &forward);

        // The all-true explicit mask and `valid_mask = None` must be the same
        // graph: cover the no-mask input path without changing any value.
        if mask
            .as_ref()
            .is_none_or(|mask| mask.data().iter().all(|value| *value))
        {
            let unmasked = model
                .forward(&Batch::new(x.clone(), None), case.causal)
                .unwrap_or_else(|error| panic!("case {} no-mask forward: {error}", case.case));
            assert_bitwise(
                unmasked.output().data(),
                forward.output().data(),
                &format!("{} explicit-mask vs no-mask output", case.case),
            );
        }

        // Exact fixture identities that must not be softened to a tolerance.
        match case.case.as_str() {
            "v10_core_negative_pair_scores" => {
                assert_bitwise(
                    forward.output().data(),
                    x.data(),
                    "v10 output must equal x bitwise",
                );
                let valid_count = forward
                    .selection()
                    .valid
                    .iter()
                    .filter(|value| **value)
                    .count();
                assert_eq!(valid_count, 2, "v10 selected_valid true entries");
            }
            "v12_core_edge_only_no_overflow" => {
                assert_bitwise(
                    forward.output().data(),
                    x.data(),
                    "v12 output must equal x bitwise",
                );
            }
            "v13_core_padding_mlp_skipped" => {
                assert_bitwise(
                    forward.output().data(),
                    &[2.0, 4.0],
                    "v13 output must be exactly [2, 4]",
                );
            }
            "v13b_core_padding_mlp_skipped_padded" => {
                assert_bitwise(
                    forward.output().data(),
                    &[2.0, 4.0, 0.0],
                    "v13b output must be exactly [2, 4, 0]",
                );
            }
            "v09_core_selected_weights" => {
                let valid_count = forward
                    .selection()
                    .valid
                    .iter()
                    .filter(|value| **value)
                    .count();
                assert_eq!(
                    valid_count, 4,
                    "v09 selected_valid true entries (D=W=2, S=2, T=3)"
                );
            }
            _ => {}
        }
    }
}

#[test]
fn t1_causal_output_is_bitwise_identity() {
    let cases = load_forward_cases();
    let case = case_named(&cases, "f02_core_forward_causal");
    let model = build_model(case);
    let x = Tensor::from_vec(vec![1, 1, 3], vec![0.25, -0.75, 1.5]).unwrap();
    let forward = model.forward(&Batch::new(x.clone(), None), true).unwrap();
    assert_bitwise(
        forward.output().data(),
        x.data(),
        "single-token causal output must equal x bitwise",
    );
}

#[test]
fn all_padding_has_exact_zero_output_input_gradient_and_parameter_gradients() {
    let cases = load_forward_cases();
    let case = case_named(&cases, "f02_core_forward_causal");
    let model = build_model(case);
    // Padding may hold NaN and 1e308; only valid tokens are inspected.
    let x = Tensor::from_vec(
        vec![2, 2, 3],
        vec![
            f64::NAN,
            1e308,
            -1e308,
            1.0,
            2.0,
            3.0,
            f64::INFINITY,
            -1e308,
            1e308,
            4.0,
            5.0,
            6.0,
        ],
    )
    .unwrap();
    let valid = Mask::new(vec![2, 2], vec![false; 4]).unwrap();
    let forward = model.forward(&Batch::new(x, Some(valid)), true).unwrap();
    assert_all_exact_zero(forward.output().data(), "all-padding output");

    let cotangent = Tensor::from_vec(
        vec![2, 2, 3],
        vec![
            f64::NAN,
            f64::INFINITY,
            -1e308,
            1.0,
            -1.0,
            0.5,
            2.0,
            3.0,
            -4.0,
            0.0,
            f64::NEG_INFINITY,
            1e308,
        ],
    )
    .unwrap();
    let gradients = forward.backward(&cotangent).unwrap();
    assert_all_exact_zero(gradients.input(), "all-padding input gradient");
    for name in cra_general::CORE_PARAM_ORDER {
        let gradient = gradients
            .param(name)
            .unwrap_or_else(|| panic!("missing parameter gradient {name}"));
        assert_all_exact_zero(gradient, &format!("all-padding parameter gradient {name}"));
    }
}

#[test]
fn padding_nan_and_1e308_do_not_change_valid_outputs() {
    let cases = load_forward_cases();
    for padded_name in [
        "f03_core_forward_causal_padding",
        "f04_core_forward_noncausal_padding",
    ] {
        let padded_case = case_named(&cases, padded_name);
        let model = build_model(padded_case);
        let mask = case_mask(padded_case).expect("padding case mask");
        let padded_x = case_input_x(padded_case);
        let width = padded_x.shape()[2];

        // Same mask and same valid values; only the padding rows differ:
        // NaN/±1e308 in the fixture versus exact zeros here.
        let mut cleaned_data = padded_x.data().to_vec();
        for (position, is_valid) in mask.data().iter().enumerate() {
            if !*is_valid {
                for value in &mut cleaned_data[position * width..(position + 1) * width] {
                    *value = 0.0;
                }
            }
        }
        let cleaned_x = Tensor::from_vec(padded_x.shape().to_vec(), cleaned_data).unwrap();
        let padded = model
            .forward(
                &Batch::new(padded_x.clone(), Some(mask.clone())),
                padded_case.causal,
            )
            .unwrap();
        let cleaned = model
            .forward(
                &Batch::new(cleaned_x, Some(mask.clone())),
                padded_case.causal,
            )
            .unwrap();

        assert_eq!(padded.output().shape(), cleaned.output().shape());
        let mut padded_valid = Vec::new();
        let mut cleaned_valid = Vec::new();
        for (position, is_valid) in mask.data().iter().enumerate() {
            let row = &padded.output().data()[position * width..(position + 1) * width];
            if *is_valid {
                padded_valid.extend_from_slice(row);
                cleaned_valid.extend_from_slice(
                    &cleaned.output().data()[position * width..(position + 1) * width],
                );
            } else {
                assert_all_exact_zero(row, &format!("{padded_name} padding row {position}"));
            }
        }
        assert_bitwise(
            &padded_valid,
            &cleaned_valid,
            &format!("{padded_name} valid rows with NaN/1e308 padding vs zero padding"),
        );
    }
}

fn build_model(case: &support::Case) -> GeneralCra {
    let config: CoreConfig = case_config(case);
    let weights: Weights = case_weights(case);
    GeneralCra::new(config, weights)
        .unwrap_or_else(|error| panic!("case {} model construction: {error}", case.case))
}

fn check_forward_error(case: &support::Case) {
    let expected = case_expected_error(case).expect("expected error");
    let model = build_model(case);
    let error = model
        .forward(
            &Batch::new(case_input_x(case), case_mask(case)),
            case.causal,
        )
        .unwrap_err();
    match expected.kind.as_str() {
        "ValueError" => assert!(
            matches!(error, Error::Value(_)),
            "case {} expected ValueError, got {error:?}",
            case.case
        ),
        "FloatingPointError" => assert!(
            matches!(error, Error::NonFinite(_) | Error::NonFiniteParam(_)),
            "case {} expected FloatingPointError, got {error:?}",
            case.case
        ),
        other => panic!("case {}: unknown fixture error kind {other}", case.case),
    }
    assert_eq!(
        error.to_string(),
        expected.message,
        "case {} error message",
        case.case
    );
}

fn compare_forward_nodes(case: &support::Case, forward: &Forward, valid: &Mask) {
    let nodes = case
        .nodes
        .as_ref()
        .unwrap_or_else(|| panic!("case {} has no nodes", case.case));
    assert!(
        !nodes.is_empty(),
        "case {} must expose activation nodes",
        case.case
    );

    let (fixture_k, fixture_indices, fixture_valid, fixture_weights) = selection_from_nodes(case);
    let selection = forward.selection();
    assert_eq!(selection.k, fixture_k, "case {} selection K", case.case);
    assert_eq!(
        selection.indices, fixture_indices,
        "case {} selected indices",
        case.case
    );
    assert_eq!(
        selection.valid, fixture_valid,
        "case {} selected valid flags",
        case.case
    );
    assert_close(
        &selection.weights,
        &fixture_weights,
        ABS_TOL,
        REL_TOL,
        &format!("{} selection weights", case.case),
    );

    let input_shape = case_input_x(case).shape().to_vec();
    let (batch, tokens, _) = (input_shape[0], input_shape[1], input_shape[2]);
    let slots = case.config.slots;
    let rows = active_rows(valid, case.causal);

    for (name, raw) in nodes {
        let context = format!("{} node {name}", case.case);
        match name.as_str() {
            "selected_indices" => {
                assert_eq!(selection.indices.len(), raw.numel(), "{context} length");
            }
            "selected_valid" => {
                assert_eq!(selection.valid.len(), raw.numel(), "{context} length");
            }
            "pool_weights" => {
                let compact = forward
                    .value("pool_weights")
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

fn check_selection_layout(case: &support::Case, forward: &Forward) {
    let x = case_input_x(case);
    let (batch, tokens) = (x.shape()[0], x.shape()[1]);
    let slots = case.config.slots;
    let expected_k = case.config.pair_cap.min(tokens * tokens);
    let selection = forward.selection();
    assert_eq!(
        selection.k, expected_k,
        "case {} K = min(pair_cap, T*T)",
        case.case
    );
    assert_eq!(
        selection.shape,
        vec![batch, tokens, slots, expected_k],
        "case {} selection layout",
        case.case
    );
    assert_eq!(
        selection.indices.len(),
        batch * tokens * slots * expected_k,
        "case {} selection index count",
        case.case
    );
    for (index, (&weight, &is_valid)) in selection.weights.iter().zip(&selection.valid).enumerate()
    {
        if !is_valid {
            assert!(
                weight == 0.0,
                "case {} invalid slot {index} weight is {weight:e}",
                case.case
            );
        }
    }
}

#[test]
fn selection_tie_order_and_invalid_weights_are_exact() {
    use cra_general::select::select;

    // Signed-zero tie: descending stable order must use ascending flat index,
    // including the masked diagonal, exactly like `torch.argsort(stable=True)`.
    let selection =
        select(&[0.0, -0.0, 0.0, 0.0], &[false, true, true, false], 1, 4, 4).expect("selection");
    assert_eq!(selection.indices, vec![1, 2, 0, 3]);
    assert_eq!(selection.valid, vec![true, true, false, false]);
    assert_eq!(selection.weights, vec![0.5, 0.5, 0.0, 0.0]);

    // K is always min(cap, N); invalid slots keep an exact-zero weight.
    let clamped = select(&[1.0, 2.0, 3.0], &[true, true, false], 1, 3, 9).expect("selection");
    assert_eq!(clamped.k, 3);
    assert_eq!(clamped.weights[2], 0.0);
    assert_eq!(clamped.indices.len(), 3);

    let negative = select(
        &[0.0, -3.0, -5.0, 0.0],
        &[false, true, true, false],
        1,
        4,
        4,
    )
    .expect("selection");
    assert_eq!(negative.indices, vec![1, 2, 0, 3]);
    assert_eq!(negative.weights[2], 0.0);
    assert_eq!(negative.weights[3], 0.0);

    // 3x3 diagonal tie: the first three unmasked flat indices in ascending
    // order, exactly the reference stable descending sort.
    let mut mask = vec![true; 9];
    for index in [0usize, 4, 8] {
        mask[index] = false;
    }
    let three_by_three = select(&[0.0; 9], &mask, 1, 9, 3).expect("selection");
    assert_eq!(three_by_three.indices, vec![1, 2, 3]);
    assert_eq!(three_by_three.valid, vec![true, true, true]);
}

#[test]
fn fixture_parameter_names_are_the_reference_order() {
    let cases = load_forward_cases();
    let case = case_named(&cases, "f01_core_forward_noncausal");
    let mut names: Vec<&str> = case.parameters.keys().map(String::as_str).collect();
    let mut expected = cra_general::CORE_PARAM_ORDER.to_vec();
    expected.sort_unstable();
    names.sort_unstable();
    assert_eq!(names, expected);
}
