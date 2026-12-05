//! Core gradient parity against the one-shot PyTorch `f64` fixtures.
//!
//! Compares the input gradient, all 27 parameter gradients, and every
//! differentiable named-node gradient (`position_scores`, `position_weights`,
//! `pair_scores`, `selected_scores`, `selected_weights`, `pool_weights`) at
//! `abs = 1e-12`, `rel = 1e-11`. It also pins the discrete-gradient contracts:
//! `cap = 1` leaves exactly four zero parameter gradients, `cap = 2` leaves
//! none, and every unselected `pair_scores` position is exact zero.

mod support;

use cra_general::core::{Batch, GeneralCra, Gradients};
use cra_general::{CoreConfig, Mask, Tensor, Weights};
use support::{
    active_rows, assert_all_exact_zero, assert_any_nonzero, assert_close, case_config,
    case_input_x, case_mask, case_named, case_weights, densify_rows, load_gradient_cases,
    selected_pair_mask,
};

const ABS_TOL: f64 = 1e-12;
const REL_TOL: f64 = 1e-11;

#[test]
fn core_gradients_match_python() {
    let cases = load_gradient_cases();
    assert_eq!(cases.len(), 4, "gradient fixture case count");
    for case in &cases {
        assert!(
            case.gradients.is_some(),
            "case {} must carry gradients",
            case.case
        );
        let model = build_model(case);
        let x = case_input_x(case);
        let mask = case_mask(case);
        let forward = model
            .forward(&Batch::new(x.clone(), mask.clone()), case.causal)
            .unwrap_or_else(|error| panic!("case {} forward failed: {error}", case.case));
        let selection = forward.selection().clone();
        let cotangent = case
            .cotangent
            .as_ref()
            .expect("gradient case cotangent")
            .tensor();
        let gradients = forward
            .backward(&cotangent)
            .unwrap_or_else(|error| panic!("case {} backward failed: {error}", case.case));

        compare_input_gradient(case, &gradients, &x, mask.as_ref());
        compare_parameter_gradients(case, &gradients);
        compare_node_gradients(case, &gradients, mask.as_ref(), &x);
        assert_unselected_pair_scores_are_zero(case, &gradients, &selection);
        check_fixture_zero_sets(case, &gradients);
    }
}

fn build_model(case: &support::Case) -> GeneralCra {
    let config: CoreConfig = case_config(case);
    let weights: Weights = case_weights(case);
    GeneralCra::new(config, weights)
        .unwrap_or_else(|error| panic!("case {} model construction: {error}", case.case))
}

fn fixture_gradients(case: &support::Case) -> &support::GradientSpec {
    case.gradients
        .as_ref()
        .unwrap_or_else(|| panic!("case {} has no gradients", case.case))
}

fn compare_input_gradient(
    case: &support::Case,
    gradients: &Gradients,
    x: &Tensor,
    mask: Option<&Mask>,
) {
    let expected = fixture_gradients(case)
        .input
        .as_ref()
        .unwrap_or_else(|| panic!("case {} has no input gradient", case.case));
    assert_eq!(
        gradients.input().len(),
        expected.numel(),
        "case {} input gradient length",
        case.case
    );
    assert_close(
        gradients.input(),
        &expected.f64_data(),
        ABS_TOL,
        REL_TOL,
        &format!("{} input gradient", case.case),
    );

    // Padding rows are dropped by selection, not multiplied by zero; their
    // input gradient must therefore be exact zero even when the padding
    // cotangent is arbitrary.
    if let Some(mask) = mask {
        let width = x.shape()[2];
        for (position, is_valid) in mask.data().iter().enumerate() {
            if !*is_valid {
                assert_all_exact_zero(
                    &gradients.input()[position * width..(position + 1) * width],
                    &format!("{} padding input gradient row {position}", case.case),
                );
            }
        }
    }
}

fn compare_parameter_gradients(case: &support::Case, gradients: &Gradients) {
    let expected = fixture_gradients(case);
    assert_eq!(
        expected.parameters.len(),
        27,
        "case {} fixture parameter gradient count",
        case.case
    );
    assert_eq!(
        gradients.params().len(),
        27,
        "case {} Rust parameter gradient count",
        case.case
    );
    for name in cra_general::CORE_PARAM_ORDER {
        let fixture = expected
            .parameters
            .get(name)
            .unwrap_or_else(|| panic!("case {} fixture gradient {name}", case.case));
        let actual = gradients
            .param(name)
            .unwrap_or_else(|| panic!("case {} Rust gradient {name}", case.case));
        assert_eq!(
            actual.len(),
            fixture.numel(),
            "case {} parameter gradient {name} length",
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

fn compare_node_gradients(
    case: &support::Case,
    gradients: &Gradients,
    mask: Option<&Mask>,
    x: &Tensor,
) {
    let expected = fixture_gradients(case);
    let valid = mask.cloned().unwrap_or_else(|| {
        Mask::new(
            vec![x.shape()[0], x.shape()[1]],
            vec![true; x.shape()[0] * x.shape()[1]],
        )
        .unwrap()
    });
    let rows = active_rows(&valid, case.causal);
    let (batch, tokens) = (x.shape()[0], x.shape()[1]);
    let slots = case.config.slots;

    for (name, fixture) in &expected.nodes {
        let context = format!("{} node gradient {name}", case.case);
        match name.as_str() {
            "pool_weights" => {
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
            }
            _ => {
                let actual = gradients
                    .node(name)
                    .unwrap_or_else(|| panic!("{context} is not materialized"));
                assert_eq!(actual.len(), fixture.numel(), "{context} length");
                assert_close(actual, &fixture.f64_data(), ABS_TOL, REL_TOL, &context);
            }
        }
    }
}

fn assert_unselected_pair_scores_are_zero(
    case: &support::Case,
    gradients: &Gradients,
    selection: &cra_general::core::SelectionTrace,
) {
    let pair_gradient = gradients
        .node("pair_scores")
        .unwrap_or_else(|| panic!("case {} has no pair_scores gradient", case.case));
    let selection = cra_general::select::Selection {
        k: selection.k,
        n: case_input_x(case).shape()[1] * case_input_x(case).shape()[1],
        indices: selection.indices.clone(),
        valid: selection.valid.clone(),
        scores: Vec::new(),
        weights: Vec::new(),
    };
    let selected = selected_pair_mask(&selection);
    assert_eq!(
        pair_gradient.len(),
        selected.len(),
        "case {} pair gradient length",
        case.case
    );
    for (index, selected) in selected.iter().enumerate() {
        if !selected {
            assert!(
                pair_gradient[index] == 0.0,
                "case {} unselected pair_scores position {index} gradient is {:e}",
                case.case,
                pair_gradient[index]
            );
        }
    }
}

fn check_fixture_zero_sets(case: &support::Case, gradients: &Gradients) {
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
    for name in &expect.exact_zero_nodes {
        let gradient = gradients
            .node(name)
            .unwrap_or_else(|| panic!("case {} missing zero node {name}", case.case));
        assert_all_exact_zero(
            gradient,
            &format!("{} zero node gradient {name}", case.case),
        );
    }

    match case.case.as_str() {
        "v07_core_cap1_grad" => assert_eq!(
            expect.zero_grad_parameters.len(),
            4,
            "cap=1 must leave exactly four zero parameter gradients"
        ),
        "v08_core_cap2_grad" => assert!(
            expect.zero_grad_parameters.is_empty(),
            "cap=2 must leave no zero parameter gradients"
        ),
        _ => {}
    }
}

#[test]
fn cap1_exactly_four_zero_gradients_and_cap2_none() {
    let cases = load_gradient_cases();
    let cap1 = case_named(&cases, "v07_core_cap1_grad");
    let cap2 = case_named(&cases, "v08_core_cap2_grad");
    for (case, expected_zeros) in [(cap1, 4usize), (cap2, 0usize)] {
        let model = build_model(case);
        let forward = model
            .forward(
                &Batch::new(case_input_x(case), case_mask(case)),
                case.causal,
            )
            .unwrap();
        let cotangent = case.cotangent.as_ref().unwrap().tensor();
        let gradients = forward.backward(&cotangent).unwrap();
        let zeros = cra_general::CORE_PARAM_ORDER
            .iter()
            .filter(|name| {
                gradients
                    .param(name)
                    .expect("parameter gradient")
                    .iter()
                    .all(|value| *value == 0.0)
            })
            .count();
        assert_eq!(
            zeros, expected_zeros,
            "case {} zero parameter gradient count",
            case.case
        );
        let mut expected_names = case.expect.as_ref().unwrap().zero_grad_parameters.clone();
        expected_names.sort();
        let mut actual_names: Vec<String> = cra_general::CORE_PARAM_ORDER
            .iter()
            .filter(|name| {
                gradients
                    .param(name)
                    .expect("parameter gradient")
                    .iter()
                    .all(|value| *value == 0.0)
            })
            .map(|name| (*name).to_owned())
            .collect();
        actual_names.sort();
        assert_eq!(
            actual_names, expected_names,
            "case {} zero names",
            case.case
        );
    }
}
