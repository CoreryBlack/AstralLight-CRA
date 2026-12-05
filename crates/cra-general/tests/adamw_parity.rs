//! AdamW parity against the PyTorch oracle fixture.
//!
//! Four externally clipped steps must match `torch.optim.AdamW` values,
//! moments, global gradient norm, and clipping scale. The design contract is
//! `|values/m/v - oracle| <= 2e-15`, `grad_norm` relative error `<= 1e-15`,
//! unit clipping for a zero norm, a strictly positive `max_grad_norm`, and
//! atomic failure (a failed late step leaves every byte of optimizer state
//! unchanged).

mod support;

use std::collections::BTreeMap;

use cra_general::optim::{AdamW, AdamWConfig, Moments, Parameter};
use support::{assert_all_exact_zero, assert_close, assert_close_one, load_adamw_fixture};

const STATE_TOL: f64 = 2e-15;
const NORM_REL_TOL: f64 = 1e-15;

fn optimizer_from_fixture() -> (AdamW, support::AdamwFixture) {
    let fixture = load_adamw_fixture();
    let config = AdamWConfig::new(
        fixture.config.beta1,
        fixture.config.beta2,
        fixture.config.epsilon,
        fixture.config.weight_decay,
        fixture.config.max_grad_norm,
    )
    .expect("AdamW config");
    let mut parameters = BTreeMap::new();
    for (name, spec) in &fixture.parameters {
        parameters.insert(
            name.clone(),
            Parameter::new(spec.shape.clone(), spec.values.clone(), spec.decay).expect("parameter"),
        );
    }
    (AdamW::new(config, parameters).expect("optimizer"), fixture)
}

#[test]
fn adamw_matches_the_torch_oracle_for_four_steps() {
    let (mut optimizer, fixture) = optimizer_from_fixture();
    assert_eq!(optimizer.step_count(), 0);
    for (index, update) in fixture.updates.iter().enumerate() {
        let stats = optimizer
            .step(update.lr, &update.gradients)
            .unwrap_or_else(|error| panic!("step {} failed: {error}", index + 1));
        let expected = &fixture.steps[index];
        assert_eq!(stats.step, expected.step, "step {} counter", index + 1);
        assert_close_one(
            stats.grad_norm,
            expected.grad_norm,
            0.0,
            NORM_REL_TOL,
            &format!("step {} grad_norm", index + 1),
        );
        assert_close_one(
            stats.clipping_scale,
            expected.clipping_scale,
            STATE_TOL,
            0.0,
            &format!("step {} clipping_scale", index + 1),
        );

        assert_eq!(
            optimizer.values().len(),
            expected.tensors.len(),
            "parameter count after step {}",
            index + 1
        );
        for (name, expected_state) in &expected.tensors {
            let values = optimizer
                .values()
                .get(name)
                .unwrap_or_else(|| panic!("missing parameter {name}"));
            let moments = optimizer
                .moments()
                .get(name)
                .unwrap_or_else(|| panic!("missing moments {name}"));
            assert_close(
                values,
                &expected_state.values,
                STATE_TOL,
                0.0,
                &format!("step {} value {name}", index + 1),
            );
            assert_close(
                &moments.m,
                &expected_state.m,
                STATE_TOL,
                0.0,
                &format!("step {} m {name}", index + 1),
            );
            assert_close(
                &moments.v,
                &expected_state.v,
                STATE_TOL,
                0.0,
                &format!("step {} v {name}", index + 1),
            );
        }
    }
    assert_eq!(optimizer.step_count(), 4);
}

#[test]
fn zero_gradient_norm_uses_unit_clipping_and_does_not_change_parameters() {
    let config = AdamWConfig::new(0.9, 0.999, 1e-8, 0.0, 0.5).expect("config");
    let mut parameters = BTreeMap::new();
    parameters.insert(
        "w".to_owned(),
        Parameter::new(vec![2], vec![0.25, -0.5], true).expect("parameter"),
    );
    let mut optimizer = AdamW::new(config, parameters).expect("optimizer");
    let before = optimizer.values()["w"].clone();
    let gradients = BTreeMap::from([("w".to_owned(), vec![0.0, 0.0])]);
    let stats = optimizer.step(0.05, &gradients).expect("zero step");
    assert_eq!(stats.grad_norm, 0.0);
    assert_eq!(stats.clipping_scale, 1.0);
    for (actual, expected) in optimizer.values()["w"].iter().zip(&before) {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
    let moments = &optimizer.moments()["w"];
    assert_all_exact_zero(&moments.m, "zero step m");
    assert_all_exact_zero(&moments.v, "zero step v");
}

#[test]
fn max_grad_norm_must_be_finite_and_strictly_positive() {
    for value in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let error = AdamWConfig::new(0.9, 0.999, 1e-8, 0.1, value).unwrap_err();
        assert_eq!(
            error.to_string(),
            "max_grad_norm must be a finite positive number",
            "max_grad_norm {value:?}"
        );
    }
}

#[test]
fn a_late_failure_leaves_the_optimizer_bit_for_bit_unchanged() {
    let (mut optimizer, fixture) = optimizer_from_fixture();
    let first = &fixture.updates[0];
    optimizer
        .step(first.lr, &first.gradients)
        .expect("first step");
    let values_before = optimizer.values().clone();
    let moments_before: BTreeMap<String, Moments> = optimizer.moments().clone();
    let step_before = optimizer.step_count();

    let second = &fixture.updates[1];

    // Missing gradient for a later parameter.
    let mut missing = second.gradients.clone();
    missing.remove("c");
    let error = optimizer.step(second.lr, &missing).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("missing gradient for parameter c")
    );
    assert_unchanged(&optimizer, &values_before, &moments_before, step_before);

    // Non-finite gradient in a later parameter.
    let mut non_finite = second.gradients.clone();
    non_finite.get_mut("c").unwrap()[0] = f64::NAN;
    let error = optimizer.step(second.lr, &non_finite).unwrap_err();
    assert!(error.to_string().contains("contains non-finite values"));
    assert_unchanged(&optimizer, &values_before, &moments_before, step_before);

    // An unexpected gradient key is also rejected before any mutation.
    let mut extra = second.gradients.clone();
    extra.insert("extra".to_owned(), vec![0.0]);
    let error = optimizer.step(second.lr, &extra).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("unexpected gradient for parameter extra")
    );
    assert_unchanged(&optimizer, &values_before, &moments_before, step_before);

    // Staged update overflow: a finite parameter near f64::MAX plus a large
    // negative adaptive term becomes infinite in phase two. Nothing may be
    // published.
    let config = AdamWConfig::new(0.9, 0.999, 1e-8, 0.0, 0.5).expect("config");
    let mut parameters = BTreeMap::new();
    parameters.insert(
        "a".to_owned(),
        Parameter::new(vec![1], vec![0.1], false).expect("parameter"),
    );
    parameters.insert(
        "c".to_owned(),
        Parameter::new(vec![1], vec![f64::MAX], false).expect("parameter"),
    );
    let mut custom = AdamW::new(config, parameters).expect("optimizer");
    custom
        .step(
            1e295,
            &BTreeMap::from([("a".to_owned(), vec![0.0]), ("c".to_owned(), vec![0.01])]),
        )
        .expect("first custom step");
    let custom_values = custom.values().clone();
    let custom_moments = custom.moments().clone();
    let custom_step = custom.step_count();
    let error = custom
        .step(
            1.7e308,
            &BTreeMap::from([("a".to_owned(), vec![0.0]), ("c".to_owned(), vec![-1.0])]),
        )
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        "non-finite optimizer update for parameter c"
    );
    assert_unchanged(&custom, &custom_values, &custom_moments, custom_step);
}

#[test]
fn decoupled_decay_is_applied_before_the_adaptive_subtraction() {
    // Step 1, parameter `a`, element 0: the oracle value
    // 0.23975000158113857 equals (1 - lr * wd) * p - lr * m_hat / denom.
    // Applying decay after the subtraction gives 0.23976, which differs by
    // 1e-5, far outside the 2e-15 oracle tolerance.
    let (mut optimizer, fixture) = optimizer_from_fixture();
    let stats = optimizer
        .step(fixture.updates[0].lr, &fixture.updates[0].gradients)
        .expect("step");
    assert_eq!(stats.step, 1);
    let actual = optimizer.values()["a"][0];
    let expected = fixture.steps[0].tensors["a"].values[0];
    assert!((actual - expected).abs() <= STATE_TOL);
    let lr = fixture.updates[0].lr;
    let decay = 1.0 - lr * fixture.config.weight_decay;
    let p = fixture.parameters["a"].values[0];
    let adaptive = (p * decay - expected) / lr;
    let wrong = (p - adaptive) * decay;
    assert!(
        (wrong - expected).abs() > 1e-6,
        "the decay-order test must distinguish the orders: wrong={wrong} expected={expected}"
    );
}

fn assert_unchanged(
    optimizer: &AdamW,
    values: &BTreeMap<String, Vec<f64>>,
    moments: &BTreeMap<String, Moments>,
    step: u64,
) {
    assert_eq!(
        optimizer.step_count(),
        step,
        "step counter must not advance"
    );
    assert_eq!(
        optimizer.values().len(),
        values.len(),
        "parameter set must not change"
    );
    for (name, expected) in values {
        let actual = &optimizer.values()[name];
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected) {
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "parameter {name} changed after failure"
            );
        }
    }
    for (name, expected) in moments {
        let actual = &optimizer.moments()[name];
        for (a, e) in actual.m.iter().zip(&expected.m) {
            assert_eq!(a.to_bits(), e.to_bits(), "m {name} changed after failure");
        }
        for (a, e) in actual.v.iter().zip(&expected.v) {
            assert_eq!(a.to_bits(), e.to_bits(), "v {name} changed after failure");
        }
    }
}
