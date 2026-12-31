//! Central-difference gradient check of the core tape.
//!
//! For several `(D, W, S, cap, T, causal)` combinations every parameter
//! element and every valid input element is perturbed with `h = 1e-6`; the
//! numeric derivative of `sum(output * cotangent)` must agree with the tape
//! gradient within `|err| <= 1e-8`. The maximum error per combination is
//! printed and also embedded in the assertion message. The tolerance is the
//! design contract and is not widened.

mod support;

use cra_general::core::{Batch, Forward, GeneralCra};
use cra_general::masks::Masks;
use cra_general::{CoreConfig, Mask, Tensor, Weights, init_core};
use support::deterministic_model;

const H: f64 = 1e-6;
const MAX_ERROR: f64 = 1e-8;
/// The selected/rejected score gap must exceed this multiple of `H * |grad|`
/// so a finite-difference perturbation cannot flip the discrete top-k choice.
const GAP_SAFETY: f64 = 10.0;

struct Combo {
    input_width: usize,
    width: usize,
    slots: usize,
    pair_cap: usize,
    tokens: usize,
    causal: bool,
    seed: u64,
}

/// Smallest gap between the last selected and first rejected pair score over
/// every `(batch, target, slot)` where the top-k truncates the valid candidates.
///
/// `None` means no target has more valid candidates than `k`, so the selection
/// is not truncated and the gap does not affect stability.
fn min_pair_gap(forward: &Forward, valid: &Mask, causal: bool, pair_cap: usize) -> Option<f64> {
    let masks = Masks::build(valid, causal).expect("gradcheck masks");
    let pair_mask = masks.pair_mask();
    let scores = forward
        .value("pair_scores")
        .expect("pair scores node is registered");
    let shape = scores.shape();
    let (batch, tokens, slots) = (shape[0], shape[1], shape[2]);
    let k = pair_cap.min(tokens * tokens);

    let mut minimum = f64::INFINITY;
    let mut any = false;
    for item in 0..batch {
        for target in 0..tokens {
            for slot in 0..slots {
                let mut candidates = Vec::new();
                for left in 0..tokens {
                    for right in 0..tokens {
                        if pair_mask.get(&[item, target, left, right]) == Some(true) {
                            let index = (((item * tokens + target) * slots + slot) * tokens + left)
                                * tokens
                                + right;
                            candidates.push(scores.data()[index]);
                        }
                    }
                }
                if candidates.len() <= k {
                    continue;
                }
                candidates.sort_by(|a, b| b.partial_cmp(a).expect("pair scores are finite"));
                minimum = minimum.min(candidates[k - 1] - candidates[k]);
                any = true;
            }
        }
    }
    any.then_some(minimum)
}

#[test]
fn analytic_gradients_match_central_differences() {
    // Design matrix: (D, W, S) in {(1,1,1), (2,3,1), (1,2,2)} x
    // cap in {1,2,3} x T in {1,2,3,4} x causal in {false,true}.
    let mut combos = Vec::new();
    let mut seed = 31u64;
    for (input_width, width, slots) in [(1, 1, 1), (2, 3, 1), (1, 2, 2)] {
        for pair_cap in [1, 2, 3] {
            for tokens in [1, 2, 3, 4] {
                for causal in [false, true] {
                    combos.push(Combo {
                        input_width,
                        width,
                        slots,
                        pair_cap,
                        tokens,
                        causal,
                        seed,
                    });
                    seed += 1;
                }
            }
        }
    }
    assert_eq!(combos.len(), 72, "design gradcheck matrix size");

    let mut gap_checked = 0usize;
    for combo in combos {
        let config = CoreConfig::new(
            combo.input_width,
            combo.width,
            combo.slots,
            combo.pair_cap,
            combo.tokens,
        )
        .expect("valid combo config");
        let weights = init_core(&config, combo.seed);
        let x = deterministic_model(vec![1, combo.tokens, combo.input_width], combo.seed);
        let mask =
            Mask::new(vec![1, combo.tokens], vec![true; combo.tokens]).expect("all-true mask");
        let cotangent = deterministic_model(
            vec![1, combo.tokens, combo.input_width],
            combo.seed ^ 0x9e37_79b9,
        );

        let model = GeneralCra::new(config, weights.clone()).expect("model");
        let forward = model
            .forward(&Batch::new(x.clone(), Some(mask.clone())), combo.causal)
            .expect("forward");
        let gap = min_pair_gap(&forward, &mask, combo.causal, combo.pair_cap);
        let analytic = forward.backward(&cotangent).expect("backward");

        let context = format!(
            "D={} W={} S={} cap={} T={} causal={}",
            combo.input_width, combo.width, combo.slots, combo.pair_cap, combo.tokens, combo.causal
        );

        let max_gradient = analytic
            .params()
            .values()
            .flat_map(|values| values.iter())
            .chain(analytic.input())
            .fold(0.0f64, |maximum, value| maximum.max(value.abs()));
        if let Some(gap) = gap {
            gap_checked += 1;
            let required = GAP_SAFETY * H * max_gradient;
            assert!(
                gap > required,
                "{context}: selected pair score gap {gap:e} must exceed \
                 {GAP_SAFETY} * h * |grad| = {required:e}"
            );
        }

        let loss = |weights: &Weights, x: &Tensor| -> f64 {
            let model = GeneralCra::new(config, weights.clone()).expect("perturbed model");
            let forward = model
                .forward(&Batch::new(x.clone(), Some(mask.clone())), combo.causal)
                .expect("perturbed forward");
            forward
                .output()
                .data()
                .iter()
                .zip(cotangent.data())
                .map(|(output, cotangent)| output * cotangent)
                .sum()
        };

        let mut max_error: f64 = 0.0;
        let mut worst = String::new();

        for name in cra_general::CORE_PARAM_ORDER {
            let parameter = weights.tensor(name).expect("core parameter");
            let analytic_values = analytic
                .param(name)
                .unwrap_or_else(|| panic!("{context}: missing gradient {name}"));
            assert_eq!(
                analytic_values.len(),
                parameter.numel(),
                "{context}: gradient length for {name}"
            );
            for (element, &analytic_value) in analytic_values.iter().enumerate() {
                let mut plus = weights.clone();
                plus.tensor_mut(name).expect("parameter").data_mut()[element] += H;
                let mut minus = weights.clone();
                minus.tensor_mut(name).expect("parameter").data_mut()[element] -= H;
                let numeric = (loss(&plus, &x) - loss(&minus, &x)) / (2.0 * H);
                let error = (numeric - analytic_value).abs();
                if error > max_error {
                    max_error = error;
                    worst = format!(
                        "{name}[{element}] analytic={analytic_value:e} numeric={numeric:e}"
                    );
                }
            }
        }

        for element in 0..x.numel() {
            let mut plus = x.clone();
            plus.data_mut()[element] += H;
            let mut minus = x.clone();
            minus.data_mut()[element] -= H;
            let numeric = (loss(&weights, &plus) - loss(&weights, &minus)) / (2.0 * H);
            let error = (numeric - analytic.input()[element]).abs();
            if error > max_error {
                max_error = error;
                worst = format!(
                    "input[{element}] analytic={:e} numeric={numeric:e}",
                    analytic.input()[element]
                );
            }
        }

        eprintln!("gradcheck {context}: max_error={max_error:e} at {worst}");
        assert!(
            max_error <= MAX_ERROR,
            "gradcheck {context}: max error {max_error:e} exceeds {MAX_ERROR:e} at {worst}"
        );
    }
    assert!(
        gap_checked > 0,
        "the design matrix must include at least one truncated selection to check the gap"
    );
}
