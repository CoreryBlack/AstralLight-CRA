//! O1 prefix-safety checks for the causal core.
//!
//! Changing a future token must not change the successful output prefix, and a
//! prefix-supported output cotangent must produce identical parameter and node
//! gradients regardless of the future token values. The design explicitly
//! excludes comparing the input gradient prefix under an arbitrary cotangent,
//! so only a prefix-supported cotangent is used here.

mod support;

use cra_general::core::{Batch, GeneralCra};
use cra_general::{CoreConfig, Mask, Tensor, init_core};

const TOKENS: usize = 4;
const WIDTH: usize = 2;
const PREFIX: usize = 2;

fn model() -> GeneralCra {
    let config =
        CoreConfig::new(WIDTH, WIDTH, 1, 2, TOKENS).expect("valid prefix-test configuration");
    GeneralCra::new(config, init_core(&config, 71)).expect("valid prefix-test model")
}

fn batch(x: Tensor) -> Batch {
    let mask = Mask::new(vec![1, TOKENS], vec![true; TOKENS]).expect("all-true mask");
    Batch::new(x, Some(mask))
}

/// Flip the two future positions (2 and 3) while leaving the prefix untouched.
fn with_changed_future(mut x: Tensor) -> Tensor {
    for value in &mut x.data_mut()[PREFIX * WIDTH..] {
        *value = -*value + 0.75;
    }
    x
}

fn prefix(x: &Tensor) -> &[f64] {
    &x.data()[..PREFIX * WIDTH]
}

#[test]
fn changing_future_tokens_does_not_change_the_causal_output_prefix() {
    let model = model();
    let original = support::deterministic_model(vec![1, TOKENS, WIDTH], 101);
    let changed = with_changed_future(original.clone());

    let before = model
        .forward(&batch(original), true)
        .expect("original forward");
    let after = model
        .forward(&batch(changed), true)
        .expect("future-changed forward");

    assert_eq!(before.output().shape(), &[1, TOKENS, WIDTH]);
    for (left, right) in prefix(before.output()).iter().zip(prefix(after.output())) {
        assert_eq!(
            left.to_bits(),
            right.to_bits(),
            "future tokens changed the causal output prefix"
        );
    }
    assert!(
        prefix(before.output()).iter().any(|value| *value != 0.0),
        "the prefix must carry a non-trivial signal for this test to be meaningful"
    );
}

#[test]
fn prefix_supported_cotangent_yields_identical_gradients_for_changed_futures() {
    let model = model();
    let original = support::deterministic_model(vec![1, TOKENS, WIDTH], 101);
    let changed = with_changed_future(original.clone());

    // A cotangent with support only on the prefix positions.
    let mut cotangent = support::deterministic_model(vec![1, TOKENS, WIDTH], 202);
    for value in &mut cotangent.data_mut()[PREFIX * WIDTH..] {
        *value = 0.0;
    }

    let original_forward = model
        .forward(&batch(original), true)
        .expect("original forward");
    let before = original_forward
        .backward(&cotangent)
        .expect("original backward");
    let after = model
        .forward(&batch(changed), true)
        .expect("future-changed forward")
        .backward(&cotangent)
        .expect("future-changed backward");

    let mut saw_nonzero = false;
    for (name, left) in before.params() {
        let right = after
            .param(name)
            .unwrap_or_else(|| panic!("missing changed-future gradient {name}"));
        assert_eq!(left.len(), right.len(), "gradient length for {name}");
        for (a, b) in left.iter().zip(right) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "future tokens changed the gradient of {name}"
            );
            saw_nonzero |= *a != 0.0;
        }
    }
    assert!(
        saw_nonzero,
        "the prefix cotangent must produce a non-trivial parameter gradient"
    );

    // The input gradient at the prefix positions is also prefix-only: future
    // positions receive no output seed, so they cannot feed back into the
    // prefix. The design excludes comparing the input gradient prefix under an
    // arbitrary (non-prefix-supported) cotangent, which is why this test uses a
    // prefix-supported one.
    for (left, right) in before.input()[..PREFIX * WIDTH]
        .iter()
        .zip(&after.input()[..PREFIX * WIDTH])
    {
        assert_eq!(
            left.to_bits(),
            right.to_bits(),
            "future tokens changed the input gradient prefix"
        );
    }
}
