//! Numeric primitives shared by the tape operators and the reference core.
//!
//! All functions operate on flat row-major `f64` slices. The masked softmax
//! mirrors `GeneralCRACore._masked_softmax`:
//!
//! 1. every *valid* score must be finite (`non-finite values in valid softmax
//!    scores`);
//! 2. rows with no valid entry return exact zeros;
//! 3. the row maximum is subtracted and every valid shifted score must remain
//!    finite (`non-finite values in valid softmax shifts`);
//! 4. the denominator is not clamped: at least one shifted entry is exactly
//!    `0.0`, so the sum is at least `1.0`.

use crate::error::{Error, Result};

pub mod erf;

/// Whether every value is finite.
pub fn all_finite(values: &[f64]) -> bool {
    values.iter().all(|value| value.is_finite())
}

/// Logistic sigmoid `1 / (1 + exp(-x))`.
pub fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Reciprocal square root of a positive width, used for `1/sqrt(width)`
/// scaling. Returns `+Infinity` for a zero width rather than panicking.
pub fn inv_sqrt(width: usize) -> f64 {
    if width == 0 {
        f64::INFINITY
    } else {
        1.0 / (width as f64).sqrt()
    }
}

/// Softmax over one row of finite scores.
///
/// Returns [`Error::NonFinite`] if any score is not finite. For finite inputs
/// the max shift can overflow to `-Infinity` when a score is near `-f64::MAX`
/// and the row maximum is near `+f64::MAX`; `exp(-Infinity)` is exactly `0`, so
/// that is a legal weight rather than an error. This matches `torch.softmax`,
/// which the reference core calls for `pool_weights`; only the masked softmax
/// below checks the shift (Python `_masked_softmax`).
pub fn softmax_forward(scores: &[f64]) -> Result<Vec<f64>> {
    if scores.is_empty() {
        return Ok(Vec::new());
    }
    if !all_finite(scores) {
        return Err(Error::NonFinite("softmax scores".to_owned()));
    }
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut exp = Vec::with_capacity(scores.len());
    for score in scores {
        let shifted = score - max;
        // A finite row maximum makes a non-finite shift either `-Infinity`
        // (overflowed difference, exp == 0) or impossible; NaN cannot occur.
        exp.push(shifted.exp());
    }
    let denominator: f64 = exp.iter().sum();
    Ok(exp.into_iter().map(|value| value / denominator).collect())
}

/// Masked softmax over `rows` independent rows of `cols` scores.
///
/// `mask` has the same flat layout as `scores`. All entries of a fully masked
/// row are exact zeros. The denominator is never clamped.
pub fn masked_softmax_forward(
    scores: &[f64],
    mask: &[bool],
    rows: usize,
    cols: usize,
) -> Result<Vec<f64>> {
    let expected = rows.checked_mul(cols).ok_or_else(|| {
        Error::Overflow(format!(
            "masked softmax shape ({rows}, {cols}) element count overflows usize"
        ))
    })?;
    if scores.len() != expected || mask.len() != expected {
        return Err(Error::Shape(format!(
            "masked softmax expected {expected} scores and mask entries for ({rows}, {cols}), \
             got {} scores and {} mask entries",
            scores.len(),
            mask.len()
        )));
    }

    let mut output = vec![0.0f64; expected];
    for row in 0..rows {
        let offset = row * cols;
        let row_scores = &scores[offset..offset + cols];
        let row_mask = &mask[offset..offset + cols];

        for (score, valid) in row_scores.iter().zip(row_mask) {
            if *valid && !score.is_finite() {
                return Err(Error::NonFinite("valid softmax scores".to_owned()));
            }
        }

        let mut max = f64::NEG_INFINITY;
        for (score, valid) in row_scores.iter().zip(row_mask) {
            if *valid && *score > max {
                max = *score;
            }
        }
        if max == f64::NEG_INFINITY {
            // Fully masked row: leave exact zeros.
            continue;
        }

        let mut denominator = 0.0f64;
        let mut exp = vec![0.0f64; cols];
        for (index, (score, valid)) in row_scores.iter().zip(row_mask).enumerate() {
            if !*valid {
                continue;
            }
            let shifted = score - max;
            if !shifted.is_finite() {
                return Err(Error::NonFinite("valid softmax shifts".to_owned()));
            }
            let value = shifted.exp();
            exp[index] = value;
            denominator += value;
        }
        for index in 0..cols {
            if row_mask[index] {
                output[offset + index] = exp[index] / denominator;
            }
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::{all_finite, inv_sqrt, masked_softmax_forward, sigmoid, softmax_forward};
    use crate::error::Error;

    #[test]
    fn fully_masked_rows_are_exact_zero() {
        let weights =
            masked_softmax_forward(&[1.0, 2.0, 3.0], &[false, false, false], 1, 3).unwrap();
        assert_eq!(weights, vec![0.0, 0.0, 0.0]);

        let weights = masked_softmax_forward(
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            &[false, false, false, true, false, false],
            2,
            3,
        )
        .unwrap();
        assert_eq!(weights, vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn single_valid_entry_normalizes_to_one() {
        let weights = masked_softmax_forward(&[7.5, -1.0], &[true, false], 1, 2).unwrap();
        assert_eq!(weights, vec![1.0, 0.0]);
    }

    #[test]
    fn normalizes_valid_entries_only() {
        let weights =
            masked_softmax_forward(&[1.0, 100.0, 2.0], &[true, false, true], 1, 3).unwrap();
        let expected_0 = 1.0 / (1.0 + (1.0f64).exp());
        let expected_2 = (1.0f64).exp() / (1.0 + (1.0f64).exp());
        assert!((weights[0] - expected_0).abs() < 1e-15);
        assert_eq!(weights[1], 0.0);
        assert!((weights[2] - expected_2).abs() < 1e-15);
        assert!((weights[0] + weights[2] - 1.0).abs() < 1e-15);
    }

    #[test]
    fn shift_overflow_is_reported() {
        // 1e308 - (-1e308) = 2e308 overflows to -infinity after the max shift.
        let error = masked_softmax_forward(&[1e308, -1e308], &[true, true], 1, 2).unwrap_err();
        assert_eq!(error, Error::NonFinite("valid softmax shifts".to_owned()));
        let error = masked_softmax_forward(&[1.5e308, -1.5e308], &[true, true], 1, 2).unwrap_err();
        assert_eq!(error, Error::NonFinite("valid softmax shifts".to_owned()));
    }

    #[test]
    fn non_finite_valid_score_is_reported_first() {
        let error = masked_softmax_forward(&[f64::NAN, 0.0], &[true, false], 1, 2).unwrap_err();
        assert_eq!(error, Error::NonFinite("valid softmax scores".to_owned()));
        // A non-finite masked score is ignored.
        let weights = masked_softmax_forward(&[f64::NAN, 0.0], &[false, true], 1, 2).unwrap();
        assert_eq!(weights, vec![0.0, 1.0]);
    }

    #[test]
    fn large_but_finite_scores_do_not_overflow() {
        let weights = masked_softmax_forward(&[1000.0, 1001.0], &[true, true], 1, 2).unwrap();
        assert!(weights.iter().all(|value| value.is_finite()));
        assert!((weights[0] + weights[1] - 1.0).abs() < 1e-15);
    }

    #[test]
    fn plain_softmax_matches_expected_values() {
        let weights = softmax_forward(&[1.0, 2.0, 3.0]).unwrap();
        let denominator = 1.0f64.exp() + 2.0f64.exp() + 3.0f64.exp();
        for (index, expected) in [
            1.0f64.exp() / denominator,
            2.0f64.exp() / denominator,
            3.0f64.exp() / denominator,
        ]
        .into_iter()
        .enumerate()
        {
            assert!((weights[index] - expected).abs() < 1e-15);
        }
        assert_eq!(softmax_forward(&[]).unwrap(), Vec::<f64>::new());
    }

    #[test]
    fn plain_softmax_accepts_overflowed_negative_shifts() {
        // `-1e308 - 1e308` overflows to `-Infinity`; `exp(-Infinity) == 0`, so
        // the weights are still well defined. `torch.softmax` returns [1, 0].
        let weights = softmax_forward(&[1e308, -1e308]).unwrap();
        assert_eq!(weights, vec![1.0, 0.0]);

        let weights = softmax_forward(&[f64::MAX, f64::MIN_POSITIVE]).unwrap();
        assert_eq!(weights, vec![1.0, 0.0]);
    }

    #[test]
    fn scalar_helpers() {
        assert_eq!(sigmoid(0.0), 0.5);
        assert!(sigmoid(1e4) == 1.0);
        assert!(sigmoid(-1e4) == 0.0);
        assert!(all_finite(&[0.0, f64::MAX]));
        assert!(!all_finite(&[f64::INFINITY]));
        assert!((inv_sqrt(4) - 0.5).abs() < 1e-16);
        assert_eq!(inv_sqrt(0), f64::INFINITY);
    }
}
