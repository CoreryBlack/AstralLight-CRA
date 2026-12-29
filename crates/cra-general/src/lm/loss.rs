//! Next-token cross-entropy and its logits cotangent.
//!
//! [`loss_and_cotangent`] mirrors `GeneralCRAReferenceLM.next_token_loss`
//! (`research/general-cra/cra_general/lm.py:92-109`):
//!
//! * a position pair `(t, t + 1)` is supervised when both positions are valid,
//!   i.e. `pairs = valid[:, :-1] & valid[:, 1:]`;
//! * a call without any supervised pair fails with
//!   `next-token loss requires at least one adjacent valid pair` instead of
//!   returning a misleading zero or NaN;
//! * each supervised row uses the max-shifted negative log-likelihood
//!   `ln(sum(exp(z - max))) + (max - z_label)`, averaged over the supervised
//!   pairs;
//! * the returned cotangent is the gradient of that mean loss with respect to
//!   the full `[B, T, V]` logits tensor. Unsupervised positions are exact
//!   zeros, so padding rows, future positions, and the last position never
//!   contribute.
//!
//! Only supervised rows are read. Non-finite logits at unsupervised positions
//! therefore do not affect the loss, matching the Python reference, which
//! selects `logits[:, :-1][pairs]` before calling `F.cross_entropy`.
//!
//! The cotangent uses the "tail" form also used by `cra-models`
//! (`crates/cra-models/src/objective.rs:104-125`): the target entry is
//! `-tail / partition / supervised` with `tail = partition - weight[label]`,
//! and every other entry is `weight / partition / supervised`. Summing only
//! the off-target mass avoids the cancellation of `softmax - 1` when the
//! target probability rounds to one.

use crate::error::{Error, Result};
use crate::tensor::{Mask, Tensor};

use super::{LmLoss, TokenBatch};

/// Adjacent valid next-token pairs `(position, next_position)` for one row.
///
/// `valid` must have shape `[B, T]`. The scan covers the prefix `0..len` of row
/// `batch_index` and reports `(p, p + 1)` only when both entries are valid, so
/// a padding gap breaks the chain exactly like `valid[:, :-1] & valid[:, 1:]`.
/// `len` may be shorter than `T` (a prefix) but never longer.
///
/// Returns an empty vector when the prefix contains no adjacent valid pair;
/// the caller decides whether that is an error.
pub fn targets(valid: &Mask, batch_index: usize, len: usize) -> Result<Vec<(usize, usize)>> {
    let valid_shape = valid.shape();
    if valid_shape.len() != 2 {
        return Err(Error::Shape(format!(
            "targets requires a rank-2 valid mask, got shape {valid_shape:?}"
        )));
    }
    let batch = valid_shape[0];
    let tokens = valid_shape[1];
    if batch_index >= batch {
        return Err(Error::Index(format!(
            "targets batch index {batch_index} is out of range for batch size {batch}"
        )));
    }
    if len > tokens {
        return Err(Error::Shape(format!(
            "targets sequence length {len} exceeds valid mask length {tokens}"
        )));
    }

    let base = batch_index * tokens;
    let row = &valid.data()[base..base + len];
    let mut pairs = Vec::new();
    for (position, window) in row.windows(2).enumerate() {
        if window[0] && window[1] {
            pairs.push((position, position + 1));
        }
    }
    Ok(pairs)
}

/// Mean next-token cross-entropy and its exact logits cotangent.
///
/// `logits` has shape `[B, T, V]` and `batch` stores the flat row-major
/// `[B, T]` token ids together with the validity mask. The shape of `logits`
/// must agree with the mask, and every supervised label must lie in
/// `[0, V)`.
///
/// The returned [`LmLoss`] carries the mean loss, the number of supervised
/// pairs, and the gradient of the mean loss with respect to the full logits
/// tensor (padding and other unsupervised positions are exact zeros).
///
/// # Errors
///
/// * [`Error::Shape`] for a rank or `[B, T]` mismatch between logits, ids, and
///   the mask;
/// * [`Error::Index`] when a supervised label is outside `[0, V)`;
/// * [`Error::Value`] when no adjacent valid pair exists;
/// * [`Error::NonFinite`] when the mean loss is not finite.
pub fn loss_and_cotangent(logits: &Tensor, batch: &TokenBatch) -> Result<LmLoss> {
    loss_and_cotangent_parts(logits, &batch.ids, &batch.valid)
}

/// Shared implementation over the raw token ids and validity mask.
///
/// Kept separate from [`loss_and_cotangent`] so the numeric core and its
/// validation can be unit-tested without constructing a [`TokenBatch`].
fn loss_and_cotangent_parts(logits: &Tensor, ids: &[i64], valid: &Mask) -> Result<LmLoss> {
    let logits_shape = logits.shape();
    if logits_shape.len() != 3 {
        return Err(Error::Shape(format!(
            "next-token loss logits must have shape [B, T, vocab], got {logits_shape:?}"
        )));
    }
    let valid_shape = valid.shape();
    if valid_shape.len() != 2 {
        return Err(Error::Shape(format!(
            "next-token loss valid mask must have shape [B, T], got {valid_shape:?}"
        )));
    }
    let batch = valid_shape[0];
    let tokens = valid_shape[1];
    if logits_shape[0] != batch || logits_shape[1] != tokens {
        return Err(Error::Shape(format!(
            "next-token loss logits shape {logits_shape:?} does not match valid mask shape \
             {valid_shape:?}"
        )));
    }
    let expected_ids = batch.checked_mul(tokens).ok_or_else(|| {
        Error::Overflow(format!(
            "next-token loss shape ({batch}, {tokens}) element count overflows usize"
        ))
    })?;
    if ids.len() != expected_ids {
        let id_count = ids.len();
        return Err(Error::Shape(format!(
            "next-token loss has {id_count} token ids for batch shape {valid_shape:?} \
             (expected {expected_ids})"
        )));
    }
    let vocab = logits_shape[2];

    // Collect supervised `(batch, position, label)` triples first so shape,
    // label-range, and empty-target errors are reported deterministically. The
    // Python reference validates token ids in `_mask` before it checks whether
    // any pair exists, so label errors take precedence over the empty-target
    // error here too.
    let mut pairs = Vec::new();
    for b in 0..batch {
        for (position, next) in targets(valid, b, tokens)? {
            let raw = ids[b * tokens + next];
            if raw < 0 || raw as u64 >= vocab as u64 {
                return Err(Error::Index(format!(
                    "next-token label {raw} at batch {b} position {next} is outside vocabulary \
                     size {vocab}"
                )));
            }
            pairs.push((b, position, raw as usize));
        }
    }
    if pairs.is_empty() {
        return Err(Error::Value(
            "next-token loss requires at least one adjacent valid pair".to_owned(),
        ));
    }

    cross_entropy(logits, pairs)
}

/// Full-vocabulary next-token loss for one external answer per prefix.
/// The label is never appended to the model input. Only the last valid
/// position in each row contributes, even with non-contiguous masks.
pub fn terminal_loss(logits: &Tensor, valid: &Mask, labels: &[i64]) -> Result<LmLoss> {
    let [batch, tokens, vocab] = *logits.shape() else {
        return Err(Error::Shape(
            "terminal loss needs [batch, tokens, vocabulary]".into(),
        ));
    };
    if valid.shape() != [batch, tokens] || labels.len() != batch || batch == 0 || tokens == 0 {
        return Err(Error::Shape(
            "terminal loss needs a matching mask and one label per prefix".into(),
        ));
    }
    let mut pairs = Vec::with_capacity(batch);
    for (b, (&label, row)) in labels
        .iter()
        .zip(valid.data().chunks_exact(tokens))
        .enumerate()
    {
        if label < 0 || label as usize >= vocab {
            return Err(Error::Index("terminal label outside vocabulary".into()));
        }
        let t = row
            .iter()
            .rposition(|&v| v)
            .ok_or_else(|| Error::Value("empty query prefix".into()))?;
        pairs.push((b, t, label as usize));
    }
    cross_entropy(logits, pairs)
}

// Both callers have checked all positions/labels and require at least one target.
fn cross_entropy(logits: &Tensor, pairs: Vec<(usize, usize, usize)>) -> Result<LmLoss> {
    let logits_shape = logits.shape();
    let (tokens, vocab) = (logits_shape[1], logits_shape[2]);
    let values = logits.data();
    let supervised = pairs.len();
    let scale = 1.0 / supervised as f64;
    let mut cotangent = vec![0.0f64; values.len()];
    let mut weights = vec![0.0f64; vocab];
    let mut nll_sum = 0.0f64;

    for (b, position, label) in pairs {
        let offset = (b * tokens + position) * vocab;
        let row = &values[offset..offset + vocab];
        let label_score = row[label];

        let mut max = f64::NEG_INFINITY;
        for &score in row {
            max = max.max(score);
        }

        // One max-shifted pass accumulates the partition and the off-target
        // tail simultaneously; every entry of `weights` is overwritten.
        let mut partition = 0.0f64;
        let mut tail = 0.0f64;
        for (index, &score) in row.iter().enumerate() {
            let weight = (score - max).exp();
            weights[index] = weight;
            partition += weight;
            if index != label {
                tail += weight;
            }
        }
        nll_sum += partition.ln() + (max - label_score);

        let row_cotangent = &mut cotangent[offset..offset + vocab];
        for (slot, &weight) in row_cotangent.iter_mut().zip(weights.iter()) {
            *slot = (weight / partition) * scale;
        }
        // Tail form of `softmax(target) - 1`, rescaled by 1 / supervised.
        row_cotangent[label] = (-tail / partition) * scale;
    }

    let mean = nll_sum / supervised as f64;
    if !mean.is_finite() {
        // Python raises `FloatingPointError("non-finite next-token loss")`; the
        // design maps that check to `Error::NonFinite` with the same payload.
        return Err(Error::NonFinite("non-finite next-token loss".to_owned()));
    }

    Ok(LmLoss {
        mean,
        supervised,
        cotangent: Tensor::from_vec(logits_shape.to_vec(), cotangent)?,
    })
}

#[cfg(test)]
mod tests {
    use super::{loss_and_cotangent_parts, targets};
    use crate::error::Error;
    use crate::tensor::{Mask, Tensor};

    fn mask(shape: Vec<usize>, data: Vec<bool>) -> Mask {
        Mask::new(shape, data).unwrap()
    }

    fn tensor(shape: Vec<usize>, data: Vec<f64>) -> Tensor {
        Tensor::from_vec(shape, data).unwrap()
    }

    /// Independent, unvectorised shifted cross-entropy over the supervised
    /// pairs, used as the reference for the production implementation.
    fn naive_mean_ce(logits: &Tensor, ids: &[i64], valid: &Mask) -> f64 {
        let shape = logits.shape();
        let (batch, tokens, vocab) = (shape[0], shape[1], shape[2]);
        let mut sum = 0.0f64;
        let mut count = 0usize;
        for b in 0..batch {
            for t in 0..tokens.saturating_sub(1) {
                if valid.get(&[b, t]) != Some(true) || valid.get(&[b, t + 1]) != Some(true) {
                    continue;
                }
                let label = ids[b * tokens + t + 1] as usize;
                let offset = (b * tokens + t) * vocab;
                let row = &logits.data()[offset..offset + vocab];
                let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let partition: f64 = row.iter().map(|score| (score - max).exp()).sum();
                sum += partition.ln() + (max - row[label]);
                count += 1;
            }
        }
        sum / count as f64
    }

    /// Central-difference check of the cotangent of the mean loss.
    fn assert_cotangent_matches_central_difference(
        logits: &Tensor,
        ids: &[i64],
        valid: &Mask,
    ) -> f64 {
        let result = loss_and_cotangent_parts(logits, ids, valid).unwrap();
        let step = 1e-6;
        let mut worst = 0.0f64;
        for flat in 0..logits.numel() {
            let mut plus = logits.clone();
            plus.data_mut()[flat] += step;
            let plus_loss = loss_and_cotangent_parts(&plus, ids, valid).unwrap().mean;
            let mut minus = logits.clone();
            minus.data_mut()[flat] -= step;
            let minus_loss = loss_and_cotangent_parts(&minus, ids, valid).unwrap().mean;
            let numeric = (plus_loss - minus_loss) / (2.0 * step);
            let analytic = result.cotangent.data()[flat];
            let error = (analytic - numeric).abs();
            assert!(
                error <= 1e-9,
                "logit {flat}: analytic {analytic} vs numeric {numeric} (error {error})"
            );
            worst = worst.max(error);
        }
        worst
    }

    #[test]
    fn targets_enumerates_adjacent_valid_pairs() {
        let valid = mask(
            vec![2, 5],
            vec![
                true, true, false, true, true, // row 0 -> (0, 1), (3, 4)
                false, true, true, true, false, // row 1 -> (1, 2), (2, 3)
            ],
        );
        assert_eq!(targets(&valid, 0, 5).unwrap(), vec![(0, 1), (3, 4)]);
        assert_eq!(targets(&valid, 1, 5).unwrap(), vec![(1, 2), (2, 3)]);
        // A prefix never invents pairs beyond its length.
        assert_eq!(targets(&valid, 0, 1).unwrap(), Vec::<(usize, usize)>::new());
        assert_eq!(targets(&valid, 0, 0).unwrap(), Vec::<(usize, usize)>::new());
        assert_eq!(targets(&valid, 0, 2).unwrap(), vec![(0, 1)]);
    }

    #[test]
    fn targets_breaks_chains_at_padding_gaps() {
        let valid = mask(vec![1, 5], vec![true, false, false, true, true]);
        assert_eq!(targets(&valid, 0, 5).unwrap(), vec![(3, 4)]);

        let scattered = mask(vec![1, 4], vec![true, false, true, false]);
        assert_eq!(
            targets(&scattered, 0, 4).unwrap(),
            Vec::<(usize, usize)>::new()
        );
    }

    #[test]
    fn targets_validates_arguments() {
        let rank_one = mask(vec![2], vec![true, false]);
        assert!(matches!(targets(&rank_one, 0, 2), Err(Error::Shape(_))));

        let valid = mask(vec![2, 3], vec![true; 6]);
        assert!(matches!(targets(&valid, 2, 3), Err(Error::Index(_))));
        assert!(matches!(targets(&valid, 0, 4), Err(Error::Shape(_))));
    }

    #[test]
    fn loss_matches_manual_shifted_cross_entropy() {
        let logits = tensor(
            vec![1, 3, 4],
            vec![
                0.3, -0.2, 1.1, 0.5, // row 0 predicts label ids[1] = 2
                -1.0, 0.4, 0.2, 0.9, // row 1 predicts label ids[2] = 3
                0.1, -0.5, 0.0, 0.7, // last position: unsupervised
            ],
        );
        let ids = vec![1, 2, 3];
        let valid = mask(vec![1, 3], vec![true, true, true]);

        let result = loss_and_cotangent_parts(&logits, &ids, &valid).unwrap();
        let expected = naive_mean_ce(&logits, &ids, &valid);
        assert_eq!(result.supervised, 2);
        assert!((result.mean - expected).abs() <= 1e-15);
        assert_eq!(result.cotangent.shape(), &[1, 3, 4]);
        // The last position never predicts anything.
        for value in &result.cotangent.data()[8..12] {
            assert_eq!(value.to_bits(), 0);
        }
        // The mean-loss cotangent sums to zero over the vocabulary.
        for row in 0..2 {
            let flat: f64 = result.cotangent.data()[row * 4..(row + 1) * 4].iter().sum();
            assert!(flat.abs() < 1e-15);
        }
    }

    #[test]
    fn cotangent_matches_central_difference() {
        let logits = tensor(
            vec![2, 3, 4],
            vec![
                0.3, -0.2, 1.1, 0.5, -1.0, 0.4, 0.2, 0.9, 2.0, -0.7, 0.6, 0.1, 0.8, -0.4, 0.3, 1.2,
                -0.9, 0.5, 1.4, -0.1, 0.0, 0.7, -1.1, 0.4,
            ],
        );
        let ids = vec![1, 2, 3, 0, 2, 1];
        let valid = mask(vec![2, 3], vec![true, true, true, true, false, true]);
        let worst = assert_cotangent_matches_central_difference(&logits, &ids, &valid);
        assert!(worst <= 1e-9, "worst central-difference error {worst}");
    }

    #[test]
    fn unsupervised_positions_ignore_non_finite_logits() {
        let shape = vec![2, 4, 3];
        let base: Vec<f64> = (0..24).map(|index| index as f64 * 0.1 - 1.0).collect();
        let clean = tensor(shape.clone(), base.clone());
        let ids = vec![1, 0, 2, 1, 0, 1, -7, 999];
        let valid = mask(
            vec![2, 4],
            vec![true, true, true, true, true, true, false, false],
        );

        let mut dirty_values = base;
        // Row 0 position 3, row 1 positions 2 and 3 are never read.
        dirty_values[9] = f64::NAN;
        dirty_values[10] = f64::INFINITY;
        dirty_values[11] = f64::NEG_INFINITY;
        for value in &mut dirty_values[18..24] {
            *value = f64::NAN;
        }
        let dirty = tensor(shape, dirty_values);

        let clean_result = loss_and_cotangent_parts(&clean, &ids, &valid).unwrap();
        let dirty_result = loss_and_cotangent_parts(&dirty, &ids, &valid).unwrap();
        // Row 0 -> (0,1), (1,2), (2,3); row 1 -> (0,1): four supervised pairs.
        assert_eq!(dirty_result.supervised, 4);
        assert_eq!(clean_result.mean.to_bits(), dirty_result.mean.to_bits());
        for index in 9..12 {
            assert_eq!(dirty_result.cotangent.data()[index].to_bits(), 0);
        }
        for index in 18..24 {
            assert_eq!(dirty_result.cotangent.data()[index].to_bits(), 0);
        }
        // Supervised rows are still non-zero where the target is not certain.
        assert!(
            dirty_result.cotangent.data()[0..3]
                .iter()
                .any(|v| *v != 0.0)
        );
        assert!(
            dirty_result.cotangent.data()[3..6]
                .iter()
                .any(|v| *v != 0.0)
        );
        assert!(
            dirty_result.cotangent.data()[12..15]
                .iter()
                .any(|v| *v != 0.0)
        );
    }

    #[test]
    fn non_adjacent_mask_yields_exactly_one_supervised_pair() {
        let logits = tensor(
            vec![1, 5, 3],
            vec![
                0.2, -0.1, 0.4, // 0: unsupervised (gap)
                0.7, 0.3, -0.5, // 1: gap
                0.1, 0.9, 0.2, // 2: gap
                -0.3, 0.6, 0.8, // 3: predicts label ids[4] = 2
                0.5, -0.2, 0.0, // 4: unsupervised (last)
            ],
        );
        let ids = vec![0, 99, 99, 1, 2];
        let valid = mask(vec![1, 5], vec![true, false, false, true, true]);

        let result = loss_and_cotangent_parts(&logits, &ids, &valid).unwrap();
        assert_eq!(result.supervised, 1);
        let row = &logits.data()[9..12];
        let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let partition: f64 = row.iter().map(|score| (score - max).exp()).sum();
        let expected = partition.ln() + (max - row[2]);
        assert!((result.mean - expected).abs() <= 1e-15);
        // Only `(batch 0, position 3)` carries gradient.
        for (index, value) in result.cotangent.data().iter().enumerate() {
            if (9..12).contains(&index) {
                assert_ne!(value.to_bits(), 0);
            } else {
                assert_eq!(value.to_bits(), 0, "index {index}");
            }
        }
    }

    #[test]
    fn empty_target_set_is_a_value_error() {
        let logits = tensor(vec![2, 3, 2], vec![0.1; 12]);
        let ids = vec![0, 1, 0, 1, 0, 1];
        // Row 0: all padding. Row 1: isolated valid positions only.
        let valid = mask(vec![2, 3], vec![false, false, false, true, false, true]);
        assert_eq!(
            loss_and_cotangent_parts(&logits, &ids, &valid).unwrap_err(),
            Error::Value("next-token loss requires at least one adjacent valid pair".to_owned())
        );
    }

    #[test]
    fn non_finite_supervised_logits_report_non_finite_loss() {
        let ids = vec![0, 1];
        let valid = mask(vec![1, 2], vec![true, true]);
        for row in [
            vec![0.0, f64::INFINITY, 0.0],
            vec![0.0, f64::NAN, 0.0],
            vec![f64::NAN, 0.0, 0.0],
        ] {
            let logits = tensor(vec![1, 2, 3], vec![row[0], row[1], row[2], 0.0, 0.0, 0.0]);
            assert_eq!(
                loss_and_cotangent_parts(&logits, &ids, &valid).unwrap_err(),
                Error::NonFinite("non-finite next-token loss".to_owned())
            );
        }
    }

    #[test]
    fn label_outside_vocabulary_is_an_index_error() {
        let logits = tensor(vec![1, 2, 3], vec![0.0; 6]);
        let valid = mask(vec![1, 2], vec![true, true]);
        for id in [3i64, -1] {
            let ids = vec![0, id];
            assert!(matches!(
                loss_and_cotangent_parts(&logits, &ids, &valid),
                Err(Error::Index(_))
            ));
        }
    }

    #[test]
    fn shape_mismatches_are_rejected() {
        let valid = mask(vec![1, 3], vec![true, true, true]);
        let ids = vec![0, 1, 2];
        let flat_logits = tensor(vec![3, 3], vec![0.0; 9]);
        assert!(matches!(
            loss_and_cotangent_parts(&flat_logits, &ids, &valid),
            Err(Error::Shape(_))
        ));

        let logits = tensor(vec![1, 3, 4], vec![0.0; 12]);
        let rank_one = mask(vec![3], vec![true, true, true]);
        assert!(matches!(
            loss_and_cotangent_parts(&logits, &ids, &rank_one),
            Err(Error::Shape(_))
        ));

        let other_mask = mask(vec![1, 4], vec![true; 4]);
        assert!(matches!(
            loss_and_cotangent_parts(&logits, &ids, &other_mask),
            Err(Error::Shape(_))
        ));

        assert!(matches!(
            loss_and_cotangent_parts(&logits, &[0, 1], &valid),
            Err(Error::Shape(_))
        ));
    }

    #[test]
    fn tail_form_preserves_the_confident_target_cotangent() {
        // Mirrors `crates/cra-models/tests/causal_gradient.rs:61-82`:
        // `softmax - 1` would round the target entry to exactly 0, erasing the
        // -2e^-50 signal. The tail form keeps it.
        let logits = tensor(vec![1, 2, 3], vec![0.0, 0.0, 50.0, 0.0, 0.0, 0.0]);
        let ids = vec![0, 2];
        let valid = mask(vec![1, 2], vec![true, true]);
        let result = loss_and_cotangent_parts(&logits, &ids, &valid).unwrap();
        let tail = (-50.0f64).exp();
        assert_eq!(result.mean.to_bits(), 0);
        assert_eq!(result.cotangent.data()[0].to_bits(), tail.to_bits());
        assert_eq!(result.cotangent.data()[1].to_bits(), tail.to_bits());
        assert_eq!(
            result.cotangent.data()[2].to_bits(),
            (-2.0 * tail).to_bits()
        );
    }

    #[test]
    fn zero_logits_loss_is_ln_vocab() {
        let vocab = 7usize;
        let logits = tensor(vec![1, 2, vocab], vec![0.0; 2 * vocab]);
        let ids = vec![0, 3];
        let valid = mask(vec![1, 2], vec![true, true]);
        let result = loss_and_cotangent_parts(&logits, &ids, &valid).unwrap();
        assert_eq!(result.supervised, 1);
        assert!((result.mean - (vocab as f64).ln()).abs() <= 1e-15);
        // Position 0 is supervised; the last position is not.
        for (index, value) in result.cotangent.data()[..vocab].iter().enumerate() {
            let expected = if index == 3 {
                -(vocab as f64 - 1.0) / vocab as f64
            } else {
                1.0 / vocab as f64
            };
            assert!(
                (value - expected).abs() <= 1e-15,
                "index {index}: {value} vs {expected}"
            );
        }
        for (index, value) in result.cotangent.data()[vocab..].iter().enumerate() {
            assert_eq!(value.to_bits(), 0, "unsupervised index {}", index + vocab);
        }
    }
}
