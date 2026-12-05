//! Stable top-k selection over a masked score grid.
//!
//! Selection is discrete and deliberately outside the tape: the forward pass
//! produces `selected_scores` by gathering the *original* grid at the selected
//! flat indices, so gradients flow only through the gathered slots. Pair
//! values are then evaluated only for selected valid pairs, and the selected
//! weights come from a masked softmax over exactly `K = min(cap, N)` slots.
//!
//! Ordering rules (matching the reference `torch.argsort(..., stable=True)`):
//!
//! * ranked key is `mask ? score : -infinity`;
//! * descending score;
//! * exact ties (including `-0.0` vs `+0.0`) break by ascending flat index.
//!
//! The comparator therefore checks `a == b` before `total_cmp`; using
//! `total_cmp` alone would order `-0.0` before `+0.0` and break tie parity.

use crate::error::{Error, Result};
use crate::math;

/// One selected slot per row, row-major with `K` slots per row.
#[derive(Debug, Clone, PartialEq)]
pub struct Selection {
    /// `K = min(cap, N)`, the fixed number of slots per row.
    pub k: usize,
    /// Candidate count per row (`N`, for pair grids `T * T`).
    pub n: usize,
    /// Selected flat indices in `[0, N)`, length `rows * K`.
    pub indices: Vec<u32>,
    /// Whether each selected slot was valid, length `rows * K`.
    pub valid: Vec<bool>,
    /// Original (unmasked) score gathered for each slot, length `rows * K`.
    pub scores: Vec<f64>,
    /// Masked-softmax weight for each slot (exactly `0.0` when invalid).
    pub weights: Vec<f64>,
}

/// Select up to `cap` entries per row from a `rows × n` grid.
///
/// Every selected slot is always present: invalid slots keep a weight of
/// exactly `0.0`. The grid must be fully finite, matching the reference
/// `_check_finite("pair scores", scores)` before sorting.
pub fn select(grid: &[f64], mask: &[bool], rows: usize, n: usize, cap: usize) -> Result<Selection> {
    let total = rows.checked_mul(n).ok_or_else(|| {
        Error::Overflow(format!(
            "selection grid ({rows}, {n}) element count overflows usize"
        ))
    })?;
    if grid.len() != total || mask.len() != total {
        return Err(Error::Shape(format!(
            "selection expected {total} scores and mask entries for ({rows}, {n}), \
             got {} scores and {} mask entries",
            grid.len(),
            mask.len()
        )));
    }
    if !math::all_finite(grid) {
        return Err(Error::NonFinite("pair scores".to_owned()));
    }

    let k = cap.min(n);
    let mut indices = Vec::with_capacity(rows * k);
    let mut valid = Vec::with_capacity(rows * k);
    let mut scores = Vec::with_capacity(rows * k);
    let mut weights = Vec::with_capacity(rows * k);

    for row in 0..rows {
        let row_grid = &grid[row * n..(row + 1) * n];
        let row_mask = &mask[row * n..(row + 1) * n];
        let mut order: Vec<u32> = (0..n as u32).collect();
        order.sort_by(|&left, &right| {
            let left_key = if row_mask[left as usize] {
                row_grid[left as usize]
            } else {
                f64::NEG_INFINITY
            };
            let right_key = if row_mask[right as usize] {
                row_grid[right as usize]
            } else {
                f64::NEG_INFINITY
            };
            if left_key == right_key {
                left.cmp(&right)
            } else {
                right_key.total_cmp(&left_key)
            }
        });

        let selected = &order[..k];
        let row_scores: Vec<f64> = selected
            .iter()
            .map(|&index| row_grid[index as usize])
            .collect();
        let row_valid: Vec<bool> = selected
            .iter()
            .map(|&index| row_mask[index as usize])
            .collect();
        let row_weights = math::masked_softmax_forward(&row_scores, &row_valid, 1, k)?;

        indices.extend_from_slice(selected);
        valid.extend_from_slice(&row_valid);
        scores.extend_from_slice(&row_scores);
        weights.extend_from_slice(&row_weights);
    }

    Ok(Selection {
        k,
        n,
        indices,
        valid,
        scores,
        weights,
    })
}

#[cfg(test)]
mod tests {
    use super::select;
    use crate::error::Error;

    #[test]
    fn flat_grid_ties_use_ascending_indices() {
        // 2x2 off-diagonal grid: valid slots are flat indices 1 and 2.
        let selection =
            select(&[0.0, 0.0, 0.0, 0.0], &[false, true, true, false], 1, 4, 2).unwrap();
        assert_eq!(selection.k, 2);
        assert_eq!(selection.n, 4);
        assert_eq!(selection.indices, vec![1, 2]);
        assert_eq!(selection.valid, vec![true, true]);
        assert_eq!(selection.scores, vec![0.0, 0.0]);
        assert_eq!(selection.weights, vec![0.5, 0.5]);
    }

    #[test]
    fn three_by_three_diagonal_excluded() {
        // 3x3 grid, diagonal entries 0, 4, 8 are invalid.
        let mut mask = vec![true; 9];
        for index in [0, 4, 8] {
            mask[index] = false;
        }
        let selection = select(&[0.0; 9], &mask, 1, 9, 3).unwrap();
        assert_eq!(selection.k, 3);
        assert_eq!(selection.indices, vec![1, 2, 3]);
        assert_eq!(selection.valid, vec![true, true, true]);
    }

    #[test]
    fn signed_zero_ties_follow_reference_order() {
        // scores [[0, -0.0], [+0.0, 0]] with the diagonal masked out.
        let selection =
            select(&[0.0, -0.0, 0.0, 0.0], &[false, true, true, false], 1, 4, 4).unwrap();
        assert_eq!(selection.indices, vec![1, 2, 0, 3]);
        assert_eq!(selection.valid, vec![true, true, false, false]);
        assert_eq!(selection.weights, vec![0.5, 0.5, 0.0, 0.0]);
    }

    #[test]
    fn negative_valid_scores_rank_before_invalid_slots() {
        // grid [[0, -3], [-5, 0]] with the diagonal masked out.
        let selection = select(
            &[0.0, -3.0, -5.0, 0.0],
            &[false, true, true, false],
            1,
            4,
            4,
        )
        .unwrap();
        assert_eq!(selection.indices, vec![1, 2, 0, 3]);
        assert_eq!(selection.valid, vec![true, true, false, false]);
        assert_eq!(selection.weights[2], 0.0);
        assert_eq!(selection.weights[3], 0.0);
        let expected_0 = 1.0 / (1.0 + (-2.0f64).exp());
        assert!((selection.weights[0] - expected_0).abs() < 1e-15);
        assert!((selection.weights[1] - (1.0 - expected_0)).abs() < 1e-15);
    }

    #[test]
    fn cap_is_clamped_to_the_candidate_count() {
        let selection = select(&[1.0, 2.0], &[true, true], 1, 2, 5).unwrap();
        assert_eq!(selection.k, 2);
        assert_eq!(selection.indices, vec![1, 0]);
    }

    #[test]
    fn all_invalid_rows_produce_zero_weights() {
        let selection = select(&[1.0, 2.0, 3.0], &[false, false, false], 1, 3, 2).unwrap();
        assert_eq!(selection.indices, vec![0, 1]);
        assert_eq!(selection.valid, vec![false, false]);
        assert_eq!(selection.weights, vec![0.0, 0.0]);
    }

    #[test]
    fn invalid_slots_keep_original_scores_but_zero_weight() {
        let selection = select(&[5.0, -1.0, 2.0], &[true, false, true], 1, 3, 3).unwrap();
        assert_eq!(selection.indices, vec![0, 2, 1]);
        assert_eq!(selection.scores, vec![5.0, 2.0, -1.0]);
        assert_eq!(selection.valid, vec![true, true, false]);
        assert_eq!(selection.weights[2], 0.0);
        assert!((selection.weights[0] + selection.weights[1] - 1.0).abs() < 1e-15);
    }

    #[test]
    fn rows_are_independent() {
        let selection = select(&[1.0, 0.0, 0.0, 1.0], &[true, true, true, true], 2, 2, 1).unwrap();
        assert_eq!(selection.indices, vec![0, 1]);
        assert_eq!(selection.weights, vec![1.0, 1.0]);
    }

    #[test]
    fn non_finite_grid_is_rejected_before_sorting() {
        let error = select(&[0.0, f64::NAN], &[true, true], 1, 2, 1).unwrap_err();
        assert_eq!(error, Error::NonFinite("pair scores".to_owned()));
    }

    #[test]
    fn zero_cap_yields_an_empty_selection() {
        let selection = select(&[1.0, 2.0], &[true, true], 1, 2, 0).unwrap();
        assert_eq!(selection.k, 0);
        assert!(selection.indices.is_empty());
        assert!(selection.weights.is_empty());
    }

    #[test]
    fn shape_mismatch_is_rejected() {
        assert!(matches!(
            select(&[1.0, 2.0], &[true], 1, 2, 1),
            Err(Error::Shape(_))
        ));
    }
}
