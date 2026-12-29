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

use std::cmp::Ordering;
use std::collections::BinaryHeap;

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

    if n > 0 && u32::try_from(n - 1).is_err() {
        return Err(Error::Overflow(format!(
            "selection candidate count {n} exceeds u32 index range"
        )));
    }
    let k = cap.min(n);
    let output_len = rows.checked_mul(k).ok_or_else(|| {
        Error::Overflow(format!(
            "selection output ({rows}, {k}) element count overflows usize"
        ))
    })?;
    let mut indices = Vec::with_capacity(output_len);
    let mut valid = Vec::with_capacity(output_len);
    let mut scores = Vec::with_capacity(output_len);
    let mut weights = Vec::with_capacity(output_len);

    for row in 0..rows {
        let row_grid = &grid[row * n..(row + 1) * n];
        let row_mask = &mask[row * n..(row + 1) * n];
        // Keep only K candidates. For a long pair grid this avoids the old
        // per-row O(T²) index vector and full sort scratch. BinaryHeap's root
        // is deliberately the worst retained candidate.
        let mut top = BinaryHeap::with_capacity(k.saturating_add(1));
        if k > 0 {
            for index in 0..n {
                let candidate = Ranked::new(index as u32, row_grid[index], row_mask[index]);
                if top.len() < k {
                    top.push(candidate);
                } else if is_better(candidate, *top.peek().expect("non-empty top-k heap")) {
                    top.pop();
                    top.push(candidate);
                }
            }
        }
        let mut selected: Vec<u32> = top.into_iter().map(|entry| entry.index).collect();
        selected.sort_by(|&left, &right| {
            compare_best_first(
                Ranked::new(left, row_grid[left as usize], row_mask[left as usize]),
                Ranked::new(right, row_grid[right as usize], row_mask[right as usize]),
            )
        });
        let row_scores: Vec<f64> = selected
            .iter()
            .map(|&index| row_grid[index as usize])
            .collect();
        let row_valid: Vec<bool> = selected
            .iter()
            .map(|&index| row_mask[index as usize])
            .collect();
        let row_weights = math::masked_softmax_forward(&row_scores, &row_valid, 1, k)?;

        indices.extend_from_slice(&selected);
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

/// An entry ordered so `BinaryHeap::peek` returns the worst retained item.
#[derive(Clone, Copy, Debug)]
struct Ranked {
    index: u32,
    key: f64,
}

impl Ranked {
    fn new(index: u32, score: f64, valid: bool) -> Self {
        Self {
            index,
            key: if valid { score } else { f64::NEG_INFINITY },
        }
    }
}

impl PartialEq for Ranked {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index && self.key == other.key
    }
}
impl Eq for Ranked {}

impl PartialOrd for Ranked {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Ranked {
    fn cmp(&self, other: &Self) -> Ordering {
        // In best-first ordering, a better candidate compares `Less`. The
        // heap's maximum is therefore the lowest-ranked (worst) candidate.
        compare_best_first(*self, *other)
    }
}

fn compare_best_first(left: Ranked, right: Ranked) -> Ordering {
    if left.key == right.key {
        left.index.cmp(&right.index)
    } else {
        right.key.total_cmp(&left.key)
    }
}

fn is_better(candidate: Ranked, worst: Ranked) -> bool {
    compare_best_first(candidate, worst) == Ordering::Less
}

/// One fixed-left stream of pair candidates. Right endpoints are sorted by
/// their scores. Adding a fixed left score is monotone, but rounding can make
/// different right scores tie; scan each tied sum group in right-index order.
#[derive(Default)]
struct PairSumCursor {
    group_start: usize,
    group_end: usize,
    previous_right: Option<usize>,
    group_sorted_by_index: bool,
    scan_position: usize,
}

impl PairSumCursor {
    fn next(
        &mut self,
        left_index: usize,
        left_score: f64,
        right: &[f64],
        ordered_rights: &[usize],
        equal_right_run_end: &[usize],
        side: usize,
    ) -> Option<Ranked> {
        loop {
            let next = if self.group_sorted_by_index {
                let mut found = None;
                while self.scan_position < self.group_end {
                    let index = ordered_rights[self.scan_position];
                    self.scan_position += 1;
                    if index != left_index {
                        found = Some(index);
                        break;
                    }
                }
                found
            } else {
                ordered_rights[self.group_start..self.group_end]
                    .iter()
                    .copied()
                    .filter(|&index| {
                        index != left_index && self.previous_right.is_none_or(|last| index > last)
                    })
                    .min()
            };
            if let Some(right_index) = next {
                self.previous_right = Some(right_index);
                return Some(Ranked {
                    index: (left_index * side + right_index) as u32,
                    key: left_score + right[right_index],
                });
            }
            if self.group_end == ordered_rights.len() {
                return None;
            }
            self.group_start = self.group_end;
            let score = left_score + right[ordered_rights[self.group_start]];
            self.group_end = equal_right_run_end[self.group_start];
            while self.group_end < ordered_rights.len()
                && left_score + right[ordered_rights[self.group_end]] == score
            {
                self.group_end = equal_right_run_end[self.group_end];
            }
            self.previous_right = None;
            self.scan_position = self.group_start;
            self.group_sorted_by_index = self.group_end == equal_right_run_end[self.group_start]
                || ordered_rights[self.group_start..self.group_end]
                    .windows(2)
                    .all(|pair| pair[0] < pair[1]);
        }
    }
}

/// Select from an additive pair grid without materializing the pair scores.
///
/// `left` and `right` each have shape `[rows, side]`; the valid pair mask has
/// shape `[rows, side * side]`. Candidate `(l, r)` receives exactly the
/// reference score `left[row, l] + right[row, r]`, with ties broken by the
/// ascending flat index `l * side + r`. Only O(cap) ranking scratch is used
/// per row, apart from the returned selection arrays. A non-finite sum at any
/// valid pair is rejected, even if that pair would fall outside the selected
/// prefix, matching the materialized reference grid check.
pub fn select_pair_sums(
    left: &[f64],
    right: &[f64],
    mask: &[bool],
    rows: usize,
    side: usize,
    cap: usize,
) -> Result<Selection> {
    select_pair_sums_with_groups(left, right, mask, rows, rows, side, cap)
}

/// Select from additive pair scores when each group mask is shared by several
/// adjacent score rows. `rows` must be a multiple of `mask_groups`; row
/// `r` uses mask group `r / (rows / mask_groups)`. This avoids expanding a
/// target pair mask once per slot.
pub fn select_pair_sums_grouped(
    left: &[f64],
    right: &[f64],
    mask: &[bool],
    rows: usize,
    mask_groups: usize,
    side: usize,
    cap: usize,
) -> Result<Selection> {
    select_pair_sums_with_groups(left, right, mask, rows, mask_groups, side, cap)
}

fn select_pair_sums_with_groups(
    left: &[f64],
    right: &[f64],
    mask: &[bool],
    rows: usize,
    mask_groups: usize,
    side: usize,
    cap: usize,
) -> Result<Selection> {
    let candidates = side.checked_mul(side).ok_or_else(|| {
        Error::Overflow(format!(
            "pair candidate count for side {side} overflows usize"
        ))
    })?;
    let endpoints = rows.checked_mul(side).ok_or_else(|| {
        Error::Overflow(format!("pair endpoints ({rows}, {side}) overflows usize"))
    })?;
    if mask_groups == 0 && rows == 0 {
        if !left.is_empty() || !right.is_empty() || !mask.is_empty() {
            return Err(Error::Shape(
                "empty pair selection has non-empty inputs".to_owned(),
            ));
        }
        return Ok(Selection {
            k: cap.min(candidates),
            n: candidates,
            indices: Vec::new(),
            valid: Vec::new(),
            scores: Vec::new(),
            weights: Vec::new(),
        });
    }
    if mask_groups == 0 || rows % mask_groups != 0 {
        return Err(Error::Shape(format!(
            "pair selection rows {rows} must be a positive multiple of mask groups {mask_groups}"
        )));
    }
    let pair_count = mask_groups.checked_mul(candidates).ok_or_else(|| {
        Error::Overflow(format!(
            "pair mask ({mask_groups}, {candidates}) overflows usize"
        ))
    })?;
    if left.len() != endpoints || right.len() != endpoints || mask.len() != pair_count {
        return Err(Error::Shape(format!(
            "pair selection expected {endpoints} endpoint scores and {pair_count} mask entries, got {} left scores, {} right scores, and {} mask entries",
            left.len(),
            right.len(),
            mask.len()
        )));
    }
    if !math::all_finite(left) || !math::all_finite(right) {
        return Err(Error::NonFinite("pair endpoint scores".to_owned()));
    }
    if candidates > 0 && u32::try_from(candidates - 1).is_err() {
        return Err(Error::Overflow(format!(
            "pair candidate count {candidates} exceeds u32 index range"
        )));
    }
    let k = cap.min(candidates);
    let output_len = rows.checked_mul(k).ok_or_else(|| {
        Error::Overflow(format!(
            "pair selection output ({rows}, {k}) overflows usize"
        ))
    })?;
    let mut indices = Vec::with_capacity(output_len);
    let mut valid = Vec::with_capacity(output_len);
    let mut scores = Vec::with_capacity(output_len);
    let mut weights = Vec::with_capacity(output_len);

    for row in 0..rows {
        let rows_per_group = rows / mask_groups;
        let mask_group = row / rows_per_group;
        let pair_mask = &mask[mask_group * candidates..(mask_group + 1) * candidates];
        let left_row = &left[row * side..(row + 1) * side];
        let right_row = &right[row * side..(row + 1) * side];

        // Match the finite check of the full `left + right` grid, but retain
        // no combined grid. Masked pairs are never added by the reference.
        for (flat, &is_valid) in pair_mask.iter().enumerate() {
            if is_valid {
                let score = left_row[flat / side] + right_row[flat % side];
                if !score.is_finite() {
                    return Err(Error::NonFinite("ordered pair edge scores".to_owned()));
                }
            }
        }

        let mut top = BinaryHeap::with_capacity(k.saturating_add(1));
        if k > 0 {
            for left_index in 0..side {
                for right_index in 0..side {
                    let index = left_index * side + right_index;
                    let score = if pair_mask[index] {
                        left_row[left_index] + right_row[right_index]
                    } else {
                        0.0
                    };
                    let candidate = Ranked::new(index as u32, score, pair_mask[index]);
                    if top.len() < k {
                        top.push(candidate);
                    } else if is_better(candidate, *top.peek().expect("non-empty top-k heap")) {
                        top.pop();
                        top.push(candidate);
                    }
                }
            }
        }
        let mut selected: Vec<Ranked> = top.into_vec();
        selected.sort_by(|&a, &b| compare_best_first(a, b));
        let row_indices: Vec<u32> = selected.iter().map(|entry| entry.index).collect();
        let row_valid: Vec<bool> = selected
            .iter()
            .map(|entry| pair_mask[entry.index as usize])
            .collect();
        let row_scores: Vec<f64> = selected
            .iter()
            .map(|entry| {
                if pair_mask[entry.index as usize] {
                    entry.key
                } else {
                    0.0
                }
            })
            .collect();
        let row_weights = math::masked_softmax_forward(&row_scores, &row_valid, 1, k)?;
        indices.extend_from_slice(&row_indices);
        valid.extend_from_slice(&row_valid);
        scores.extend_from_slice(&row_scores);
        weights.extend_from_slice(&row_weights);
    }
    Ok(Selection {
        k,
        n: candidates,
        indices,
        valid,
        scores,
        weights,
    })
}

/// Select exact top-cap pair sums using only a shared `[targets, side]`
/// source mask. This is the low-memory CRA path: it never creates a pair mask
/// or pair score tensor with a cubic token dimension. Each target's mask is
/// reused for every slot row.
pub fn select_pair_sums_from_sources(
    left: &[f64],
    right: &[f64],
    source_mask: &[bool],
    targets: usize,
    slots: usize,
    side: usize,
    cap: usize,
) -> Result<Selection> {
    let rows = targets.checked_mul(slots).ok_or_else(|| {
        Error::Overflow(format!(
            "pair endpoint rows ({targets}, {slots}) overflow usize"
        ))
    })?;
    let endpoints = rows.checked_mul(side).ok_or_else(|| {
        Error::Overflow(format!("pair endpoints ({rows}, {side}) overflow usize"))
    })?;
    let source_count = targets.checked_mul(side).ok_or_else(|| {
        Error::Overflow(format!("source mask ({targets}, {side}) overflow usize"))
    })?;
    if left.len() != endpoints || right.len() != endpoints || source_mask.len() != source_count {
        return Err(Error::Shape(format!(
            "pair selection expected {endpoints} endpoint scores and {source_count} source-mask entries, got {} left scores, {} right scores, and {} mask entries",
            left.len(),
            right.len(),
            source_mask.len()
        )));
    }
    if !math::all_finite(left) || !math::all_finite(right) {
        return Err(Error::NonFinite("pair endpoint scores".to_owned()));
    }
    let candidates = side.checked_mul(side).ok_or_else(|| {
        Error::Overflow(format!(
            "pair candidate count for side {side} overflows usize"
        ))
    })?;
    if candidates > 0 && u32::try_from(candidates - 1).is_err() {
        return Err(Error::Overflow(format!(
            "pair candidate count {candidates} exceeds u32 index range"
        )));
    }
    let k = cap.min(candidates);
    let output_len = rows.checked_mul(k).ok_or_else(|| {
        Error::Overflow(format!(
            "pair selection output ({rows}, {k}) overflows usize"
        ))
    })?;
    let mut indices = Vec::with_capacity(output_len);
    let mut valid = Vec::with_capacity(output_len);
    let mut scores = Vec::with_capacity(output_len);
    let mut weights = Vec::with_capacity(output_len);

    for row in 0..rows {
        let target = row / slots;
        let source = &source_mask[target * side..(target + 1) * side];
        let left_row = &left[row * side..(row + 1) * side];
        let right_row = &right[row * side..(row + 1) * side];
        let mut ordered_rights: Vec<usize> = (0..side).filter(|&index| source[index]).collect();
        ordered_rights.sort_by(|&a, &b| {
            if right_row[a] == right_row[b] {
                a.cmp(&b)
            } else {
                right_row[b].total_cmp(&right_row[a])
            }
        });
        // Equal endpoint scores already have ascending indices. Record their
        // run ends once so a large exact tie is not rescanned for every left.
        let mut equal_right_run_end = vec![0usize; ordered_rights.len()];
        let mut start = 0;
        while start < ordered_rights.len() {
            let mut end = start + 1;
            while end < ordered_rights.len()
                && right_row[ordered_rights[start]] == right_row[ordered_rights[end]]
            {
                end += 1;
            }
            equal_right_run_end[start..end].fill(end);
            start = end;
        }
        // Addition is monotone. For each left endpoint, checking the largest
        // and smallest legal right scores detects every possible finite-sum
        // overflow without enumerating the full Cartesian product.
        if ordered_rights.len() >= 2 {
            let last = ordered_rights.len() - 1;
            for &left_index in &ordered_rights {
                let max_right = if ordered_rights[0] == left_index {
                    ordered_rights[1]
                } else {
                    ordered_rights[0]
                };
                let min_right = if ordered_rights[last] == left_index {
                    ordered_rights[last - 1]
                } else {
                    ordered_rights[last]
                };
                if !(left_row[left_index] + right_row[max_right]).is_finite()
                    || !(left_row[left_index] + right_row[min_right]).is_finite()
                {
                    return Err(Error::NonFinite("ordered pair edge scores".to_owned()));
                }
            }
        }
        let mut cursors: Vec<PairSumCursor> = (0..side).map(|_| PairSumCursor::default()).collect();
        let mut top = BinaryHeap::<std::cmp::Reverse<Ranked>>::new();
        if k > 0 {
            for &left_index in &ordered_rights {
                if let Some(candidate) = cursors[left_index].next(
                    left_index,
                    left_row[left_index],
                    right_row,
                    &ordered_rights,
                    &equal_right_run_end,
                    side,
                ) {
                    top.push(std::cmp::Reverse(candidate));
                }
            }
        }
        let mut row_indices = Vec::with_capacity(k);
        let mut row_valid = Vec::with_capacity(k);
        let mut row_scores = Vec::with_capacity(k);
        while row_indices.len() < k {
            let Some(std::cmp::Reverse(entry)) = top.pop() else {
                break;
            };
            row_indices.push(entry.index);
            row_valid.push(true);
            row_scores.push(entry.key);
            let left_index = entry.index as usize / side;
            if let Some(candidate) = cursors[left_index].next(
                left_index,
                left_row[left_index],
                right_row,
                &ordered_rights,
                &equal_right_run_end,
                side,
            ) {
                top.push(std::cmp::Reverse(candidate));
            }
        }
        // Invalid scores are all ranked as -infinity; exact ties therefore
        // fill from the lowest flat pair index upward.
        if row_indices.len() < k {
            for left_index in 0..side {
                for right_index in 0..side {
                    let is_valid =
                        source[left_index] && source[right_index] && left_index != right_index;
                    if is_valid {
                        continue;
                    }
                    row_indices.push((left_index * side + right_index) as u32);
                    row_valid.push(false);
                    row_scores.push(0.0);
                    if row_indices.len() == k {
                        break;
                    }
                }
                if row_indices.len() == k {
                    break;
                }
            }
        }
        let row_weights = math::masked_softmax_forward(&row_scores, &row_valid, 1, k)?;
        indices.extend_from_slice(&row_indices);
        valid.extend_from_slice(&row_valid);
        scores.extend_from_slice(&row_scores);
        weights.extend_from_slice(&row_weights);
    }
    Ok(Selection {
        k,
        n: candidates,
        indices,
        valid,
        scores,
        weights,
    })
}

#[cfg(test)]
mod tests {
    use super::{
        select, select_pair_sums, select_pair_sums_from_sources, select_pair_sums_grouped,
    };
    use crate::error::Error;

    #[test]
    fn source_selector_checks_pair_overflow_even_when_cap_is_zero() {
        let error = select_pair_sums_from_sources(
            &[f64::MAX, f64::MAX],
            &[f64::MAX, f64::MAX],
            &[true, true],
            1,
            1,
            2,
            0,
        )
        .unwrap_err();
        assert_eq!(error, Error::NonFinite("ordered pair edge scores".into()));
    }

    #[test]
    fn source_streaming_selector_matches_dense_grid_over_random_masks_and_extremes() {
        let palette = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            1.0e16,
            -1.0e16,
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            f64::MAX,
            -f64::MAX,
        ];
        let mut state = 0xabc1_9727_fa41_0785u64;
        let mut random = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for side in 1..=8 {
            for _ in 0..300 {
                let left: Vec<f64> = (0..side)
                    .map(|_| palette[random() as usize % palette.len()])
                    .collect();
                let right: Vec<f64> = (0..side)
                    .map(|_| palette[random() as usize % palette.len()])
                    .collect();
                let sources: Vec<bool> = (0..side).map(|_| random() & 1 != 0).collect();
                let cap = random() as usize % (side * side + 2);
                let mask: Vec<bool> = (0..side * side)
                    .map(|flat| {
                        sources[flat / side] && sources[flat % side] && flat / side != flat % side
                    })
                    .collect();
                let grid: Vec<f64> = (0..side * side)
                    .map(|flat| {
                        if mask[flat] {
                            left[flat / side] + right[flat % side]
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let actual =
                    select_pair_sums_from_sources(&left, &right, &sources, 1, 1, side, cap);
                if grid.iter().any(|value| !value.is_finite()) {
                    assert!(
                        matches!(actual, Err(Error::NonFinite(_))),
                        "side={side}, cap={cap}"
                    );
                    continue;
                }
                let expected = select(&grid, &mask, 1, side * side, cap);
                assert_eq!(
                    actual, expected,
                    "side={side}, cap={cap}, left={left:?}, right={right:?}, sources={sources:?}"
                );
                if let (Ok(actual), Ok(expected)) = (actual, expected) {
                    for (a, e) in actual.scores.iter().zip(&expected.scores) {
                        assert_eq!(a.to_bits(), e.to_bits(), "selected score bit pattern");
                    }
                }
            }
        }
    }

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

    #[test]
    fn additive_pair_selection_matches_materialized_reference_for_every_small_mask() {
        let side = 3;
        let candidates = side * side;
        let left = [-2.0, 0.5, 0.5];
        let right = [1.0, -1.0, 0.5];
        for bits in 0u16..(1 << candidates) {
            let mask: Vec<bool> = (0..candidates)
                .map(|index| bits & (1 << index) != 0)
                .collect();
            let grid: Vec<f64> = (0..candidates)
                .map(|index| {
                    if mask[index] {
                        left[index / side] + right[index % side]
                    } else {
                        0.0
                    }
                })
                .collect();
            for cap in [0, 1, 2, 4, candidates, candidates + 2] {
                let expected = select(&grid, &mask, 1, candidates, cap).unwrap();
                let actual = select_pair_sums(&left, &right, &mask, 1, side, cap).unwrap();
                assert_eq!(actual, expected, "mask={bits:#b}, cap={cap}");
            }
        }
    }

    #[test]
    fn additive_pair_selection_preserves_signed_zero_ties_and_row_offsets() {
        let left = [0.0, 0.0, -0.0, -0.0];
        let right = [0.0, -0.0, 0.0, -0.0];
        let mask = [false, true, true, false, true, false, false, true];
        let selection = select_pair_sums(&left, &right, &mask, 2, 2, 4).unwrap();
        assert_eq!(selection.indices, vec![1, 2, 0, 3, 0, 3, 1, 2]);
        assert_eq!(
            selection.valid,
            vec![true, true, false, false, true, true, false, false]
        );
        assert_eq!(
            selection.weights,
            vec![0.5, 0.5, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0]
        );
    }

    #[test]
    fn additive_pair_selection_checks_unselected_valid_sum_overflow() {
        let error = select_pair_sums(
            &[f64::MAX, 0.0],
            &[f64::MAX, 0.0],
            &[true, false, false, false],
            1,
            2,
            1,
        )
        .unwrap_err();
        assert_eq!(
            error,
            Error::NonFinite("ordered pair edge scores".to_owned())
        );
    }

    #[test]
    fn endpoint_rounding_ties_use_pair_flat_index() {
        // 1e16 + 0 and 1e16 + 1 round to the same f64 value. A selector based
        // only on endpoint ranking can therefore choose the wrong pair.
        let selection = select_pair_sums_from_sources(
            &[1.0e16, 1.0e16],
            &[0.0, 1.0],
            &[true, true],
            1,
            1,
            2,
            1,
        )
        .unwrap();
        assert_eq!(selection.indices, vec![1]);
        assert_eq!(selection.scores, vec![1.0e16]);
    }

    #[test]
    fn grouped_pair_masks_match_expanded_rows_without_expansion() {
        let targets = 2;
        let slots = 2;
        let side = 3;
        let left = [0.0, 1.0, 2.0, 2.0, 1.0, 0.0, 3.0, 1.0, 2.0, -1.0, 0.0, 2.0];
        let right = [2.0, -1.0, 0.0, 0.0, 2.0, 1.0, 2.0, 1.0, -2.0, 1.0, 1.0, 0.0];
        let masks = [
            true, false, false, true, true, false, true, true, false, true, true, false, true,
            true, true, true, true, true,
        ];
        let mut expanded = Vec::new();
        for target_mask in masks.chunks_exact(side * side) {
            expanded.extend_from_slice(target_mask);
            expanded.extend_from_slice(target_mask);
        }
        let expanded_scores: Vec<f64> = (0..targets * slots * side * side)
            .map(|flat| {
                if expanded[flat] {
                    let row = flat / (side * side);
                    let pair = flat % (side * side);
                    left[row * side + pair / side] + right[row * side + pair % side]
                } else {
                    0.0
                }
            })
            .collect();
        let expected =
            select(&expanded_scores, &expanded, targets * slots, side * side, 4).unwrap();
        let actual =
            select_pair_sums_grouped(&left, &right, &masks, targets * slots, targets, side, 4)
                .unwrap();
        assert_eq!(actual, expected);
    }
}
