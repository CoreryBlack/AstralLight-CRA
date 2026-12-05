//! Target-aware source and ordered-pair masks.
//!
//! For a validity mask `valid[B, T]`:
//!
//! * `source_mask[b, t, s] = valid[b, t] & valid[b, s] & visible(t, s)`,
//!   where `visible(t, s)` is `s < t` in causal mode and `s != t` otherwise;
//! * `pair_mask[b, t, l, r] = source_mask[b, t, l] & source_mask[b, t, r]
//!   & (l != r)`.
//!
//! Padding tokens therefore never participate in an edge and a target never
//! pairs with itself. The row lists enumerate the flat indices (row-major,
//! ascending) used by the edge-only projections in the core forward pass.

use crate::error::{Error, Result};
use crate::tensor::{Mask, numel};

/// Source/pair masks plus the flat row lists they induce.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Masks {
    valid: Mask,
    source_mask: Mask,
    pair_mask: Mask,
    source_rows: Vec<usize>,
    active_rows: Vec<usize>,
    pair_target_rows: Vec<usize>,
    left_endpoint_rows: Vec<usize>,
    right_endpoint_rows: Vec<usize>,
}

impl Masks {
    /// Build the masks for `valid[B, T]`.
    pub fn build(valid: &Mask, causal: bool) -> Result<Self> {
        if valid.shape().len() != 2 {
            return Err(Error::Shape(format!(
                "valid must have shape [B, T], got {:?}",
                valid.shape()
            )));
        }
        let batch = valid.shape()[0];
        let tokens = valid.shape()[1];
        let valid_data = valid.data();

        let source_count = numel(&[batch, tokens, tokens])?;
        let pair_count = numel(&[batch, tokens, tokens, tokens])?;
        let mut source_data = vec![false; source_count];
        for (flat, slot) in source_data.iter_mut().enumerate() {
            let source = flat % tokens;
            let target = (flat / tokens) % tokens;
            let item = flat / (tokens * tokens);
            let visible = if causal {
                source < target
            } else {
                source != target
            };
            *slot =
                valid_data[item * tokens + target] && valid_data[item * tokens + source] && visible;
        }

        let mut pair_data = vec![false; pair_count];
        for (flat, slot) in pair_data.iter_mut().enumerate() {
            let right = flat % tokens;
            let left = (flat / tokens) % tokens;
            let target = (flat / (tokens * tokens)) % tokens;
            let item = flat / (tokens * tokens * tokens);
            let base = (item * tokens + target) * tokens;
            *slot = source_data[base + left] && source_data[base + right] && left != right;
        }

        let mut source_rows = Vec::new();
        let mut active_rows = Vec::new();
        for item in 0..batch {
            for target in 0..tokens {
                let base = (item * tokens + target) * tokens;
                let mut active = false;
                for source in 0..tokens {
                    if source_data[base + source] {
                        source_rows.push(base + source);
                        active = true;
                    }
                }
                if active {
                    active_rows.push(item * tokens + target);
                }
            }
        }

        let mut pair_target_rows = Vec::new();
        let mut left_endpoint_rows = Vec::new();
        let mut right_endpoint_rows = Vec::new();
        for item in 0..batch {
            for target in 0..tokens {
                let row = item * tokens + target;
                let base = row * tokens;
                let mut has_pair = false;
                for left in 0..tokens {
                    let mut left_used = false;
                    for right in 0..tokens {
                        if pair_data[(base + left) * tokens + right] {
                            left_used = true;
                            break;
                        }
                    }
                    if left_used {
                        left_endpoint_rows.push(base + left);
                        has_pair = true;
                    }
                }
                for right in 0..tokens {
                    let mut right_used = false;
                    for left in 0..tokens {
                        if pair_data[(base + left) * tokens + right] {
                            right_used = true;
                            break;
                        }
                    }
                    if right_used {
                        right_endpoint_rows.push(base + right);
                    }
                }
                if has_pair {
                    pair_target_rows.push(row);
                }
            }
        }

        Ok(Self {
            valid: valid.clone(),
            source_mask: Mask::new(vec![batch, tokens, tokens], source_data)?,
            pair_mask: Mask::new(vec![batch, tokens, tokens, tokens], pair_data)?,
            source_rows,
            active_rows,
            pair_target_rows,
            left_endpoint_rows,
            right_endpoint_rows,
        })
    }

    /// Original `[B, T]` validity mask.
    pub fn valid(&self) -> &Mask {
        &self.valid
    }

    /// `[B, T, T]` source mask.
    pub fn source_mask(&self) -> &Mask {
        &self.source_mask
    }

    /// `[B, T, T, T]` ordered-pair mask, indexed `[b, t, l, r]`.
    pub fn pair_mask(&self) -> &Mask {
        &self.pair_mask
    }

    /// Whether any target has at least one legal source.
    pub fn has_source(&self) -> bool {
        !self.source_rows.is_empty()
    }

    /// Whether any target has at least one legal ordered pair.
    pub fn has_pair(&self) -> bool {
        !self.pair_target_rows.is_empty()
    }

    /// Flat `(b, t, s)` indices of legal source edges, ascending.
    pub fn source_rows(&self) -> &[usize] {
        &self.source_rows
    }

    /// Flat `(b, t)` indices of targets with at least one source, ascending.
    pub fn active_rows(&self) -> &[usize] {
        &self.active_rows
    }

    /// Flat `(b, t)` indices of targets with at least one pair, ascending.
    pub fn pair_target_rows(&self) -> &[usize] {
        &self.pair_target_rows
    }

    /// Flat `(b, t, l)` indices of left endpoints used by a pair, ascending.
    pub fn left_endpoint_rows(&self) -> &[usize] {
        &self.left_endpoint_rows
    }

    /// Flat `(b, t, r)` indices of right endpoints used by a pair, ascending.
    pub fn right_endpoint_rows(&self) -> &[usize] {
        &self.right_endpoint_rows
    }
}

#[cfg(test)]
mod tests {
    use super::Masks;
    use crate::tensor::Mask;

    fn all_valid(tokens: usize) -> Mask {
        Mask::new(vec![1, tokens], vec![true; tokens]).unwrap()
    }

    #[test]
    fn causal_source_mask_matches_the_reference_matrix() {
        let masks = Masks::build(&all_valid(3), true).unwrap();
        assert_eq!(
            masks.source_mask().data(),
            &[
                false, false, false, //
                true, false, false, //
                true, true, false,
            ]
        );
        assert_eq!(
            masks.source_rows(),
            &[3, 6, 7],
            "source rows must be ascending flat (b, t, s) indices"
        );
        assert_eq!(masks.active_rows(), &[1, 2]);
    }

    #[test]
    fn bidirectional_source_mask_excludes_self_edges() {
        let masks = Masks::build(&all_valid(3), false).unwrap();
        assert_eq!(
            masks.source_mask().data(),
            &[
                false, true, true, //
                true, false, true, //
                true, true, false,
            ]
        );
        assert_eq!(masks.source_rows(), &[1, 2, 3, 5, 6, 7]);
        assert_eq!(masks.active_rows(), &[0, 1, 2]);
    }

    #[test]
    fn pair_mask_has_an_empty_diagonal_and_one_ordered_pair_per_direction() {
        for causal in [true, false] {
            let masks = Masks::build(&all_valid(3), causal).unwrap();
            for left in 0..3 {
                for right in 0..3 {
                    let value = masks.pair_mask().get(&[0, 2, left, right]).unwrap();
                    if left == right {
                        assert!(!value, "diagonal pair ({left}, {right}) must be empty");
                    }
                }
            }
        }
        let causal = Masks::build(&all_valid(3), true).unwrap();
        // t=0 has no source, t=1 has one source (no pair), t=2 has two sources
        // and therefore two ordered pairs.
        for target in 0..3 {
            let count = causal
                .pair_mask()
                .data()
                .chunks(9)
                .nth(target)
                .unwrap()
                .iter()
                .filter(|value| **value)
                .count();
            assert_eq!(count, [0, 0, 2][target], "target {target} pair count");
        }
        assert_eq!(causal.pair_target_rows(), &[2]);
        assert_eq!(causal.left_endpoint_rows(), &[6, 7]);
        assert_eq!(causal.right_endpoint_rows(), &[6, 7]);
        let bidirectional = Masks::build(&all_valid(3), false).unwrap();
        assert_eq!(bidirectional.pair_target_rows(), &[0, 1, 2]);
        for target in 0..3 {
            let count = bidirectional
                .pair_mask()
                .data()
                .chunks(9)
                .nth(target)
                .unwrap()
                .iter()
                .filter(|value| **value)
                .count();
            // Two sources per target, ordered: 2 * 1 = 2 pairs.
            assert_eq!(count, 2, "bidirectional target {target} pair count");
        }
    }

    #[test]
    fn padding_creates_no_edges() {
        let mask = Mask::new(vec![1, 3], vec![true, false, true]).unwrap();
        let masks = Masks::build(&mask, false).unwrap();
        assert_eq!(
            masks.source_mask().data(),
            &[
                false, false, true, //
                false, false, false, //
                true, false, false,
            ]
        );
        assert!(!masks.has_pair());
        assert_eq!(masks.pair_target_rows(), &[] as &[usize]);
        assert!(masks.has_source());
        assert_eq!(masks.source_rows(), &[2, 6]);
    }

    #[test]
    fn all_padding_has_no_rows() {
        let mask = Mask::new(vec![2, 2], vec![false; 4]).unwrap();
        let masks = Masks::build(&mask, true).unwrap();
        assert!(!masks.has_source());
        assert!(!masks.has_pair());
        assert!(masks.source_rows().is_empty());
        assert!(masks.active_rows().is_empty());
        assert!(masks.pair_target_rows().is_empty());
        assert!(masks.left_endpoint_rows().is_empty());
        assert!(masks.right_endpoint_rows().is_empty());
    }

    #[test]
    fn single_token_has_no_source_or_pair() {
        let masks = Masks::build(&all_valid(1), false).unwrap();
        assert!(!masks.has_source());
        assert!(!masks.has_pair());
    }

    #[test]
    fn rank_mismatch_is_rejected() {
        let mask = Mask::new(vec![3], vec![true; 3]).unwrap();
        assert!(Masks::build(&mask, true).is_err());
    }
}
