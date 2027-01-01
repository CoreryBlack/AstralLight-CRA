//! Selected pair scores computed directly from endpoint projections.
//!
//! The compact CPU training path chooses pair indices one target at a time.
//! This operator then recomputes only those selected endpoint scores, avoiding
//! the full `[B, T, S, T]` left/right score grids. Its VJP preserves the two
//! reductions of the reference graph: selected pair deltas first accumulate
//! by endpoint in flat-pair order, then endpoint score gradients visit sources
//! in ascending order.

use super::{Check, NodeId, Tape, Vjp, accumulate};
use crate::error::{Error, Result};
use crate::tensor::{Mask, numel};

/// Compute selected ordered-pair sums from the query and both role addresses.
///
/// Returns a flattened `[B*T*S, K]` tensor. Invalid slots are exact positive
/// zero. `indices` and `selected_valid` are row-major with `B*T*S` rows.
pub(crate) fn selected_endpoint_pair_sums(
    tape: &mut Tape,
    label: &str,
    check: &Check,
    query: NodeId,
    left_address: NodeId,
    right_address: NodeId,
    valid: &Mask,
    causal: bool,
    indices: &[u32],
    selected_valid: &[bool],
    side: usize,
) -> Result<NodeId> {
    let query_shape = tape.node_shape(query).to_vec();
    if query_shape.len() != 4 {
        return Err(Error::Shape(format!(
            "{label} query must have shape [B, T, S, W], got {query_shape:?}"
        )));
    }
    let (batch, tokens, slots, width) = (
        query_shape[0],
        query_shape[1],
        query_shape[2],
        query_shape[3],
    );
    if tokens != side {
        return Err(Error::Shape(format!(
            "{label} side {side} does not match query token count {tokens}"
        )));
    }
    let expected_address_shape = [batch, tokens, width];
    if tape.node_shape(left_address) != expected_address_shape
        || tape.node_shape(right_address) != expected_address_shape
    {
        return Err(Error::Shape(format!(
            "{label} endpoint addresses must both have shape {expected_address_shape:?}"
        )));
    }
    if valid.shape() != [batch, tokens] {
        return Err(Error::Shape(format!(
            "{label} validity mask must have shape [{batch}, {tokens}], got {:?}",
            valid.shape()
        )));
    }
    let valid_len = numel(&[batch, tokens])?;
    if valid.data().len() != valid_len {
        return Err(Error::Shape(format!(
            "{label} validity mask storage does not match its shape"
        )));
    }

    let rows = numel(&[batch, tokens, slots])?;
    if indices.len() != selected_valid.len()
        || (rows == 0 && !indices.is_empty())
        || (rows > 0 && indices.len() % rows != 0)
    {
        return Err(Error::Shape(format!(
            "{label} selected index and validity extents do not match rows"
        )));
    }
    let k = if rows == 0 { 0 } else { indices.len() / rows };
    let candidate_count = side
        .checked_mul(side)
        .ok_or_else(|| Error::Overflow(format!("{label} pair index extent overflows usize")))?;
    if indices
        .iter()
        .any(|&index| index as usize >= candidate_count)
    {
        return Err(Error::Index(format!(
            "{label} selected pair index out of range"
        )));
    }

    let output_len = numel(&[rows, k])?;
    let query_data = tape.node_value(query).data();
    let left_data = tape.node_value(left_address).data();
    let right_data = tape.node_value(right_address).data();
    let mut valid_counts = vec![0usize; batch];
    let mut valid_before = vec![0usize; batch * tokens];
    for item in 0..batch {
        let row = &valid.data()[item * tokens..(item + 1) * tokens];
        valid_counts[item] = row.iter().filter(|&&is_valid| is_valid).count();
        let mut count = 0usize;
        for target in 0..tokens {
            valid_before[item * tokens + target] = count;
            if row[target] {
                count += 1;
            }
        }
    }
    let mut value = vec![0.0; output_len];
    if tokens > 0 && width > 0 {
        for row in 0..rows {
            let target_row = row / slots;
            let batch_index = target_row / tokens;
            let target = target_row % tokens;
            let target_valid = valid.data()[target_row];
            let has_pairs = target_valid
                && if causal {
                    valid_before[target_row] >= 2
                } else {
                    valid_counts[batch_index] >= 3
                };
            if !has_pairs {
                continue;
            }
            let query_start = row * width;
            for rank in 0..k {
                let selection_index = row * k + rank;
                if !selected_valid[selection_index] {
                    continue;
                }
                let pair = indices[selection_index] as usize;
                let left_source = pair / side;
                let right_source = pair % side;
                let mut left_score = 0.0;
                let mut right_score = 0.0;
                let left_visible = if causal {
                    left_source < target
                } else {
                    left_source != target
                };
                let right_visible = if causal {
                    right_source < target
                } else {
                    right_source != target
                };
                if left_visible && valid.data()[batch_index * tokens + left_source] {
                    let left_start = (batch_index * tokens + left_source) * width;
                    for dimension in 0..width {
                        left_score +=
                            query_data[query_start + dimension] * left_data[left_start + dimension];
                    }
                    // Endpoint score scatter starts from +0.0 in the
                    // historical graph. Retain its signed-zero canonicalization.
                    left_score = 0.0 + left_score;
                }
                if right_visible && valid.data()[batch_index * tokens + right_source] {
                    let right_start = (batch_index * tokens + right_source) * width;
                    for dimension in 0..width {
                        right_score += query_data[query_start + dimension]
                            * right_data[right_start + dimension];
                    }
                    right_score = 0.0 + right_score;
                }
                value[selection_index] = left_score + right_score;
            }
        }
    }

    tape.push(
        label,
        check,
        vec![rows, k],
        value,
        Vjp::SelectedEndpointPairSums {
            query,
            left_address,
            right_address,
            valid: valid.data().to_vec(),
            causal,
            indices: indices.to_vec(),
            selected_valid: selected_valid.to_vec(),
            side,
        },
    )
}

/// VJP for [`selected_endpoint_pair_sums`].
pub(crate) fn vjp_selected_endpoint_pair_sums(
    tape: &Tape,
    delta: &[f64],
    query: NodeId,
    left_address: NodeId,
    right_address: NodeId,
    valid: &[bool],
    causal: bool,
    indices: &[u32],
    selected_valid: &[bool],
    side: usize,
    grads: &mut [Option<Vec<f64>>],
) -> Result<()> {
    let query_shape = tape.node_shape(query);
    if query_shape.len() != 4 {
        return Err(Error::Shape(
            "selected endpoint query shape changed".to_owned(),
        ));
    }
    let (batch, tokens, slots, width) = (
        query_shape[0],
        query_shape[1],
        query_shape[2],
        query_shape[3],
    );
    let expected_address_shape = [batch, tokens, width];
    let rows = numel(&[batch, tokens, slots])?;
    let valid_len = numel(&[batch, tokens])?;
    if tokens != side
        || tape.node_shape(left_address) != expected_address_shape
        || tape.node_shape(right_address) != expected_address_shape
        || valid.len() != valid_len
        || indices.len() != selected_valid.len()
        || (rows == 0 && !indices.is_empty())
        || (rows > 0 && indices.len() % rows != 0)
    {
        return Err(Error::Shape(
            "selected endpoint backward extent mismatch".to_owned(),
        ));
    }
    let k = if rows == 0 { 0 } else { indices.len() / rows };
    if delta.len() != indices.len() {
        return Err(Error::Shape(
            "selected endpoint score gradient extent mismatch".to_owned(),
        ));
    }
    let candidate_count = side.checked_mul(side).ok_or_else(|| {
        Error::Overflow("selected endpoint pair index extent overflows usize".to_owned())
    })?;
    if indices
        .iter()
        .any(|&index| index as usize >= candidate_count)
    {
        return Err(Error::Index(
            "selected endpoint gradient pair index out of range".to_owned(),
        ));
    }

    let query_data = tape.node_value(query).data();
    let left_data = tape.node_value(left_address).data();
    let right_data = tape.node_value(right_address).data();
    let mut valid_counts = vec![0usize; batch];
    for item in 0..batch {
        let row = &valid[item * tokens..(item + 1) * tokens];
        valid_counts[item] = row.iter().filter(|&&is_valid| is_valid).count();
    }

    // The historical tape creates left scores before right scores, so the
    // reverse sweep accumulates the right-role query contribution first.
    // Keep the two roles separate and release each target's [S,T] delta scratch
    // before moving to the next role or target.
    let (query_right, address_right) = role_vjp(
        query_data,
        right_data,
        delta,
        valid,
        &valid_counts,
        indices,
        selected_valid,
        batch,
        tokens,
        slots,
        width,
        k,
        side,
        causal,
        false,
    );
    accumulate(grads, query, &query_right);
    accumulate(grads, right_address, &address_right);

    let (query_left, address_left) = role_vjp(
        query_data,
        left_data,
        delta,
        valid,
        &valid_counts,
        indices,
        selected_valid,
        batch,
        tokens,
        slots,
        width,
        k,
        side,
        causal,
        true,
    );
    accumulate(grads, query, &query_left);
    accumulate(grads, left_address, &address_left);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn role_vjp(
    query: &[f64],
    address: &[f64],
    delta: &[f64],
    valid: &[bool],
    valid_counts: &[usize],
    indices: &[u32],
    selected_valid: &[bool],
    batch: usize,
    tokens: usize,
    slots: usize,
    width: usize,
    k: usize,
    side: usize,
    causal: bool,
    left_role: bool,
) -> (Vec<f64>, Vec<f64>) {
    let mut query_gradient = vec![0.0; batch * tokens * slots * width];
    let mut address_gradient = vec![0.0; batch * tokens * width];

    for item in 0..batch {
        let target_base = item * tokens;
        let mut valid_before = 0usize;
        for target in 0..tokens {
            let target_valid = valid[target_base + target];
            let has_pairs = target_valid
                && if causal {
                    valid_before >= 2
                } else {
                    valid_counts[item] >= 3
                };
            if has_pairs {
                let target_row = target_base + target;
                let mut endpoint_delta = vec![0.0; slots * side];

                // Match SelectedPairSums VJP: each target/slot's selected
                // deltas are reduced by flat pair index, preserving duplicate
                // indices in their original rank order.
                for slot in 0..slots {
                    let row = target_row * slots + slot;
                    let mut selected = Vec::<(usize, f64)>::new();
                    for rank in 0..k {
                        let selection_index = row * k + rank;
                        if selected_valid[selection_index] {
                            selected
                                .push((indices[selection_index] as usize, delta[selection_index]));
                        }
                    }
                    selected.sort_by_key(|(pair, _)| *pair);
                    let endpoint_row = slot * side;
                    for (pair, gradient) in selected {
                        let source = if left_role { pair / side } else { pair % side };
                        endpoint_delta[endpoint_row + source] += gradient;
                    }
                }

                // Match EndpointScores VJP source ordering and its two
                // reduction stages. Query gradients reduce sources in
                // ascending order; address gradients reduce slots per edge,
                // then accumulate edges in source/target order.
                for source in 0..tokens {
                    let visible = if causal {
                        source < target
                    } else {
                        source != target
                    };
                    if !visible || !valid[target_base + source] {
                        continue;
                    }
                    let address_start = (target_base + source) * width;
                    for slot in 0..slots {
                        let query_start = (target_row * slots + slot) * width;
                        let score_delta = endpoint_delta[slot * side + source];
                        for dimension in 0..width {
                            let contribution =
                                0.0 + score_delta * address[address_start + dimension];
                            query_gradient[query_start + dimension] += contribution;
                        }
                    }
                    for dimension in 0..width {
                        let mut edge_contribution = 0.0;
                        for slot in 0..slots {
                            let query_index = (target_row * slots + slot) * width + dimension;
                            edge_contribution +=
                                endpoint_delta[slot * side + source] * query[query_index];
                        }
                        address_gradient[address_start + dimension] += edge_contribution;
                    }
                }
            }
            if target_valid {
                valid_before += 1;
            }
        }
    }
    (query_gradient, address_gradient)
}

#[cfg(test)]
mod tests {
    use super::selected_endpoint_pair_sums;
    use crate::tape::ops_elementwise::scale;
    use crate::tape::ops_endpoint::endpoint_scores;
    use crate::tape::ops_index::reshape;
    use crate::tape::ops_pair::selected_pair_sums;
    use crate::tape::test_util::check_grad;
    use crate::tape::{Check, Tape};
    use crate::tensor::Mask;

    fn patterned(count: usize, divisor: i32) -> Vec<f64> {
        (0..count)
            .map(|index| ((index as i32 * 19 % 37) - 18) as f64 / divisor as f64)
            .collect()
    }

    fn bits(values: &[f64]) -> Vec<u64> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    fn selections(
        valid: &Mask,
        slots: usize,
        side: usize,
        k: usize,
        causal: bool,
    ) -> (Vec<u32>, Vec<bool>) {
        let targets = valid.shape()[0] * valid.shape()[1];
        let rows = targets * slots;
        let mut indices = vec![0u32; rows * k];
        let mut selected_valid = vec![false; rows * k];
        for target_row in 0..targets {
            let item = target_row / side;
            let target = target_row % side;
            let mut sources: Vec<_> = (0..side)
                .filter(|&source| {
                    let visible = if causal {
                        source < target
                    } else {
                        source != target
                    };
                    visible && valid.data()[item * side + source]
                })
                .collect();
            if !valid.data()[target_row] || sources.len() < 2 {
                sources.clear();
            }
            let mut pairs = Vec::new();
            for &left in &sources {
                for &right in &sources {
                    if left != right {
                        pairs.push((left * side + right) as u32);
                    }
                }
            }
            // Reverse the flat ordering and repeat the first pair to stress
            // stable duplicate accumulation independently of selection rank.
            pairs.reverse();
            if let Some(&first) = pairs.first() {
                pairs.push(first);
            }
            if causal && target + 1 < side && valid.data()[target_row] {
                let partner = sources.first().copied().unwrap_or(0);
                pairs.push(((target + 1) * side + partner) as u32);
            }
            // A self pair is not emitted by the production selector. Keeping
            // self and future pairs in this tape-level oracle test verifies
            // that the fused op reads endpoint zeros for invisible entries
            // exactly as the old score grids did.
            if valid.data()[target_row] {
                pairs.push((target * side + target) as u32);
            }
            for slot in 0..slots {
                let row = target_row * slots + slot;
                for rank in 0..k.min(pairs.len()) {
                    indices[row * k + rank] = pairs[rank];
                    selected_valid[row * k + rank] = true;
                }
            }
        }
        (indices, selected_valid)
    }

    fn compare_old_graph(valid: &Mask, causal: bool) {
        let (batch, tokens, slots, width, k) = (valid.shape()[0], valid.shape()[1], 3, 5, 5);
        let query_values = patterned(batch * tokens * slots * width, 23);
        let left_values = patterned(batch * tokens * width, 17);
        let right_values = patterned(batch * tokens * width, 19);
        let (indices, selected_valid) = selections(valid, slots, tokens, k, causal);

        let mut old = Tape::new();
        let old_query = old
            .leaf(
                "query",
                &Check::Full,
                vec![batch, tokens, slots, width],
                query_values.clone(),
            )
            .unwrap();
        let old_left = old
            .leaf(
                "left",
                &Check::Full,
                vec![batch, tokens, width],
                left_values.clone(),
            )
            .unwrap();
        let old_right = old
            .leaf(
                "right",
                &Check::Full,
                vec![batch, tokens, width],
                right_values.clone(),
            )
            .unwrap();
        let old_left_scores = endpoint_scores(
            &mut old,
            "left",
            &Check::Full,
            old_query,
            old_left,
            valid,
            causal,
        )
        .unwrap();
        let old_right_scores = endpoint_scores(
            &mut old,
            "right",
            &Check::Full,
            old_query,
            old_right,
            valid,
            causal,
        )
        .unwrap();
        let rows = batch * tokens * slots;
        let old_left_rows = reshape(
            &mut old,
            "left rows",
            &Check::Full,
            old_left_scores,
            vec![rows, tokens],
        )
        .unwrap();
        let old_right_rows = reshape(
            &mut old,
            "right rows",
            &Check::Full,
            old_right_scores,
            vec![rows, tokens],
        )
        .unwrap();
        let old_selected = selected_pair_sums(
            &mut old,
            "selected scores",
            &Check::Full,
            old_left_rows,
            old_right_rows,
            &indices,
            &selected_valid,
            tokens,
        )
        .unwrap();
        // An earlier consumer gives the query an existing adjoint before the
        // right-then-left endpoint VJPs accumulate into it.
        let old_aux = scale(&mut old, "query aux", &Check::Full, old_query, 0.375).unwrap();

        let mut fused = Tape::new();
        let fused_query = fused
            .leaf(
                "query",
                &Check::Full,
                vec![batch, tokens, slots, width],
                query_values,
            )
            .unwrap();
        let fused_left = fused
            .leaf(
                "left",
                &Check::Full,
                vec![batch, tokens, width],
                left_values,
            )
            .unwrap();
        let fused_right = fused
            .leaf(
                "right",
                &Check::Full,
                vec![batch, tokens, width],
                right_values,
            )
            .unwrap();
        let fused_selected = selected_endpoint_pair_sums(
            &mut fused,
            "selected scores",
            &Check::Full,
            fused_query,
            fused_left,
            fused_right,
            valid,
            causal,
            &indices,
            &selected_valid,
            tokens,
        )
        .unwrap();
        let fused_aux = scale(&mut fused, "query aux", &Check::Full, fused_query, 0.375).unwrap();

        assert_eq!(old.shape(old_selected), fused.shape(fused_selected));
        assert_eq!(
            bits(old.value(old_selected).unwrap().data()),
            bits(fused.value(fused_selected).unwrap().data())
        );
        let seed = patterned(rows * k, 11);
        let aux_seed = patterned(batch * tokens * slots * width, 13);
        let old_grads = old
            .backward(&[(old_selected, seed.clone()), (old_aux, aux_seed.clone())])
            .unwrap();
        let fused_grads = fused
            .backward(&[(fused_selected, seed), (fused_aux, aux_seed)])
            .unwrap();
        for (old_id, fused_id) in [
            (old_query, fused_query),
            (old_left, fused_left),
            (old_right, fused_right),
        ] {
            assert_eq!(
                old_grads[old_id.index()].as_deref().map(bits),
                fused_grads[fused_id.index()].as_deref().map(bits)
            );
        }
    }

    #[test]
    fn selected_endpoint_scores_and_vjp_match_composed_reference_bitwise() {
        let valid = Mask::new(
            vec![2, 5],
            vec![true, true, false, true, true, true, false, true, true, true],
        )
        .unwrap();
        for causal in [false, true] {
            compare_old_graph(&valid, causal);
        }
        let sparse = Mask::new(vec![1, 4], vec![true, false, true, true]).unwrap();
        for causal in [false, true] {
            compare_old_graph(&sparse, causal);
        }
    }

    #[test]
    fn selected_endpoint_empty_selection_keeps_positive_zero_and_no_parent_grads() {
        let valid = Mask::new(vec![1, 3], vec![true, false, true]).unwrap();
        let mut tape = Tape::new();
        let query = tape
            .leaf("query", &Check::Full, vec![1, 3, 2, 2], vec![1.0; 12])
            .unwrap();
        let left = tape
            .leaf("left", &Check::Full, vec![1, 3, 2], vec![1.0; 6])
            .unwrap();
        let right = tape
            .leaf("right", &Check::Full, vec![1, 3, 2], vec![1.0; 6])
            .unwrap();
        let indices = vec![0u32; 1 * 3 * 2 * 4];
        let selected_valid = vec![false; indices.len()];
        let output = selected_endpoint_pair_sums(
            &mut tape,
            "selected scores",
            &Check::Full,
            query,
            left,
            right,
            &valid,
            true,
            &indices,
            &selected_valid,
            3,
        )
        .unwrap();
        assert!(
            tape.value(output)
                .unwrap()
                .data()
                .iter()
                .all(|value| value.to_bits() == 0)
        );
        let grads = tape
            .backward(&[(output, vec![1.0; indices.len()])])
            .unwrap();
        assert!(grads[query.index()].is_none());
        assert!(grads[left.index()].is_none());
        assert!(grads[right.index()].is_none());
    }

    #[test]
    fn selected_endpoint_vjp_matches_finite_differences() {
        let valid = Mask::new(vec![1, 4], vec![true, false, true, true]).unwrap();
        let inputs = [
            (vec![1, 4, 2, 3], patterned(24, 7)),
            (vec![1, 4, 3], patterned(12, 11)),
            (vec![1, 4, 3], patterned(12, 13)),
        ];
        for causal in [false, true] {
            let (indices, selected_valid) = selections(&valid, 2, 4, 3, causal);
            let error = check_grad(&inputs, |tape, nodes| {
                selected_endpoint_pair_sums(
                    tape,
                    "selected scores",
                    &Check::Full,
                    nodes[0],
                    nodes[1],
                    nodes[2],
                    &valid,
                    causal,
                    &indices,
                    &selected_valid,
                    4,
                )
                .unwrap()
            });
            assert!(error <= 1e-8, "causal={causal}, error={error}");
        }
    }
}
