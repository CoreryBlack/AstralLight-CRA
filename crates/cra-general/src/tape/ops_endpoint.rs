//! Fused endpoint scores for ordered pair proposals.
//!
//! The dense reference implementation gathers each eligible `(target,
//! source)` edge, materializes `[edges, slots, width]` products, reduces the
//! width, then scatters into `[B, T, S, T]`. This operator preserves that edge
//! order and reduction order without retaining the edge-by-slot-by-width
//! intermediates.

use super::{Check, NodeId, Tape, Vjp, accumulate};
use crate::error::{Error, Result};
use crate::select::{Selection, select_pair_sums_from_sources};
use crate::tensor::{Mask, numel};

/// Select pair sums from endpoint scores while retaining only one target row
/// at a time. The full finite checks run in the same left-then-right order as
/// the materialized endpoint graph before any pair-sum overflow is reported.
pub(crate) fn select_endpoint_pair_sums(
    tape: &Tape,
    query: NodeId,
    left_address: NodeId,
    right_address: NodeId,
    valid: &Mask,
    causal: bool,
    cap: usize,
) -> Result<Selection> {
    let query_shape = tape.node_shape(query);
    if query_shape.len() != 4 {
        return Err(Error::Shape(format!(
            "pair endpoint query must have shape [B, T, S, W], got {query_shape:?}"
        )));
    }
    let (batch, tokens, slots, width) = (
        query_shape[0],
        query_shape[1],
        query_shape[2],
        query_shape[3],
    );
    let address_shape = [batch, tokens, width];
    if tape.node_shape(left_address) != address_shape
        || tape.node_shape(right_address) != address_shape
    {
        return Err(Error::Shape(format!(
            "pair endpoint addresses must have shape {address_shape:?}"
        )));
    }
    if valid.shape() != [batch, tokens] {
        return Err(Error::Shape(format!(
            "pair endpoint validity mask must have shape [{batch}, {tokens}], got {:?}",
            valid.shape()
        )));
    }

    let targets = numel(&[batch, tokens])?;
    let _pair_grid_rows = numel(&[batch, tokens, tokens])?;
    let slot_rows = numel(&[batch, tokens, slots])?;
    let _output_extent = numel(&[batch, tokens, slots, tokens])?;
    let endpoint_row_len = slots
        .checked_mul(tokens)
        .ok_or_else(|| Error::Overflow("pair endpoint row overflows usize".to_owned()))?;
    if valid.data().len() != targets {
        return Err(Error::Shape(
            "pair endpoint validity mask storage does not match its shape".to_owned(),
        ));
    }

    let query_data = tape.node_value(query).data();
    let left_data = tape.node_value(left_address).data();
    let right_data = tape.node_value(right_address).data();
    let mut valid_counts = vec![0usize; batch];
    if !causal {
        for (item, row) in valid.data().chunks_exact(tokens.max(1)).enumerate() {
            valid_counts[item] = row.iter().filter(|&&is_valid| is_valid).count();
        }
    }

    // The former graph built all left scores before the right role. Preserve
    // its Check::Full query, address, product, then reduction error order.
    validate_endpoint_role(
        "left",
        query_data,
        left_data,
        valid.data(),
        &valid_counts,
        batch,
        tokens,
        slots,
        width,
        causal,
    )?;
    validate_endpoint_role(
        "right",
        query_data,
        right_data,
        valid.data(),
        &valid_counts,
        batch,
        tokens,
        slots,
        width,
        causal,
    )?;

    let candidate_count = tokens
        .checked_mul(tokens)
        .ok_or_else(|| Error::Overflow("pair candidate count overflows usize".to_owned()))?;
    if candidate_count > 0 && u32::try_from(candidate_count - 1).is_err() {
        return Err(Error::Overflow(format!(
            "pair candidate count {candidate_count} exceeds u32 index range"
        )));
    }
    let k = cap.min(candidate_count);
    let output_len = slot_rows
        .checked_mul(k)
        .ok_or_else(|| Error::Overflow("pair selection output overflows usize".to_owned()))?;

    // Endpoint checks are global, matching the composed endpoint graph. Pair
    // additions and masked softmax remain row-local in the selector: this
    // preserves its Check::Full error order across target rows.
    let mut left_row = vec![0.0; endpoint_row_len];
    let mut right_row = vec![0.0; endpoint_row_len];
    let mut source_row = vec![false; tokens];
    let mut selection = Selection {
        k,
        n: candidate_count,
        indices: Vec::with_capacity(output_len),
        valid: Vec::with_capacity(output_len),
        scores: Vec::with_capacity(output_len),
        weights: Vec::with_capacity(output_len),
    };
    for target_row in 0..targets {
        fill_pair_source_row(valid.data(), tokens, causal, target_row, &mut source_row);
        fill_endpoint_score_row(
            query_data,
            left_data,
            target_row,
            tokens,
            slots,
            width,
            &source_row,
            &mut left_row,
        );
        fill_endpoint_score_row(
            query_data,
            right_data,
            target_row,
            tokens,
            slots,
            width,
            &source_row,
            &mut right_row,
        );
        let row_selection = select_pair_sums_from_sources(
            &left_row,
            &right_row,
            &source_row,
            1,
            slots,
            tokens,
            cap,
        )?;
        selection.indices.extend(row_selection.indices);
        selection.valid.extend(row_selection.valid);
        selection.scores.extend(row_selection.scores);
        selection.weights.extend(row_selection.weights);
    }
    Ok(selection)
}

fn validate_endpoint_role(
    role: &str,
    query: &[f64],
    address: &[f64],
    valid: &[bool],
    valid_counts: &[usize],
    batch: usize,
    tokens: usize,
    slots: usize,
    width: usize,
    causal: bool,
) -> Result<()> {
    let products_label = format!("{role} proposal products");
    let scores_label = format!("{role} proposal endpoint scores");
    for_each_edge(
        batch,
        tokens,
        valid,
        valid_counts,
        causal,
        |target, _source| {
            let start = target * slots * width;
            if !query[start..start + slots * width]
                .iter()
                .all(|value| value.is_finite())
            {
                return Err(Error::NonFinite(products_label.clone()));
            }
            Ok(())
        },
    )?;
    for_each_edge(
        batch,
        tokens,
        valid,
        valid_counts,
        causal,
        |_target, source| {
            let start = source * width;
            if !address[start..start + width]
                .iter()
                .all(|value| value.is_finite())
            {
                return Err(Error::NonFinite(products_label.clone()));
            }
            Ok(())
        },
    )?;

    let mut non_finite_sum = false;
    for_each_edge(
        batch,
        tokens,
        valid,
        valid_counts,
        causal,
        |target, source| {
            let query_start = target * slots * width;
            let address_start = source * width;
            for slot in 0..slots {
                let mut sum = 0.0;
                for dimension in 0..width {
                    let product = query[query_start + slot * width + dimension]
                        * address[address_start + dimension];
                    if !product.is_finite() {
                        return Err(Error::NonFinite(products_label.clone()));
                    }
                    sum += product;
                }
                non_finite_sum |= !sum.is_finite();
            }
            Ok(())
        },
    )?;
    if non_finite_sum {
        return Err(Error::NonFinite(scores_label));
    }
    Ok(())
}

fn fill_pair_source_row(
    valid: &[bool],
    tokens: usize,
    causal: bool,
    target_row: usize,
    output: &mut [bool],
) {
    debug_assert_eq!(output.len(), tokens);
    if tokens == 0 {
        return;
    }
    let item = target_row / tokens;
    let target = target_row % tokens;
    for (source, is_source) in output.iter_mut().enumerate() {
        let visible = if causal {
            source < target
        } else {
            source != target
        };
        *is_source = valid[target_row] && valid[item * tokens + source] && visible;
    }
}

fn fill_endpoint_score_row(
    query: &[f64],
    address: &[f64],
    target_row: usize,
    tokens: usize,
    slots: usize,
    width: usize,
    source_mask: &[bool],
    output: &mut [f64],
) {
    debug_assert_eq!(source_mask.len(), tokens);
    debug_assert_eq!(output.len(), slots * tokens);
    output.fill(0.0);
    if source_mask
        .iter()
        .filter(|&&is_source| is_source)
        .take(2)
        .count()
        < 2
    {
        // The legacy endpoint builder leaves targets without two legal sources
        // at +0.0 and never gathers their query or address values.
        return;
    }
    let query_start = target_row * slots * width;
    for (source, &is_source) in source_mask.iter().enumerate() {
        if !is_source {
            continue;
        }
        let address_start = (target_row / tokens * tokens + source) * width;
        for slot in 0..slots {
            let mut sum = 0.0;
            for dimension in 0..width {
                sum += query[query_start + slot * width + dimension]
                    * address[address_start + dimension];
            }
            output[slot * tokens + source] += sum;
        }
    }
}

/// Compute one proposal endpoint score grid with shape `[B, T, S, T]`.
///
/// A target is included only when it has at least two legal sources. Sources
/// are visited in ascending order; causal mode permits `source < target`, and
/// noncausal mode permits every source except the target itself.
pub(crate) fn endpoint_scores(
    tape: &mut Tape,
    role: &str,
    check: &Check,
    query: NodeId,
    address: NodeId,
    valid: &Mask,
    causal: bool,
) -> Result<NodeId> {
    let query_shape = tape.node_shape(query).to_vec();
    if query_shape.len() != 4 {
        return Err(Error::Shape(format!(
            "{role} endpoint query must have shape [B, T, S, W], got {query_shape:?}"
        )));
    }
    let (batch, tokens, slots, width) = (
        query_shape[0],
        query_shape[1],
        query_shape[2],
        query_shape[3],
    );
    let address_shape = tape.node_shape(address);
    if address_shape != [batch, tokens, width] {
        return Err(Error::Shape(format!(
            "{role} endpoint address must have shape [{batch}, {tokens}, {width}], got {address_shape:?}"
        )));
    }
    if valid.shape() != [batch, tokens] {
        return Err(Error::Shape(format!(
            "{role} endpoint validity mask must have shape [{batch}, {tokens}], got {:?}",
            valid.shape()
        )));
    }

    // Match the edge builder's checked pair-grid extent even when `slots` or
    // `width` is zero and the output itself would otherwise have zero length.
    let _input_rows = numel(&[batch, tokens])?;
    let _pair_rows = numel(&[batch, tokens, tokens])?;
    let output_shape = vec![batch, tokens, slots, tokens];
    let output_len = numel(&output_shape)?;
    let mask_len = numel(&[batch, tokens])?;
    if valid.data().len() != mask_len {
        return Err(Error::Shape(
            "endpoint validity mask storage does not match its shape".to_owned(),
        ));
    }

    let products_label = format!("{role} proposal products");
    let scores_label = format!("{role} proposal endpoint scores");
    let query_data = tape.node_value(query).data();
    let address_data = tape.node_value(address).data();
    let mut valid_counts = vec![0usize; batch];
    if !causal {
        for (item, row) in valid.data().chunks_exact(tokens.max(1)).enumerate() {
            valid_counts[item] = row.iter().filter(|&&is_valid| is_valid).count();
        }
    }

    // The old graph checks both gathered operands before checking any
    // products. Keep that check point and label while avoiding the gathers.
    for_each_edge(
        batch,
        tokens,
        valid.data(),
        &valid_counts,
        causal,
        |target, _source| {
            let query_start = target * slots * width;
            let query_end = query_start + slots * width;
            if !query_data[query_start..query_end]
                .iter()
                .all(|value| value.is_finite())
            {
                return Err(Error::NonFinite(products_label.clone()));
            }
            Ok(())
        },
    )?;
    for_each_edge(
        batch,
        tokens,
        valid.data(),
        &valid_counts,
        causal,
        |_target, source| {
            let address_start = source * width;
            let address_end = address_start + width;
            if !address_data[address_start..address_end]
                .iter()
                .all(|value| value.is_finite())
            {
                return Err(Error::NonFinite(products_label.clone()));
            }
            Ok(())
        },
    )?;

    let mut value = vec![0.0; output_len];
    let mut non_finite_sum = false;
    // `broadcast_mul(..., Check::Full)` checks every product before the next
    // reduction is checked. This pass accumulates scalar dots immediately to
    // avoid retaining `[edges, slots, width]`; non-finite sums are deferred so
    // a later non-finite product still wins with the dense graph's error label.
    for_each_edge(
        batch,
        tokens,
        valid.data(),
        &valid_counts,
        causal,
        |target, source| {
            let query_start = target * slots * width;
            let address_start = source * width;
            for slot in 0..slots {
                let mut sum = 0.0;
                for dimension in 0..width {
                    let product = query_data[query_start + slot * width + dimension]
                        * address_data[address_start + dimension];
                    if !product.is_finite() {
                        return Err(Error::NonFinite(products_label.clone()));
                    }
                    sum += product;
                }
                if !sum.is_finite() {
                    non_finite_sum = true;
                }

                let output_index = (target * slots + slot) * tokens + source % tokens;
                // The reference scatter starts from +0.0, which also canonicalizes
                // a negative-zero dot product to positive zero.
                value[output_index] += sum;
            }
            Ok(())
        },
    )?;
    if non_finite_sum || !value.iter().all(|value| value.is_finite()) {
        return Err(Error::NonFinite(scores_label));
    }

    tape.push(
        &scores_label,
        check,
        output_shape,
        value,
        Vjp::EndpointScores {
            query,
            address,
            valid: valid.data().to_vec(),
            causal,
        },
    )
}

/// Visit the exact ascending edge sequence used by the compact core path.
/// `target` and `source` are flattened `[B*T]` row indices.
fn for_each_edge(
    batch: usize,
    tokens: usize,
    valid: &[bool],
    valid_counts: &[usize],
    causal: bool,
    mut visit: impl FnMut(usize, usize) -> Result<()>,
) -> Result<()> {
    for item in 0..batch {
        let row_start = item * tokens;
        let mut valid_before = 0usize;
        for target in 0..tokens {
            let target_valid = valid[row_start + target];
            let has_pairs = target_valid
                && if causal {
                    valid_before >= 2
                } else {
                    valid_counts[item] >= 3
                };
            if has_pairs {
                let target_row = row_start + target;
                for source in 0..tokens {
                    let visible = if causal {
                        source < target
                    } else {
                        source != target
                    };
                    if visible && valid[row_start + source] {
                        visit(target_row, row_start + source)?;
                    }
                }
            }
            if target_valid {
                valid_before += 1;
            }
        }
    }
    Ok(())
}

/// VJP for [`endpoint_scores`].
///
/// Query gradients accumulate in edge order (then slot/dimension order), as
/// `gather_rows` does after the broadcast multiply. Address gradients first
/// reduce slots for each edge/dimension, then scatter those edge contributions
/// in edge order, matching `sum_to_shape` followed by `gather_rows`.
pub(crate) fn vjp_endpoint_scores(
    tape: &Tape,
    delta: &[f64],
    query: NodeId,
    address: NodeId,
    valid: &[bool],
    causal: bool,
    grads: &mut [Option<Vec<f64>>],
) -> Result<()> {
    let query_shape = tape.node_shape(query);
    if query_shape.len() != 4 {
        return Err(Error::Shape(
            "endpoint-score query shape changed".to_owned(),
        ));
    }
    let (batch, tokens, slots, width) = (
        query_shape[0],
        query_shape[1],
        query_shape[2],
        query_shape[3],
    );
    let address_shape = tape.node_shape(address);
    if address_shape != [batch, tokens, width]
        || valid.len() != numel(&[batch, tokens])?
        || delta.len() != numel(&[batch, tokens, slots, tokens])?
    {
        return Err(Error::Shape(
            "endpoint-score backward extent mismatch".to_owned(),
        ));
    }

    let query_data = tape.node_value(query).data();
    let address_data = tape.node_value(address).data();
    let mut valid_counts = vec![0usize; batch];
    if !causal {
        for (item, row) in valid.chunks_exact(tokens.max(1)).enumerate() {
            valid_counts[item] = row.iter().filter(|&&is_valid| is_valid).count();
        }
    }
    let mut query_gradient = vec![0.0; query_data.len()];
    let mut address_gradient = vec![0.0; address_data.len()];

    for_each_edge(
        batch,
        tokens,
        valid,
        &valid_counts,
        causal,
        |target, source| {
            let query_start = target * slots * width;
            let address_start = source * width;
            let source_token = source % tokens;
            for slot in 0..slots {
                let output_start = (target * slots + slot) * tokens + source_token;
                let score_delta = delta[output_start];
                let query_slot_start = query_start + slot * width;
                for dimension in 0..width {
                    let query_index = query_slot_start + dimension;
                    let address_index = address_start + dimension;

                    // broadcast_mul's query-side VJP multiplies first; its
                    // identity sum_to_shape then starts at +0 before gather VJP.
                    let query_contribution = 0.0 + score_delta * address_data[address_index];
                    query_gradient[query_index] += query_contribution;
                }
            }

            for dimension in 0..width {
                let mut edge_contribution = 0.0;
                for slot in 0..slots {
                    let output_index = (target * slots + slot) * tokens + source_token;
                    let query_index = query_start + slot * width + dimension;
                    // This is the address-side broadcast reduction: slot order is
                    // retained before the edge is scattered to its source row.
                    edge_contribution += delta[output_index] * query_data[query_index];
                }
                let address_index = address_start + dimension;
                address_gradient[address_index] += edge_contribution;
            }
            Ok(())
        },
    )?;

    accumulate(grads, query, &query_gradient);
    accumulate(grads, address, &address_gradient);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{endpoint_scores, for_each_edge, select_endpoint_pair_sums};
    use crate::error::Error;
    use crate::select::{Selection, select_pair_sums_from_sources};
    use crate::tape::ops_elementwise::{broadcast_mul, scale};
    use crate::tape::ops_index::{gather_rows, permute, reshape, scatter_add_rows, sum_axis};
    use crate::tape::test_util::check_grad;
    use crate::tape::{Check, Tape};
    use crate::tensor::Mask;

    fn mask(batch: usize, tokens: usize, values: &[bool]) -> Mask {
        Mask::new(vec![batch, tokens], values.to_vec()).unwrap()
    }

    /// Rebuild the pre-fusion tape graph so exact forward values and gradients
    /// can be checked against the historical sequence of operations.
    fn dense_reference(
        tape: &mut Tape,
        role: &str,
        query: crate::tape::NodeId,
        address: crate::tape::NodeId,
        valid: &Mask,
        causal: bool,
    ) -> crate::tape::NodeId {
        let [batch, tokens, slots, width]: [usize; 4] =
            tape.shape(query).unwrap().try_into().unwrap();
        let mut targets = Vec::<u32>::new();
        let mut sources = Vec::<u32>::new();
        let mut flat = Vec::<u32>::new();
        for item in 0..batch {
            for target in 0..tokens {
                if !valid.data()[item * tokens + target] {
                    continue;
                }
                let legal: Vec<usize> = (0..tokens)
                    .filter(|&source| {
                        let visible = if causal {
                            source < target
                        } else {
                            source != target
                        };
                        visible && valid.data()[item * tokens + source]
                    })
                    .collect();
                if legal.len() < 2 {
                    continue;
                }
                for source in legal {
                    let target_row = item * tokens + target;
                    targets.push(target_row as u32);
                    sources.push((item * tokens + source) as u32);
                    flat.push((target_row * tokens + source) as u32);
                }
            }
        }

        let products_label = format!("{role} proposal products");
        let scores_label = format!("{role} proposal endpoint scores");
        let query_flat = reshape(
            tape,
            &products_label,
            &Check::Full,
            query,
            vec![batch * tokens, slots, width],
        )
        .unwrap();
        let address_flat = reshape(
            tape,
            &products_label,
            &Check::Full,
            address,
            vec![batch * tokens, width],
        )
        .unwrap();
        let query_edges =
            gather_rows(tape, &products_label, &Check::Full, query_flat, &targets).unwrap();
        let address_edges =
            gather_rows(tape, &products_label, &Check::Full, address_flat, &sources).unwrap();
        let address_edges = reshape(
            tape,
            &products_label,
            &Check::Full,
            address_edges,
            vec![targets.len(), 1, width],
        )
        .unwrap();
        let products = broadcast_mul(
            tape,
            &products_label,
            &Check::Full,
            query_edges,
            address_edges,
        )
        .unwrap();
        let summed = sum_axis(tape, &scores_label, &Check::Full, products, -1).unwrap();
        let rows = scatter_add_rows(
            tape,
            &scores_label,
            &Check::Full,
            summed,
            &flat,
            batch * tokens * tokens,
        )
        .unwrap();
        let grid = reshape(
            tape,
            &scores_label,
            &Check::Full,
            rows,
            vec![batch, tokens, tokens, slots],
        )
        .unwrap();
        permute(tape, &scores_label, &Check::Full, grid, vec![0, 1, 3, 2]).unwrap()
    }

    fn patterned_values(count: usize, scale: i32) -> Vec<f64> {
        (0..count)
            .map(|index| ((index as i32 * 17 % 31) - 15) as f64 / scale as f64)
            .collect()
    }

    fn bits(values: &[f64]) -> Vec<u64> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    fn reference_selection(
        tape: &mut Tape,
        query: crate::tape::NodeId,
        left_address: crate::tape::NodeId,
        right_address: crate::tape::NodeId,
        valid: &Mask,
        causal: bool,
        cap: usize,
    ) -> crate::error::Result<Selection> {
        let [batch, tokens, slots, width]: [usize; 4] =
            tape.shape(query).unwrap().try_into().unwrap();
        let left = endpoint_scores(
            tape,
            "left",
            &Check::Full,
            query,
            left_address,
            valid,
            causal,
        )?;
        let right = endpoint_scores(
            tape,
            "right",
            &Check::Full,
            query,
            right_address,
            valid,
            causal,
        )?;
        let left = reshape(
            tape,
            "left endpoint rows",
            &Check::Full,
            left,
            vec![batch * tokens * slots, tokens],
        )?;
        let right = reshape(
            tape,
            "right endpoint rows",
            &Check::Full,
            right,
            vec![batch * tokens * slots, tokens],
        )?;
        let _ = width;
        let mut source_mask = vec![false; batch * tokens * tokens];
        for item in 0..batch {
            for target in 0..tokens {
                for source in 0..tokens {
                    let visible = if causal {
                        source < target
                    } else {
                        source != target
                    };
                    source_mask[(item * tokens + target) * tokens + source] = valid.data()
                        [item * tokens + target]
                        && valid.data()[item * tokens + source]
                        && visible;
                }
            }
        }
        select_pair_sums_from_sources(
            tape.value(left).unwrap().data(),
            tape.value(right).unwrap().data(),
            &source_mask,
            batch * tokens,
            slots,
            tokens,
            cap,
        )
    }

    fn assert_same_selection(actual: &Selection, expected: &Selection) {
        assert_eq!(actual.k, expected.k);
        assert_eq!(actual.n, expected.n);
        assert_eq!(actual.indices, expected.indices);
        assert_eq!(actual.valid, expected.valid);
        assert_eq!(bits(&actual.scores), bits(&expected.scores));
        assert_eq!(bits(&actual.weights), bits(&expected.weights));
    }

    fn compare_endpoint_selection(valid: &Mask, causal: bool, cap: usize) {
        let (batch, tokens, slots, width) = (valid.shape()[0], valid.shape()[1], 3, 4);
        let query_values = patterned_values(batch * tokens * slots * width, 13);
        let left_values = patterned_values(batch * tokens * width, 11);
        let right_values = patterned_values(batch * tokens * width, 7);
        let mut reference = Tape::new();
        let q_reference = reference
            .leaf(
                "query",
                &Check::None,
                vec![batch, tokens, slots, width],
                query_values.clone(),
            )
            .unwrap();
        let left_reference = reference
            .leaf(
                "left",
                &Check::None,
                vec![batch, tokens, width],
                left_values.clone(),
            )
            .unwrap();
        let right_reference = reference
            .leaf(
                "right",
                &Check::None,
                vec![batch, tokens, width],
                right_values.clone(),
            )
            .unwrap();
        let expected = reference_selection(
            &mut reference,
            q_reference,
            left_reference,
            right_reference,
            valid,
            causal,
            cap,
        )
        .unwrap();

        let mut actual_tape = Tape::new();
        let q_actual = actual_tape
            .leaf(
                "query",
                &Check::None,
                vec![batch, tokens, slots, width],
                query_values,
            )
            .unwrap();
        let left_actual = actual_tape
            .leaf(
                "left",
                &Check::None,
                vec![batch, tokens, width],
                left_values,
            )
            .unwrap();
        let right_actual = actual_tape
            .leaf(
                "right",
                &Check::None,
                vec![batch, tokens, width],
                right_values,
            )
            .unwrap();
        let actual = select_endpoint_pair_sums(
            &actual_tape,
            q_actual,
            left_actual,
            right_actual,
            valid,
            causal,
            cap,
        )
        .unwrap();
        assert_same_selection(&actual, &expected);
    }

    fn compare_selection_error(
        query_values: Vec<f64>,
        left_values: Vec<f64>,
        right_values: Vec<f64>,
        shape: [usize; 4],
        valid: &Mask,
        causal: bool,
        cap: usize,
        expected_error: Error,
    ) {
        let [batch, tokens, _slots, width] = shape;
        let mut reference = Tape::new();
        let q_reference = reference
            .leaf("query", &Check::None, shape.to_vec(), query_values.clone())
            .unwrap();
        let left_reference = reference
            .leaf(
                "left",
                &Check::None,
                vec![batch, tokens, width],
                left_values.clone(),
            )
            .unwrap();
        let right_reference = reference
            .leaf(
                "right",
                &Check::None,
                vec![batch, tokens, width],
                right_values.clone(),
            )
            .unwrap();
        let reference_result = reference_selection(
            &mut reference,
            q_reference,
            left_reference,
            right_reference,
            valid,
            causal,
            cap,
        );

        let mut actual_tape = Tape::new();
        let q_actual = actual_tape
            .leaf("query", &Check::None, shape.to_vec(), query_values)
            .unwrap();
        let left_actual = actual_tape
            .leaf(
                "left",
                &Check::None,
                vec![batch, tokens, width],
                left_values,
            )
            .unwrap();
        let right_actual = actual_tape
            .leaf(
                "right",
                &Check::None,
                vec![batch, tokens, width],
                right_values,
            )
            .unwrap();
        let actual_result = select_endpoint_pair_sums(
            &actual_tape,
            q_actual,
            left_actual,
            right_actual,
            valid,
            causal,
            cap,
        );

        assert_eq!(reference_result.unwrap_err(), expected_error);
        assert_eq!(actual_result.unwrap_err(), expected_error);
    }

    #[test]
    fn target_streaming_selection_matches_full_endpoint_grids_bitwise() {
        let valid = mask(
            2,
            5,
            &[true, true, false, true, true, true, false, true, true, true],
        );
        for causal in [false, true] {
            for cap in [0, 1, 4, 25, 40] {
                compare_endpoint_selection(&valid, causal, cap);
            }
        }
        compare_endpoint_selection(&mask(1, 4, &[true, false, true, true]), true, 5);
        compare_endpoint_selection(&mask(1, 4, &[true, false, true, true]), false, 5);
        compare_endpoint_selection(&mask(1, 4, &[true, true, false, false]), true, 5);
        compare_endpoint_selection(&mask(1, 4, &[true, false, false, false]), false, 5);
    }

    #[test]
    fn target_streaming_selection_preserves_full_check_error_order() {
        let valid = mask(1, 4, &[true, true, true, true]);
        let mut query = vec![0.0; 4];
        query[2] = 1e308;
        query[3] = 1e308;
        let mut left = vec![0.0; 4];
        let mut right = vec![0.0; 4];
        left[0] = 1.0;
        left[1] = 1.0;
        right[0] = 1.0;
        right[1] = 1.0;
        left[2] = 2.0;
        compare_selection_error(
            query,
            left,
            right,
            [1, 4, 1, 1],
            &valid,
            true,
            3,
            Error::NonFinite("left proposal products".to_owned()),
        );

        let query = vec![0.0, 0.0, 1e308, 1e308];
        let left = vec![1.0, 1.0, 1.0, 1.0];
        let right = vec![1.0, 1.0, 2.0, 1.0];
        compare_selection_error(
            query,
            left,
            right,
            [1, 4, 1, 1],
            &valid,
            true,
            3,
            Error::NonFinite("right proposal products".to_owned()),
        );

        let query = vec![1.0, 1.0, 1.0, 1e308];
        let left = vec![1.0, 1.0, 1.0, 2.0];
        let right = vec![1.0; 4];
        compare_selection_error(
            query,
            left,
            right,
            [1, 4, 1, 1],
            &valid,
            true,
            3,
            Error::NonFinite("ordered pair edge scores".to_owned()),
        );

        let mut query = vec![1.0; 8];
        query[2 * 2] = 1e308;
        query[2 * 2 + 1] = 1e308;
        let mut left = vec![1.0; 8];
        left[0] = 1.0;
        left[1] = 1.0;
        left[2] = 2.0;
        left[3] = 0.0;
        let right = vec![1.0; 8];
        compare_selection_error(
            query,
            left,
            right,
            [1, 4, 1, 2],
            &valid,
            true,
            3,
            Error::NonFinite("left proposal products".to_owned()),
        );
    }

    #[test]
    fn target_streaming_selection_preserves_row_local_softmax_error_order() {
        let valid = mask(1, 4, &[true, true, true, true]);
        // Target 2 selects both finite scores (+1e308 and -1e308). The masked
        // softmax shift for the lower score overflows before target 3 reaches
        // its later pair-add overflow. Streaming must retain that row-local
        // error order instead of globally prechecking all later pair sums.
        compare_selection_error(
            vec![0.0, 0.0, 1.0, 1.0],
            vec![1e308, -1e308, 0.0, 0.0],
            vec![0.0, 0.0, 0.8e308, 0.0],
            [1, 4, 1, 1],
            &valid,
            true,
            2,
            Error::NonFinite("valid softmax shifts".to_owned()),
        );
    }

    #[test]
    fn target_with_one_legal_source_does_not_read_nonfinite_endpoint_inputs() {
        let valid = mask(1, 2, &[true, true]);
        let query_values = vec![1.0, f64::NAN];
        let left_values = vec![f64::NAN, 1.0];
        let right_values = vec![1.0, f64::INFINITY];
        let mut reference = Tape::new();
        let q_reference = reference
            .leaf(
                "query",
                &Check::None,
                vec![1, 2, 1, 1],
                query_values.clone(),
            )
            .unwrap();
        let left_reference = reference
            .leaf("left", &Check::None, vec![1, 2, 1], left_values.clone())
            .unwrap();
        let right_reference = reference
            .leaf("right", &Check::None, vec![1, 2, 1], right_values.clone())
            .unwrap();
        let expected = reference_selection(
            &mut reference,
            q_reference,
            left_reference,
            right_reference,
            &valid,
            true,
            2,
        )
        .unwrap();

        let mut actual_tape = Tape::new();
        let query = actual_tape
            .leaf("query", &Check::None, vec![1, 2, 1, 1], query_values)
            .unwrap();
        let left = actual_tape
            .leaf("left", &Check::None, vec![1, 2, 1], left_values)
            .unwrap();
        let right = actual_tape
            .leaf("right", &Check::None, vec![1, 2, 1], right_values)
            .unwrap();
        let actual =
            select_endpoint_pair_sums(&actual_tape, query, left, right, &valid, true, 2).unwrap();
        assert_same_selection(&actual, &expected);
    }

    fn compare_dense(valid: &Mask, causal: bool) {
        let (batch, tokens, slots, width) = (valid.shape()[0], valid.shape()[1], 3, 4);
        let query_values = patterned_values(batch * tokens * slots * width, 13);
        let address_values = patterned_values(batch * tokens * width, 11);
        let mut dense = Tape::new();
        let q_dense = dense
            .leaf(
                "query",
                &Check::Full,
                vec![batch, tokens, slots, width],
                query_values.clone(),
            )
            .unwrap();
        let a_dense = dense
            .leaf(
                "address",
                &Check::Full,
                vec![batch, tokens, width],
                address_values.clone(),
            )
            .unwrap();
        let dense_out = dense_reference(&mut dense, "left", q_dense, a_dense, valid, causal);

        let mut fused = Tape::new();
        let q_fused = fused
            .leaf(
                "query",
                &Check::Full,
                vec![batch, tokens, slots, width],
                query_values,
            )
            .unwrap();
        let a_fused = fused
            .leaf(
                "address",
                &Check::Full,
                vec![batch, tokens, width],
                address_values,
            )
            .unwrap();
        let fused_out = endpoint_scores(
            &mut fused,
            "left",
            &Check::Full,
            q_fused,
            a_fused,
            valid,
            causal,
        )
        .unwrap();
        let dense_aux = scale(&mut dense, "query auxiliary", &Check::Full, q_dense, 0.375).unwrap();
        let fused_aux = scale(&mut fused, "query auxiliary", &Check::Full, q_fused, 0.375).unwrap();

        assert_eq!(fused.shape(fused_out), dense.shape(dense_out));
        assert_eq!(
            bits(fused.value(fused_out).unwrap().data()),
            bits(dense.value(dense_out).unwrap().data())
        );
        let seed: Vec<f64> = patterned_values(fused.value(fused_out).unwrap().numel(), 7);
        let aux_seed: Vec<f64> = patterned_values(batch * tokens * slots * width, 9);
        let dense_grads = dense
            .backward(&[(dense_out, seed.clone()), (dense_aux, aux_seed.clone())])
            .unwrap();
        let fused_grads = fused
            .backward(&[(fused_out, seed), (fused_aux, aux_seed)])
            .unwrap();
        assert_eq!(
            fused_grads[q_fused.index()].as_deref().map(bits),
            dense_grads[q_dense.index()].as_deref().map(bits)
        );
        assert_eq!(
            fused_grads[a_fused.index()].as_deref().map(bits),
            dense_grads[a_dense.index()].as_deref().map(bits)
        );
    }

    #[test]
    fn fused_scores_and_vjp_match_the_dense_edge_graph_exactly() {
        compare_dense(
            &mask(
                2,
                5,
                &[true, true, false, true, true, true, false, true, true, true],
            ),
            true,
        );
        compare_dense(
            &mask(
                2,
                5,
                &[true, true, false, true, true, true, false, true, true, true],
            ),
            false,
        );
        compare_dense(&mask(1, 4, &[true, false, true, true]), true);
        compare_dense(&mask(1, 4, &[true, false, true, true]), false);
        compare_dense(&mask(1, 4, &[true, true, false, false]), true);
        compare_dense(&mask(1, 4, &[true, false, false, false]), false);
    }

    #[test]
    fn fused_vjp_matches_finite_differences_for_both_visibility_modes() {
        let inputs = [
            (vec![1, 4, 2, 3], patterned_values(1 * 4 * 2 * 3, 17)),
            (vec![1, 4, 3], patterned_values(1 * 4 * 3, 13)),
        ];
        let valid = mask(1, 4, &[true, false, true, true]);
        for causal in [false, true] {
            let error = check_grad(&inputs, |tape, ids| {
                endpoint_scores(tape, "right", &Check::Full, ids[0], ids[1], &valid, causal)
                    .unwrap()
            });
            assert!(
                error <= 1e-8,
                "causal={causal}, finite-difference error={error}"
            );
        }
    }

    #[test]
    fn empty_pair_targets_stay_positive_zero_and_ignore_unselected_nonfinite_inputs() {
        let valid = mask(1, 3, &[true, false, true]);
        let mut tape = Tape::new();
        let query = tape
            .leaf("query", &Check::None, vec![1, 3, 2, 2], vec![f64::NAN; 12])
            .unwrap();
        let address = tape
            .leaf("address", &Check::None, vec![1, 3, 2], vec![0.0; 6])
            .unwrap();
        let output = endpoint_scores(
            &mut tape,
            "left",
            &Check::Full,
            query,
            address,
            &valid,
            true,
        )
        .unwrap();
        let data = tape.value(output).unwrap().data();
        assert!(data.iter().all(|value| value.to_bits() == 0.0f64.to_bits()));
    }

    #[test]
    fn selected_nonfinite_values_fail_at_dense_check_points() {
        let valid = mask(1, 3, &[true, true, true]);
        let mut tape = Tape::new();
        let query = tape
            .leaf(
                "query",
                &Check::None,
                vec![1, 3, 1, 2],
                vec![1.0, 1.0, 1.0, 1.0, f64::NAN, 0.0],
            )
            .unwrap();
        let address = tape
            .leaf("address", &Check::None, vec![1, 3, 2], vec![1.0; 6])
            .unwrap();
        let error = endpoint_scores(
            &mut tape,
            "left",
            &Check::Full,
            query,
            address,
            &valid,
            true,
        )
        .unwrap_err();
        assert_eq!(error, Error::NonFinite("left proposal products".to_owned()));

        let mut tape = Tape::new();
        let query = tape
            .leaf(
                "query",
                &Check::None,
                vec![1, 3, 1, 2],
                vec![1.0, 1.0, 1.0, 1.0, 1e308, 1e308],
            )
            .unwrap();
        let address = tape
            .leaf(
                "address",
                &Check::None,
                vec![1, 3, 2],
                vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            )
            .unwrap();
        let error = endpoint_scores(
            &mut tape,
            "right",
            &Check::Full,
            query,
            address,
            &valid,
            true,
        )
        .unwrap_err();
        assert_eq!(
            error,
            Error::NonFinite("right proposal endpoint scores".to_owned())
        );

        let mut tape = Tape::new();
        let query = tape
            .leaf(
                "query",
                &Check::None,
                vec![1, 3, 1, 2],
                vec![1.0, 1.0, 1.0, 1.0, 1e308, 1e308],
            )
            .unwrap();
        let address = tape
            .leaf(
                "address",
                &Check::None,
                vec![1, 3, 2],
                vec![1.0, 1.0, 2.0, 2.0, 1.0, 1.0],
            )
            .unwrap();
        let error = endpoint_scores(
            &mut tape,
            "left",
            &Check::Full,
            query,
            address,
            &valid,
            true,
        )
        .unwrap_err();
        assert_eq!(error, Error::NonFinite("left proposal products".to_owned()));

        let mut tape = Tape::new();
        let query = tape
            .leaf(
                "query",
                &Check::None,
                vec![1, 3, 1, 2],
                vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            )
            .unwrap();
        let address = tape
            .leaf(
                "address",
                &Check::None,
                vec![1, 3, 2],
                vec![f64::NAN, 0.0, 1.0, 1.0, 1.0, 1.0],
            )
            .unwrap();
        let error = endpoint_scores(
            &mut tape,
            "left",
            &Check::Full,
            query,
            address,
            &valid,
            true,
        )
        .unwrap_err();
        assert_eq!(error, Error::NonFinite("left proposal products".to_owned()));
    }

    #[test]
    fn edge_enumerator_omits_targets_with_fewer_than_two_sources() {
        let valid = [true, true, false, true];
        let mut causal = Vec::new();
        for_each_edge(1, 4, &valid, &[0], true, |target, source| {
            causal.push((target, source));
            Ok(())
        })
        .unwrap();
        assert_eq!(causal, vec![(3, 0), (3, 1)]);

        let mut noncausal = Vec::new();
        for_each_edge(1, 4, &valid, &[3], false, |target, source| {
            noncausal.push((target, source));
            Ok(())
        })
        .unwrap();
        assert_eq!(
            noncausal,
            vec![(0, 1), (0, 3), (1, 0), (1, 3), (3, 0), (3, 1)]
        );
    }
}
