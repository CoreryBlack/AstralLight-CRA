//! Matrix multiplication and the masked ordered-pair outer sum.

use super::{Check, NodeId, Tape, Vjp, accumulate};
use crate::error::{Error, Result};
use crate::tensor;
use crate::tensor::{Mask, numel};

/// Use one checked BLAS call per matrix when there is enough work to
/// amortize dispatch. The host reference keeps its scalar order by default.
#[cfg(all(feature = "accelerate", target_os = "macos"))]
fn accelerated_batched(
    a: &[f64],
    b: &[f64],
    a_op: cra_accelerate::Op,
    b_op: cra_accelerate::Op,
    [batch, m, k, n]: [usize; 4],
) -> Option<Vec<f64>> {
    let ab = m.checked_mul(k)?;
    let bb = k.checked_mul(n)?;
    let count = batch.checked_mul(m)?.checked_mul(n)?;
    if count == 0
        || ab.checked_mul(n)? < 4096
        || a.len() != batch.checked_mul(ab)?
        || b.len() != batch.checked_mul(bb)?
    {
        return None;
    }
    let mut y = Vec::with_capacity(count);
    for (x, w) in a.chunks_exact(ab).zip(b.chunks_exact(bb)) {
        y.extend(cra_accelerate::product(x, a_op, w, b_op, m, n, k)?);
    }
    Some(y)
}

/// Batched matrix multiplication with exactly equal batch dimensions.
///
/// `a` is `[..., M, K]`, `b` is `[..., K, N]`, output is `[..., M, N]`.
/// Batch dimensions are never broadcast.
pub(crate) fn matmul(
    tape: &mut Tape,
    label: &str,
    check: &Check,
    a: NodeId,
    b: NodeId,
) -> Result<NodeId> {
    let a_shape = tape.node_shape(a).to_vec();
    let b_shape = tape.node_shape(b).to_vec();
    if a_shape.len() < 2 || b_shape.len() < 2 {
        return Err(Error::Shape(format!(
            "{label} matmul expects rank >= 2 operands, got {a_shape:?} and {b_shape:?}"
        )));
    }
    if a_shape.len() != b_shape.len() {
        return Err(Error::Shape(format!(
            "{label} matmul batch ranks must match exactly, got {a_shape:?} and {b_shape:?}"
        )));
    }
    let rank = a_shape.len();
    let (m, k) = (a_shape[rank - 2], a_shape[rank - 1]);
    let (k_right, n) = (b_shape[rank - 2], b_shape[rank - 1]);
    if k != k_right {
        return Err(Error::Shape(format!(
            "{label} matmul inner dimensions differ: {k} vs {k_right}"
        )));
    }
    if a_shape[..rank - 2] != b_shape[..rank - 2] {
        return Err(Error::Shape(format!(
            "{label} matmul batch dimensions must be identical, got {a_shape:?} and {b_shape:?}"
        )));
    }
    let batch = tensor::numel(&a_shape[..rank - 2])?;
    let mut out_shape = a_shape.clone();
    out_shape[rank - 1] = n;
    // Inputs can have zero elements even when their output shape overflows
    // (for example [1, usize::MAX, 0] @ [1, 0, 2]). Check before allocating.
    let output_len = tensor::numel(&out_shape)?;

    let value = {
        let a_data = tape.node_value(a).data();
        let b_data = tape.node_value(b).data();
        let host = || {
            #[cfg(all(feature = "accelerate", target_os = "macos"))]
            if tape.accelerate {
                use cra_accelerate::Op::Plain;
                if let Some(y) = accelerated_batched(a_data, b_data, Plain, Plain, [batch, m, k, n])
                {
                    return y;
                }
            }
            let mut value = vec![0.0f64; output_len];
            for item in 0..batch {
                let a_base = item * m * k;
                let b_base = item * k * n;
                let out_base = item * m * n;
                for row in 0..m {
                    for column in 0..n {
                        let mut sum = 0.0f64;
                        for inner in 0..k {
                            sum += a_data[a_base + row * k + inner]
                                * b_data[b_base + inner * n + column];
                        }
                        value[out_base + row * n + column] = sum;
                    }
                }
            }
            value
        };
        #[cfg(all(feature = "cuda", unix))]
        {
            if let Some(cuda) = tape
                .cuda
                .as_ref()
                .filter(|_| batch > 0 && m > 0 && k > 0 && n > 0)
            {
                cuda.matmul(a_data, b_data, batch, m, k, n)
                    .map_err(|error| Error::Value(format!("CUDA {label}: {error}")))?
            } else {
                host()
            }
        }
        #[cfg(not(all(feature = "cuda", unix)))]
        {
            host()
        }
    };

    tape.push(label, check, out_shape, value, Vjp::MatMul { a, b })
}

/// Compute the target-conditioned position softmax and content read without
/// retaining `[B,T,S,T]` score and weight tensors. Every query row uses the
/// same scalar dot, softmax, and source reduction order as the unfused tape.
pub(crate) fn position_attention(
    tape: &mut Tape,
    label: &str,
    check: &Check,
    query: NodeId,
    address: NodeId,
    content: NodeId,
    valid: &Mask,
    causal: bool,
) -> Result<NodeId> {
    let query_shape = tape.node_shape(query).to_vec();
    let address_shape = tape.node_shape(address).to_vec();
    let content_shape = tape.node_shape(content).to_vec();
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
    let expected_endpoint = vec![batch, tokens, width];
    if address_shape != expected_endpoint || content_shape != expected_endpoint {
        return Err(Error::Shape(format!(
            "{label} endpoints must have shape {expected_endpoint:?}, got {address_shape:?} and {content_shape:?}"
        )));
    }
    if valid.shape() != [batch, tokens] {
        return Err(Error::Shape(format!(
            "{label} validity mask must have shape [{batch}, {tokens}], got {:?}",
            valid.shape()
        )));
    }
    let output_len = numel(&query_shape)?;
    let query_data = tape.node_value(query).data();
    let address_data = tape.node_value(address).data();
    let content_data = tape.node_value(content).data();
    let scale = crate::math::inv_sqrt(width);
    let mut value = vec![0.0; output_len];
    let mut scores = vec![0.0; tokens];
    let mut row_mask = vec![false; tokens];

    for item in 0..batch {
        for target in 0..tokens {
            let target_flat = item * tokens + target;
            for source in 0..tokens {
                let visible = if causal {
                    source < target
                } else {
                    source != target
                };
                row_mask[source] =
                    valid.data()[target_flat] && valid.data()[item * tokens + source] && visible;
            }
            for slot in 0..slots {
                scores.fill(0.0);
                let query_offset = (target_flat * slots + slot) * width;
                for source in 0..tokens {
                    if !row_mask[source] {
                        continue;
                    }
                    let address_offset = (item * tokens + source) * width;
                    let mut dot = 0.0;
                    for dimension in 0..width {
                        let product = query_data[query_offset + dimension]
                            * address_data[address_offset + dimension];
                        if !product.is_finite() {
                            return Err(Error::NonFinite("position score products".to_owned()));
                        }
                        dot += product;
                    }
                    if !dot.is_finite() {
                        return Err(Error::NonFinite("position edge scores".to_owned()));
                    }
                    let score = dot * scale;
                    if !score.is_finite() {
                        return Err(Error::NonFinite("position edge scores".to_owned()));
                    }
                    scores[source] = score;
                }
                let weights = crate::math::masked_softmax_forward(&scores, &row_mask, 1, tokens)?;
                let output_offset = query_offset;
                for dimension in 0..width {
                    let mut sum = 0.0;
                    for source in 0..tokens {
                        let content_offset = (item * tokens + source) * width + dimension;
                        sum += weights[source] * content_data[content_offset];
                    }
                    value[output_offset + dimension] = sum;
                }
            }
        }
    }

    tape.push(
        label,
        check,
        query_shape,
        value,
        Vjp::PositionAttention {
            query,
            address,
            content,
            valid: valid.data().to_vec(),
            causal,
        },
    )
}

/// Reverse pass for [`position_attention`]. The calculation follows the dense
/// graph's reduction order: source scores and read reductions are contiguous,
/// content gradients accumulate by target/slot, and address gradients first
/// reduce over slots for each target/source edge.
pub(crate) fn vjp_position_attention(
    tape: &Tape,
    delta: &[f64],
    query: NodeId,
    address: NodeId,
    content: NodeId,
    valid: &[bool],
    causal: bool,
    grads: &mut [Option<Vec<f64>>],
) -> Result<()> {
    let query_shape = tape.node_shape(query);
    let address_shape = tape.node_shape(address);
    let content_shape = tape.node_shape(content);
    if query_shape.len() != 4 {
        return Err(Error::Shape(
            "position-attention query shape changed".to_owned(),
        ));
    }
    let (batch, tokens, slots, width) = (
        query_shape[0],
        query_shape[1],
        query_shape[2],
        query_shape[3],
    );
    if address_shape != [batch, tokens, width]
        || content_shape != [batch, tokens, width]
        || valid.len()
            != batch
                .checked_mul(tokens)
                .ok_or_else(|| Error::Overflow("position-attention mask size overflows".into()))?
        || delta.len() != numel(query_shape)?
    {
        return Err(Error::Shape(
            "position-attention backward extent mismatch".to_owned(),
        ));
    }
    let query_data = tape.node_value(query).data();
    let address_data = tape.node_value(address).data();
    let content_data = tape.node_value(content).data();
    let scale = crate::math::inv_sqrt(width);
    let mut query_gradient = vec![0.0; numel(query_shape)?];
    let mut address_gradient = vec![0.0; numel(address_shape)?];
    let mut content_gradient = vec![0.0; numel(content_shape)?];
    let mut scores = vec![0.0; tokens];
    let mut row_mask = vec![false; tokens];
    let mut weight_gradient = vec![0.0; tokens];
    let mut score_gradient = vec![0.0; tokens];
    let score_gradient_len = slots
        .checked_mul(tokens)
        .ok_or_else(|| Error::Overflow("position-attention gradient workspace overflows".into()))?;
    let mut target_score_gradients = vec![0.0; score_gradient_len];

    for item in 0..batch {
        for target in 0..tokens {
            let target_flat = item * tokens + target;
            for source in 0..tokens {
                let visible = if causal {
                    source < target
                } else {
                    source != target
                };
                row_mask[source] = valid[target_flat] && valid[item * tokens + source] && visible;
            }
            for slot in 0..slots {
                let query_offset = (target_flat * slots + slot) * width;
                scores.fill(0.0);
                for source in 0..tokens {
                    if !row_mask[source] {
                        continue;
                    }
                    let address_offset = (item * tokens + source) * width;
                    let mut dot = 0.0;
                    for dimension in 0..width {
                        let product = query_data[query_offset + dimension]
                            * address_data[address_offset + dimension];
                        if !product.is_finite() {
                            return Err(Error::NonFinite("position score products".to_owned()));
                        }
                        dot += product;
                    }
                    if !dot.is_finite() {
                        return Err(Error::NonFinite("position edge scores".to_owned()));
                    }
                    let score = dot * scale;
                    if !score.is_finite() {
                        return Err(Error::NonFinite("position edge scores".to_owned()));
                    }
                    scores[source] = score;
                }
                let weights = crate::math::masked_softmax_forward(&scores, &row_mask, 1, tokens)?;
                weight_gradient.fill(0.0);
                // This is the dense matmul VJP order: output coordinate first,
                // then its reduction (source) coordinate.
                for dimension in 0..width {
                    let output_gradient = delta[query_offset + dimension];
                    for source in 0..tokens {
                        let content_offset = (item * tokens + source) * width + dimension;
                        weight_gradient[source] += output_gradient * content_data[content_offset];
                    }
                }
                let mut softmax_dot = 0.0;
                for source in 0..tokens {
                    if row_mask[source] {
                        softmax_dot += weight_gradient[source] * weights[source];
                    }
                }
                score_gradient.fill(0.0);
                for source in 0..tokens {
                    if row_mask[source] {
                        score_gradient[source] =
                            weights[source] * (weight_gradient[source] - softmax_dot);
                    }
                }
                target_score_gradients[slot * tokens..(slot + 1) * tokens]
                    .copy_from_slice(&score_gradient);

                // dQuery scatters edge contributions in ascending source order.
                for source in 0..tokens {
                    if !row_mask[source] {
                        continue;
                    }
                    let address_offset = (item * tokens + source) * width;
                    let score_delta = score_gradient[source] * scale;
                    for dimension in 0..width {
                        query_gradient[query_offset + dimension] +=
                            score_delta * address_data[address_offset + dimension];
                    }
                }

                // dContent follows the dense matmul VJP's target/slot order.
                for dimension in 0..width {
                    let output_gradient = delta[query_offset + dimension];
                    for source in 0..tokens {
                        let content_offset = (item * tokens + source) * width + dimension;
                        content_gradient[content_offset] += weights[source] * output_gradient;
                    }
                }
            }

            // The dense broadcast VJP first sums slots within each target/source
            // edge, then the gather VJP accumulates those edges by source.
            for source in 0..tokens {
                if !row_mask[source] {
                    continue;
                }
                let address_offset = (item * tokens + source) * width;
                for dimension in 0..width {
                    let mut edge_gradient = 0.0;
                    for slot in 0..slots {
                        let query_offset = (target_flat * slots + slot) * width;
                        let score_delta = target_score_gradients[slot * tokens + source] * scale;
                        edge_gradient += score_delta * query_data[query_offset + dimension];
                    }
                    address_gradient[address_offset + dimension] += edge_gradient;
                }
            }
        }
    }

    accumulate(grads, query, &query_gradient);
    accumulate(grads, address, &address_gradient);
    accumulate(grads, content, &content_gradient);
    Ok(())
}

/// Masked ordered-pair sum.
///
/// `left`/`right` are `[B, T, S, T]` and `mask` is `[B, T, S, T, T]`.
/// `out[b, t, s, l, r] = mask ? left[b, t, s, l] + right[b, t, s, r] : 0`.
///
/// Only legal `(l, r)` combinations are added. Because illegal combinations are
/// never evaluated, a finite grid cannot hide an overflow in an illegal pair:
/// the first non-finite legal sum is reported as
/// `non-finite values in ordered pair edge scores` before the full grid is
/// checked under the caller's `pair scores` label.
pub(crate) fn outer_add_masked(
    tape: &mut Tape,
    label: &str,
    check: &Check,
    left: NodeId,
    right: NodeId,
    mask: &[bool],
) -> Result<NodeId> {
    let left_shape = tape.node_shape(left).to_vec();
    let right_shape = tape.node_shape(right).to_vec();
    if left_shape.len() != 4 || right_shape.len() != 4 {
        return Err(Error::Shape(format!(
            "{label} expects rank-4 [B, T, S, T] operands, got {left_shape:?} and {right_shape:?}"
        )));
    }
    if left_shape != right_shape {
        return Err(Error::Shape(format!(
            "{label} left and right shapes differ: {left_shape:?} and {right_shape:?}"
        )));
    }
    let (batch, targets, slots, sources) =
        (left_shape[0], left_shape[1], left_shape[2], left_shape[3]);
    let expected_mask = batch * targets * slots * sources * sources;
    if mask.len() != expected_mask {
        return Err(Error::Shape(format!(
            "{label} mask has {} values, expected {expected_mask} for pair grid \
             [{batch}, {targets}, {slots}, {sources}, {sources}]",
            mask.len()
        )));
    }
    let rows = batch * targets * slots;
    let out_shape = vec![batch, targets, slots, sources, sources];

    let check_full = matches!(check, Check::Full);
    let value = {
        let left_data = tape.node_value(left).data();
        let right_data = tape.node_value(right).data();
        let mut value = vec![0.0f64; rows * sources * sources];
        for row in 0..rows {
            for left_index in 0..sources {
                for right_index in 0..sources {
                    let flat = (row * sources + left_index) * sources + right_index;
                    if !mask[flat] {
                        continue;
                    }
                    let sum = left_data[row * sources + left_index]
                        + right_data[row * sources + right_index];
                    if check_full && !sum.is_finite() {
                        return Err(Error::NonFinite("ordered pair edge scores".to_owned()));
                    }
                    value[flat] = sum;
                }
            }
        }
        value
    };

    tape.push(
        label,
        check,
        out_shape,
        value,
        Vjp::OuterAddMasked {
            left,
            right,
            mask: mask.to_vec(),
        },
    )
}

/// Gather selected pair sums from endpoint score rows without constructing
/// the full `[rows, side, side]` score grid.
pub(crate) fn selected_pair_sums(
    tape: &mut Tape,
    label: &str,
    check: &Check,
    left: NodeId,
    right: NodeId,
    indices: &[u32],
    valid: &[bool],
    side: usize,
) -> Result<NodeId> {
    let left_shape = tape.node_shape(left).to_vec();
    let right_shape = tape.node_shape(right).to_vec();
    if left_shape.len() != 2 || right_shape != left_shape || left_shape[1] != side {
        return Err(Error::Shape(format!(
            "{label} expects matching [rows, {side}] endpoint score tensors, got {left_shape:?} and {right_shape:?}"
        )));
    }
    if indices.len() != valid.len() || indices.len() % left_shape[0].max(1) != 0 {
        return Err(Error::Shape(format!(
            "{label} selected index and validity extents do not match rows"
        )));
    }
    let rows = left_shape[0];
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
    let value = {
        let left_data = tape.node_value(left).data();
        let right_data = tape.node_value(right).data();
        let mut value = vec![0.0; indices.len()];
        for row in 0..rows {
            for rank in 0..k {
                let slot = row * k + rank;
                if !valid[slot] {
                    continue;
                }
                let pair = indices[slot] as usize;
                value[slot] =
                    left_data[row * side + pair / side] + right_data[row * side + pair % side];
            }
        }
        value
    };
    tape.push(
        label,
        check,
        vec![rows, k],
        value,
        Vjp::SelectedPairSums {
            left,
            right,
            indices: indices.to_vec(),
            valid: valid.to_vec(),
            side,
        },
    )
}

pub(crate) fn vjp_matmul(
    tape: &Tape,
    delta: &[f64],
    a: NodeId,
    b: NodeId,
    grads: &mut [Option<Vec<f64>>],
) -> Result<()> {
    let a_shape = tape.node_shape(a).to_vec();
    let b_shape = tape.node_shape(b).to_vec();
    let rank = a_shape.len();
    let (m, k) = (a_shape[rank - 2], a_shape[rank - 1]);
    let n = b_shape[rank - 1];
    let batch = tensor::numel(&a_shape[..rank - 2])?;
    let a_data = tape.node_value(a).data();
    let b_data = tape.node_value(b).data();

    #[cfg(all(feature = "cuda", unix))]
    if let Some(cuda) = tape
        .cuda
        .as_ref()
        .filter(|_| batch > 0 && m > 0 && k > 0 && n > 0)
    {
        let (da, db) = cuda
            .matmul_vjp(a_data, b_data, delta, batch, m, k, n)
            .map_err(|error| Error::Value(format!("CUDA matmul backward: {error}")))?;
        accumulate(grads, a, &da);
        accumulate(grads, b, &db);
        return Ok(());
    }

    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    if tape.accelerate {
        use cra_accelerate::Op::{Plain, Transpose};
        if let (Some(da), Some(db)) = (
            accelerated_batched(delta, b_data, Plain, Transpose, [batch, m, n, k]),
            accelerated_batched(a_data, delta, Transpose, Plain, [batch, k, m, n]),
        ) {
            accumulate(grads, a, &da);
            accumulate(grads, b, &db);
            return Ok(());
        }
    }
    let mut da = vec![0.0f64; tensor::numel(&a_shape)?];
    let mut db = vec![0.0f64; tensor::numel(&b_shape)?];
    for item in 0..batch {
        let a_base = item * m * k;
        let b_base = item * k * n;
        let d_base = item * m * n;
        for row in 0..m {
            for column in 0..n {
                let gradient = delta[d_base + row * n + column];
                for inner in 0..k {
                    da[a_base + row * k + inner] += gradient * b_data[b_base + inner * n + column];
                    db[b_base + inner * n + column] += a_data[a_base + row * k + inner] * gradient;
                }
            }
        }
    }
    accumulate(grads, a, &da);
    accumulate(grads, b, &db);
    Ok(())
}

pub(crate) fn vjp_outer_add_masked(
    tape: &Tape,
    delta: &[f64],
    left: NodeId,
    right: NodeId,
    mask: &[bool],
    grads: &mut [Option<Vec<f64>>],
) -> Result<()> {
    let left_shape = tape.node_shape(left);
    let rows = left_shape[0] * left_shape[1] * left_shape[2];
    let sources = left_shape[3];
    let mut dleft = vec![0.0f64; tensor::numel(left_shape)?];
    let mut dright = vec![0.0f64; tensor::numel(left_shape)?];
    for row in 0..rows {
        for left_index in 0..sources {
            for right_index in 0..sources {
                let flat = (row * sources + left_index) * sources + right_index;
                if mask[flat] {
                    let gradient = delta[flat];
                    dleft[row * sources + left_index] += gradient;
                    dright[row * sources + right_index] += gradient;
                }
            }
        }
    }
    accumulate(grads, left, &dleft);
    accumulate(grads, right, &dright);
    Ok(())
}

pub(crate) fn vjp_selected_pair_sums(
    tape: &Tape,
    delta: &[f64],
    left: NodeId,
    right: NodeId,
    indices: &[u32],
    valid: &[bool],
    side: usize,
    grads: &mut [Option<Vec<f64>>],
) -> Result<()> {
    let shape = tape.node_shape(left);
    if shape.len() != 2 || tape.node_shape(right) != shape || shape[1] != side {
        return Err(Error::Shape(
            "selected pair endpoint shape changed".to_owned(),
        ));
    }
    let rows = shape[0];
    if indices.len() != valid.len()
        || (rows == 0 && !indices.is_empty())
        || (rows > 0 && indices.len() % rows != 0)
        || delta.len() != indices.len()
    {
        return Err(Error::Shape(
            "selected pair gradient extent mismatch".to_owned(),
        ));
    }
    let k = if rows == 0 { 0 } else { indices.len() / rows };
    let mut dleft = vec![0.0; rows * side];
    let mut dright = vec![0.0; rows * side];
    for row in 0..rows {
        let mut selected: Vec<(usize, f64)> = (0..k)
            .filter_map(|rank| {
                let slot = row * k + rank;
                valid[slot].then_some((indices[slot] as usize, delta[slot]))
            })
            .collect();
        // The dense reference VJP walks the pair grid in flat pair order.
        // Reproduce that order so multiple selected pairs sharing an endpoint
        // accumulate with the same f64 rounding.
        selected.sort_by_key(|(pair, _)| *pair);
        for (pair, gradient) in selected {
            if pair >= side.saturating_mul(side) {
                return Err(Error::Index(
                    "selected pair gradient index out of range".to_owned(),
                ));
            }
            dleft[row * side + pair / side] += gradient;
            dright[row * side + pair % side] += gradient;
        }
    }
    accumulate(grads, left, &dleft);
    accumulate(grads, right, &dright);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{matmul, outer_add_masked, position_attention};
    use crate::error::Error;
    use crate::tape::test_util::check_grad;
    use crate::tape::{Check, Tape};
    use crate::tensor::Mask;

    #[cfg(all(feature = "cuda", unix))]
    #[test]
    #[ignore = "requires 64-bit Linux with a CUDA device and cuBLAS"]
    fn cuda_batched_matmul_and_vjp_match_host() {
        let cuda = crate::gpu::CudaBackend::open(0, 64 << 20).unwrap();
        let a_values: Vec<f64> = (0..24).map(|i| (i as f64 - 4.0) / 7.0).collect();
        let b_values: Vec<f64> = (0..60).map(|i| (3.0 - i as f64) / 11.0).collect();
        let seed: Vec<f64> = (0..30).map(|i| (i as f64 - 2.0) / 9.0).collect();
        let run = |mut tape: Tape| {
            let a = tape
                .leaf("a", &Check::Full, vec![3, 2, 4], a_values.clone())
                .unwrap();
            let b = tape
                .leaf("b", &Check::Full, vec![3, 4, 5], b_values.clone())
                .unwrap();
            let c = matmul(&mut tape, "batched matmul", &Check::Full, a, b).unwrap();
            let values = tape.value(c).unwrap().data().to_vec();
            let gradients = tape.backward(&[(c, seed.clone())]).unwrap();
            (
                values,
                gradients[a.index()].clone().unwrap(),
                gradients[b.index()].clone().unwrap(),
            )
        };
        let host = run(Tape::new());
        let gpu = run(Tape::with_cuda(cuda));
        for (expected, actual) in [(&host.0, &gpu.0), (&host.1, &gpu.1), (&host.2, &gpu.2)] {
            for (a, b) in expected.iter().zip(actual) {
                assert!((a - b).abs() <= 2e-5 * (1.0 + a.abs()), "{a} != {b}");
            }
        }
    }

    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    #[test]
    fn accelerated_batched_product_and_pullback_match_scalar() {
        let (z, m, k, n) = (3, 40, 7, 24);
        let values = |r: usize| (0..r).map(|i| (i as f64 * 0.137).sin()).collect::<Vec<_>>();
        let evaluate = |use_blas| {
            let mut t = Tape::new();
            t.accelerate = use_blas;
            let a = t
                .leaf("a", &Check::Full, vec![z, m, k], values(z * m * k))
                .unwrap();
            let b = t
                .leaf("b", &Check::Full, vec![z, k, n], values(z * k * n))
                .unwrap();
            let y = matmul(&mut t, "batched", &Check::Full, a, b).unwrap();
            let mut g = t.backward(&[(y, values(z * m * n))]).unwrap();
            [
                t.value(y).unwrap().data().to_vec(),
                g[a.index()].take().unwrap(),
                g[b.index()].take().unwrap(),
            ]
        };
        for (x, y) in evaluate(true).iter().zip(evaluate(false)) {
            assert_eq!(x.len(), y.len());
            for (u, v) in x.iter().zip(y) {
                assert!((u - v).abs() < 1e-11);
            }
        }
    }
    #[test]
    fn matmul_matches_naive_loop() {
        let mut tape = Tape::new();
        let a = tape
            .leaf("a", &Check::Full, vec![2, 2], vec![1.0, 2.0, 3.0, 4.0])
            .unwrap();
        let b = tape
            .leaf("b", &Check::Full, vec![2, 2], vec![5.0, 6.0, 7.0, 8.0])
            .unwrap();
        let out = matmul(&mut tape, "matmul", &Check::Full, a, b).unwrap();
        assert_eq!(tape.value(out).unwrap().data(), &[19.0, 22.0, 43.0, 50.0]);
        assert!(matmul(&mut tape, "bad", &Check::Full, a, a).is_ok());
        let mismatched = tape
            .leaf("mismatched", &Check::Full, vec![2, 3, 2], vec![0.0; 12])
            .unwrap();
        assert!(matches!(
            matmul(&mut tape, "bad", &Check::Full, a, mismatched),
            Err(Error::Shape(_))
        ));
    }

    #[test]
    fn batched_matmul_matches_per_batch_products() {
        let mut tape = Tape::new();
        let a = tape
            .leaf(
                "a",
                &Check::Full,
                vec![2, 2, 2],
                vec![1.0, 2.0, 3.0, 4.0, 0.5, -0.5, 1.5, 0.0],
            )
            .unwrap();
        let b = tape
            .leaf(
                "b",
                &Check::Full,
                vec![2, 2, 2],
                vec![1.0, 0.0, 0.0, 1.0, 2.0, 1.0, -1.0, 3.0],
            )
            .unwrap();
        let out = matmul(&mut tape, "matmul", &Check::Full, a, b).unwrap();
        assert_eq!(tape.shape(out), Some(&[2, 2, 2][..]));
        assert_eq!(
            tape.value(out).unwrap().data(),
            &[1.0, 2.0, 3.0, 4.0, 1.5, -1.0, 3.0, 1.5]
        );
    }

    #[test]
    fn matmul_rejects_overflowing_output_even_with_empty_inputs() {
        let mut tape = Tape::new();
        let a = tape
            .leaf("a", &Check::Full, vec![1, usize::MAX, 0], vec![])
            .unwrap();
        let b = tape.leaf("b", &Check::Full, vec![1, 0, 2], vec![]).unwrap();
        assert!(matches!(
            matmul(&mut tape, "huge", &Check::Full, a, b),
            Err(Error::Overflow(_))
        ));
    }

    #[test]
    fn matmul_gradient_matches_finite_differences() {
        let error = check_grad(
            &[
                (
                    vec![2, 2, 3],
                    vec![
                        0.3, -0.7, 1.1, 0.2, -1.3, 0.9, 0.5, -0.4, 0.8, -1.2, 0.6, -0.9,
                    ],
                ),
                (
                    vec![2, 3, 2],
                    vec![
                        0.2, -0.5, 0.7, 0.1, -0.3, 0.4, 0.6, -0.2, 0.9, -0.8, 0.3, -0.1,
                    ],
                ),
            ],
            |tape, ids| matmul(tape, "matmul", &Check::Full, ids[0], ids[1]).unwrap(),
        );
        assert!(error <= 1e-9, "matmul gradient error {error}");
    }

    #[test]
    fn outer_add_masked_masks_illegal_pairs_and_keeps_legal_sums() {
        let mut tape = Tape::new();
        // rows = 1, sources = 2
        let left = tape
            .leaf("left", &Check::Full, vec![1, 1, 1, 2], vec![1.0, 2.0])
            .unwrap();
        let right = tape
            .leaf("right", &Check::Full, vec![1, 1, 1, 2], vec![10.0, 20.0])
            .unwrap();
        let mask = [false, true, true, false];
        let out =
            outer_add_masked(&mut tape, "pair scores", &Check::Full, left, right, &mask).unwrap();
        assert_eq!(tape.value(out).unwrap().data(), &[0.0, 21.0, 12.0, 0.0]);
    }

    #[test]
    fn illegal_overflow_is_never_added() {
        let mut tape = Tape::new();
        let left = tape
            .leaf("left", &Check::Full, vec![1, 1, 1, 2], vec![1e308, -1e308])
            .unwrap();
        let right = tape
            .leaf("right", &Check::Full, vec![1, 1, 1, 2], vec![1e308, -1e308])
            .unwrap();
        // Legal cross terms are exactly 0; diagonal terms would be ±inf.
        let mask = [false, true, true, false];
        let out =
            outer_add_masked(&mut tape, "pair scores", &Check::Full, left, right, &mask).unwrap();
        assert_eq!(tape.value(out).unwrap().data(), &[0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn legal_overflow_reports_the_edge_label() {
        let mut tape = Tape::new();
        let left = tape
            .leaf("left", &Check::Full, vec![1, 1, 1, 2], vec![1e308, 0.0])
            .unwrap();
        let right = tape
            .leaf("right", &Check::Full, vec![1, 1, 1, 2], vec![1e308, 0.0])
            .unwrap();
        let mask = [true, false, false, false];
        let error = outer_add_masked(&mut tape, "pair scores", &Check::Full, left, right, &mask)
            .unwrap_err();
        assert_eq!(
            error,
            Error::NonFinite("ordered pair edge scores".to_owned())
        );
    }

    #[test]
    fn outer_add_masked_gradient_matches_finite_differences() {
        let left_shape = vec![1, 1, 2, 2];
        let right_shape = vec![1, 1, 2, 2];
        let mask = vec![false, true, true, false, true, false, false, true];
        let error = check_grad(
            &[
                (left_shape, vec![0.3, -0.7, 1.1, 0.2]),
                (right_shape, vec![-0.4, 0.9, 0.5, -1.3]),
            ],
            |tape, ids| {
                outer_add_masked(tape, "pair scores", &Check::Full, ids[0], ids[1], &mask).unwrap()
            },
        );
        assert!(error <= 1e-9, "outer_add_masked gradient error {error}");
    }

    #[test]
    fn position_attention_query_address_content_gradients_match_finite_differences() {
        let valid = Mask::new(
            vec![2, 4],
            vec![
                true, false, true, true, // gap between visible source tokens
                false, true, false, false, // one valid token gives an empty row
            ],
        )
        .unwrap();
        let shapes = [vec![2, 4, 2, 3], vec![2, 4, 3], vec![2, 4, 3]];
        let inputs = [
            (0..48)
                .map(|index| (index as f64 - 19.0) / 37.0)
                .collect::<Vec<_>>(),
            (0..24)
                .map(|index| (13.0 - index as f64) / 29.0)
                .collect::<Vec<_>>(),
            (0..24)
                .map(|index| (index as f64 - 8.0) / 23.0)
                .collect::<Vec<_>>(),
        ];
        let seed: Vec<_> = (0..48)
            .map(|index| ((index % 11) as f64 - 5.0) / 9.0)
            .collect();

        fn evaluate(
            shapes: &[Vec<usize>; 3],
            inputs: &[Vec<f64>; 3],
            seed: &[f64],
            valid: &Mask,
            causal: bool,
        ) -> (f64, [Vec<f64>; 3]) {
            let mut tape = Tape::new();
            let nodes: Vec<_> = (0..3)
                .map(|index| {
                    tape.leaf(
                        ["query", "address", "content"][index],
                        &Check::Full,
                        shapes[index].clone(),
                        inputs[index].clone(),
                    )
                    .unwrap()
                })
                .collect();
            let out = position_attention(
                &mut tape,
                "position read",
                &Check::Full,
                nodes[0],
                nodes[1],
                nodes[2],
                valid,
                causal,
            )
            .unwrap();
            let output = tape.value(out).unwrap().data();
            let loss = output
                .iter()
                .zip(seed)
                .map(|(value, cotangent)| value * cotangent)
                .sum();
            let grads = tape.backward(&[(out, seed.to_vec())]).unwrap();
            let gradients = std::array::from_fn(|index| {
                grads[nodes[index].index()]
                    .clone()
                    .unwrap_or_else(|| vec![0.0; inputs[index].len()])
            });
            (loss, gradients)
        }

        let step = 1e-6;
        for causal in [false, true] {
            let (_, analytic) = evaluate(&shapes, &inputs, &seed, &valid, causal);
            for input_index in 0..inputs.len() {
                for element in 0..inputs[input_index].len() {
                    let mut plus = inputs.clone();
                    plus[input_index][element] += step;
                    let mut minus = inputs.clone();
                    minus[input_index][element] -= step;
                    let plus_loss = evaluate(&shapes, &plus, &seed, &valid, causal).0;
                    let minus_loss = evaluate(&shapes, &minus, &seed, &valid, causal).0;
                    let numeric = (plus_loss - minus_loss) / (2.0 * step);
                    let error = (numeric - analytic[input_index][element]).abs();
                    assert!(
                        error <= 2e-8,
                        "causal={causal} input={input_index} element={element}: analytic={} numeric={numeric} error={error}",
                        analytic[input_index][element]
                    );
                }
            }

            // A valid target with no visible source and a padding target both
            // have exact-zero output and query gradient. The singleton valid
            // row in batch 1 also contributes no endpoint gradients.
            for index in 6..12 {
                assert_eq!(analytic[0][index], 0.0, "causal={causal}: empty query");
            }
            for index in 24..48 {
                assert_eq!(analytic[0][index], 0.0, "causal={causal}: empty query");
            }
            for index in 12..24 {
                assert_eq!(analytic[1][index], 0.0, "causal={causal}: isolated address");
                assert_eq!(analytic[2][index], 0.0, "causal={causal}: isolated content");
            }
        }
    }
}
