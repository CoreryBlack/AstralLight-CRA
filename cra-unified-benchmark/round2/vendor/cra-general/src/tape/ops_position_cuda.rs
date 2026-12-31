//! Chunked CUDA position-attention read used by internal low-memory training.
//!
//! The target-conditioned score and softmax work stays in host f64, matching
//! the general tape's reference operators. Only the weighted content read and
//! its VJP use the CUDA backend's FP32 GEMM path. Score/softmax preflight runs
//! before the first GEMM so a later target's validation error cannot be
//! hidden by an earlier CUDA transfer or launch error.

#![allow(dead_code)]

#[cfg(all(feature = "cuda", unix))]
use super::{Check, NodeId, Tape, Vjp, accumulate};
#[cfg(any(test, all(feature = "cuda", unix)))]
use crate::error::{Error, Result};
#[cfg(all(feature = "cuda", unix))]
use crate::tensor::Mask;
#[cfg(any(test, all(feature = "cuda", unix)))]
use crate::tensor::numel;

#[cfg(all(feature = "cuda", unix))]
const HOST_POSITION_WEIGHT_BLOCK_BYTES: usize = 8 << 20;

#[cfg(any(test, all(feature = "cuda", unix)))]
fn scatter_position_score(score: f64) -> f64 {
    0.0 + score
}

#[cfg(any(test, all(feature = "cuda", unix)))]
fn position_edge_is_legal(
    valid: &[bool],
    tokens: usize,
    item: usize,
    target: usize,
    source: usize,
    causal: bool,
) -> bool {
    valid[item * tokens + target]
        && valid[item * tokens + source]
        && if causal {
            source < target
        } else {
            source != target
        }
}

#[cfg(any(test, all(feature = "cuda", unix)))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PositionFailureIndex {
    item: usize,
    target: usize,
    source: usize,
    slot: usize,
    dimension: usize,
}

#[cfg(any(test, all(feature = "cuda", unix)))]
fn first_nonfinite_query_edge(
    query: &[f64],
    valid: &[bool],
    batch: usize,
    tokens: usize,
    slots: usize,
    width: usize,
    causal: bool,
) -> Option<PositionFailureIndex> {
    for item in 0..batch {
        for target in 0..tokens {
            let Some(source) = (0..tokens).find(|&source| {
                position_edge_is_legal(valid, tokens, item, target, source, causal)
            }) else {
                continue;
            };
            let target_flat = item * tokens + target;
            for slot in 0..slots {
                let query_offset = (target_flat * slots + slot) * width;
                for dimension in 0..width {
                    if !query[query_offset + dimension].is_finite() {
                        return Some(PositionFailureIndex {
                            item,
                            target,
                            source,
                            slot,
                            dimension,
                        });
                    }
                }
            }
        }
    }
    None
}

#[cfg(any(test, all(feature = "cuda", unix)))]
fn first_nonfinite_address_edge(
    address: &[f64],
    valid: &[bool],
    batch: usize,
    tokens: usize,
    width: usize,
    causal: bool,
) -> Option<PositionFailureIndex> {
    for item in 0..batch {
        let mut checked_source = vec![false; tokens];
        for target in 0..tokens {
            for source in 0..tokens {
                if checked_source[source]
                    || !position_edge_is_legal(valid, tokens, item, target, source, causal)
                {
                    continue;
                }
                checked_source[source] = true;
                let address_offset = (item * tokens + source) * width;
                for dimension in 0..width {
                    if !address[address_offset + dimension].is_finite() {
                        return Some(PositionFailureIndex {
                            item,
                            target,
                            source,
                            slot: 0,
                            dimension,
                        });
                    }
                }
            }
        }
    }
    None
}

/// Compute one target window's `[B, C*S, T]` position weights.
///
/// This helper is deliberately CUDA-independent so host tests can compare the
/// exact chunk assembly and masking against a dense oracle without a GPU.
#[cfg(any(test, all(feature = "cuda", unix)))]
fn position_weight_block(
    query: &[f64],
    address: &[f64],
    batch: usize,
    tokens: usize,
    slots: usize,
    width: usize,
    valid: &[bool],
    causal: bool,
    target_start: usize,
    target_end: usize,
) -> Result<Vec<f64>> {
    if target_start >= target_end || target_end > tokens {
        return Err(Error::Shape(
            "position-attention target chunk is out of range".to_owned(),
        ));
    }
    let valid_len = batch
        .checked_mul(tokens)
        .ok_or_else(|| Error::Overflow("position-attention mask size overflows".into()))?;
    let query_len = numel(&[batch, tokens, slots, width])?;
    let endpoint_len = numel(&[batch, tokens, width])?;
    let chunk_tokens = target_end - target_start;
    let output_len = numel(&[batch, chunk_tokens, slots, tokens])?;
    if valid.len() != valid_len || query.len() != query_len || address.len() != endpoint_len {
        return Err(Error::Shape(
            "position-attention operand extent mismatch".to_owned(),
        ));
    }

    let scale = crate::math::inv_sqrt(width);
    let mut weights = vec![0.0; output_len];
    let mut scores = vec![0.0; tokens];
    let mut row_mask = vec![false; tokens];
    for item in 0..batch {
        for target in target_start..target_end {
            let target_flat = item * tokens + target;
            for source in 0..tokens {
                let visible = if causal {
                    source < target
                } else {
                    source != target
                };
                row_mask[source] = valid[target_flat] && valid[item * tokens + source] && visible;
            }
            let local_target = target - target_start;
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
                        let product =
                            query[query_offset + dimension] * address[address_offset + dimension];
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
                    // The dense score scatter starts from +0.0 and adds every
                    // legal edge score, normalizing a lone -0.0 to +0.0.
                    scores[source] = scatter_position_score(score);
                }
                let row_weights =
                    crate::math::masked_softmax_forward(&scores, &row_mask, 1, tokens)?;
                let row = ((item * chunk_tokens + local_target) * slots + slot) * tokens;
                weights[row..row + tokens].copy_from_slice(&row_weights);
            }
        }
    }
    Ok(weights)
}

/// Validate every position score and softmax row before launching a CUDA GEMM.
///
/// The score checks preserve the dense graph's phase ordering: all broadcast
/// products are checked first, then all edge reductions/scales, then every
/// masked-softmax row. Checks are combined in a host pass before any CUDA
/// work, while errors are reported in the dense graph's phase order.
#[cfg(any(test, all(feature = "cuda", unix)))]
fn preflight_position_attention(
    query: &[f64],
    address: &[f64],
    batch: usize,
    tokens: usize,
    slots: usize,
    width: usize,
    valid: &[bool],
    causal: bool,
    target_chunk_rows: usize,
) -> Result<()> {
    let valid_len = batch
        .checked_mul(tokens)
        .ok_or_else(|| Error::Overflow("position-attention mask size overflows".into()))?;
    if target_chunk_rows == 0
        || target_chunk_rows > tokens
        || valid.len() != valid_len
        || query.len() != numel(&[batch, tokens, slots, width])?
        || address.len() != numel(&[batch, tokens, width])?
    {
        return Err(Error::Shape(
            "position-attention preflight extent mismatch".to_owned(),
        ));
    }

    let scale = crate::math::inv_sqrt(width);
    // Dense gather nodes check the complete legal query edge tensor, then the
    // complete legal address edge tensor, before either broadcast operation.
    // Repeated target/source values are checked at their first legal edge,
    // preserving that edge's index and the original error phase order.
    if first_nonfinite_query_edge(query, valid, batch, tokens, slots, width, causal).is_some() {
        return Err(Error::NonFinite("position query edges".to_owned()));
    }
    if first_nonfinite_address_edge(address, valid, batch, tokens, width, causal).is_some() {
        return Err(Error::NonFinite("position address edges".to_owned()));
    }

    // Preserve the dense graph's product phase and the following reduction,
    // scale, and softmax phases while evaluating every legal edge only once
    // during preflight. Product and edge-score failures are deferred so they
    // retain priority over any earlier softmax error. Row processing follows
    // the legacy chunk -> batch -> target -> slot order used by softmax.
    let mut product_failure = false;
    let mut edge_score_failure = false;
    let mut first_softmax_error = None;
    let mut scores = vec![0.0; tokens];
    let mut row_mask = vec![false; tokens];
    for start in (0..tokens).step_by(target_chunk_rows) {
        let end = start.saturating_add(target_chunk_rows).min(tokens);
        for item in 0..batch {
            for target in start..end {
                let target_flat = item * tokens + target;
                for source in 0..tokens {
                    row_mask[source] =
                        position_edge_is_legal(valid, tokens, item, target, source, causal);
                }
                for slot in 0..slots {
                    scores.fill(0.0);
                    let query_offset = (target_flat * slots + slot) * width;
                    let mut row_has_score_error = false;
                    for source in 0..tokens {
                        if !row_mask[source] {
                            continue;
                        }
                        let address_offset = (item * tokens + source) * width;
                        let mut dot = 0.0;
                        for dimension in 0..width {
                            let product = query[query_offset + dimension]
                                * address[address_offset + dimension];
                            if !product.is_finite() {
                                product_failure = true;
                                row_has_score_error = true;
                            }
                            dot += product;
                        }
                        if !dot.is_finite() {
                            edge_score_failure = true;
                            row_has_score_error = true;
                        }
                        let score = dot * scale;
                        if !score.is_finite() {
                            edge_score_failure = true;
                            row_has_score_error = true;
                        }
                        scores[source] = scatter_position_score(score);
                    }

                    // The dense graph runs each softmax row only after every
                    // product/reduction/scale check succeeds. We may inspect
                    // rows now, but defer its first error until all edge
                    // phases have been checked. Once a higher-priority phase
                    // has failed, later softmax rows cannot affect the result.
                    if !row_has_score_error
                        && !product_failure
                        && !edge_score_failure
                        && first_softmax_error.is_none()
                    {
                        if let Err(error) =
                            crate::math::masked_softmax_forward(&scores, &row_mask, 1, tokens)
                        {
                            first_softmax_error = Some(error);
                        }
                    }
                }
            }
        }
    }
    if product_failure {
        return Err(Error::NonFinite("position score products".to_owned()));
    }
    if edge_score_failure {
        return Err(Error::NonFinite("position edge scores".to_owned()));
    }
    if let Some(error) = first_softmax_error {
        return Err(error);
    }
    Ok(())
}

#[cfg(any(test, all(feature = "cuda", unix)))]
fn after_position_preflight<T>(
    query: &[f64],
    address: &[f64],
    batch: usize,
    tokens: usize,
    slots: usize,
    width: usize,
    valid: &[bool],
    causal: bool,
    target_chunk_rows: usize,
    after_preflight: impl FnOnce() -> Result<T>,
) -> Result<T> {
    preflight_position_attention(
        query,
        address,
        batch,
        tokens,
        slots,
        width,
        valid,
        causal,
        target_chunk_rows,
    )?;
    after_preflight()
}

#[cfg(any(test, all(feature = "cuda", unix)))]
fn pack_target_block(
    full: &[f64],
    batch: usize,
    tokens: usize,
    slots: usize,
    width: usize,
    target_start: usize,
    target_end: usize,
) -> Result<Vec<f64>> {
    if target_start >= target_end
        || target_end > tokens
        || full.len() != numel(&[batch, tokens, slots, width])?
    {
        return Err(Error::Shape(
            "position-attention target pack extent mismatch".to_owned(),
        ));
    }
    let rows = target_end - target_start;
    let item_len = numel(&[rows, slots, width])?;
    let mut packed = vec![0.0; numel(&[batch, rows, slots, width])?];
    for item in 0..batch {
        let source = (item * tokens + target_start) * slots * width;
        let destination = item * item_len;
        packed[destination..destination + item_len]
            .copy_from_slice(&full[source..source + item_len]);
    }
    Ok(packed)
}

#[cfg(any(test, all(feature = "cuda", unix)))]
fn write_target_block(
    full: &mut [f64],
    block: &[f64],
    batch: usize,
    tokens: usize,
    slots: usize,
    width: usize,
    target_start: usize,
    target_end: usize,
) -> Result<()> {
    if target_start >= target_end
        || target_end > tokens
        || full.len() != numel(&[batch, tokens, slots, width])?
    {
        return Err(Error::Shape(
            "position-attention target write extent mismatch".to_owned(),
        ));
    }
    let rows = target_end - target_start;
    let item_len = numel(&[rows, slots, width])?;
    if block.len() != numel(&[batch, rows, slots, width])? {
        return Err(Error::Shape(
            "position-attention target block length mismatch".to_owned(),
        ));
    }
    for item in 0..batch {
        let source = item * item_len;
        let destination = (item * tokens + target_start) * slots * width;
        full[destination..destination + item_len]
            .copy_from_slice(&block[source..source + item_len]);
    }
    Ok(())
}

#[cfg(any(test, all(feature = "cuda", unix)))]
fn accumulate_content_partial(full: &mut [f64], partial: &[f64]) -> Result<()> {
    if full.len() != partial.len() {
        return Err(Error::Shape(
            "position-attention content-gradient extent mismatch".to_owned(),
        ));
    }
    for (destination, value) in full.iter_mut().zip(partial) {
        *destination += *value;
    }
    Ok(())
}

#[cfg(any(test, all(feature = "cuda", unix)))]
fn accumulate_attention_score_vjp(
    query: &[f64],
    address: &[f64],
    weights: &[f64],
    weight_gradient: &[f64],
    batch: usize,
    tokens: usize,
    slots: usize,
    width: usize,
    valid: &[bool],
    causal: bool,
    target_start: usize,
    target_end: usize,
    query_gradient: &mut [f64],
    address_gradient: &mut [f64],
) -> Result<()> {
    if target_start >= target_end
        || target_end > tokens
        || valid.len() != numel(&[batch, tokens])?
        || query.len() != numel(&[batch, tokens, slots, width])?
        || address.len() != numel(&[batch, tokens, width])?
        || query_gradient.len() != query.len()
        || address_gradient.len() != address.len()
    {
        return Err(Error::Shape(
            "position-attention endpoint VJP extent mismatch".to_owned(),
        ));
    }
    let chunk_tokens = target_end - target_start;
    let block_len = numel(&[batch, chunk_tokens, slots, tokens])?;
    if weights.len() != block_len || weight_gradient.len() != block_len {
        return Err(Error::Shape(
            "position-attention weight VJP block length mismatch".to_owned(),
        ));
    }

    let scale = crate::math::inv_sqrt(width);
    let mut row_mask = vec![false; tokens];
    let mut score_gradients = vec![0.0; numel(&[slots, tokens])?];
    for item in 0..batch {
        for target in target_start..target_end {
            let target_flat = item * tokens + target;
            for source in 0..tokens {
                let visible = if causal {
                    source < target
                } else {
                    source != target
                };
                row_mask[source] = valid[target_flat] && valid[item * tokens + source] && visible;
            }
            score_gradients.fill(0.0);
            let local_target = target - target_start;
            for slot in 0..slots {
                let row = ((item * chunk_tokens + local_target) * slots + slot) * tokens;
                let query_offset = (target_flat * slots + slot) * width;
                let weights_row = &weights[row..row + tokens];
                let gradient_row = &weight_gradient[row..row + tokens];
                let mut softmax_dot = 0.0;
                for source in 0..tokens {
                    if row_mask[source] {
                        softmax_dot += gradient_row[source] * weights_row[source];
                    }
                }
                for source in 0..tokens {
                    if row_mask[source] {
                        score_gradients[slot * tokens + source] =
                            weights_row[source] * (gradient_row[source] - softmax_dot);
                    }
                }

                for source in 0..tokens {
                    if !row_mask[source] {
                        continue;
                    }
                    let address_offset = (item * tokens + source) * width;
                    let score_delta = score_gradients[slot * tokens + source] * scale;
                    for dimension in 0..width {
                        query_gradient[query_offset + dimension] +=
                            score_delta * address[address_offset + dimension];
                    }
                }
            }

            for source in 0..tokens {
                if !row_mask[source] {
                    continue;
                }
                let address_offset = (item * tokens + source) * width;
                for dimension in 0..width {
                    let mut edge_gradient = 0.0;
                    for slot in 0..slots {
                        let query_offset = (target_flat * slots + slot) * width;
                        let score_delta = score_gradients[slot * tokens + source] * scale;
                        edge_gradient += score_delta * query[query_offset + dimension];
                    }
                    address_gradient[address_offset + dimension] += edge_gradient;
                }
            }
        }
    }
    Ok(())
}

#[cfg(all(feature = "cuda", unix))]
fn validate_cuda_position_shape(
    tape: &Tape,
    query: NodeId,
    address: NodeId,
    content: NodeId,
    valid: &Mask,
    causal: bool,
    target_chunk_rows: usize,
) -> Result<(usize, usize, usize, usize)> {
    let query_shape = tape.node_shape(query);
    let address_shape = tape.node_shape(address);
    let content_shape = tape.node_shape(content);
    if query_shape.len() != 4 {
        return Err(Error::Shape(format!(
            "position-attention query must have shape [B, T, S, W], got {query_shape:?}"
        )));
    }
    let (batch, tokens, slots, width) = (
        query_shape[0],
        query_shape[1],
        query_shape[2],
        query_shape[3],
    );
    if address_shape != [batch, tokens, width]
        || content_shape != [batch, tokens, width]
        || valid.shape() != [batch, tokens]
        || target_chunk_rows == 0
        || target_chunk_rows > tokens
    {
        return Err(Error::Shape(
            "position-attention CUDA chunk shape mismatch".to_owned(),
        ));
    }
    if causal && tokens == 0 {
        return Err(Error::Shape(
            "causal position attention requires a nonempty token axis".to_owned(),
        ));
    }
    let _ = numel(&[batch, tokens, slots, width])?;
    let _ = numel(&[batch, tokens, width])?;
    let weight_block_len = numel(&[batch, target_chunk_rows, slots, tokens])?;
    let weight_block_bytes = weight_block_len
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or_else(|| Error::Overflow("position-attention host weight block overflows".into()))?;
    if target_chunk_rows > 1 && weight_block_bytes > HOST_POSITION_WEIGHT_BLOCK_BYTES {
        return Err(Error::Shape(
            "position-attention host weight block exceeds its 8 MiB target".to_owned(),
        ));
    }
    Ok((batch, tokens, slots, width))
}

/// CUDA position attention with a target-row workspace bounded by the device
/// budget and the 8 MiB host f64 weight-block target.
#[cfg(all(feature = "cuda", unix))]
pub(crate) fn position_attention_cuda_chunked(
    tape: &mut Tape,
    label: &str,
    check: &Check,
    query: NodeId,
    address: NodeId,
    content: NodeId,
    valid: &Mask,
    causal: bool,
    target_chunk_rows: usize,
) -> Result<NodeId> {
    let (batch, tokens, slots, width) = validate_cuda_position_shape(
        tape,
        query,
        address,
        content,
        valid,
        causal,
        target_chunk_rows,
    )?;
    let cuda = tape
        .cuda
        .clone()
        .ok_or_else(|| Error::Value("CUDA position attention requires a CUDA tape".to_owned()))?;
    let query_data = tape.node_value(query).data();
    let address_data = tape.node_value(address).data();
    let content_data = tape.node_value(content).data();

    // Dense graph validation completes all scores and softmax rows before its
    // single CUDA matmul. Preflight before any chunked transfer/GEMM to keep
    // that externally visible error precedence.
    after_position_preflight(
        query_data,
        address_data,
        batch,
        tokens,
        slots,
        width,
        valid.data(),
        causal,
        target_chunk_rows,
        || {
            cuda.preflight_matmul_rhs(content_data)
                .map_err(|error| Error::Value(format!("CUDA position read: {error}")))
        },
    )?;

    let mut rhs_session = cuda
        .begin_position_rhs_session(content_data, batch, tokens, width)
        .map_err(|error| Error::Value(format!("CUDA position read: {error}")))?;

    let output_len = numel(&[batch, tokens, slots, width])?;
    let mut value = vec![0.0; output_len];
    for start in (0..tokens).step_by(target_chunk_rows) {
        let end = start.saturating_add(target_chunk_rows).min(tokens);
        let chunk_tokens = end - start;
        let rows = chunk_tokens
            .checked_mul(slots)
            .ok_or_else(|| Error::Overflow("position-attention row count overflows".into()))?;
        let weights = position_weight_block(
            query_data,
            address_data,
            batch,
            tokens,
            slots,
            width,
            valid.data(),
            causal,
            start,
            end,
        )?;
        let read = rhs_session
            .matmul(&weights, batch, rows)
            .map_err(|error| Error::Value(format!("CUDA {label}: {error}")))?;
        write_target_block(&mut value, &read, batch, tokens, slots, width, start, end)?;
    }
    drop(rhs_session);

    tape.push(
        label,
        check,
        vec![batch, tokens, slots, width],
        value,
        Vjp::PositionAttentionCudaChunked {
            query,
            address,
            content,
            valid: valid.data().to_vec(),
            causal,
            target_chunk_rows,
        },
    )
}

/// Reverse pass for chunked CUDA position attention.
///
/// Each target chunk keeps the existing FP32 CUDA matmul VJP. Its `dContent`
/// partial is added to the full host f64 gradient in chunk order, so its
/// rounding can differ from one dense cuBLAS reduction over all targets.
#[cfg(all(feature = "cuda", unix))]
pub(crate) fn vjp_position_attention_cuda_chunked(
    tape: &Tape,
    delta: &[f64],
    query: NodeId,
    address: NodeId,
    content: NodeId,
    valid: &[bool],
    causal: bool,
    target_chunk_rows: usize,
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
        || target_chunk_rows == 0
        || target_chunk_rows > tokens
    {
        return Err(Error::Shape(
            "position-attention CUDA backward extent mismatch".to_owned(),
        ));
    }
    let cuda = tape
        .cuda
        .as_ref()
        .ok_or_else(|| Error::Value("CUDA position attention requires a CUDA tape".to_owned()))?;
    let query_data = tape.node_value(query).data();
    let address_data = tape.node_value(address).data();
    let content_data = tape.node_value(content).data();

    // The dense matmul VJP converts the complete content operand and complete
    // cotangent before launching any GEMM. Preserve that global check order
    // before processing a chunk whose local cotangent might be representable.
    cuda.preflight_matmul_vjp_rhs_delta(content_data, delta)
        .map_err(|error| Error::Value(format!("CUDA matmul backward: {error}")))?;
    let mut rhs_session = cuda
        .begin_position_rhs_session(content_data, batch, tokens, width)
        .map_err(|error| Error::Value(format!("CUDA matmul backward: {error}")))?;

    let mut query_gradient = vec![0.0; numel(query_shape)?];
    let mut address_gradient = vec![0.0; numel(address_shape)?];
    let mut content_gradient = vec![0.0; numel(content_shape)?];

    for start in (0..tokens).step_by(target_chunk_rows) {
        let end = start.saturating_add(target_chunk_rows).min(tokens);
        let chunk_tokens = end - start;
        let rows = chunk_tokens
            .checked_mul(slots)
            .ok_or_else(|| Error::Overflow("position-attention row count overflows".into()))?;
        let weights = position_weight_block(
            query_data,
            address_data,
            batch,
            tokens,
            slots,
            width,
            valid,
            causal,
            start,
            end,
        )?;
        let delta_block = pack_target_block(delta, batch, tokens, slots, width, start, end)?;
        let (weight_gradient, content_partial) = rhs_session
            .matmul_vjp(&weights, &delta_block, batch, rows)
            .map_err(|error| Error::Value(format!("CUDA matmul backward: {error}")))?;
        accumulate_content_partial(&mut content_gradient, &content_partial)?;
        accumulate_attention_score_vjp(
            query_data,
            address_data,
            &weights,
            &weight_gradient,
            batch,
            tokens,
            slots,
            width,
            valid,
            causal,
            start,
            end,
            &mut query_gradient,
            &mut address_gradient,
        )?;
    }

    drop(rhs_session);
    cuda.validate_matmul_vjp_accumulated_result(&content_gradient)
        .map_err(|error| Error::Value(format!("CUDA matmul backward: {error}")))?;

    accumulate(grads, query, &query_gradient);
    accumulate(grads, address, &address_gradient);
    accumulate(grads, content, &content_gradient);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        PositionFailureIndex, accumulate_attention_score_vjp, accumulate_content_partial,
        after_position_preflight, first_nonfinite_address_edge, first_nonfinite_query_edge,
        pack_target_block, position_weight_block, preflight_position_attention,
        scatter_position_score, write_target_block,
    };

    fn legal(
        valid: &[bool],
        tokens: usize,
        item: usize,
        target: usize,
        source: usize,
        causal: bool,
    ) -> bool {
        valid[item * tokens + target]
            && valid[item * tokens + source]
            && if causal {
                source < target
            } else {
                source != target
            }
    }

    fn legacy_query_failure(
        query: &[f64],
        valid: &[bool],
        batch: usize,
        tokens: usize,
        slots: usize,
        width: usize,
        causal: bool,
    ) -> Option<PositionFailureIndex> {
        for item in 0..batch {
            for target in 0..tokens {
                let target_flat = item * tokens + target;
                for source in 0..tokens {
                    if !legal(valid, tokens, item, target, source, causal) {
                        continue;
                    }
                    for slot in 0..slots {
                        let offset = (target_flat * slots + slot) * width;
                        for dimension in 0..width {
                            if !query[offset + dimension].is_finite() {
                                return Some(PositionFailureIndex {
                                    item,
                                    target,
                                    source,
                                    slot,
                                    dimension,
                                });
                            }
                        }
                    }
                }
            }
        }
        None
    }

    fn legacy_address_failure(
        address: &[f64],
        valid: &[bool],
        batch: usize,
        tokens: usize,
        width: usize,
        causal: bool,
    ) -> Option<PositionFailureIndex> {
        for item in 0..batch {
            for target in 0..tokens {
                for source in 0..tokens {
                    if !legal(valid, tokens, item, target, source, causal) {
                        continue;
                    }
                    let offset = (item * tokens + source) * width;
                    for dimension in 0..width {
                        if !address[offset + dimension].is_finite() {
                            return Some(PositionFailureIndex {
                                item,
                                target,
                                source,
                                slot: 0,
                                dimension,
                            });
                        }
                    }
                }
            }
        }
        None
    }

    fn legacy_preflight(
        query: &[f64],
        address: &[f64],
        batch: usize,
        tokens: usize,
        slots: usize,
        width: usize,
        valid: &[bool],
        causal: bool,
        target_chunk_rows: usize,
    ) -> crate::error::Result<()> {
        for item in 0..batch {
            for target in 0..tokens {
                for source in 0..tokens {
                    if !legal(valid, tokens, item, target, source, causal) {
                        continue;
                    }
                    let target_flat = item * tokens + target;
                    for slot in 0..slots {
                        let query_offset = (target_flat * slots + slot) * width;
                        for dimension in 0..width {
                            if !query[query_offset + dimension].is_finite() {
                                return Err(crate::error::Error::NonFinite(
                                    "position query edges".into(),
                                ));
                            }
                        }
                    }
                }
            }
        }
        for item in 0..batch {
            for target in 0..tokens {
                for source in 0..tokens {
                    if !legal(valid, tokens, item, target, source, causal) {
                        continue;
                    }
                    let address_offset = (item * tokens + source) * width;
                    for dimension in 0..width {
                        if !address[address_offset + dimension].is_finite() {
                            return Err(crate::error::Error::NonFinite(
                                "position address edges".into(),
                            ));
                        }
                    }
                }
            }
        }

        for item in 0..batch {
            for target in 0..tokens {
                let target_flat = item * tokens + target;
                for source in 0..tokens {
                    if !legal(valid, tokens, item, target, source, causal) {
                        continue;
                    }
                    let address_offset = (item * tokens + source) * width;
                    for slot in 0..slots {
                        let query_offset = (target_flat * slots + slot) * width;
                        for dimension in 0..width {
                            if !(query[query_offset + dimension]
                                * address[address_offset + dimension])
                                .is_finite()
                            {
                                return Err(crate::error::Error::NonFinite(
                                    "position score products".into(),
                                ));
                            }
                        }
                    }
                }
            }
        }

        for item in 0..batch {
            for target in 0..tokens {
                let target_flat = item * tokens + target;
                for source in 0..tokens {
                    if !legal(valid, tokens, item, target, source, causal) {
                        continue;
                    }
                    let address_offset = (item * tokens + source) * width;
                    for slot in 0..slots {
                        let query_offset = (target_flat * slots + slot) * width;
                        let mut dot = 0.0;
                        for dimension in 0..width {
                            dot += query[query_offset + dimension]
                                * address[address_offset + dimension];
                        }
                        if !dot.is_finite() {
                            return Err(crate::error::Error::NonFinite(
                                "position edge scores".into(),
                            ));
                        }
                    }
                }
            }
        }

        let scale = crate::math::inv_sqrt(width);
        for item in 0..batch {
            for target in 0..tokens {
                let target_flat = item * tokens + target;
                for source in 0..tokens {
                    if !legal(valid, tokens, item, target, source, causal) {
                        continue;
                    }
                    let address_offset = (item * tokens + source) * width;
                    for slot in 0..slots {
                        let query_offset = (target_flat * slots + slot) * width;
                        let mut dot = 0.0;
                        for dimension in 0..width {
                            dot += query[query_offset + dimension]
                                * address[address_offset + dimension];
                        }
                        if !(dot * scale).is_finite() {
                            return Err(crate::error::Error::NonFinite(
                                "position edge scores".into(),
                            ));
                        }
                    }
                }
            }
        }

        for start in (0..tokens).step_by(target_chunk_rows) {
            let end = (start + target_chunk_rows).min(tokens);
            let _ = position_weight_block(
                query, address, batch, tokens, slots, width, valid, causal, start, end,
            )?;
        }
        Ok(())
    }

    fn legacy_first_softmax_shift_index(
        query: &[f64],
        address: &[f64],
        batch: usize,
        tokens: usize,
        slots: usize,
        width: usize,
        valid: &[bool],
        causal: bool,
        target_chunk_rows: usize,
    ) -> Option<(usize, usize, usize, usize)> {
        let scale = crate::math::inv_sqrt(width);
        let mut scores = vec![0.0; tokens];
        let mut mask = vec![false; tokens];
        for start in (0..tokens).step_by(target_chunk_rows) {
            let end = (start + target_chunk_rows).min(tokens);
            for item in 0..batch {
                for target in start..end {
                    for source in 0..tokens {
                        mask[source] = legal(valid, tokens, item, target, source, causal);
                    }
                    for slot in 0..slots {
                        scores.fill(0.0);
                        let q = (item * tokens + target) * slots * width + slot * width;
                        for source in 0..tokens {
                            if !mask[source] {
                                continue;
                            }
                            let a = (item * tokens + source) * width;
                            let mut dot = 0.0;
                            for dimension in 0..width {
                                dot += query[q + dimension] * address[a + dimension];
                            }
                            scores[source] = scatter_position_score(dot * scale);
                        }
                        let max = scores
                            .iter()
                            .zip(&mask)
                            .filter_map(|(&score, &is_valid)| is_valid.then_some(score))
                            .fold(f64::NEG_INFINITY, f64::max);
                        if max == f64::NEG_INFINITY {
                            continue;
                        }
                        for source in 0..tokens {
                            if mask[source] && !(scores[source] - max).is_finite() {
                                return Some((item, target, slot, source));
                            }
                        }
                    }
                }
            }
        }
        None
    }

    fn dense_weight_oracle(
        query: &[f64],
        address: &[f64],
        batch: usize,
        tokens: usize,
        slots: usize,
        width: usize,
        valid: &[bool],
        causal: bool,
    ) -> Vec<f64> {
        let mut result = vec![0.0; batch * tokens * slots * tokens];
        let scale = crate::math::inv_sqrt(width);
        let mut scores = vec![0.0; tokens];
        let mut mask = vec![false; tokens];
        for item in 0..batch {
            for target in 0..tokens {
                for source in 0..tokens {
                    mask[source] = legal(valid, tokens, item, target, source, causal);
                }
                for slot in 0..slots {
                    scores.fill(0.0);
                    let q = (item * tokens + target) * slots * width + slot * width;
                    for source in 0..tokens {
                        if mask[source] {
                            let a = (item * tokens + source) * width;
                            for dimension in 0..width {
                                scores[source] += query[q + dimension] * address[a + dimension];
                            }
                            scores[source] = scatter_position_score(scores[source] * scale);
                        }
                    }
                    let weights = crate::math::masked_softmax_forward(&scores, &mask, 1, tokens)
                        .expect("finite oracle row");
                    let base = ((item * tokens + target) * slots + slot) * tokens;
                    result[base..base + tokens].copy_from_slice(&weights);
                }
            }
        }
        result
    }

    fn mock_fp32_matmul(
        left: &[f64],
        right: &[f64],
        batch: usize,
        rows: usize,
        inner: usize,
        columns: usize,
    ) -> Vec<f64> {
        let mut output = vec![0.0; batch * rows * columns];
        for item in 0..batch {
            for row in 0..rows {
                for column in 0..columns {
                    let mut sum = 0.0f32;
                    for reduction in 0..inner {
                        let lhs = left[(item * rows + row) * inner + reduction] as f32;
                        let rhs = right[(item * inner + reduction) * columns + column] as f32;
                        sum += lhs * rhs;
                    }
                    output[(item * rows + row) * columns + column] = f64::from(sum);
                }
            }
        }
        output
    }

    fn mock_fp32_matmul_vjp(
        left: &[f64],
        right: &[f64],
        delta: &[f64],
        batch: usize,
        rows: usize,
        inner: usize,
        columns: usize,
    ) -> (Vec<f64>, Vec<f64>) {
        let mut dleft = vec![0.0; batch * rows * inner];
        let mut dright = vec![0.0; batch * inner * columns];
        for item in 0..batch {
            for row in 0..rows {
                for source in 0..inner {
                    let mut sum = 0.0f32;
                    for column in 0..columns {
                        sum += (delta[(item * rows + row) * columns + column] as f32)
                            * (right[(item * inner + source) * columns + column] as f32);
                    }
                    dleft[(item * rows + row) * inner + source] = f64::from(sum);
                }
            }
            for source in 0..inner {
                for column in 0..columns {
                    let mut sum = 0.0f32;
                    for row in 0..rows {
                        sum += (left[(item * rows + row) * inner + source] as f32)
                            * (delta[(item * rows + row) * columns + column] as f32);
                    }
                    dright[(item * inner + source) * columns + column] = f64::from(sum);
                }
            }
        }
        (dleft, dright)
    }

    #[test]
    fn host_fp32_mock_oracle_covers_chunked_read_and_all_gradient_layouts() {
        let (batch, tokens, slots, width, chunk_rows) = (2, 5, 2, 3, 2);
        let valid = [
            true, false, true, true, true, false, true, true, false, true,
        ];
        let query: Vec<f64> = (0..batch * tokens * slots * width)
            .map(|index| ((index * 7 % 29) as f64 - 13.0) / 21.0)
            .collect();
        let address: Vec<f64> = (0..batch * tokens * width)
            .map(|index| ((index * 11 % 31) as f64 - 15.0) / 19.0)
            .collect();
        let content: Vec<f64> = (0..batch * tokens * width)
            .map(|index| ((index * 13 % 37) as f64 - 18.0) / 23.0)
            .collect();
        let seed: Vec<f64> = (0..batch * tokens * slots * width)
            .map(|index| ((index * 5 % 17) as f64 - 8.0) / 11.0)
            .collect();

        for causal in [false, true] {
            let dense_weights = dense_weight_oracle(
                &query, &address, batch, tokens, slots, width, &valid, causal,
            );
            let dense_rows = tokens * slots;
            let dense_read =
                mock_fp32_matmul(&dense_weights, &content, batch, dense_rows, tokens, width);
            let (dense_dweights, dense_dcontent) = mock_fp32_matmul_vjp(
                &dense_weights,
                &content,
                &seed,
                batch,
                dense_rows,
                tokens,
                width,
            );
            let mut dense_dquery = vec![0.0; query.len()];
            let mut dense_daddress = vec![0.0; address.len()];
            accumulate_attention_score_vjp(
                &query,
                &address,
                &dense_weights,
                &dense_dweights,
                batch,
                tokens,
                slots,
                width,
                &valid,
                causal,
                0,
                tokens,
                &mut dense_dquery,
                &mut dense_daddress,
            )
            .unwrap();

            let mut chunked_read = vec![0.0; dense_read.len()];
            let mut chunked_dquery = vec![0.0; query.len()];
            let mut chunked_daddress = vec![0.0; address.len()];
            let mut chunked_dcontent = vec![0.0; content.len()];
            for start in (0..tokens).step_by(chunk_rows) {
                let end = (start + chunk_rows).min(tokens);
                let chunk_tokens = end - start;
                let rows = chunk_tokens * slots;
                let weights = position_weight_block(
                    &query, &address, batch, tokens, slots, width, &valid, causal, start, end,
                )
                .unwrap();
                let read = mock_fp32_matmul(&weights, &content, batch, rows, tokens, width);
                write_target_block(
                    &mut chunked_read,
                    &read,
                    batch,
                    tokens,
                    slots,
                    width,
                    start,
                    end,
                )
                .unwrap();

                let delta_block =
                    pack_target_block(&seed, batch, tokens, slots, width, start, end).unwrap();
                let (dweights, dcontent_partial) = mock_fp32_matmul_vjp(
                    &weights,
                    &content,
                    &delta_block,
                    batch,
                    rows,
                    tokens,
                    width,
                );
                accumulate_content_partial(&mut chunked_dcontent, &dcontent_partial).unwrap();
                accumulate_attention_score_vjp(
                    &query,
                    &address,
                    &weights,
                    &dweights,
                    batch,
                    tokens,
                    slots,
                    width,
                    &valid,
                    causal,
                    start,
                    end,
                    &mut chunked_dquery,
                    &mut chunked_daddress,
                )
                .unwrap();
            }

            assert_eq!(chunked_read, dense_read, "causal={causal} read layout");
            assert_eq!(
                chunked_dquery, dense_dquery,
                "causal={causal} dQuery layout"
            );
            assert_eq!(
                chunked_daddress, dense_daddress,
                "causal={causal} dAddress layout"
            );
            let max_dcontent_error = chunked_dcontent
                .iter()
                .zip(&dense_dcontent)
                .map(|(left, right)| (left - right).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_dcontent_error < 2e-6,
                "dContent error {max_dcontent_error}"
            );
        }
    }

    #[test]
    fn target_chunks_match_dense_weights_with_gaps_and_empty_rows() {
        let (batch, tokens, slots, width) = (2, 5, 2, 3);
        let valid = [
            true, false, true, true, false, false, true, false, true, true,
        ];
        let query: Vec<f64> = (0..batch * tokens * slots * width)
            .map(|index| ((index * 7 % 23) as f64 - 11.0) / 17.0)
            .collect();
        let address: Vec<f64> = (0..batch * tokens * width)
            .map(|index| ((index * 5 % 19) as f64 - 8.0) / 13.0)
            .collect();

        for causal in [false, true] {
            let expected = dense_weight_oracle(
                &query, &address, batch, tokens, slots, width, &valid, causal,
            );
            for chunk_rows in [1, 2, 4, tokens] {
                let mut actual = vec![0.0; expected.len()];
                for start in (0..tokens).step_by(chunk_rows) {
                    let end = (start + chunk_rows).min(tokens);
                    let chunk = position_weight_block(
                        &query, &address, batch, tokens, slots, width, &valid, causal, start, end,
                    )
                    .expect("valid chunk");
                    let chunk_tokens = end - start;
                    let item_len = chunk_tokens * slots * tokens;
                    for item in 0..batch {
                        let src = item * item_len;
                        let dst = (item * tokens + start) * slots * tokens;
                        actual[dst..dst + item_len].copy_from_slice(&chunk[src..src + item_len]);
                    }
                }
                assert_eq!(actual, expected, "causal={causal}, chunk={chunk_rows}");
            }
        }
    }

    #[test]
    fn full_preflight_finds_a_late_bad_score_before_chunk_consumption() {
        let batch = 1;
        let tokens = 3;
        let slots = 1;
        let width = 1;
        let valid = [true, true, true];
        let query = [1.0, 1.0, f64::MAX];
        // Source 1 is legal for the final target (unlike the diagonal source
        // at index 2), while all earlier target/source products stay finite.
        let address = [1.0, 2.0, 1.0];
        // With a one-target chunk, the invalid noncausal target at index 1/2
        // lives after a valid first block. Preflight must still fail before a
        // caller invokes any mock/real GEMM for that block.
        let mut mock_gemm_calls = 0;
        assert!(matches!(
            after_position_preflight(
                &query,
                &address,
                batch,
                tokens,
                slots,
                width,
                &valid,
                false,
                1,
                || {
                    mock_gemm_calls += 1;
                    Ok(())
                },
            ),
            Err(crate::error::Error::NonFinite(message)) if message == "position score products"
        ));
        assert_eq!(mock_gemm_calls, 0);
    }

    #[test]
    fn preflight_preserves_query_then_address_then_product_error_labels() {
        let valid = [true, true];
        let finite = [1.0, 1.0];
        let query_nan = [f64::NAN, 1.0];
        let address_nan = [1.0, f64::NAN];
        let query_error =
            preflight_position_attention(&query_nan, &address_nan, 1, 2, 1, 1, &valid, false, 1)
                .unwrap_err();
        assert!(matches!(
            query_error,
            crate::error::Error::NonFinite(message) if message == "position query edges"
        ));

        let address_error =
            preflight_position_attention(&finite, &address_nan, 1, 2, 1, 1, &valid, false, 1)
                .unwrap_err();
        assert!(matches!(
            address_error,
            crate::error::Error::NonFinite(message) if message == "position address edges"
        ));
    }

    #[test]
    fn repeated_query_and_address_validation_keeps_the_legacy_first_index() {
        let (batch, tokens, slots, width) = (2, 4, 2, 3);
        let valid_masks = [
            vec![true; batch * tokens],
            vec![true, false, true, true, false, true, true, false],
        ];
        for valid in &valid_masks {
            for causal in [false, true] {
                let query_len = batch * tokens * slots * width;
                let address_len = batch * tokens * width;
                for bad_index in 0..query_len {
                    let mut query = vec![1.0; query_len];
                    query[bad_index] = f64::NAN;
                    assert_eq!(
                        first_nonfinite_query_edge(
                            &query, valid, batch, tokens, slots, width, causal,
                        ),
                        legacy_query_failure(&query, valid, batch, tokens, slots, width, causal,),
                        "query index={bad_index}, causal={causal}, valid={valid:?}"
                    );
                }
                for bad_index in 0..address_len {
                    let mut address = vec![1.0; address_len];
                    address[bad_index] = f64::NEG_INFINITY;
                    assert_eq!(
                        first_nonfinite_address_edge(&address, valid, batch, tokens, width, causal,),
                        legacy_address_failure(&address, valid, batch, tokens, width, causal),
                        "address index={bad_index}, causal={causal}, valid={valid:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn optimized_finite_checks_match_legacy_preflight_on_extreme_scores() {
        let valid = [true, true, true];

        // A product overflow occurs at an earlier phase/index than a distinct
        // reduction overflow. The product label must continue to win.
        let query = [1.0, 1.0, f64::MAX, 1.0, f64::MAX, f64::MAX];
        let address = [1.0, 1.0, 2.0, 1.0, 1.0, 1.0];
        let expected = legacy_preflight(&query, &address, 1, 3, 1, 2, &valid, false, 1);
        let actual = preflight_position_attention(&query, &address, 1, 3, 1, 2, &valid, false, 1)
            .map(|_| ());
        assert_eq!(actual, expected);
        assert!(matches!(
            actual,
            Err(crate::error::Error::NonFinite(message)) if message == "position score products"
        ));

        // An earlier legal edge overflows only while reducing two finite
        // products. A later edge has a non-finite product, so the complete
        // products phase must still win over the reduction phase.
        let valid = [true, true, true];
        let query = [f64::MAX, f64::MAX, 1.0, 1.0, 1.0, 1.0];
        let address = [1.0, 1.0, 1.0, 1.0, f64::MAX, 1.0];
        let expected = legacy_preflight(&query, &address, 1, 3, 1, 2, &valid, false, 1);
        let actual = preflight_position_attention(&query, &address, 1, 3, 1, 2, &valid, false, 1)
            .map(|_| ());
        assert_eq!(actual, expected);
        assert!(matches!(
            actual,
            Err(crate::error::Error::NonFinite(message)) if message == "position score products"
        ));

        // Finite products can overflow only during the f64 reduction.
        let query = [f64::MAX, f64::MAX, f64::MAX, f64::MAX];
        let address = [1.0, 1.0, 1.0, 1.0];
        let valid = [true, true];
        let expected = legacy_preflight(&query, &address, 1, 2, 1, 2, &valid, false, 1);
        let actual = preflight_position_attention(&query, &address, 1, 2, 1, 2, &valid, false, 1)
            .map(|_| ());
        assert_eq!(actual, expected);
        assert!(matches!(
            actual,
            Err(crate::error::Error::NonFinite(message)) if message == "position edge scores"
        ));

        // Finite scores can still overflow when subtracting the row maximum;
        // compare the old chunk-grouped row traversal for B>1 and each chunk.
        let (batch, tokens, slots, width) = (2, 3, 1, 1);
        let query = vec![1.0; batch * tokens * slots * width];
        // Item 1 shifts at target 1, while item 0 shifts at target 2. The
        // old chunk -> batch -> target order selects different first indices
        // for a one-row chunk and a full-sequence chunk.
        let address = [f64::MAX, -f64::MAX, 0.0, f64::MAX, 0.0, -f64::MAX];
        let valid = vec![true; batch * tokens];
        assert_eq!(
            legacy_first_softmax_shift_index(
                &query, &address, batch, tokens, slots, width, &valid, false, 1,
            ),
            Some((1, 1, 0, 2))
        );
        assert_eq!(
            legacy_first_softmax_shift_index(
                &query, &address, batch, tokens, slots, width, &valid, false, tokens,
            ),
            Some((0, 2, 0, 1))
        );
        for chunk_rows in [1, 2, tokens] {
            let expected = legacy_preflight(
                &query, &address, batch, tokens, slots, width, &valid, false, chunk_rows,
            );
            let actual = preflight_position_attention(
                &query, &address, batch, tokens, slots, width, &valid, false, chunk_rows,
            )
            .map(|_| ());
            assert_eq!(actual, expected, "chunk_rows={chunk_rows}");
            assert!(matches!(
                actual,
                Err(crate::error::Error::NonFinite(message)) if message == "valid softmax shifts"
            ));
        }
    }

    #[test]
    fn fused_preflight_keeps_score_phases_ahead_of_softmax_errors() {
        let (batch, tokens, slots, width) = (2, 3, 1, 1);
        let valid = vec![true; batch * tokens];
        let mut query = vec![0.0; batch * tokens * slots * width];
        let address = vec![f64::MAX, 0.0, -f64::MAX, 2.0, 0.0, 0.0];
        // This earlier row has finite scores whose softmax shift overflows.
        query[1] = 1.0;
        // A later batch contains a product overflow. Product validation must
        // still win even though the earlier chunk already found a softmax error.
        query[4] = f64::MAX;
        for chunk_rows in [1, 2, tokens] {
            let expected = legacy_preflight(
                &query, &address, batch, tokens, slots, width, &valid, false, chunk_rows,
            );
            let actual = preflight_position_attention(
                &query, &address, batch, tokens, slots, width, &valid, false, chunk_rows,
            );
            assert_eq!(
                actual, expected,
                "product conflict, chunk_rows={chunk_rows}"
            );
            assert!(
                matches!(actual, Err(crate::error::Error::NonFinite(message)) if message == "position score products")
            );
        }

        let (batch, tokens, slots, width) = (2, 3, 1, 2);
        let valid = vec![true; batch * tokens];
        let mut query = vec![0.0; batch * tokens * slots * width];
        let mut address = vec![0.0; batch * tokens * width];
        query[2..4].copy_from_slice(&[1.0, 0.0]);
        address[0..2].copy_from_slice(&[f64::MAX, 0.0]);
        address[4..6].copy_from_slice(&[-f64::MAX, 0.0]);
        // This earlier row again overflows only while shifting softmax scores.
        query[8..10].copy_from_slice(&[1.0, 1.0]);
        address[6..8].copy_from_slice(&[f64::MAX, f64::MAX]);
        // A later finite-product reduction overflows and outranks softmax.
        for chunk_rows in [1, 2, tokens] {
            let expected = legacy_preflight(
                &query, &address, batch, tokens, slots, width, &valid, false, chunk_rows,
            );
            let actual = preflight_position_attention(
                &query, &address, batch, tokens, slots, width, &valid, false, chunk_rows,
            );
            assert_eq!(actual, expected, "edge conflict, chunk_rows={chunk_rows}");
            assert!(
                matches!(actual, Err(crate::error::Error::NonFinite(message)) if message == "position edge scores")
            );
        }
    }

    #[test]
    fn fused_preflight_matches_legacy_for_sparse_masks_and_extreme_values() {
        let (batch, tokens, slots, width) = (2, 4, 2, 2);
        let edge_values = [0.0, -0.0, 1.0, -1.0, f64::MAX, -f64::MAX];
        for case in 0..48usize {
            let valid: Vec<bool> = (0..batch * tokens)
                .map(|index| (index * 5 + case * 3) % 7 < 5)
                .collect();
            let query: Vec<f64> = (0..batch * tokens * slots * width)
                .map(|index| edge_values[(index * 3 + case * 5) % edge_values.len()])
                .collect();
            let address: Vec<f64> = (0..batch * tokens * width)
                .map(|index| edge_values[(index * 5 + case * 7 + 1) % edge_values.len()])
                .collect();
            for causal in [false, true] {
                for chunk_rows in [1, 2, tokens] {
                    let expected = legacy_preflight(
                        &query, &address, batch, tokens, slots, width, &valid, causal, chunk_rows,
                    );
                    let actual = preflight_position_attention(
                        &query, &address, batch, tokens, slots, width, &valid, causal, chunk_rows,
                    );
                    assert_eq!(
                        actual, expected,
                        "case={case}, causal={causal}, chunk_rows={chunk_rows}, valid={valid:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn preflight_separates_product_checks_from_score_reductions() {
        let valid = [true, true];
        let query = [f64::MAX, 1.0];
        let address = [1.0, 2.0];
        let error = preflight_position_attention(&query, &address, 1, 2, 1, 1, &valid, false, 1)
            .unwrap_err();
        assert!(matches!(
            error,
            crate::error::Error::NonFinite(message) if message == "position score products"
        ));

        let query = [f64::MAX, f64::MAX, f64::MAX, f64::MAX];
        let address = [1.0, 1.0, 1.0, 1.0];
        let error = preflight_position_attention(&query, &address, 1, 2, 1, 2, &valid, false, 1)
            .unwrap_err();
        assert!(matches!(
            error,
            crate::error::Error::NonFinite(message) if message == "position edge scores"
        ));
    }

    #[test]
    fn score_scatter_normalizes_negative_zero_like_the_dense_graph() {
        assert_eq!(scatter_position_score(-0.0).to_bits(), 0.0f64.to_bits());
    }

    #[test]
    fn masked_non_finite_edges_are_ignored_but_legal_edges_fail() {
        let (batch, tokens, slots, width) = (1, 3, 1, 1);
        let valid = [true, false, true];
        let query = [1.0, f64::NAN, 1.0];
        let address = [1.0, f64::NAN, 2.0];
        assert!(
            position_weight_block(
                &query, &address, batch, tokens, slots, width, &valid, true, 0, tokens,
            )
            .is_ok()
        );
        let noncausal_valid = [true, true, true];
        assert!(matches!(
            position_weight_block(
                &query,
                &address,
                batch,
                tokens,
                slots,
                width,
                &noncausal_valid,
                false,
                0,
                tokens,
            ),
            Err(crate::error::Error::NonFinite(_))
        ));
    }

    #[cfg(all(feature = "cuda", unix))]
    fn dense_cuda_reference(
        tape: &mut super::Tape,
        query: super::NodeId,
        address: super::NodeId,
        content: super::NodeId,
        valid: &crate::tensor::Mask,
        causal: bool,
    ) -> super::NodeId {
        use super::Check;
        use crate::tape::ops_elementwise::{broadcast_mul, masked_softmax, scale};
        use crate::tape::ops_index::{gather_rows, permute, reshape, scatter_add_rows, sum_axis};
        use crate::tape::ops_pair::matmul;

        let batch = valid.shape()[0];
        let tokens = valid.shape()[1];
        let slots = tape.node_shape(query)[2];
        let width = tape.node_shape(query)[3];
        let mut source_mask_data = vec![false; batch * tokens * tokens];
        let mut source_rows = Vec::new();
        for item in 0..batch {
            for target in 0..tokens {
                for source in 0..tokens {
                    let visible = if causal {
                        source < target
                    } else {
                        source != target
                    };
                    let legal = valid.data()[item * tokens + target]
                        && valid.data()[item * tokens + source]
                        && visible;
                    let flat = (item * tokens + target) * tokens + source;
                    source_mask_data[flat] = legal;
                    if legal {
                        source_rows.push(flat);
                    }
                }
            }
        }
        let edge_count = source_rows.len();
        let mut target_slot_rows = Vec::with_capacity(edge_count * slots);
        let mut source_token_rows = Vec::with_capacity(edge_count);
        for &flat in &source_rows {
            let target_row = flat / tokens;
            let item = target_row / tokens;
            let source = flat % tokens;
            source_token_rows
                .push(u32::try_from(item * tokens + source).expect("test index fits u32"));
            for slot in 0..slots {
                target_slot_rows
                    .push(u32::try_from(target_row * slots + slot).expect("test index fits u32"));
            }
        }

        let query_flat = reshape(
            tape,
            "test query flat",
            &Check::Full,
            query,
            vec![batch * tokens * slots, width],
        )
        .unwrap();
        let query_edges = gather_rows(
            tape,
            "position query edges",
            &Check::Full,
            query_flat,
            &target_slot_rows,
        )
        .unwrap();
        let query_edges = reshape(
            tape,
            "test query edges",
            &Check::Full,
            query_edges,
            vec![edge_count, slots, width],
        )
        .unwrap();

        let address_flat = reshape(
            tape,
            "test address flat",
            &Check::Full,
            address,
            vec![batch * tokens, width],
        )
        .unwrap();
        let address_edges = gather_rows(
            tape,
            "position address edges",
            &Check::Full,
            address_flat,
            &source_token_rows,
        )
        .unwrap();
        let address_edges = reshape(
            tape,
            "test address edges",
            &Check::Full,
            address_edges,
            vec![edge_count, 1, width],
        )
        .unwrap();
        let products = broadcast_mul(
            tape,
            "position score products",
            &Check::Full,
            query_edges,
            address_edges,
        )
        .unwrap();
        let summed = sum_axis(tape, "position edge scores", &Check::Full, products, -1).unwrap();
        let edge_scores = scale(
            tape,
            "position edge scores",
            &Check::Full,
            summed,
            crate::math::inv_sqrt(width),
        )
        .unwrap();
        let rows = scatter_add_rows(
            tape,
            "position score rows",
            &Check::Full,
            edge_scores,
            &source_rows
                .iter()
                .map(|&row| u32::try_from(row).expect("test index fits u32"))
                .collect::<Vec<_>>(),
            batch * tokens * tokens,
        )
        .unwrap();
        let grid = reshape(
            tape,
            "test score grid",
            &Check::Full,
            rows,
            vec![batch, tokens, tokens, slots],
        )
        .unwrap();
        let scores = permute(
            tape,
            "position scores",
            &Check::Full,
            grid,
            vec![0, 1, 3, 2],
        )
        .unwrap();
        let mut expanded_mask = Vec::with_capacity(batch * tokens * slots * tokens);
        for item in 0..batch {
            for target in 0..tokens {
                for _slot in 0..slots {
                    let start = (item * tokens + target) * tokens;
                    expanded_mask.extend_from_slice(&source_mask_data[start..start + tokens]);
                }
            }
        }
        let weights = masked_softmax(
            tape,
            "position weights",
            &Check::Full,
            scores,
            &expanded_mask,
        )
        .unwrap();
        let weights = reshape(
            tape,
            "test read weights",
            &Check::Full,
            weights,
            vec![batch, tokens * slots, tokens],
        )
        .unwrap();
        let read = matmul(tape, "position read", &Check::Full, weights, content).unwrap();
        reshape(
            tape,
            "test position read",
            &Check::Full,
            read,
            vec![batch, tokens, slots, width],
        )
        .unwrap()
    }

    #[cfg(all(feature = "cuda", unix))]
    fn assert_close(left: &[f64], right: &[f64], tolerance: f64, label: &str) {
        assert_eq!(left.len(), right.len(), "{label} length");
        let mut max_error = 0.0f64;
        for (left, right) in left.iter().zip(right) {
            max_error = max_error.max((left - right).abs());
        }
        assert!(max_error <= tolerance, "{label} max abs error {max_error}");
    }

    #[cfg(all(feature = "cuda", unix))]
    #[test]
    #[ignore = "requires a CUDA device; compile-only on host-only systems"]
    fn cuda_chunked_attention_matches_dense_forward_and_vjp_with_fp32_tolerance() {
        use super::position_attention_cuda_chunked;
        use crate::gpu::CudaBackend;
        use crate::tape::{Check, Tape};
        use crate::tensor::Mask;

        let cuda = CudaBackend::open(0, 1 << 30).expect("open CUDA device");
        let (batch, tokens, slots, width) = (2, 5, 2, 3);
        let valid = Mask::new(
            vec![batch, tokens],
            vec![
                true, false, true, true, true, false, true, true, false, true,
            ],
        )
        .unwrap();
        let query: Vec<f64> = (0..batch * tokens * slots * width)
            .map(|index| ((index * 7 % 29) as f64 - 13.0) / 21.0)
            .collect();
        let address: Vec<f64> = (0..batch * tokens * width)
            .map(|index| ((index * 11 % 31) as f64 - 15.0) / 19.0)
            .collect();
        let content: Vec<f64> = (0..batch * tokens * width)
            .map(|index| ((index * 13 % 37) as f64 - 18.0) / 23.0)
            .collect();
        let seed: Vec<f64> = (0..batch * tokens * slots * width)
            .map(|index| ((index * 5 % 17) as f64 - 8.0) / 11.0)
            .collect();

        for causal in [false, true] {
            let mut dense_tape = Tape::with_cuda(cuda.clone());
            let dense_query = dense_tape
                .leaf(
                    "query",
                    &Check::Full,
                    vec![batch, tokens, slots, width],
                    query.clone(),
                )
                .unwrap();
            let dense_address = dense_tape
                .leaf(
                    "address",
                    &Check::Full,
                    vec![batch, tokens, width],
                    address.clone(),
                )
                .unwrap();
            let dense_content = dense_tape
                .leaf(
                    "content",
                    &Check::Full,
                    vec![batch, tokens, width],
                    content.clone(),
                )
                .unwrap();
            let dense_read = dense_cuda_reference(
                &mut dense_tape,
                dense_query,
                dense_address,
                dense_content,
                &valid,
                causal,
            );
            let dense_value = dense_tape.node_value(dense_read).data().to_vec();
            let dense_grads = dense_tape.backward(&[(dense_read, seed.clone())]).unwrap();

            let mut chunked_tape = Tape::with_cuda(cuda.clone());
            let chunked_query = chunked_tape
                .leaf(
                    "query",
                    &Check::Full,
                    vec![batch, tokens, slots, width],
                    query.clone(),
                )
                .unwrap();
            let chunked_address = chunked_tape
                .leaf(
                    "address",
                    &Check::Full,
                    vec![batch, tokens, width],
                    address.clone(),
                )
                .unwrap();
            let chunked_content = chunked_tape
                .leaf(
                    "content",
                    &Check::Full,
                    vec![batch, tokens, width],
                    content.clone(),
                )
                .unwrap();
            let chunked_read = position_attention_cuda_chunked(
                &mut chunked_tape,
                "position read",
                &Check::Full,
                chunked_query,
                chunked_address,
                chunked_content,
                &valid,
                causal,
                2,
            )
            .unwrap();
            let chunked_value = chunked_tape.node_value(chunked_read).data().to_vec();
            let chunked_grads = chunked_tape
                .backward(&[(chunked_read, seed.clone())])
                .unwrap();

            assert_close(&chunked_value, &dense_value, 2e-5, "forward");
            assert_close(
                chunked_grads[chunked_query.index()].as_deref().unwrap(),
                dense_grads[dense_query.index()].as_deref().unwrap(),
                2e-4,
                "dQuery",
            );
            assert_close(
                chunked_grads[chunked_address.index()].as_deref().unwrap(),
                dense_grads[dense_address.index()].as_deref().unwrap(),
                2e-4,
                "dAddress",
            );
            assert_close(
                chunked_grads[chunked_content.index()].as_deref().unwrap(),
                dense_grads[dense_content.index()].as_deref().unwrap(),
                2e-4,
                "dContent",
            );
        }
    }
}
