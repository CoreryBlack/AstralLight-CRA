//! CPU-only, last-target CRA execution for cached autoregressive inference.
//!
//! The regular builder uses one token dimension for both query targets and
//! source tokens. This module keeps the exact causal equations for one target
//! while accepting already-computed source projections from earlier decode
//! steps. The differentiable target-state builder is shared with relation reads.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::config::LmConfig;
use crate::error::{Error, Result};
use crate::math;
use crate::select::{Selection, select_pair_sums_from_sources};
use crate::tape::ops_elementwise::{
    add, affine, broadcast_add, broadcast_mul, broadcast_to, concat_last, gelu, masked_softmax,
    mul, scale, sigmoid, softmax, tanh,
};
use crate::tape::ops_index::{reshape, sum_axis};
use crate::tape::ops_linear::linear;
use crate::tape::{Check, NodeId, Tape};
use crate::tensor::Tensor;
use crate::weights::{CORE_PARAM_ORDER, Weights};

/// Values for a token that may become a source for a later target.
///
/// The current target is not projected as a source until the next call. This
/// mirrors the full causal builder, which never evaluates the last token's
/// address/content rows because no later target can read them yet.
#[derive(Debug, Clone)]
pub(crate) struct SourceRow {
    pub(crate) input: Vec<f64>,
    pub(crate) address: Option<Vec<f64>>,
    pub(crate) content: Option<Vec<f64>>,
    pub(crate) left_address: Option<Vec<f64>>,
    pub(crate) right_address: Option<Vec<f64>>,
}

impl SourceRow {
    pub(crate) fn new(input: Vec<f64>) -> Self {
        Self {
            input,
            address: None,
            content: None,
            left_address: None,
            right_address: None,
        }
    }
}

/// Last-token core result plus the discrete pair-selection trace.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LastTarget {
    pub(crate) output: Vec<f64>,
    pub(crate) selection: Selection,
}

/// Read-only handles to the core parameters used by cached decoding.
///
/// `Weights` stores these tensors behind `Arc`, so a new per-token tape can
/// borrow their values without allocating a copy proportional to model size.
#[derive(Debug, Clone)]
pub(crate) struct CoreParameterCache {
    tensors: BTreeMap<String, Arc<Tensor>>,
}

impl CoreParameterCache {
    /// Build a cache after the caller has validated all model parameters.
    #[cfg(test)]
    pub(crate) fn from_validated(weights: &Weights) -> Self {
        Self::from_validated_layer(weights, 1, 0)
    }

    /// Build a cache for one untied LM layer. Single-layer keys retain their
    /// historical `core.*` names; deeper models use `core.layers.{i}.*`.
    pub(crate) fn from_validated_layer(
        weights: &Weights,
        layer_count: usize,
        layer: usize,
    ) -> Self {
        debug_assert!(layer_count > 0 && layer < layer_count);
        let prefix = if layer_count == 1 {
            "core.".to_owned()
        } else {
            format!("core.layers.{layer}.")
        };
        let tensors = CORE_PARAM_ORDER
            .iter()
            .map(|name| {
                let key = format!("{prefix}{name}");
                let tensor = weights
                    .shared_tensor(&key)
                    .expect("validated layer parameter exists");
                ((*name).to_owned(), tensor)
            })
            .collect();
        Self { tensors }
    }
}

/// Validate the 27 core weights in the same stable order as `build`.
///
/// Streaming prompt prefill uses the incremental executor without first
/// building a full `LmForward`; it must validate the complete core parameter
/// set once before constructing shared parameter handles.
#[cfg(test)]
pub(crate) fn validate_core_parameters(weights: &Weights) -> Result<()> {
    validate_core_parameters_with_layers(weights, 1)
}

/// Validate every layer in the same layer-major, parameter-major order as LM
/// forward construction.
pub(crate) fn validate_core_parameters_with_layers(
    weights: &Weights,
    layer_count: usize,
) -> Result<()> {
    if layer_count == 0 {
        return Err(Error::Value("layers must be positive".into()));
    }
    for layer in 0..layer_count {
        let prefix = if layer_count == 1 {
            "core.".to_owned()
        } else {
            format!("core.layers.{layer}.")
        };
        for name in CORE_PARAM_ORDER {
            let tensor = weights
                .tensor(&format!("{prefix}{name}"))
                .ok_or_else(|| Error::Shape(format!("missing parameter {prefix}{name}")))?;
            if !tensor.is_finite() {
                let relative = if layer_count == 1 {
                    name.to_owned()
                } else {
                    format!("layers.{layer}.{name}")
                };
                return Err(Error::NonFiniteParam(relative));
            }
        }
    }
    Ok(())
}

/// Execute the causal core for a single new target, reusing historical source
/// projections where they are already available.
///
/// `sources` contains exactly the valid history rows, in original token order;
/// `target_input` is the current target embedding plus its absolute position
/// embedding. All are FP64 host values. The pair selector retains the original
/// sequence side length (`sources.len() + 1`) so flat pair indices and tie
/// ordering match a full-prefix forward.
#[cfg(test)]
pub(crate) fn forward_last_target(
    config: &LmConfig,
    weights: &Weights,
    target_input: &[f64],
    sources: &mut [SourceRow],
) -> Result<LastTarget> {
    config.validate()?;
    validate_core_parameters(weights)?;
    let params = CoreParameterCache::from_validated(weights);
    forward_last_target_cached(config, &params, target_input, sources)
}

/// Cached variant used by autoregressive generation after the immutable model
/// parameters have been validated by the prefill pass.
pub(crate) fn forward_last_target_cached(
    config: &LmConfig,
    parameter_cache: &CoreParameterCache,
    target_input: &[f64],
    sources: &mut [SourceRow],
) -> Result<LastTarget> {
    config.validate()?;

    let width = config.width;
    let slots = config.slots;
    let target_index = sources.len();
    let side = target_index
        .checked_add(1)
        .ok_or_else(|| Error::Overflow("generation sequence length overflows usize".into()))?;
    if target_input.len() != width {
        return Err(Error::Shape(format!(
            "incremental target input has width {}, expected {width}",
            target_input.len()
        )));
    }
    if !target_input.iter().all(|value| value.is_finite()) {
        return Err(Error::Value(
            "valid tokens must contain only finite values".to_owned(),
        ));
    }
    for (index, source) in sources.iter().enumerate() {
        if source.input.len() != width {
            return Err(Error::Shape(format!(
                "incremental source {index} has width {}, expected {width}",
                source.input.len()
            )));
        }
        if !source.input.iter().all(|value| value.is_finite()) {
            return Err(Error::Value(
                "valid tokens must contain only finite values".to_owned(),
            ));
        }
    }

    // Match the low-memory mask builder's checked T² extent before projecting
    // rows, then retain the same u32 addressability limit for tape indices.
    side.checked_mul(side).ok_or_else(|| {
        Error::Overflow(format!(
            "shape [1, {side}, {side}] element count overflows usize"
        ))
    })?;
    if side
        .checked_mul(side)
        .and_then(|value| u32::try_from(value - 1).ok())
        .is_none()
    {
        return Err(Error::Overflow(format!(
            "pair candidate count {} exceeds u32 index range",
            side.saturating_mul(side)
        )));
    }

    let mut tape = Tape::new();
    let params = parameter_leaves(&mut tape, parameter_cache)?;
    let input = tape.leaf(
        "clean input",
        &Check::None,
        vec![1, width],
        target_input.to_vec(),
    )?;

    // Source-only projections are computed only when the source first becomes
    // visible to a later target. Address precedes content, matching build.rs.
    ensure_address_content(&mut tape, &params, sources, width)?;
    let address = source_grid(&mut tape, "cached addresses", sources, width, false)?;
    let content = source_grid(&mut tape, "cached contents", sources, width, true)?;

    // The first token has no legal causal source. The normal builder therefore
    // skips every active-target operation and returns its residual identity.
    if target_index == 0 {
        let output = tape
            .value(input)
            .expect("target input exists")
            .data()
            .to_vec();
        let source_mask = vec![false; side];
        let zeros = vec![0.0; slots * side];
        let selection = select_pair_sums_from_sources(
            &zeros,
            &zeros,
            &source_mask,
            1,
            slots,
            side,
            config.pair_cap,
        )?;
        return Ok(LastTarget { output, selection });
    }

    let state = build_target_state(&mut tape, &params, input, width, slots)?;
    let position_read = position_read_last(
        tape.value(state.position_query)
            .expect("position query exists")
            .data(),
        tape.value(address)
            .expect("source address grid exists")
            .data(),
        tape.value(content)
            .expect("source content grid exists")
            .data(),
        target_index,
        slots,
        width,
        side,
    )?;
    let position_read = tape.constant(vec![slots, width], position_read)?;

    // Pair-specific queries and address projections exist only with at least
    // two legal history tokens. A single history row still performs the normal
    // position read, but keeps pair_gate/read exactly zero.
    let has_pair_sources = target_index >= 2;
    let (selection, pair_read, pair_gate) = if has_pair_sources {
        let pair_query = build_pair_query(&mut tape, &params, input, state.active_state, config)?;
        // The reference creates pair queries before either role-address
        // projection. Preserve that check/error priority if both overflow.
        ensure_role_addresses(&mut tape, &params, sources, width)?;
        let left_grid =
            source_grid_from_role(&mut tape, "cached left addresses", sources, width, true)?;
        let right_grid =
            source_grid_from_role(&mut tape, "cached right addresses", sources, width, false)?;
        let (left_scores, right_scores) = endpoint_score_rows(
            tape.value(pair_query).expect("pair query exists").data(),
            tape.value(left_grid)
                .expect("left source grid exists")
                .data(),
            tape.value(right_grid)
                .expect("right source grid exists")
                .data(),
            target_index,
            slots,
            width,
            side,
        )?;
        let source_mask: Vec<bool> = (0..side).map(|source| source < target_index).collect();
        let selection = select_pair_sums_from_sources(
            &left_scores,
            &right_scores,
            &source_mask,
            1,
            slots,
            side,
            config.pair_cap,
        )?;
        let selected_scores = tape.constant(vec![slots, selection.k], selection.scores.clone())?;
        let selected_weights = masked_softmax(
            &mut tape,
            "selected weights",
            &Check::Full,
            selected_scores,
            &selection.valid,
        )?;
        let content_data = tape
            .value(content)
            .expect("source contents exist")
            .data()
            .to_vec();
        let pair_read = build_pair_read(
            &mut tape,
            &params,
            &selection,
            &content_data,
            side,
            slots,
            width,
            selected_weights,
        )?;
        let pair_gate = build_pair_gate(&mut tape, &params, input, state.active_state, config)?;
        (selection, pair_read, pair_gate)
    } else {
        let source_mask: Vec<bool> = (0..side).map(|source| source < target_index).collect();
        let zeros = vec![0.0; slots * side];
        let selection = select_pair_sums_from_sources(
            &zeros,
            &zeros,
            &source_mask,
            1,
            slots,
            side,
            config.pair_cap,
        )?;
        let pair_read = tape.constant(vec![slots, width], vec![0.0; slots * width])?;
        let pair_gate = tape.constant(vec![slots, 1], vec![0.0; slots])?;
        (selection, pair_read, pair_gate)
    };

    let one_minus_gate = affine(&mut tape, "mixed read", &Check::Full, pair_gate, -1.0, 1.0)?;
    let position_part = broadcast_mul(
        &mut tape,
        "mixed read",
        &Check::Full,
        one_minus_gate,
        position_read,
    )?;
    let pair_part = broadcast_mul(&mut tape, "mixed read", &Check::Full, pair_gate, pair_read)?;
    let read = add(
        &mut tape,
        "mixed read",
        &Check::Full,
        position_part,
        pair_part,
    )?;

    let output = finish_target(&mut tape, &params, input, state.active_state, read, config)?;
    let output = tape
        .value(output)
        .expect("incremental core output exists")
        .data()
        .to_vec();
    Ok(LastTarget { output, selection })
}

pub(crate) struct TargetState {
    active_state: NodeId,
    pub(crate) position_query: NodeId,
}

fn parameter_leaves(
    tape: &mut Tape,
    parameter_cache: &CoreParameterCache,
) -> Result<BTreeMap<String, NodeId>> {
    let mut params = BTreeMap::new();
    for name in CORE_PARAM_ORDER {
        let tensor = &parameter_cache.tensors[name];
        let id = tape.leaf_shared(name, &Check::None, Arc::clone(tensor))?;
        params.insert(name.to_owned(), id);
    }
    Ok(params)
}

fn ensure_address_content(
    tape: &mut Tape,
    params: &BTreeMap<String, NodeId>,
    sources: &mut [SourceRow],
    width: usize,
) -> Result<()> {
    let missing: Vec<usize> = sources
        .iter()
        .enumerate()
        .filter_map(|(index, row)| row.address.is_none().then_some(index))
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    let input_width = sources[missing[0]].input.len();
    let mut inputs = Vec::with_capacity(missing.len() * input_width);
    for &index in &missing {
        inputs.extend_from_slice(&sources[index].input);
    }
    let input = tape.leaf(
        "source tokens",
        &Check::Full,
        vec![missing.len(), input_width],
        inputs,
    )?;
    let addresses = linear(
        tape,
        "address projection",
        &Check::Full,
        input,
        params["address.weight"],
        None,
    )?;
    let address_rows = tape.value(addresses).expect("address rows exist").data();
    for (row, &index) in missing.iter().enumerate() {
        sources[index].address = Some(address_rows[row * width..(row + 1) * width].to_vec());
    }
    let contents = linear(
        tape,
        "content projection",
        &Check::Full,
        input,
        params["content.weight"],
        None,
    )?;
    let content_rows = tape.value(contents).expect("content rows exist").data();
    for (row, &index) in missing.iter().enumerate() {
        sources[index].content = Some(content_rows[row * width..(row + 1) * width].to_vec());
    }
    Ok(())
}

fn ensure_role_addresses(
    tape: &mut Tape,
    params: &BTreeMap<String, NodeId>,
    sources: &mut [SourceRow],
    width: usize,
) -> Result<()> {
    let missing_left: Vec<usize> = sources
        .iter()
        .enumerate()
        .filter_map(|(index, row)| row.left_address.is_none().then_some(index))
        .collect();
    if missing_left.is_empty() {
        return Ok(());
    }
    let mut addresses = Vec::with_capacity(missing_left.len() * width);
    for &index in &missing_left {
        addresses.extend_from_slice(
            sources[index]
                .address
                .as_deref()
                .expect("address projections are ensured before role projections"),
        );
    }
    let address = tape.leaf(
        "left-role source addresses",
        &Check::Full,
        vec![missing_left.len(), width],
        addresses.clone(),
    )?;
    let left = linear(
        tape,
        "left-role address projection",
        &Check::Full,
        address,
        params["pair_left_address.weight"],
        None,
    )?;
    let left_values = tape
        .value(left)
        .expect("left role projection exists")
        .data();
    for (row, &index) in missing_left.iter().enumerate() {
        sources[index].left_address = Some(left_values[row * width..(row + 1) * width].to_vec());
    }

    let address = tape.leaf(
        "right-role source addresses",
        &Check::Full,
        vec![missing_left.len(), width],
        addresses,
    )?;
    let right = linear(
        tape,
        "right-role address projection",
        &Check::Full,
        address,
        params["pair_right_address.weight"],
        None,
    )?;
    let right_values = tape
        .value(right)
        .expect("right role projection exists")
        .data();
    for (row, &index) in missing_left.iter().enumerate() {
        sources[index].right_address = Some(right_values[row * width..(row + 1) * width].to_vec());
    }
    Ok(())
}

fn source_grid(
    tape: &mut Tape,
    label: &str,
    sources: &[SourceRow],
    width: usize,
    use_content: bool,
) -> Result<NodeId> {
    let mut values = Vec::with_capacity((sources.len() + 1) * width);
    for source in sources {
        values.extend_from_slice(if use_content {
            source
                .content
                .as_deref()
                .expect("content projections are ensured before source grid")
        } else {
            source
                .address
                .as_deref()
                .expect("address projections are ensured before source grid")
        });
    }
    values.extend(std::iter::repeat_n(0.0, width));
    let id = tape.leaf(label, &Check::Full, vec![sources.len() + 1, width], values)?;
    Ok(id)
}

fn source_grid_from_role(
    tape: &mut Tape,
    label: &str,
    sources: &[SourceRow],
    width: usize,
    left: bool,
) -> Result<NodeId> {
    let mut values = Vec::with_capacity((sources.len() + 1) * width);
    for source in sources {
        values.extend_from_slice(if left {
            source
                .left_address
                .as_deref()
                .expect("left role projections are ensured before scoring")
        } else {
            source
                .right_address
                .as_deref()
                .expect("right role projections are ensured before scoring")
        });
    }
    values.extend(std::iter::repeat_n(0.0, width));
    tape.leaf(label, &Check::Full, vec![sources.len() + 1, width], values)
}

pub(crate) fn build_target_state(
    tape: &mut Tape,
    params: &BTreeMap<String, NodeId>,
    input: NodeId,
    width: usize,
    slots: usize,
) -> Result<TargetState> {
    let batch = tape.node_shape(input)[0];
    let init_pre = linear(
        tape,
        "slot initialization projection",
        &Check::Full,
        input,
        params["init_target.weight"],
        Some(params["init_target.bias"]),
    )?;
    let init_pre = reshape(
        tape,
        "slot initialization projection",
        &Check::Full,
        init_pre,
        vec![batch, 1, width],
    )?;
    let init_sum = broadcast_add(
        tape,
        "slot initialization sum",
        &Check::Full,
        init_pre,
        params["slot_ids"],
    )?;
    let active_state = tanh(tape, "initialized slot state", &Check::Full, init_sum)?;

    let query_x = linear(
        tape,
        "position query input projection",
        &Check::Full,
        input,
        params["position_query_x.weight"],
        None,
    )?;
    let query_x = reshape(
        tape,
        "position query input projection",
        &Check::Full,
        query_x,
        vec![batch, 1, width],
    )?;
    let state_rows = reshape(
        tape,
        "position query state projection",
        &Check::Full,
        active_state,
        vec![batch * slots, width],
    )?;
    let query_state = linear(
        tape,
        "position query state projection",
        &Check::Full,
        state_rows,
        params["position_query_state.weight"],
        None,
    )?;
    let query_state = reshape(
        tape,
        "position query state projection",
        &Check::Full,
        query_state,
        vec![batch, slots, width],
    )?;
    let position_query = broadcast_add(
        tape,
        "position query sum",
        &Check::Full,
        query_x,
        query_state,
    )?;
    Ok(TargetState {
        active_state,
        position_query,
    })
}

fn position_read_last(
    query: &[f64],
    address: &[f64],
    content: &[f64],
    target: usize,
    slots: usize,
    width: usize,
    side: usize,
) -> Result<Vec<f64>> {
    let mut scores = vec![0.0; side];
    let row_mask: Vec<bool> = (0..side).map(|source| source < target).collect();
    let mut output = vec![0.0; slots * width];
    let scale = math::inv_sqrt(width);
    for slot in 0..slots {
        scores.fill(0.0);
        for source in 0..target {
            let mut dot = 0.0;
            let query_offset = slot * width;
            let source_offset = source * width;
            for dimension in 0..width {
                let product = query[query_offset + dimension] * address[source_offset + dimension];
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
        let weights = math::masked_softmax_forward(&scores, &row_mask, 1, side)?;
        for dimension in 0..width {
            let mut sum = 0.0;
            for source in 0..side {
                let content_offset = source * width + dimension;
                sum += weights[source] * content[content_offset];
            }
            if !sum.is_finite() {
                return Err(Error::NonFinite("position read".to_owned()));
            }
            output[slot * width + dimension] = sum;
        }
    }
    Ok(output)
}

fn build_pair_query(
    tape: &mut Tape,
    params: &BTreeMap<String, NodeId>,
    input: NodeId,
    active_state: NodeId,
    config: &LmConfig,
) -> Result<NodeId> {
    let slots = config.slots;
    let width = config.width;
    let query_x = linear(
        tape,
        "pair query input projection",
        &Check::Full,
        input,
        params["pair_query_x.weight"],
        None,
    )?;
    let query_x = reshape(
        tape,
        "pair query input projection",
        &Check::Full,
        query_x,
        vec![1, 1, width],
    )?;
    let state_rows = reshape(
        tape,
        "pair query state projection",
        &Check::Full,
        active_state,
        vec![slots, width],
    )?;
    let query_state = linear(
        tape,
        "pair query state projection",
        &Check::Full,
        state_rows,
        params["pair_query_state.weight"],
        None,
    )?;
    let query_state = reshape(
        tape,
        "pair query state projection",
        &Check::Full,
        query_state,
        vec![1, slots, width],
    )?;
    broadcast_add(tape, "pair query sum", &Check::Full, query_x, query_state)
}

fn endpoint_score_rows(
    query: &[f64],
    left: &[f64],
    right: &[f64],
    target: usize,
    slots: usize,
    width: usize,
    side: usize,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let mut left_scores = vec![0.0; slots * side];
    let mut right_scores = vec![0.0; slots * side];
    for (role, addresses, scores) in [
        ("left", left, &mut left_scores),
        ("right", right, &mut right_scores),
    ] {
        for source in 0..target {
            for slot in 0..slots {
                let mut dot = 0.0;
                for dimension in 0..width {
                    let product =
                        query[slot * width + dimension] * addresses[source * width + dimension];
                    if !product.is_finite() {
                        return Err(Error::NonFinite(format!("{role} proposal products")));
                    }
                    dot += product;
                }
                if !dot.is_finite() {
                    return Err(Error::NonFinite(format!("{role} proposal endpoint scores")));
                }
                scores[slot * side + source] = dot;
            }
        }
    }
    Ok((left_scores, right_scores))
}

fn build_pair_read(
    tape: &mut Tape,
    params: &BTreeMap<String, NodeId>,
    selection: &Selection,
    content: &[f64],
    side: usize,
    slots: usize,
    width: usize,
    selected_weights: NodeId,
) -> Result<NodeId> {
    let k = selection.k;
    let valid_rows: Vec<usize> = selection
        .valid
        .iter()
        .enumerate()
        .filter_map(|(index, valid)| valid.then_some(index))
        .collect();
    if valid_rows.is_empty() {
        return tape.constant(vec![slots, width], vec![0.0; slots * width]);
    }

    let mut selected_weights_flat = Vec::with_capacity(valid_rows.len());
    let selected_weights_data = tape
        .value(selected_weights)
        .expect("selected weights exist")
        .data();
    for &row in &valid_rows {
        selected_weights_flat.push(selected_weights_data[row]);
    }

    // Keep the same concatenate order and layer operators as build.rs. Pair
    // content and role vectors are expanded by selecting rows in left/right
    // order, then the two role additions form the MLP input.
    let mut left_values = Vec::with_capacity(valid_rows.len() * width);
    let mut right_values = Vec::with_capacity(valid_rows.len() * width);
    for &row in &valid_rows {
        let flat_pair = selection.indices[row] as usize;
        let left_index = flat_pair / side;
        let right_index = flat_pair % side;
        left_values.extend_from_slice(&content[left_index * width..(left_index + 1) * width]);
        right_values.extend_from_slice(&content[right_index * width..(right_index + 1) * width]);
    }
    let left_content = tape.leaf(
        "selected left content",
        &Check::Full,
        vec![valid_rows.len(), width],
        left_values,
    )?;
    let right_content = tape.leaf(
        "selected right content",
        &Check::Full,
        vec![valid_rows.len(), width],
        right_values,
    )?;
    let left_role = broadcast_add(
        tape,
        "pair value pre-activation",
        &Check::Full,
        left_content,
        params["pair_left_role"],
    )?;
    let right_role = broadcast_add(
        tape,
        "pair value pre-activation",
        &Check::Full,
        right_content,
        params["pair_right_role"],
    )?;
    let ordered = concat_last(
        tape,
        "pair value pre-activation",
        &Check::Full,
        left_role,
        right_role,
    )?;
    let hidden = linear(
        tape,
        "pair value pre-activation",
        &Check::Full,
        ordered,
        params["pair_value.0.weight"],
        Some(params["pair_value.0.bias"]),
    )?;
    let hidden = gelu(tape, "pair value activation", &Check::Full, hidden)?;
    let values = linear(
        tape,
        "pair value output",
        &Check::Full,
        hidden,
        params["pair_value.2.weight"],
        Some(params["pair_value.2.bias"]),
    )?;
    let weights = tape.leaf(
        "selected weights",
        &Check::Full,
        vec![selected_weights_flat.len(), 1],
        selected_weights_flat,
    )?;
    let weighted = broadcast_mul(
        tape,
        "weighted selected pair values",
        &Check::Full,
        values,
        weights,
    )?;
    let values = tape
        .value(weighted)
        .expect("weighted pair values exist")
        .data();
    let mut output = vec![0.0; slots * width];
    for (compact, &row) in valid_rows.iter().enumerate() {
        let slot = row / k;
        for dimension in 0..width {
            output[slot * width + dimension] += values[compact * width + dimension];
        }
    }
    tape.constant(vec![slots, width], output)
}

fn build_pair_gate(
    tape: &mut Tape,
    params: &BTreeMap<String, NodeId>,
    input: NodeId,
    active_state: NodeId,
    config: &LmConfig,
) -> Result<NodeId> {
    let width = config.width;
    let slots = config.slots;
    let target_x = reshape(
        tape,
        "read gate projection",
        &Check::Full,
        input,
        vec![1, width],
    )?;
    let target_x = broadcast_to(
        tape,
        "read gate projection",
        &Check::Full,
        target_x,
        vec![slots, width],
    )?;
    let state_rows = reshape(
        tape,
        "pair target states",
        &Check::Full,
        active_state,
        vec![slots, width],
    )?;
    let gate_input = concat_last(
        tape,
        "read gate projection",
        &Check::Full,
        target_x,
        state_rows,
    )?;
    let gate_input = linear(
        tape,
        "read gate projection",
        &Check::Full,
        gate_input,
        params["read_gate.weight"],
        Some(params["read_gate.bias"]),
    )?;
    let gate = sigmoid(tape, "read gate sigmoid", &Check::Full, gate_input)?;
    reshape(tape, "pair gate", &Check::Full, gate, vec![slots, 1])
}

fn finish_target(
    tape: &mut Tape,
    params: &BTreeMap<String, NodeId>,
    input: NodeId,
    active_state: NodeId,
    read: NodeId,
    config: &LmConfig,
) -> Result<NodeId> {
    let width = config.width;
    let slots = config.slots;
    let target_x = reshape(
        tape,
        "write gate projection",
        &Check::Full,
        input,
        vec![1, width],
    )?;
    let target_x = broadcast_to(
        tape,
        "write gate projection",
        &Check::Full,
        target_x,
        vec![slots, width],
    )?;
    let state = reshape(
        tape,
        "write gate projection",
        &Check::Full,
        active_state,
        vec![slots, width],
    )?;
    let write_input = concat_last(tape, "write gate projection", &Check::Full, target_x, state)?;
    let write_input = concat_last(
        tape,
        "write gate projection",
        &Check::Full,
        write_input,
        read,
    )?;
    let write_gate = linear(
        tape,
        "write gate projection",
        &Check::Full,
        write_input,
        params["write_gate.weight"],
        Some(params["write_gate.bias"]),
    )?;
    let write_gate = sigmoid(tape, "write gate sigmoid", &Check::Full, write_gate)?;
    let write_gate = reshape(
        tape,
        "write gate sigmoid",
        &Check::Full,
        write_gate,
        vec![1, slots, width],
    )?;
    let delta = linear(
        tape,
        "write delta projection",
        &Check::Full,
        read,
        params["write_delta.weight"],
        None,
    )?;
    let delta = reshape(
        tape,
        "write delta projection",
        &Check::Full,
        delta,
        vec![1, slots, width],
    )?;
    let gated = mul(tape, "updated slot state", &Check::Full, write_gate, delta)?;
    let candidate_state = add(
        tape,
        "updated slot state",
        &Check::Full,
        active_state,
        gated,
    )?;

    let pool_query = linear(
        tape,
        "pool query projection",
        &Check::Full,
        input,
        params["pool_query.weight"],
        None,
    )?;
    let candidate_rows = reshape(
        tape,
        "pool state projection",
        &Check::Full,
        candidate_state,
        vec![slots, width],
    )?;
    let pool_state = linear(
        tape,
        "pool state projection",
        &Check::Full,
        candidate_rows,
        params["pool_state.weight"],
        None,
    )?;
    let pool_products = broadcast_mul(
        tape,
        "pool score products",
        &Check::Full,
        pool_query,
        pool_state,
    )?;
    let pool_summed = sum_axis(tape, "pool scores", &Check::Full, pool_products, -1)?;
    let pool_scores = scale(
        tape,
        "pool scores",
        &Check::Full,
        pool_summed,
        math::inv_sqrt(width),
    )?;
    let pool_scores = reshape(
        tape,
        "pool scores",
        &Check::Full,
        pool_scores,
        vec![1, slots],
    )?;
    let pool_weights = softmax(tape, "pool weights", &Check::Full, pool_scores)?;

    let read_payload = linear(
        tape,
        "read payload projection",
        &Check::Full,
        read,
        params["read_payload.weight"],
        None,
    )?;
    let candidate_rows = reshape(
        tape,
        "state payload projection",
        &Check::Full,
        candidate_state,
        vec![slots, width],
    )?;
    let state_payload = linear(
        tape,
        "state payload projection",
        &Check::Full,
        candidate_rows,
        params["state_payload.weight"],
        None,
    )?;
    let payload = add(
        tape,
        "slot payload",
        &Check::Full,
        read_payload,
        state_payload,
    )?;
    let pool_weights = reshape(
        tape,
        "pooled payload",
        &Check::Full,
        pool_weights,
        vec![1, slots, 1],
    )?;
    let payload = reshape(
        tape,
        "pooled payload",
        &Check::Full,
        payload,
        vec![1, slots, width],
    )?;
    let weighted = broadcast_mul(tape, "pooled payload", &Check::Full, pool_weights, payload)?;
    let pooled = sum_axis(tape, "pooled payload", &Check::Full, weighted, 1)?;
    let residual = linear(
        tape,
        "residual output projection",
        &Check::Full,
        pooled,
        params["output.weight"],
        None,
    )?;
    add(tape, "output", &Check::Full, input, residual)
}

/// Apply the same chunk-independent FP64 language-model head used by the
/// reference cached path. Exposed to the sibling generation module.
pub(crate) fn project_head(weights: &Weights, hidden: &[f64]) -> Result<Vec<f64>> {
    let head_weight = weights
        .tensor("lm_head.weight")
        .ok_or_else(|| Error::Shape("missing parameter lm_head.weight".into()))?;
    let head_bias = weights
        .tensor("lm_head.bias")
        .ok_or_else(|| Error::Shape("missing parameter lm_head.bias".into()))?;
    let tape = Tape::new();
    let vocab = head_weight.shape().first().copied().unwrap_or(0);
    if head_weight.shape() != [vocab, hidden.len()] || head_bias.shape() != [vocab] {
        return Err(Error::Shape(
            "language-model head has invalid parameter shapes".to_owned(),
        ));
    }
    let values = tape.linear_forward_values(
        hidden,
        head_weight.data(),
        head_bias.data(),
        1,
        hidden.len(),
        vocab,
    )?;
    if !values.iter().all(|value| value.is_finite()) {
        return Err(Error::NonFinite(
            "non-finite valid language-model logits".to_owned(),
        ));
    }
    Ok(values)
}

/// Reconstruct the last row's reference selection from named intermediates.
/// This is used by differential acceptance tests; the production full model
/// intentionally exposes scores but not its discrete index trace.
#[cfg(test)]
pub(crate) fn reference_last_selection(
    config: &LmConfig,
    forward: &crate::lm::LmForward,
    target: usize,
) -> Result<Selection> {
    reference_last_selection_layer(config, forward, target, 1, 0)
}

/// Reconstruct one layer's last-row selection from its named intermediates.
pub(crate) fn reference_last_selection_layer(
    config: &LmConfig,
    forward: &crate::lm::LmForward,
    target: usize,
    layer_count: usize,
    layer: usize,
) -> Result<Selection> {
    if layer_count == 0 || layer >= layer_count {
        return Err(Error::Value(
            "invalid layer index for selection trace".into(),
        ));
    }
    let prefix = if layer_count == 1 {
        "core.".to_owned()
    } else {
        format!("core.layers.{layer}.")
    };
    let side = target + 1;
    let slots = config.slots;
    let width = config.width;
    let query_name = format!("{prefix}pair_query");
    let left_name = format!("{prefix}left_address");
    let right_name = format!("{prefix}right_address");
    let query = forward
        .value(&query_name)
        .ok_or_else(|| Error::Shape(format!("reference forward is missing {query_name}")))?;
    let left = forward
        .value(&left_name)
        .ok_or_else(|| Error::Shape(format!("reference forward is missing {left_name}")))?;
    let right = forward
        .value(&right_name)
        .ok_or_else(|| Error::Shape(format!("reference forward is missing {right_name}")))?;
    let mut left_scores = vec![0.0; slots * side];
    let mut right_scores = vec![0.0; slots * side];
    if target >= 2 {
        for slot in 0..slots {
            let query_offset = (target * slots + slot) * width;
            for source in 0..target {
                for (values, tensor, output) in [
                    (&mut left_scores, left, "left"),
                    (&mut right_scores, right, "right"),
                ] {
                    let mut dot = 0.0;
                    for dimension in 0..width {
                        dot += query.data()[query_offset + dimension]
                            * tensor.data()[source * width + dimension];
                    }
                    if !dot.is_finite() {
                        return Err(Error::NonFinite(format!(
                            "{output} proposal endpoint scores"
                        )));
                    }
                    values[slot * side + source] = dot;
                }
            }
        }
    }
    let source_mask: Vec<bool> = (0..side).map(|source| source < target).collect();
    select_pair_sums_from_sources(
        &left_scores,
        &right_scores,
        &source_mask,
        1,
        slots,
        side,
        config.pair_cap,
    )
}

/// Extract a named valid-prefix tensor as token rows, with shape checks.
pub(crate) fn rows_from_forward(
    forward: &crate::lm::LmForward,
    name: &str,
    rows: usize,
    width: usize,
) -> Result<Vec<Vec<f64>>> {
    let value = forward
        .value(name)
        .ok_or_else(|| Error::Shape(format!("forward is missing {name}")))?;
    if value.shape() != [1, rows, width] {
        return Err(Error::Shape(format!(
            "forward value {name} has shape {:?}, expected [1, {rows}, {width}]",
            value.shape()
        )));
    }
    Ok(value
        .data()
        .chunks_exact(width)
        .map(|row| row.to_vec())
        .collect())
}
