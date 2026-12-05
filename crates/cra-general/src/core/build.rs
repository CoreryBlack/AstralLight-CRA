//! Single-round forward graph construction.
//!
//! [`build`] records one `GeneralCRACore.forward` pass on a [`Tape`] and mirrors
//! `research/general-cra/cra_general/core.py` operation by operation:
//!
//! * source-only projections (`address`, `content`), active-target slot
//!   initialization, and pair-target query projections are evaluated **only**
//!   on the row lists produced by [`Masks`]. Padding, self, and forbidden-future
//!   combinations are never projected, so a legal input cannot fail because a
//!   combination the reference never evaluates would overflow.
//! * position scores (`GatherRows` + `GatherRows` + `BroadcastMul` + `SumAxis` +
//!   `Scale`) and pair endpoint scores use the same edge-only construction.
//!   The ordered pair grid is the masked outer sum `left + right`.
//! * every value is a named tape node with the reference `_check_finite` label,
//!   so the reported error text matches Python (`address projection`,
//!   `slot initialization sum`, `valid softmax shifts`, ...).
//! * `pair_gate` is registered on the scattered/reshaped value
//!   (`core.py:569`), not on the compact sigmoid output, so padding and
//!   non-pair targets are exactly zero.
//!
//! Selection itself (stable top-k ordering) is discrete and lives in
//! [`crate::select`]. The selected scores are then gathered back onto the tape
//! and normalised by a [`masked_softmax`] node, which is why gradients reach
//! `pair_scores` only through the selected slots (exactly like the reference
//! autograd graph).
//!
//! # Division by `sqrt(width)`
//!
//! The reference computes `scores / math.sqrt(width)`. The tape surface has no
//! division operator, so this module uses `Scale(1 / sqrt(width))` as specified
//! by the design; the two differ by at most one unit in the last place, well
//! inside the fixture tolerance.
//!
//! # Parameter leaves
//!
//! [`build`] checks all 27 core parameter tensors for finiteness (relative
//! names, `non-finite values in parameter {name}`) and records them with
//! `Check::None`. The check lives here, not only in `GeneralCra::forward`, so
//! the LM path cannot bypass it by calling the shared builder directly. The
//! returned [`Built::params`] map is keyed by the 27 relative names; the LM
//! layer prefixes them when it assembles its 31-key gradient map.

use std::collections::BTreeMap;

use crate::config::CoreConfig;
use crate::error::{Error, Result};
use crate::masks::Masks;
use crate::math;
use crate::select::{Selection, select};
use crate::tape::ops_elementwise::{
    add, affine, broadcast_add, broadcast_mul, broadcast_to, concat_last, gelu, masked_softmax,
    mul, scale, sigmoid, softmax, tanh,
};
use crate::tape::ops_index::{
    gather_last, gather_rows, permute, reshape, scatter_add_rows, sum_axis,
};
use crate::tape::ops_linear::linear;
use crate::tape::ops_pair::{matmul, outer_add_masked};
use crate::tape::{Check, NodeId, Tape};
use crate::tensor::Mask;
use crate::weights::{CORE_PARAM_ORDER, Weights};

/// Result of one recorded core round.
#[derive(Debug)]
pub(crate) struct Built {
    /// Final residual output node, shape `[B, T, input_width]`.
    pub(crate) output: NodeId,
    /// Registered node names, prefixed with the caller's `prefix`.
    pub(crate) names: BTreeMap<String, NodeId>,
    /// Stable selection trace (indices and valid slots are discrete).
    pub(crate) selection: Selection,
    /// Parameter leaves keyed by the 27 relative core names.
    pub(crate) params: BTreeMap<String, NodeId>,
}

/// Static dimensions of one forward pass.
#[derive(Clone, Copy)]
struct Dims {
    batch: usize,
    tokens: usize,
    slots: usize,
    width: usize,
    input_width: usize,
}

impl Dims {
    fn input_rows(self) -> usize {
        self.batch * self.tokens
    }

    fn pair_rows(self) -> usize {
        self.batch * self.tokens * self.tokens
    }

    fn slot_rows(self) -> usize {
        self.batch * self.tokens * self.slots
    }
}

/// One flattened `(b, t, s)` edge list split into the row indices needed by the
/// compact projections and the flat index used to scatter back to a grid.
struct EdgeRows {
    /// Query row `b * T + t`.
    target: Vec<u32>,
    /// Endpoint row `b * T + s`.
    source: Vec<u32>,
    /// Scatter row `(b * T + t) * T + s`.
    flat: Vec<u32>,
}

impl EdgeRows {
    fn split(rows: &[usize], tokens: usize) -> Result<Self> {
        let mut target = Vec::with_capacity(rows.len());
        let mut source = Vec::with_capacity(rows.len());
        let mut flat = Vec::with_capacity(rows.len());
        for &row in rows {
            let batch = row / (tokens * tokens);
            let target_index = (row / tokens) % tokens;
            let source_index = row % tokens;
            target.push(to_u32(batch * tokens + target_index)?);
            source.push(to_u32(batch * tokens + source_index)?);
            flat.push(to_u32(row)?);
        }
        Ok(Self {
            target,
            source,
            flat,
        })
    }

    fn len(&self) -> usize {
        self.flat.len()
    }
}

/// Slot state / query tensors shared between the pair and write stages.
struct StateBlock {
    /// Compact `[A, S, W]` tanh-initialized active state.
    active_state: NodeId,
    /// `[B, T, S, W]` slot state with exact zeros on inactive targets.
    slot_state: NodeId,
    /// `[B * T, S, W]` row-major view used by gather operators.
    slot_state_flat: NodeId,
    /// `[B, T, S, W]` target-conditioned position query.
    position_query: NodeId,
    /// `[B * T, S, W]` row-major view used by gather operators.
    position_query_flat: NodeId,
}

/// Record one single-round core forward pass.
///
/// `prefix` is empty for a standalone core and `"core."` for the LM integration.
/// `input` is the cleaned `[B, T, input_width]` input node (padding rows are
/// exactly zero). See the module documentation for the check policy.
pub(crate) fn build(
    tape: &mut Tape,
    weights: &Weights,
    prefix: &str,
    config: &CoreConfig,
    input: NodeId,
    mask: &Mask,
    causal: bool,
) -> Result<Built> {
    config.validate()?;

    let input_shape = tape
        .shape(input)
        .ok_or_else(|| Error::Shape(format!("input node {} is not on the tape", input.index())))?
        .to_vec();
    let mask_shape = mask.shape();
    if mask_shape.len() != 2 {
        return Err(Error::Shape(format!(
            "valid must have shape [B, T], got {mask_shape:?}"
        )));
    }
    let dims = Dims {
        batch: mask_shape[0],
        tokens: mask_shape[1],
        slots: config.slots,
        width: config.width,
        input_width: config.input_width,
    };
    if dims.batch == 0 || dims.tokens == 0 {
        return Err(Error::Shape(
            "batch and token dimensions must be positive".to_owned(),
        ));
    }
    if input_shape != [dims.batch, dims.tokens, dims.input_width] {
        return Err(Error::Shape(format!(
            "input must have shape [{}, {}, {}], got {input_shape:?}",
            dims.batch, dims.tokens, dims.input_width
        )));
    }

    // ------------------------------------------------------------------
    // Parameter leaves. Finiteness is checked under the relative name so the
    // message is identical for core and LM calls; the leaves themselves use
    // Check::None because the values have just been validated.
    // ------------------------------------------------------------------
    let mut params: BTreeMap<String, NodeId> = BTreeMap::new();
    for name in CORE_PARAM_ORDER {
        let key = format!("{prefix}{name}");
        let tensor = weights
            .tensor(&key)
            .ok_or_else(|| Error::Shape(format!("missing parameter {key}")))?;
        if !tensor.is_finite() {
            return Err(Error::NonFiniteParam(name.to_owned()));
        }
        let id = tape.leaf(
            name,
            &Check::None,
            tensor.shape().to_vec(),
            tensor.data().to_vec(),
        )?;
        params.insert(name.to_owned(), id);
    }

    let mut names: BTreeMap<String, NodeId> = BTreeMap::new();
    macro_rules! register {
        ($name:literal, $id:expr) => {{
            let key = format!("{}{}", prefix, $name);
            tape.register_name(&key, $id)?;
            names.insert(key, $id);
        }};
    }

    let masks = Masks::build(mask, causal)?;
    let input_flat = reshape(
        tape,
        "clean input rows",
        &Check::Full,
        input,
        vec![dims.input_rows(), dims.input_width],
    )?;

    // ------------------------------------------------------------------
    // Source-only address/content projections (`core.py:336-355`).
    // ------------------------------------------------------------------
    let source_edges = EdgeRows::split(masks.source_rows(), dims.tokens)?;
    let mut source_tokens = source_edges.source.clone();
    source_tokens.sort_unstable();
    source_tokens.dedup();

    let (address, content) = if source_tokens.is_empty() {
        (
            const_zeros(tape, vec![dims.batch, dims.tokens, dims.width])?,
            const_zeros(tape, vec![dims.batch, dims.tokens, dims.width])?,
        )
    } else {
        let source_x = gather_rows(
            tape,
            "source tokens",
            &Check::Full,
            input_flat,
            &source_tokens,
        )?;
        let address_compact = linear(
            tape,
            "address projection",
            &Check::Full,
            source_x,
            params["address.weight"],
            None,
        )?;
        let address_flat = scatter_add_rows(
            tape,
            "address rows",
            &Check::Full,
            address_compact,
            &source_tokens,
            dims.input_rows(),
        )?;
        let address = reshape(
            tape,
            "address",
            &Check::Full,
            address_flat,
            vec![dims.batch, dims.tokens, dims.width],
        )?;

        let content_compact = linear(
            tape,
            "content projection",
            &Check::Full,
            source_x,
            params["content.weight"],
            None,
        )?;
        let content_flat = scatter_add_rows(
            tape,
            "content rows",
            &Check::Full,
            content_compact,
            &source_tokens,
            dims.input_rows(),
        )?;
        let content = reshape(
            tape,
            "content",
            &Check::Full,
            content_flat,
            vec![dims.batch, dims.tokens, dims.width],
        )?;
        (address, content)
    };
    register!("address", address);
    register!("content", content);
    let address_flat = reshape(
        tape,
        "address rows",
        &Check::Full,
        address,
        vec![dims.input_rows(), dims.width],
    )?;
    let content_flat = reshape(
        tape,
        "content rows",
        &Check::Full,
        content,
        vec![dims.input_rows(), dims.width],
    )?;

    // ------------------------------------------------------------------
    // Active targets: slot initialization and position query
    // (`core.py:357-387`).
    // ------------------------------------------------------------------
    let active_rows = to_index_list(masks.active_rows())?;
    let active_count = active_rows.len();
    let state = if active_rows.is_empty() {
        let slot_state = const_zeros(tape, vec![dims.batch, dims.tokens, dims.slots, dims.width])?;
        let slot_state_flat = reshape(
            tape,
            "slot state rows",
            &Check::Full,
            slot_state,
            vec![dims.input_rows(), dims.slots, dims.width],
        )?;
        let position_query =
            const_zeros(tape, vec![dims.batch, dims.tokens, dims.slots, dims.width])?;
        let position_query_flat = reshape(
            tape,
            "position query rows",
            &Check::Full,
            position_query,
            vec![dims.input_rows(), dims.slots, dims.width],
        )?;
        let active_state = const_zeros(tape, vec![0, dims.slots, dims.width])?;
        StateBlock {
            active_state,
            slot_state,
            slot_state_flat,
            position_query,
            position_query_flat,
        }
    } else {
        let active_x = gather_rows(
            tape,
            "active tokens",
            &Check::Full,
            input_flat,
            &active_rows,
        )?;
        let init_pre = linear(
            tape,
            "slot initialization projection",
            &Check::Full,
            active_x,
            params["init_target.weight"],
            Some(params["init_target.bias"]),
        )?;
        let init_pre = reshape(
            tape,
            "slot initialization projection",
            &Check::Full,
            init_pre,
            vec![active_count, 1, dims.width],
        )?;
        let init_sum = broadcast_add(
            tape,
            "slot initialization sum",
            &Check::Full,
            init_pre,
            params["slot_ids"],
        )?;
        let active_state = tanh(tape, "initialized slot state", &Check::Full, init_sum)?;

        let slot_state_flat = scatter_add_rows(
            tape,
            "slot state rows",
            &Check::Full,
            active_state,
            &active_rows,
            dims.input_rows(),
        )?;
        let slot_state = reshape(
            tape,
            "slot state",
            &Check::Full,
            slot_state_flat,
            vec![dims.batch, dims.tokens, dims.slots, dims.width],
        )?;

        let query_x = linear(
            tape,
            "position query input projection",
            &Check::Full,
            active_x,
            params["position_query_x.weight"],
            None,
        )?;
        let query_x = reshape(
            tape,
            "position query input projection",
            &Check::Full,
            query_x,
            vec![active_count, 1, dims.width],
        )?;
        let query_state_input = reshape(
            tape,
            "position query state projection",
            &Check::Full,
            active_state,
            vec![active_count * dims.slots, dims.width],
        )?;
        let query_state = linear(
            tape,
            "position query state projection",
            &Check::Full,
            query_state_input,
            params["position_query_state.weight"],
            None,
        )?;
        let query_state = reshape(
            tape,
            "position query state projection",
            &Check::Full,
            query_state,
            vec![active_count, dims.slots, dims.width],
        )?;
        let active_query = broadcast_add(
            tape,
            "position query sum",
            &Check::Full,
            query_x,
            query_state,
        )?;

        let position_query_flat = scatter_add_rows(
            tape,
            "position query rows",
            &Check::Full,
            active_query,
            &active_rows,
            dims.input_rows(),
        )?;
        let position_query = reshape(
            tape,
            "position query",
            &Check::Full,
            position_query_flat,
            vec![dims.batch, dims.tokens, dims.slots, dims.width],
        )?;
        StateBlock {
            active_state,
            slot_state,
            slot_state_flat,
            position_query,
            position_query_flat,
        }
    };
    register!("slot_state", state.slot_state);
    register!("position_query", state.position_query);

    // ------------------------------------------------------------------
    // Edge-only position scores and read (`core.py:389-417`).
    // ------------------------------------------------------------------
    let position_scores = if source_edges.len() == 0 {
        const_zeros(tape, vec![dims.batch, dims.tokens, dims.slots, dims.tokens])?
    } else {
        let query_edges = gather_rows(
            tape,
            "position query edges",
            &Check::Full,
            state.position_query_flat,
            &source_edges.target,
        )?;
        let address_edges = gather_rows(
            tape,
            "position address edges",
            &Check::Full,
            address_flat,
            &source_edges.source,
        )?;
        let address_edges = reshape(
            tape,
            "position address edges",
            &Check::Full,
            address_edges,
            vec![source_edges.len(), 1, dims.width],
        )?;
        let products = broadcast_mul(
            tape,
            "position score products",
            &Check::Full,
            query_edges,
            address_edges,
        )?;
        let summed = sum_axis(tape, "position edge scores", &Check::Full, products, -1)?;
        let edge_scores = scale(
            tape,
            "position edge scores",
            &Check::Full,
            summed,
            math::inv_sqrt(dims.width),
        )?;
        let rows = scatter_add_rows(
            tape,
            "position score rows",
            &Check::Full,
            edge_scores,
            &source_edges.flat,
            dims.pair_rows(),
        )?;
        let grid = reshape(
            tape,
            "position scores",
            &Check::Full,
            rows,
            vec![dims.batch, dims.tokens, dims.tokens, dims.slots],
        )?;
        permute(
            tape,
            "position scores",
            &Check::Full,
            grid,
            vec![0, 1, 3, 2],
        )?
    };
    register!("position_scores", position_scores);
    let expanded_source_mask = expand_source_mask(
        masks.source_mask().data(),
        dims.batch,
        dims.tokens,
        dims.slots,
    )?;
    let position_weights = masked_softmax(
        tape,
        "position weights",
        &Check::Full,
        position_scores,
        &expanded_source_mask,
    )?;
    register!("position_weights", position_weights);
    let position_weights_rows = reshape(
        tape,
        "position read rows",
        &Check::Full,
        position_weights,
        vec![dims.batch, dims.tokens * dims.slots, dims.tokens],
    )?;
    let position_read = matmul(
        tape,
        "position read",
        &Check::Full,
        position_weights_rows,
        content,
    )?;
    let position_read = reshape(
        tape,
        "position read",
        &Check::Full,
        position_read,
        vec![dims.batch, dims.tokens, dims.slots, dims.width],
    )?;
    register!("position_read", position_read);

    // ------------------------------------------------------------------
    // Pair-target query (`core.py:419-441`).
    // ------------------------------------------------------------------
    let pair_targets = to_index_list(masks.pair_target_rows())?;
    let pair_target_count = pair_targets.len();
    let pair_query_flat = if pair_targets.is_empty() {
        let zeros = const_zeros(tape, vec![dims.batch, dims.tokens, dims.slots, dims.width])?;
        reshape(
            tape,
            "pair query rows",
            &Check::Full,
            zeros,
            vec![dims.input_rows(), dims.slots, dims.width],
        )?
    } else {
        let target_x = gather_rows(
            tape,
            "pair target tokens",
            &Check::Full,
            input_flat,
            &pair_targets,
        )?;
        let query_x = linear(
            tape,
            "pair query input projection",
            &Check::Full,
            target_x,
            params["pair_query_x.weight"],
            None,
        )?;
        let query_x = reshape(
            tape,
            "pair query input projection",
            &Check::Full,
            query_x,
            vec![pair_target_count, 1, dims.width],
        )?;
        let target_state = gather_rows(
            tape,
            "pair target states",
            &Check::Full,
            state.slot_state_flat,
            &pair_targets,
        )?;
        let state_input = reshape(
            tape,
            "pair query state projection",
            &Check::Full,
            target_state,
            vec![pair_target_count * dims.slots, dims.width],
        )?;
        let query_state = linear(
            tape,
            "pair query state projection",
            &Check::Full,
            state_input,
            params["pair_query_state.weight"],
            None,
        )?;
        let query_state = reshape(
            tape,
            "pair query state projection",
            &Check::Full,
            query_state,
            vec![pair_target_count, dims.slots, dims.width],
        )?;
        let active_query =
            broadcast_add(tape, "pair query sum", &Check::Full, query_x, query_state)?;
        scatter_add_rows(
            tape,
            "pair query rows",
            &Check::Full,
            active_query,
            &pair_targets,
            dims.input_rows(),
        )?
    };
    let pair_query = reshape(
        tape,
        "pair query",
        &Check::Full,
        pair_query_flat,
        vec![dims.batch, dims.tokens, dims.slots, dims.width],
    )?;
    register!("pair_query", pair_query);

    // ------------------------------------------------------------------
    // Left/right role address projections (`core.py:443-469`).
    // ------------------------------------------------------------------
    let left_edges = EdgeRows::split(masks.left_endpoint_rows(), dims.tokens)?;
    let left_address_flat = endpoint_address(
        tape,
        "left-role address projection",
        &left_edges,
        address_flat,
        params["pair_left_address.weight"],
        dims,
    )?;
    let left_address = reshape(
        tape,
        "left address",
        &Check::Full,
        left_address_flat,
        vec![dims.batch, dims.tokens, dims.width],
    )?;
    register!("left_address", left_address);

    let right_edges = EdgeRows::split(masks.right_endpoint_rows(), dims.tokens)?;
    let right_address_flat = endpoint_address(
        tape,
        "right-role address projection",
        &right_edges,
        address_flat,
        params["pair_right_address.weight"],
        dims,
    )?;
    let right_address = reshape(
        tape,
        "right address",
        &Check::Full,
        right_address_flat,
        vec![dims.batch, dims.tokens, dims.width],
    )?;
    register!("right_address", right_address);

    // ------------------------------------------------------------------
    // Ordered pair scores (`core.py:471-501`).
    // ------------------------------------------------------------------
    let expanded_pair_mask = expand_pair_mask(
        masks.pair_mask().data(),
        dims.batch,
        dims.tokens,
        dims.slots,
    )?;
    let pair_scores = if pair_targets.is_empty() {
        const_zeros(
            tape,
            vec![
                dims.batch,
                dims.tokens,
                dims.slots,
                dims.tokens,
                dims.tokens,
            ],
        )?
    } else {
        let left_scores = endpoint_scores(
            tape,
            "left",
            &left_edges,
            pair_query_flat,
            left_address_flat,
            dims,
        )?;
        let right_scores = endpoint_scores(
            tape,
            "right",
            &right_edges,
            pair_query_flat,
            right_address_flat,
            dims,
        )?;
        outer_add_masked(
            tape,
            "pair scores",
            &Check::Full,
            left_scores,
            right_scores,
            &expanded_pair_mask,
        )?
    };
    register!("pair_scores", pair_scores);

    // ------------------------------------------------------------------
    // Stable selection; the gathered scores feed a masked softmax so the
    // gradient reaches `pair_scores` only through the selected slots, matching
    // the reference autograd graph (`core.py:503-545`).
    // ------------------------------------------------------------------
    let slot_rows = dims.slot_rows();
    let candidate_count = dims.tokens * dims.tokens;
    let pair_grid = tape
        .value(pair_scores)
        .ok_or_else(|| Error::Shape("pair scores node is not on the tape".to_owned()))?
        .data()
        .to_vec();
    let selection = select(
        &pair_grid,
        &expanded_pair_mask,
        slot_rows,
        candidate_count,
        config.pair_cap,
    )?;
    let k = selection.k;
    let pair_score_rows = reshape(
        tape,
        "pair score rows",
        &Check::Full,
        pair_scores,
        vec![slot_rows, candidate_count],
    )?;
    let selected_flat = gather_last(
        tape,
        "selected scores",
        &Check::Full,
        pair_score_rows,
        &selection.indices,
        k,
    )?;
    let selected_scores = reshape(
        tape,
        "selected scores",
        &Check::Full,
        selected_flat,
        vec![dims.batch, dims.tokens, dims.slots, k],
    )?;
    register!("selected_scores", selected_scores);
    let selected_weights = masked_softmax(
        tape,
        "selected weights",
        &Check::Full,
        selected_scores,
        &selection.valid,
    )?;
    register!("selected_weights", selected_weights);

    // ------------------------------------------------------------------
    // Pair values for valid selected slots only (`core.py:507-545`), then the
    // weighted scatter into `pair_read`.
    // ------------------------------------------------------------------
    let valid_rows = to_valid_rows(&selection.valid)?;
    let pair_read = if valid_rows.is_empty() {
        const_zeros(tape, vec![dims.batch, dims.tokens, dims.slots, dims.width])?
    } else {
        let per_batch = dims.tokens * dims.slots * k;
        let mut left_rows = Vec::with_capacity(valid_rows.len());
        let mut right_rows = Vec::with_capacity(valid_rows.len());
        let mut read_rows = Vec::with_capacity(valid_rows.len());
        for &row in &valid_rows {
            let index = row as usize;
            let batch = index / per_batch;
            let target = (index / (dims.slots * k)) % dims.tokens;
            let slot = (index / k) % dims.slots;
            let flat_pair = selection.indices[index] as usize;
            let left = flat_pair / dims.tokens;
            let right = flat_pair % dims.tokens;
            left_rows.push(to_u32(batch * dims.tokens + left)?);
            right_rows.push(to_u32(batch * dims.tokens + right)?);
            read_rows.push(to_u32((batch * dims.tokens + target) * dims.slots + slot)?);
        }
        let left_content = gather_rows(
            tape,
            "selected left content",
            &Check::Full,
            content_flat,
            &left_rows,
        )?;
        let right_content = gather_rows(
            tape,
            "selected right content",
            &Check::Full,
            content_flat,
            &right_rows,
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

        // Gather the selected weights for the same compact rows; gradients
        // scatter back into the `selected_weights` node.
        let weight_rows = reshape(
            tape,
            "selected weight rows",
            &Check::Full,
            selected_weights,
            vec![slot_rows * k, 1],
        )?;
        let weight_rows = gather_rows(
            tape,
            "selected weights",
            &Check::Full,
            weight_rows,
            &valid_rows,
        )?;
        let weighted = broadcast_mul(
            tape,
            "weighted selected pair values",
            &Check::Full,
            values,
            weight_rows,
        )?;
        let read_rows = scatter_add_rows(
            tape,
            "pair read rows",
            &Check::Full,
            weighted,
            &read_rows,
            slot_rows,
        )?;
        reshape(
            tape,
            "pair read",
            &Check::Full,
            read_rows,
            vec![dims.batch, dims.tokens, dims.slots, dims.width],
        )?
    };
    register!("pair_read", pair_read);

    // ------------------------------------------------------------------
    // Read gate and mixed read (`core.py:547-571`). `pair_gate` is registered
    // on the scattered `[B, T, S, 1]` value, so non-pair targets stay exact 0.
    // ------------------------------------------------------------------
    let pair_gate = if pair_targets.is_empty() {
        const_zeros(tape, vec![dims.batch, dims.tokens, dims.slots, 1])?
    } else {
        let target_x = gather_rows(
            tape,
            "pair target tokens",
            &Check::Full,
            input_flat,
            &pair_targets,
        )?;
        let target_x = reshape(
            tape,
            "read gate projection",
            &Check::Full,
            target_x,
            vec![pair_target_count, 1, dims.input_width],
        )?;
        let target_x = broadcast_to(
            tape,
            "read gate projection",
            &Check::Full,
            target_x,
            vec![pair_target_count, dims.slots, dims.input_width],
        )?;
        let target_state = gather_rows(
            tape,
            "pair target states",
            &Check::Full,
            state.slot_state_flat,
            &pair_targets,
        )?;
        let gate_input = concat_last(
            tape,
            "read gate projection",
            &Check::Full,
            target_x,
            target_state,
        )?;
        let gate_input = reshape(
            tape,
            "read gate projection",
            &Check::Full,
            gate_input,
            vec![
                pair_target_count * dims.slots,
                dims.input_width + dims.width,
            ],
        )?;
        let gate_logits = linear(
            tape,
            "read gate projection",
            &Check::Full,
            gate_input,
            params["read_gate.weight"],
            Some(params["read_gate.bias"]),
        )?;
        let gate_logits = reshape(
            tape,
            "read gate projection",
            &Check::Full,
            gate_logits,
            vec![pair_target_count, dims.slots, 1],
        )?;
        register!("read_gate", gate_logits);
        let gate_values = sigmoid(tape, "read gate sigmoid", &Check::Full, gate_logits)?;
        let gate_rows = reshape(
            tape,
            "pair gate rows",
            &Check::Full,
            gate_values,
            vec![pair_target_count, dims.slots],
        )?;
        let gate_flat = scatter_add_rows(
            tape,
            "pair gate rows",
            &Check::Full,
            gate_rows,
            &pair_targets,
            dims.input_rows(),
        )?;
        reshape(
            tape,
            "pair_gate",
            &Check::Full,
            gate_flat,
            vec![dims.batch, dims.tokens, dims.slots, 1],
        )?
    };
    register!("pair_gate", pair_gate);

    let one_minus_gate = affine(tape, "mixed read", &Check::Full, pair_gate, -1.0, 1.0)?;
    let position_part = broadcast_mul(
        tape,
        "mixed read",
        &Check::Full,
        one_minus_gate,
        position_read,
    )?;
    let pair_part = broadcast_mul(tape, "mixed read", &Check::Full, pair_gate, pair_read)?;
    let read = add(tape, "mixed read", &Check::Full, position_part, pair_part)?;
    register!("read", read);
    let read_flat = reshape(
        tape,
        "read rows",
        &Check::Full,
        read,
        vec![dims.input_rows(), dims.slots, dims.width],
    )?;

    // ------------------------------------------------------------------
    // Write gate, pooling, payload, residual (`core.py:573-630`).
    // ------------------------------------------------------------------
    let residual = if active_rows.is_empty() {
        // The reference still materializes `pool_weights` for an all-padding
        // batch; it is the empty compact `[0, slots]` selection because no
        // target row is active. Registers the node so node-level parity and
        // `Forward::value` see the same names for every legal input.
        let empty_pool_weights = const_zeros(tape, vec![0, dims.slots])?;
        register!("pool_weights", empty_pool_weights);
        const_zeros(tape, vec![dims.batch, dims.tokens, dims.input_width])?
    } else {
        let active_read = gather_rows(tape, "active reads", &Check::Full, read_flat, &active_rows)?;
        let active_x = gather_rows(
            tape,
            "active tokens",
            &Check::Full,
            input_flat,
            &active_rows,
        )?;
        let expanded_x = reshape(
            tape,
            "write gate projection",
            &Check::Full,
            active_x,
            vec![active_count, 1, dims.input_width],
        )?;
        let expanded_x = broadcast_to(
            tape,
            "write gate projection",
            &Check::Full,
            expanded_x,
            vec![active_count, dims.slots, dims.input_width],
        )?;
        let write_input = concat_last(
            tape,
            "write gate projection",
            &Check::Full,
            expanded_x,
            state.active_state,
        )?;
        let write_input = concat_last(
            tape,
            "write gate projection",
            &Check::Full,
            write_input,
            active_read,
        )?;
        let write_input = reshape(
            tape,
            "write gate projection",
            &Check::Full,
            write_input,
            vec![active_count * dims.slots, dims.input_width + 2 * dims.width],
        )?;
        let write_logits = linear(
            tape,
            "write gate projection",
            &Check::Full,
            write_input,
            params["write_gate.weight"],
            Some(params["write_gate.bias"]),
        )?;
        let write_logits = reshape(
            tape,
            "write gate projection",
            &Check::Full,
            write_logits,
            vec![active_count, dims.slots, dims.width],
        )?;
        let write_gate = sigmoid(tape, "write gate sigmoid", &Check::Full, write_logits)?;

        let read_rows = reshape(
            tape,
            "write delta projection",
            &Check::Full,
            active_read,
            vec![active_count * dims.slots, dims.width],
        )?;
        let delta = linear(
            tape,
            "write delta projection",
            &Check::Full,
            read_rows,
            params["write_delta.weight"],
            None,
        )?;
        let delta = reshape(
            tape,
            "write delta projection",
            &Check::Full,
            delta,
            vec![active_count, dims.slots, dims.width],
        )?;
        let gated = mul(tape, "updated slot state", &Check::Full, write_gate, delta)?;
        let candidate_state = add(
            tape,
            "updated slot state",
            &Check::Full,
            state.active_state,
            gated,
        )?;
        register!("candidate_state", candidate_state);

        let pool_query = linear(
            tape,
            "pool query projection",
            &Check::Full,
            active_x,
            params["pool_query.weight"],
            None,
        )?;
        let pool_query = reshape(
            tape,
            "pool query projection",
            &Check::Full,
            pool_query,
            vec![active_count, 1, dims.width],
        )?;
        let candidate_rows = reshape(
            tape,
            "pool state projection",
            &Check::Full,
            candidate_state,
            vec![active_count * dims.slots, dims.width],
        )?;
        let pool_state = linear(
            tape,
            "pool state projection",
            &Check::Full,
            candidate_rows,
            params["pool_state.weight"],
            None,
        )?;
        let pool_state = reshape(
            tape,
            "pool state projection",
            &Check::Full,
            pool_state,
            vec![active_count, dims.slots, dims.width],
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
            math::inv_sqrt(dims.width),
        )?;
        let pool_weights = softmax(tape, "pool weights", &Check::Full, pool_scores)?;
        register!("pool_weights", pool_weights);

        let read_rows = reshape(
            tape,
            "read payload projection",
            &Check::Full,
            active_read,
            vec![active_count * dims.slots, dims.width],
        )?;
        let read_payload = linear(
            tape,
            "read payload projection",
            &Check::Full,
            read_rows,
            params["read_payload.weight"],
            None,
        )?;
        let read_payload = reshape(
            tape,
            "read payload projection",
            &Check::Full,
            read_payload,
            vec![active_count, dims.slots, dims.width],
        )?;
        let candidate_rows = reshape(
            tape,
            "state payload projection",
            &Check::Full,
            candidate_state,
            vec![active_count * dims.slots, dims.width],
        )?;
        let state_payload = linear(
            tape,
            "state payload projection",
            &Check::Full,
            candidate_rows,
            params["state_payload.weight"],
            None,
        )?;
        let state_payload = reshape(
            tape,
            "state payload projection",
            &Check::Full,
            state_payload,
            vec![active_count, dims.slots, dims.width],
        )?;
        let payload = add(
            tape,
            "slot payload",
            &Check::Full,
            read_payload,
            state_payload,
        )?;
        register!("payload", payload);

        let pooled_weights = reshape(
            tape,
            "pooled payload",
            &Check::Full,
            pool_weights,
            vec![active_count, dims.slots, 1],
        )?;
        let weighted = broadcast_mul(
            tape,
            "pooled payload",
            &Check::Full,
            pooled_weights,
            payload,
        )?;
        let pooled = sum_axis(tape, "pooled payload", &Check::Full, weighted, 1)?;
        register!("pooled", pooled);
        let residual_active = linear(
            tape,
            "residual output projection",
            &Check::Full,
            pooled,
            params["output.weight"],
            None,
        )?;
        let residual_flat = scatter_add_rows(
            tape,
            "residual rows",
            &Check::Full,
            residual_active,
            &active_rows,
            dims.input_rows(),
        )?;
        reshape(
            tape,
            "residual",
            &Check::Full,
            residual_flat,
            vec![dims.batch, dims.tokens, dims.input_width],
        )?
    };
    register!("residual", residual);

    let output = add(tape, "output", &Check::Full, input, residual)?;
    register!("output", output);

    Ok(Built {
        output,
        names,
        selection,
        params,
    })
}

/// Compact endpoint projection for the left or right role.
fn endpoint_address(
    tape: &mut Tape,
    label: &str,
    edges: &EdgeRows,
    address: NodeId,
    weight: NodeId,
    dims: Dims,
) -> Result<NodeId> {
    if edges.len() == 0 {
        let zeros = const_zeros(tape, vec![dims.input_rows(), dims.width])?;
        return Ok(zeros);
    }
    // The reference projects each endpoint token once (`pairs_by_endpoint`
    // collapses the target axis) and scatters the result onto `[B * T, W]`.
    let mut endpoint_tokens = edges.source.clone();
    endpoint_tokens.sort_unstable();
    endpoint_tokens.dedup();
    let endpoint_address = gather_rows(tape, label, &Check::Full, address, &endpoint_tokens)?;
    let projected = linear(tape, label, &Check::Full, endpoint_address, weight, None)?;
    scatter_add_rows(
        tape,
        label,
        &Check::Full,
        projected,
        &endpoint_tokens,
        dims.input_rows(),
    )
}

/// One proposal endpoint score grid, shape `[B, T, S, T]`.
fn endpoint_scores(
    tape: &mut Tape,
    role: &str,
    edges: &EdgeRows,
    query: NodeId,
    address: NodeId,
    dims: Dims,
) -> Result<NodeId> {
    let products_label = format!("{role} proposal products");
    let scores_label = format!("{role} proposal endpoint scores");
    let query_edges = gather_rows(tape, &products_label, &Check::Full, query, &edges.target)?;
    let address_edges = gather_rows(tape, &products_label, &Check::Full, address, &edges.source)?;
    let address_edges = reshape(
        tape,
        &products_label,
        &Check::Full,
        address_edges,
        vec![edges.len(), 1, dims.width],
    )?;
    let products = broadcast_mul(
        tape,
        &products_label,
        &Check::Full,
        query_edges,
        address_edges,
    )?;
    let summed = sum_axis(tape, &scores_label, &Check::Full, products, -1)?;
    let rows = scatter_add_rows(
        tape,
        &scores_label,
        &Check::Full,
        summed,
        &edges.flat,
        dims.pair_rows(),
    )?;
    let grid = reshape(
        tape,
        &scores_label,
        &Check::Full,
        rows,
        vec![dims.batch, dims.tokens, dims.tokens, dims.slots],
    )?;
    permute(tape, &scores_label, &Check::Full, grid, vec![0, 1, 3, 2])
}

/// Allocate a constant zero tensor of `shape`.
fn const_zeros(tape: &mut Tape, shape: Vec<usize>) -> Result<NodeId> {
    let count = crate::tensor::numel(&shape)?;
    tape.constant(shape, vec![0.0; count])
}

/// Expand `source_mask[B, T, T]` to the `[B, T, S, T]` layout used by the
/// position softmax.
fn expand_source_mask(
    source: &[bool],
    batch: usize,
    tokens: usize,
    slots: usize,
) -> Result<Vec<bool>> {
    let total = crate::tensor::numel(&[batch, tokens, slots, tokens])?;
    if source.len() != batch * tokens * tokens {
        return Err(Error::Shape(format!(
            "source mask has {} values, expected {}",
            source.len(),
            batch * tokens * tokens
        )));
    }
    let mut expanded = Vec::with_capacity(total);
    for row in source.chunks(tokens) {
        for _ in 0..slots {
            expanded.extend_from_slice(row);
        }
    }
    Ok(expanded)
}

/// Expand `pair_mask[B, T, T, T]` to `[B, T, S, T, T]`.
fn expand_pair_mask(pair: &[bool], batch: usize, tokens: usize, slots: usize) -> Result<Vec<bool>> {
    let per_row = tokens * tokens;
    let total = crate::tensor::numel(&[batch, tokens, slots, tokens, tokens])?;
    if pair.len() != batch * tokens * per_row {
        return Err(Error::Shape(format!(
            "pair mask has {} values, expected {}",
            pair.len(),
            batch * tokens * per_row
        )));
    }
    let mut expanded = Vec::with_capacity(total);
    for row in pair.chunks(per_row) {
        for _ in 0..slots {
            expanded.extend_from_slice(row);
        }
    }
    Ok(expanded)
}

/// Positions of `true` entries, in ascending order.
fn to_valid_rows(valid: &[bool]) -> Result<Vec<u32>> {
    valid
        .iter()
        .enumerate()
        .filter(|(_, value)| **value)
        .map(|(index, _)| to_u32(index))
        .collect()
}

/// Convert a flat index list to the `u32` indices used by gather/scatter.
fn to_index_list(values: &[usize]) -> Result<Vec<u32>> {
    values.iter().copied().map(to_u32).collect()
}

fn to_u32(value: usize) -> Result<u32> {
    u32::try_from(value).map_err(|_| Error::Overflow(format!("index {value} does not fit in u32")))
}

#[cfg(test)]
mod tests {
    use super::{build, expand_pair_mask, expand_source_mask, to_valid_rows};
    use crate::config::CoreConfig;
    use crate::error::Error;
    use crate::tape::{Check, NodeId, Tape};
    use crate::tensor::Mask;
    use crate::weights::{CORE_PARAM_ORDER, Weights, init_core, init_lm};

    fn core_config() -> CoreConfig {
        CoreConfig::new(3, 4, 2, 2, 6).unwrap()
    }

    fn masked_weights(config: &CoreConfig, edit: impl FnOnce(&mut Weights)) -> Weights {
        let mut weights = init_core(config, 5);
        edit(&mut weights);
        weights
    }

    fn run(
        weights: &Weights,
        config: &CoreConfig,
        input_values: Vec<f64>,
        shape: Vec<usize>,
        valid: Vec<bool>,
        causal: bool,
    ) -> (Tape, NodeId, super::Built) {
        let mut tape = Tape::new();
        let input = tape
            .leaf("x", &Check::Full, shape.clone(), input_values)
            .unwrap();
        let mask = Mask::new(vec![shape[0], shape[1]], valid).unwrap();
        let built = build(&mut tape, weights, "", config, input, &mask, causal).unwrap();
        (tape, input, built)
    }

    #[test]
    fn expanded_masks_repeat_each_slot() {
        // source [[0, 1], [0, 1]] for one batch row.
        let source = expand_source_mask(&[false, true, false, true], 1, 2, 2).unwrap();
        assert_eq!(
            source,
            vec![false, true, false, true, false, true, false, true]
        );
        let pair = expand_pair_mask(
            &[false, true, true, false, false, true, true, false],
            1,
            2,
            2,
        )
        .unwrap();
        assert_eq!(
            pair,
            vec![
                false, true, true, false, false, true, true, false, //
                false, true, true, false, false, true, true, false,
            ]
        );
        assert_eq!(to_valid_rows(&[false, true, true]).unwrap(), vec![1, 2]);
    }

    #[test]
    fn single_token_causal_round_is_the_identity() {
        let config = core_config();
        let weights = masked_weights(&config, |_| {});
        let (tape, _input, built) = run(
            &weights,
            &config,
            vec![0.5, -1.25, 2.0],
            vec![1, 1, 3],
            vec![true],
            true,
        );
        assert_eq!(tape.value(built.output).unwrap().data(), &[0.5, -1.25, 2.0]);
        assert!(built.names.contains_key("position_scores"));
        assert!(built.names.contains_key("pair_scores"));
        assert!(built.names.contains_key("pair_gate"));
        assert!(built.names.contains_key("selected_weights"));
    }

    #[test]
    fn edge_only_construction_never_touches_forbidden_pairs() {
        // Mirrors `core_edge_only_no_overflow`: a dense position proposal would
        // compute 2 * 1e308 at (t=0, k=1) and overflow, but that edge is causal
        // future and must never be evaluated.
        let config = CoreConfig::new(2, 1, 1, 1, 3).unwrap();
        let weights = masked_weights(&config, |weights| {
            for name in CORE_PARAM_ORDER {
                for value in weights.tensor_mut(name).unwrap().data_mut() {
                    *value = 0.0;
                }
            }
            weights.tensor_mut("address.weight").unwrap().data_mut()[0] = 1.0;
            weights
                .tensor_mut("position_query_x.weight")
                .unwrap()
                .data_mut()[1] = 1.0;
            weights
                .tensor_mut("pair_query_x.weight")
                .unwrap()
                .data_mut()[1] = 1.0;
        });
        let input = vec![0.0, 2.0, 1e308, 0.0, 1e308, 0.0];
        let (tape, _input_node, built) = run(
            &weights,
            &config,
            input.clone(),
            vec![1, 3, 2],
            vec![true, true, true],
            true,
        );
        let output = tape.value(built.output).unwrap().data();
        assert_eq!(output, input.as_slice(), "edge-only output must equal x");
    }

    #[test]
    fn all_padding_returns_exact_zeros() {
        let config = core_config();
        let weights = masked_weights(&config, |_| {});
        let (tape, _input_node, built) = run(
            &weights,
            &config,
            vec![0.0; 2 * 3 * 3],
            vec![2, 3, 3],
            vec![false; 6],
            false,
        );
        assert!(
            tape.value(built.output)
                .unwrap()
                .data()
                .iter()
                .all(|value| *value == 0.0)
        );
        assert_eq!(
            built.selection.valid.iter().filter(|value| **value).count(),
            0
        );
    }

    #[test]
    fn padding_mlp_is_skipped_and_pair_overflow_is_never_evaluated() {
        // `core_padding_mlp_skipped`: T=2 causal has no ordered pair, so a
        // 1e308 pair-value weight must never run. Correct output is [2, 4];
        // any accidental self/padding pair would add content 2 + 2 and overflow.
        let config = CoreConfig::new(1, 1, 1, 2, 3).unwrap();
        let weights = masked_weights(&config, |weights| {
            for name in CORE_PARAM_ORDER {
                for value in weights.tensor_mut(name).unwrap().data_mut() {
                    *value = 0.0;
                }
            }
            weights.tensor_mut("address.weight").unwrap().data_mut()[0] = 1.0;
            weights.tensor_mut("content.weight").unwrap().data_mut()[0] = 1.0;
            weights
                .tensor_mut("read_payload.weight")
                .unwrap()
                .data_mut()[0] = 1.0;
            weights.tensor_mut("output.weight").unwrap().data_mut()[0] = 1.0;
            for value in weights
                .tensor_mut("pair_value.0.weight")
                .unwrap()
                .data_mut()
            {
                *value = 1e308;
            }
        });
        let (tape, _input, built) = run(
            &weights,
            &config,
            vec![2.0, 2.0],
            vec![1, 2, 1],
            vec![true, true],
            true,
        );
        assert_eq!(tape.value(built.output).unwrap().data(), &[2.0, 4.0]);

        // Padded variant: the padding row is already cleaned to zero and must
        // stay zero without triggering the pair MLP.
        let (tape, _input, built) = run(
            &weights,
            &config,
            vec![2.0, 2.0, 0.0],
            vec![1, 3, 1],
            vec![true, true, false],
            true,
        );
        assert_eq!(tape.value(built.output).unwrap().data(), &[2.0, 4.0, 0.0]);
    }

    #[test]
    fn gradients_match_central_differences() {
        // cap = T * T selects every candidate, so infinitesimal perturbations
        // never change the discrete selected set.
        let config = CoreConfig::new(1, 2, 1, 9, 3).unwrap();
        let weights = init_core(&config, 11);
        let input = vec![0.3, -0.7, 1.1];
        let shape = vec![1, 3, 1];
        let valid = vec![true, true, true];

        let (tape, input_node, built) = run(
            &weights,
            &config,
            input.clone(),
            shape.clone(),
            valid.clone(),
            false,
        );
        let out_len = tape.value(built.output).unwrap().numel();
        let grads = tape
            .backward(&[(built.output, vec![1.0; out_len])])
            .unwrap();
        let analytic_input = grads[input_node.index()]
            .clone()
            .unwrap_or_else(|| vec![0.0; 3]);

        let forward = |weights: &Weights, input: &[f64]| -> f64 {
            let (tape, _input, built) = run(
                weights,
                &config,
                input.to_vec(),
                shape.clone(),
                valid.clone(),
                false,
            );
            tape.value(built.output).unwrap().data().iter().sum()
        };

        let h = 1e-6;
        let mut max_error: f64 = 0.0;
        for element in 0..3 {
            let mut plus = input.clone();
            plus[element] += h;
            let mut minus = input.clone();
            minus[element] -= h;
            let numeric = (forward(&weights, &plus) - forward(&weights, &minus)) / (2.0 * h);
            max_error = max_error.max((numeric - analytic_input[element]).abs());
        }
        for name in CORE_PARAM_ORDER {
            let parameter = weights.tensor(name).unwrap().clone();
            let analytic = grads[built.params[name].index()]
                .clone()
                .unwrap_or_else(|| vec![0.0; parameter.numel()]);
            for (element, analytic_value) in analytic.iter().enumerate() {
                let mut plus = weights.clone();
                plus.tensor_mut(name).unwrap().data_mut()[element] += h;
                let mut minus = weights.clone();
                minus.tensor_mut(name).unwrap().data_mut()[element] -= h;
                let numeric = (forward(&plus, &input) - forward(&minus, &input)) / (2.0 * h);
                max_error = max_error.max((numeric - analytic_value).abs());
            }
        }
        assert!(max_error <= 1e-7, "maximum gradient error {max_error}");

        // The pair grid adjoint is exactly zero outside the selected valid
        // slots: only `GatherLast` scatters into it.
        let slot_rows = 3 * config.slots;
        let candidate_count = 3 * 3;
        let pair_grad = grads[built.names["pair_scores"].index()]
            .clone()
            .unwrap_or_else(|| vec![0.0; slot_rows * candidate_count]);
        let mut selected_mask = vec![false; slot_rows * candidate_count];
        let k = built.selection.k;
        for (entry, &flat) in built.selection.indices.iter().enumerate() {
            if built.selection.valid[entry] {
                let slot_row = entry / k;
                selected_mask[slot_row * candidate_count + flat as usize] = true;
            }
        }
        for (index, value) in pair_grad.iter().enumerate() {
            if !selected_mask[index] {
                assert_eq!(*value, 0.0, "unselected pair position {index}");
            }
        }
    }

    #[test]
    fn lm_prefix_reads_prefixed_parameters_and_checks_relative_names() {
        let lm_config = crate::config::LmConfig::new(5, 2, 1, 2, 4).unwrap();
        let config = lm_config.core();
        let weights = init_lm(&lm_config, 3);
        let mut tape = Tape::new();
        let input = tape
            .leaf("x", &Check::Full, vec![1, 2, 2], vec![0.1; 4])
            .unwrap();
        let mask = Mask::new(vec![1, 2], vec![true, true]).unwrap();
        let built = build(&mut tape, &weights, "core.", &config, input, &mask, false).unwrap();
        assert_eq!(built.params.len(), 27);
        assert!(built.names.contains_key("core.position_scores"));
        assert!(!tape.is_empty());

        let mut broken = init_lm(&lm_config, 3);
        broken
            .tensor_mut("core.init_target.weight")
            .unwrap()
            .data_mut()[0] = f64::INFINITY;
        let mut tape = Tape::new();
        let input = tape
            .leaf("x", &Check::Full, vec![1, 2, 2], vec![0.1; 4])
            .unwrap();
        let error = build(&mut tape, &broken, "core.", &config, input, &mask, false).unwrap_err();
        assert_eq!(
            error,
            Error::NonFiniteParam("init_target.weight".to_owned())
        );
        assert_eq!(
            error.to_string(),
            "non-finite values in parameter init_target.weight"
        );
    }
}
