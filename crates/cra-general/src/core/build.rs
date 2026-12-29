//! Core forward graph construction.
//!
//! [`build`] records one historical `GeneralCRACore.forward` pass on a [`Tape`]
//! and mirrors `research/general-cra/cra_general/core.py` operation by
//! operation. The same entry point records repeated shared-parameter
//! state updates for the causal LM:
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

use super::{
    evolution::{Context, Pulses},
    pair::PairValue,
};
use std::collections::BTreeMap;
use std::sync::Arc;

use crate::config::{CoreConfig, MAX_LM_ROUNDS};
use crate::error::{Error, Result};
use crate::masks::{CompactMasks, CompactPositionMasks, Masks};
use crate::math;
use crate::select::{Selection, select, select_pair_sums_from_sources};
use crate::tape::ops_elementwise::{
    add, affine, broadcast_add, broadcast_mul, broadcast_to, concat_last, masked_softmax, mul,
    scale, sigmoid, softmax, tanh,
};
use crate::tape::ops_index::{
    gather_last, gather_rows, permute, reshape, scatter_add_rows, sum_axis,
};
use crate::tape::ops_linear::linear;
use crate::tape::ops_pair::{matmul, outer_add_masked, position_attention, selected_pair_sums};
use crate::tape::{Check, NodeId, Tape, Vjp};
use crate::tensor::{Mask, Tensor};
use crate::weights::Weights;

/// Result of one recorded core round.
#[derive(Debug)]
pub(crate) struct Built {
    pub(crate) pulses: Option<Arc<Pulses>>,
    /// Final residual output node, shape `[B, T, input_width]`.
    pub(crate) output: NodeId,
    /// Registered node names, prefixed with the caller's `prefix`.
    pub(crate) names: BTreeMap<String, NodeId>,
    /// Stable selection trace (indices and valid slots are discrete).
    pub(crate) selection: Selection,
    /// Per-round discrete selections (single-round callers get one element).
    pub(crate) round_selections: Vec<Selection>,
    /// Fixed layout only. Compact state written by the last round, shape `[A, S, W]`.
    pub(crate) candidate_state: Option<NodeId>,
    /// Parameter leaf identifiers used by each recorded round.
    pub(crate) round_params: Vec<BTreeMap<String, NodeId>>,
    /// Parameter leaves keyed by relative names of the active layout.
    pub(crate) params: BTreeMap<String, NodeId>,
}

trait MaskView {
    fn source_mask(&self) -> Option<&Mask>;
    fn pair_mask(&self) -> Option<&Mask>;
    fn source_rows(&self) -> Option<&[usize]>;
    fn last_source_edge(&self) -> Option<usize>;
    fn active_rows(&self) -> &[usize];
    fn pair_target_rows(&self) -> &[usize];
    fn left_endpoint_rows(&self) -> Option<&[usize]>;
}

impl MaskView for Masks {
    fn source_mask(&self) -> Option<&Mask> {
        Some(Masks::source_mask(self))
    }
    fn pair_mask(&self) -> Option<&Mask> {
        Some(Masks::pair_mask(self))
    }
    fn source_rows(&self) -> Option<&[usize]> {
        Some(Masks::source_rows(self))
    }
    fn last_source_edge(&self) -> Option<usize> {
        Masks::source_rows(self).last().copied()
    }
    fn active_rows(&self) -> &[usize] {
        Masks::active_rows(self)
    }
    fn pair_target_rows(&self) -> &[usize] {
        Masks::pair_target_rows(self)
    }
    fn left_endpoint_rows(&self) -> Option<&[usize]> {
        Some(Masks::left_endpoint_rows(self))
    }
}

impl MaskView for CompactMasks {
    fn source_mask(&self) -> Option<&Mask> {
        Some(CompactMasks::source_mask(self))
    }
    fn pair_mask(&self) -> Option<&Mask> {
        None
    }
    fn source_rows(&self) -> Option<&[usize]> {
        Some(CompactMasks::source_rows(self))
    }
    fn last_source_edge(&self) -> Option<usize> {
        CompactMasks::source_rows(self).last().copied()
    }
    fn active_rows(&self) -> &[usize] {
        CompactMasks::active_rows(self)
    }
    fn pair_target_rows(&self) -> &[usize] {
        CompactMasks::pair_target_rows(self)
    }
    fn left_endpoint_rows(&self) -> Option<&[usize]> {
        Some(CompactMasks::left_endpoint_rows(self))
    }
}

impl MaskView for CompactPositionMasks {
    fn source_mask(&self) -> Option<&Mask> {
        None
    }
    fn pair_mask(&self) -> Option<&Mask> {
        None
    }
    fn source_rows(&self) -> Option<&[usize]> {
        None
    }
    fn last_source_edge(&self) -> Option<usize> {
        CompactPositionMasks::last_source_edge(self)
    }
    fn active_rows(&self) -> &[usize] {
        CompactPositionMasks::active_rows(self)
    }
    fn pair_target_rows(&self) -> &[usize] {
        CompactPositionMasks::pair_target_rows(self)
    }
    fn left_endpoint_rows(&self) -> Option<&[usize]> {
        None
    }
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

/// Inputs shared by all rounds. The prefix is empty for a standalone core.
#[derive(Default, Clone, Copy)]
pub(crate) struct Options<'a> {
    pub prefix: &'a str,
    pub causal: bool,
    pub low_memory_pairs: bool,
    pub compact_position_attention: bool,
    /// CUDA may select endpoints independently of compact position reads.
    pub stream_endpoint_selection: bool,
    /// Per-token permission to write after a visible receipt. This does
    /// not attach credit to a specific candidate or judge its value.
    pub feedback_seen: Option<&'a Mask>,
    /// Detached past activity consumed by the first round's active targets.
    pub slot_message: Option<&'a Tensor>,
    pub evolution: Option<Context<'a>>,
}

/// A single round reads its predecessor and shares one set of parameters.
/// Only the final round pools and projects into the residual stream.
struct Round<'a> {
    pulses: Option<Arc<Pulses>>,
    names_prefix: &'a str,
    initial_active_state: Option<NodeId>,
    shared_params: Option<&'a BTreeMap<String, NodeId>>,
    final_round: bool,
    last_only: bool,
}

pub(super) fn parameter_leaves(
    tape: &mut Tape,
    weights: &Weights,
    config: &CoreConfig,
    prefix: &str,
) -> Result<BTreeMap<String, NodeId>> {
    let mut params = BTreeMap::new();
    for &name in config.parameter_names() {
        let key = format!("{prefix}{name}");
        let tensor = weights
            .shared_tensor(&key)
            .ok_or_else(|| Error::Shape(format!("missing parameter {key}")))?;
        if !tensor.is_finite() {
            return Err(Error::NonFiniteParam(name.to_owned()));
        }
        let id = tape.leaf_shared(name, &Check::None, tensor)?;
        params.insert(name.to_owned(), id);
    }
    Ok(params)
}

pub(crate) fn build(
    tape: &mut Tape,
    weights: &Weights,
    config: &CoreConfig,
    input: NodeId,
    mask: &Mask,
    rounds: usize,
    options: Options<'_>,
) -> Result<Built> {
    let prefix = options.prefix;
    if rounds == 0 || rounds > MAX_LM_ROUNDS {
        return Err(Error::Config(format!(
            "rounds must be between 1 and {MAX_LM_ROUNDS}"
        )));
    }
    if config.is_dynamic() {
        return super::stream::build(tape, weights, config, input, mask, rounds, options);
    }
    if rounds == 1 {
        return build_round(
            tape,
            weights,
            config,
            input,
            mask,
            options,
            Round {
                names_prefix: prefix,
                pulses: None,
                initial_active_state: None,
                shared_params: None,
                final_round: true,
                last_only: false,
            },
        );
    }

    let mut state = None;
    let mut shared_params = None;
    let mut all_names = BTreeMap::new();
    let mut selections = Vec::with_capacity(rounds);
    let mut round_params = Vec::with_capacity(rounds);
    let mut last: Option<Built> = None;
    for round in 0..rounds {
        let round_prefix = format!("{prefix}rounds.{round}.");
        let built = build_round(
            tape,
            weights,
            config,
            input,
            mask,
            options,
            Round {
                names_prefix: &round_prefix,
                pulses: last.as_ref().and_then(|b| b.pulses.clone()),
                initial_active_state: state,
                shared_params: shared_params.as_ref(),
                final_round: round + 1 == rounds,
                last_only: false,
            },
        )?;
        state = built.candidate_state;
        if shared_params.is_none() {
            shared_params = Some(built.params.clone());
        }
        selections.push(built.selection.clone());
        round_params.push(built.params.clone());
        all_names.extend(built.names.iter().map(|(name, id)| (name.clone(), *id)));
        last = Some(built);
    }

    let mut final_built = last.expect("round count is positive");
    // Keep the established final-round node names available to existing
    // diagnostics, cached prefill, and gradient materialization callers.
    let final_round_prefix = format!("{prefix}rounds.{}.", rounds - 1);
    for (name, id) in final_built.names.iter() {
        if let Some(relative) = name.strip_prefix(&final_round_prefix) {
            let alias = format!("{prefix}{relative}");
            tape.register_name(&alias, *id)?;
            all_names.insert(alias, *id);
        }
    }
    final_built.names = all_names;
    final_built.round_selections = selections;
    final_built.round_params = round_params;
    Ok(final_built)
}

/// Only the final query is a target. Earlier rows remain sources, so this
/// preserves its full single-round CRA output and parameter gradients.
pub(crate) fn build_last_query(
    tape: &mut Tape,
    weights: &Weights,
    config: &CoreConfig,
    input: NodeId,
    mask: &Mask,
    params: &BTreeMap<String, NodeId>,
    hop: usize,
) -> Result<NodeId> {
    Ok(build_round(
        tape,
        weights,
        config,
        input,
        mask,
        Options {
            causal: true,
            low_memory_pairs: true,
            ..Options::default()
        },
        Round {
            names_prefix: &format!("hop.{hop}."),
            pulses: None,
            initial_active_state: None,
            shared_params: Some(params),
            final_round: true,
            last_only: true,
        },
    )?
    .output)
}

fn build_round(
    tape: &mut Tape,
    weights: &Weights,
    config: &CoreConfig,
    input: NodeId,
    mask: &Mask,
    options: Options<'_>,
    round: Round<'_>,
) -> Result<Built> {
    let Options {
        prefix,
        causal,
        low_memory_pairs,
        compact_position_attention,
        stream_endpoint_selection,
        feedback_seen,
        slot_message,
        evolution,
    } = options;
    let Round {
        pulses,
        names_prefix,
        initial_active_state,
        shared_params,
        final_round,
        last_only,
    } = round;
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
    if let Some(feedback_seen) = feedback_seen {
        if feedback_seen.shape() != mask_shape {
            return Err(Error::Shape(format!(
                "feedback_seen must match valid mask shape {mask_shape:?}, got {:?}",
                feedback_seen.shape()
            )));
        }
        if feedback_seen
            .data()
            .iter()
            .zip(mask.data())
            .any(|(feedback, valid)| *feedback && !*valid)
        {
            return Err(Error::Value(
                "feedback_seen cannot mark padding tokens".to_owned(),
            ));
        }
    }

    // ------------------------------------------------------------------
    // Parameter leaves. Finiteness is checked under the relative name so the
    // message is identical for core and LM calls; the leaves themselves use
    // Check::None because the values have just been validated.
    // ------------------------------------------------------------------
    let params: BTreeMap<String, NodeId> = if let Some(shared) = shared_params {
        shared.clone()
    } else {
        parameter_leaves(tape, weights, config, prefix)?
    };

    let mut names: BTreeMap<String, NodeId> = BTreeMap::new();
    macro_rules! register {
        ($name:literal, $id:expr) => {{
            let key = format!("{}{}", names_prefix, $name);
            tape.register_name(&key, $id)?;
            names.insert(key, $id);
        }};
    }

    let masks: Box<dyn MaskView> = if compact_position_attention && low_memory_pairs {
        Box::new(CompactPositionMasks::build(mask, causal)?)
    } else if low_memory_pairs {
        Box::new(CompactMasks::build_targets(mask, causal, last_only)?)
    } else {
        Box::new(Masks::build(mask, causal)?)
    };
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
    if compact_position_attention {
        if let Some(last_source_edge) = masks.last_source_edge() {
            // Compact position attention no longer expands the `(target,
            // source)` rows into three u32 EdgeRows buffers. Preserve the old
            // flat-edge index bound with one check; source_rows are sorted, so
            // the last row is the maximum. Its bound also covers the derived
            // target/source rows.
            to_u32(last_source_edge)?;
        }
    }
    let source_edges = if compact_position_attention {
        None
    } else {
        Some(EdgeRows::split(
            masks
                .source_rows()
                .expect("materialized source rows are available"),
            dims.tokens,
        )?)
    };
    let source_tokens = if compact_position_attention {
        compact_position_source_tokens(mask, causal)?
    } else {
        let mut source_tokens = source_edges
            .as_ref()
            .expect("dense position path has source edges")
            .source
            .clone();
        source_tokens.sort_unstable();
        source_tokens.dedup();
        source_tokens
    };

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
    // A population binds once per input. The first round consumes its
    // activation and the last round pools the same actual tensor nodes.
    let pulses = match (initial_active_state, evolution) {
        (None, Some(context)) => {
            context.activate(tape, mask, input_flat, &params, &active_rows, None)?
        }
        _ => pulses,
    };
    if let Some(p) = &pulses {
        register!("population_address", p.keys);
        register!("population_value", p.values);
    }
    if let Some(message) = slot_message {
        let expected = [dims.batch, dims.tokens, dims.slots, dims.width];
        if message.shape() != expected {
            return Err(Error::Shape(format!(
                "slot message must have shape {expected:?}"
            )));
        }
    }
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
        let active_state = if let Some(previous_state) = initial_active_state {
            let expected = [active_count, dims.slots, dims.width];
            let actual = tape
                .shape(previous_state)
                .ok_or_else(|| Error::Shape("initial slot state is not on the tape".into()))?;
            if actual != expected {
                return Err(Error::Shape(format!(
                    "initial slot state must have shape {expected:?}, got {actual:?}"
                )));
            }
            previous_state
        } else {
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
            // Only the first round consumes persistent activity. Addressing,
            // pair selection, gates and the residual then follow the normal graph.
            let init_sum = if let Some(message) = slot_message {
                let mut compact = Vec::with_capacity(active_count * dims.slots * dims.width);
                for &row in &active_rows {
                    let start = row as usize * dims.slots * dims.width;
                    compact
                        .extend_from_slice(&message.data()[start..start + dims.slots * dims.width]);
                }
                let bias = tape.leaf(
                    "prior slot activity",
                    &Check::Full,
                    vec![active_count, dims.slots, dims.width],
                    compact,
                )?;
                register!("experience", bias);
                add(
                    tape,
                    "conditioned slot initialization",
                    &Check::Full,
                    init_sum,
                    bias,
                )?
            } else {
                init_sum
            };
            let init_sum = if let Some(p) = pulses.as_ref().filter(|p| p.modulates()) {
                let signal = reshape(
                    tape,
                    "population message",
                    &Check::Full,
                    p.keys,
                    vec![active_count, 1, dims.width],
                )?;
                broadcast_add(
                    tape,
                    "population slot initialization",
                    &Check::Full,
                    init_sum,
                    signal,
                )?
            } else {
                init_sum
            };
            tanh(tape, "initialized slot state", &Check::Full, init_sum)?
        };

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
    let position_read = if compact_position_attention {
        if tape.uses_cuda_linear() {
            #[cfg(all(feature = "cuda", unix))]
            {
                let chunk_rows = tape
                    .cuda
                    .as_ref()
                    .expect("CUDA position path requires a CUDA tape")
                    .position_attention_target_chunk_rows(
                        dims.batch,
                        dims.tokens,
                        dims.slots,
                        dims.width,
                    )
                    .map_err(|error| Error::Value(format!("CUDA position read: {error}")))?;
                crate::tape::ops_position_cuda::position_attention_cuda_chunked(
                    tape,
                    "position read",
                    &Check::Full,
                    state.position_query,
                    address,
                    content,
                    mask,
                    causal,
                    chunk_rows,
                )?
            }
            #[cfg(not(all(feature = "cuda", unix)))]
            unreachable!("CUDA position attention requires the CUDA feature")
        } else {
            position_attention(
                tape,
                "position read",
                &Check::Full,
                state.position_query,
                address,
                content,
                mask,
                causal,
            )?
        }
    } else {
        let source_edges = source_edges
            .as_ref()
            .expect("materialized position scores have source edges");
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
            masks
                .source_mask()
                .expect("materialized position mask is available")
                .data(),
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
        reshape(
            tape,
            "position read",
            &Check::Full,
            position_read,
            vec![dims.batch, dims.tokens, dims.slots, dims.width],
        )?
    };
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
    // A legal source in a target row with at least two sources participates in
    // both ordered-pair roles. The compact CPU path scores these directly from
    // the validity mask; the diagnostic path reuses its materialized edges.
    let compact_endpoint_tokens = if compact_position_attention {
        Some(compact_position_endpoint_tokens(
            mask,
            causal,
            masks.pair_target_rows(),
        )?)
    } else {
        None
    };
    let endpoint_edges = if compact_position_attention {
        None
    } else {
        Some(EdgeRows::split(
            masks
                .left_endpoint_rows()
                .expect("materialized endpoint rows are available"),
            dims.tokens,
        )?)
    };
    let left_address_flat = endpoint_address(
        tape,
        "left-role address projection",
        endpoint_edges.as_ref(),
        address_flat,
        params["pair_left_address.weight"],
        dims,
        compact_endpoint_tokens.as_deref(),
    )?;
    let left_address = reshape(
        tape,
        "left address",
        &Check::Full,
        left_address_flat,
        vec![dims.batch, dims.tokens, dims.width],
    )?;
    register!("left_address", left_address);

    let right_address_flat = endpoint_address(
        tape,
        "right-role address projection",
        endpoint_edges.as_ref(),
        address_flat,
        params["pair_right_address.weight"],
        dims,
        compact_endpoint_tokens.as_deref(),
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
    let expanded_pair_mask = if low_memory_pairs {
        None
    } else {
        Some(expand_pair_mask(
            masks
                .pair_mask()
                .ok_or_else(|| Error::Shape("materialized pair mask is missing".to_owned()))?
                .data(),
            dims.batch,
            dims.tokens,
            dims.slots,
        )?)
    };
    let slot_rows = dims.slot_rows();
    let candidate_count = dims.tokens * dims.tokens;
    #[cfg(all(feature = "cuda", unix))]
    let use_cuda_pair_selector = low_memory_pairs
        && tape
            .cuda
            .as_ref()
            .is_some_and(crate::gpu::CudaBackend::has_pair_selector);
    #[cfg(not(all(feature = "cuda", unix)))]
    let use_cuda_pair_selector = false;

    // Endpoint streaming is an explicit internal opt-in. Keep it separate from
    // compact position attention so CUDA can retain its existing position GEMM
    // while recomputing endpoint scores one target at a time.
    let stream_pair_selection = should_stream_endpoint_selection(
        low_memory_pairs,
        stream_endpoint_selection,
        use_cuda_pair_selector,
    );
    let endpoint_score_nodes = if pair_targets.is_empty() || stream_pair_selection {
        None
    } else if compact_position_attention {
        let left_scores = crate::tape::ops_endpoint::endpoint_scores(
            tape,
            "left",
            &Check::Full,
            pair_query,
            left_address,
            mask,
            causal,
        )?;
        let right_scores = crate::tape::ops_endpoint::endpoint_scores(
            tape,
            "right",
            &Check::Full,
            pair_query,
            right_address,
            mask,
            causal,
        )?;
        Some((left_scores, right_scores))
    } else {
        let endpoint_edges = endpoint_edges
            .as_ref()
            .expect("materialized endpoint edges are available");
        let left_scores = endpoint_scores(
            tape,
            "left",
            endpoint_edges,
            pair_query_flat,
            left_address_flat,
            dims,
        )?;
        let right_scores = endpoint_scores(
            tape,
            "right",
            endpoint_edges,
            pair_query_flat,
            right_address_flat,
            dims,
        )?;
        Some((left_scores, right_scores))
    };
    // The scatter/gather tape nodes own their backward indices. Release the
    // forward-only edge rows before pair selection and selected-value work.
    drop(endpoint_edges);
    drop(compact_endpoint_tokens);
    let pair_scores = if low_memory_pairs {
        None
    } else if pair_targets.is_empty() {
        Some(const_zeros(
            tape,
            vec![
                dims.batch,
                dims.tokens,
                dims.slots,
                dims.tokens,
                dims.tokens,
            ],
        )?)
    } else {
        let (left_scores, right_scores) = endpoint_score_nodes.expect("pair targets have scores");
        Some(outer_add_masked(
            tape,
            "pair scores",
            &Check::Full,
            left_scores,
            right_scores,
            expanded_pair_mask
                .as_deref()
                .expect("full path has expanded mask"),
        )?)
    };
    if let Some(pair_scores) = pair_scores {
        register!("pair_scores", pair_scores);
    }

    // ------------------------------------------------------------------
    // Stable selection; the gathered scores feed a masked softmax so the
    // gradient reaches `pair_scores` only through the selected slots, matching
    // the reference autograd graph (`core.py:503-545`).
    // ------------------------------------------------------------------
    let selection = if stream_pair_selection {
        crate::tape::ops_endpoint::select_endpoint_pair_sums(
            tape,
            pair_query,
            left_address,
            right_address,
            mask,
            causal,
            config.pair_cap,
        )?
    } else {
        // The CPU compact-position summary does not retain a `[B, T, T]`
        // mask. Materialize it only for pair selection, then release it before
        // selected values and the rest of the graph are built.
        let compact_source_mask = if compact_position_attention && low_memory_pairs {
            Some(compact_position_source_mask(mask, causal)?)
        } else {
            None
        };
        let source_mask = compact_source_mask
            .as_deref()
            .or_else(|| masks.source_mask().map(Mask::data))
            .expect("pair selection source mask is available");

        if use_cuda_pair_selector {
            #[cfg(all(feature = "cuda", unix))]
            {
                let cuda = tape
                    .cuda
                    .as_ref()
                    .expect("CUDA pair selector requires a CUDA tape");
                if let Some((left_scores, right_scores)) = endpoint_score_nodes {
                    let left = tape.value(left_scores).ok_or_else(|| {
                        Error::Shape("left endpoint scores node is not on the tape".to_owned())
                    })?;
                    let right = tape.value(right_scores).ok_or_else(|| {
                        Error::Shape("right endpoint scores node is not on the tape".to_owned())
                    })?;
                    cuda.select_pair_sums_from_sources(
                        left.data(),
                        right.data(),
                        source_mask,
                        dims.batch * dims.tokens,
                        dims.slots,
                        dims.tokens,
                        config.pair_cap,
                    )
                    .map_err(|error| Error::Value(format!("CUDA pair selection: {error}")))?
                } else {
                    let endpoint_rows = vec![0.0; slot_rows * dims.tokens];
                    cuda.select_pair_sums_from_sources(
                        &endpoint_rows,
                        &endpoint_rows,
                        source_mask,
                        dims.batch * dims.tokens,
                        dims.slots,
                        dims.tokens,
                        config.pair_cap,
                    )
                    .map_err(|error| Error::Value(format!("CUDA pair selection: {error}")))?
                }
            }
            #[cfg(not(all(feature = "cuda", unix)))]
            unreachable!("CUDA pair selector is unavailable without the CUDA feature")
        } else if let Some((left_scores, right_scores)) = endpoint_score_nodes {
            let left = tape.value(left_scores).ok_or_else(|| {
                Error::Shape("left endpoint scores node is not on the tape".to_owned())
            })?;
            let right = tape.value(right_scores).ok_or_else(|| {
                Error::Shape("right endpoint scores node is not on the tape".to_owned())
            })?;
            select_pair_sums_from_sources(
                left.data(),
                right.data(),
                source_mask,
                dims.batch * dims.tokens,
                dims.slots,
                dims.tokens,
                config.pair_cap,
            )?
        } else if low_memory_pairs {
            let endpoint_rows = vec![0.0; slot_rows * dims.tokens];
            select_pair_sums_from_sources(
                &endpoint_rows,
                &endpoint_rows,
                source_mask,
                dims.batch * dims.tokens,
                dims.slots,
                dims.tokens,
                config.pair_cap,
            )?
        } else {
            let pair_grid = tape
                .value(pair_scores.expect("full path materializes pair scores"))
                .ok_or_else(|| Error::Shape("pair scores node is not on the tape".to_owned()))?;
            select(
                pair_grid.data(),
                expanded_pair_mask
                    .as_deref()
                    .expect("full path has expanded mask"),
                slot_rows,
                candidate_count,
                config.pair_cap,
            )?
        }
    };
    let k = selection.k;
    let selected_flat = if stream_pair_selection && !pair_targets.is_empty() {
        crate::tape::ops_selected_endpoint::selected_endpoint_pair_sums(
            tape,
            "selected scores",
            &Check::Full,
            pair_query,
            left_address,
            right_address,
            mask,
            causal,
            &selection.indices,
            &selection.valid,
            dims.tokens,
        )?
    } else if low_memory_pairs {
        if let Some((left_scores, right_scores)) = endpoint_score_nodes {
            let left_rows = reshape(
                tape,
                "selected scores",
                &Check::Full,
                left_scores,
                vec![slot_rows, dims.tokens],
            )?;
            let right_rows = reshape(
                tape,
                "selected scores",
                &Check::Full,
                right_scores,
                vec![slot_rows, dims.tokens],
            )?;
            selected_pair_sums(
                tape,
                "selected scores",
                &Check::Full,
                left_rows,
                right_rows,
                &selection.indices,
                &selection.valid,
                dims.tokens,
            )?
        } else {
            const_zeros(tape, vec![slot_rows, k])?
        }
    } else {
        let pair_score_rows = reshape(
            tape,
            "pair score rows",
            &Check::Full,
            pair_scores.expect("full path materializes pair scores"),
            vec![slot_rows, candidate_count],
        )?;
        gather_last(
            tape,
            "selected scores",
            &Check::Full,
            pair_score_rows,
            &selection.indices,
            k,
        )?
    };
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
        let values =
            PairValue::from_params(&params, "")?.apply(tape, left_content, right_content)?;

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

    let active_read = if active_rows.is_empty() {
        None
    } else {
        Some(gather_rows(
            tape,
            "active reads",
            &Check::Full,
            read_flat,
            &active_rows,
        )?)
    };
    let active_x = if active_rows.is_empty() {
        None
    } else {
        Some(gather_rows(
            tape,
            "active tokens",
            &Check::Full,
            input_flat,
            &active_rows,
        )?)
    };
    let candidate_state = if active_rows.is_empty() {
        state.active_state
    } else {
        let active_read = active_read.expect("active rows have gathered reads");
        let active_x = active_x.expect("active rows have gathered inputs");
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
        if names_prefix != prefix {
            register!("write_gate", write_gate);
        }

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
        // V5.3 observation only. Name the existing pre-gate projection.
        register!("write_projection", delta);
        let mut gated = mul(tape, "updated slot state", &Check::Full, write_gate, delta)?;
        if let Some(feedback_seen) = feedback_seen {
            let feedback_rows: Vec<f64> = active_rows
                .iter()
                .map(|row| {
                    if feedback_seen.data()[*row as usize] {
                        1.0
                    } else {
                        0.0
                    }
                })
                .collect();
            let evidence_gate = tape.push(
                "feedback writeback gate",
                &Check::Full,
                vec![active_count, 1, 1],
                feedback_rows,
                Vjp::Const,
            )?;
            register!("feedback_writeback_gate", evidence_gate);
            gated = broadcast_mul(
                tape,
                "feedback gated slot delta",
                &Check::Full,
                gated,
                evidence_gate,
            )?;
        }
        add(
            tape,
            "updated slot state",
            &Check::Full,
            state.active_state,
            gated,
        )?
    };

    if !final_round {
        register!("candidate_state", candidate_state);
        return Ok(Built {
            pulses,
            // Intermediate outputs are intentionally not materialized; this
            // placeholder is ignored by the recurrent wrapper.
            output: input,
            names,
            round_selections: vec![selection.clone()],
            selection,
            candidate_state: Some(candidate_state),
            round_params: vec![params.clone()],
            params,
        });
    }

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
        let active_read = active_read.expect("active rows have gathered reads");
        let active_x = active_x.expect("active rows have gathered inputs");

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
        let residual_active = if let Some(p) = pulses.as_ref().filter(|p| p.writes()) {
            let gate = p.gate(tape, pool_query, pool_scores, params["pool_state.weight"])?;
            register!("population_gate", gate);
            p.pool(tape, active_x, residual_active, gate)?
        } else {
            residual_active
        };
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
    register!("candidate_state", candidate_state);
    register!("residual", residual);

    let output = add(tape, "output", &Check::Full, input, residual)?;
    register!("output", output);

    Ok(Built {
        pulses,
        output,
        names,
        round_selections: vec![selection.clone()],
        selection,
        candidate_state: Some(candidate_state),
        round_params: vec![params.clone()],
        params,
    })
}

/// Compact endpoint projection for the left or right role.
fn endpoint_address(
    tape: &mut Tape,
    label: &str,
    edges: Option<&EdgeRows>,
    address: NodeId,
    weight: NodeId,
    dims: Dims,
    compact_endpoint_tokens: Option<&[u32]>,
) -> Result<NodeId> {
    // The reference projects each endpoint token once (`pairs_by_endpoint`
    // collapses the target axis) and scatters the result onto `[B * T, W]`.
    let owned_endpoint_tokens;
    let endpoint_tokens = if let Some(tokens) = compact_endpoint_tokens {
        tokens
    } else {
        let mut tokens = edges
            .ok_or_else(|| Error::Shape("endpoint edges are missing".to_owned()))?
            .source
            .clone();
        tokens.sort_unstable();
        tokens.dedup();
        owned_endpoint_tokens = tokens;
        &owned_endpoint_tokens
    };
    if endpoint_tokens.is_empty() {
        return const_zeros(tape, vec![dims.input_rows(), dims.width]);
    }
    let endpoint_address = gather_rows(tape, label, &Check::Full, address, endpoint_tokens)?;
    let projected = linear(tape, label, &Check::Full, endpoint_address, weight, None)?;
    scatter_add_rows(
        tape,
        label,
        &Check::Full,
        projected,
        endpoint_tokens,
        dims.input_rows(),
    )
}

fn should_stream_endpoint_selection(
    low_memory_pairs: bool,
    stream_endpoint_selection: bool,
    use_cuda_pair_selector: bool,
) -> bool {
    low_memory_pairs && stream_endpoint_selection && !use_cuda_pair_selector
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

/// Materialize the source mask only for the CPU pair-selection call.
fn compact_position_source_mask(mask: &Mask, causal: bool) -> Result<Vec<bool>> {
    let shape = mask.shape();
    if shape.len() != 2 {
        return Err(Error::Shape(format!(
            "valid must have shape [B, T], got {shape:?}"
        )));
    }
    let (batch, tokens) = (shape[0], shape[1]);
    let edge_count = crate::tensor::numel(&[batch, tokens, tokens])?;
    let valid_count = crate::tensor::numel(&[batch, tokens])?;
    if mask.data().len() != valid_count {
        return Err(Error::Shape(
            "valid mask storage does not match its shape".to_owned(),
        ));
    }
    let mut source_mask = vec![false; edge_count];
    for item in 0..batch {
        for target in 0..tokens {
            for source in 0..tokens {
                let visible = if causal {
                    source < target
                } else {
                    source != target
                };
                let flat = (item * tokens + target) * tokens + source;
                source_mask[flat] = mask.data()[item * tokens + target]
                    && mask.data()[item * tokens + source]
                    && visible;
            }
        }
    }
    Ok(source_mask)
}

/// Build only the endpoint score indices needed by compact CPU training.
/// This avoids retaining an additional `usize` edge list in CompactMasks.
#[cfg(test)]
fn compact_position_endpoint_edges(
    mask: &Mask,
    causal: bool,
    pair_target_rows: &[usize],
    tokens: usize,
) -> Result<EdgeRows> {
    let shape = mask.shape();
    if shape.len() != 2 || shape[1] != tokens {
        return Err(Error::Shape(format!(
            "valid must have shape [B, {tokens}], got {shape:?}"
        )));
    }
    let batch = shape[0];
    let _ = crate::tensor::numel(&[batch, tokens, tokens])?;
    let valid_count = crate::tensor::numel(&[batch, tokens])?;
    if mask.data().len() != valid_count {
        return Err(Error::Shape(
            "valid mask storage does not match its shape".to_owned(),
        ));
    }

    let mut edge_count = 0usize;
    for &target_row in pair_target_rows {
        let item = target_row / tokens;
        let target = target_row % tokens;
        for source in 0..tokens {
            let visible = if causal {
                source < target
            } else {
                source != target
            };
            if visible && mask.data()[item * tokens + target] && mask.data()[item * tokens + source]
            {
                edge_count = edge_count.checked_add(1).ok_or_else(|| {
                    Error::Overflow("endpoint edge count overflows usize".to_owned())
                })?;
            }
        }
    }

    let mut edges = EdgeRows {
        target: Vec::with_capacity(edge_count),
        source: Vec::with_capacity(edge_count),
        flat: Vec::with_capacity(edge_count),
    };
    for &target_row in pair_target_rows {
        let item = target_row / tokens;
        let target = target_row % tokens;
        for source in 0..tokens {
            let visible = if causal {
                source < target
            } else {
                source != target
            };
            if !visible
                || !mask.data()[item * tokens + target]
                || !mask.data()[item * tokens + source]
            {
                continue;
            }
            let source_row = item * tokens + source;
            let flat = target_row * tokens + source;
            edges.target.push(to_u32(target_row)?);
            edges.source.push(to_u32(source_row)?);
            edges.flat.push(to_u32(flat)?);
        }
    }
    Ok(edges)
}

/// Sorted unique endpoint tokens for targets that actually have pairs.
fn compact_position_endpoint_tokens(
    mask: &Mask,
    causal: bool,
    pair_target_rows: &[usize],
) -> Result<Vec<u32>> {
    let shape = mask.shape();
    if shape.len() != 2 {
        return Err(Error::Shape(format!(
            "valid must have shape [B, T], got {shape:?}"
        )));
    }
    let (batch, tokens) = (shape[0], shape[1]);
    let valid_count = crate::tensor::numel(&[batch, tokens])?;
    if mask.data().len() != valid_count {
        return Err(Error::Shape(
            "valid mask storage does not match its shape".to_owned(),
        ));
    }
    if tokens == 0 || pair_target_rows.is_empty() {
        return Ok(Vec::new());
    }

    let mut last_pair_target = vec![None; batch];
    for &row in pair_target_rows {
        last_pair_target[row / tokens] = Some(row % tokens);
    }
    let mut endpoints = Vec::new();
    for (item, last_target) in last_pair_target.into_iter().enumerate() {
        let Some(last_target) = last_target else {
            continue;
        };
        let row = &mask.data()[item * tokens..(item + 1) * tokens];
        let source_limit = if causal { last_target } else { tokens };
        for (source, &is_valid) in row.iter().enumerate().take(source_limit) {
            if is_valid {
                endpoints.push(to_u32(item * tokens + source)?);
            }
        }
    }
    Ok(endpoints)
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

/// Flat `[B*T]` rows that occur as a source in at least one legal edge.
///
/// Compact CPU position attention consumes address/content on their `[B,T,W]`
/// grid directly, so it does not need the expanded `(target, source)` edge
/// arrays. Derive the same sorted unique source rows from each validity row:
/// causal mode excludes its final valid token, while bidirectional mode needs
/// at least two valid tokens and then includes every valid token.
fn compact_position_source_tokens(mask: &Mask, causal: bool) -> Result<Vec<u32>> {
    let shape = mask.shape();
    if shape.len() != 2 {
        return Err(Error::Shape(format!(
            "valid must have shape [B, T], got {shape:?}"
        )));
    }
    let (batch, tokens) = (shape[0], shape[1]);
    if tokens == 0 {
        return Err(Error::Shape(
            "source tokens require a non-empty token dimension".to_owned(),
        ));
    }
    let expected = batch
        .checked_mul(tokens)
        .ok_or_else(|| Error::Overflow("source row count overflows usize".to_owned()))?;
    if mask.data().len() != expected {
        return Err(Error::Shape(
            "valid mask storage does not match its shape".to_owned(),
        ));
    }
    let mut rows = Vec::new();
    for (item, valid_row) in mask.data().chunks_exact(tokens).enumerate() {
        if causal {
            let Some(last_valid) = valid_row.iter().rposition(|&valid| valid) else {
                continue;
            };
            for (source, &valid) in valid_row.iter().enumerate().take(last_valid) {
                if valid {
                    let flat = item
                        .checked_mul(tokens)
                        .and_then(|base| base.checked_add(source))
                        .ok_or_else(|| {
                            Error::Overflow("source row index overflows usize".into())
                        })?;
                    rows.push(to_u32(flat)?);
                }
            }
        } else if valid_row.iter().filter(|&&valid| valid).take(2).count() == 2 {
            for (source, &valid) in valid_row.iter().enumerate() {
                if valid {
                    let flat = item
                        .checked_mul(tokens)
                        .and_then(|base| base.checked_add(source))
                        .ok_or_else(|| {
                            Error::Overflow("source row index overflows usize".into())
                        })?;
                    rows.push(to_u32(flat)?);
                }
            }
        }
    }
    Ok(rows)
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
    use super::{
        EdgeRows, Options, build, compact_position_endpoint_edges,
        compact_position_endpoint_tokens, compact_position_source_mask,
        compact_position_source_tokens, expand_pair_mask, expand_source_mask,
        should_stream_endpoint_selection, to_valid_rows,
    };
    use crate::config::CoreConfig;
    use crate::error::Error;
    use crate::masks::{CompactMasks, CompactPositionMasks, Masks};
    use crate::tape::{Check, NodeId, Tape};
    use crate::tensor::Mask;
    use crate::weights::{CORE_PARAM_ORDER, Weights, init_core, init_lm};

    fn core_config() -> CoreConfig {
        CoreConfig::new(3, 4, 2, 2, 6).unwrap()
    }

    #[test]
    fn shared_rounds_recur_state_and_accumulate_gradient_on_one_parameter_leaf() {
        let config = core_config();
        let weights = init_core(&config, 37);
        let mut tape = Tape::new();
        let input_values = (0..9).map(|i| (i as f64 - 3.0) / 7.0).collect::<Vec<_>>();
        let input = tape
            .leaf("x", &Check::Full, vec![1, 3, 3], input_values)
            .unwrap();
        let valid = Mask::new(vec![1, 3], vec![true; 3]).unwrap();
        let built = build(
            &mut tape,
            &weights,
            &config,
            input,
            &valid,
            2,
            Options {
                causal: true,
                low_memory_pairs: true,
                compact_position_attention: true,
                ..Options::default()
            },
        )
        .unwrap();

        let first_candidate = tape.value(built.names["rounds.0.candidate_state"]).unwrap();
        let second_start = tape.value(built.names["rounds.1.slot_state"]).unwrap();
        let inactive_row = config.slots * config.width;
        assert_eq!(first_candidate.data(), &second_start.data()[inactive_row..]);
        assert_ne!(
            &tape
                .value(built.names["rounds.0.slot_state"])
                .unwrap()
                .data()[inactive_row..],
            first_candidate.data(),
            "the write pass must change at least one active slot"
        );

        let parameter = built.round_params[0]["write_gate.weight"];
        assert_eq!(parameter, built.round_params[1]["write_gate.weight"]);
        assert!(!built.names.contains_key("rounds.0.output"));
        assert!(!built.names.contains_key("rounds.0.pool_weights"));
        let seed = |gate: NodeId| {
            let len = tape.value(gate).unwrap().numel();
            vec![1.0; len]
        };
        let first_gate = built.names["rounds.0.write_gate"];
        let second_gate = built.names["rounds.1.write_gate"];
        let first_grads = tape.backward(&[(first_gate, seed(first_gate))]).unwrap();
        let second_grads = tape.backward(&[(second_gate, seed(second_gate))]).unwrap();
        let first = first_grads[parameter.index()].as_ref().unwrap();
        let second = second_grads[parameter.index()].as_ref().unwrap();
        assert!(first.iter().any(|value| *value != 0.0));
        assert!(second.iter().any(|value| *value != 0.0));

        let combined = tape
            .backward(&[
                (first_gate, seed(first_gate)),
                (second_gate, seed(second_gate)),
            ])
            .unwrap();
        let actual = combined[parameter.index()].as_ref().unwrap();
        for ((actual, first), second) in actual.iter().zip(first).zip(second) {
            assert!((actual - first - second).abs() <= 1e-10);
        }
    }

    #[test]
    fn non_final_round_skips_an_overflowing_unused_residual() {
        let config = CoreConfig::new(1, 1, 1, 1, 2).unwrap();
        let mut weights = init_core(&config, 41);
        for (name, value) in [
            ("init_target.weight", 0.0),
            ("init_target.bias", 0.0),
            ("slot_ids", 0.0),
            ("address.weight", 0.0),
            ("content.weight", 1.0),
            ("position_query_x.weight", 0.0),
            ("position_query_state.weight", 0.0),
            ("pair_query_x.weight", 0.0),
            ("pair_query_state.weight", 0.0),
            ("pair_left_address.weight", 0.0),
            ("pair_right_address.weight", 0.0),
            ("pair_left_role", 0.0),
            ("pair_right_role", 0.0),
            ("pair_value.0.weight", 0.0),
            ("pair_value.0.bias", 0.0),
            ("pair_value.2.weight", 0.0),
            ("pair_value.2.bias", 0.0),
            ("read_gate.weight", 0.0),
            ("read_gate.bias", 0.0),
            ("write_gate.weight", 0.0),
            ("write_gate.bias", 0.0),
            ("write_delta.weight", 4.0),
            ("pool_query.weight", 0.0),
            ("pool_state.weight", 0.0),
            ("read_payload.weight", 4.0),
            ("state_payload.weight", -1.0),
            ("output.weight", 1.0e308),
        ] {
            weights.tensor_mut(name).unwrap().data_mut().fill(value);
        }
        let valid = Mask::new(vec![1, 2], vec![true, true]).unwrap();
        let mut tape = Tape::new();
        let input = tape
            .leaf("x", &Check::Full, vec![1, 2, 1], vec![1.0, 1.0])
            .unwrap();
        let built = build(
            &mut tape,
            &weights,
            &config,
            input,
            &valid,
            2,
            Options {
                causal: true,
                low_memory_pairs: true,
                compact_position_attention: true,
                ..Options::default()
            },
        )
        .unwrap();
        assert!(tape.value(built.output).unwrap().is_finite());
        assert!(!built.names.contains_key("rounds.0.residual"));
        assert!(!built.names.contains_key("rounds.0.output"));
        assert_eq!(
            tape.value(built.names["rounds.0.candidate_state"])
                .unwrap()
                .data(),
            &[2.0]
        );
        assert_eq!(
            tape.value(built.names["rounds.1.candidate_state"])
                .unwrap()
                .data(),
            &[4.0]
        );
    }

    #[test]
    fn compact_position_source_tokens_match_expanded_edge_deduplication() {
        for batch in 1..=2 {
            for tokens in 1..=5 {
                let values = batch * tokens;
                for bits in 0usize..(1usize << values) {
                    let valid = Mask::new(
                        vec![batch, tokens],
                        (0..values).map(|index| bits & (1 << index) != 0).collect(),
                    )
                    .unwrap();
                    for causal in [false, true] {
                        let masks = Masks::build(&valid, causal).unwrap();
                        let edges = EdgeRows::split(masks.source_rows(), tokens).unwrap();
                        let mut expected = edges.source;
                        expected.sort_unstable();
                        expected.dedup();
                        assert_eq!(
                            compact_position_source_tokens(&valid, causal).unwrap(),
                            expected,
                            "batch={batch} tokens={tokens} bits={bits:#b} causal={causal}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn compact_position_masks_and_endpoints_match_expanded_indices() {
        for batch in 1..=2 {
            for tokens in 1..=5 {
                let values = batch * tokens;
                for bits in 0usize..(1usize << values) {
                    let valid = Mask::new(
                        vec![batch, tokens],
                        (0..values).map(|index| bits & (1 << index) != 0).collect(),
                    )
                    .unwrap();
                    for causal in [false, true] {
                        let expanded = CompactMasks::build(&valid, causal).unwrap();
                        let compact = CompactPositionMasks::build(&valid, causal).unwrap();
                        assert_eq!(
                            compact_position_source_mask(&valid, causal).unwrap(),
                            expanded.source_mask().data(),
                            "source mask: batch={batch} tokens={tokens} bits={bits:#b} causal={causal}"
                        );

                        let edges = compact_position_endpoint_edges(
                            &valid,
                            causal,
                            compact.pair_target_rows(),
                            tokens,
                        )
                        .unwrap();
                        let expected_edges =
                            EdgeRows::split(expanded.left_endpoint_rows(), tokens).unwrap();
                        assert_eq!(edges.target, expected_edges.target);
                        assert_eq!(edges.source, expected_edges.source);
                        assert_eq!(edges.flat, expected_edges.flat);

                        let mut expected_tokens = expected_edges.source;
                        expected_tokens.sort_unstable();
                        expected_tokens.dedup();
                        assert_eq!(
                            compact_position_endpoint_tokens(
                                &valid,
                                causal,
                                compact.pair_target_rows(),
                            )
                            .unwrap(),
                            expected_tokens,
                            "endpoint tokens: batch={batch} tokens={tokens} bits={bits:#b} causal={causal}"
                        );
                    }
                }
            }
        }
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
        let built = build(
            &mut tape,
            weights,
            config,
            input,
            &mask,
            1,
            Options {
                causal,
                ..Options::default()
            },
        )
        .unwrap();
        (tape, input, built)
    }

    fn run_compact_position(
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
        let built = build(
            &mut tape,
            weights,
            config,
            input,
            &mask,
            1,
            Options {
                causal,
                low_memory_pairs: true,
                compact_position_attention: true,
                stream_endpoint_selection: true,
                ..Options::default()
            },
        )
        .unwrap();
        (tape, input, built)
    }

    fn run_endpoint_selection(
        weights: &Weights,
        config: &CoreConfig,
        input_values: Vec<f64>,
        shape: Vec<usize>,
        valid: Vec<bool>,
        causal: bool,
        stream_endpoint_selection: bool,
    ) -> (Tape, NodeId, super::Built) {
        let mut tape = Tape::new();
        let input = tape
            .leaf("x", &Check::Full, shape.clone(), input_values)
            .unwrap();
        let mask = Mask::new(vec![shape[0], shape[1]], valid).unwrap();
        let built = build(
            &mut tape,
            weights,
            config,
            input,
            &mask,
            1,
            Options {
                causal,
                low_memory_pairs: true,
                stream_endpoint_selection,
                ..Options::default()
            },
        )
        .unwrap();
        (tape, input, built)
    }

    fn assert_endpoint_selection_parity(causal: bool) {
        let config = core_config();
        let weights = masked_weights(&config, |_| {});
        let shape = vec![2, 6, config.input_width];
        let input_values = (0..shape.iter().product())
            .map(|index| (index as f64 - 17.0) / 29.0)
            .collect::<Vec<_>>();
        let valid = vec![
            true, true, false, true, true, false, true, false, true, true, true, false,
        ];
        let (full_tape, full_input, full) = run_endpoint_selection(
            &weights,
            &config,
            input_values.clone(),
            shape.clone(),
            valid.clone(),
            causal,
            false,
        );
        let (stream_tape, stream_input, stream) = run_endpoint_selection(
            &weights,
            &config,
            input_values,
            shape.clone(),
            valid,
            causal,
            true,
        );

        assert_eq!(full.selection, stream.selection);
        assert_eq!(
            full_tape.value(full.output),
            stream_tape.value(stream.output)
        );
        assert_eq!(
            full.names.keys().collect::<Vec<_>>(),
            stream.names.keys().collect::<Vec<_>>()
        );
        assert!(full.names.contains_key("position_scores"));
        assert!(full.names.contains_key("position_weights"));
        assert!(!full.names.contains_key("pair_scores"));
        for name in [
            "position_scores",
            "position_weights",
            "pair_query",
            "left_address",
            "right_address",
            "selected_scores",
            "selected_weights",
        ] {
            assert_eq!(
                full_tape.value(full.names[name]),
                stream_tape.value(stream.names[name]),
                "named node {name}, causal={causal}"
            );
        }

        let cotangent = (0..shape[0] * shape[1] * config.input_width)
            .map(|index| (23.0 - index as f64) / 31.0)
            .collect::<Vec<_>>();
        let full_gradients = full_tape
            .backward(&[(full.output, cotangent.clone())])
            .unwrap();
        let stream_gradients = stream_tape.backward(&[(stream.output, cotangent)]).unwrap();
        assert_eq!(
            full_gradients[full_input.index()],
            stream_gradients[stream_input.index()],
            "input gradient, causal={causal}"
        );
        for (name, full_id) in &full.params {
            assert_eq!(
                full_gradients[full_id.index()],
                stream_gradients[stream.params[name].index()],
                "parameter gradient {name}, causal={causal}"
            );
        }
    }

    #[test]
    fn host_endpoint_streaming_flag_matches_noncompact_builder_bitwise() {
        assert_endpoint_selection_parity(false);
        assert_endpoint_selection_parity(true);
    }

    #[test]
    fn explicit_cuda_pair_selector_takes_precedence_over_endpoint_streaming() {
        assert!(should_stream_endpoint_selection(true, true, false));
        assert!(!should_stream_endpoint_selection(true, true, true));
        assert!(!should_stream_endpoint_selection(true, false, false));
        assert!(!should_stream_endpoint_selection(false, true, false));
    }

    #[cfg(all(feature = "cuda", unix))]
    #[test]
    #[ignore = "requires CUDA-capable 64-bit Linux with libcuda and cuBLAS"]
    fn cuda_host_endpoint_streaming_matches_materialized_endpoint_graph() {
        use crate::gpu::CudaBackend;

        let cuda = CudaBackend::open(0, 512 << 20).unwrap();
        let config = core_config();
        let weights = masked_weights(&config, |_| {});
        let shape = vec![2, 6, config.input_width];
        let input_values = (0..shape.iter().product())
            .map(|index| (index as f64 - 17.0) / 29.0)
            .collect::<Vec<_>>();
        let valid = Mask::new(
            vec![2, 6],
            vec![
                true, true, false, true, true, false, true, false, true, true, true, false,
            ],
        )
        .unwrap();
        let run = |stream_endpoint_selection| {
            let mut tape = Tape::with_cuda(cuda.clone());
            let input = tape
                .leaf("x", &Check::Full, shape.clone(), input_values.clone())
                .unwrap();
            let built = build(
                &mut tape,
                &weights,
                &config,
                input,
                &valid,
                1,
                Options {
                    causal: true,
                    low_memory_pairs: true,
                    stream_endpoint_selection,
                    ..Options::default()
                },
            )
            .unwrap();
            (tape, input, built)
        };
        let (full_tape, full_input, full) = run(false);
        let (stream_tape, stream_input, stream) = run(true);
        assert_eq!(full.selection, stream.selection);
        assert_eq!(
            full.names.keys().collect::<Vec<_>>(),
            stream.names.keys().collect::<Vec<_>>()
        );

        let assert_close = |left: &[f64], right: &[f64], label: &str| {
            assert_eq!(left.len(), right.len(), "{label} extent");
            for (index, (&actual, &expected)) in left.iter().zip(right).enumerate() {
                assert!(
                    (actual - expected).abs() <= 2e-4 * (1.0 + expected.abs()),
                    "{label}[{index}]: {actual} vs {expected}"
                );
            }
        };
        assert_close(
            full_tape.value(full.output).unwrap().data(),
            stream_tape.value(stream.output).unwrap().data(),
            "output",
        );
        for name in [
            "position_scores",
            "position_weights",
            "pair_query",
            "left_address",
            "right_address",
            "selected_scores",
            "selected_weights",
        ] {
            assert_eq!(
                full_tape.value(full.names[name]).unwrap().shape(),
                stream_tape.value(stream.names[name]).unwrap().shape(),
                "named node {name} shape"
            );
            assert_close(
                full_tape.value(full.names[name]).unwrap().data(),
                stream_tape.value(stream.names[name]).unwrap().data(),
                name,
            );
        }

        let cotangent = (0..shape[0] * shape[1] * config.input_width)
            .map(|index| (23.0 - index as f64) / 31.0)
            .collect::<Vec<_>>();
        let full_gradients = full_tape
            .backward(&[(full.output, cotangent.clone())])
            .unwrap();
        let stream_gradients = stream_tape.backward(&[(stream.output, cotangent)]).unwrap();
        assert_close(
            full_gradients[full_input.index()].as_deref().unwrap(),
            stream_gradients[stream_input.index()].as_deref().unwrap(),
            "input gradient",
        );
        for (name, full_id) in &full.params {
            assert_close(
                full_gradients[full_id.index()].as_deref().unwrap(),
                stream_gradients[stream.params[name].index()]
                    .as_deref()
                    .unwrap(),
                name,
            );
        }
    }

    fn assert_compact_position_parity(causal: bool, valid: Vec<bool>) {
        let config = CoreConfig::new(3, 4, 2, 3, 6).unwrap();
        let weights = masked_weights(&config, |_| {});
        let input_values: Vec<f64> = (0..2 * 6 * 3)
            .map(|index| (index as f64 - 13.0) / 19.0)
            .collect();
        let shape = vec![2, 6, 3];
        let (dense_tape, dense_input, dense) = run(
            &weights,
            &config,
            input_values.clone(),
            shape.clone(),
            valid.clone(),
            causal,
        );
        let (compact_tape, compact_input, compact) =
            run_compact_position(&weights, &config, input_values, shape, valid, causal);

        assert!(dense.names.contains_key("position_scores"));
        assert!(dense.names.contains_key("position_weights"));
        assert!(!compact.names.contains_key("position_scores"));
        assert!(!compact.names.contains_key("position_weights"));
        let dense_read = dense_tape.value(dense.names["position_read"]).unwrap();
        let compact_read = compact_tape.value(compact.names["position_read"]).unwrap();
        assert_eq!(dense_read.shape(), &[2, 6, 2, 4]);
        assert_eq!(compact_read.shape(), &[2, 6, 2, 4]);
        assert_eq!(dense_read, compact_read);
        assert_eq!(
            dense_tape.value(dense.output).unwrap(),
            compact_tape.value(compact.output).unwrap()
        );

        let cotangent: Vec<f64> = (0..2 * 6 * 3)
            .map(|index| (17.0 - index as f64) / 23.0)
            .collect();
        let dense_gradients = dense_tape
            .backward(&[(dense.output, cotangent.clone())])
            .unwrap();
        let compact_gradients = compact_tape
            .backward(&[(compact.output, cotangent)])
            .unwrap();
        for (name, node) in &dense.params {
            assert_eq!(
                dense_gradients[node.index()],
                compact_gradients[compact.params[name].index()],
                "parameter gradient {name}, causal={causal}"
            );
        }
        assert_eq!(
            dense_gradients[dense_input.index()],
            compact_gradients[compact_input.index()],
            "input gradient, causal={causal}"
        );
    }

    #[test]
    fn compact_position_attention_matches_dense_forward_and_gradients_with_gaps() {
        // Includes causal rows with no sources and exactly one source, plus a
        // second example with only one valid token (fully masked attention).
        let valid = vec![
            true, false, true, true, false, true, false, true, false, false, false, false,
        ];
        assert_compact_position_parity(true, valid.clone());
        assert_compact_position_parity(false, valid);
    }

    #[test]
    fn compact_position_attention_ignores_non_finite_masked_queries_and_keys() {
        use crate::tape::ops_pair::position_attention;

        let mut tape = Tape::new();
        let query = tape
            .leaf(
                "query",
                &Check::None,
                vec![1, 3, 2, 2],
                vec![
                    1.0,
                    -1.0,
                    0.5,
                    0.25,
                    f64::NAN,
                    f64::INFINITY,
                    2.0,
                    1.0,
                    -0.5,
                    0.75,
                    0.2,
                    -0.3,
                ],
            )
            .unwrap();
        let address = tape
            .leaf(
                "address",
                &Check::None,
                vec![1, 3, 2],
                vec![0.5, 0.25, f64::NAN, f64::INFINITY, -1.0, 2.0],
            )
            .unwrap();
        let content = tape
            .leaf(
                "content",
                &Check::Full,
                vec![1, 3, 2],
                vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            )
            .unwrap();
        let valid = Mask::new(vec![1, 3], vec![true, false, true]).unwrap();
        let output = position_attention(
            &mut tape,
            "position read",
            &Check::Full,
            query,
            address,
            content,
            &valid,
            false,
        )
        .unwrap();
        let value = tape.value(output).unwrap();
        assert!(value.is_finite());
        assert_eq!(&value.data()[4..8], &[0.0; 4]);
        assert_eq!(value.shape(), &[1, 3, 2, 2]);
    }

    #[test]
    fn compact_streaming_checks_unselected_endpoint_product_overflow() {
        let config = CoreConfig::new(1, 1, 1, 1, 4).unwrap();
        let weights = masked_weights(&config, |weights| {
            for name in CORE_PARAM_ORDER {
                for value in weights.tensor_mut(name).unwrap().data_mut() {
                    *value = 0.0;
                }
            }
            weights.tensor_mut("address.weight").unwrap().data_mut()[0] = 1.0;
            weights
                .tensor_mut("pair_query_x.weight")
                .unwrap()
                .data_mut()[0] = 1.0;
            weights
                .tensor_mut("pair_left_address.weight")
                .unwrap()
                .data_mut()[0] = 1.0;
        });
        let input_values = vec![-1e308, 0.0, 0.0, 2.0];
        let valid = Mask::new(vec![1, 4], vec![true, true, true, true]).unwrap();

        // At the last causal target, the left endpoint at source zero would
        // overflow (2 * -1e308). Its pair sum cannot be selected as a finite
        // result, while pairs between the two zero-address sources have score
        // zero and would win top-1. Check::Full still inspects every legal
        // endpoint before discrete top-k selection in both graph builders.
        let run = |compact_position: bool| {
            let mut tape = Tape::new();
            let input = tape
                .leaf("x", &Check::Full, vec![1, 4, 1], input_values.clone())
                .unwrap();
            build(
                &mut tape,
                &weights,
                &config,
                input,
                &valid,
                1,
                Options {
                    causal: true,
                    low_memory_pairs: true,
                    compact_position_attention: compact_position,
                    stream_endpoint_selection: compact_position,
                    ..Options::default()
                },
            )
            .map(|_| ())
        };

        let expected = Error::NonFinite("left proposal products".to_owned());
        assert_eq!(run(false).unwrap_err(), expected);
        assert_eq!(run(true).unwrap_err(), expected);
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
        let built = build(
            &mut tape,
            &weights,
            &config,
            input,
            &mask,
            1,
            Options {
                prefix: "core.",
                ..Options::default()
            },
        )
        .unwrap();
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
        let error = build(
            &mut tape,
            &broken,
            &config,
            input,
            &mask,
            1,
            Options {
                prefix: "core.",
                ..Options::default()
            },
        )
        .unwrap_err();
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
