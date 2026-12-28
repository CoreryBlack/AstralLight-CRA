//! Candidate-keyed differentiable slot memory plans.
//!
//! Plans are supplied by the caller from public action/event history. A plan
//! is bound to the exact token transcript so it cannot silently be replayed on
//! another rollout. The LM scans only the unprocessed suffix, reads explicitly
//! selected candidate lanes, and writes a candidate lane only after a complete
//! public event has entered the prefix.

use std::collections::BTreeMap;

use crate::error::{Error, Result};
use crate::masks::Masks;
use crate::tape::ops_elementwise::{add, broadcast_mul, broadcast_to, concat_last, scale, sigmoid};
use crate::tape::ops_index::{gather_rows, reshape, scatter_add_rows, sum_axis};
use crate::tape::ops_linear::linear;
use crate::tape::ops_pair::matmul;
use crate::tape::{Check, NodeId, Tape};
use crate::tensor::{Mask, Tensor};

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum CandidateMemoryEvent {
    /// A public CandidateProposed acknowledgement. Parent lanes are averaged
    /// and passed through the learned write gate to initialize the new lane.
    Proposed {
        candidate_id: usize,
        parent_ids: Vec<usize>,
    },
    /// A complete ProbeObserved receipt. Numeric values are represented by
    /// preceding transcript tokens and read through the causal core context.
    ProbeObserved { candidate_id: usize },
    /// A public rollback acknowledgement.
    Rejected { candidate_id: usize },
}

/// Per-sequence plan for candidate-specific persistent slots.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct CandidateMemoryPlan {
    transcript_ids: Vec<i64>,
    transcript_fingerprint: u64,
    candidate_token_ids: Vec<i64>,
    processed_prefix_len: usize,
    /// Explicit candidate lanes visible to the query at each token position.
    /// These are averaged only among the named lanes, never across the bank.
    read_lanes_by_token: Vec<Vec<usize>>,
    /// Score each candidate lane against its own token ID at this position.
    score_candidate_ids_by_token: Vec<bool>,
    /// Event is attached to the last token of a complete public event block.
    events_by_token: Vec<Option<CandidateMemoryEvent>>,
}

impl CandidateMemoryPlan {
    pub fn new(
        transcript_ids: Vec<i64>,
        candidate_token_ids: Vec<i64>,
        processed_prefix_len: usize,
        read_lanes_by_token: Vec<Vec<usize>>,
        score_candidate_ids_by_token: Vec<bool>,
        events_by_token: Vec<Option<CandidateMemoryEvent>>,
    ) -> Result<Self> {
        let token_count = transcript_ids.len();
        let candidate_count = candidate_token_ids.len();
        if candidate_count == 0 || candidate_count > 64 {
            return Err(Error::Config(
                "candidate memory requires 1..=64 candidate token IDs".into(),
            ));
        }
        if processed_prefix_len > token_count {
            return Err(Error::Value(
                "processed prefix exceeds candidate memory transcript".into(),
            ));
        }
        if read_lanes_by_token.len() != token_count
            || score_candidate_ids_by_token.len() != token_count
            || events_by_token.len() != token_count
        {
            return Err(Error::Shape(
                "candidate memory plan vectors must match transcript length".into(),
            ));
        }
        let mut tokens = candidate_token_ids.clone();
        tokens.sort_unstable();
        if tokens.windows(2).any(|pair| pair[0] == pair[1])
            || candidate_token_ids.iter().any(|token| *token < 0)
        {
            return Err(Error::Value(
                "candidate token IDs must be unique non-negative values".into(),
            ));
        }
        for (position, lanes) in read_lanes_by_token.iter().enumerate() {
            let mut unique = lanes.clone();
            unique.sort_unstable();
            if unique.windows(2).any(|pair| pair[0] == pair[1])
                || lanes.iter().any(|lane| *lane >= candidate_count)
            {
                return Err(Error::Value(format!(
                    "invalid or repeated candidate read lane at token {position}"
                )));
            }
        }
        for position in 0..token_count {
            if events_by_token[position].is_some() && position < processed_prefix_len {
                return Err(Error::Value(
                    "incremental plans cannot replay events in processed prefixes".into(),
                ));
            }
            if let Some(event) = &events_by_token[position] {
                let candidate = match event {
                    CandidateMemoryEvent::Proposed {
                        candidate_id,
                        parent_ids,
                    } => {
                        let mut parents = parent_ids.clone();
                        parents.sort_unstable();
                        if parents.windows(2).any(|pair| pair[0] == pair[1])
                            || parents.iter().any(|id| *id >= candidate_count)
                            || parents.contains(candidate_id)
                        {
                            return Err(Error::Value(format!(
                                "invalid or repeated parent lane at token {position}"
                            )));
                        }
                        *candidate_id
                    }
                    CandidateMemoryEvent::ProbeObserved { candidate_id }
                    | CandidateMemoryEvent::Rejected { candidate_id } => *candidate_id,
                };
                if candidate >= candidate_count {
                    return Err(Error::Value(format!(
                        "candidate event lane {candidate} is outside bank"
                    )));
                }
            }
        }
        if processed_prefix_len == 0 {
            let mut proposed = vec![false; candidate_count];
            let mut rejected = vec![false; candidate_count];
            for position in 0..token_count {
                for &lane in &read_lanes_by_token[position] {
                    if !proposed[lane] || rejected[lane] {
                        return Err(Error::Value(format!(
                            "candidate lane {lane} is read before its proposal or after rollback at token {position}"
                        )));
                    }
                }
                match &events_by_token[position] {
                    Some(CandidateMemoryEvent::Proposed {
                        candidate_id,
                        parent_ids,
                    }) => {
                        if proposed[*candidate_id] || rejected[*candidate_id] {
                            return Err(Error::Value(format!(
                                "candidate lane {candidate_id} is proposed more than once"
                            )));
                        }
                        if parent_ids
                            .iter()
                            .any(|parent| !proposed[*parent] || rejected[*parent])
                        {
                            return Err(Error::Value(format!(
                                "candidate parent is not a live prior lane at token {position}"
                            )));
                        }
                        proposed[*candidate_id] = true;
                    }
                    Some(CandidateMemoryEvent::ProbeObserved { candidate_id }) => {
                        if !proposed[*candidate_id] || rejected[*candidate_id] {
                            return Err(Error::Value(format!(
                                "candidate feedback precedes proposal or follows rollback at token {position}"
                            )));
                        }
                    }
                    Some(CandidateMemoryEvent::Rejected { candidate_id }) => {
                        if !proposed[*candidate_id] || rejected[*candidate_id] {
                            return Err(Error::Value(format!(
                                "candidate rollback precedes proposal or repeats at token {position}"
                            )));
                        }
                        rejected[*candidate_id] = true;
                    }
                    None => {}
                }
            }
        }
        let transcript_fingerprint = fingerprint(&transcript_ids);
        Ok(Self {
            transcript_ids,
            transcript_fingerprint,
            candidate_token_ids,
            processed_prefix_len,
            read_lanes_by_token,
            score_candidate_ids_by_token,
            events_by_token,
        })
    }

    pub fn candidate_count(&self) -> usize {
        self.candidate_token_ids.len()
    }

    pub fn token_count(&self) -> usize {
        self.transcript_ids.len()
    }

    pub fn processed_prefix_len(&self) -> usize {
        self.processed_prefix_len
    }

    pub fn transcript_ids(&self) -> &[i64] {
        &self.transcript_ids
    }

    pub(crate) fn read_lanes(&self, position: usize) -> &[usize] {
        &self.read_lanes_by_token[position]
    }

    pub(crate) fn score_candidate_ids(&self, position: usize) -> bool {
        self.score_candidate_ids_by_token[position]
    }

    pub(crate) fn event(&self, position: usize) -> Option<&CandidateMemoryEvent> {
        self.events_by_token[position].as_ref()
    }

    pub(crate) fn candidate_token_ids(&self) -> &[i64] {
        &self.candidate_token_ids
    }

    pub(crate) fn validate_transcript(&self, tokens: &[i64]) -> Result<()> {
        if tokens.len() != self.transcript_ids.len()
            || fingerprint(tokens) != self.transcript_fingerprint
            || tokens != self.transcript_ids
        {
            return Err(Error::Value(
                "candidate memory plan is not bound to this token transcript".into(),
            ));
        }
        Ok(())
    }
}

/// Run the differentiable candidate bank over the unprocessed suffix.
///
/// `hidden` and `candidate_state` are full-prefix causal core activations. A
/// memory read is added to the LM hidden row only for explicitly listed lanes.
/// Candidate ID scores are separate per-lane dot products. Events execute
/// after their token row's logits are formed, so a receipt cannot influence
/// its own decision token.
pub(crate) fn apply_candidate_memory(
    tape: &mut Tape,
    hidden: NodeId,
    candidate_state: NodeId,
    valid: &Mask,
    plans: &[CandidateMemoryPlan],
    token_ids: &[Vec<i64>],
    initial_banks: Option<&Tensor>,
    output_weight: NodeId,
    write_gate_weight: NodeId,
    write_gate_bias: NodeId,
    write_delta_weight: NodeId,
) -> Result<(NodeId, NodeId, NodeId)> {
    let [batch, tokens] = <[usize; 2]>::try_from(valid.shape())
        .map_err(|_| Error::Shape("candidate memory validity mask must be [B,T]".into()))?;
    if plans.len() != batch || token_ids.len() != batch {
        return Err(Error::Shape(format!(
            "candidate memory plan batch {} differs from model batch {batch}",
            plans.len()
        )));
    }
    let hidden_shape = tape.node_shape(hidden).to_vec();
    if hidden_shape.len() != 3 || hidden_shape[0] != batch || hidden_shape[1] != tokens {
        return Err(Error::Shape(
            "candidate memory hidden must be [B,T,D]".into(),
        ));
    }
    let input_width = hidden_shape[2];
    let gate_shape = tape.node_shape(write_gate_weight).to_vec();
    let width = gate_shape[0];
    let slots_shape = tape.node_shape(candidate_state).to_vec();
    if slots_shape.len() != 3 || slots_shape[1] == 0 || slots_shape[2] != width {
        return Err(Error::Shape(
            "candidate memory state must be [A,S,W]".into(),
        ));
    }
    let slots = slots_shape[1];
    let candidate_count = plans[0].candidate_count();
    if plans
        .iter()
        .any(|plan| plan.candidate_count() != candidate_count)
    {
        return Err(Error::Shape(
            "candidate memory lane count must agree across batch".into(),
        ));
    }
    if gate_shape != [width, input_width + 2 * width]
        || tape.node_shape(write_gate_bias) != [width]
        || tape.node_shape(write_delta_weight) != [width, width]
        || tape.node_shape(output_weight) != [input_width, width]
    {
        return Err(Error::Shape(
            "candidate memory requires compatible CRA write/read weights".into(),
        ));
    }

    let mut lengths = Vec::with_capacity(batch);
    for row in 0..batch {
        let ids = &token_ids[row];
        plans[row].validate_transcript(ids)?;
        lengths.push(ids.len());
        if ids.len() > tokens {
            return Err(Error::Shape(
                "candidate memory row exceeds padded token width".into(),
            ));
        }
        if valid.data()[row * tokens..(row + 1) * tokens]
            .iter()
            .take(ids.len())
            .any(|&is_valid| !is_valid)
            || valid.data()[row * tokens + ids.len()..(row + 1) * tokens]
                .iter()
                .any(|&is_valid| is_valid)
        {
            return Err(Error::Value(
                "candidate memory expects right-padded batch rows".into(),
            ));
        }
        if plans[row].token_count() != lengths[row] {
            return Err(Error::Shape(
                "candidate memory plan length differs from valid row".into(),
            ));
        }
    }
    let bank_width = candidate_count
        .checked_mul(slots)
        .and_then(|value| value.checked_mul(width))
        .ok_or_else(|| Error::Overflow("candidate memory bank size overflow".into()))?;
    let initial_data = if let Some(initial) = initial_banks {
        if initial.shape() != [batch, candidate_count, slots, width] {
            return Err(Error::Shape(format!(
                "initial candidate bank must have shape [{batch}, {candidate_count}, {slots}, {width}], got {:?}",
                initial.shape()
            )));
        }
        initial.data().to_vec()
    } else {
        vec![0.0; batch * bank_width]
    };
    let mut bank = tape.leaf(
        "candidate memory initial bank",
        &Check::Full,
        vec![batch * candidate_count, slots * width],
        initial_data,
    )?;
    let mut hidden_flat = reshape(
        tape,
        "candidate memory hidden rows",
        &Check::None,
        hidden,
        vec![batch * tokens, input_width],
    )?;
    let mut score_rows = tape.constant(
        vec![batch * tokens, candidate_count],
        vec![0.0; batch * tokens * candidate_count],
    )?;

    let masks = Masks::build(valid, true)?;
    let active_index: BTreeMap<usize, u32> = masks
        .active_rows()
        .iter()
        .enumerate()
        .map(|(index, row)| (*row, index as u32))
        .collect();

    for token in 0..tokens {
        let mut rows = Vec::new();
        let mut row_indices = Vec::new();
        for row in 0..batch {
            if token < lengths[row] && token >= plans[row].processed_prefix_len() {
                rows.push(row);
                row_indices.push((row * tokens + token) as u32);
            }
        }
        if rows.is_empty() {
            continue;
        }
        let mut read_rows =
            tape.constant(vec![batch, slots * width], vec![0.0; batch * slots * width])?;
        let mut read_lanes_any = false;
        for &row in &rows {
            let lanes = plans[row].read_lanes(token);
            if lanes.is_empty() {
                continue;
            }
            read_lanes_any = true;
            let bank_indices: Vec<u32> = lanes
                .iter()
                .map(|lane| (row * candidate_count + lane) as u32)
                .collect();
            let selected = gather_rows(
                tape,
                "candidate memory selected read lanes",
                &Check::Full,
                bank,
                &bank_indices,
            )?;
            let pooled = sum_axis(
                tape,
                "candidate memory read pool",
                &Check::Full,
                selected,
                0,
            )?;
            let pooled = scale(
                tape,
                "candidate memory read mean",
                &Check::Full,
                pooled,
                1.0 / lanes.len() as f64,
            )?;
            // `sum_axis` removes the lane dimension, leaving `[slots * width]`.
            // `scatter_add_rows` consumes a 2-D row matrix, so restore the
            // singleton row dimension before scattering to this batch row.
            let pooled = reshape(
                tape,
                "candidate memory read row",
                &Check::Full,
                pooled,
                vec![1, slots * width],
            )?;
            let read_scatter = scatter_add_rows(
                tape,
                "candidate memory read rows",
                &Check::Full,
                pooled,
                &[row as u32],
                batch,
            )?;
            read_rows = add(
                tape,
                "candidate memory read accumulation",
                &Check::Full,
                read_rows,
                read_scatter,
            )?;
        }
        if read_lanes_any {
            let active_reads = gather_rows(
                tape,
                "candidate memory active read rows",
                &Check::Full,
                read_rows,
                &rows.iter().map(|row| *row as u32).collect::<Vec<_>>(),
            )?;
            let slot_rows = reshape(
                tape,
                "candidate memory read slots",
                &Check::Full,
                active_reads,
                vec![rows.len(), slots, width],
            )?;
            let pooled = sum_axis(
                tape,
                "candidate memory slot pool",
                &Check::Full,
                slot_rows,
                1,
            )?;
            let pooled = scale(
                tape,
                "candidate memory slot mean",
                &Check::Full,
                pooled,
                1.0 / slots as f64,
            )?;
            let projected = linear(
                tape,
                "candidate memory read projection",
                &Check::Full,
                pooled,
                output_weight,
                None,
            )?;
            let read_delta = scatter_add_rows(
                tape,
                "candidate memory hidden read scatter",
                &Check::None,
                projected,
                &row_indices,
                batch * tokens,
            )?;
            hidden_flat = add(
                tape,
                "candidate memory conditioned hidden",
                &Check::None,
                hidden_flat,
                read_delta,
            )?;
        }

        let score_rows_for_token: Vec<usize> = rows
            .iter()
            .copied()
            .filter(|row| plans[*row].score_candidate_ids(token))
            .collect();
        if !score_rows_for_token.is_empty() {
            let mut candidate_indices =
                Vec::with_capacity(score_rows_for_token.len() * candidate_count);
            for &row in &score_rows_for_token {
                candidate_indices
                    .extend((0..candidate_count).map(|lane| (row * candidate_count + lane) as u32));
            }
            let selected = gather_rows(
                tape,
                "candidate scoring lanes",
                &Check::Full,
                bank,
                &candidate_indices,
            )?;
            let slots_view = reshape(
                tape,
                "candidate scoring slot view",
                &Check::Full,
                selected,
                vec![score_rows_for_token.len(), candidate_count, slots, width],
            )?;
            let lane_values = sum_axis(
                tape,
                "candidate scoring slot pool",
                &Check::Full,
                slots_view,
                2,
            )?;
            let lane_values = scale(
                tape,
                "candidate scoring slot mean",
                &Check::Full,
                lane_values,
                1.0 / slots as f64,
            )?;
            let lane_values = reshape(
                tape,
                "candidate scoring lane rows",
                &Check::Full,
                lane_values,
                vec![score_rows_for_token.len() * candidate_count, width],
            )?;
            let projected = linear(
                tape,
                "candidate scoring projection",
                &Check::Full,
                lane_values,
                output_weight,
                None,
            )?;
            let projected = reshape(
                tape,
                "candidate scoring candidates",
                &Check::Full,
                projected,
                vec![score_rows_for_token.len(), candidate_count, input_width],
            )?;
            let query_indices: Vec<u32> = score_rows_for_token
                .iter()
                .map(|row| (*row * tokens + token) as u32)
                .collect();
            let queries = gather_rows(
                tape,
                "candidate scoring queries",
                &Check::None,
                hidden_flat,
                &query_indices,
            )?;
            let queries = reshape(
                tape,
                "candidate scoring query rows",
                &Check::None,
                queries,
                vec![score_rows_for_token.len(), 1, input_width],
            )?;
            let queries = broadcast_to(
                tape,
                "candidate scoring query broadcast",
                &Check::None,
                queries,
                vec![score_rows_for_token.len(), candidate_count, input_width],
            )?;
            let products = broadcast_mul(
                tape,
                "candidate specific score",
                &Check::Full,
                projected,
                queries,
            )?;
            let scores = sum_axis(
                tape,
                "candidate specific score reduction",
                &Check::Full,
                products,
                2,
            )?;
            let scores = scale(
                tape,
                "candidate score scale",
                &Check::Full,
                scores,
                1.0 / (input_width as f64).sqrt(),
            )?;
            let destinations: Vec<u32> = score_rows_for_token
                .iter()
                .map(|row| (*row * tokens + token) as u32)
                .collect();
            let scatter = scatter_add_rows(
                tape,
                "candidate scoring token rows",
                &Check::Full,
                scores,
                &destinations,
                batch * tokens,
            )?;
            score_rows = add(
                tape,
                "candidate scoring rows accumulated",
                &Check::Full,
                score_rows,
                scatter,
            )?;
        }

        // Event effects are applied after the current token's read and score.
        for &row in &rows {
            let Some(event) = plans[row].event(token) else {
                continue;
            };
            let target = match event {
                CandidateMemoryEvent::Proposed { candidate_id, .. }
                | CandidateMemoryEvent::ProbeObserved { candidate_id }
                | CandidateMemoryEvent::Rejected { candidate_id } => *candidate_id,
            };
            let flat_row = row * tokens + token;
            let active = active_index.get(&flat_row).copied().ok_or_else(|| {
                Error::Value("candidate memory event must follow a causal source token".into())
            })?;
            let candidate_context = gather_rows(
                tape,
                "candidate memory event state",
                &Check::Full,
                candidate_state,
                &[active],
            )?;
            let event_context = gather_rows(
                tape,
                "candidate memory receipt context",
                &Check::None,
                hidden_flat,
                &[(row * tokens + token) as u32],
            )?;
            let old_lane = match event {
                CandidateMemoryEvent::Proposed { parent_ids, .. } if parent_ids.is_empty() => {
                    tape.constant(vec![1, slots * width], vec![0.0; slots * width])?
                }
                CandidateMemoryEvent::Proposed { parent_ids, .. } => {
                    let indices: Vec<u32> = parent_ids
                        .iter()
                        .map(|parent| (row * candidate_count + parent) as u32)
                        .collect();
                    let parents = gather_rows(
                        tape,
                        "candidate composition parents",
                        &Check::Full,
                        bank,
                        &indices,
                    )?;
                    let pooled = sum_axis(
                        tape,
                        "candidate composition parent pool",
                        &Check::Full,
                        parents,
                        0,
                    )?;
                    let pooled = scale(
                        tape,
                        "candidate composition parent mean",
                        &Check::Full,
                        pooled,
                        1.0 / parent_ids.len() as f64,
                    )?;
                    reshape(
                        tape,
                        "candidate composition slots",
                        &Check::Full,
                        pooled,
                        vec![1, slots, width],
                    )?
                }
                CandidateMemoryEvent::ProbeObserved { .. } => gather_rows(
                    tape,
                    "candidate feedback target lane",
                    &Check::Full,
                    bank,
                    &[(row * candidate_count + target) as u32],
                )?,
                CandidateMemoryEvent::Rejected { .. } => {
                    let old = gather_rows(
                        tape,
                        "candidate rollback prior lane",
                        &Check::Full,
                        bank,
                        &[(row * candidate_count + target) as u32],
                    )?;
                    let negative =
                        scale(tape, "candidate rollback delta", &Check::Full, old, -1.0)?;
                    let rollback_scatter = scatter_add_rows(
                        tape,
                        "candidate rollback bank",
                        &Check::Full,
                        negative,
                        &[(row * candidate_count + target) as u32],
                        batch * candidate_count,
                    )?;
                    bank = add(
                        tape,
                        "candidate rollback preserved bank",
                        &Check::Full,
                        bank,
                        rollback_scatter,
                    )?;
                    continue;
                }
            };
            let target_lane = gather_rows(
                tape,
                "candidate memory target lane",
                &Check::Full,
                bank,
                &[(row * candidate_count + target) as u32],
            )?;
            let old_slots = reshape(
                tape,
                "candidate memory previous slots",
                &Check::Full,
                old_lane,
                vec![1, slots, width],
            )?;
            let context_slots = broadcast_to(
                tape,
                "candidate memory context slots",
                &Check::None,
                event_context,
                vec![1, slots, input_width],
            )?;
            let gate_input = concat_last(
                tape,
                "candidate memory gate input",
                &Check::Full,
                context_slots,
                old_slots,
            )?;
            let gate_input = concat_last(
                tape,
                "candidate memory gate input",
                &Check::Full,
                gate_input,
                candidate_context,
            )?;
            let gate_input = reshape(
                tape,
                "candidate memory gate rows",
                &Check::Full,
                gate_input,
                vec![slots, input_width + 2 * width],
            )?;
            let gate_logits = linear(
                tape,
                "candidate memory learned write gate",
                &Check::Full,
                gate_input,
                write_gate_weight,
                Some(write_gate_bias),
            )?;
            let gate = sigmoid(
                tape,
                "candidate memory learned write gate",
                &Check::Full,
                gate_logits,
            )?;
            let delta_input = reshape(
                tape,
                "candidate memory delta input",
                &Check::Full,
                candidate_context,
                vec![slots, width],
            )?;
            let delta = linear(
                tape,
                "candidate memory learned write value",
                &Check::Full,
                delta_input,
                write_delta_weight,
                None,
            )?;
            let updated = match event {
                CandidateMemoryEvent::Proposed { parent_ids, .. } if parent_ids.is_empty() => {
                    tape.constant(vec![slots, width], vec![0.0; slots * width])?
                }
                CandidateMemoryEvent::Proposed { .. } => {
                    let composed = reshape(
                        tape,
                        "candidate composed parent value",
                        &Check::Full,
                        old_slots,
                        vec![slots, width],
                    )?;
                    crate::tape::ops_elementwise::mul(
                        tape,
                        "candidate gated parent composition",
                        &Check::Full,
                        gate,
                        composed,
                    )?
                }
                CandidateMemoryEvent::ProbeObserved { .. } => {
                    let gated = crate::tape::ops_elementwise::mul(
                        tape,
                        "candidate memory gated write value",
                        &Check::Full,
                        gate,
                        delta,
                    )?;
                    let base = reshape(
                        tape,
                        "candidate memory update base",
                        &Check::Full,
                        old_slots,
                        vec![slots, width],
                    )?;
                    add(
                        tape,
                        "candidate memory candidate update",
                        &Check::Full,
                        base,
                        gated,
                    )?
                }
                CandidateMemoryEvent::Rejected { .. } => unreachable!("handled before gate"),
            };
            let updated = reshape(
                tape,
                "candidate memory candidate lane",
                &Check::Full,
                updated,
                vec![1, slots * width],
            )?;
            let old_flat = target_lane;
            let old_negative = scale(
                tape,
                "candidate memory old lane negate",
                &Check::Full,
                old_flat,
                -1.0,
            )?;
            let delta = add(
                tape,
                "candidate memory lane delta",
                &Check::Full,
                updated,
                old_negative,
            )?;
            let write_scatter = scatter_add_rows(
                tape,
                "candidate memory bank write",
                &Check::Full,
                delta,
                &[(row * candidate_count + target) as u32],
                batch * candidate_count,
            )?;
            bank = add(
                tape,
                "candidate memory preserved bank write",
                &Check::Full,
                bank,
                write_scatter,
            )?;
        }
    }

    let bank = reshape(
        tape,
        "candidate memory final bank",
        &Check::Full,
        bank,
        vec![batch, candidate_count, slots, width],
    )?;
    Ok((hidden_flat, bank, score_rows))
}

pub(crate) fn add_candidate_scores_to_logits(
    tape: &mut Tape,
    logits: NodeId,
    score_rows: NodeId,
    plans: &[CandidateMemoryPlan],
    batch: usize,
    tokens: usize,
    vocab: usize,
) -> Result<NodeId> {
    let candidate_tokens = plans[0].candidate_token_ids();
    if plans
        .iter()
        .any(|plan| plan.candidate_token_ids() != candidate_tokens)
        || candidate_tokens
            .iter()
            .any(|token| *token < 0 || *token as usize >= vocab)
    {
        return Err(Error::Value(
            "candidate token IDs must agree across batch and fit the vocabulary".into(),
        ));
    }
    let mut one_hot = vec![0.0; candidate_tokens.len() * vocab];
    for (candidate, &token) in candidate_tokens.iter().enumerate() {
        one_hot[candidate * vocab + token as usize] = 1.0;
    }
    let one_hot = tape.constant(vec![candidate_tokens.len(), vocab], one_hot)?;
    let correction = matmul(
        tape,
        "candidate memory ID-specific logits",
        &Check::Full,
        score_rows,
        one_hot,
    )?;
    let logits_flat = reshape(
        tape,
        "candidate memory logits flat",
        &Check::None,
        logits,
        vec![batch * tokens, vocab],
    )?;
    let updated = add(
        tape,
        "candidate memory corrected logits",
        &Check::None,
        logits_flat,
        correction,
    )?;
    reshape(
        tape,
        "logits",
        &Check::None,
        updated,
        vec![batch, tokens, vocab],
    )
}

fn fingerprint(tokens: &[i64]) -> u64 {
    tokens.iter().fold(0xcbf29ce484222325u64, |hash, token| {
        token.to_le_bytes().into_iter().fold(hash, |state, byte| {
            (state ^ u64::from(byte)).wrapping_mul(0x100000001b3)
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_is_transcript_bound_and_events_only_apply_to_suffix() {
        let plan = CandidateMemoryPlan::new(
            vec![1, 2, 3],
            vec![28, 29],
            2,
            vec![vec![], vec![0], vec![0, 1]],
            vec![false, true, true],
            vec![
                None,
                None,
                Some(CandidateMemoryEvent::ProbeObserved { candidate_id: 1 }),
            ],
        )
        .unwrap();
        assert!(plan.validate_transcript(&[1, 2, 3]).is_ok());
        assert!(plan.validate_transcript(&[1, 2, 4]).is_err());
        assert_eq!(plan.candidate_count(), 2);
    }

    #[test]
    fn plan_rejects_replayed_or_invalid_event_lanes() {
        assert!(
            CandidateMemoryPlan::new(
                vec![1, 2],
                vec![28],
                1,
                vec![vec![], vec![]],
                vec![false; 2],
                vec![
                    Some(CandidateMemoryEvent::ProbeObserved { candidate_id: 0 }),
                    None
                ],
            )
            .is_err()
        );
        assert!(
            CandidateMemoryPlan::new(vec![1], vec![28], 0, vec![vec![1]], vec![false], vec![None],)
                .is_err()
        );
    }

    #[test]
    fn malformed_plan_inputs_fail_closed_without_panicking() {
        let mismatched_vectors = std::panic::catch_unwind(|| {
            CandidateMemoryPlan::new(
                vec![1, 2],
                vec![28],
                0,
                vec![vec![]],
                vec![false; 2],
                vec![None; 2],
            )
        });
        assert!(mismatched_vectors.is_ok());
        assert!(mismatched_vectors.unwrap().is_err());

        let invalid_lifecycle = std::panic::catch_unwind(|| {
            CandidateMemoryPlan::new(
                vec![1, 2],
                vec![28],
                0,
                vec![vec![], vec![]],
                vec![false; 2],
                vec![
                    Some(CandidateMemoryEvent::ProbeObserved { candidate_id: 0 }),
                    None,
                ],
            )
        });
        assert!(invalid_lifecycle.is_ok());
        assert!(invalid_lifecycle.unwrap().is_err());
    }
}
