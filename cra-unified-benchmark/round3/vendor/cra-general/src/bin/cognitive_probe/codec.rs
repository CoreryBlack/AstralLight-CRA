//! Compact 128-token semantic codec for the cognitive-probe LM.
//!
//! Prefix schema: BOS, public budget, legal scale/objective/operations/policies,
//! and probe receipts; each model turn is ACTION_PROMPT, a model-generated
//! typed action, RESULT(event + remaining budget + new probe receipts), then a
//! new ACTION_PROMPT. The model never receives candidate status maps, scenario
//! family, hidden curves, or final evaluator scores.
//!
//! Numeric scales are exact u8 values represented by two hexadecimal-nibble
//! tokens. Measurements are quantized to 32 log-spaced tokens. The action
//! grammar validates syntax only; it does not select any action or argument.

use cra_general::cognitive_probe::{
    Action, ActionEvent, Candidate, CandidatePolicy, LegalOperations, OperationId, PolicyForm,
    ProbeFeedback, PublicObservation, StepOutcome,
};

pub(crate) const VOCAB_SIZE: usize = 128;
pub(crate) const BOS: i64 = 1;
pub(crate) const OBSERVATION: i64 = 2;
pub(crate) const OBSERVATION_END: i64 = 3;
pub(crate) const ACTION_PROMPT: i64 = 4;
pub(crate) const ACTION_END: i64 = 5;
pub(crate) const RESULT: i64 = 6;
pub(crate) const RESULT_END: i64 = 7;

const OBS_BUDGET: i64 = 9;
const OBS_DOMAIN: i64 = 10;
const OBS_OBJECTIVE: i64 = 11;
const OBS_OPERATIONS: i64 = 12;
const OBS_POLICIES: i64 = 13;
const OBS_FEEDBACK: i64 = 14;
const OBS_CPU_WORK_HORIZON: i64 = 118;
const OBS_REPEAT_PROBES: i64 = 119;
const OBS_EVALUATION_SCALES: i64 = 120;
pub(crate) const OBS_INTERACTION_COST: i64 = 121;

const ACT_PROPOSE: i64 = 16;
const ACT_PROBE: i64 = 17;
const ACT_ACCEPT: i64 = 18;
const ACT_REJECT: i64 = 19;
const ACT_FINALIZE: i64 = 20;
const ACT_STOP: i64 = 21;
const POLICY_SINGLE: i64 = 22;
const POLICY_BY_SCALE: i64 = 23;
const POLICY_SEQUENCE: i64 = 24;
const POLICY_BY_SCALE_SEQUENCE: i64 = 38;
const OP_A: i64 = 25;
const OP_B: i64 = 26;
const OP_C: i64 = 27;
const CANDIDATE_BASE: i64 = 28;
const PARENTS: i64 = 36;
const PARENTS_END: i64 = 37;
const NUMBER_BASE: i64 = 40;
const MEASUREMENT_BASE: i64 = 56;
const COUNT_BASE: i64 = 88;
const EVENT_BASE: i64 = 104;
const FLAG_FALSE: i64 = 112;
const FLAG_TRUE: i64 = 113;
const POLICY_FORM_BASE: i64 = 114;

pub(crate) fn encode_observation(observation: &PublicObservation) -> Result<Vec<i64>, String> {
    let mut output = vec![OBSERVATION];
    encode_budget(&observation.budget, &mut output);
    encode_legal_operations(&observation.legal_operations, &mut output)?;
    encode_feedback(&observation.probe_feedback, &mut output)?;
    output.push(OBSERVATION_END);
    Ok(output)
}

/// Encode only the public delta since the previous action. Previously returned
/// feedback remains in the transcript, so it is not duplicated or hidden by a
/// truncation policy.
pub(crate) fn encode_step_outcome(
    outcome: &StepOutcome,
    prior_feedback_count: usize,
) -> Result<Vec<i64>, String> {
    let mut output = vec![RESULT, event_token(&outcome.event)];
    encode_budget_delta(&outcome.observation.budget, &mut output);
    if outcome
        .observation
        .legal_operations
        .objective
        .cpu_work_horizon
        .is_some()
    {
        output.push(OBS_INTERACTION_COST);
        encode_metric(
            outcome.observation.budget.accumulated_interaction_cost,
            &mut output,
        );
    }
    let new_feedback = outcome
        .observation
        .probe_feedback
        .get(prior_feedback_count..)
        .ok_or("prior feedback count exceeds current public feedback")?;
    encode_feedback(new_feedback, &mut output)?;
    output.push(RESULT_END);
    Ok(output)
}

fn encode_budget(budget: &cra_general::cognitive_probe::BudgetView, output: &mut Vec<i64>) {
    output.push(OBS_BUDGET);
    output.extend([
        count_token(budget.actions_remaining),
        count_token(budget.probes_remaining),
        count_token(budget.invalid_actions),
        count_token(budget.duplicate_actions),
    ]);
    encode_metric(budget.action_cost, output);
    encode_metric(budget.probe_cost, output);
    encode_metric(budget.accumulated_interaction_cost, output);
}

fn encode_budget_delta(budget: &cra_general::cognitive_probe::BudgetView, output: &mut Vec<i64>) {
    output.push(OBS_BUDGET);
    output.extend([
        count_token(budget.actions_remaining),
        count_token(budget.probes_remaining),
        count_token(budget.invalid_actions),
        count_token(budget.duplicate_actions),
    ]);
}

fn encode_legal_operations(legal: &LegalOperations, output: &mut Vec<i64>) -> Result<(), String> {
    output.push(OBS_DOMAIN);
    encode_u8(legal.scale_domain.min.min(255) as u8, output);
    encode_u8(legal.scale_domain.max.min(255) as u8, output);
    output.push(OBS_OBJECTIVE);
    output.push(if legal.objective.minimize_total_cost {
        FLAG_TRUE
    } else {
        FLAG_FALSE
    });
    encode_metric(legal.objective.residual_work_penalty, output);
    output.push(OBS_OPERATIONS);
    output.push(count_token(legal.operations.len() as u32));
    for operation in &legal.operations {
        output.push(operation_token(operation.id));
        output.push(if operation.can_run_alone {
            FLAG_TRUE
        } else {
            FLAG_FALSE
        });
        output.push(if operation.can_run_in_sequence {
            FLAG_TRUE
        } else {
            FLAG_FALSE
        });
    }
    output.push(OBS_POLICIES);
    output.push(count_token(legal.supported_policies.len() as u32));
    for policy in &legal.supported_policies {
        output.push(match policy {
            PolicyForm::Single => POLICY_FORM_BASE,
            PolicyForm::ByScale => POLICY_FORM_BASE + 1,
            PolicyForm::Sequence => POLICY_FORM_BASE + 2,
            PolicyForm::ByScaleSequence => POLICY_FORM_BASE + 3,
        });
    }
    if let Some(horizon) = legal.objective.cpu_work_horizon {
        let horizon = u8::try_from(horizon).map_err(|_| "CPU work horizon must fit in one byte")?;
        output.push(OBS_CPU_WORK_HORIZON);
        encode_u8(horizon, output);
    }
    if legal.allow_repeated_probes {
        output.extend([OBS_REPEAT_PROBES, FLAG_TRUE]);
    }
    if !legal.evaluation_scales.is_empty() {
        if legal.evaluation_scales.len() > 15 {
            return Err("at most fifteen public evaluation scales are supported".into());
        }
        output.push(OBS_EVALUATION_SCALES);
        output.push(count_token(legal.evaluation_scales.len() as u32));
        for scale in &legal.evaluation_scales {
            let scale =
                u8::try_from(*scale).map_err(|_| "evaluation scale must fit in one byte")?;
            encode_u8(scale, output);
        }
    }
    Ok(())
}

fn encode_feedback(feedback: &[ProbeFeedback], output: &mut Vec<i64>) -> Result<(), String> {
    output.push(OBS_FEEDBACK);
    output.push(count_token(feedback.len() as u32));
    for receipt in feedback {
        output.push(candidate_id_token(&receipt.candidate_id)?);
        encode_u8(receipt.scale.min(255) as u8, output);
        encode_metric(receipt.objective_cost, output);
        encode_metric(receipt.work_cost, output);
        encode_metric(receipt.residual_work, output);
    }
    Ok(())
}

pub(crate) fn count_token(value: u32) -> i64 {
    COUNT_BASE + i64::from(value.min(15))
}

fn encode_metric(value: f64, output: &mut Vec<i64>) {
    output.push(metric_token(value));
}

pub(crate) fn metric_token(value: f64) -> i64 {
    let bucket = if !value.is_finite() || value < 0.0 {
        31
    } else {
        (2.0 * (1.0 + value).log2()).round().clamp(0.0, 31.0) as u8
    };
    MEASUREMENT_BASE + i64::from(bucket)
}

fn encode_u8(value: u8, output: &mut Vec<i64>) {
    output.push(NUMBER_BASE + i64::from(value >> 4));
    output.push(NUMBER_BASE + i64::from(value & 0x0f));
}

fn decode_u8(tokens: &[i64], cursor: &mut usize) -> Result<u8, String> {
    let high = *tokens.get(*cursor).ok_or("missing high numeric nibble")?;
    let low = *tokens
        .get(*cursor + 1)
        .ok_or("missing low numeric nibble")?;
    *cursor += 2;
    let high = high
        .checked_sub(NUMBER_BASE)
        .filter(|value| (0..16).contains(value))
        .ok_or("invalid high numeric nibble")? as u8;
    let low = low
        .checked_sub(NUMBER_BASE)
        .filter(|value| (0..16).contains(value))
        .ok_or("invalid low numeric nibble")? as u8;
    Ok((high << 4) | low)
}

fn operation_token(operation: OperationId) -> i64 {
    match operation {
        OperationId::A => OP_A,
        OperationId::B => OP_B,
        OperationId::C => OP_C,
    }
}

fn decode_operation(token: i64) -> Result<OperationId, String> {
    match token {
        OP_A => Ok(OperationId::A),
        OP_B => Ok(OperationId::B),
        OP_C => Ok(OperationId::C),
        _ => Err("invalid operation token".into()),
    }
}

fn candidate_token(candidate: u8) -> i64 {
    CANDIDATE_BASE + i64::from(candidate)
}

fn candidate_id_token(candidate: &str) -> Result<i64, String> {
    Ok(candidate_token(parse_candidate_id(candidate)?))
}

fn decode_candidate(token: i64) -> Result<String, String> {
    token
        .checked_sub(CANDIDATE_BASE)
        .filter(|candidate| (0..8).contains(candidate))
        .map(|candidate| format!("c{candidate}"))
        .ok_or_else(|| "invalid candidate id token".into())
}

fn parse_candidate_id(candidate: &str) -> Result<u8, String> {
    candidate
        .strip_prefix('c')
        .and_then(|suffix| suffix.parse::<u8>().ok())
        .filter(|candidate| *candidate < 8)
        .ok_or_else(|| "candidate id must be in c0..c7".into())
}

pub(crate) fn encode_action(action: &Action) -> Result<Vec<i64>, String> {
    let mut output = Vec::with_capacity(16);
    match action {
        Action::Propose { candidate } => {
            output.extend([ACT_PROPOSE, candidate_id_token(&candidate.id)?]);
            match &candidate.policy {
                CandidatePolicy::Single { operation } => {
                    output.extend([POLICY_SINGLE, operation_token(*operation)]);
                }
                CandidatePolicy::ByScale {
                    threshold,
                    below,
                    at_or_above,
                } => {
                    let threshold =
                        u8::try_from(*threshold).map_err(|_| "ByScale threshold must fit u8")?;
                    output.push(POLICY_BY_SCALE);
                    encode_u8(threshold, &mut output);
                    output.extend([operation_token(*below), operation_token(*at_or_above)]);
                }
                CandidatePolicy::Sequence { first, second } => {
                    output.extend([
                        POLICY_SEQUENCE,
                        operation_token(*first),
                        operation_token(*second),
                    ]);
                }
                CandidatePolicy::ByScaleSequence {
                    threshold,
                    single,
                    first,
                    second,
                    sequence_below,
                } => {
                    let threshold = u8::try_from(*threshold)
                        .map_err(|_| "ByScaleSequence threshold must fit u8")?;
                    output.push(POLICY_BY_SCALE_SEQUENCE);
                    encode_u8(threshold, &mut output);
                    output.extend([
                        operation_token(*single),
                        operation_token(*first),
                        operation_token(*second),
                        if *sequence_below {
                            FLAG_TRUE
                        } else {
                            FLAG_FALSE
                        },
                    ]);
                }
            }
            if candidate.parents.len() > 3 {
                return Err("at most three candidate parents are supported".into());
            }
            output.push(PARENTS);
            for parent in &candidate.parents {
                output.push(candidate_id_token(parent)?);
            }
            output.push(PARENTS_END);
        }
        Action::Probe {
            candidate_id,
            scale,
        } => {
            let scale = u8::try_from(*scale).map_err(|_| "probe scale must fit u8")?;
            output.extend([ACT_PROBE, candidate_id_token(candidate_id)?]);
            encode_u8(scale, &mut output);
        }
        Action::Accept { candidate_id } => {
            output.extend([ACT_ACCEPT, candidate_id_token(candidate_id)?]);
        }
        Action::Reject { candidate_id } => {
            output.extend([ACT_REJECT, candidate_id_token(candidate_id)?]);
        }
        Action::Finalize { candidate_id } => {
            output.extend([ACT_FINALIZE, candidate_id_token(candidate_id)?]);
        }
        Action::Stop => output.push(ACT_STOP),
    }
    output.push(ACTION_END);
    Ok(output)
}

/// Strict wire decoder. It validates syntax only; policy-domain errors,
/// lineage errors, duplicate parents, and out-of-range scales are passed to
/// the simulator so grammar decoding never makes environment-aware choices.
pub(crate) fn decode_action(tokens: &[i64]) -> Result<Action, String> {
    let mut cursor = 0usize;
    let kind = *tokens.first().ok_or("empty model action")?;
    cursor += 1;
    let action = match kind {
        ACT_PROPOSE => {
            let id = decode_candidate(*tokens.get(cursor).ok_or("missing candidate id")?)?;
            cursor += 1;
            let policy_kind = *tokens.get(cursor).ok_or("missing candidate policy")?;
            cursor += 1;
            let policy = match policy_kind {
                POLICY_SINGLE => {
                    let operation =
                        decode_operation(*tokens.get(cursor).ok_or("missing single operation")?)?;
                    cursor += 1;
                    CandidatePolicy::Single { operation }
                }
                POLICY_BY_SCALE => {
                    let threshold = u32::from(decode_u8(tokens, &mut cursor)?);
                    let below =
                        decode_operation(*tokens.get(cursor).ok_or("missing below operation")?)?;
                    cursor += 1;
                    let at_or_above = decode_operation(
                        *tokens.get(cursor).ok_or("missing at-or-above operation")?,
                    )?;
                    cursor += 1;
                    CandidatePolicy::ByScale {
                        threshold,
                        below,
                        at_or_above,
                    }
                }
                POLICY_SEQUENCE => {
                    let first = decode_operation(
                        *tokens
                            .get(cursor)
                            .ok_or("missing first sequence operation")?,
                    )?;
                    cursor += 1;
                    let second = decode_operation(
                        *tokens
                            .get(cursor)
                            .ok_or("missing second sequence operation")?,
                    )?;
                    cursor += 1;
                    CandidatePolicy::Sequence { first, second }
                }
                POLICY_BY_SCALE_SEQUENCE => {
                    let threshold = u32::from(decode_u8(tokens, &mut cursor)?);
                    let single =
                        decode_operation(*tokens.get(cursor).ok_or("missing single operation")?)?;
                    cursor += 1;
                    let first = decode_operation(
                        *tokens
                            .get(cursor)
                            .ok_or("missing first sequence operation")?,
                    )?;
                    cursor += 1;
                    let second = decode_operation(
                        *tokens
                            .get(cursor)
                            .ok_or("missing second sequence operation")?,
                    )?;
                    cursor += 1;
                    let sequence_below = match *tokens.get(cursor).ok_or("missing branch flag")? {
                        FLAG_FALSE => false,
                        FLAG_TRUE => true,
                        _ => return Err("invalid branch flag".into()),
                    };
                    cursor += 1;
                    CandidatePolicy::ByScaleSequence {
                        threshold,
                        single,
                        first,
                        second,
                        sequence_below,
                    }
                }
                _ => return Err("invalid candidate policy token".into()),
            };
            if tokens.get(cursor) != Some(&PARENTS) {
                return Err("missing candidate parent delimiter".into());
            }
            cursor += 1;
            let mut parents = Vec::new();
            while tokens.get(cursor) != Some(&PARENTS_END) {
                if parents.len() == 3 {
                    return Err("too many candidate parents".into());
                }
                let parent =
                    decode_candidate(*tokens.get(cursor).ok_or("unterminated candidate parents")?)?;
                parents.push(parent);
                cursor += 1;
            }
            cursor += 1;
            Action::Propose {
                candidate: Candidate {
                    id,
                    policy,
                    parents,
                },
            }
        }
        ACT_PROBE => {
            let candidate_id =
                decode_candidate(*tokens.get(cursor).ok_or("missing candidate id")?)?;
            cursor += 1;
            let scale = u32::from(decode_u8(tokens, &mut cursor)?);
            Action::Probe {
                candidate_id,
                scale,
            }
        }
        ACT_ACCEPT | ACT_REJECT | ACT_FINALIZE => {
            let candidate_id =
                decode_candidate(*tokens.get(cursor).ok_or("missing candidate id")?)?;
            cursor += 1;
            match kind {
                ACT_ACCEPT => Action::Accept { candidate_id },
                ACT_REJECT => Action::Reject { candidate_id },
                _ => Action::Finalize { candidate_id },
            }
        }
        ACT_STOP => Action::Stop,
        _ => return Err("invalid action type token".into()),
    };
    if tokens.get(cursor) != Some(&ACTION_END) {
        return Err("action is missing END_ACTION or has extra tokens".into());
    }
    cursor += 1;
    if cursor != tokens.len() {
        return Err("trailing tokens after action".into());
    }
    Ok(action)
}

/// Return the syntactically legal next-token IDs for an incomplete action.
/// This function depends only on the already emitted action prefix and the
/// codec grammar. It never reads an observation, candidate pool, budget, or
/// simulator state. Semantic-invalid numbers, operations, and lineage still
/// reach `Episode::step` for honest accounting.
pub(crate) fn allowed_next_tokens(prefix: &[i64]) -> Result<Vec<i64>, String> {
    if prefix.is_empty() {
        return Ok(vec![
            ACT_PROPOSE,
            ACT_PROBE,
            ACT_ACCEPT,
            ACT_REJECT,
            ACT_FINALIZE,
            ACT_STOP,
        ]);
    }
    let candidates = candidate_ids();
    let operations = operation_ids();
    let nibbles = number_ids();
    let flags = vec![FLAG_FALSE, FLAG_TRUE];
    let end = vec![ACTION_END];
    match prefix[0] {
        ACT_STOP => match prefix.len() {
            1 => Ok(end),
            2 if prefix[1] == ACTION_END => Ok(Vec::new()),
            _ => Err("invalid STOP prefix".into()),
        },
        ACT_ACCEPT | ACT_REJECT | ACT_FINALIZE => match prefix.len() {
            1 => Ok(candidates),
            2 if candidates.contains(&prefix[1]) => Ok(end),
            3 if candidates.contains(&prefix[1]) && prefix[2] == ACTION_END => Ok(Vec::new()),
            _ => Err("invalid candidate-action prefix".into()),
        },
        ACT_PROBE => match prefix.len() {
            1 => Ok(candidates),
            2 if candidates.contains(&prefix[1]) => Ok(nibbles),
            3 if candidates.contains(&prefix[1]) && nibbles.contains(&prefix[2]) => Ok(nibbles),
            4 if candidates.contains(&prefix[1])
                && prefix[2..4].iter().all(|token| nibbles.contains(token)) =>
            {
                Ok(end)
            }
            5 if candidates.contains(&prefix[1])
                && prefix[2..4].iter().all(|token| nibbles.contains(token))
                && prefix[4] == ACTION_END =>
            {
                Ok(Vec::new())
            }
            _ => Err("invalid PROBE prefix".into()),
        },
        ACT_PROPOSE => proposal_allowed_next(prefix, &candidates, &operations, &nibbles, &flags),
        _ => Err("invalid action kind in prefix".into()),
    }
}

fn proposal_allowed_next(
    prefix: &[i64],
    candidates: &[i64],
    operations: &[i64],
    nibbles: &[i64],
    flags: &[i64],
) -> Result<Vec<i64>, String> {
    if prefix.len() == 1 {
        return Ok(candidates.to_vec());
    }
    if !candidates.contains(&prefix[1]) {
        return Err("invalid proposal candidate prefix".into());
    }
    if prefix.len() == 2 {
        return Ok(vec![
            POLICY_SINGLE,
            POLICY_BY_SCALE,
            POLICY_SEQUENCE,
            POLICY_BY_SCALE_SEQUENCE,
        ]);
    }
    #[derive(Clone, Copy)]
    enum Field {
        Operation,
        Number,
        Flag,
        Exact(i64),
    }
    let fields: &[Field] = match prefix[2] {
        POLICY_SINGLE => &[Field::Operation, Field::Exact(PARENTS)],
        POLICY_BY_SCALE => &[
            Field::Number,
            Field::Number,
            Field::Operation,
            Field::Operation,
            Field::Exact(PARENTS),
        ],
        POLICY_SEQUENCE => &[Field::Operation, Field::Operation, Field::Exact(PARENTS)],
        POLICY_BY_SCALE_SEQUENCE => &[
            Field::Number,
            Field::Number,
            Field::Operation,
            Field::Operation,
            Field::Operation,
            Field::Flag,
            Field::Exact(PARENTS),
        ],
        _ => return Err("invalid proposal policy prefix".into()),
    };
    for (offset, field) in fields.iter().enumerate() {
        let index = 3 + offset;
        let allowed = match field {
            Field::Operation => operations,
            Field::Number => nibbles,
            Field::Flag => flags,
            Field::Exact(token) => std::slice::from_ref(token),
        };
        if prefix.len() <= index {
            return Ok(allowed.to_vec());
        }
        if !allowed.contains(&prefix[index]) {
            return Err(format!("invalid proposal field at token index {index}"));
        }
    }
    let parent_marker_index = 3 + fields.len() - 1;
    let parents_end_index = prefix[parent_marker_index + 1..]
        .iter()
        .position(|&token| token == PARENTS_END)
        .map(|relative| parent_marker_index + 1 + relative);
    if let Some(end_index) = parents_end_index {
        if end_index + 1 == prefix.len() {
            return Ok(vec![ACTION_END]);
        }
        if end_index + 2 == prefix.len() && prefix[end_index + 1] == ACTION_END {
            return Ok(Vec::new());
        }
        return Err("trailing tokens after proposal parents".into());
    }
    let parent_prefix = &prefix[parent_marker_index + 1..];
    if parent_prefix.len() > 3
        || parent_prefix
            .iter()
            .any(|token| !candidates.contains(token))
    {
        return Err("invalid proposal parent prefix".into());
    }
    if parent_prefix.len() == 3 {
        Ok(vec![PARENTS_END])
    } else {
        let mut allowed = candidates.to_vec();
        allowed.push(PARENTS_END);
        Ok(allowed)
    }
}

fn candidate_ids() -> Vec<i64> {
    (0..8).map(candidate_token).collect()
}

fn operation_ids() -> Vec<i64> {
    vec![OP_A, OP_B, OP_C]
}

fn number_ids() -> Vec<i64> {
    (0..16).map(|nibble| NUMBER_BASE + nibble).collect()
}

fn event_token(event: &ActionEvent) -> i64 {
    EVENT_BASE
        + match event {
            ActionEvent::CandidateProposed { .. } => 0,
            ActionEvent::ProbeObserved { .. } => 1,
            ActionEvent::CandidateAccepted { .. } => 2,
            ActionEvent::CandidateRejected { .. } => 3,
            ActionEvent::Finalized { .. } => 4,
            ActionEvent::Stopped => 5,
            ActionEvent::Invalid { .. }
            | ActionEvent::BudgetExhausted
            | ActionEvent::AlreadyTerminated => 6,
            ActionEvent::Duplicate { .. } => 7,
            ActionEvent::HarnessAborted => 8,
        }
}

pub(crate) fn debug_action_tokens(tokens: &[i64]) -> Vec<String> {
    tokens.iter().map(|&token| token_name(token)).collect()
}

fn token_name(token: i64) -> String {
    match token {
        ACT_PROPOSE => "PROPOSE".into(),
        ACT_PROBE => "PROBE".into(),
        ACT_ACCEPT => "ACCEPT".into(),
        ACT_REJECT => "REJECT".into(),
        ACT_FINALIZE => "FINALIZE".into(),
        ACT_STOP => "STOP".into(),
        POLICY_SINGLE => "SINGLE".into(),
        POLICY_BY_SCALE => "BY_SCALE".into(),
        POLICY_SEQUENCE => "SEQUENCE".into(),
        POLICY_BY_SCALE_SEQUENCE => "BY_SCALE_SEQUENCE".into(),
        OP_A => "A".into(),
        OP_B => "B".into(),
        OP_C => "C".into(),
        ACTION_END => "END".into(),
        PARENTS => "PARENTS".into(),
        PARENTS_END => "PARENTS_END".into(),
        value if (CANDIDATE_BASE..CANDIDATE_BASE + 8).contains(&value) => {
            format!("c{}", value - CANDIDATE_BASE)
        }
        value if (NUMBER_BASE..NUMBER_BASE + 16).contains(&value) => {
            format!("{:X}", value - NUMBER_BASE)
        }
        value if (MEASUREMENT_BASE..MEASUREMENT_BASE + 32).contains(&value) => {
            format!("m{}", value - MEASUREMENT_BASE)
        }
        _ => format!("t{token}"),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ACTION_END, BOS, VOCAB_SIZE, debug_action_tokens, decode_action, encode_action,
        encode_observation,
    };
    use cra_general::cognitive_probe::{
        Action, Candidate, CandidatePolicy, OperationId, ProbeBudget, Split, make_episode,
    };

    #[test]
    fn action_codec_round_trips_all_policy_forms_and_operations() {
        let actions = [
            Action::Propose {
                candidate: Candidate {
                    id: "c0".into(),
                    policy: CandidatePolicy::Single {
                        operation: OperationId::C,
                    },
                    parents: vec![],
                },
            },
            Action::Propose {
                candidate: Candidate {
                    id: "c5".into(),
                    policy: CandidatePolicy::ByScaleSequence {
                        threshold: 127,
                        single: OperationId::C,
                        first: OperationId::A,
                        second: OperationId::B,
                        sequence_below: true,
                    },
                    parents: vec!["c0".into(), "c1".into(), "c2".into()],
                },
            },
            Action::Propose {
                candidate: Candidate {
                    id: "c2".into(),
                    policy: CandidatePolicy::ByScale {
                        threshold: 127,
                        below: OperationId::A,
                        at_or_above: OperationId::B,
                    },
                    parents: vec!["c0".into(), "c1".into()],
                },
            },
            Action::Propose {
                candidate: Candidate {
                    id: "c3".into(),
                    policy: CandidatePolicy::Sequence {
                        first: OperationId::B,
                        second: OperationId::C,
                    },
                    parents: vec!["c0".into(), "c1".into()],
                },
            },
            Action::Probe {
                candidate_id: "c3".into(),
                scale: 255,
            },
            Action::Accept {
                candidate_id: "c3".into(),
            },
            Action::Reject {
                candidate_id: "c1".into(),
            },
            Action::Finalize {
                candidate_id: "c3".into(),
            },
            Action::Stop,
        ];
        for action in actions {
            let encoded = encode_action(&action).unwrap();
            assert_eq!(encoded.last(), Some(&ACTION_END));
            assert_eq!(decode_action(&encoded).unwrap(), action);
            assert!(
                encoded
                    .iter()
                    .all(|&token| (0..VOCAB_SIZE as i64).contains(&token))
            );
        }
    }

    #[test]
    fn public_observation_has_compact_semantic_encoding() {
        let episode = make_episode(Split::Train, 7, 0, ProbeBudget::default()).unwrap();
        let encoded = encode_observation(episode.observe()).unwrap();
        assert_eq!(encoded[0], super::OBSERVATION);
        assert!(
            encoded
                .iter()
                .all(|&token| (0..VOCAB_SIZE as i64).contains(&token))
        );
        assert!(encoded.len() < 64, "{} tokens", encoded.len());
    }

    #[test]
    fn action_parser_rejects_missing_fields_truncation_and_trailing_ids() {
        let action = Action::Probe {
            candidate_id: "c0".into(),
            scale: 32,
        };
        let mut encoded = encode_action(&action).unwrap();
        assert!(decode_action(&encoded[..encoded.len() - 1]).is_err());
        encoded.push(BOS);
        assert!(decode_action(&encoded).is_err());
        assert!(debug_action_tokens(&encoded).len() == encoded.len());
    }

    #[test]
    fn grammar_allows_every_encoded_action_token_without_semantic_filtering() {
        use super::allowed_next_tokens;

        let actions = [
            Action::Stop,
            Action::Probe {
                candidate_id: "c0".into(),
                scale: 0,
            },
            Action::Propose {
                candidate: Candidate {
                    id: "c0".into(),
                    policy: CandidatePolicy::ByScale {
                        threshold: 0,
                        below: OperationId::A,
                        at_or_above: OperationId::B,
                    },
                    parents: vec!["c0".into(), "c0".into(), "c7".into()],
                },
            },
            Action::Propose {
                candidate: Candidate {
                    id: "c4".into(),
                    policy: CandidatePolicy::ByScaleSequence {
                        threshold: 255,
                        single: OperationId::C,
                        first: OperationId::B,
                        second: OperationId::A,
                        sequence_below: false,
                    },
                    parents: vec![],
                },
            },
        ];

        for action in actions {
            let encoded = encode_action(&action).unwrap();
            let mut prefix = Vec::new();
            for token in &encoded {
                let allowed = allowed_next_tokens(&prefix).unwrap();
                assert!(
                    allowed.contains(token),
                    "{token} not allowed after {prefix:?}"
                );
                prefix.push(*token);
            }
            assert_eq!(decode_action(&encoded).unwrap(), action);
            assert!(allowed_next_tokens(&prefix).unwrap().is_empty());
        }
    }

    #[test]
    fn log_measurement_buckets_hide_small_gaps_but_resolve_large_gaps() {
        let mut small_a = Vec::new();
        let mut small_b = Vec::new();
        let mut large = Vec::new();
        super::encode_metric(1.0, &mut small_a);
        super::encode_metric(1.1, &mut small_b);
        super::encode_metric(4.0, &mut large);
        assert_eq!(small_a[0], small_b[0]);
        assert_ne!(small_a[0], large[0]);
    }

    #[test]
    fn complete_receipts_can_collide_even_when_raw_objectives_differ() {
        // A codec unit test only: these constructed inputs do not represent
        // counterfactual environments or a training/evaluation experiment.
        let mut episode = make_episode(Split::Train, 41, 0, ProbeBudget::default()).unwrap();
        episode.step(Action::Propose {
            candidate: Candidate {
                id: "c0".into(),
                policy: CandidatePolicy::Single {
                    operation: OperationId::A,
                },
                parents: vec![],
            },
        });
        let measured = episode.step(Action::Probe {
            candidate_id: "c0".into(),
            scale: 1,
        });
        assert_eq!(measured.observation.probe_feedback.len(), 1);
        let mut first = measured.clone();
        let mut close = measured.clone();
        let mut distant = measured;
        first.observation.probe_feedback[0].objective_cost = 1.0;
        close.observation.probe_feedback[0].objective_cost = 1.1;
        distant.observation.probe_feedback[0].objective_cost = 4.0;
        let encode = |result: &cra_general::cognitive_probe::StepOutcome| {
            super::encode_step_outcome(result, 0).unwrap()
        };
        assert_eq!(encode(&first), encode(&close));
        assert_ne!(encode(&first), encode(&distant));
    }
}
