//! Optional public-state action-kind mask for the cognitive-policy runner.
//!
//! The mask only removes a first action token when its required public state
//! or budget is absent. All action arguments remain under the syntax-only
//! grammar, and STOP is always available. This is an action-availability
//! constraint, not evidence that the model learned the corresponding rule.

use std::collections::{BTreeMap, BTreeSet};

use serde::Serialize;

use cra_general::cognitive_probe::{
    Action, ActionEvent, Candidate, CandidatePolicy, OperationId, PolicyForm, PublicObservation,
    StepOutcome,
};

use super::codec;

const MAX_CANDIDATES: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Status {
    Proposed,
    Probed,
    Accepted,
    Rejected,
}

/// Candidate status reconstructed solely from model actions and public
/// environment acknowledgements. Probe receipt values are never read.
#[derive(Debug, Clone)]
struct PublicCandidate {
    status: Status,
    policy: CandidatePolicy,
    probed_scales: BTreeSet<u32>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct PublicHistory {
    candidates: BTreeMap<String, PublicCandidate>,
}

impl PublicHistory {
    /// Update the public state after the environment acknowledges an action.
    /// Invalid and duplicate acknowledgements do not change candidate state.
    pub(crate) fn acknowledge(&mut self, action: &Action, outcome: &StepOutcome) {
        match (action, &outcome.event) {
            (Action::Propose { candidate }, ActionEvent::CandidateProposed { candidate_id })
                if candidate.id == *candidate_id && valid_candidate_id(candidate_id) =>
            {
                self.candidates.insert(
                    candidate_id.clone(),
                    PublicCandidate {
                        status: Status::Proposed,
                        policy: candidate.policy.clone(),
                        probed_scales: BTreeSet::new(),
                    },
                );
            }
            (
                Action::Probe { candidate_id, .. },
                ActionEvent::ProbeObserved {
                    candidate_id: acknowledged,
                    scale,
                },
            ) if candidate_id == acknowledged => {
                if let Some(candidate) = self.candidates.get_mut(candidate_id) {
                    candidate.status = Status::Probed;
                    candidate.probed_scales.insert(*scale);
                }
            }
            (
                Action::Accept { candidate_id },
                ActionEvent::CandidateAccepted {
                    candidate_id: acknowledged,
                },
            ) if candidate_id == acknowledged => {
                if let Some(candidate) = self.candidates.get_mut(candidate_id) {
                    candidate.status = Status::Accepted;
                }
            }
            (
                Action::Reject { candidate_id },
                ActionEvent::CandidateRejected {
                    candidate_id: acknowledged,
                },
            ) if candidate_id == acknowledged => {
                if let Some(candidate) = self.candidates.get_mut(candidate_id) {
                    candidate.status = Status::Rejected;
                }
            }
            _ => {}
        }
    }
}

/// Per-token accounting for syntax freedom and state-mask pruning.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct AllowedDecision {
    pub(crate) allowed_token_ids: Vec<i64>,
    pub(crate) syntax_allowed_count: usize,
    pub(crate) allowed_count: usize,
    pub(crate) pruned_token_count: usize,
    pub(crate) forced: bool,
    pub(crate) forced_by_syntax: bool,
    pub(crate) forced_by_state_mask: bool,
}

/// Return the next-token set. Only the first token of an action receives the
/// public-state mask; all subsequent arguments use the original codec grammar.
pub(crate) fn allowed_next_tokens(
    prefix: &[i64],
    observation: &PublicObservation,
    history: &PublicHistory,
) -> Result<AllowedDecision, String> {
    let syntax = codec::allowed_next_tokens(prefix)?;
    let allowed_token_ids = if prefix.is_empty() {
        root_action_tokens(&syntax, observation, history)?
    } else {
        syntax.clone()
    };
    let syntax_allowed_count = syntax.len();
    let allowed_count = allowed_token_ids.len();
    Ok(AllowedDecision {
        allowed_token_ids,
        syntax_allowed_count,
        allowed_count,
        pruned_token_count: syntax_allowed_count.saturating_sub(allowed_count),
        forced: allowed_count == 1,
        forced_by_syntax: syntax_allowed_count == 1,
        forced_by_state_mask: syntax_allowed_count > 1 && allowed_count == 1,
    })
}

/// Apply a public-state grammar through the action's typed arguments. This
/// masks only values that cannot form an executable action under the public
/// contract, preserving every remaining choice for the model to sample.
pub(crate) fn allowed_next_tokens_with_parameters(
    prefix: &[i64],
    observation: &PublicObservation,
    history: &PublicHistory,
) -> Result<AllowedDecision, String> {
    let syntax = codec::allowed_next_tokens(prefix)?;
    let allowed_token_ids = if prefix.is_empty() {
        let mut roots = root_action_tokens(&syntax, observation, history)?;
        let propose = action_kind(&sample_propose())?;
        if !has_any_new_policy(observation, history) {
            roots.retain(|token| *token != propose);
        }
        let probe = action_kind(&Action::Probe {
            candidate_id: "c0".into(),
            scale: 1,
        })?;
        if !has_probe_choice(observation, history) {
            roots.retain(|token| *token != probe);
        }
        roots
    } else {
        parameter_tokens(prefix, &syntax, observation, history)?
    };
    let syntax_allowed_count = syntax.len();
    let allowed_count = allowed_token_ids.len();
    Ok(AllowedDecision {
        allowed_token_ids,
        syntax_allowed_count,
        allowed_count,
        pruned_token_count: syntax_allowed_count.saturating_sub(allowed_count),
        forced: allowed_count == 1,
        forced_by_syntax: syntax_allowed_count == 1,
        forced_by_state_mask: syntax_allowed_count > 1 && allowed_count == 1,
    })
}

fn parameter_tokens(
    prefix: &[i64],
    syntax: &[i64],
    observation: &PublicObservation,
    history: &PublicHistory,
) -> Result<Vec<i64>, String> {
    let kind = prefix[0];
    let mut allowed = syntax.to_vec();
    let propose = action_kind(&sample_propose())?;
    let probe = action_kind(&Action::Probe {
        candidate_id: "c0".into(),
        scale: 1,
    })?;
    let accept = action_kind(&sample_accept())?;
    let reject = action_kind(&sample_reject())?;
    let finalize = action_kind(&sample_finalize())?;

    if kind == propose {
        if prefix.len() == 1 {
            let used: BTreeSet<i64> = history
                .candidates
                .keys()
                .filter_map(|id| candidate_token(id).ok())
                .collect();
            allowed.retain(|token| !used.contains(token));
            return Ok(allowed);
        }
        if prefix.len() == 2 {
            let mut forms = proposal_forms(syntax, observation)?;
            forms.retain(|form| {
                let mut candidate_prefix = prefix.to_vec();
                candidate_prefix.push(*form);
                has_new_policy_completion(&candidate_prefix, observation, history)
            });
            return Ok(forms);
        }
        let policy_kind = prefix.get(2).copied().ok_or("missing policy token")?;
        if let Some(threshold_prefix_len) = threshold_prefix_len(policy_kind)? {
            if prefix.len() == threshold_prefix_len {
                let mut values = threshold_high_tokens(syntax, observation);
                values.retain(|token| {
                    let mut candidate_prefix = prefix.to_vec();
                    candidate_prefix.push(*token);
                    has_new_policy_completion(&candidate_prefix, observation, history)
                });
                return Ok(values);
            }
            if prefix.len() == threshold_prefix_len + 1 {
                let mut values = threshold_low_tokens(prefix, syntax, observation);
                values.retain(|token| {
                    let mut candidate_prefix = prefix.to_vec();
                    candidate_prefix.push(*token);
                    has_new_policy_completion(&candidate_prefix, observation, history)
                });
                return Ok(values);
            }
        }
        if let Some((_field_index, can_run_alone)) = operation_field(policy_kind, prefix.len())? {
            let eligible = eligible_operation_tokens(observation, can_run_alone);
            allowed.retain(|token| eligible.contains(token));
            allowed.retain(|token| {
                let mut candidate_prefix = prefix.to_vec();
                candidate_prefix.push(*token);
                has_new_policy_completion(&candidate_prefix, observation, history)
            });
            return Ok(allowed);
        }
        if is_policy_flag_field(policy_kind, prefix.len())? {
            allowed.retain(|token| {
                let mut candidate_prefix = prefix.to_vec();
                candidate_prefix.push(*token);
                has_new_policy_completion(&candidate_prefix, observation, history)
            });
            return Ok(allowed);
        }
        let parent_marker = parent_marker_index(policy_kind)?;
        if prefix.len() > parent_marker {
            return parent_tokens(prefix, syntax, policy_kind, history);
        }
        return Ok(allowed);
    }

    if kind == probe && prefix.len() == 1 {
        allowed.retain(|token| {
            candidate_id(token)
                .and_then(|id| history.candidates.get(&id))
                .is_some_and(|candidate| {
                    candidate.status != Status::Rejected
                        && has_untried_scale(observation, candidate)
                })
        });
        return Ok(allowed);
    }
    if kind == probe && prefix.len() == 2 {
        let candidate = candidate_id(&prefix[1])
            .and_then(|id| history.candidates.get(&id))
            .ok_or("probe candidate is absent from public history")?;
        return Ok(scale_high_tokens(syntax, observation, candidate));
    }
    if kind == probe && prefix.len() == 3 {
        let candidate = candidate_id(&prefix[1])
            .and_then(|id| history.candidates.get(&id))
            .ok_or("probe candidate is absent from public history")?;
        return Ok(scale_low_tokens(prefix, syntax, observation, candidate));
    }
    if matches!(kind, value if value == accept || value == reject || value == finalize)
        && prefix.len() == 1
    {
        let wanted = if kind == accept {
            Status::Probed
        } else if kind == reject {
            Status::Rejected
        } else {
            Status::Accepted
        };
        allowed.retain(|token| {
            candidate_id(token)
                .and_then(|id| history.candidates.get(&id))
                .is_some_and(|candidate| {
                    if kind == reject {
                        candidate.status != Status::Rejected
                    } else {
                        candidate.status == wanted
                    }
                })
        });
        return Ok(allowed);
    }
    Ok(allowed)
}

fn proposal_forms(syntax: &[i64], observation: &PublicObservation) -> Result<Vec<i64>, String> {
    let mut forms = Vec::new();
    for policy in [
        CandidatePolicy::Single {
            operation: OperationId::A,
        },
        CandidatePolicy::ByScale {
            threshold: observation.legal_operations.scale_domain.min,
            below: OperationId::A,
            at_or_above: OperationId::A,
        },
        CandidatePolicy::Sequence {
            first: OperationId::A,
            second: OperationId::A,
        },
        CandidatePolicy::ByScaleSequence {
            threshold: observation.legal_operations.scale_domain.min,
            single: OperationId::A,
            first: OperationId::A,
            second: OperationId::A,
            sequence_below: false,
        },
    ] {
        let form = policy_token(&policy)?;
        if syntax.contains(&form)
            && observation
                .legal_operations
                .supported_policies
                .contains(&policy_form_type(&policy))
            && policy_fields_have_support(&policy, observation)
        {
            forms.push(form);
        }
    }
    Ok(forms)
}

fn policy_fields_have_support(policy: &CandidatePolicy, observation: &PublicObservation) -> bool {
    let alone = observation
        .legal_operations
        .operations
        .iter()
        .any(|op| op.can_run_alone);
    let sequential = observation
        .legal_operations
        .operations
        .iter()
        .any(|op| op.can_run_in_sequence);
    let threshold = observation.legal_operations.scale_domain.min
        < observation.legal_operations.scale_domain.max;
    match policy {
        CandidatePolicy::Single { .. } => alone,
        CandidatePolicy::ByScale { .. } => alone && threshold,
        CandidatePolicy::Sequence { .. } => sequential,
        CandidatePolicy::ByScaleSequence { .. } => alone && sequential && threshold,
    }
}

fn operation_field(policy_kind: i64, prefix_len: usize) -> Result<Option<(usize, bool)>, String> {
    let single = policy_token(&CandidatePolicy::Single {
        operation: OperationId::A,
    })?;
    let by_scale = policy_token(&CandidatePolicy::ByScale {
        threshold: 1,
        below: OperationId::A,
        at_or_above: OperationId::A,
    })?;
    let sequence = policy_token(&CandidatePolicy::Sequence {
        first: OperationId::A,
        second: OperationId::A,
    })?;
    let by_scale_sequence = policy_token(&CandidatePolicy::ByScaleSequence {
        threshold: 1,
        single: OperationId::A,
        first: OperationId::A,
        second: OperationId::A,
        sequence_below: false,
    })?;
    Ok(match (policy_kind, prefix_len) {
        (kind, 3) if kind == single => Some((0, true)),
        (kind, 5) if kind == by_scale => Some((0, true)),
        (kind, 6) if kind == by_scale => Some((1, true)),
        (kind, 3) if kind == sequence => Some((0, false)),
        (kind, 4) if kind == sequence => Some((1, false)),
        (kind, 5) if kind == by_scale_sequence => Some((0, true)),
        (kind, 6) if kind == by_scale_sequence => Some((1, false)),
        (kind, 7) if kind == by_scale_sequence => Some((2, false)),
        _ => None,
    })
}

fn eligible_operation_tokens(observation: &PublicObservation, can_run_alone: bool) -> Vec<i64> {
    observation
        .legal_operations
        .operations
        .iter()
        .filter(|operation| {
            if can_run_alone {
                operation.can_run_alone
            } else {
                operation.can_run_in_sequence
            }
        })
        .filter_map(|operation| operation_token(operation.id).ok())
        .collect()
}

fn threshold_prefix_len(policy_kind: i64) -> Result<Option<usize>, String> {
    let by_scale = policy_token(&CandidatePolicy::ByScale {
        threshold: 1,
        below: OperationId::A,
        at_or_above: OperationId::A,
    })?;
    let by_scale_sequence = policy_token(&CandidatePolicy::ByScaleSequence {
        threshold: 1,
        single: OperationId::A,
        first: OperationId::A,
        second: OperationId::A,
        sequence_below: false,
    })?;
    Ok(
        if policy_kind == by_scale || policy_kind == by_scale_sequence {
            Some(3)
        } else {
            None
        },
    )
}

fn threshold_high_tokens(syntax: &[i64], observation: &PublicObservation) -> Vec<i64> {
    let domain = observation.legal_operations.scale_domain;
    syntax
        .iter()
        .copied()
        .filter(|high| (domain.min..domain.max).any(|value| byte_tokens(value).0 == *high))
        .collect()
}

fn threshold_low_tokens(
    prefix: &[i64],
    syntax: &[i64],
    observation: &PublicObservation,
) -> Vec<i64> {
    let domain = observation.legal_operations.scale_domain;
    syntax
        .iter()
        .copied()
        .filter(|low| {
            (domain.min..domain.max).any(|value| {
                let (high_token, low_token) = byte_tokens(value);
                prefix.get(3) == Some(&high_token) && low_token == *low
            })
        })
        .collect()
}

fn scale_high_tokens(
    syntax: &[i64],
    observation: &PublicObservation,
    candidate: &PublicCandidate,
) -> Vec<i64> {
    let domain = observation.legal_operations.scale_domain;
    syntax
        .iter()
        .copied()
        .filter(|high| {
            (domain.min..=domain.max).any(|value| {
                scale_is_available(value, observation, candidate) && byte_tokens(value).0 == *high
            })
        })
        .collect()
}

fn scale_low_tokens(
    prefix: &[i64],
    syntax: &[i64],
    observation: &PublicObservation,
    candidate: &PublicCandidate,
) -> Vec<i64> {
    let domain = observation.legal_operations.scale_domain;
    syntax
        .iter()
        .copied()
        .filter(|low| {
            (domain.min..=domain.max).any(|value| {
                let (high_token, low_token) = byte_tokens(value);
                prefix.get(2) == Some(&high_token)
                    && low_token == *low
                    && scale_is_available(value, observation, candidate)
            })
        })
        .collect()
}

fn has_probe_choice(observation: &PublicObservation, history: &PublicHistory) -> bool {
    history.candidates.values().any(|candidate| {
        candidate.status != Status::Rejected && has_untried_scale(observation, candidate)
    })
}

fn has_untried_scale(observation: &PublicObservation, candidate: &PublicCandidate) -> bool {
    let domain = observation.legal_operations.scale_domain;
    (domain.min..=domain.max).any(|scale| scale_is_available(scale, observation, candidate))
}

fn scale_is_available(
    scale: u32,
    observation: &PublicObservation,
    candidate: &PublicCandidate,
) -> bool {
    observation.legal_operations.allow_repeated_probes || !candidate.probed_scales.contains(&scale)
}

fn parent_tokens(
    prefix: &[i64],
    syntax: &[i64],
    policy_kind: i64,
    history: &PublicHistory,
) -> Result<Vec<i64>, String> {
    let marker_index = parent_marker_index(policy_kind)?;
    if prefix.len() <= marker_index {
        return Ok(syntax.to_vec());
    }
    let parent_end = parent_end_token()?;
    let chosen = &prefix[marker_index + 1..];
    if chosen.contains(&parent_end) {
        return Ok(syntax.to_vec());
    }
    let expected = expected_parent_operations(prefix, policy_kind)?;
    let chosen_ids: Vec<String> = chosen
        .iter()
        .filter(|token| **token != parent_end)
        .filter_map(candidate_id)
        .collect();
    let mut allowed = Vec::new();
    if chosen_ids.is_empty() || chosen_ids.len() == expected.len() {
        if syntax.contains(&parent_end) {
            allowed.push(parent_end);
        }
    }
    let next_index = chosen_ids.len();
    if next_index < expected.len() {
        let duplicates: BTreeSet<&str> = chosen_ids.iter().map(String::as_str).collect();
        for (id, candidate) in &history.candidates {
            if candidate.status != Status::Rejected
                && candidate.policy
                    == (CandidatePolicy::Single {
                        operation: expected[next_index],
                    })
                && !duplicates.contains(id.as_str())
            {
                let token = candidate_token(id)?;
                let mut selected = chosen_ids.clone();
                selected.push(id.clone());
                if syntax.contains(&token) && lineage_can_complete(&expected, &selected, history) {
                    allowed.push(token);
                }
            }
        }
    }
    Ok(allowed)
}

fn lineage_can_complete(
    expected: &[OperationId],
    selected: &[String],
    history: &PublicHistory,
) -> bool {
    if selected.len() > expected.len() {
        return false;
    }
    let mut used = BTreeSet::new();
    for (index, id) in selected.iter().enumerate() {
        let Some(candidate) = history.candidates.get(id) else {
            return false;
        };
        if candidate.status == Status::Rejected
            || candidate.policy
                != (CandidatePolicy::Single {
                    operation: expected[index],
                })
            || !used.insert(id.as_str())
        {
            return false;
        }
    }
    assign_remaining_parents(&expected[selected.len()..], history, &mut used)
}

fn assign_remaining_parents<'a>(
    remaining: &[OperationId],
    history: &'a PublicHistory,
    used: &mut BTreeSet<&'a str>,
) -> bool {
    let Some((&operation, rest)) = remaining.split_first() else {
        return true;
    };
    for (id, candidate) in &history.candidates {
        if candidate.status != Status::Rejected
            && candidate.policy == (CandidatePolicy::Single { operation })
            && used.insert(id.as_str())
        {
            if assign_remaining_parents(rest, history, used) {
                return true;
            }
            used.remove(id.as_str());
        }
    }
    false
}

fn has_any_new_policy(observation: &PublicObservation, history: &PublicHistory) -> bool {
    let Some(candidate_id) = (0..8)
        .map(|index| format!("c{index}"))
        .find(|id| !history.candidates.contains_key(id))
    else {
        return false;
    };
    let Ok(candidate_token) = candidate_token(&candidate_id) else {
        return false;
    };
    let Ok(propose_token) = action_kind(&sample_propose()) else {
        return false;
    };
    let prefix = [propose_token, candidate_token];
    let syntax = codec::allowed_next_tokens(&prefix).unwrap_or_default();
    proposal_forms(&syntax, observation).is_ok_and(|forms| {
        forms.into_iter().any(|form| {
            let mut policy_prefix = prefix.to_vec();
            policy_prefix.push(form);
            has_new_policy_completion(&policy_prefix, observation, history)
        })
    })
}

fn expected_parent_operations(
    prefix: &[i64],
    policy_kind: i64,
) -> Result<Vec<OperationId>, String> {
    let token_to_operation = |index: usize| -> Result<OperationId, String> {
        let token = *prefix
            .get(index)
            .ok_or("missing operation for parent lineage")?;
        for operation in [OperationId::A, OperationId::B, OperationId::C] {
            if operation_token(operation)? == token {
                return Ok(operation);
            }
        }
        Err("invalid operation token in parent lineage".into())
    };
    let single = policy_token(&CandidatePolicy::Single {
        operation: OperationId::A,
    })?;
    let by_scale = policy_token(&CandidatePolicy::ByScale {
        threshold: 1,
        below: OperationId::A,
        at_or_above: OperationId::A,
    })?;
    let sequence = policy_token(&CandidatePolicy::Sequence {
        first: OperationId::A,
        second: OperationId::A,
    })?;
    let by_scale_sequence = policy_token(&CandidatePolicy::ByScaleSequence {
        threshold: 1,
        single: OperationId::A,
        first: OperationId::A,
        second: OperationId::A,
        sequence_below: false,
    })?;
    Ok(if policy_kind == single {
        Vec::new()
    } else if policy_kind == by_scale {
        vec![token_to_operation(5)?, token_to_operation(6)?]
    } else if policy_kind == sequence {
        vec![token_to_operation(3)?, token_to_operation(4)?]
    } else if policy_kind == by_scale_sequence {
        vec![
            token_to_operation(5)?,
            token_to_operation(6)?,
            token_to_operation(7)?,
        ]
    } else {
        return Err("unknown policy token in lineage".into());
    })
}

fn parent_marker_index(policy_kind: i64) -> Result<usize, String> {
    let single = policy_token(&CandidatePolicy::Single {
        operation: OperationId::A,
    })?;
    let by_scale = policy_token(&CandidatePolicy::ByScale {
        threshold: 1,
        below: OperationId::A,
        at_or_above: OperationId::A,
    })?;
    let sequence = policy_token(&CandidatePolicy::Sequence {
        first: OperationId::A,
        second: OperationId::A,
    })?;
    let by_scale_sequence = policy_token(&CandidatePolicy::ByScaleSequence {
        threshold: 1,
        single: OperationId::A,
        first: OperationId::A,
        second: OperationId::A,
        sequence_below: false,
    })?;
    if policy_kind == single {
        Ok(4)
    } else if policy_kind == by_scale {
        Ok(7)
    } else if policy_kind == sequence {
        Ok(5)
    } else if policy_kind == by_scale_sequence {
        Ok(9)
    } else {
        Err("unknown policy token in parent marker".into())
    }
}

fn is_policy_flag_field(policy_kind: i64, prefix_len: usize) -> Result<bool, String> {
    let by_scale_sequence = policy_token(&CandidatePolicy::ByScaleSequence {
        threshold: 1,
        single: OperationId::A,
        first: OperationId::A,
        second: OperationId::A,
        sequence_below: false,
    })?;
    Ok(policy_kind == by_scale_sequence && prefix_len == 8)
}

#[derive(Clone, Copy)]
enum PolicyField {
    ThresholdHigh,
    ThresholdLow,
    Operation { alone: bool },
    Flag,
}

/// Check whether a partial policy has at least one legal completion that is
/// not already in public history. Search stops as soon as it finds one; with
/// at most eight stored candidates this examines no more than nine completed
/// policies and never searches for a best policy.
fn has_new_policy_completion(
    prefix: &[i64],
    observation: &PublicObservation,
    history: &PublicHistory,
) -> bool {
    if prefix.len() < 3 {
        return false;
    }
    let Some(policy_kind) = prefix.get(2).copied() else {
        return false;
    };
    let Ok(fields) = policy_fields(policy_kind) else {
        return false;
    };
    let supplied = prefix.len().saturating_sub(3);
    if supplied > fields.len() {
        return true;
    }
    let mut checked = 0usize;
    let mut field_values = prefix[3..].to_vec();
    visit_policy_completions(
        prefix,
        observation,
        history,
        &fields,
        supplied,
        &mut field_values,
        &mut checked,
    )
}

fn visit_policy_completions(
    prefix: &[i64],
    observation: &PublicObservation,
    history: &PublicHistory,
    fields: &[PolicyField],
    index: usize,
    values: &mut Vec<i64>,
    checked: &mut usize,
) -> bool {
    if index == fields.len() {
        *checked += 1;
        let mut partial = prefix[..3].to_vec();
        partial.extend(values.iter().copied());
        let Ok(complete) = complete_policy_tokens(&partial) else {
            return false;
        };
        let Ok(Action::Propose { candidate }) = codec::decode_action(&complete) else {
            return false;
        };
        return !history
            .candidates
            .values()
            .any(|known| known.policy == candidate.policy);
    }
    let options = match fields[index] {
        PolicyField::ThresholdHigh => threshold_high_options(observation),
        PolicyField::ThresholdLow => {
            let Some(high) = values.last().copied() else {
                return false;
            };
            threshold_low_options(high, observation)
        }
        PolicyField::Operation { alone } => eligible_operation_tokens(observation, alone),
        PolicyField::Flag => flag_tokens(),
    };
    if index < values.len() {
        if !options.contains(&values[index]) {
            return false;
        }
        return visit_policy_completions(
            prefix,
            observation,
            history,
            fields,
            index + 1,
            values,
            checked,
        );
    }
    for token in options {
        values.push(token);
        if visit_policy_completions(
            prefix,
            observation,
            history,
            fields,
            index + 1,
            values,
            checked,
        ) {
            return true;
        }
        values.pop();
        // At most eight hypotheses can already be occupied. Once that many
        // unique completions have been checked, a later valid one is new.
        if *checked > history.candidates.len() {
            return true;
        }
    }
    false
}

fn policy_fields(policy_kind: i64) -> Result<Vec<PolicyField>, String> {
    let single = policy_token(&CandidatePolicy::Single {
        operation: OperationId::A,
    })?;
    let by_scale = policy_token(&CandidatePolicy::ByScale {
        threshold: 1,
        below: OperationId::A,
        at_or_above: OperationId::A,
    })?;
    let sequence = policy_token(&CandidatePolicy::Sequence {
        first: OperationId::A,
        second: OperationId::A,
    })?;
    let by_scale_sequence = policy_token(&CandidatePolicy::ByScaleSequence {
        threshold: 1,
        single: OperationId::A,
        first: OperationId::A,
        second: OperationId::A,
        sequence_below: false,
    })?;
    if policy_kind == single {
        Ok(vec![PolicyField::Operation { alone: true }])
    } else if policy_kind == by_scale {
        Ok(vec![
            PolicyField::ThresholdHigh,
            PolicyField::ThresholdLow,
            PolicyField::Operation { alone: true },
            PolicyField::Operation { alone: true },
        ])
    } else if policy_kind == sequence {
        Ok(vec![
            PolicyField::Operation { alone: false },
            PolicyField::Operation { alone: false },
        ])
    } else if policy_kind == by_scale_sequence {
        Ok(vec![
            PolicyField::ThresholdHigh,
            PolicyField::ThresholdLow,
            PolicyField::Operation { alone: true },
            PolicyField::Operation { alone: false },
            PolicyField::Operation { alone: false },
            PolicyField::Flag,
        ])
    } else {
        Err("unknown candidate policy token".into())
    }
}

fn complete_policy_tokens(prefix: &[i64]) -> Result<Vec<i64>, String> {
    let sample = codec::encode_action(&sample_propose())?;
    let parents = sample.get(4).copied().ok_or("missing parent delimiter")?;
    let parents_end = sample.get(5).copied().ok_or("missing parent terminator")?;
    let action_end = *sample.last().ok_or("missing action terminator")?;
    let mut complete = prefix.to_vec();
    complete.extend([parents, parents_end, action_end]);
    Ok(complete)
}

fn threshold_high_options(observation: &PublicObservation) -> Vec<i64> {
    let domain = observation.legal_operations.scale_domain;
    (domain.min..domain.max)
        .map(|value| byte_tokens(value).0)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

fn threshold_low_options(high: i64, observation: &PublicObservation) -> Vec<i64> {
    let domain = observation.legal_operations.scale_domain;
    (domain.min..domain.max)
        .filter_map(|value| {
            let (high_token, low_token) = byte_tokens(value);
            (high_token == high).then_some(low_token)
        })
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

fn flag_tokens() -> Vec<i64> {
    [false, true]
        .into_iter()
        .filter_map(|flag| {
            codec::encode_action(&Action::Propose {
                candidate: Candidate {
                    id: "c0".into(),
                    policy: CandidatePolicy::ByScaleSequence {
                        threshold: 1,
                        single: OperationId::A,
                        first: OperationId::A,
                        second: OperationId::A,
                        sequence_below: flag,
                    },
                    parents: Vec::new(),
                },
            })
            .ok()
            .map(|encoded| encoded[8])
        })
        .collect()
}

fn action_kind(action: &Action) -> Result<i64, String> {
    codec::encode_action(action)?
        .first()
        .copied()
        .ok_or_else(|| "encoded action missing kind token".into())
}

fn policy_token(policy: &CandidatePolicy) -> Result<i64, String> {
    let tokens = codec::encode_action(&Action::Propose {
        candidate: Candidate {
            id: "c0".into(),
            policy: policy.clone(),
            parents: Vec::new(),
        },
    })?;
    tokens
        .get(2)
        .copied()
        .ok_or_else(|| "missing policy token".into())
}

fn policy_form_type(policy: &CandidatePolicy) -> PolicyForm {
    match policy {
        CandidatePolicy::Single { .. } => PolicyForm::Single,
        CandidatePolicy::ByScale { .. } => PolicyForm::ByScale,
        CandidatePolicy::Sequence { .. } => PolicyForm::Sequence,
        CandidatePolicy::ByScaleSequence { .. } => PolicyForm::ByScaleSequence,
    }
}

fn operation_token(operation: OperationId) -> Result<i64, String> {
    let tokens = codec::encode_action(&Action::Propose {
        candidate: Candidate {
            id: "c0".into(),
            policy: CandidatePolicy::Single { operation },
            parents: Vec::new(),
        },
    })?;
    tokens
        .get(3)
        .copied()
        .ok_or_else(|| "missing operation token".into())
}

fn candidate_token(id: &str) -> Result<i64, String> {
    let candidate = Candidate {
        id: id.to_owned(),
        policy: CandidatePolicy::Single {
            operation: OperationId::A,
        },
        parents: Vec::new(),
    };
    codec::encode_action(&Action::Propose { candidate })?
        .get(1)
        .copied()
        .ok_or_else(|| "missing candidate token".into())
}

fn candidate_id(token: &i64) -> Option<String> {
    (0..8).find_map(|index| {
        let id = format!("c{index}");
        (candidate_token(&id).ok() == Some(*token)).then_some(id)
    })
}

fn byte_tokens(value: u32) -> (i64, i64) {
    let encoded = codec::encode_action(&Action::Probe {
        candidate_id: "c0".into(),
        scale: value,
    })
    .expect("u8 scale encodes");
    (encoded[2], encoded[3])
}

fn parent_end_token() -> Result<i64, String> {
    let tokens = codec::encode_action(&sample_propose())?;
    tokens
        .get(5)
        .copied()
        .ok_or_else(|| "missing parent terminator".into())
}

fn root_action_tokens(
    syntax: &[i64],
    observation: &PublicObservation,
    history: &PublicHistory,
) -> Result<Vec<i64>, String> {
    let mut allowed = Vec::with_capacity(6);
    let has_live_candidates = history
        .candidates
        .values()
        .any(|candidate| candidate.status != Status::Rejected);
    let has_probed_candidate = history
        .candidates
        .values()
        .any(|candidate| candidate.status == Status::Probed);
    let has_accepted_candidate = history
        .candidates
        .values()
        .any(|candidate| candidate.status == Status::Accepted);

    if history.candidates.len() < MAX_CANDIDATES {
        push_kind(&mut allowed, syntax, &sample_propose())?;
    }
    if observation.budget.probes_remaining > 0 && has_live_candidates {
        push_kind(&mut allowed, syntax, &sample_probe())?;
    }
    if has_probed_candidate {
        push_kind(&mut allowed, syntax, &sample_accept())?;
    }
    if has_live_candidates {
        push_kind(&mut allowed, syntax, &sample_reject())?;
    }
    if has_accepted_candidate {
        push_kind(&mut allowed, syntax, &sample_finalize())?;
    }
    // STOP is always available, including the empty and budget-exhausted cases.
    push_kind(&mut allowed, syntax, &Action::Stop)?;
    Ok(allowed)
}

fn push_kind(allowed: &mut Vec<i64>, syntax: &[i64], action: &Action) -> Result<(), String> {
    let token = codec::encode_action(action)?[0];
    if syntax.contains(&token) && !allowed.contains(&token) {
        allowed.push(token);
    }
    Ok(())
}

fn sample_propose() -> Action {
    Action::Propose {
        candidate: Candidate {
            id: "c0".into(),
            policy: CandidatePolicy::Single {
                operation: OperationId::A,
            },
            parents: Vec::new(),
        },
    }
}

fn sample_probe() -> Action {
    Action::Probe {
        candidate_id: "c0".into(),
        scale: 1,
    }
}

fn sample_accept() -> Action {
    Action::Accept {
        candidate_id: "c0".into(),
    }
}

fn sample_reject() -> Action {
    Action::Reject {
        candidate_id: "c0".into(),
    }
}

fn sample_finalize() -> Action {
    Action::Finalize {
        candidate_id: "c0".into(),
    }
}

fn valid_candidate_id(id: &str) -> bool {
    matches!(id, "c0" | "c1" | "c2" | "c3" | "c4" | "c5" | "c6" | "c7")
}

#[cfg(test)]
mod tests {
    use super::*;
    use cra_general::cognitive_probe::{ProbeBudget, Split, make_episode};

    fn observation() -> PublicObservation {
        make_episode(Split::Train, 42, 0, ProbeBudget::default())
            .unwrap()
            .observe()
            .clone()
    }

    fn acknowledged(history: &mut PublicHistory, action: Action, event: ActionEvent) {
        history.acknowledge(
            &action,
            &StepOutcome {
                event,
                observation: observation(),
                terminal: false,
            },
        );
    }

    fn kind(action: &Action) -> i64 {
        codec::encode_action(action).unwrap()[0]
    }

    #[test]
    fn empty_state_keeps_propose_and_stop_only() {
        let decision = allowed_next_tokens(&[], &observation(), &PublicHistory::default()).unwrap();
        assert_eq!(decision.allowed_count, 2);
        assert!(
            decision
                .allowed_token_ids
                .contains(&kind(&sample_propose()))
        );
        assert!(decision.allowed_token_ids.contains(&kind(&Action::Stop)));
        for action in [
            sample_probe(),
            sample_accept(),
            sample_reject(),
            sample_finalize(),
        ] {
            assert!(!decision.allowed_token_ids.contains(&kind(&action)));
        }
        assert_eq!(decision.pruned_token_count, 4);
        assert!(!decision.forced);
        assert!(!decision.forced_by_state_mask);
    }

    #[test]
    fn candidate_lifecycle_enables_only_state_supported_action_kinds() {
        let obs = observation();
        let mut history = PublicHistory::default();
        let proposal = sample_propose();
        acknowledged(
            &mut history,
            proposal,
            ActionEvent::CandidateProposed {
                candidate_id: "c0".into(),
            },
        );
        let proposed = allowed_next_tokens(&[], &obs, &history).unwrap();
        assert!(proposed.allowed_token_ids.contains(&kind(&sample_probe())));
        assert!(proposed.allowed_token_ids.contains(&kind(&sample_reject())));
        assert!(!proposed.allowed_token_ids.contains(&kind(&sample_accept())));
        assert!(
            !proposed
                .allowed_token_ids
                .contains(&kind(&sample_finalize()))
        );

        acknowledged(
            &mut history,
            sample_probe(),
            ActionEvent::ProbeObserved {
                candidate_id: "c0".into(),
                scale: 1,
            },
        );
        let probed = allowed_next_tokens(&[], &obs, &history).unwrap();
        assert!(probed.allowed_token_ids.contains(&kind(&sample_accept())));
        assert!(probed.allowed_token_ids.contains(&kind(&sample_probe())));

        acknowledged(
            &mut history,
            sample_accept(),
            ActionEvent::CandidateAccepted {
                candidate_id: "c0".into(),
            },
        );
        let accepted = allowed_next_tokens(&[], &obs, &history).unwrap();
        assert!(
            accepted
                .allowed_token_ids
                .contains(&kind(&sample_finalize()))
        );

        acknowledged(
            &mut history,
            sample_reject(),
            ActionEvent::CandidateRejected {
                candidate_id: "c0".into(),
            },
        );
        let rejected = allowed_next_tokens(&[], &obs, &history).unwrap();
        assert!(!rejected.allowed_token_ids.contains(&kind(&sample_probe())));
        assert!(!rejected.allowed_token_ids.contains(&kind(&sample_accept())));
        assert!(!rejected.allowed_token_ids.contains(&kind(&sample_reject())));
        assert!(
            !rejected
                .allowed_token_ids
                .contains(&kind(&sample_finalize()))
        );
        assert!(rejected.allowed_token_ids.contains(&kind(&Action::Stop)));
    }

    #[test]
    fn exhausted_probe_budget_removes_probe_but_not_stop() {
        let mut obs = observation();
        obs.budget.probes_remaining = 0;
        let mut history = PublicHistory::default();
        acknowledged(
            &mut history,
            sample_propose(),
            ActionEvent::CandidateProposed {
                candidate_id: "c0".into(),
            },
        );
        let decision = allowed_next_tokens(&[], &obs, &history).unwrap();
        assert!(!decision.allowed_token_ids.contains(&kind(&sample_probe())));
        assert!(decision.allowed_token_ids.contains(&kind(&Action::Stop)));
    }

    #[test]
    fn full_candidate_state_removes_propose() {
        let mut history = PublicHistory::default();
        let policies = [
            CandidatePolicy::Single {
                operation: OperationId::A,
            },
            CandidatePolicy::Single {
                operation: OperationId::B,
            },
            CandidatePolicy::Single {
                operation: OperationId::C,
            },
            CandidatePolicy::Sequence {
                first: OperationId::A,
                second: OperationId::A,
            },
            CandidatePolicy::Sequence {
                first: OperationId::A,
                second: OperationId::B,
            },
            CandidatePolicy::Sequence {
                first: OperationId::A,
                second: OperationId::C,
            },
            CandidatePolicy::Sequence {
                first: OperationId::B,
                second: OperationId::A,
            },
            CandidatePolicy::Sequence {
                first: OperationId::B,
                second: OperationId::B,
            },
        ];
        for (index, policy) in policies.into_iter().enumerate() {
            let id = format!("c{index}");
            let candidate = Candidate {
                id: id.clone(),
                policy,
                parents: Vec::new(),
            };
            acknowledged(
                &mut history,
                Action::Propose { candidate },
                ActionEvent::CandidateProposed { candidate_id: id },
            );
        }
        let decision = allowed_next_tokens(&[], &observation(), &history).unwrap();
        assert!(
            !decision
                .allowed_token_ids
                .contains(&kind(&sample_propose()))
        );
        assert!(decision.allowed_token_ids.contains(&kind(&Action::Stop)));
    }

    #[test]
    fn after_first_token_mask_is_exactly_the_syntax_grammar() {
        let obs = observation();
        let mut history = PublicHistory::default();
        acknowledged(
            &mut history,
            sample_propose(),
            ActionEvent::CandidateProposed {
                candidate_id: "c0".into(),
            },
        );
        let prefix = codec::encode_action(&sample_probe()).unwrap();
        let partial = &prefix[..1];
        let decision = allowed_next_tokens(partial, &obs, &history).unwrap();
        assert_eq!(
            decision.allowed_token_ids,
            codec::allowed_next_tokens(partial).unwrap()
        );
        assert_eq!(decision.pruned_token_count, 0);
        assert!(!decision.forced_by_state_mask);
    }

    fn parameter_decision(
        prefix: &[i64],
        obs: &PublicObservation,
        history: &PublicHistory,
    ) -> AllowedDecision {
        allowed_next_tokens_with_parameters(prefix, obs, history).unwrap()
    }

    fn propose_action(id: &str, policy: CandidatePolicy) -> Action {
        Action::Propose {
            candidate: Candidate {
                id: id.to_owned(),
                policy,
                parents: Vec::new(),
            },
        }
    }

    #[test]
    fn parameter_mask_filters_used_candidate_ids_but_keeps_every_free_id() {
        let mut history = PublicHistory::default();
        let candidate = propose_action(
            "c0",
            CandidatePolicy::Single {
                operation: OperationId::A,
            },
        );
        acknowledged(
            &mut history,
            candidate.clone(),
            ActionEvent::CandidateProposed {
                candidate_id: "c0".into(),
            },
        );
        let start = action_kind(&candidate).unwrap();
        let decision = parameter_decision(&[start], &observation(), &history);
        assert!(
            !decision
                .allowed_token_ids
                .contains(&candidate_token("c0").unwrap())
        );
        for index in 1..8 {
            assert!(
                decision
                    .allowed_token_ids
                    .contains(&candidate_token(&format!("c{index}")).unwrap())
            );
        }
    }

    #[test]
    fn parameter_mask_restricts_scale_and_threshold_to_public_domain() {
        let mut obs = observation();
        obs.legal_operations.scale_domain =
            cra_general::cognitive_probe::ScaleDomain { min: 10, max: 13 };
        let history = PublicHistory::default();
        let proposal_kind = action_kind(&sample_propose()).unwrap();
        let candidate = propose_action(
            "c0",
            CandidatePolicy::ByScale {
                threshold: 11,
                below: OperationId::A,
                at_or_above: OperationId::B,
            },
        );
        let encoded = codec::encode_action(&candidate).unwrap();
        let by_scale_token = encoded[2];
        let prefix = [proposal_kind, encoded[1], by_scale_token];
        let high = parameter_decision(&prefix, &obs, &history);
        let expected_highs: BTreeSet<i64> = [10, 11, 12]
            .into_iter()
            .map(|value| byte_tokens(value).0)
            .collect();
        assert_eq!(
            high.allowed_token_ids.into_iter().collect::<BTreeSet<_>>(),
            expected_highs
        );

        let threshold_11 = byte_tokens(11);
        let with_high = [prefix.as_slice(), &[threshold_11.0]].concat();
        let low = parameter_decision(&with_high, &obs, &history);
        let expected_lows: BTreeSet<i64> = [10, 11, 12]
            .into_iter()
            .map(|value| byte_tokens(value))
            .filter(|(high, _)| *high == threshold_11.0)
            .map(|(_, low)| low)
            .collect();
        assert_eq!(
            low.allowed_token_ids.into_iter().collect::<BTreeSet<_>>(),
            expected_lows
        );
    }

    #[test]
    fn parameter_mask_filters_probe_ids_and_already_tested_scale() {
        let mut obs = observation();
        obs.legal_operations.scale_domain =
            cra_general::cognitive_probe::ScaleDomain { min: 10, max: 12 };
        let mut history = PublicHistory::default();
        let candidate = propose_action(
            "c0",
            CandidatePolicy::Single {
                operation: OperationId::A,
            },
        );
        acknowledged(
            &mut history,
            candidate.clone(),
            ActionEvent::CandidateProposed {
                candidate_id: "c0".into(),
            },
        );
        let probe = Action::Probe {
            candidate_id: "c0".into(),
            scale: 11,
        };
        let encoded = codec::encode_action(&probe).unwrap();
        let after_probe_kind = parameter_decision(&[encoded[0]], &obs, &history);
        assert_eq!(
            after_probe_kind.allowed_token_ids,
            vec![candidate_token("c0").unwrap()]
        );
        let after_candidate = parameter_decision(&encoded[..2], &obs, &history);
        assert!(
            after_candidate
                .allowed_token_ids
                .contains(&byte_tokens(11).0)
        );
        let after_high = parameter_decision(&encoded[..3], &obs, &history);
        assert!(after_high.allowed_token_ids.contains(&byte_tokens(10).1));
        acknowledged(
            &mut history,
            probe,
            ActionEvent::ProbeObserved {
                candidate_id: "c0".into(),
                scale: 11,
            },
        );
        let after_high = parameter_decision(&encoded[..3], &obs, &history);
        assert!(!after_high.allowed_token_ids.contains(&byte_tokens(11).1));
        assert!(after_high.allowed_token_ids.contains(&byte_tokens(10).1));
        assert!(after_high.allowed_token_ids.contains(&byte_tokens(12).1));
    }

    #[test]
    fn parameter_mask_allows_repeats_when_public_contract_declares_them() {
        let mut obs = observation();
        obs.legal_operations.scale_domain =
            cra_general::cognitive_probe::ScaleDomain { min: 10, max: 12 };
        obs.legal_operations.allow_repeated_probes = true;
        let mut history = PublicHistory::default();
        let candidate = propose_action(
            "c0",
            CandidatePolicy::Single {
                operation: OperationId::A,
            },
        );
        acknowledged(
            &mut history,
            candidate,
            ActionEvent::CandidateProposed {
                candidate_id: "c0".into(),
            },
        );
        let probe = Action::Probe {
            candidate_id: "c0".into(),
            scale: 11,
        };
        acknowledged(
            &mut history,
            probe.clone(),
            ActionEvent::ProbeObserved {
                candidate_id: "c0".into(),
                scale: 11,
            },
        );
        let encoded = codec::encode_action(&probe).unwrap();
        let repeated_scale = parameter_decision(&encoded[..3], &obs, &history);
        assert!(
            repeated_scale
                .allowed_token_ids
                .contains(&byte_tokens(11).1),
            "public repeat-probe capability should keep the previously measured scale available"
        );
    }

    #[test]
    fn parameter_mask_enforces_parent_lineage_and_does_not_allow_partial_parents() {
        let mut history = PublicHistory::default();
        for (id, operation) in [("c0", OperationId::A), ("c1", OperationId::B)] {
            let action = propose_action(id, CandidatePolicy::Single { operation });
            acknowledged(
                &mut history,
                action.clone(),
                ActionEvent::CandidateProposed {
                    candidate_id: id.into(),
                },
            );
        }
        let child = Action::Propose {
            candidate: Candidate {
                id: "c2".into(),
                policy: CandidatePolicy::Sequence {
                    first: OperationId::A,
                    second: OperationId::B,
                },
                parents: vec!["c0".into(), "c1".into()],
            },
        };
        let encoded = codec::encode_action(&child).unwrap();
        let marker_index = 5;
        let after_marker = parameter_decision(&encoded[..=marker_index], &observation(), &history);
        assert_eq!(
            after_marker.allowed_token_ids.len(),
            2,
            "empty lineage or matching first parent"
        );
        let after_parent_a_prefix =
            [&encoded[..=marker_index], &[candidate_token("c0").unwrap()]].concat();
        let after_parent_a = parameter_decision(&after_parent_a_prefix, &observation(), &history);
        assert_eq!(
            after_parent_a.allowed_token_ids,
            vec![candidate_token("c1").unwrap()]
        );
        let full_parents_prefix = [
            &after_parent_a_prefix[..],
            &[candidate_token("c1").unwrap()],
        ]
        .concat();
        let after_parent_b = parameter_decision(&full_parents_prefix, &observation(), &history);
        assert_eq!(
            after_parent_b.allowed_token_ids,
            vec![parent_end_token().unwrap()]
        );

        let mut incomplete_history = PublicHistory::default();
        let only_a = propose_action(
            "c0",
            CandidatePolicy::Single {
                operation: OperationId::A,
            },
        );
        acknowledged(
            &mut incomplete_history,
            only_a,
            ActionEvent::CandidateProposed {
                candidate_id: "c0".into(),
            },
        );
        let child = Action::Propose {
            candidate: Candidate {
                id: "c1".into(),
                policy: CandidatePolicy::Sequence {
                    first: OperationId::A,
                    second: OperationId::B,
                },
                parents: vec![],
            },
        };
        let encoded = codec::encode_action(&child).unwrap();
        let after_marker = parameter_decision(
            &encoded[..=marker_index],
            &observation(),
            &incomplete_history,
        );
        assert_eq!(
            after_marker.allowed_token_ids,
            vec![parent_end_token().unwrap()]
        );
    }

    #[test]
    fn parameter_mask_drops_policy_forms_with_no_untried_completion() {
        let mut history = PublicHistory::default();
        for (id, operation) in [
            ("c0", OperationId::A),
            ("c1", OperationId::B),
            ("c2", OperationId::C),
        ] {
            let action = propose_action(id, CandidatePolicy::Single { operation });
            acknowledged(
                &mut history,
                action.clone(),
                ActionEvent::CandidateProposed {
                    candidate_id: id.into(),
                },
            );
        }
        let start = action_kind(&sample_propose()).unwrap();
        let candidate = candidate_token("c3").unwrap();
        let forms = parameter_decision(&[start, candidate], &observation(), &history);
        let single = policy_token(&CandidatePolicy::Single {
            operation: OperationId::A,
        })
        .unwrap();
        assert!(!forms.allowed_token_ids.contains(&single));
        assert!(!forms.allowed_token_ids.is_empty());
    }

    #[test]
    fn parameter_mask_removes_propose_when_public_policy_space_is_exhausted() {
        let mut obs = observation();
        obs.legal_operations
            .operations
            .retain(|operation| operation.id == OperationId::A);
        obs.legal_operations.supported_policies = vec![PolicyForm::Single];
        let mut history = PublicHistory::default();
        let action = propose_action(
            "c0",
            CandidatePolicy::Single {
                operation: OperationId::A,
            },
        );
        acknowledged(
            &mut history,
            action,
            ActionEvent::CandidateProposed {
                candidate_id: "c0".into(),
            },
        );
        let decision = parameter_decision(&[], &obs, &history);
        assert!(
            !decision
                .allowed_token_ids
                .contains(&action_kind(&sample_propose()).unwrap())
        );
        assert!(
            decision
                .allowed_token_ids
                .contains(&action_kind(&Action::Stop).unwrap())
        );
    }
}
