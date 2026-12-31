//! Builds candidate-memory directives from sampled actions and public events.
//!
//! This adapter is deliberately separate from policy sampling and model core
//! code. It records the public candidate lanes visible at each sampling prefix,
//! scores candidate-ID logits only where the exact sampler support includes a
//! candidate token, and attaches state transitions only after the complete
//! encoded public event has been appended.

use std::collections::BTreeMap;

use cra_general::cognitive_probe::{
    Action, ActionEvent, Candidate, CandidatePolicy, OperationId, StepOutcome,
};
use cra_general::lm::{CandidateMemoryEvent, CandidateMemoryPlan};

use super::codec;

pub(crate) const CANDIDATE_LANES: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CandidateLife {
    Live,
    Rejected,
}

/// Public lifecycle facts needed to construct lane directives. Measurement
/// values are intentionally absent from this structure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CandidateMeta {
    lane: usize,
    life: CandidateLife,
}

/// Incremental public-event adapter plus the full, append-only replay plan.
///
/// Every call to [`Self::plan_prefix`] snapshots the lanes visible at that
/// exact prefix. Later acknowledgements never rewrite old lane snapshots.
#[derive(Debug, Clone)]
pub(crate) struct CandidateMemoryLedger {
    candidate_token_ids: Vec<i64>,
    transcript: Vec<i64>,
    read_lanes_by_token: Vec<Vec<usize>>,
    score_candidate_ids_by_token: Vec<bool>,
    events_by_token: Vec<Option<CandidateMemoryEvent>>,
    candidates: BTreeMap<String, CandidateMeta>,
    pending_prefix: Option<Vec<i64>>,
}

impl CandidateMemoryLedger {
    /// Start from the exact prompt already supplied to the model. The initial
    /// transcript must end at an action prompt and precedes all candidate IDs.
    pub(crate) fn new(initial_transcript: Vec<i64>) -> Result<Self, String> {
        if initial_transcript.last() != Some(&codec::ACTION_PROMPT) {
            return Err("candidate-memory transcript must start at ACTION_PROMPT boundary".into());
        }
        let candidate_token_ids = candidate_token_ids()?;
        let len = initial_transcript.len();
        Ok(Self {
            candidate_token_ids,
            transcript: initial_transcript,
            read_lanes_by_token: vec![Vec::new(); len],
            score_candidate_ids_by_token: vec![false; len],
            events_by_token: vec![None; len],
            candidates: BTreeMap::new(),
            pending_prefix: None,
        })
    }

    /// Record the current complete model input and the exact token support
    /// returned by the sampler. `processed_prefix_len` is zero for replay and
    /// the prior persistent-state boundary for online incremental execution.
    ///
    /// The current output row reads the candidates known at this prefix. Its
    /// lane-specific ID scoring flag is enabled only if this call's actual
    /// allowed set contains one or more candidate-ID tokens.
    pub(crate) fn plan_prefix(
        &mut self,
        input_prefix: &[i64],
        actual_allowed_token_ids: &[i64],
        processed_prefix_len: usize,
    ) -> Result<CandidateMemoryPlan, String> {
        if processed_prefix_len > input_prefix.len() {
            return Err("processed prefix is past the current sampling prefix".into());
        }
        if !input_prefix.starts_with(&self.transcript) {
            return Err(
                "sampling prefix diverged from committed candidate-memory transcript".into(),
            );
        }
        if self
            .pending_prefix
            .as_ref()
            .is_some_and(|pending| !input_prefix.starts_with(pending))
        {
            return Err("sampling prefix rewrote an already recorded action token".into());
        }
        if input_prefix.len() < self.read_lanes_by_token.len() {
            return Err("sampling prefix is shorter than its lane plan".into());
        }
        let live = self.live_lanes();
        while self.read_lanes_by_token.len() < input_prefix.len() {
            self.read_lanes_by_token.push(live.clone());
            self.score_candidate_ids_by_token.push(false);
            self.events_by_token.push(None);
        }
        self.pending_prefix = Some(input_prefix.to_vec());

        let last_position = input_prefix
            .len()
            .checked_sub(1)
            .ok_or("empty candidate-memory sampling prefix")?;
        // The final transcript position predicts the next sampled token. Do
        // not infer candidate-ID positions from a completed future action:
        // use exactly the support that the sampler used at this prefix.
        self.score_candidate_ids_by_token[last_position] = actual_allowed_token_ids
            .iter()
            .any(|token| self.candidate_token_ids.contains(token));
        self.read_lanes_by_token[last_position] = live;

        self.make_plan(processed_prefix_len)
    }

    /// Commit one decoded action and its public environment event.
    ///
    /// `action_tokens` are exactly those sampled by the model. `result_tokens`
    /// are the encoded public event block. A memory transition is emitted only
    /// when `result_appended` is true and the block ends in RESULT_END. No
    /// measurement field is extracted or copied into the state plan: visible
    /// values remain ordinary transcript tokens, while hidden-feedback input
    /// naturally contains only the public event and budget tokens.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit_transition(
        &mut self,
        action: &Action,
        outcome: &StepOutcome,
        action_tokens: &[i64],
        result_tokens: &[i64],
        result_appended: bool,
        next_action_prompt: bool,
    ) -> Result<CandidateMemoryPlan, String> {
        let mut next = self.clone();
        let plan = next.commit_action_tokens(
            Some(action),
            outcome,
            action_tokens,
            result_tokens,
            result_appended,
            next_action_prompt,
        )?;
        *self = next;
        Ok(plan)
    }

    /// Commit a syntactically incomplete or un-decodable sampled action. Such
    /// a row can extend the exact transcript, but it can never create a
    /// candidate-state transition.
    pub(crate) fn commit_unparsed_transition(
        &mut self,
        outcome: &StepOutcome,
        action_tokens: &[i64],
        result_tokens: &[i64],
        result_appended: bool,
        next_action_prompt: bool,
    ) -> Result<CandidateMemoryPlan, String> {
        if !matches!(outcome.event, ActionEvent::Invalid { .. }) {
            return Err("an unparsed action must have a public Invalid event".into());
        }
        let mut next = self.clone();
        let plan = next.commit_action_tokens(
            None,
            outcome,
            action_tokens,
            result_tokens,
            result_appended,
            next_action_prompt,
        )?;
        *self = next;
        Ok(plan)
    }

    fn commit_action_tokens(
        &mut self,
        action: Option<&Action>,
        outcome: &StepOutcome,
        action_tokens: &[i64],
        result_tokens: &[i64],
        result_appended: bool,
        next_action_prompt: bool,
    ) -> Result<CandidateMemoryPlan, String> {
        let sampled_prefix = self
            .pending_prefix
            .as_ref()
            .unwrap_or(&self.transcript)
            .clone();
        if !sampled_prefix.starts_with(&self.transcript) {
            return Err("pending action does not extend committed transcript".into());
        }
        if sampled_prefix.len() != self.read_lanes_by_token.len() {
            return Err("pending action prefix and directive arrays differ in length".into());
        }
        if action_tokens.is_empty() {
            return Err("sampled action cannot be empty".into());
        }
        if let Some(action) = action {
            if action_tokens.last() != Some(&codec::ACTION_END) {
                return Err("decoded sampled action must end at ACTION_END".into());
            }
            let expected_action = codec::encode_action(action)?;
            if action_tokens != expected_action {
                return Err("sampled action tokens do not encode the decoded action".into());
            }
        }
        if result_appended
            && (result_tokens.is_empty() || result_tokens.last() != Some(&codec::RESULT_END))
        {
            return Err("a complete public result block must end at RESULT_END".into());
        }
        if !result_appended && next_action_prompt {
            return Err("cannot start another action when its result was not appended".into());
        }
        if outcome.terminal && next_action_prompt {
            return Err("terminal outcome cannot be followed by ACTION_PROMPT".into());
        }

        // Preserve action-time lane snapshots. No candidate learned from the
        // final action/event is allowed to appear in an earlier prefix row.
        let visible_before_action = self.live_lanes();
        let action_start = self.transcript.len();
        let expected_pending_len = action_start + action_tokens.len().saturating_sub(1);
        if sampled_prefix.len() != expected_pending_len
            || sampled_prefix.get(action_start..) != Some(&action_tokens[..action_tokens.len() - 1])
        {
            return Err("sampler prefix must end immediately before the last action token".into());
        }
        // The final sampled token was just selected from the previous row; add
        // its own row now so event/result tokens can read the committed action.
        self.read_lanes_by_token.push(visible_before_action.clone());
        self.score_candidate_ids_by_token.push(false);
        self.events_by_token.push(None);

        let result_start = action_start + action_tokens.len();
        let transition = if result_appended {
            if let Some(action) = action {
                self.public_transition(action, &outcome.event)?
            } else {
                None
            }
        } else {
            None
        };
        let read_before_event = match (&transition, action) {
            (Some(CandidateMemoryEvent::Proposed { parent_ids, .. }), _) => parent_ids.clone(),
            (Some(CandidateMemoryEvent::ProbeObserved { candidate_id }), _)
            | (Some(CandidateMemoryEvent::Rejected { candidate_id }), _) => vec![*candidate_id],
            (None, Some(Action::Probe { candidate_id, .. }))
            | (None, Some(Action::Accept { candidate_id }))
            | (None, Some(Action::Reject { candidate_id }))
            | (None, Some(Action::Finalize { candidate_id })) => {
                self.lane_for_public_id(candidate_id).into_iter().collect()
            }
            _ => visible_before_action.clone(),
        };
        for (offset, _) in result_tokens.iter().enumerate().take(if result_appended {
            result_tokens.len()
        } else {
            0
        }) {
            self.read_lanes_by_token.push(read_before_event.clone());
            self.score_candidate_ids_by_token.push(false);
            self.events_by_token.push(None);
            if offset + 1 == result_tokens.len() {
                if let Some(event) = &transition {
                    let position = result_start + offset;
                    self.events_by_token[position] = Some(event.clone());
                }
            }
        }

        self.transcript = sampled_prefix;
        self.transcript
            .push(*action_tokens.last().expect("non-empty action"));
        if result_appended {
            self.transcript.extend_from_slice(result_tokens);
        }
        if let Some(event) = transition {
            self.apply_public_transition(
                action.ok_or("transition requires a decoded action")?,
                &event,
            )?;
        }
        if next_action_prompt {
            let prompt_position = self.transcript.len();
            self.transcript.push(codec::ACTION_PROMPT);
            self.read_lanes_by_token.push(self.live_lanes());
            self.score_candidate_ids_by_token.push(false);
            self.events_by_token.push(None);
            debug_assert_eq!(self.read_lanes_by_token.len(), prompt_position + 1);
        }
        self.pending_prefix = None;
        self.make_plan(0)
    }

    /// Full episode plan for one-tape replay and cross-action BPTT.
    pub(crate) fn full_replay_plan(&self) -> Result<CandidateMemoryPlan, String> {
        if self.pending_prefix.is_some() {
            return Err("cannot replay an episode with an uncommitted action prefix".into());
        }
        self.make_plan(0)
    }

    /// Plan for a streaming forward whose persistent bank already includes
    /// every event before `processed_prefix_len`.
    #[cfg(test)]
    pub(crate) fn incremental_plan(
        &self,
        processed_prefix_len: usize,
    ) -> Result<CandidateMemoryPlan, String> {
        if self.pending_prefix.is_some() {
            return Err("incremental plan requires an action/event boundary".into());
        }
        self.make_plan(processed_prefix_len)
    }

    pub(crate) fn transcript(&self) -> &[i64] {
        &self.transcript
    }

    fn make_plan(&self, processed_prefix_len: usize) -> Result<CandidateMemoryPlan, String> {
        let plan_transcript = self.pending_prefix.as_ref().unwrap_or(&self.transcript);
        if processed_prefix_len > plan_transcript.len() {
            return Err("processed prefix is past the current transcript".into());
        }
        let mut reads = self.read_lanes_by_token.clone();
        let mut scores = self.score_candidate_ids_by_token.clone();
        let mut events = self.events_by_token.clone();
        if processed_prefix_len > 0 {
            for position in 0..processed_prefix_len {
                reads[position].clear();
                scores[position] = false;
                events[position] = None;
            }
        }
        CandidateMemoryPlan::new(
            plan_transcript.clone(),
            self.candidate_token_ids.clone(),
            processed_prefix_len,
            reads,
            scores,
            events,
        )
        .map_err(|error| error.to_string())
    }

    fn public_transition(
        &self,
        action: &Action,
        event: &ActionEvent,
    ) -> Result<Option<CandidateMemoryEvent>, String> {
        match (action, event) {
            (Action::Propose { candidate }, ActionEvent::CandidateProposed { candidate_id })
                if candidate.id == *candidate_id =>
            {
                let Some(lane) = lane_for_id(candidate_id) else {
                    return Ok(None);
                };
                if self.candidates.contains_key(candidate_id) {
                    return Ok(None);
                }
                let mut parents = Vec::with_capacity(candidate.parents.len());
                for parent in &candidate.parents {
                    let Some(meta) = self.candidates.get(parent) else {
                        return Err(format!("acknowledged parent {parent} has no public lane"));
                    };
                    if meta.life == CandidateLife::Rejected {
                        return Ok(None);
                    }
                    parents.push(meta.lane);
                }
                Ok(Some(CandidateMemoryEvent::Proposed {
                    candidate_id: lane,
                    parent_ids: parents,
                }))
            }
            (
                Action::Probe {
                    candidate_id: requested,
                    scale,
                },
                ActionEvent::ProbeObserved {
                    candidate_id: acknowledged,
                    scale: observed_scale,
                },
            ) if requested == acknowledged && scale == observed_scale => {
                let Some(meta) = self.candidates.get(requested) else {
                    return Err(format!(
                        "observed probe owner {requested} has no public lane"
                    ));
                };
                if meta.life == CandidateLife::Rejected {
                    return Ok(None);
                }
                Ok(Some(CandidateMemoryEvent::ProbeObserved {
                    candidate_id: meta.lane,
                }))
            }
            (
                Action::Reject {
                    candidate_id: requested,
                },
                ActionEvent::CandidateRejected {
                    candidate_id: acknowledged,
                },
            ) if requested == acknowledged => {
                let Some(meta) = self.candidates.get(requested) else {
                    return Err(format!("rejected candidate {requested} has no public lane"));
                };
                if meta.life == CandidateLife::Rejected {
                    return Ok(None);
                }
                Ok(Some(CandidateMemoryEvent::Rejected {
                    candidate_id: meta.lane,
                }))
            }
            _ => Ok(None),
        }
    }

    fn apply_public_transition(
        &mut self,
        action: &Action,
        event: &CandidateMemoryEvent,
    ) -> Result<(), String> {
        match (action, event) {
            (
                Action::Propose { candidate },
                CandidateMemoryEvent::Proposed {
                    candidate_id,
                    parent_ids,
                },
            ) => {
                let lane = lane_for_id(&candidate.id)
                    .ok_or_else(|| "candidate ID is outside c0..c7".to_owned())?;
                if lane != *candidate_id || self.candidates.contains_key(&candidate.id) {
                    return Err("proposal lane conflicts with public candidate history".into());
                }
                let expected_parents = candidate
                    .parents
                    .iter()
                    .map(|id| self.candidates.get(id).map(|meta| meta.lane))
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| "proposal parent lane disappeared".to_owned())?;
                if &expected_parents != parent_ids {
                    return Err("proposal parent lanes do not match the acknowledged action".into());
                }
                self.candidates.insert(
                    candidate.id.clone(),
                    CandidateMeta {
                        lane,
                        life: CandidateLife::Live,
                    },
                );
            }
            (
                Action::Probe { candidate_id, .. },
                CandidateMemoryEvent::ProbeObserved { candidate_id: lane },
            ) => {
                if self.lane_for_public_id(candidate_id) != Some(*lane) {
                    return Err("probe owner lane does not match its public receipt".into());
                }
            }
            (
                Action::Reject { candidate_id },
                CandidateMemoryEvent::Rejected { candidate_id: lane },
            ) => {
                let Some(meta) = self.candidates.get_mut(candidate_id) else {
                    return Err("rejected candidate lane disappeared".into());
                };
                if meta.lane != *lane {
                    return Err("rejection lane does not match candidate ID".into());
                }
                meta.life = CandidateLife::Rejected;
            }
            _ => return Err("memory event is inconsistent with decoded action".into()),
        }
        Ok(())
    }

    fn lane_for_public_id(&self, candidate_id: &str) -> Option<usize> {
        self.candidates
            .get(candidate_id)
            .map(|candidate| candidate.lane)
    }

    fn live_lanes(&self) -> Vec<usize> {
        self.candidates
            .values()
            .filter(|candidate| candidate.life == CandidateLife::Live)
            .map(|candidate| candidate.lane)
            .collect()
    }
}

fn lane_for_id(candidate_id: &str) -> Option<usize> {
    candidate_id
        .strip_prefix('c')
        .and_then(|suffix| suffix.parse::<usize>().ok())
        .filter(|lane| *lane < CANDIDATE_LANES)
}

fn candidate_token_ids() -> Result<Vec<i64>, String> {
    (0..CANDIDATE_LANES)
        .map(|lane| {
            let action = Action::Propose {
                candidate: Candidate {
                    id: format!("c{lane}"),
                    policy: CandidatePolicy::Single {
                        operation: OperationId::A,
                    },
                    parents: Vec::new(),
                },
            };
            codec::encode_action(&action)?
                .get(1)
                .copied()
                .ok_or_else(|| "candidate codec omitted candidate ID token".to_owned())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use cra_general::cognitive_probe::{
        ProbeBudget, ProbeFeedback, PublicObservation, Split, make_episode,
    };

    fn observation() -> PublicObservation {
        make_episode(Split::Train, 42, 0, ProbeBudget::default())
            .unwrap()
            .observe()
            .clone()
    }

    fn outcome(event: ActionEvent, observation: PublicObservation, terminal: bool) -> StepOutcome {
        StepOutcome {
            event,
            observation,
            terminal,
        }
    }

    fn proposal(id: &str, operation: OperationId, parents: &[&str]) -> Action {
        Action::Propose {
            candidate: Candidate {
                id: id.to_owned(),
                policy: CandidatePolicy::Single { operation },
                parents: parents.iter().map(|parent| (*parent).to_owned()).collect(),
            },
        }
    }

    /// Simulate sampling a complete, decoded action one token at a time. The
    /// support set containing candidate IDs is supplied only at the precise
    /// prefix where a candidate ID is actually the next token.
    fn sample_action(ledger: &mut CandidateMemoryLedger, action: &Action) -> Vec<i64> {
        let tokens = codec::encode_action(action).unwrap();
        let mut prefix = ledger.transcript.clone();
        for &chosen in &tokens[..tokens.len() - 1] {
            let allowed = if ledger.candidate_token_ids.contains(&chosen) {
                ledger.candidate_token_ids.clone()
            } else {
                vec![chosen]
            };
            let plan = ledger.plan_prefix(&prefix, &allowed, 0).unwrap();
            assert_eq!(plan.token_count(), prefix.len());
            prefix.push(chosen);
        }
        ledger
            .plan_prefix(&prefix, &[codec::ACTION_END], 0)
            .unwrap();
        tokens
    }

    fn append_public_action(
        ledger: &mut CandidateMemoryLedger,
        action: &Action,
        event: ActionEvent,
        event_observation: PublicObservation,
        terminal: bool,
    ) -> CandidateMemoryPlan {
        let tokens = sample_action(ledger, action);
        let result = codec::encode_step_outcome(
            &outcome(event.clone(), event_observation.clone(), terminal),
            event_observation.probe_feedback.len(),
        )
        .unwrap();
        ledger
            .commit_transition(
                action,
                &outcome(event, event_observation, terminal),
                &tokens,
                &result,
                true,
                !terminal,
            )
            .unwrap()
    }

    #[test]
    fn candidate_id_score_uses_live_sampler_support_at_each_prefix() {
        let mut ledger =
            CandidateMemoryLedger::new(vec![codec::BOS, codec::ACTION_PROMPT]).unwrap();
        let candidate0 = ledger.candidate_token_ids[0];
        let first_plan = ledger
            .plan_prefix(&ledger.transcript.clone(), &[16], 0)
            .unwrap();
        assert_eq!(first_plan.token_count(), 2);
        assert!(!ledger.score_candidate_ids_by_token[1]);

        let mut after_kind = ledger.transcript.clone();
        after_kind.push(16);
        ledger.plan_prefix(&after_kind, &[candidate0], 0).unwrap();
        assert!(ledger.score_candidate_ids_by_token[2]);

        // A different actual support at the same prefix turns the lane score
        // off; the helper does not infer it from a later decoded action.
        ledger.plan_prefix(&after_kind, &[22], 0).unwrap();
        assert!(!ledger.score_candidate_ids_by_token[2]);
    }

    #[test]
    fn proposal_event_initializes_only_after_complete_encoded_result() {
        let initial = vec![codec::BOS, codec::ACTION_PROMPT];
        let mut ledger = CandidateMemoryLedger::new(initial.clone()).unwrap();
        let action = proposal("c0", OperationId::A, &[]);
        let tokens = sample_action(&mut ledger, &action);
        let step = outcome(
            ActionEvent::CandidateProposed {
                candidate_id: "c0".into(),
            },
            observation(),
            false,
        );
        let result = codec::encode_step_outcome(&step, 0).unwrap();
        let plan = ledger
            .commit_transition(&action, &step, &tokens, &result, true, true)
            .unwrap();
        let event_position = plan.token_count() - 2; // next ACTION_PROMPT follows RESULT_END
        assert_eq!(
            ledger.events_by_token[event_position],
            Some(CandidateMemoryEvent::Proposed {
                candidate_id: 0,
                parent_ids: vec![],
            })
        );
        assert!(
            ledger.read_lanes_by_token[..event_position]
                .iter()
                .all(Vec::is_empty)
        );
        assert_eq!(ledger.read_lanes_by_token.last().unwrap(), &[0]);
        assert_eq!(plan.processed_prefix_len(), 0);

        // A complete result block that was not actually appended cannot
        // initialize even when the simulator produced CandidateProposed.
        let mut aborted = CandidateMemoryLedger::new(initial).unwrap();
        let tokens = sample_action(&mut aborted, &action);
        let plan = aborted
            .commit_transition(&action, &step, &tokens, &result, false, false)
            .unwrap();
        assert!(plan.transcript_ids().ends_with(&tokens));
        assert!(!aborted.events_by_token.iter().any(Option::is_some));
        assert!(!aborted.candidates.contains_key("c0"));
    }

    #[test]
    fn parent_composition_uses_only_acknowledged_parent_lanes() {
        let mut ledger =
            CandidateMemoryLedger::new(vec![codec::BOS, codec::ACTION_PROMPT]).unwrap();
        append_public_action(
            &mut ledger,
            &proposal("c0", OperationId::A, &[]),
            ActionEvent::CandidateProposed {
                candidate_id: "c0".into(),
            },
            observation(),
            false,
        );
        append_public_action(
            &mut ledger,
            &proposal("c1", OperationId::B, &[]),
            ActionEvent::CandidateProposed {
                candidate_id: "c1".into(),
            },
            observation(),
            false,
        );
        let before = ledger.read_lanes_by_token.clone();

        let child = Action::Propose {
            candidate: Candidate {
                id: "c2".into(),
                policy: CandidatePolicy::ByScale {
                    threshold: 128,
                    below: OperationId::A,
                    at_or_above: OperationId::B,
                },
                parents: vec!["c0".into(), "c1".into()],
            },
        };
        let tokens = sample_action(&mut ledger, &child);
        let step = outcome(
            ActionEvent::CandidateProposed {
                candidate_id: "c2".into(),
            },
            observation(),
            false,
        );
        let result = codec::encode_step_outcome(&step, 0).unwrap();
        let plan = ledger
            .commit_transition(&child, &step, &tokens, &result, true, true)
            .unwrap();
        let event_position = plan.token_count() - 2;
        assert_eq!(
            ledger.events_by_token[event_position],
            Some(CandidateMemoryEvent::Proposed {
                candidate_id: 2,
                parent_ids: vec![0, 1],
            })
        );
        // Existing token lane snapshots stay as they were; only the next
        // prompt sees lane 2 after its acknowledgement.
        assert_eq!(&ledger.read_lanes_by_token[..before.len()], &before);
        assert_eq!(ledger.read_lanes_by_token.last().unwrap(), &[0, 1, 2]);
        assert_eq!(ledger.full_replay_plan().unwrap().processed_prefix_len(), 0);
        let incremental = ledger.incremental_plan(event_position + 1).unwrap();
        assert!(
            ledger.events_by_token[..=event_position]
                .iter()
                .any(Option::is_some)
        );
        assert_eq!(incremental.processed_prefix_len(), event_position + 1);
    }

    #[test]
    fn probe_event_is_candidate_bound_hidden_values_are_not_in_event_plan() {
        let mut ledger =
            CandidateMemoryLedger::new(vec![codec::BOS, codec::ACTION_PROMPT]).unwrap();
        append_public_action(
            &mut ledger,
            &proposal("c0", OperationId::A, &[]),
            ActionEvent::CandidateProposed {
                candidate_id: "c0".into(),
            },
            observation(),
            false,
        );

        let action = Action::Probe {
            candidate_id: "c0".into(),
            scale: 8,
        };
        let mut visible = observation();
        visible.probe_feedback.push(ProbeFeedback {
            candidate_id: "c0".into(),
            scale: 8,
            objective_cost: 1.25,
            work_cost: 2.5,
            residual_work: 0.75,
            cpu_wall_ns: None,
            cpu_task_wall_ns: None,
            cpu_kernel_wall_ns: None,
        });
        let step = outcome(
            ActionEvent::ProbeObserved {
                candidate_id: "c0".into(),
                scale: 8,
            },
            visible.clone(),
            false,
        );
        let tokens = sample_action(&mut ledger, &action);
        let result = codec::encode_step_outcome(&step, 0).unwrap();
        let visible_plan = ledger
            .commit_transition(&action, &step, &tokens, &result, true, true)
            .unwrap();
        let probe_position = visible_plan.token_count() - 2;
        assert_eq!(
            ledger.events_by_token[probe_position],
            Some(CandidateMemoryEvent::ProbeObserved { candidate_id: 0 })
        );

        // The helper places only the owner lane in the state transition. The
        // numeric values remain transcript tokens and do not enter the event.
        let event_json = serde_json::to_string(&ledger.events_by_token[probe_position]).unwrap();
        assert!(!event_json.contains("objective_cost"));
        assert!(!event_json.contains("residual_work"));

        let mut hidden_ledger =
            CandidateMemoryLedger::new(vec![codec::BOS, codec::ACTION_PROMPT]).unwrap();
        append_public_action(
            &mut hidden_ledger,
            &proposal("c0", OperationId::A, &[]),
            ActionEvent::CandidateProposed {
                candidate_id: "c0".into(),
            },
            observation(),
            false,
        );
        let mut hidden = visible;
        hidden.probe_feedback.clear();
        let hidden_step = outcome(
            ActionEvent::ProbeObserved {
                candidate_id: "c0".into(),
                scale: 8,
            },
            hidden,
            false,
        );
        let hidden_result = codec::encode_step_outcome(&hidden_step, 0).unwrap();
        assert!(hidden_result.len() < result.len());
        let hidden_tokens = sample_action(&mut hidden_ledger, &action);
        let hidden_plan = hidden_ledger
            .commit_transition(
                &action,
                &hidden_step,
                &hidden_tokens,
                &hidden_result,
                true,
                true,
            )
            .unwrap();
        let hidden_event_position = hidden_plan.token_count() - 2;
        assert_eq!(
            hidden_ledger.events_by_token[hidden_event_position],
            ledger.events_by_token[probe_position]
        );
    }

    #[test]
    fn invalid_mismatched_or_unappended_events_never_write_a_lane() {
        let mut ledger =
            CandidateMemoryLedger::new(vec![codec::BOS, codec::ACTION_PROMPT]).unwrap();
        let action = proposal("c0", OperationId::A, &[]);
        let tokens = sample_action(&mut ledger, &action);
        let wrong_ack = outcome(
            ActionEvent::CandidateProposed {
                candidate_id: "c1".into(),
            },
            observation(),
            false,
        );
        let result = codec::encode_step_outcome(&wrong_ack, 0).unwrap();
        let plan = ledger
            .commit_transition(&action, &wrong_ack, &tokens, &result, true, true)
            .unwrap();
        assert!(ledger.events_by_token.iter().all(Option::is_none));
        assert!(ledger.candidates.is_empty());
        assert!(ledger.read_lanes_by_token.last().unwrap().is_empty());
        assert_eq!(plan.token_count(), ledger.transcript.len());
    }

    #[test]
    fn unparsed_invalid_action_can_continue_without_writing_candidate_memory() {
        let mut ledger =
            CandidateMemoryLedger::new(vec![codec::BOS, codec::ACTION_PROMPT]).unwrap();
        // The first token has already been sampled and forwarded. The final
        // token completes a malformed action, which receives a public Invalid
        // event and may still be followed by another action prompt.
        let prefix = vec![codec::BOS, codec::ACTION_PROMPT, 16];
        ledger.plan_prefix(&prefix, &[17], 0).unwrap();
        let action_tokens = vec![16, 17];
        let invalid = outcome(
            ActionEvent::Invalid {
                code: cra_general::cognitive_probe::InvalidActionCode::Parse,
            },
            observation(),
            false,
        );
        let result = codec::encode_step_outcome(&invalid, 0).unwrap();
        let plan = ledger
            .commit_unparsed_transition(&invalid, &action_tokens, &result, true, true)
            .unwrap();

        assert_eq!(plan.transcript_ids(), ledger.transcript());
        assert_eq!(ledger.transcript.last(), Some(&codec::ACTION_PROMPT));
        assert!(ledger.events_by_token.iter().all(Option::is_none));
        assert!(ledger.candidates.is_empty());
        assert!(ledger.read_lanes_by_token.last().unwrap().is_empty());
    }

    #[test]
    fn failed_commit_does_not_partially_mutate_pending_plan() {
        let mut ledger =
            CandidateMemoryLedger::new(vec![codec::BOS, codec::ACTION_PROMPT]).unwrap();
        // c7 is syntactically present in the sampled proposal but was never
        // publicly acknowledged, so building the event must fail after the
        // final action-token row would otherwise have been appended.
        let action = proposal("c0", OperationId::A, &["c7"]);
        let tokens = sample_action(&mut ledger, &action);
        let before = ledger.clone();
        let step = outcome(
            ActionEvent::CandidateProposed {
                candidate_id: "c0".into(),
            },
            observation(),
            false,
        );
        let result = codec::encode_step_outcome(&step, 0).unwrap();
        assert!(
            ledger
                .commit_transition(&action, &step, &tokens, &result, true, false)
                .is_err()
        );
        assert_eq!(ledger.transcript, before.transcript);
        assert_eq!(ledger.read_lanes_by_token, before.read_lanes_by_token);
        assert_eq!(
            ledger.score_candidate_ids_by_token,
            before.score_candidate_ids_by_token
        );
        assert_eq!(ledger.events_by_token, before.events_by_token);
        assert_eq!(ledger.candidates, before.candidates);
        assert_eq!(ledger.pending_prefix, before.pending_prefix);
    }

    #[test]
    fn rejected_candidate_is_cleared_only_after_rejection_event_token() {
        let mut ledger =
            CandidateMemoryLedger::new(vec![codec::BOS, codec::ACTION_PROMPT]).unwrap();
        append_public_action(
            &mut ledger,
            &proposal("c0", OperationId::A, &[]),
            ActionEvent::CandidateProposed {
                candidate_id: "c0".into(),
            },
            observation(),
            false,
        );
        let reject = Action::Reject {
            candidate_id: "c0".into(),
        };
        let tokens = sample_action(&mut ledger, &reject);
        let step = outcome(
            ActionEvent::CandidateRejected {
                candidate_id: "c0".into(),
            },
            observation(),
            false,
        );
        let result = codec::encode_step_outcome(&step, 0).unwrap();
        let plan = ledger
            .commit_transition(&reject, &step, &tokens, &result, true, true)
            .unwrap();
        let event_position = plan.token_count() - 2;
        assert_eq!(
            ledger.events_by_token[event_position],
            Some(CandidateMemoryEvent::Rejected { candidate_id: 0 })
        );
        assert!(ledger.read_lanes_by_token.last().unwrap().is_empty());
        assert_eq!(ledger.candidates["c0"].life, CandidateLife::Rejected);
    }
}
