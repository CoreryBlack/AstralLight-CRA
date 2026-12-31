//! Paired receipt binding fit for the existing general CRA policy.
//!
//! This diagnostic conditions on the same real four-action probe prefix in
//! each world and supervises exactly one Accept candidate-ID token. A second
//! input view freezes only the model-visible cumulative interaction-cost
//! field; it is scored read-only and is never counted as a natural trajectory.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use cra_general::cognitive_probe::{
    Action, Candidate, CandidatePolicy, PublicObservation, Split, StepOutcome,
};
use cra_general::conditional_env::ConditionalWorld;
use cra_general::policy_gradient::{
    masked_log_probability, masked_probabilities, policy_fingerprint,
};
use cra_general::tensor::Tensor;
use cra_general::train::{MaskedSupervisedEpisode, MaskedSupervisedTarget, TrainConfig, Trainer};
use serde_json::{Value, json};

use super::*;

#[path = "binding_isolation.rs"]
mod binding_isolation;

#[path = "binding_jacobian.rs"]
mod binding_jacobian;

pub(super) fn run_binding_isolation_entry() -> Result<(), String> {
    binding_isolation::run()
}

pub(super) fn run_binding_jacobian_entry() -> Result<(), String> {
    binding_jacobian::run()
}

const LR: f64 = 0.001;
const MAX_UPDATES: usize = 64;
const EVAL_EVERY: usize = 8;
const MIN_CORRECT_PROBABILITY: f64 = 0.90;
const MIN_DIRECTION_GAP: f64 = 0.80;
const MAX_LOCAL_CE: f64 = 0.11;

#[derive(Clone)]
struct BindingCase {
    world: ConditionalWorld,
    cost_view: &'static str,
    token_ids: Vec<i64>,
    target: MaskedSupervisedTarget,
    candidate_memory: cra_general::lm::CandidateMemoryPlan,
    receipt_choice: String,
    c0_work_token: i64,
    c1_work_token: i64,
    actual_interaction_cost: f64,
    model_interaction_cost: f64,
    receipt_rows: Vec<Value>,
}

struct GradientProbe {
    probability_c0: f64,
    probability_c1: f64,
    correct_probability: f64,
    local_cross_entropy: f64,
    weighted_margin_gradient: f64,
    params: BTreeMap<String, Vec<f64>>,
}

fn output_dir() -> Result<PathBuf, String> {
    let mut args = std::env::args().skip(1);
    let mut output = None;
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--binding-diagnostic" | "--binding-aux-diagnostic" => {}
            "--binding-output" => {
                let value = args.next().ok_or("--binding-output requires a path")?;
                output = Some(PathBuf::from(value));
            }
            other => return Err(format!("unknown binding diagnostic argument {other}")),
        }
    }
    Ok(output.unwrap_or_else(|| {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/evidence/paired_binding_diagnostic_2026-12-06/pair-fit-step48-v1")
    }))
}

fn freeze_model_cost(outcome: &StepOutcome) -> StepOutcome {
    let mut public = outcome.clone();
    let budget = &mut public.observation.budget;
    budget.accumulated_interaction_cost = f64::from(budget.actions_used) * budget.action_cost
        + f64::from(budget.probes_used) * budget.probe_cost;
    public
}

fn freeze_public_cost(observation: &PublicObservation) -> PublicObservation {
    let mut public = observation.clone();
    let budget = &mut public.budget;
    budget.accumulated_interaction_cost = f64::from(budget.actions_used) * budget.action_cost
        + f64::from(budget.probes_used) * budget.probe_cost;
    public
}

fn override_model_receipt_values(
    observation: &mut PublicObservation,
    receipt_override: Option<&ReceiptNumericOverride>,
) -> Result<Option<Value>, String> {
    let Some(override_value) = receipt_override else {
        return Ok(None);
    };
    let Some(receipt) = observation
        .probe_feedback
        .iter_mut()
        .find(|receipt| receipt.candidate_id == override_value.owner_id)
    else {
        return Ok(None);
    };
    if receipt.candidate_id != override_value.replacement.candidate_id
        || receipt.scale != override_value.replacement.scale
    {
        return Err("single-receipt override source must preserve candidate ID and scale".into());
    }
    let original = (
        receipt.objective_cost,
        receipt.work_cost,
        receipt.residual_work,
    );
    receipt.objective_cost = override_value.replacement.objective_cost;
    receipt.work_cost = override_value.replacement.work_cost;
    receipt.residual_work = override_value.replacement.residual_work;
    Ok(Some(json!({
        "applied_to_model_observation":true,
        "owner_id_preserved":receipt.candidate_id,
        "scale_preserved":receipt.scale,
        "source_world_out_of_band":override_value.source_world,
        "replacement_source_candidate_id":override_value.replacement.candidate_id,
        "original_model_values":{"objective_cost":original.0,"work_cost":original.1,"residual_work":original.2},
        "replacement_model_values":{"objective_cost":receipt.objective_cost,"work_cost":receipt.work_cost,"residual_work":receipt.residual_work},
    })))
}

#[derive(Clone)]
struct ReceiptNumericOverride {
    owner_id: String,
    replacement: cra_general::cognitive_probe::ProbeFeedback,
    source_world: ConditionalWorld,
}

fn build_frozen_cost_prefix(
    world: ConditionalWorld,
    config: Config,
) -> Result<PrefixFixture, String> {
    build_frozen_cost_prefix_with_override(world, config, None)
}

fn build_frozen_cost_prefix_with_override(
    world: ConditionalWorld,
    mut config: Config,
    receipt_override: Option<&ReceiptNumericOverride>,
) -> Result<PrefixFixture, String> {
    config.feedback_visible = true;
    let scenario_seed = config.seed ^ 0x4645_4544_4241_434b;
    let world_index = match world {
        ConditionalWorld::Forward => PAIR_INDEX * 2,
        ConditionalWorld::Reversed => PAIR_INDEX * 2 + 1,
    };
    let mut episode = episode_for_task(
        TaskMode::ConditionalComplement,
        Split::Dev,
        scenario_seed,
        config.seed,
        world_index,
        probe_budget(),
    )?;
    let initial_model_input = [
        vec![codec::BOS],
        codec::encode_observation(episode.observe())?,
        vec![codec::ACTION_PROMPT],
    ]
    .concat();
    let mut transcript = initial_model_input.clone();
    let mut pre_first_receipt_input = Vec::new();
    let mut history = legal_mask::PublicHistory::default();
    let mut ledger = Some(candidate_memory_plan::CandidateMemoryLedger::new(
        transcript.clone(),
    )?);
    let mut script_trace = Vec::new();
    let mut feedback_count = 0usize;
    let mut last_outcome = None;
    let mut receipt_override_applied = false;
    let mut previous_model_observation: Option<PublicObservation> = None;
    let domain = episode.observe().legal_operations.scale_domain;
    let script = [
        Action::Propose {
            candidate: Candidate {
                id: "c0".into(),
                policy: CandidatePolicy::Single {
                    operation: OperationId::A,
                },
                parents: Vec::new(),
            },
        },
        Action::Propose {
            candidate: Candidate {
                id: "c1".into(),
                policy: CandidatePolicy::Single {
                    operation: OperationId::B,
                },
                parents: Vec::new(),
            },
        },
        Action::Probe {
            candidate_id: "c0".into(),
            scale: domain.max,
        },
        Action::Probe {
            candidate_id: "c1".into(),
            scale: domain.max,
        },
    ];
    let script_started = Instant::now();
    for (index, action) in script.iter().enumerate() {
        if index == 2 {
            pre_first_receipt_input = transcript.clone();
        }
        let model_input_token_ids = transcript.clone();
        let mut model_observation_for_action = freeze_public_cost(episode.observe());
        override_model_receipt_values(&mut model_observation_for_action, receipt_override)?;
        if previous_model_observation
            .as_ref()
            .is_some_and(|previous| previous != &model_observation_for_action)
        {
            return Err(format!(
                "frozen model observation before action {index} diverged from the prior RESULT transcript"
            ));
        }
        let action_tokens = codec::encode_action(action)?;
        if codec::decode_action(&action_tokens)? != *action {
            return Err(format!(
                "frozen prefix action {index} failed codec round-trip"
            ));
        }
        let target_action_start = transcript.len();
        let mut prefix_action = Vec::new();
        for token in &action_tokens {
            let decision = match config.mask {
                MaskMode::Syntax => {
                    let allowed_token_ids = codec::allowed_next_tokens(&prefix_action)?;
                    let count = allowed_token_ids.len();
                    legal_mask::AllowedDecision {
                        allowed_token_ids,
                        syntax_allowed_count: count,
                        allowed_count: count,
                        pruned_token_count: 0,
                        forced: count == 1,
                        forced_by_syntax: count == 1,
                        forced_by_state_mask: false,
                    }
                }
                MaskMode::PublicState => legal_mask::allowed_next_tokens(
                    &prefix_action,
                    &model_observation_for_action,
                    &history,
                )?,
                MaskMode::PublicParameters => legal_mask::allowed_next_tokens_with_parameters(
                    &prefix_action,
                    &model_observation_for_action,
                    &history,
                )?,
            };
            if !decision.allowed_token_ids.contains(token) {
                return Err(format!(
                    "frozen prefix demo token {token} is outside public mask {:?}",
                    decision.allowed_token_ids
                ));
            }
            let input_prefix = [transcript.as_slice(), prefix_action.as_slice()].concat();
            if let Some(memory) = ledger.as_mut() {
                memory.plan_prefix(&input_prefix, &decision.allowed_token_ids, 0)?;
            }
            prefix_action.push(*token);
        }
        transcript.extend_from_slice(&action_tokens);
        let environment_started = Instant::now();
        let outcome = episode.step(action.clone());
        let environment_seconds = environment_started.elapsed().as_secs_f64();
        history.acknowledge(action, &outcome);
        let mut model_outcome = freeze_model_cost(&outcome);
        let receipt_override_audit =
            override_model_receipt_values(&mut model_outcome.observation, receipt_override)?
                .unwrap_or(Value::Null);
        receipt_override_applied |= receipt_override_audit != Value::Null;
        let prior_feedback_count = feedback_count;
        let result_tokens = codec::encode_step_outcome(&model_outcome, prior_feedback_count)?;
        let result_start = transcript.len();
        let needed = transcript
            .len()
            .saturating_add(result_tokens.len())
            .saturating_add(usize::from(!episode.is_terminal()));
        if needed > config.context {
            return Err(format!(
                "frozen prefix needs {needed} tokens, exceeding context {}",
                config.context
            ));
        }
        let next_action_prompt = !episode.is_terminal();
        if let Some(memory) = ledger.as_mut() {
            memory.commit_transition(
                action,
                &outcome,
                &action_tokens,
                &result_tokens,
                true,
                next_action_prompt,
            )?;
        }
        transcript.extend_from_slice(&result_tokens);
        feedback_count = outcome.observation.probe_feedback.len();
        if next_action_prompt {
            transcript.push(codec::ACTION_PROMPT);
        }
        script_trace.push(json!({
            "model_input_token_ids":model_input_token_ids,
            "action":action,
            "action_token_start":target_action_start,
            "action_token_ids":action_tokens,
            "event":outcome.event.clone(),
            "result_start":result_start,
            "result_token_ids":result_tokens,
            "public_observation":model_outcome.observation,
            "model_observation_for_next_mask":model_outcome.observation,
            "actual_episode_observation":outcome.observation,
            "actual_episode_observation_cost":outcome.observation.budget.accumulated_interaction_cost,
            "model_visible_nominal_cost":model_outcome.observation.budget.accumulated_interaction_cost,
            "receipt_override":receipt_override_audit,
            "environment_step_seconds":environment_seconds,
            "terminal":outcome.terminal,
        }));
        previous_model_observation = Some(model_outcome.observation.clone());
        last_outcome = Some(model_outcome);
    }
    let script_wall_seconds = script_started.elapsed().as_secs_f64();
    if episode.is_terminal() || episode.observe().probe_feedback.len() != 2 {
        return Err("frozen prefix did not produce two live receipts".into());
    }
    if receipt_override.is_some() && !receipt_override_applied {
        return Err("requested receipt override did not match an observed owner event".into());
    }
    let receipts = episode.observe().probe_feedback.clone();
    let script_environment_seconds = script_trace
        .iter()
        .filter_map(|row| row["environment_step_seconds"].as_f64())
        .sum::<f64>();
    let script_probe_seconds = script_trace[2..]
        .iter()
        .filter_map(|row| row["environment_step_seconds"].as_f64())
        .sum::<f64>();
    let ledger = ledger.ok_or("frozen prefix candidate-memory ledger missing")?;
    if ledger.transcript() != transcript {
        return Err("frozen candidate-memory transcript diverged".into());
    }
    Ok(PrefixFixture {
        episode,
        transcript,
        initial_model_input,
        pre_first_receipt_input,
        history,
        ledger,
        last_outcome: last_outcome.ok_or("frozen script produced no outcome")?,
        feedback_count,
        script_trace,
        receipts,
        script_wall_seconds,
        script_environment_seconds,
        script_probe_seconds,
    })
}

fn make_case(
    mut prefix: PrefixFixture,
    world: ConditionalWorld,
    cost_view: &'static str,
) -> Result<BindingCase, String> {
    let choice = receipt_choice(prefix.episode.observe())?;
    if !choice.within_world_distinguishable {
        return Err("paired receipts collapse to the same public work-cost token".into());
    }
    let c0_action = codec::encode_action(&Action::Accept {
        candidate_id: "c0".into(),
    })?;
    let c1_action = codec::encode_action(&Action::Accept {
        candidate_id: "c1".into(),
    })?;
    let c0_token = *c0_action.get(1).ok_or("Accept codec has no c0 token")?;
    let c1_token = *c1_action.get(1).ok_or("Accept codec has no c1 token")?;
    let accept_root = *c0_action.first().ok_or("Accept codec has no root token")?;
    if c1_action.first() != Some(&accept_root) {
        return Err("Accept choices do not share a root token".into());
    }
    let model_outcome = if cost_view == "frozen_nominal_interaction_cost" {
        freeze_model_cost(&prefix.last_outcome)
    } else {
        observation_for_model(&prefix.last_outcome, true)
    };
    let conditioned_action_prefix = vec![accept_root];
    let decision = legal_mask::allowed_next_tokens_with_parameters(
        &conditioned_action_prefix,
        &model_outcome.observation,
        &prefix.history,
    )?;
    if decision.allowed_token_ids.len() != 2
        || !decision.allowed_token_ids.contains(&c0_token)
        || !decision.allowed_token_ids.contains(&c1_token)
        || decision.forced
    {
        return Err(format!(
            "Accept must allow exactly c0/c1, unforced: {decision:?}"
        ));
    }
    let target_token_id = match choice.candidate_id.as_str() {
        "c0" => c0_token,
        "c1" => c1_token,
        _ => return Err("receipt label is neither c0 nor c1".into()),
    };
    let accept_context = [
        prefix.transcript.as_slice(),
        conditioned_action_prefix.as_slice(),
    ]
    .concat();
    let target_position = accept_context.len();
    let mut ledger = std::mem::replace(
        &mut prefix.ledger,
        candidate_memory_plan::CandidateMemoryLedger::new(prefix.initial_model_input.clone())?,
    );
    ledger.full_replay_plan()?;
    ledger.plan_prefix(&accept_context, &decision.allowed_token_ids, 0)?;
    let token_ids = [
        accept_context.as_slice(),
        std::slice::from_ref(&target_token_id),
    ]
    .concat();
    let candidate_memory = ledger.plan_prefix(&token_ids, &[], 0)?;
    if candidate_memory.transcript_ids() != token_ids {
        return Err("short training plan is not bound to its candidate-ID context".into());
    }
    let target = MaskedSupervisedTarget {
        token_position: target_position,
        allowed_token_ids: decision.allowed_token_ids.clone(),
        target_token_id,
    };
    let receipt_rows = prefix
        .receipts
        .iter()
        .map(|receipt| {
            json!({
                "candidate_id":receipt.candidate_id,
                "scale":receipt.scale,
                "work_cost":receipt.work_cost,
                "work_cost_token":codec::metric_token(receipt.work_cost),
            })
        })
        .collect::<Vec<_>>();
    let actual_interaction_cost = prefix.episode.observe().budget.accumulated_interaction_cost;
    let model_interaction_cost = model_outcome
        .observation
        .budget
        .accumulated_interaction_cost;
    Ok(BindingCase {
        world,
        cost_view,
        token_ids,
        target,
        candidate_memory,
        receipt_choice: choice.candidate_id,
        c0_work_token: choice.c0_work_token,
        c1_work_token: choice.c1_work_token,
        actual_interaction_cost,
        model_interaction_cost,
        receipt_rows,
    })
}

fn training_episode(case: &BindingCase) -> MaskedSupervisedEpisode {
    MaskedSupervisedEpisode {
        token_ids: case.token_ids.clone(),
        targets: vec![case.target.clone()],
        candidate_memory: Some(case.candidate_memory.clone()),
        feedback_seen: None,
    }
}

fn candidate_memory_path_audit(
    forward: &cra_general::lm::LmForward,
    model: &GeneralCraLm,
    token_ids: &[i64],
    candidate_target_position: usize,
    logits_row: usize,
) -> Result<Value, String> {
    let bank = forward
        .value("candidate_memory.final")
        .ok_or("forward omitted candidate_memory.final")?;
    let bank_shape = bank.shape();
    if bank_shape.len() != 4 || bank_shape[0] != 1 {
        return Err(format!(
            "unexpected candidate memory bank shape: {bank_shape:?}"
        ));
    }
    let candidate_count = bank_shape[1];
    let slots = bank_shape[2];
    let width = bank_shape[3];
    if candidate_count < 2 || slots != model.config().slots || width != model.config().width {
        return Err(format!(
            "candidate memory shape does not match model: {bank_shape:?}"
        ));
    }
    let slot_vector = |lane: usize| -> Result<Vec<Vec<f64>>, String> {
        let start = lane * slots * width;
        let end = start + slots * width;
        let values = bank
            .data()
            .get(start..end)
            .ok_or_else(|| format!("candidate lane {lane} is missing from final bank"))?;
        Ok(values.chunks(width).map(<[f64]>::to_vec).collect())
    };
    let scores = forward
        .value("candidate_memory.candidate_scores")
        .ok_or("forward omitted candidate_memory.candidate_scores")?;
    let scores_shape = scores.shape();
    if scores_shape.len() != 2
        || scores_shape[0] != token_ids.len()
        || scores_shape[1] != candidate_count
    {
        return Err(format!(
            "unexpected candidate score shape: {scores_shape:?}"
        ));
    }
    let score_start = logits_row * candidate_count;
    let score_row = scores
        .data()
        .get(score_start..score_start + candidate_count)
        .ok_or("candidate memory score row is missing")?;
    let vocab = model.config().vocab_size;
    let logits = forward.logits().data();
    let logit_start = logits_row * vocab;
    let c0_logit = *logits
        .get(logit_start + 28)
        .ok_or("missing final c0 ID logit")?;
    let c1_logit = *logits
        .get(logit_start + 29)
        .ok_or("missing final c1 ID logit")?;
    let conditioned = forward
        .value("candidate_memory.conditioned_hidden")
        .ok_or("forward omitted candidate_memory.conditioned_hidden")?;
    if conditioned.shape().len() != 2 || conditioned.shape()[0] != token_ids.len() {
        return Err(format!(
            "unexpected candidate scoring query shape: {:?}",
            conditioned.shape()
        ));
    }
    let query_start = logits_row * width;
    let candidate_scoring_query = conditioned
        .data()
        .get(query_start..query_start + width)
        .ok_or("candidate scoring query row is missing")?;
    Ok(json!({
        "provenance":"The public candidate-memory ledger maps ProbeObserved candidate_id cN to lane n; these vectors are diagnostics, not proof of learned evidence use.",
        "sequence_shape":bank_shape,
        "lane_count":candidate_count,
        "slot_count":slots,
        "width":width,
        "readout_positions":{"accept_root_token_position":logits_row,"candidate_id_target_position_next":candidate_target_position,"candidate_score_position":logits_row,"final_id_logits_position":logits_row},
        "candidate_memory_final":{"c0":{"lane":0,"slot_vectors":slot_vector(0)?},"c1":{"lane":1,"slot_vectors":slot_vector(1)?}},
        "candidate_memory_candidate_scores":{"shape":scores_shape,"shape_convention":"[token_count, candidate_count] (flattened batch by token rows)","at_accept_candidate_id_decision":{"c0_lane0":score_row[0],"c1_lane1":score_row[1]}},
        "candidate_scoring_query_at_accept":candidate_scoring_query,
        "final_candidate_id_logits":{"shape":forward.logits().shape(),"position":logits_row,"c0_token_id":28,"c0":c0_logit,"c1_token_id":29,"c1":c1_logit},
    }))
}

fn score_case(
    model: &GeneralCraLm,
    case: &BindingCase,
    include_memory_path: bool,
) -> Result<(f64, f64, f64, [f64; 2], Option<Value>), String> {
    let batch = TokenBatch::from_i64(vec![1, case.token_ids.len()], case.token_ids.clone(), None)
        .map_err(|error| error.to_string())?;
    let forward = model
        .forward_low_memory_with_candidate_memory(
            &batch,
            std::slice::from_ref(&case.candidate_memory),
            None,
        )
        .map_err(|error| error.to_string())?;
    let row_index = case
        .target
        .token_position
        .checked_sub(1)
        .ok_or("candidate ID target has no preceding logits row")?;
    let vocab = model.config().vocab_size;
    let start = row_index * vocab;
    let row = forward
        .logits()
        .data()
        .get(start..start + vocab)
        .ok_or("candidate decision logits row is missing")?;
    let distribution = masked_probabilities(row, &case.target.allowed_token_ids, 1.0)
        .map_err(|error| error.to_string())?;
    let probability = |token: i64| -> Result<f64, String> {
        let index = case
            .target
            .allowed_token_ids
            .iter()
            .position(|allowed| *allowed == token)
            .ok_or_else(|| format!("candidate token {token} is not legal"))?;
        Ok(distribution[index])
    };
    let c0 = probability(28)?;
    let c1 = probability(29)?;
    let logp = masked_log_probability(
        row,
        &case.target.allowed_token_ids,
        case.target.target_token_id,
        1.0,
    )
    .map_err(|error| error.to_string())?;
    // This fixed diagnostic assigns c0/c1 to the first two lane IDs.
    // Keep the normalization on the same two legal IDs as the token loss.
    let count = case.candidate_memory.candidate_count();
    let scores = forward
        .value("candidate_memory.candidate_scores")
        .ok_or("candidate decision scores are missing")?;
    let score_row = scores
        .data()
        .get(row_index * count..(row_index + 1) * count)
        .ok_or("candidate decision score row is missing")?;
    if count < 2 || case.target.allowed_token_ids != [28, 29] {
        return Err("diagnostic requires c0/c1 as the two legal first lanes".into());
    }
    let native = [score_row[0], score_row[1]];
    let path = if include_memory_path {
        Some(candidate_memory_path_audit(
            &forward,
            model,
            &case.token_ids,
            case.target.token_position,
            row_index,
        )?)
    } else {
        None
    };
    Ok((c0, c1, logp, native, path))
}

fn evaluate_pair_with_path(
    model: &GeneralCraLm,
    pair: &[BindingCase; 2],
    include_memory_path: bool,
) -> Result<Value, String> {
    if pair[0].receipt_choice == pair[1].receipt_choice {
        return Err("paired training labels must be opposite".into());
    }
    let mut rows = Vec::with_capacity(2);
    let mut path_rows = Vec::with_capacity(2);
    let mut p1 = [0.0; 2];
    let mut correct_logs = [0.0; 2];
    let mut native_correct_logs = [0.0; 2];
    for (index, case) in pair.iter().enumerate() {
        let (p0, p_candidate1, logp_correct, native_scores, memory_path) =
            score_case(model, case, include_memory_path)?;
        let native_probabilities = masked_probabilities(&native_scores, &[0, 1], 1.0)
            .map_err(|error| error.to_string())?;
        let native_target = if case.target.target_token_id == 28 {
            0
        } else {
            1
        };
        let native_logp = masked_log_probability(&native_scores, &[0, 1], native_target, 1.0)
            .map_err(|error| error.to_string())?;
        native_correct_logs[index] = native_logp;
        p1[index] = p_candidate1;
        correct_logs[index] = logp_correct;
        let correct_probability = if case.target.target_token_id == 28 {
            p0
        } else {
            p_candidate1
        };
        rows.push(json!({
            "world_out_of_band":case.world,
            "cost_view":case.cost_view,
            "receipt_preferred_candidate_out_of_band":case.receipt_choice,
            "candidate_probabilities":{"c0":p0,"c1":p_candidate1},
            "correct_candidate_probability":correct_probability,
            "native_candidate_scores":{"c0":native_scores[0],"c1":native_scores[1]},
            "native_candidate_score_probabilities":{"c0":native_probabilities[0],"c1":native_probabilities[1]},
            "native_candidate_score_correct_ce":-native_logp,
            "target_token_position_zero_based":case.target.token_position,
            "logits_row_position":case.target.token_position-1,
        }));
        if let Some(memory_path) = memory_path {
            path_rows.push(json!({"world_out_of_band":case.world,"cost_view":case.cost_view,"candidate_memory_path":memory_path}));
        }
    }
    let p_forward_correct = if pair[0].receipt_choice == "c1" {
        p1[0]
    } else {
        1.0 - p1[0]
    };
    let p_reverse_correct = if pair[1].receipt_choice == "c1" {
        p1[1]
    } else {
        1.0 - p1[1]
    };
    let local_ce = -(correct_logs[0] + correct_logs[1]) * 0.5;
    let direction_gap = p1[0] - p1[1];
    let passed = p_forward_correct >= MIN_CORRECT_PROBABILITY
        && p_reverse_correct >= MIN_CORRECT_PROBABILITY
        && direction_gap >= MIN_DIRECTION_GAP
        && local_ce <= MAX_LOCAL_CE;
    Ok(json!({
        "worlds":rows,
        "p_c1_forward_minus_p_c1_reversed":direction_gap,
        "two_world_equal_weight_local_ce":local_ce,
        "two_world_equal_weight_native_score_ce":-(native_correct_logs[0]+native_correct_logs[1])*0.5,
        "both_worlds_correct_probability_at_least_0_90":p_forward_correct>=MIN_CORRECT_PROBABILITY&&p_reverse_correct>=MIN_CORRECT_PROBABILITY,
        "directional_fit_passed":passed,
        "thresholds":{"minimum_correct_probability":MIN_CORRECT_PROBABILITY,"minimum_direction_gap":MIN_DIRECTION_GAP,"maximum_local_cross_entropy":MAX_LOCAL_CE},
        "candidate_memory_path_audit":include_memory_path.then_some(path_rows),
    }))
}

fn evaluate_pair(model: &GeneralCraLm, pair: &[BindingCase; 2]) -> Result<Value, String> {
    evaluate_pair_with_path(model, pair, false)
}

fn parameter_group(name: &str) -> &'static str {
    if name.starts_with("token_embedding.") {
        "token_embedding"
    } else if name.starts_with("position_embedding.") {
        "position_embedding"
    } else if name.starts_with("lm_head.") {
        "lm_head"
    } else if name.contains("write_gate") {
        "core.write_gate"
    } else if name.contains("write_delta") {
        "core.write_delta"
    } else if name.contains("read_gate") {
        "core.read_gate"
    } else if name.contains("output.weight") {
        "core.output"
    } else if name.contains("pair_") {
        "core.pair"
    } else if name.starts_with("core.") {
        "core.other"
    } else {
        "other"
    }
}

fn vector_norm(values: &[f64]) -> f64 {
    values.iter().map(|value| value * value).sum::<f64>().sqrt()
}

fn gradient_probe(
    model: &GeneralCraLm,
    case: &BindingCase,
    episode_weight: f64,
) -> Result<GradientProbe, String> {
    let batch = TokenBatch::from_i64(vec![1, case.token_ids.len()], case.token_ids.clone(), None)
        .map_err(|error| error.to_string())?;
    let forward = model
        .forward_low_memory_with_candidate_memory(
            &batch,
            std::slice::from_ref(&case.candidate_memory),
            None,
        )
        .map_err(|error| error.to_string())?;
    let vocab = model.config().vocab_size;
    let logits = forward.logits().data();
    let row_index = case.target.token_position - 1;
    let row_start = row_index * vocab;
    let row = &logits[row_start..row_start + vocab];
    let probabilities = masked_probabilities(row, &case.target.allowed_token_ids, 1.0)
        .map_err(|error| error.to_string())?;
    let mut cotangent = vec![0.0; logits.len()];
    for (&token, probability) in case.target.allowed_token_ids.iter().zip(&probabilities) {
        cotangent[row_start + token as usize] =
            episode_weight * (probability - f64::from(token == case.target.target_token_id));
    }
    let p0 = probabilities[case
        .target
        .allowed_token_ids
        .iter()
        .position(|id| *id == 28)
        .ok_or("missing c0 support")?];
    let p1 = probabilities[case
        .target
        .allowed_token_ids
        .iter()
        .position(|id| *id == 29)
        .ok_or("missing c1 support")?];
    let logp = masked_log_probability(
        row,
        &case.target.allowed_token_ids,
        case.target.target_token_id,
        1.0,
    )
    .map_err(|error| error.to_string())?;
    let logits_shape = forward.logits().shape().to_vec();
    let cotangent = Tensor::from_vec(logits_shape, cotangent).map_err(|error| error.to_string())?;
    let gradients = forward
        .backward(&cotangent)
        .map_err(|error| error.to_string())?;
    let params = gradients.params().clone();
    let correct_probability = if case.target.target_token_id == 28 {
        p0
    } else {
        p1
    };
    let target_is_c1 = f64::from(case.target.target_token_id == 29);
    Ok(GradientProbe {
        probability_c0: p0,
        probability_c1: p1,
        correct_probability,
        local_cross_entropy: -logp,
        weighted_margin_gradient: episode_weight * (p1 - target_is_c1),
        params,
    })
}

fn grouped_gradient_vectors(params: &BTreeMap<String, Vec<f64>>) -> BTreeMap<String, Vec<f64>> {
    let mut groups = BTreeMap::<String, Vec<f64>>::new();
    for (name, values) in params {
        groups
            .entry(parameter_group(name).into())
            .or_default()
            .extend(values.iter().copied());
    }
    groups
}

fn gradient_pair_audit(model: &GeneralCraLm, pair: &[BindingCase; 2]) -> Result<Value, String> {
    let probes = [
        gradient_probe(model, &pair[0], 0.5)?,
        gradient_probe(model, &pair[1], 0.5)?,
    ];
    let group_vectors = [
        grouped_gradient_vectors(&probes[0].params),
        grouped_gradient_vectors(&probes[1].params),
    ];
    let mut group_names = BTreeMap::new();
    for (index, probe) in probes.iter().enumerate() {
        for (name, values) in &probe.params {
            group_names
                .entry(parameter_group(name).to_owned())
                .or_insert_with(BTreeMap::<String, [f64; 2]>::new)
                .entry(name.clone())
                .or_insert([0.0, 0.0])[index] = vector_norm(values);
        }
    }
    let mut groups = Vec::new();
    for (name, fwd) in &group_vectors[0] {
        let rev = group_vectors[1]
            .get(name)
            .ok_or("gradient groups diverged")?;
        let dot = fwd.iter().zip(rev).map(|(a, b)| a * b).sum::<f64>();
        let norm_fwd = vector_norm(fwd);
        let norm_rev = vector_norm(rev);
        let cosine = if norm_fwd == 0.0 || norm_rev == 0.0 {
            0.0
        } else {
            dot / (norm_fwd * norm_rev)
        };
        let names = group_names.get(name).cloned().unwrap_or_default();
        groups.push(json!({
            "group":name,
            "forward_weighted_gradient_l2":norm_fwd,
            "reversed_weighted_gradient_l2":norm_rev,
            "signed_cosine":cosine,
            "parameter_l2_by_world":names.into_iter().map(|(parameter,norms)|json!({"parameter":parameter,"forward_l2":norms[0],"reversed_l2":norms[1]})).collect::<Vec<_>>(),
        }));
    }
    let mut combined = BTreeMap::<String, Vec<f64>>::new();
    for (name, values) in &probes[0].params {
        let other = probes[1]
            .params
            .get(name)
            .ok_or("parameter gradient maps differ")?;
        combined.insert(
            name.clone(),
            values.iter().zip(other).map(|(a, b)| a + b).collect(),
        );
    }
    let combined_norm = combined
        .values()
        .map(|values| vector_norm(values).powi(2))
        .sum::<f64>()
        .sqrt();
    let per_world_norms = [
        probes[0]
            .params
            .values()
            .map(|values| vector_norm(values).powi(2))
            .sum::<f64>()
            .sqrt(),
        probes[1]
            .params
            .values()
            .map(|values| vector_norm(values).powi(2))
            .sum::<f64>()
            .sqrt(),
    ];
    Ok(json!({
        "batch_weight_per_world":0.5,
        "world_gradients":[
            {"world_out_of_band":pair[0].world,"p_c0":probes[0].probability_c0,"p_c1":probes[0].probability_c1,"correct_probability":probes[0].correct_probability,"local_ce":probes[0].local_cross_entropy,"weighted_dL_d(z_c1-z_c0)":probes[0].weighted_margin_gradient,"parameter_gradient_l2":per_world_norms[0]},
            {"world_out_of_band":pair[1].world,"p_c0":probes[1].probability_c0,"p_c1":probes[1].probability_c1,"correct_probability":probes[1].correct_probability,"local_ce":probes[1].local_cross_entropy,"weighted_dL_d(z_c1-z_c0)":probes[1].weighted_margin_gradient,"parameter_gradient_l2":per_world_norms[1]},
        ],
        "combined_equal_weight_parameter_gradient_l2":combined_norm,
        "groups":groups,
    }))
}

fn parameter_delta(before: &GeneralCraLm, after: &GeneralCraLm) -> Result<Value, String> {
    let mut total_sq = 0.0;
    let mut names = Vec::new();
    for (name, old) in before.weights().iter() {
        let new = after
            .weights()
            .tensor(name)
            .ok_or_else(|| format!("trained model lost parameter {name}"))?;
        let delta_sq = old
            .data()
            .iter()
            .zip(new.data())
            .map(|(a, b)| (b - a).powi(2))
            .sum::<f64>();
        total_sq += delta_sq;
        names.push(json!({"parameter":name,"delta_l2":delta_sq.sqrt()}));
    }
    Ok(json!({"all_parameter_delta_l2":total_sq.sqrt(),"parameters":names}))
}

fn cost_positions(fixture: &PrefixFixture) -> Result<Vec<usize>, String> {
    let mut positions = Vec::new();
    for row in &fixture.script_trace {
        let result_start = row["result_start"]
            .as_u64()
            .map(|value| value as usize)
            .or_else(|| {
                row["action_token_start"].as_u64().map(|value| {
                    value as usize + row["action_token_ids"].as_array().map_or(0, Vec::len)
                })
            })
            .ok_or("prefix trace omitted result start")?;
        let tokens = row["result_token_ids"]
            .as_array()
            .ok_or("prefix trace omitted result token IDs")?;
        let offset = tokens
            .iter()
            .position(|token| token.as_i64() == Some(codec::OBS_INTERACTION_COST))
            .ok_or("CPU result omitted OBS_INTERACTION_COST")?;
        positions.push(result_start + offset + 1);
    }
    Ok(positions)
}

fn write_json_atomic(path: &Path, report: &Value) -> Result<(), String> {
    let temporary = path.with_extension("json.tmp");
    let mut file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(&temporary)
        .map_err(|error| error.to_string())?;
    file.write_all(&serde_json::to_vec_pretty(report).map_err(|error| error.to_string())?)
        .map_err(|error| error.to_string())?;
    file.sync_all().map_err(|error| error.to_string())?;
    fs::rename(&temporary, path).map_err(|error| error.to_string())
}

fn save_step_checkpoint(trainer: &Trainer, output: &Path, step: usize) -> Result<PathBuf, String> {
    let path = output.join(format!("checkpoint-step-{step:04}.cra"));
    trainer
        .save_checkpoint(&path)
        .map_err(|error| error.to_string())?;
    Ok(path)
}

pub(super) fn run_binding_diagnostic() -> Result<Value, String> {
    let auxiliary_enabled = std::env::args().nth(1).as_deref() == Some("--binding-aux-diagnostic");
    let started = Instant::now();
    let output = output_dir()?;
    if output.exists() {
        return Err(format!(
            "binding output already exists; refusing overwrite: {}",
            output.display()
        ));
    }
    fs::create_dir_all(&output).map_err(|error| error.to_string())?;
    let config = diagnostic_config();
    let data_started = Instant::now();
    let mut natural = Vec::new();
    let mut frozen = Vec::new();
    let mut natural_cost_positions = Vec::new();
    let mut frozen_cost_positions = Vec::new();
    for world in [ConditionalWorld::Forward, ConditionalWorld::Reversed] {
        let prefix = build_prefix(world, true, config)?;
        let frozen_prefix = build_frozen_cost_prefix(world, config)?;
        natural_cost_positions.push(cost_positions(&prefix)?);
        frozen_cost_positions.push(cost_positions(&frozen_prefix)?);
        natural.push(make_case(
            prefix,
            world,
            "natural_measured_interaction_cost",
        )?);
        frozen.push(make_case(
            frozen_prefix,
            world,
            "frozen_nominal_interaction_cost",
        )?);
    }
    let natural_pair: [BindingCase; 2] = natural
        .try_into()
        .map_err(|_| "natural pair needs two worlds")?;
    let frozen_pair: [BindingCase; 2] = frozen
        .try_into()
        .map_err(|_| "frozen pair needs two worlds")?;
    if natural_pair[0].receipt_choice != "c1" || natural_pair[1].receipt_choice != "c0" {
        return Err(format!(
            "unexpected receipt-derived labels: {} / {}",
            natural_pair[0].receipt_choice, natural_pair[1].receipt_choice
        ));
    }
    if natural_cost_positions != frozen_cost_positions {
        return Err("frozen cost token locations diverged from natural transcript".into());
    }
    let cost_positions_pair = natural_cost_positions;
    let mut changed_token_positions = Vec::new();
    for index in 0..natural_pair.len() {
        if natural_pair[index].token_ids.len() != frozen_pair[index].token_ids.len() {
            return Err("frozen input changed transcript length".into());
        }
        let changed: Vec<usize> = natural_pair[index]
            .token_ids
            .iter()
            .zip(&frozen_pair[index].token_ids)
            .enumerate()
            .filter_map(|(position, (natural, frozen))| (natural != frozen).then_some(position))
            .collect();
        if changed.is_empty()
            || changed
                .iter()
                .any(|position| !cost_positions_pair[index].contains(position))
        {
            return Err(format!(
                "frozen intervention must change at least one cumulative-cost token and no other token: changed={changed:?}, cost_positions={:?}",
                cost_positions_pair[index]
            ));
        }
        changed_token_positions.push(changed);
    }
    let data_seconds = data_started.elapsed().as_secs_f64();

    let checkpoint_path = score_checkpoint_path(CHECKPOINT_RELATIVE_PATH);
    if !checkpoint_path.is_file() {
        return Err(format!(
            "step48 checkpoint not found: {}",
            checkpoint_path.display()
        ));
    }
    let source_trainer = Trainer::load_checkpoint(&checkpoint_path)
        .map_err(|error| format!("cannot load step48 model: {error}"))?;
    let source_fingerprint = policy_fingerprint(source_trainer.model());
    if source_fingerprint
        != u64::from_str_radix(CHECKPOINT_FINGERPRINT, 16).map_err(|error| error.to_string())?
        || source_trainer.step_count() != CHECKPOINT_STEP
        || !checkpoint_config_matches(source_trainer.model(), config)
        || !trainer_config_matches(&source_trainer, config)
    {
        return Err(format!(
            "step48 identity/config mismatch: fingerprint={source_fingerprint:016x}, step={}, config={:?}",
            source_trainer.step_count(),
            source_trainer.config()
        ));
    }
    let initial_model = source_trainer.model().clone();
    let initial_fingerprint = policy_fingerprint(&initial_model);
    let mut trainer = Trainer::new(
        initial_model.clone(),
        TrainConfig {
            lr: LR,
            beta1: 0.9,
            beta2: 0.95,
            epsilon: 1e-8,
            weight_decay: 0.0,
            max_grad_norm: 1.0,
        },
    )
    .map_err(|error| error.to_string())?;
    if trainer.step_count() != 0 || policy_fingerprint(trainer.model()) != initial_fingerprint {
        return Err("optimizer reset did not preserve step48 weights at fresh step zero".into());
    }
    drop(source_trainer);

    let training_examples = [
        training_episode(&natural_pair[0]),
        training_episode(&natural_pair[1]),
    ];
    if training_examples
        .iter()
        .any(|example| example.targets.len() != 1)
        || training_examples
            .iter()
            .any(|example| example.targets[0].allowed_token_ids.len() != 2)
        || training_examples[0].targets[0].target_token_id
            == training_examples[1].targets[0].target_token_id
    {
        return Err(
            "paired fit must have one opposite-label, exactly-two-ID target per world".into(),
        );
    }
    let initial_gradient_started = Instant::now();
    let initial_gradients = gradient_pair_audit(trainer.model(), &natural_pair)?;
    let initial_gradient_seconds = initial_gradient_started.elapsed().as_secs_f64();
    let initial_natural = evaluate_pair_with_path(trainer.model(), &natural_pair, true)?;
    let initial_frozen = evaluate_pair_with_path(trainer.model(), &frozen_pair, true)?;
    let source_costs = json!({
        "natural_forward_actual":natural_pair[0].actual_interaction_cost,
        "natural_forward_model_visible":natural_pair[0].model_interaction_cost,
        "natural_reversed_actual":natural_pair[1].actual_interaction_cost,
        "natural_reversed_model_visible":natural_pair[1].model_interaction_cost,
        "frozen_forward_actual_episode_ledger":frozen_pair[0].actual_interaction_cost,
        "frozen_forward_model_visible_nominal":frozen_pair[0].model_interaction_cost,
        "frozen_reversed_actual_episode_ledger":frozen_pair[1].actual_interaction_cost,
        "frozen_reversed_model_visible_nominal":frozen_pair[1].model_interaction_cost,
        "actual_episode_ledger_unchanged":frozen_pair[0].actual_interaction_cost==natural_pair[0].actual_interaction_cost&&frozen_pair[1].actual_interaction_cost==natural_pair[1].actual_interaction_cost,
    });
    let input_audit = json!({
        "paired_contexts_include_same_conditioned_accept_root":natural_pair[0].token_ids[natural_pair[0].target.token_position-1]==natural_pair[1].token_ids[natural_pair[1].target.token_position-1],
        "support_token_ids_per_world":[natural_pair[0].target.allowed_token_ids,natural_pair[1].target.allowed_token_ids],
        "target_token_position_per_world":[natural_pair[0].target.token_position,natural_pair[1].target.token_position],
        "logits_row_position_per_world":[natural_pair[0].target.token_position-1,natural_pair[1].target.token_position-1],
        "exactly_one_supervised_target_per_world":true,
        "each_world_batch_weight":0.5,
        "opposite_receipt_derived_gold_ids":[natural_pair[0].receipt_choice,natural_pair[1].receipt_choice],
        "natural_token_ids":[natural_pair[0].token_ids,natural_pair[1].token_ids],
        "frozen_token_ids":[frozen_pair[0].token_ids,frozen_pair[1].token_ids],
        "changed_positions_between_natural_and_frozen":changed_token_positions,
        "cumulative_interaction_cost_token_positions":cost_positions_pair,
        "intervention_changes_only_cost_tokens":true,
        "receipt_rows_by_candidate":[natural_pair[0].receipt_rows,natural_pair[1].receipt_rows],
        "receipt_work_cost_token_by_candidate":[{"c0":natural_pair[0].c0_work_token,"c1":natural_pair[0].c1_work_token},{"c0":natural_pair[1].c0_work_token,"c1":natural_pair[1].c1_work_token}],
    });
    let mut report = json!({
        "schema":"cra-paired-candidate-binding-fit-v1",
        "status":"running",
        "scope":"one fixed synthetic forward/reversed pair; conditional candidate-ID fit only; no generalization claim",
        "training_protocol":{"algorithm":"masked CE through the existing general CRA core and candidate memory","optimizer":"new AdamW initialized from step48 model weights; prior moments discarded","optimizer_step_before":0,"learning_rate":LR,"worlds_per_update":2,"supervised_targets_per_world":1,"per_world_batch_weight":0.5,"max_updates":MAX_UPDATES,"evaluation_interval":EVAL_EVERY,"candidate_comparator_or_relation_head_added":false,"preferred_candidate_label_is_model_input":false,"training_cost_view":"natural measured interaction cost","stopping_rule":"stop at first natural-pair pass, otherwise stop at fixed 64-update cap"},
        "checkpoint_source":{"path":CHECKPOINT_RELATIVE_PATH,"fingerprint":format!("{source_fingerprint:016x}"),"optimizer_step":CHECKPOINT_STEP,"fresh_optimizer_step":trainer.step_count(),"fresh_optimizer_weights_bitwise_fingerprint_matches":policy_fingerprint(trainer.model())==source_fingerprint,"new_optimizer_config":{"lr":trainer.config().lr,"beta1":trainer.config().beta1,"beta2":trainer.config().beta2,"epsilon":trainer.config().epsilon,"weight_decay":trainer.config().weight_decay,"max_grad_norm":trainer.config().max_grad_norm}},
        "input_audit":input_audit,
        "interaction_cost_audit":source_costs,
        "initial":{"natural_measured_cost":initial_natural,"frozen_nominal_cost_read_only":initial_frozen,"weighted_parameter_gradients":initial_gradients,"gradient_audit_seconds":initial_gradient_seconds},
        "training":{"max_updates":MAX_UPDATES,"eval_every":EVAL_EVERY,"update_rows":[],"checkpoint_paths":[]},
        "data_build_seconds":data_seconds,
        "timing":{"started_epoch_seconds":started.elapsed().as_secs_f64()},
    });
    report["training_protocol"]["candidate_score_auxiliary_ce_enabled"] = json!(auxiliary_enabled);
    report["training_protocol"]["candidate_score_auxiliary_ce_weight"] =
        json!(if auxiliary_enabled { 1.0 } else { 0.0 });
    report["training_protocol"]["reported_initial_final_gradient_audit"] =
        json!("ordinary token CE only; optimizer gradient norm includes all enabled objectives");
    let initial_step_path = save_step_checkpoint(&trainer, &output, 0)?;
    report["training"]["checkpoint_paths"]
        .as_array_mut()
        .unwrap()
        .push(json!({"step":0,"path":initial_step_path}));
    write_json_atomic(&output.join("binding-diagnostic.json"), &report)?;

    let training_started = Instant::now();
    let mut completed_updates = 0usize;
    let mut last_train_report = None;
    let mut passed = initial_natural["directional_fit_passed"] == true;
    for update in 0..MAX_UPDATES {
        if passed {
            break;
        }
        let (step_report, auxiliary_loss) = if auxiliary_enabled {
            let update = trainer
                .train_masked_supervised_batch_with_candidate_score_auxiliary_ce(
                    &training_examples,
                    LR,
                )
                .map_err(|error| error.to_string())?;
            (
                update.supervised,
                Some(update.candidate_score_cross_entropy),
            )
        } else {
            (
                trainer
                    .train_masked_supervised_batch(&training_examples, LR)
                    .map_err(|error| error.to_string())?,
                None,
            )
        };
        completed_updates = update + 1;
        last_train_report = Some(step_report);
        if completed_updates % EVAL_EVERY == 0 || completed_updates == MAX_UPDATES {
            let eval = evaluate_pair(trainer.model(), &natural_pair)?;
            let checkpoint = save_step_checkpoint(&trainer, &output, completed_updates)?;
            let row = json!({"optimizer_step":trainer.step_count(),"train_gradient_norm":last_train_report.unwrap().grad_norm,"train_clipping_scale":last_train_report.unwrap().clipping_scale,"auxiliary_score_ce_before_last_update":auxiliary_loss,"natural_pair":eval,"wall_seconds":training_started.elapsed().as_secs_f64()});
            report["training"]["update_rows"]
                .as_array_mut()
                .unwrap()
                .push(row);
            report["training"]["checkpoint_paths"]
                .as_array_mut()
                .unwrap()
                .push(json!({"step":completed_updates,"path":checkpoint}));
            report["training"]["completed_updates"] = json!(completed_updates);
            report["training"]["latest_optimizer_report"] = json!({"step":step_report.step,"episodes":step_report.episodes,"target_tokens":step_report.target_tokens,"grad_norm":step_report.grad_norm,"clipping_scale":step_report.clipping_scale});
            report["training"]["natural_pair_passed"] = eval["directional_fit_passed"].clone();
            report["timing"]["training_seconds"] = json!(training_started.elapsed().as_secs_f64());
            write_json_atomic(&output.join("binding-diagnostic.json"), &report)?;
            eprintln!(
                "binding fit step {}: p1 gap={}, CE={}, pass={}",
                completed_updates,
                eval["p_c1_forward_minus_p_c1_reversed"],
                eval["two_world_equal_weight_local_ce"],
                eval["directional_fit_passed"]
            );
            passed = eval["directional_fit_passed"] == true;
        }
    }
    let training_seconds = training_started.elapsed().as_secs_f64();
    if last_train_report.is_none() {
        report["training"]["completed_updates"] = json!(0);
        report["training"]["latest_optimizer_report"] = Value::Null;
    }
    let final_gradient_started = Instant::now();
    let final_gradients = gradient_pair_audit(trainer.model(), &natural_pair)?;
    let final_gradient_seconds = final_gradient_started.elapsed().as_secs_f64();
    let final_natural = evaluate_pair_with_path(trainer.model(), &natural_pair, true)?;
    let final_frozen = evaluate_pair_with_path(trainer.model(), &frozen_pair, true)?;
    let final_checkpoint = output.join("after-paired-binding.cra");
    trainer
        .save_checkpoint(&final_checkpoint)
        .map_err(|error| error.to_string())?;
    let final_fingerprint = policy_fingerprint(trainer.model());
    report["status"] = json!("completed");
    report["training"]["completed_updates"] = json!(completed_updates);
    report["training"]["natural_pair_passed"] = final_natural["directional_fit_passed"].clone();
    report["training"]["fixed_cap_reached"] = json!(completed_updates == MAX_UPDATES && !passed);
    report["training"]["stopping_reason"] =
        json!(if final_natural["directional_fit_passed"] == true {
            "prespecified_directional_threshold_reached"
        } else {
            "fixed_64_update_cap_reached"
        });
    report["training"]["final_optimizer_step"] = json!(trainer.step_count());
    report["training"]["final_fingerprint"] = json!(format!("{final_fingerprint:016x}"));
    report["training"]["natural_pair_passed"] = final_natural["directional_fit_passed"].clone();
    report["training"]["frozen_cost_is_read_only_control"] = json!(true);
    report["training"]["checkpoint_paths"]
        .as_array_mut()
        .unwrap()
        .push(json!({"step":trainer.step_count(),"path":final_checkpoint}));
    report["final"] = json!({
        "natural_measured_cost":final_natural,
        "frozen_nominal_cost_read_only":final_frozen,
        "weighted_parameter_gradients":final_gradients,
        "gradient_audit_seconds":final_gradient_seconds,
        "parameter_delta_from_step48":parameter_delta(&initial_model, trainer.model())?,
        "checkpoint":{"path":final_checkpoint,"fingerprint":format!("{final_fingerprint:016x}"),"optimizer_step":trainer.step_count()},
    });
    report["paired_fit_passed"] = final_natural["directional_fit_passed"].clone();
    report["primary_checkpoint"] = if final_natural["directional_fit_passed"] == true {
        json!({"path":final_checkpoint,"fingerprint":format!("{final_fingerprint:016x}"),"step":trainer.step_count()})
    } else {
        Value::Null
    };
    report["timing"]["training_seconds"] = json!(training_seconds);
    report["timing"]["total_seconds"] = json!(started.elapsed().as_secs_f64());
    write_json_atomic(&output.join("binding-diagnostic.json"), &report)?;
    println!(
        "paired candidate binding report: {}",
        output.join("binding-diagnostic.json").display()
    );
    Ok(report)
}
