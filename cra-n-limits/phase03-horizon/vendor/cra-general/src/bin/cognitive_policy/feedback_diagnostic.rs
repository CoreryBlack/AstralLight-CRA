//! Minimal receipt-conditioned action diagnostic.
//!
//! The fixed prefix below is harness context, not model behavior. Only the
//! post-receipt suffix is sampled from the CRA policy. This paired probe is a
//! protocol check, not evidence of generalization.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use cra_general::cognitive_probe::{
    Action, ActionEvent, Candidate, CandidatePolicy, ProbeBudget, PublicObservation,
    SelectedOutcome, Split, StepOutcome,
};
use cra_general::conditional_env::{ConditionalFamily, ConditionalWorld};
use cra_general::lm::GeneralCraLm;
use cra_general::policy_gradient::policy_fingerprint;
use cra_general::train::{MaskedSupervisedEpisode, MaskedSupervisedTarget, TrainConfig, Trainer};
use serde_json::{Value, json};

use super::*;

#[path = "binding_equivariance.rs"]
mod binding_equivariance;

#[path = "binding_diagnostic.rs"]
mod binding_diagnostic;

pub(super) fn run_binding_isolation_entry() -> Result<(), String> {
    binding_diagnostic::run_binding_isolation_entry()
}

pub(super) fn run_binding_jacobian_entry() -> Result<(), String> {
    binding_diagnostic::run_binding_jacobian_entry()
}

pub(super) fn run_binding_entry() -> Result<(), String> {
    let report = binding_diagnostic::run_binding_diagnostic()?;
    if report["paired_fit_passed"] != true {
        println!("paired candidate fit did not pass; stopped before equivalence checks");
        return Ok(());
    }
    let checkpoint_path = report["primary_checkpoint"]["path"]
        .as_str()
        .ok_or("passed binding report omitted primary checkpoint path")?;
    let fingerprint = report["primary_checkpoint"]["fingerprint"]
        .as_str()
        .ok_or("passed binding report omitted checkpoint fingerprint")?;
    let step = report["primary_checkpoint"]["step"]
        .as_u64()
        .ok_or("passed binding report omitted checkpoint step")?;
    let equivalence = binding_equivariance::run(Path::new(checkpoint_path), fingerprint, step)?;
    let output_path = Path::new(checkpoint_path)
        .parent()
        .ok_or("checkpoint path has no output directory")?
        .join("equivariance.json");
    let mut output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&output_path)
        .map_err(|error| {
            format!(
                "refusing to overwrite equivalence results {}: {error}",
                output_path.display()
            )
        })?;
    output
        .write_all(&serde_json::to_vec_pretty(&equivalence).map_err(|error| error.to_string())?)
        .map_err(|error| error.to_string())?;
    output.sync_all().map_err(|error| error.to_string())?;
    println!(
        "paired candidate equivalence report: {}",
        output_path.display()
    );
    Ok(())
}

const SEED: u64 = 11;
const PAIR_INDEX: usize = 0;
const TRAIN_UPDATES: usize = 32;
const SAMPLE_SEED: u64 = 0x4645_4544_4241_434b;
const MAX_ACTIONS: u32 = 8;
const MAX_PROBES: u32 = 2;
const CHECKPOINT_FINGERPRINT: &str = "12e37a9418f47f26";
const CHECKPOINT_STEP: u64 = 48;
const CHECKPOINT_RELATIVE_PATH: &str = "../../docs/evidence/cognitive_learning_diagnostics_2026-12-06/run3/resume-width32/positive-control-width-32/after-bounded-ce.cra";
const AFTER_FEEDBACK_FINGERPRINT: &str = "1f9b8c4cac94c17f";
const AFTER_FEEDBACK_STEP: u64 = 80;
const AFTER_FEEDBACK_CHECKPOINT_RELATIVE_PATH: &str = "../../docs/evidence/cognitive_learning_diagnostics_2026-12-06/run3/feedback-decision-step48-v1/after-feedback-ce.cra";

struct PrefixFixture {
    episode: cra_general::cognitive_probe::Episode,
    transcript: Vec<i64>,
    initial_model_input: Vec<i64>,
    pre_first_receipt_input: Vec<i64>,
    history: legal_mask::PublicHistory,
    ledger: candidate_memory_plan::CandidateMemoryLedger,
    last_outcome: StepOutcome,
    feedback_count: usize,
    script_trace: Vec<Value>,
    receipts: Vec<cra_general::cognitive_probe::ProbeFeedback>,
    script_wall_seconds: f64,
    script_environment_seconds: f64,
    script_probe_seconds: f64,
}

fn diagnostic_config() -> Config {
    let mut config = Config::default();
    config.task = TaskMode::ConditionalComplement;
    config.seed = SEED;
    config.updates = 0;
    config.episodes_per_update = 2;
    config.dev_episodes = 0;
    config.heldout_episodes = 0;
    config.width = 32;
    config.slots = 2;
    config.pairs = 2;
    config.rounds = 2;
    config.context = 384;
    config.max_action_tokens = 16;
    config.max_actions = MAX_ACTIONS;
    config.train_max_probes = MAX_PROBES;
    config.eval_max_probes = MAX_PROBES;
    config.lr = 0.001;
    config.reasoning_token_cost = 0.0;
    config.probe_bonus = 0.0;
    config.feedback_visible = true;
    config.feedback_writeback = false;
    config.candidate_memory = true;
    config.mask = MaskMode::PublicParameters;
    config.baseline = BaselineMode::Zero;
    config
}

fn probe_budget() -> ProbeBudget {
    ProbeBudget {
        max_actions: MAX_ACTIONS,
        max_probes: MAX_PROBES,
        action_cost: 0.01,
        probe_cost: 0.1,
    }
}

fn build_prefix(
    world: ConditionalWorld,
    feedback_visible: bool,
    mut config: Config,
) -> Result<PrefixFixture, String> {
    config.feedback_visible = feedback_visible;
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
    let mut feedback_seen_mask = vec![false; transcript.len()];
    let mut feedback_seen = false;
    let mut feedback_count = 0usize;
    let mut targets = Vec::<MaskedSupervisedTarget>::new();
    let mut history = legal_mask::PublicHistory::default();
    let mut ledger = Some(candidate_memory_plan::CandidateMemoryLedger::new(
        transcript.clone(),
    )?);
    let mut script_trace = Vec::new();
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
    let mut last_outcome = None;
    for (index, action) in script.iter().enumerate() {
        if index == 2 {
            pre_first_receipt_input = transcript.clone();
        }
        let event = append_demo_action(
            &mut episode,
            action,
            config,
            &mut transcript,
            &mut feedback_seen_mask,
            &mut feedback_seen,
            &mut feedback_count,
            &mut targets,
            false,
            &mut history,
            &mut ledger,
            &mut script_trace,
        )?;
        let valid = match (index, &event) {
            (0, ActionEvent::CandidateProposed { candidate_id }) => candidate_id == "c0",
            (1, ActionEvent::CandidateProposed { candidate_id }) => candidate_id == "c1",
            (
                2,
                ActionEvent::ProbeObserved {
                    candidate_id,
                    scale,
                },
            ) => candidate_id == "c0" && *scale == domain.max,
            (
                3,
                ActionEvent::ProbeObserved {
                    candidate_id,
                    scale,
                },
            ) => candidate_id == "c1" && *scale == domain.max,
            _ => false,
        };
        if !valid {
            return Err(format!(
                "harness prefix action {index} was not acknowledged as scripted"
            ));
        }
        last_outcome = Some(StepOutcome {
            event,
            observation: episode.observe().clone(),
            terminal: episode.is_terminal(),
        });
    }
    if episode.is_terminal() || episode.observe().probe_feedback.len() != 2 {
        return Err("scripted paired-probe prefix did not produce two live receipts".into());
    }
    let receipts = episode.observe().probe_feedback.clone();
    let script_wall_seconds = script_started.elapsed().as_secs_f64();
    let script_environment_seconds = script_trace
        .iter()
        .filter_map(|row| row["environment_step_seconds"].as_f64())
        .sum::<f64>();
    let script_probe_seconds = script_trace[2..]
        .iter()
        .filter_map(|row| row["environment_step_seconds"].as_f64())
        .sum::<f64>();
    let ledger = ledger.ok_or("candidate-memory ledger missing after harness prefix")?;
    if ledger.transcript() != transcript {
        return Err("candidate-memory transcript diverged during harness prefix".into());
    }
    Ok(PrefixFixture {
        episode,
        transcript,
        initial_model_input,
        pre_first_receipt_input,
        history,
        ledger,
        last_outcome: last_outcome.ok_or("script did not produce an environment outcome")?,
        feedback_count,
        script_trace,
        receipts,
        script_wall_seconds,
        script_environment_seconds,
        script_probe_seconds,
    })
}

struct ReceiptChoice {
    candidate_id: String,
    c0_work_token: i64,
    c1_work_token: i64,
    within_world_distinguishable: bool,
}

fn receipt_choice(observation: &PublicObservation) -> Result<ReceiptChoice, String> {
    let mut tokens = Vec::new();
    for candidate_id in ["c0", "c1"] {
        let receipt = observation
            .probe_feedback
            .iter()
            .find(|receipt| receipt.candidate_id == candidate_id)
            .ok_or_else(|| format!("missing public receipt for {candidate_id}"))?;
        tokens.push(codec::metric_token(receipt.work_cost));
    }
    Ok(ReceiptChoice {
        candidate_id: if tokens[0] < tokens[1] { "c0" } else { "c1" }.into(),
        c0_work_token: tokens[0],
        c1_work_token: tokens[1],
        within_world_distinguishable: tokens[0] != tokens[1],
    })
}

fn finalized_candidate_from_event(event: &ActionEvent) -> Option<&str> {
    match event {
        ActionEvent::Finalized { candidate_id } => Some(candidate_id),
        _ => None,
    }
}

fn is_successful_finalization(
    finalized_candidate_id: Option<&str>,
    selected_outcome: Option<&SelectedOutcome>,
) -> bool {
    finalized_candidate_id.is_some()
        && selected_outcome.is_some_and(|outcome| outcome.failure.is_none())
}

fn accept_candidate_support(
    prefix: &PrefixFixture,
    feedback_visible: bool,
) -> Result<Value, String> {
    let accept_c0_tokens = codec::encode_action(&Action::Accept {
        candidate_id: "c0".into(),
    })?;
    let accept_c1_tokens = codec::encode_action(&Action::Accept {
        candidate_id: "c1".into(),
    })?;
    let accept_root = [*accept_c0_tokens.first().ok_or("empty accept codec")?];
    let model_outcome = observation_for_model(&prefix.last_outcome, feedback_visible);
    let decision = legal_mask::allowed_next_tokens_with_parameters(
        &accept_root,
        &model_outcome.observation,
        &prefix.history,
    )?;
    let c0_token = *accept_c0_tokens
        .get(1)
        .ok_or("accept codec missing c0 id")?;
    let c1_token = *accept_c1_tokens
        .get(1)
        .ok_or("accept codec missing c1 id")?;
    let c0_allowed = decision.allowed_token_ids.contains(&c0_token);
    let c1_allowed = decision.allowed_token_ids.contains(&c1_token);
    Ok(json!({
        "allowed_candidate_token_ids":decision.allowed_token_ids,
        "c0_candidate_token_id":c0_token,
        "c1_candidate_token_id":c1_token,
        "c0_legal":c0_allowed,
        "c1_legal":c1_allowed,
        "allowed_count":decision.allowed_count,
        "candidate_choice_forced":decision.forced || decision.allowed_count <= 1,
    }))
}

fn supervised_example(
    world: ConditionalWorld,
    config: Config,
) -> Result<(MaskedSupervisedEpisode, Value), String> {
    let mut prefix = build_prefix(world, true, config)?;
    let choice = receipt_choice(prefix.episode.observe())?;
    if !choice.within_world_distinguishable {
        return Err(
            "training pair has equal quantized receipt buckets; do not invent a label".into(),
        );
    }
    let accept_support = accept_candidate_support(&prefix, true)?;
    if accept_support["c0_legal"].as_bool() != Some(true)
        || accept_support["c1_legal"].as_bool() != Some(true)
        || accept_support["candidate_choice_forced"].as_bool() != Some(false)
    {
        return Err("both candidate ids must remain legal for Accept supervision".into());
    }
    let mut feedback_seen_mask = vec![false; prefix.transcript.len()];
    let mut feedback_seen = false;
    let mut feedback_count = prefix.feedback_count;
    let mut targets = Vec::new();
    let mut trace = prefix.script_trace.clone();
    let mut ledger = Some(prefix.ledger);
    let actions = [
        Action::Accept {
            candidate_id: choice.candidate_id.clone(),
        },
        Action::Finalize {
            candidate_id: choice.candidate_id.clone(),
        },
    ];
    let expected_events = [
        ActionEvent::CandidateAccepted {
            candidate_id: choice.candidate_id.clone(),
        },
        ActionEvent::Finalized {
            candidate_id: choice.candidate_id.clone(),
        },
    ];
    let mut accept_candidate_target_was_supervised = false;
    for (action_index, (action, expected)) in actions.iter().zip(expected_events).enumerate() {
        let target_start = targets.len();
        let event = append_demo_action(
            &mut prefix.episode,
            action,
            config,
            &mut prefix.transcript,
            &mut feedback_seen_mask,
            &mut feedback_seen,
            &mut feedback_count,
            &mut targets,
            true,
            &mut prefix.history,
            &mut ledger,
            &mut trace,
        )?;
        if event != expected {
            return Err(format!(
                "receipt-derived supervised action failed: {event:?}"
            ));
        }
        if action_index == 0 {
            let candidate_token = *codec::encode_action(action)?
                .get(1)
                .ok_or("accept codec missing candidate token")?;
            accept_candidate_target_was_supervised = targets[target_start..]
                .iter()
                .any(|target| target.target_token_id == candidate_token);
            if !accept_candidate_target_was_supervised {
                return Err(
                    "receipt-selected candidate id was not a supervised choice token".into(),
                );
            }
        }
    }
    if !prefix.episode.is_terminal()
        || trace.last().is_none_or(|row| {
            row["action"]["type"] != "finalize"
                || row["action"]["candidate_id"] != choice.candidate_id
        })
    {
        return Err("receipt-derived demonstration did not reach a real Finalize event".into());
    }
    let memory = ledger
        .ok_or("supervised example lost candidate-memory ledger")?
        .full_replay_plan()?;
    let target_count = targets.len();
    let example = MaskedSupervisedEpisode {
        token_ids: prefix.transcript,
        targets,
        candidate_memory: Some(memory),
        feedback_seen: None,
    };
    let audit = json!({
        "label_source":"only the public c0/c1 work_cost values quantized by codec::metric_token; no world, pair, or hidden metadata is read",
        "receipt_work_cost_tokens":{"c0":choice.c0_work_token,"c1":choice.c1_work_token},
        "receipt_preferred_candidate":choice.candidate_id,
        "accept_candidate_ids_both_legal":true,
        "receipt_selected_candidate_id_supervised_while_alternative_remained_legal":accept_candidate_target_was_supervised,
        "supervised_target_action_tokens":target_count,
        "scripted_prefix_action_count":4,
        "scripted_prefix_is_model_behavior":false,
    });
    Ok((example, audit))
}

fn evaluate_suffix(
    model: &GeneralCraLm,
    mut prefix: PrefixFixture,
    config: Config,
    feedback_visible: bool,
    expected_candidate_id: &str,
    sample_seed: u64,
) -> Result<Value, String> {
    let started = Instant::now();
    let scripted_prefix_trace = prefix.script_trace.clone();
    let postprobe_prefix = prefix.transcript.clone();
    let postprobe_prefix_fingerprint = fingerprint_bytes(
        &serde_json::to_vec(&postprobe_prefix).map_err(|error| error.to_string())?,
    );
    let scripted_prefix_timing = json!({
        "wall_seconds":prefix.script_wall_seconds,
        "environment_action_seconds":prefix.script_environment_seconds,
        "environment_probe_seconds":prefix.script_probe_seconds,
    });
    let mut transcript = prefix.transcript;
    let mut history = prefix.history;
    let mut last_outcome = prefix.last_outcome;
    let mut candidate_online = Some(CandidateOnline {
        ledger: prefix.ledger,
        bank: None,
        processed_prefix_len: 0,
    });
    let mut rng = SplitMix64::new(sample_seed);
    let mut feedback_count = if feedback_visible {
        prefix.feedback_count
    } else {
        0
    };
    let mut feedback_seen_mask = vec![false; transcript.len()];
    let feedback_seen = false;
    let mut trace = Vec::new();
    let mut model_seconds = 0.0;
    let mut mask_seconds = 0.0;
    let mut environment_seconds = 0.0;
    let mut model_tokens = 0usize;
    let mut forced_tokens = 0usize;
    let mut accepted_candidate_id = None;
    let mut finalized_candidate_id = None;

    while !prefix.episode.is_terminal() {
        if transcript.len().saturating_add(config.max_action_tokens) > model.config().max_tokens {
            prefix.episode.abort();
            break;
        }
        let model_input = transcript.clone();
        // The same purified outcome feeds model input encoding and action
        // masking in hidden mode, including the interaction-cost field.
        let model_outcome = observation_for_model(&last_outcome, feedback_visible);
        let generation_started = Instant::now();
        let (raw, samples, masks, _) = sample_action(
            model,
            &transcript,
            config.max_action_tokens,
            &mut rng,
            config.mask,
            config.feedback_writeback,
            &feedback_seen_mask,
            feedback_seen,
            &model_outcome.observation,
            &history,
            &mut candidate_online,
        )?;
        model_seconds += generation_started.elapsed().as_secs_f64();
        mask_seconds += masks.iter().map(|mask| mask.mask_seconds).sum::<f64>();
        forced_tokens += masks.iter().filter(|mask| mask.forced).count();
        model_tokens += samples.len();
        let parsed = codec::decode_action(&raw).ok();
        let action_json = parsed
            .as_ref()
            .map(serde_json::to_value)
            .transpose()
            .map_err(|error| error.to_string())?;
        transcript.extend(raw.iter().copied());
        feedback_seen_mask.extend(std::iter::repeat_n(feedback_seen, raw.len()));
        let environment_started = Instant::now();
        let outcome = if let Some(action) = parsed.as_ref() {
            prefix.episode.step(action.clone())
        } else {
            prefix.episode.step_invalid("invalid sampled action")
        };
        environment_seconds += environment_started.elapsed().as_secs_f64();
        if let Some(action) = parsed.as_ref() {
            history.acknowledge(action, &outcome);
        }
        match &outcome.event {
            ActionEvent::CandidateAccepted { candidate_id } => {
                accepted_candidate_id = Some(candidate_id.clone());
            }
            _ => {}
        }
        if let Some(candidate_id) = finalized_candidate_from_event(&outcome.event) {
            finalized_candidate_id = Some(candidate_id.to_owned());
        }
        let public_outcome = observation_for_model(&outcome, feedback_visible);
        let prior_feedback_count = if feedback_visible { feedback_count } else { 0 };
        let result_tokens = codec::encode_step_outcome(&public_outcome, prior_feedback_count)?;
        let result_token_count = result_tokens.len();
        let next_action_prompt = !prefix.episode.is_terminal();
        let needed = transcript
            .len()
            .saturating_add(result_tokens.len())
            .saturating_add(usize::from(next_action_prompt));
        let result_appended = needed <= model.config().max_tokens;
        let ledger = &mut candidate_online
            .as_mut()
            .ok_or("candidate-memory session missing")?
            .ledger;
        if let Some(action) = parsed.as_ref() {
            ledger.commit_transition(
                action,
                &outcome,
                &raw,
                &result_tokens,
                result_appended,
                result_appended && next_action_prompt,
            )?;
        } else {
            ledger.commit_unparsed_transition(
                &outcome,
                &raw,
                &result_tokens,
                result_appended,
                result_appended && next_action_prompt,
            )?;
        }
        trace.push(json!({
            "model_input_token_ids":model_input,
            "sampled_action":action_json,
            "raw_action_token_ids":raw,
            "event":outcome.event.clone(),
            "result_token_ids":result_tokens.clone(),
            "result_appended":result_appended,
            "terminal":outcome.terminal,
            "sampled_token_count":samples.len(),
            "mask_forced_token_count":masks.iter().filter(|mask|mask.forced).count(),
        }));
        if !result_appended {
            if !prefix.episode.is_terminal() {
                prefix.episode.abort();
            }
            break;
        }
        transcript.extend(result_tokens);
        feedback_count = if feedback_visible {
            outcome.observation.probe_feedback.len()
        } else {
            0
        };
        feedback_seen_mask.extend(std::iter::repeat_n(feedback_seen, result_token_count));
        last_outcome = outcome;
        if next_action_prompt {
            transcript.push(codec::ACTION_PROMPT);
            feedback_seen_mask.push(feedback_seen);
        }
    }
    let selected_outcome_started = Instant::now();
    let selected_outcome = if prefix.episode.is_terminal() {
        Some(
            prefix
                .episode
                .selected_outcome()
                .map_err(|error| error.to_string())?,
        )
    } else {
        None
    };
    let selected_outcome_seconds = selected_outcome_started.elapsed().as_secs_f64();
    let selected_outcome_failure = selected_outcome
        .as_ref()
        .and_then(|outcome| outcome.failure);
    let success =
        is_successful_finalization(finalized_candidate_id.as_deref(), selected_outcome.as_ref());
    let total_seconds = started.elapsed().as_secs_f64();
    Ok(json!({
        "model_fingerprint":format!("{:016x}",policy_fingerprint(model)),
        "feedback_condition":if feedback_visible {"visible_receipt_and_measured_interaction_cost"} else {"hidden_receipt_and_nominal_interaction_cost"},
        "sample_seed":sample_seed,
        "selected_candidate_after_accept":accepted_candidate_id,
        "finalized_candidate_id":finalized_candidate_id,
        "finalized":success,
        "environment_failure":selected_outcome_failure,
        "selected_outcome_seconds":selected_outcome_seconds,
        "matches_receipt_preference":success && finalized_candidate_id.as_deref()==Some(expected_candidate_id),
        "expected_candidate_out_of_band":expected_candidate_id,
        "postprobe_prefix_token_ids":postprobe_prefix,
        "postprobe_prefix_fingerprint":postprobe_prefix_fingerprint,
        "scripted_prefix_timing":scripted_prefix_timing,
        "scripted_prefix_trace":scripted_prefix_trace,
        "model_action_count":trace.len(),
        "model_token_count":model_tokens,
        "model_forward_pass_count":model_tokens,
        "forced_model_token_count":forced_tokens,
        "model_input_prefix_token_count":trace.first().and_then(|row|row["model_input_token_ids"].as_array()).map_or(0,Vec::len),
        "model_seconds":model_seconds,
        "mask_seconds":mask_seconds,
        "environment_action_seconds":environment_seconds,
        "total_seconds":total_seconds,
        "trace":trace,
    }))
}

fn evaluate_pair_snapshot(
    model: &GeneralCraLm,
    config: Config,
    sample_seed: u64,
) -> Result<Value, String> {
    let visible_forward = build_prefix(ConditionalWorld::Forward, true, config)?;
    let hidden_forward = build_prefix(ConditionalWorld::Forward, false, config)?;
    let visible_reversed = build_prefix(ConditionalWorld::Reversed, true, config)?;
    let hidden_reversed = build_prefix(ConditionalWorld::Reversed, false, config)?;
    let forward_choice = receipt_choice(visible_forward.episode.observe())?;
    let reversed_choice = receipt_choice(visible_reversed.episode.observe())?;
    let support_visible_forward = accept_candidate_support(&visible_forward, true)?;
    let support_hidden_forward = accept_candidate_support(&hidden_forward, false)?;
    let support_visible_reversed = accept_candidate_support(&visible_reversed, true)?;
    let support_hidden_reversed = accept_candidate_support(&hidden_reversed, false)?;

    let fixtures = [
        &visible_forward,
        &hidden_forward,
        &visible_reversed,
        &hidden_reversed,
    ];
    let initial_input_identical = fixtures
        .iter()
        .all(|fixture| fixture.initial_model_input == visible_forward.initial_model_input);
    let pre_first_receipt_identical = fixtures.iter().all(|fixture| {
        fixture.pre_first_receipt_input == visible_forward.pre_first_receipt_input
            && fixture.script_trace[2]["model_input_token_ids"]
                == visible_forward.script_trace[2]["model_input_token_ids"]
    });
    let scripted_action_tokens_identical = fixtures.iter().all(|fixture| {
        fixture.script_trace.len() == 4
            && (0..4).all(|index| {
                fixture.script_trace[index]["action_token_ids"]
                    == visible_forward.script_trace[index]["action_token_ids"]
            })
    });
    let visible_receipts_differ = (forward_choice.c0_work_token, forward_choice.c1_work_token)
        != (reversed_choice.c0_work_token, reversed_choice.c1_work_token);
    let both_worlds_have_distinct_candidate_buckets =
        forward_choice.within_world_distinguishable && reversed_choice.within_world_distinguishable;
    let preferred_candidate_changes = forward_choice.candidate_id != reversed_choice.candidate_id;
    let hidden_prefixes_identical = hidden_forward.transcript == hidden_reversed.transcript;
    let visible_prefixes_differ = visible_forward.transcript != visible_reversed.transcript;
    let visible_receipt_tokens_present = [
        (&visible_forward, &forward_choice),
        (&visible_reversed, &reversed_choice),
    ]
    .iter()
    .all(|(fixture, choice)| {
        let c0_probe_tokens = fixture.script_trace[2]["result_token_ids"].as_array();
        let c1_probe_tokens = fixture.script_trace[3]["result_token_ids"].as_array();
        c0_probe_tokens.is_some_and(|tokens| {
            tokens
                .iter()
                .any(|token| token.as_i64() == Some(choice.c0_work_token))
                && fixture.transcript.contains(&choice.c0_work_token)
        }) && c1_probe_tokens.is_some_and(|tokens| {
            tokens
                .iter()
                .any(|token| token.as_i64() == Some(choice.c1_work_token))
                && fixture.transcript.contains(&choice.c1_work_token)
        })
    });
    let hidden_measurements_removed = [&hidden_forward, &hidden_reversed].iter().all(|fixture| {
        (2..4).all(|index| {
            fixture.script_trace[index]["public_observation"]["probe_feedback"]
                .as_array()
                .is_some_and(Vec::is_empty)
        })
    });
    let hidden_cost_sidechannel_removed =
        [2usize, 3usize].into_iter().all(|index| {
            hidden_forward.script_trace[index]["public_observation"]["budget"]
                ["accumulated_interaction_cost"]
                == hidden_reversed.script_trace[index]["public_observation"]["budget"]
                    ["accumulated_interaction_cost"]
        });
    let both_accept_ids_legal = [
        &support_visible_forward,
        &support_hidden_forward,
        &support_visible_reversed,
        &support_hidden_reversed,
    ]
    .iter()
    .all(|support| {
        support["c0_legal"].as_bool() == Some(true)
            && support["c1_legal"].as_bool() == Some(true)
            && support["candidate_choice_forced"].as_bool() == Some(false)
    });
    let identifiable = initial_input_identical
        && pre_first_receipt_identical
        && scripted_action_tokens_identical
        && both_worlds_have_distinct_candidate_buckets
        && visible_receipts_differ
        && preferred_candidate_changes
        && hidden_prefixes_identical
        && visible_prefixes_differ
        && visible_receipt_tokens_present
        && hidden_measurements_removed
        && hidden_cost_sidechannel_removed
        && both_accept_ids_legal;

    let prefix_fingerprints = json!({
        "visible_forward":fingerprint_bytes(&serde_json::to_vec(&visible_forward.transcript).map_err(|error|error.to_string())?),
        "hidden_forward":fingerprint_bytes(&serde_json::to_vec(&hidden_forward.transcript).map_err(|error|error.to_string())?),
        "visible_reversed":fingerprint_bytes(&serde_json::to_vec(&visible_reversed.transcript).map_err(|error|error.to_string())?),
        "hidden_reversed":fingerprint_bytes(&serde_json::to_vec(&hidden_reversed.transcript).map_err(|error|error.to_string())?),
    });
    let checks = json!({
        "initial_public_model_input_identical":initial_input_identical,
        "pre_first_receipt_input_identical":pre_first_receipt_identical,
        "scripted_action_tokens_identical":scripted_action_tokens_identical,
        "both_candidates_have_distinct_quantized_costs_in_each_world":both_worlds_have_distinct_candidate_buckets,
        "visible_quantized_receipts_differ_by_world":visible_receipts_differ,
        "receipt_preferred_candidate_changes_by_world":preferred_candidate_changes,
        "hidden_postprobe_prefix_identical_across_worlds":hidden_prefixes_identical,
        "visible_postprobe_prefix_differs_across_worlds":visible_prefixes_differ,
        "receipt_tokens_present_in_visible_model_input":visible_receipt_tokens_present,
        "hidden_measurements_removed":hidden_measurements_removed,
        "hidden_interaction_cost_sidechannel_removed":hidden_cost_sidechannel_removed,
        "both_candidate_ids_legal_for_accept_without_forcing":both_accept_ids_legal,
        "paired_receipt_identifiable":identifiable,
    });
    let receipt_audit = json!([
        {"world_out_of_band":ConditionalWorld::Forward,"receipts":visible_forward.receipts.clone(),"work_cost_tokens":{"c0":forward_choice.c0_work_token,"c1":forward_choice.c1_work_token},"receipt_preferred_candidate":forward_choice.candidate_id.clone()},
        {"world_out_of_band":ConditionalWorld::Reversed,"receipts":visible_reversed.receipts.clone(),"work_cost_tokens":{"c0":reversed_choice.c0_work_token,"c1":reversed_choice.c1_work_token},"receipt_preferred_candidate":reversed_choice.candidate_id.clone()},
    ]);
    if !identifiable {
        return Ok(json!({
            "status":"receipt_not_identifiable",
            "checks":checks,
            "prefix_fingerprints":prefix_fingerprints,
            "receipt_audit_out_of_band":receipt_audit,
            "accept_candidate_support":{"visible_forward":support_visible_forward,"hidden_forward":support_hidden_forward,"visible_reversed":support_visible_reversed,"hidden_reversed":support_hidden_reversed},
            "conditions":[],
        }));
    }

    let conditions = vec![
        evaluate_suffix(
            model,
            visible_forward,
            config,
            true,
            &forward_choice.candidate_id,
            sample_seed,
        )?,
        evaluate_suffix(
            model,
            hidden_forward,
            config,
            false,
            &forward_choice.candidate_id,
            sample_seed,
        )?,
        evaluate_suffix(
            model,
            visible_reversed,
            config,
            true,
            &reversed_choice.candidate_id,
            sample_seed,
        )?,
        evaluate_suffix(
            model,
            hidden_reversed,
            config,
            false,
            &reversed_choice.candidate_id,
            sample_seed,
        )?,
    ];
    Ok(json!({
        "status":"completed",
        "checks":checks,
        "prefix_fingerprints":prefix_fingerprints,
        "receipt_audit_out_of_band":receipt_audit,
        "accept_candidate_support":{"visible_forward":support_visible_forward,"hidden_forward":support_hidden_forward,"visible_reversed":support_visible_reversed,"hidden_reversed":support_hidden_reversed},
        "sample_seed":sample_seed,
        "conditions":conditions,
    }))
}

fn output_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
        "../../docs/evidence/cognitive_learning_diagnostics_2026-12-06/run3/feedback-decision-step48-v1",
    )
}

fn score_output_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
        "../../docs/evidence/cognitive_learning_diagnostics_2026-12-06/run3/feedback-score-step48-vs80-v1",
    )
}

fn write_report(report: &Value) -> Result<PathBuf, String> {
    let path = output_dir().join("feedback-decision-diagnostic.json");
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .map_err(|error| {
            format!(
                "refusing to overwrite feedback report {}: {error}",
                path.display()
            )
        })?;
    file.write_all(&serde_json::to_vec_pretty(report).map_err(|error| error.to_string())?)
        .map_err(|error| error.to_string())?;
    Ok(path)
}

fn checkpoint_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(CHECKPOINT_RELATIVE_PATH)
}

fn score_checkpoint_path(relative_path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(relative_path)
}

fn checkpoint_config_matches(model: &GeneralCraLm, config: Config) -> bool {
    let lm = model.config();
    lm.vocab_size == codec::VOCAB_SIZE
        && lm.width == 32
        && lm.slots == config.slots
        && lm.pair_cap == config.pairs
        && lm.max_tokens == config.context
        && model.round_count() == config.rounds
}

fn expected_train_config(config: Config) -> TrainConfig {
    TrainConfig {
        lr: config.lr,
        beta1: 0.9,
        beta2: 0.95,
        epsilon: 1e-8,
        weight_decay: 0.0,
        max_grad_norm: 1.0,
    }
}

fn trainer_config_matches(trainer: &Trainer, config: Config) -> bool {
    *trainer.config() == expected_train_config(config)
}

fn score_accept_candidate_ids(
    model: &GeneralCraLm,
    prefix: &PrefixFixture,
    feedback_visible: bool,
    world: ConditionalWorld,
) -> Result<Value, String> {
    let c0_action = codec::encode_action(&Action::Accept {
        candidate_id: "c0".into(),
    })?;
    let c1_action = codec::encode_action(&Action::Accept {
        candidate_id: "c1".into(),
    })?;
    let accept_root = *c0_action.first().ok_or("empty Accept codec")?;
    if c1_action.first().copied() != Some(accept_root) {
        return Err("Accept actions do not share the same root token".into());
    }
    let c0_token = *c0_action.get(1).ok_or("Accept codec missing c0 token")?;
    let c1_token = *c1_action.get(1).ok_or("Accept codec missing c1 token")?;

    // Condition on the action-kind token as if it were the already generated
    // prefix. Score only the next candidate-ID token; do not execute an action.
    let conditioned_action_prefix = vec![accept_root];
    let model_outcome = observation_for_model(&prefix.last_outcome, feedback_visible);
    let mask_started = Instant::now();
    let decision = legal_mask::allowed_next_tokens_with_parameters(
        &conditioned_action_prefix,
        &model_outcome.observation,
        &prefix.history,
    )?;
    let mask_seconds = mask_started.elapsed().as_secs_f64();
    let allowed = &decision.allowed_token_ids;
    let c0_legal = allowed.contains(&c0_token);
    let c1_legal = allowed.contains(&c1_token);
    if !c0_legal || !c1_legal || decision.forced || allowed.len() <= 1 {
        return Err(format!(
            "Accept candidate IDs must both remain legal and unforced: c0={c0_legal}, c1={c1_legal}, allowed_count={}",
            allowed.len()
        ));
    }

    let input = [
        prefix.transcript.as_slice(),
        conditioned_action_prefix.as_slice(),
    ]
    .concat();
    if input.len() > model.config().max_tokens {
        return Err("Accept-conditioned prefix exceeds checkpoint context length".into());
    }
    let mut ledger = prefix.ledger.clone();
    let candidate_memory_plan = ledger.plan_prefix(&input, allowed, 0)?;
    let batch = TokenBatch::from_i64(vec![1, input.len()], input.clone(), None)
        .map_err(|error| error.to_string())?;
    let forward_started = Instant::now();
    let forward = model
        .forward_low_memory_with_candidate_memory(&batch, &[candidate_memory_plan], None)
        .map_err(|error| error.to_string())?;
    let forward_seconds = forward_started.elapsed().as_secs_f64();
    let logits = forward.logits().data();
    let row_start = logits
        .len()
        .checked_sub(codec::VOCAB_SIZE)
        .ok_or("candidate-ID forward returned no final logits row")?;
    let row = &logits[row_start..];
    let probabilities =
        masked_probabilities(row, allowed, 1.0).map_err(|error| error.to_string())?;
    let probability_sum = probabilities.iter().sum::<f64>();
    if !probability_sum.is_finite() || (probability_sum - 1.0).abs() > 1e-10 {
        return Err(format!(
            "masked candidate-ID probabilities sum to {probability_sum}"
        ));
    }
    let probability_for = |token_id: i64| -> Result<f64, String> {
        let index = allowed
            .iter()
            .position(|allowed_id| *allowed_id == token_id)
            .ok_or_else(|| format!("candidate token {token_id} missing from legal support"))?;
        Ok(probabilities[index])
    };
    let c0_probability = probability_for(c0_token)?;
    let c1_probability = probability_for(c1_token)?;
    let c0_log_probability =
        masked_log_probability(row, allowed, c0_token, 1.0).map_err(|error| error.to_string())?;
    let c1_log_probability =
        masked_log_probability(row, allowed, c1_token, 1.0).map_err(|error| error.to_string())?;
    let receipt = receipt_choice(&prefix.episode.observe())?;
    let (preferred_log_probability, other_log_probability) = if receipt.candidate_id == "c0" {
        (c0_log_probability, c1_log_probability)
    } else {
        (c1_log_probability, c0_log_probability)
    };
    let preferred_margin = preferred_log_probability - other_log_probability;
    let greedy_candidate = if c0_probability >= c1_probability {
        "c0"
    } else {
        "c1"
    };
    Ok(json!({
        "world":world,
        "feedback_condition":if feedback_visible {"visible_receipt_and_measured_interaction_cost"} else {"hidden_receipt_and_nominal_interaction_cost"},
        "prefix_fingerprint":fingerprint_bytes(&serde_json::to_vec(&input).map_err(|error|error.to_string())?),
        "model_input_token_count":input.len(),
        "model_input_includes_conditioned_accept_root":input.last()==Some(&accept_root),
        "conditioned_action_prefix_token_ids":conditioned_action_prefix,
        "scored_token_is_candidate_id_only":true,
        "candidate_memory_plan_prefix_length_includes_accept_root":input.len(),
        "legal_mask":{"allowed_count":decision.allowed_count,"forced":decision.forced,"candidate_choice_forced":false,"allowed_token_ids":allowed,"c0_token_id":c0_token,"c1_token_id":c1_token,"c0_legal":c0_legal,"c1_legal":c1_legal},
        "full_legal_masked_distribution":allowed.iter().copied().zip(probabilities.iter().copied()).map(|(token_id,probability)| json!({"token_id":token_id,"probability":probability})).collect::<Vec<_>>(),
        "candidate_probabilities":{"c0":c0_probability,"c1":c1_probability},
        "candidate_log_probabilities":{"c0":c0_log_probability,"c1":c1_log_probability},
        "receipt_preferred_candidate_out_of_band":receipt.candidate_id,
        "receipt_preferred_log_probability":preferred_log_probability,
        "other_candidate_log_probability":other_log_probability,
        "receipt_preference_log_probability_margin":preferred_margin,
        "conditional_greedy_candidate_id":greedy_candidate,
        "conditional_greedy_log_probability":if greedy_candidate=="c0" {c0_log_probability} else {c1_log_probability},
        "action_executed":false,
        "finalize_or_success_simulated":false,
        "mask_seconds":mask_seconds,
        "forward_seconds":forward_seconds,
    }))
}

fn score_prefix_pair_checks(
    visible_forward: &PrefixFixture,
    hidden_forward: &PrefixFixture,
    visible_reversed: &PrefixFixture,
    hidden_reversed: &PrefixFixture,
    supports: &[Value; 4],
) -> Result<Value, String> {
    let forward_choice = receipt_choice(&visible_forward.episode.observe())?;
    let reversed_choice = receipt_choice(&visible_reversed.episode.observe())?;
    let initial_inputs_identical = [hidden_forward, visible_reversed, hidden_reversed]
        .iter()
        .all(|fixture| fixture.initial_model_input == visible_forward.initial_model_input);
    let pre_first_receipt_inputs_identical = [hidden_forward, visible_reversed, hidden_reversed]
        .iter()
        .all(|fixture| fixture.pre_first_receipt_input == visible_forward.pre_first_receipt_input);
    let action_tokens_identical = [hidden_forward, visible_reversed, hidden_reversed]
        .iter()
        .all(|fixture| {
            fixture.script_trace.len() == 4
                && visible_forward.script_trace.len() == 4
                && (0..4).all(|index| {
                    fixture.script_trace[index]["action_token_ids"]
                        == visible_forward.script_trace[index]["action_token_ids"]
                })
        });
    let visible_receipt_tokens_present = [
        (visible_forward, &forward_choice),
        (visible_reversed, &reversed_choice),
    ]
    .iter()
    .all(|(fixture, choice)| {
        [
            (2usize, choice.c0_work_token),
            (3usize, choice.c1_work_token),
        ]
        .iter()
        .all(|(trace_index, token)| {
            fixture.transcript.contains(token)
                && fixture.script_trace[*trace_index]["result_token_ids"]
                    .as_array()
                    .is_some_and(|values| values.iter().any(|value| value.as_i64() == Some(*token)))
        })
    });
    let hidden_receipts_removed = [hidden_forward, hidden_reversed].iter().all(|fixture| {
        fixture.transcript == hidden_forward.transcript
            && (2..4).all(|index| {
                fixture.script_trace[index]["public_observation"]["probe_feedback"]
                    .as_array()
                    .is_some_and(Vec::is_empty)
            })
    });
    let hidden_cost_sidechannel_matches = (2..4).all(|index| {
        hidden_forward.script_trace[index]["public_observation"]["budget"]
            ["accumulated_interaction_cost"]
            == hidden_reversed.script_trace[index]["public_observation"]["budget"]
                ["accumulated_interaction_cost"]
    });
    let both_candidate_ids_legal = supports.iter().all(|support| {
        support["c0_legal"].as_bool() == Some(true)
            && support["c1_legal"].as_bool() == Some(true)
            && support["candidate_choice_forced"].as_bool() == Some(false)
    });
    Ok(json!({
        "initial_public_inputs_identical":initial_inputs_identical,
        "pre_first_receipt_inputs_identical":pre_first_receipt_inputs_identical,
        "scripted_prefix_action_tokens_identical":action_tokens_identical,
        "visible_forward_and_reversed_receipts_differ":(forward_choice.c0_work_token,forward_choice.c1_work_token)!=(reversed_choice.c0_work_token,reversed_choice.c1_work_token),
        "receipt_preference_flips_between_worlds":forward_choice.candidate_id!=reversed_choice.candidate_id,
        "both_world_receipts_individually_distinguishable":forward_choice.within_world_distinguishable&&reversed_choice.within_world_distinguishable,
        "visible_receipt_tokens_present_in_model_input":visible_receipt_tokens_present,
        "hidden_prefixes_identical_and_receipts_removed":hidden_receipts_removed,
        "hidden_measured_cost_sidechannel_matches":hidden_cost_sidechannel_matches,
        "both_candidate_ids_legal_and_unforced_for_all_conditions":both_candidate_ids_legal,
        "all_checks_passed":initial_inputs_identical&&pre_first_receipt_inputs_identical&&action_tokens_identical&&visible_receipt_tokens_present&&hidden_receipts_removed&&hidden_cost_sidechannel_matches&&both_candidate_ids_legal&&forward_choice.within_world_distinguishable&&reversed_choice.within_world_distinguishable&&forward_choice.candidate_id!=reversed_choice.candidate_id,
    }))
}

fn load_and_score_checkpoint(
    name: &str,
    relative_path: &str,
    expected_fingerprint: &str,
    expected_step: u64,
    fixtures: &[(&'static str, ConditionalWorld, bool, &PrefixFixture); 4],
    config: Config,
) -> Result<Value, String> {
    let checkpoint_path = score_checkpoint_path(relative_path);
    if !checkpoint_path.is_file() {
        return Err(format!(
            "{name} checkpoint not found: {}",
            checkpoint_path.display()
        ));
    }
    let load_started = Instant::now();
    let trainer = Trainer::load_checkpoint(&checkpoint_path)
        .map_err(|error| format!("cannot load {name} checkpoint: {error}"))?;
    let load_seconds = load_started.elapsed().as_secs_f64();
    let fingerprint = policy_fingerprint(trainer.model());
    let step = trainer.step_count();
    if format!("{fingerprint:016x}") != expected_fingerprint || step != expected_step {
        return Err(format!(
            "{name} checkpoint identity mismatch: fingerprint={fingerprint:016x}, step={step}; expected fingerprint={expected_fingerprint}, step={expected_step}"
        ));
    }
    if !checkpoint_config_matches(trainer.model(), config)
        || !trainer_config_matches(&trainer, config)
    {
        return Err(format!(
            "{name} checkpoint config mismatch: model={:?}, optimizer={:?}",
            trainer.model().config(),
            trainer.config()
        ));
    }
    let score_started = Instant::now();
    let mut conditions = Vec::new();
    for (label, world, visible, fixture) in fixtures {
        let score = score_accept_candidate_ids(trainer.model(), fixture, *visible, *world)?;
        conditions.push(json!({"condition":label,"score":score}));
    }
    let scoring_seconds = score_started.elapsed().as_secs_f64();
    let after_fingerprint = policy_fingerprint(trainer.model());
    if after_fingerprint != fingerprint {
        return Err(format!(
            "read-only {name} scoring changed checkpoint weights"
        ));
    }
    let mut directional = Vec::new();
    for visibility in ["visible", "hidden"] {
        let forward = conditions
            .iter()
            .find(|row| row["condition"] == format!("{visibility}_forward"))
            .ok_or("missing forward candidate score")?;
        let reversed = conditions
            .iter()
            .find(|row| row["condition"] == format!("{visibility}_reversed"))
            .ok_or("missing reversed candidate score")?;
        let forward_margin = forward["score"]["receipt_preference_log_probability_margin"]
            .as_f64()
            .ok_or("missing forward preference margin")?;
        let reversed_margin = reversed["score"]["receipt_preference_log_probability_margin"]
            .as_f64()
            .ok_or("missing reversed preference margin")?;
        directional.push(json!({
            "feedback_condition":visibility,
            "forward_signed_preference_margin":forward_margin,
            "reversed_signed_preference_margin":reversed_margin,
            "mean_two_world_signed_preference_margin":(forward_margin+reversed_margin)/2.0,
            "positive_mean_favors_receipt_preferred_candidate":(forward_margin+reversed_margin)/2.0>0.0,
        }));
    }
    Ok(json!({
        "checkpoint_name":name,
        "checkpoint_path":relative_path,
        "fingerprint":format!("{fingerprint:016x}"),
        "optimizer_step":step,
        "model_config_matches":true,
        "adamw_config_matches":true,
        "read_only_weights_unchanged":true,
        "load_seconds":load_seconds,
        "scoring_seconds":scoring_seconds,
        "conditions":conditions,
        "two_world_direction_summary":directional,
    }))
}

pub(super) fn run_feedback_score() -> Result<(), String> {
    let started = Instant::now();
    let config = diagnostic_config();
    let output_dir = score_output_dir();
    if output_dir.exists() {
        return Err(format!(
            "feedback score output already exists; refusing overwrite: {}",
            output_dir.display()
        ));
    }

    let prefix_started = Instant::now();
    let visible_forward = build_prefix(ConditionalWorld::Forward, true, config)?;
    let hidden_forward = build_prefix(ConditionalWorld::Forward, false, config)?;
    let visible_reversed = build_prefix(ConditionalWorld::Reversed, true, config)?;
    let hidden_reversed = build_prefix(ConditionalWorld::Reversed, false, config)?;
    let prefix_build_seconds = prefix_started.elapsed().as_secs_f64();
    let support_visible_forward = accept_candidate_support(&visible_forward, true)?;
    let support_hidden_forward = accept_candidate_support(&hidden_forward, false)?;
    let support_visible_reversed = accept_candidate_support(&visible_reversed, true)?;
    let support_hidden_reversed = accept_candidate_support(&hidden_reversed, false)?;
    let pair_checks = score_prefix_pair_checks(
        &visible_forward,
        &hidden_forward,
        &visible_reversed,
        &hidden_reversed,
        &[
            support_visible_forward,
            support_hidden_forward,
            support_visible_reversed,
            support_hidden_reversed,
        ],
    )?;
    if pair_checks["all_checks_passed"] != true {
        return Err(format!(
            "paired receipt prefix validation failed: {pair_checks}"
        ));
    }
    let fixtures = [
        (
            "visible_forward",
            ConditionalWorld::Forward,
            true,
            &visible_forward,
        ),
        (
            "hidden_forward",
            ConditionalWorld::Forward,
            false,
            &hidden_forward,
        ),
        (
            "visible_reversed",
            ConditionalWorld::Reversed,
            true,
            &visible_reversed,
        ),
        (
            "hidden_reversed",
            ConditionalWorld::Reversed,
            false,
            &hidden_reversed,
        ),
    ];
    let checkpoints_started = Instant::now();
    let step48 = load_and_score_checkpoint(
        "step48",
        CHECKPOINT_RELATIVE_PATH,
        CHECKPOINT_FINGERPRINT,
        CHECKPOINT_STEP,
        &fixtures,
        config,
    )?;
    let after_feedback = load_and_score_checkpoint(
        "after_feedback_ce_step80",
        AFTER_FEEDBACK_CHECKPOINT_RELATIVE_PATH,
        AFTER_FEEDBACK_FINGERPRINT,
        AFTER_FEEDBACK_STEP,
        &fixtures,
        config,
    )?;
    let checkpoints_wall_seconds = checkpoints_started.elapsed().as_secs_f64();
    let report = json!({
        "schema":"cra-feedback-candidate-score-diagnostic-v1",
        "status":"completed",
        "scope":"read-only conditional candidate-ID scoring on one matched synthetic forward/reversed pair; not a generalization claim",
        "scoring_protocol":{
            "public_prefix":"same four real two-probe prefixes as feedback decision diagnostic; fixed script is harness context, not model behavior",
            "conditioned_action_kind":"Accept root token is appended as already generated/conditioned context; this entry scores only the next candidate-ID token",
            "candidate_memory":"each score uses ledger.plan_prefix over the complete transcript plus conditioned Accept root, exact legal support, and forward_low_memory_with_candidate_memory, matching runner sampling path",
            "distribution":"temperature 1.0 masked softmax over the complete allowed-token support; c0/c1 probabilities and log probabilities are reported",
            "no_action_execution":"candidate IDs are scored conditionally; no candidate is sampled, accepted, finalized, or executed and no post-Accept success is simulated",
            "label":"receipt-preferred candidate is computed out of band from the public quantized work_cost receipt tokens, only to orient signed margins",
            "visibility_caveat":"visible observations bundle real receipt values and measured accumulated interaction cost; this comparison cannot isolate the receipt field from its cost side channel",
            "hidden_condition":"observation_for_model removes receipt values and recomputes interaction cost from nominal fees; the same purified observation is used for the legal mask",
        },
        "pair":{"split":"dev","pair_index":PAIR_INDEX,"family":ConditionalFamily::Complementary,"candidate_set":[{"id":"c0","policy":"Single(A)"},{"id":"c1","policy":"Single(B)"}],"prefix_checks":pair_checks},
        "timing":{"prefix_build_seconds":prefix_build_seconds,"checkpoint_load_and_scoring_seconds":checkpoints_wall_seconds,"total_seconds":started.elapsed().as_secs_f64()},
        "checkpoints":[step48,after_feedback],
        "limitations":["One paired synthetic task and two checkpoints only.","Conditioning on Accept does not establish that the model would sample Accept from the preceding state.","A positive signed margin is a local conditional preference measurement, not proof of autonomous generalization or task-level optimality."]
    });
    fs::create_dir(&output_dir).map_err(|error| {
        format!(
            "cannot exclusively create score output directory {}: {error}",
            output_dir.display()
        )
    })?;
    let path = output_dir.join("feedback-score-diagnostic.json");
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .map_err(|error| {
            format!(
                "refusing to overwrite feedback score report {}: {error}",
                path.display()
            )
        })?;
    file.write_all(&serde_json::to_vec_pretty(&report).map_err(|error| error.to_string())?)
        .map_err(|error| error.to_string())?;
    println!("wrote {}", path.display());
    Ok(())
}

pub(super) fn run_feedback_diagnostic() -> Result<(), String> {
    let started = Instant::now();
    let config = diagnostic_config();
    let output_dir = output_dir();
    if output_dir.exists() {
        return Err(format!(
            "feedback diagnostic output already exists; refusing overwrite: {}",
            output_dir.display()
        ));
    }

    let checkpoint_path = checkpoint_path();
    let checkpoint_load_started = Instant::now();
    let mut trainer = Trainer::load_checkpoint(&checkpoint_path)
        .map_err(|error| format!("cannot load width32 positive-control checkpoint: {error}"))?;
    let checkpoint_load_seconds = checkpoint_load_started.elapsed().as_secs_f64();
    let initial_fingerprint = policy_fingerprint(trainer.model());
    let initial_step = trainer.step_count();
    if format!("{initial_fingerprint:016x}") != CHECKPOINT_FINGERPRINT
        || initial_step != CHECKPOINT_STEP
    {
        return Err(format!(
            "checkpoint identity mismatch: fp={initial_fingerprint}, step={initial_step}"
        ));
    }
    if !checkpoint_config_matches(trainer.model(), config) {
        return Err(format!(
            "checkpoint model config mismatch: {:?}, rounds={}",
            trainer.model().config(),
            trainer.model().round_count()
        ));
    }
    if !trainer_config_matches(&trainer, config) {
        return Err(format!(
            "checkpoint AdamW config mismatch: {:?}",
            trainer.config()
        ));
    }

    let sample_seed = config.seed ^ SAMPLE_SEED;
    let baseline_started = Instant::now();
    let pre_training = evaluate_pair_snapshot(trainer.model(), config, sample_seed)?;
    let pre_training_seconds = baseline_started.elapsed().as_secs_f64();
    let pre_training_fingerprint = policy_fingerprint(trainer.model());
    if pre_training_fingerprint != initial_fingerprint {
        return Err("read-only baseline evaluation changed checkpoint model weights".into());
    }
    if pre_training["status"] != "completed" {
        fs::create_dir(&output_dir).map_err(|error| error.to_string())?;
        let report = json!({
            "schema":"cra-feedback-decision-diagnostic-v1",
            "status":"receipt_not_identifiable",
            "scope":"one matched forward/reversed Complementary pair; not a generalization result",
            "checkpoint":{
                "path":CHECKPOINT_RELATIVE_PATH,
                "expected_fingerprint":CHECKPOINT_FINGERPRINT,
                "loaded_fingerprint":format!("{initial_fingerprint:016x}"),
                "expected_step":CHECKPOINT_STEP,
                "loaded_step":initial_step,
                "model_config_matches":true,
                "load_seconds":checkpoint_load_seconds,
            },
            "pre_training_evaluation":pre_training,
            "training_started":false,
            "pre_training_evaluation_seconds":pre_training_seconds,
            "total_seconds":started.elapsed().as_secs_f64(),
        });
        let path = write_report(&report)?;
        println!("receipt pair not identifiable; wrote {}", path.display());
        return Ok(());
    }

    let data_started = Instant::now();
    let mut training_examples = Vec::new();
    let mut training_labels = Vec::new();
    for world in [ConditionalWorld::Forward, ConditionalWorld::Reversed] {
        let (example, audit) = supervised_example(world, config)?;
        training_labels
            .push(json!({"world_audit_out_of_band":world,"receipt_derived_label":audit}));
        training_examples.push(example);
    }
    let training_data_seconds = data_started.elapsed().as_secs_f64();

    let training_started = Instant::now();
    let mut update_rows = Vec::new();
    for update in 0..TRAIN_UPDATES {
        let report = trainer
            .train_masked_supervised_batch(&training_examples, config.lr)
            .map_err(|error| error.to_string())?;
        if update == 0 || update + 1 == TRAIN_UPDATES {
            update_rows.push(json!({
                "optimizer_step":report.step,
                "episodes":report.episodes,
                "target_tokens":report.target_tokens,
                "grad_norm":report.grad_norm,
                "clipping_scale":report.clipping_scale,
            }));
        }
    }
    let training_seconds = training_started.elapsed().as_secs_f64();
    let trained_fingerprint = policy_fingerprint(trainer.model());
    let trained_step = trainer.step_count();
    let after_checkpoint_path = output_dir.join("after-feedback-ce.cra");
    fs::create_dir(&output_dir).map_err(|error| error.to_string())?;
    let checkpoint_save_started = Instant::now();
    trainer
        .save_checkpoint(&after_checkpoint_path)
        .map_err(|error| error.to_string())?;
    let checkpoint_save_seconds = checkpoint_save_started.elapsed().as_secs_f64();
    let checkpoint_reload_started = Instant::now();
    let reloaded =
        Trainer::load_checkpoint(&after_checkpoint_path).map_err(|error| error.to_string())?;
    let checkpoint_reload_seconds = checkpoint_reload_started.elapsed().as_secs_f64();
    let checkpoint_roundtrip_matches = reloaded.step_count() == trained_step
        && policy_fingerprint(reloaded.model()) == trained_fingerprint
        && checkpoint_config_matches(reloaded.model(), config)
        && trainer_config_matches(&reloaded, config);

    let post_training_started = Instant::now();
    let post_training = evaluate_pair_snapshot(trainer.model(), config, sample_seed)?;
    let post_training_seconds = post_training_started.elapsed().as_secs_f64();
    let same_prefixes_before_after =
        pre_training["prefix_fingerprints"] == post_training["prefix_fingerprints"];
    let same_sample_seed_before_after = pre_training["sample_seed"] == post_training["sample_seed"];
    let same_snapshot_conditions = pre_training["status"] == "completed"
        && post_training["status"] == "completed"
        && same_prefixes_before_after
        && same_sample_seed_before_after
        && pre_training["conditions"].as_array().map(Vec::len) == Some(4)
        && post_training["conditions"].as_array().map(Vec::len) == Some(4);
    let report_status = if same_snapshot_conditions && checkpoint_roundtrip_matches {
        "completed"
    } else {
        "completed_with_failed_consistency_check"
    };
    let report = json!({
        "schema":"cra-feedback-decision-diagnostic-v1",
        "status":report_status,
        "scope":"one paired synthetic CPU task; action-conversion diagnostic only, not a generalization result",
        "pair":{
            "split":"dev",
            "pair_index":PAIR_INDEX,
            "family":ConditionalFamily::Complementary,
            "candidate_set":[{"id":"c0","policy":"Single(A)"},{"id":"c1","policy":"Single(B)"}],
            "scripted_harness_prefix":["Propose(c0, Single(A))","Propose(c1, Single(B))","Probe(c0, public_max_scale)","Probe(c1, public_max_scale)"],
            "scripted_prefix_is_model_behavior":false,
            "evaluation_begins_after_both_receipts":true,
            "visible_condition_includes":"ProbeFeedback values and measured accumulated_interaction_cost; this design does not isolate the receipt field from its cost side channel",
            "hidden_condition":"observation_for_model removes ProbeFeedback and recomputes interaction cost from nominal action/probe charges; the same purified observation feeds action masks and the transcript",
        },
        "checkpoint":{
            "path":CHECKPOINT_RELATIVE_PATH,
            "expected_fingerprint":CHECKPOINT_FINGERPRINT,
            "loaded_fingerprint":format!("{initial_fingerprint:016x}"),
            "expected_step":CHECKPOINT_STEP,
            "loaded_step":initial_step,
            "model_config":{"width":config.width,"slots":config.slots,"pairs":config.pairs,"rounds":config.rounds,"context":config.context,"vocab_size":codec::VOCAB_SIZE},
            "model_config_matches":checkpoint_config_matches(trainer.model(),config),
            "adamw_config_expected":{"lr":config.lr,"beta1":0.9,"beta2":0.95,"epsilon":1e-8,"weight_decay":0.0,"max_grad_norm":1.0},
            "adamw_config_matches":trainer_config_matches(&trainer,config),
            "load_seconds":checkpoint_load_seconds,
            "after_feedback_checkpoint_path":after_checkpoint_path.to_string_lossy(),
            "after_feedback_step":trained_step,
            "after_feedback_fingerprint":format!("{trained_fingerprint:016x}"),
            "after_checkpoint_reload_matches":checkpoint_roundtrip_matches,
            "checkpoint_save_seconds":checkpoint_save_seconds,
            "checkpoint_reload_seconds":checkpoint_reload_seconds,
        },
        "same_prefix_before_after_training":same_snapshot_conditions,
        "pre_training_evaluation_seconds":pre_training_seconds,
        "post_training_evaluation_seconds":post_training_seconds,
        "pre_training_evaluation":pre_training,
        "training":{
            "source":"resume same width32 positive-control checkpoint; labels are generated only by comparing the two candidates' public quantized work_cost receipt tokens",
            "examples":training_labels,
            "updates":TRAIN_UPDATES,
            "batch_episodes":training_examples.len(),
            "target_tokens_per_example":training_examples.iter().map(|example|example.targets.len()).collect::<Vec<_>>(),
            "optimizer_step_start":initial_step,
            "optimizer_step_end":trained_step,
            "learning_rate":config.lr,
            "training_data_generation_seconds":training_data_seconds,
            "training_seconds":training_seconds,
            "update_samples":update_rows,
            "model_input_contains_pair_or_world_metadata":false,
            "offline_oracle_or_final_evaluation_used_for_labels":false,
        },
        "post_training_evaluation":post_training,
        "comparison":{
            "same_model_before_training_as_loaded_checkpoint":pre_training_fingerprint==initial_fingerprint,
            "same_visible_hidden_prefixes_before_and_after":same_prefixes_before_after,
            "same_sample_seed_before_and_after":same_sample_seed_before_after,
            "paired_snapshot_condition_count":4,
        },
        "total_seconds":started.elapsed().as_secs_f64(),
        "limitations":[
            "This uses one matched forward/reversed conditional pair and two receipt-conditioned supervised examples.",
            "The fixed scripted prefix is harness context, not model behavior; only the suffix is sampled.",
            "Visible feedback bundles quantized receipts with measured interaction cost, so it cannot attribute behavior to a receipt field alone.",
            "The out-of-band receipt preference is a local protocol label, not evidence of global task optimality or transfer.",
        ],
    });
    let path = write_report(&report)?;
    println!("wrote {}", path.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cra_general::cognitive_probe::InvalidActionCode;

    fn test_episode() -> cra_general::cognitive_probe::Episode {
        let config = diagnostic_config();
        episode_for_task(
            TaskMode::ConditionalComplement,
            Split::Dev,
            config.seed ^ 0x4645_4544_4241_434b,
            config.seed,
            PAIR_INDEX * 2,
            probe_budget(),
        )
        .expect("test conditional episode")
    }

    fn candidate() -> Candidate {
        Candidate {
            id: "c0".into(),
            policy: CandidatePolicy::Single {
                operation: OperationId::A,
            },
            parents: Vec::new(),
        }
    }

    #[test]
    fn invalid_finalize_is_not_success_but_accept_finalize_is() {
        let mut invalid_episode = test_episode();
        let proposed = invalid_episode.step(Action::Propose {
            candidate: candidate(),
        });
        assert!(matches!(
            proposed.event,
            ActionEvent::CandidateProposed { ref candidate_id } if candidate_id == "c0"
        ));
        let invalid_finalize = invalid_episode.step(Action::Finalize {
            candidate_id: "c0".into(),
        });
        assert!(matches!(
            invalid_finalize.event,
            ActionEvent::Invalid {
                code: InvalidActionCode::FinalizeUnconfirmed
            }
        ));
        assert_eq!(
            finalized_candidate_from_event(&invalid_finalize.event),
            None
        );
        invalid_episode.step(Action::Stop);
        let invalid_outcome = invalid_episode
            .selected_outcome()
            .expect("terminated invalid-finalize episode");
        assert!(invalid_outcome.failure.is_some());
        assert!(!is_successful_finalization(
            finalized_candidate_from_event(&invalid_finalize.event),
            Some(&invalid_outcome),
        ));

        let mut valid_episode = test_episode();
        let proposed = valid_episode.step(Action::Propose {
            candidate: candidate(),
        });
        assert!(matches!(
            proposed.event,
            ActionEvent::CandidateProposed { .. }
        ));
        let scale = valid_episode.observe().legal_operations.scale_domain.max;
        let probed = valid_episode.step(Action::Probe {
            candidate_id: "c0".into(),
            scale,
        });
        assert!(matches!(probed.event, ActionEvent::ProbeObserved { .. }));
        let accepted = valid_episode.step(Action::Accept {
            candidate_id: "c0".into(),
        });
        assert!(matches!(
            accepted.event,
            ActionEvent::CandidateAccepted { .. }
        ));
        let finalized = valid_episode.step(Action::Finalize {
            candidate_id: "c0".into(),
        });
        assert!(matches!(
            finalized.event,
            ActionEvent::Finalized { ref candidate_id } if candidate_id == "c0"
        ));
        let valid_outcome = valid_episode
            .selected_outcome()
            .expect("finalized valid episode");
        assert_eq!(valid_outcome.failure, None);
        assert!(is_successful_finalization(
            finalized_candidate_from_event(&finalized.event),
            Some(&valid_outcome),
        ));
    }
}
