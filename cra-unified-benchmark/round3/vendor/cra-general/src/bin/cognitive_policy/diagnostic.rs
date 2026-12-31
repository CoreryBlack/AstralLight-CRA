//! Causal training-to-action diagnostic for the existing cognitive-policy
//! runner. This is a child module so it calls the runner's exact rollout,
//! sampler, action codec, legal masks, and candidate-memory implementation.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use cra_general::cognitive_probe::{
    Action, ActionEvent, Candidate, CandidatePolicy, OperationId, ProbeBudget, Split,
};
use cra_general::lm::{GeneralCraLm, TokenBatch};
use cra_general::policy_gradient::{
    PolicyGradientConfig, masked_probabilities, policy_fingerprint,
};
use cra_general::train::{
    CandidateMemoryPolicyEpisode, MaskedSupervisedEpisode, TrainConfig, Trainer,
};
use cra_general::weights::init_lm;
use serde_json::{Value, json};

use super::*;

#[path = "pg_diagnostic.rs"]
mod pg_diagnostic;
#[path = "protocol_generalization.rs"]
mod protocol_generalization;

const DIAGNOSTIC_MAGIC: &str = "--diagnostic";
const DEFAULT_SEED: u64 = 11;
const DEFAULT_FIT_STEPS: usize = 32;
const GREEDY_NLL_TARGET: f64 = 0.10;
const FREE_ROLLOUT_SEEDS: usize = 8;

#[derive(Debug)]
struct DiagnosticArgs {
    seed: u64,
    output: PathBuf,
    max_fit_steps: usize,
    widths: Vec<usize>,
    reproduce_three_stages: bool,
    resume_checkpoint: Option<PathBuf>,
    expected_fingerprint: Option<String>,
    expected_checkpoint_step: Option<u64>,
    eval_every: usize,
}

impl DiagnosticArgs {
    fn parse() -> Result<Self, String> {
        let mut args = std::env::args().skip(1);
        let mut seed = DEFAULT_SEED;
        let mut output = None;
        let mut max_fit_steps = DEFAULT_FIT_STEPS;
        let mut widths = vec![2, 32];
        let mut reproduce_three_stages = true;
        let mut resume_checkpoint = None;
        let mut expected_fingerprint = None;
        let mut expected_checkpoint_step = None;
        let mut eval_every = 1usize;
        while let Some(flag) = args.next() {
            if flag == DIAGNOSTIC_MAGIC {
                continue;
            }
            let value = args
                .next()
                .ok_or_else(|| format!("{flag} requires a value"))?;
            match flag.as_str() {
                "--diagnostic-seed" => {
                    seed = value.parse().map_err(|_| "invalid --diagnostic-seed")?
                }
                "--diagnostic-output" => output = Some(PathBuf::from(value)),
                "--positive-max-steps" => {
                    max_fit_steps = value.parse().map_err(|_| "invalid --positive-max-steps")?
                }
                "--positive-resume-checkpoint" => resume_checkpoint = Some(PathBuf::from(value)),
                "--positive-expected-fingerprint" => expected_fingerprint = Some(value),
                "--positive-expected-step" => {
                    expected_checkpoint_step = Some(
                        value
                            .parse()
                            .map_err(|_| "invalid --positive-expected-step")?,
                    )
                }
                "--positive-eval-every" => {
                    eval_every = value.parse().map_err(|_| "invalid --positive-eval-every")?
                }
                "--positive-widths" => {
                    widths = value
                        .split(',')
                        .map(|part| {
                            part.parse::<usize>()
                                .map_err(|_| "invalid width in --positive-widths".to_owned())
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                }
                "--reproduce-three-stages" => {
                    reproduce_three_stages = match value.as_str() {
                        "on" => true,
                        "off" => false,
                        _ => return Err("--reproduce-three-stages must be on or off".into()),
                    }
                }
                _ => return Err(format!("unknown diagnostic argument {flag}")),
            }
        }
        if max_fit_steps > 512
            || (max_fit_steps == 0 && resume_checkpoint.is_none())
            || widths.is_empty()
            || widths.iter().any(|width| *width != 2 && *width != 32)
            || eval_every == 0
        {
            return Err("diagnostic supports 0..=512 fit steps (zero requires a checkpoint), positive eval intervals, and widths drawn from 2,32".into());
        }
        if resume_checkpoint.is_some() {
            if widths.len() != 1 {
                return Err(
                    "checkpoint evaluation/resume requires exactly one --positive-widths value"
                        .into(),
                );
            }
            if expected_fingerprint.is_none() || expected_checkpoint_step.is_none() {
                return Err("checkpoint evaluation/resume requires --positive-expected-fingerprint and --positive-expected-step".into());
            }
        } else if expected_fingerprint.is_some() || expected_checkpoint_step.is_some() {
            return Err(
                "expected checkpoint identity requires --positive-resume-checkpoint".into(),
            );
        }
        if let Some(fingerprint) = expected_fingerprint.as_deref() {
            if fingerprint.len() != 16 || !fingerprint.bytes().all(|byte| byte.is_ascii_hexdigit())
            {
                return Err("--positive-expected-fingerprint must be 16 hexadecimal digits".into());
            }
        }
        let output = output.ok_or("--diagnostic-output PATH is required")?;
        Ok(Self {
            seed,
            output,
            max_fit_steps,
            widths,
            reproduce_three_stages,
            resume_checkpoint,
            expected_fingerprint,
            expected_checkpoint_step,
            eval_every,
        })
    }
}

#[derive(Clone)]
struct FixedPrefix {
    name: &'static str,
    transcript: Vec<i64>,
    observation: cra_general::cognitive_probe::PublicObservation,
    history: legal_mask::PublicHistory,
    ledger: candidate_memory_plan::CandidateMemoryLedger,
    next_action: Action,
}

struct PositiveTrace {
    example: MaskedSupervisedEpisode,
    prefixes: Vec<FixedPrefix>,
    environment_events: Vec<ActionEvent>,
    replay_success: bool,
    final_policy: CandidatePolicy,
    budget: ProbeBudget,
    initial_model_input_tokens: Vec<i64>,
    scenario_seed: u64,
}

fn diagnostic_config(seed: u64, width: usize) -> Result<Config, String> {
    let mut config = Config::default();
    config.task = TaskMode::ConditionalComplement;
    config.seed = seed;
    config.updates = 0;
    config.episodes_per_update = 4;
    config.dev_episodes = 0;
    config.heldout_episodes = 0;
    config.width = width;
    config.slots = 2;
    config.pairs = 2;
    config.rounds = 2;
    config.context = 384;
    config.max_action_tokens = 16;
    config.max_actions = 15;
    config.train_max_probes = 6;
    config.eval_max_probes = 6;
    config.lr = 0.001;
    config.reasoning_token_cost = 0.00001;
    config.probe_bonus = 0.0;
    config.feedback_visible = true;
    config.feedback_writeback = false;
    config.candidate_memory = true;
    config.mask = MaskMode::PublicParameters;
    config.baseline = BaselineMode::LeaveOneOut;
    Ok(config)
}

fn model_for(config: Config) -> Result<GeneralCraLm, String> {
    let lm_config = LmConfig::new(
        codec::VOCAB_SIZE,
        config.width,
        config.slots,
        config.pairs,
        config.context,
    )
    .map_err(|error| error.to_string())?;
    GeneralCraLm::new_with_rounds(lm_config, init_lm(&lm_config, config.seed), config.rounds)
        .map_err(|error| error.to_string())
}

fn trainer_for(config: Config) -> Result<Trainer, String> {
    Trainer::new(
        model_for(config)?,
        TrainConfig {
            lr: config.lr,
            beta1: 0.9,
            beta2: 0.95,
            epsilon: 1e-8,
            weight_decay: 0.0,
            max_grad_norm: 1.0,
        },
    )
    .map_err(|error| error.to_string())
}

fn initialize_trace(seed: u64, config: Config) -> Result<PositiveTrace, String> {
    let budget = ProbeBudget {
        max_actions: config.max_actions,
        max_probes: config.train_max_probes,
        action_cost: 0.01,
        probe_cost: 0.1,
    };
    let scenario_seed = seed ^ 0x4445_5600_0000_0000;
    let mut episode = episode_for_task(config.task, Split::Dev, scenario_seed, seed, 0, budget)?;
    let mut transcript = vec![codec::BOS];
    transcript.extend(codec::encode_observation(episode.observe())?);
    transcript.push(codec::ACTION_PROMPT);
    let initial_model_input_tokens = transcript.clone();
    let mut ledger = if config.candidate_memory {
        Some(candidate_memory_plan::CandidateMemoryLedger::new(
            transcript.clone(),
        )?)
    } else {
        None
    };
    let mut history = legal_mask::PublicHistory::default();
    let mut feedback_seen_mask = vec![false; transcript.len()];
    let mut feedback_seen = false;
    let mut feedback_count = 0usize;
    let mut targets = Vec::new();
    let mut trace = Vec::new();
    let mut events = Vec::new();
    let domain = episode.observe().legal_operations.scale_domain;
    let candidate = Candidate {
        id: "c0".into(),
        policy: CandidatePolicy::Single {
            operation: OperationId::A,
        },
        parents: Vec::new(),
    };
    let actions = [
        Action::Propose { candidate },
        Action::Probe {
            candidate_id: "c0".into(),
            scale: domain.min,
        },
        Action::Accept {
            candidate_id: "c0".into(),
        },
        Action::Finalize {
            candidate_id: "c0".into(),
        },
    ];
    let names = [
        ("task_start", 0usize),
        ("candidate_established", 1),
        ("receipt_received", 2),
        ("ready_to_finalize", 3),
    ];
    let mut prefixes = vec![FixedPrefix {
        name: names[0].0,
        transcript: transcript.clone(),
        observation: episode.observe().clone(),
        history: history.clone(),
        ledger: ledger
            .as_ref()
            .ok_or("positive trace requires candidate memory")?
            .clone(),
        next_action: actions[0].clone(),
    }];
    for (index, action) in actions.iter().enumerate() {
        let event = append_demo_action(
            &mut episode,
            action,
            config,
            &mut transcript,
            &mut feedback_seen_mask,
            &mut feedback_seen,
            &mut feedback_count,
            &mut targets,
            true,
            &mut history,
            &mut ledger,
            &mut trace,
        )?;
        events.push(event.clone());
        let expected = match index {
            0 if matches!(event, ActionEvent::CandidateProposed { .. }) => true,
            1 if matches!(event, ActionEvent::ProbeObserved { .. }) => true,
            2 if matches!(event, ActionEvent::CandidateAccepted { .. }) => true,
            3 if matches!(event, ActionEvent::Finalized { .. }) => true,
            _ => false,
        };
        if !expected {
            return Err(format!(
                "deterministic single-policy positive control failed at {:?}: {event:?}",
                action
            ));
        }
        if index < 3 {
            prefixes.push(FixedPrefix {
                name: names[index + 1].0,
                transcript: transcript.clone(),
                observation: episode.observe().clone(),
                history: history.clone(),
                ledger: ledger
                    .as_ref()
                    .ok_or("positive trace requires candidate memory")?
                    .clone(),
                next_action: actions[index + 1].clone(),
            });
        }
    }
    let outcome = episode
        .selected_outcome()
        .map_err(|error| error.to_string())?;
    if outcome.failure.is_some() {
        return Err(format!(
            "positive-control replay should finalize: {:?}",
            outcome.failure
        ));
    }
    let ledger = ledger.ok_or("positive trace lost candidate-memory ledger")?;
    let memory_plan = ledger.full_replay_plan()?;
    let example = MaskedSupervisedEpisode {
        token_ids: transcript,
        targets,
        candidate_memory: Some(memory_plan),
        feedback_seen: None,
    };
    Ok(PositiveTrace {
        example,
        prefixes,
        environment_events: events,
        replay_success: true,
        final_policy: CandidatePolicy::Single {
            operation: OperationId::A,
        },
        budget,
        initial_model_input_tokens,
        scenario_seed,
    })
}

fn next_decision(
    prefix: &[i64],
    observation: &cra_general::cognitive_probe::PublicObservation,
    history: &legal_mask::PublicHistory,
    mask: MaskMode,
) -> Result<legal_mask::AllowedDecision, String> {
    match mask {
        MaskMode::Syntax => {
            let allowed_token_ids = codec::allowed_next_tokens(prefix)?;
            let count = allowed_token_ids.len();
            Ok(legal_mask::AllowedDecision {
                allowed_token_ids,
                syntax_allowed_count: count,
                allowed_count: count,
                pruned_token_count: 0,
                forced: count == 1,
                forced_by_syntax: count == 1,
                forced_by_state_mask: false,
            })
        }
        MaskMode::PublicState => legal_mask::allowed_next_tokens(prefix, observation, history),
        MaskMode::PublicParameters => {
            legal_mask::allowed_next_tokens_with_parameters(prefix, observation, history)
        }
    }
}

fn forward_last(
    model: &GeneralCraLm,
    transcript: &[i64],
    generated: &[i64],
    allowed: &[i64],
    ledger: &mut candidate_memory_plan::CandidateMemoryLedger,
) -> Result<Vec<f64>, String> {
    let input = [transcript, generated].concat();
    let plan = ledger.plan_prefix(&input, allowed, 0)?;
    let batch = TokenBatch::from_i64(vec![1, input.len()], input, None)
        .map_err(|error| error.to_string())?;
    let forward = model
        .forward_low_memory_with_candidate_memory(&batch, &[plan], None)
        .map_err(|error| error.to_string())?;
    let values = forward.logits().data();
    let start = values
        .len()
        .checked_sub(codec::VOCAB_SIZE)
        .ok_or("missing logits row")?;
    Ok(values[start..].to_vec())
}

fn prefix_action_distribution(
    model: &GeneralCraLm,
    point: &FixedPrefix,
    config: Config,
    greedy: bool,
) -> Result<Value, String> {
    let target = codec::encode_action(&point.next_action)?;
    let mut generated = Vec::new();
    let mut ledger = point.ledger.clone();
    let mut token_rows = Vec::new();
    let mut target_log_probability = 0.0;
    let mut target_tokens_allowed = true;
    let mut greedy_tokens = Vec::new();
    for offset in 0..config.max_action_tokens {
        let decision = next_decision(&generated, &point.observation, &point.history, config.mask)?;
        let allowed = &decision.allowed_token_ids;
        let logits = forward_last(model, &point.transcript, &generated, allowed, &mut ledger)?;
        let probabilities =
            masked_probabilities(&logits, allowed, 1.0).map_err(|error| error.to_string())?;
        let expected = target.get(offset).copied();
        let expected_probability = expected.and_then(|token| {
            allowed
                .iter()
                .position(|allowed_token| *allowed_token == token)
                .map(|index| probabilities[index])
        });
        if expected.is_some() && expected_probability.is_none() {
            target_tokens_allowed = false;
        }
        if let Some(probability) = expected_probability {
            target_log_probability += probability.ln();
        }
        let greedy_index = probabilities
            .iter()
            .enumerate()
            .max_by(|left, right| left.1.total_cmp(right.1))
            .map(|(index, _)| index)
            .ok_or("empty masked probability vector")?;
        let selected = if greedy {
            allowed[greedy_index]
        } else {
            expected.unwrap_or(allowed[greedy_index])
        };
        token_rows.push(json!({
            "offset": offset,
            "expected_token_id": expected,
            "expected_probability": expected_probability,
            "expected_nll": expected_probability.map(|probability| -probability.ln()),
            "allowed_count": allowed.len(),
            "forced": allowed.len() == 1,
            "full_legal_masked_distribution": allowed.iter().copied().zip(probabilities.iter().copied()).map(|(token, probability)| json!({"token_id":token,"probability":probability})).collect::<Vec<_>>(),
        }));
        if offset < target.len() {
            greedy_tokens.push(allowed[greedy_index]);
        }
        if selected == codec::ACTION_END {
            break;
        }
        generated.push(selected);
    }
    let decoded = codec::decode_action(&greedy_tokens)
        .ok()
        .map(|action| serde_json::to_value(action).unwrap_or(Value::Null));
    let prefix_log_probability = target_log_probability;
    let prefix_nll = -prefix_log_probability;
    Ok(json!({
        "prefix_name": point.name,
        "prefix_conditioning": if greedy { "model_generated_greedy_prefix" } else { "gold_reference_prefix" },
        "expected_action": point.next_action,
        "greedy_action": decoded,
        "greedy_action_token_ids": greedy_tokens,
        "greedy_exact_action_match": codec::decode_action(&greedy_tokens).is_ok_and(|action| action == point.next_action),
        "expected_token_sequence": target,
        "teacher_forced_target_tokens_allowed": target_tokens_allowed,
        "reference_action_log_probability_under_prefix": prefix_log_probability,
        "reference_action_probability_under_prefix": prefix_log_probability.exp(),
        "reference_action_nll_under_prefix": prefix_nll,
        "teacher_forced_action_log_probability": (!greedy).then_some(prefix_log_probability),
        "teacher_forced_action_probability": (!greedy).then_some(prefix_log_probability.exp()),
        "teacher_forced_action_nll": (!greedy).then_some(prefix_nll),
        "token_distributions_conditioned_on_prefix": token_rows,
    }))
}

fn score_trace(
    model: &GeneralCraLm,
    trace: &PositiveTrace,
    config: Config,
) -> Result<Value, String> {
    let prefixes = trace
        .prefixes
        .iter()
        .map(|point| prefix_action_distribution(model, point, config, false))
        .collect::<Result<Vec<_>, _>>()?;
    let greedy = trace
        .prefixes
        .iter()
        .map(|point| prefix_action_distribution(model, point, config, true))
        .collect::<Result<Vec<_>, _>>()?;
    let all_greedy_correct = greedy
        .iter()
        .all(|row| row["greedy_exact_action_match"].as_bool() == Some(true));
    let final_nll = prefixes
        .last()
        .and_then(|row| row["teacher_forced_action_nll"].as_f64());
    Ok(json!({
        "policy_fingerprint":format!("{:016x}",policy_fingerprint(model)),
        "prefix_count":prefixes.len(),
        "prefix_distributions":prefixes,
        "greedy_prefix_continuations":greedy,
        "all_four_gold_prefixes_greedily_continue_with_correct_action":all_greedy_correct,
        "finalize_action_nll":final_nll,
        "stop_condition_met":all_greedy_correct && final_nll.is_some_and(|nll|nll<=GREEDY_NLL_TARGET),
    }))
}

fn parameter_delta(before: &GeneralCraLm, after: &GeneralCraLm) -> Value {
    let mut total_sq = 0.0;
    let mut max_abs = 0.0_f64;
    let mut changed = 0usize;
    let mut total = 0usize;
    let mut tensors = Vec::new();
    for (name, left) in before.weights().iter() {
        let Some(right) = after.weights().tensor(name) else {
            continue;
        };
        let mut tensor_sq = 0.0;
        let mut tensor_max = 0.0_f64;
        let mut tensor_changed = 0usize;
        for (a, b) in left.data().iter().zip(right.data()) {
            let difference = b - a;
            tensor_sq += difference * difference;
            tensor_max = tensor_max.max(difference.abs());
            if difference != 0.0 {
                tensor_changed += 1;
            }
        }
        total_sq += tensor_sq;
        max_abs = max_abs.max(tensor_max);
        changed += tensor_changed;
        total += left.data().len();
        tensors.push(json!({
            "parameter":name,
            "l2_delta":tensor_sq.sqrt(),
            "max_abs_delta":tensor_max,
            "changed_elements":tensor_changed,
            "element_count":left.data().len(),
        }));
    }
    json!({
        "l2_delta":total_sq.sqrt(),
        "max_abs_delta":max_abs,
        "changed_elements":changed,
        "element_count":total,
        "changed_fraction":changed as f64 / total.max(1) as f64,
        "per_parameter":tensors,
    })
}

fn save_and_verify_checkpoint(
    trainer: &Trainer,
    model: &GeneralCraLm,
    path: &Path,
    trace: &PositiveTrace,
    config: Config,
) -> Result<Value, String> {
    trainer
        .save_checkpoint(path)
        .map_err(|error| error.to_string())?;
    let loaded = Trainer::load_checkpoint(path).map_err(|error| error.to_string())?;
    let expected_fingerprint = policy_fingerprint(model);
    let loaded_fingerprint = policy_fingerprint(loaded.model());
    if expected_fingerprint != loaded_fingerprint {
        return Err(format!(
            "checkpoint fingerprint mismatch at {}",
            path.display()
        ));
    }
    let before = score_trace(model, trace, config)?;
    let after = score_trace(loaded.model(), trace, config)?;
    let before_values = collect_distribution_scalars(&before);
    let after_values = collect_distribution_scalars(&after);
    let max_probability_difference = before_values
        .iter()
        .zip(after_values.iter())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f64, f64::max);
    Ok(json!({
        "path":path.display().to_string(),
        "loaded_fingerprint":format!("{loaded_fingerprint:016x}"),
        "same_fingerprint":true,
        "compared_probability_count":before_values.len().min(after_values.len()),
        "max_probability_difference_after_reload":max_probability_difference,
        "probabilities_bitwise_identical":before_values==after_values,
    }))
}

fn collect_distribution_scalars(report: &Value) -> Vec<f64> {
    let mut output = Vec::new();
    for path in ["prefix_distributions", "greedy_prefix_continuations"] {
        if let Some(rows) = report[path].as_array() {
            for row in rows {
                if let Some(tokens) = row["token_distributions_conditioned_on_prefix"].as_array() {
                    for token in tokens {
                        if let Some(distribution) =
                            token["full_legal_masked_distribution"].as_array()
                        {
                            output.extend(
                                distribution
                                    .iter()
                                    .filter_map(|entry| entry["probability"].as_f64()),
                            );
                        }
                    }
                }
            }
        }
    }
    output
}

fn saved_rollouts(
    model: &GeneralCraLm,
    config: Config,
    budget: ProbeBudget,
    seed: u64,
    scenario_seed: u64,
    expected_initial_input: &[i64],
) -> Result<Vec<Value>, String> {
    let mut rows = Vec::new();
    for index in 0..FREE_ROLLOUT_SEEDS {
        let sample_seed = seed ^ 0x5341_4d50_4c45_0000 ^ index as u64;
        let result = rollout(
            model,
            Split::Dev,
            scenario_seed,
            0,
            sample_seed,
            budget,
            config,
            true,
        )?;
        if result.initial_model_input_tokens != expected_initial_input {
            return Err(format!(
                "free rollout sample {index} did not start from the positive-control public input"
            ));
        }
        rows.push(json!({
            "sample_index":index,
            "sample_seed":sample_seed,
            "initial_model_input_matches_positive_trace":result.initial_model_input_tokens==expected_initial_input,
            "failure":result.outcome.failure,
            "selected_policy":result.offline_benefit.as_ref().and_then(|benefit|benefit.selected_policy.clone()),
            "actions_used":result.actions_used,
            "probes_used":result.probes_used,
            "generated_tokens":result.generated_tokens,
            "generation_seconds":result.generation_seconds,
            "trace":result.trace.iter().filter(|row|row.get("parsed_action").is_some()).cloned().collect::<Vec<_>>(),
        }));
    }
    Ok(rows)
}

fn build_main_training_config(seed: u64) -> Config {
    let mut config = Config::default();
    config.task = TaskMode::ConditionalComplement;
    config.demo_mode = DemoMode::Protocol;
    config.demo_episodes = 32;
    config.seed = seed;
    config.updates = 4;
    config.episodes_per_update = 4;
    config.dev_episodes = 0;
    config.heldout_episodes = 8;
    config.width = 2;
    config.slots = 2;
    config.pairs = 2;
    config.rounds = 2;
    config.context = 384;
    config.max_actions = 15;
    config.train_max_probes = 6;
    config.eval_max_probes = 6;
    config.lr = 0.001;
    config.reasoning_token_cost = 0.00001;
    config.probe_bonus = 0.0;
    config.feedback_visible = true;
    config.feedback_writeback = false;
    config.candidate_memory = true;
    config.mask = MaskMode::PublicParameters;
    config.baseline = BaselineMode::LeaveOneOut;
    config
}

fn train_three_stages(seed: u64, output: &Path, trace: &PositiveTrace) -> Result<Value, String> {
    let config = build_main_training_config(seed);
    let stage_dir = output.join("three-stage-checkpoints");
    fs::create_dir_all(&stage_dir).map_err(|error| error.to_string())?;
    let mut trainer = trainer_for(config)?;
    let initial_model = trainer.model().clone();
    let initial_fingerprint = policy_fingerprint(trainer.model());
    let initial_checkpoint = stage_dir.join("initial.cra");
    trainer
        .save_checkpoint(&initial_checkpoint)
        .map_err(|error| error.to_string())?;

    let demo_budget = ProbeBudget {
        max_actions: 15,
        max_probes: 6,
        action_cost: 0.01,
        probe_cost: 0.1,
    };
    let mut examples = Vec::new();
    let mut demo_target_tokens = 0;
    let mut demo_seconds = 0.0;
    for demo_index in 0..config.demo_episodes {
        let scenario_seed = config.seed ^ 0x4445_4d4f_0000_0000 ^ demo_index as u64;
        let generated = random_comparison_demo(config, demo_index, scenario_seed, demo_budget)?;
        demo_target_tokens += generated.target_tokens;
        demo_seconds += generated.environment_seconds;
        if let Some(example) = generated.example {
            examples.push(example);
        }
    }
    let mut ce_updates = Vec::new();
    let mut ce_optimizer_seconds = 0.0;
    for (chunk_index, chunk) in examples.chunks(config.episodes_per_update).enumerate() {
        let started = Instant::now();
        let report = trainer
            .train_masked_supervised_batch(chunk, config.lr)
            .map_err(|error| error.to_string())?;
        let elapsed = started.elapsed().as_secs_f64();
        ce_optimizer_seconds += elapsed;
        ce_updates.push(json!({
            "chunk":chunk_index,
            "episodes":report.episodes,
            "target_tokens":report.target_tokens,
            "grad_norm":report.grad_norm,
            "clipping_scale":report.clipping_scale,
            "step":report.step,
            "seconds":elapsed,
        }));
    }
    let after_demo = trainer.model().clone();
    let demo_fingerprint = policy_fingerprint(trainer.model());
    let demo_checkpoint = stage_dir.join("after-protocol-ce.cra");
    trainer
        .save_checkpoint(&demo_checkpoint)
        .map_err(|error| error.to_string())?;

    let training_budget = ProbeBudget {
        max_actions: config.max_actions,
        max_probes: config.train_max_probes,
        action_cost: 0.01,
        probe_cost: 0.1,
    };
    let mut pg_updates = Vec::new();
    for update in 0..config.updates {
        let pre_update_fingerprint = policy_fingerprint(trainer.model());
        let mut batch = Vec::new();
        let mut candidate_plans = Vec::new();
        let mut training_rows = Vec::new();
        for index in 0..config.episodes_per_update {
            let task_index = update * config.episodes_per_update + index;
            let scenario_seed = config.seed ^ 0x5452_4149_4e00_0000 ^ update as u64;
            let sample_index = task_index / 2;
            let sample_seed =
                config.seed ^ 0x5341_4d50_4c45_0000 ^ ((update as u64) << 32) ^ sample_index as u64;
            let mut result = rollout(
                trainer.model(),
                Split::Train,
                scenario_seed,
                task_index,
                sample_seed,
                training_budget,
                config,
                true,
            )?;
            let bonus = observed_probe_bonus(result.observed_probe_count, config.probe_bonus);
            let reasoning_cost = result.generated_tokens as f64 * config.reasoning_token_cost;
            if let Some(mut policy_episode) = result.policy_episode.take() {
                policy_episode.advantage += bonus - reasoning_cost;
                batch.push(policy_episode);
                candidate_plans.push(
                    result
                        .candidate_memory_plan
                        .clone()
                        .ok_or("training rollout did not retain candidate memory plan")?,
                );
            }
            training_rows.push(json!({
                "task_index":task_index,
                "reward":result.reward,
                "training_return":result.reward+bonus-reasoning_cost,
                "failure":result.outcome.failure,
                "probes_used":result.probes_used,
                "generated_tokens":result.generated_tokens,
                "generation_seconds":result.generation_seconds,
                "trace":result.trace.iter().filter(|row|row.get("parsed_action").is_some()).cloned().collect::<Vec<_>>(),
            }));
        }
        if batch.len() != config.episodes_per_update {
            return Err(format!(
                "reproduction PG batch {} has {} episodes, expected {}",
                update + 1,
                batch.len(),
                config.episodes_per_update
            ));
        }
        let pre_baseline_returns: Vec<f64> =
            batch.iter().map(|episode| episode.advantage).collect();
        apply_batch_baseline(&mut batch, config.baseline)?;
        let trajectories: Vec<_> = batch
            .iter()
            .cloned()
            .zip(candidate_plans)
            .map(|(policy, memory)| CandidateMemoryPolicyEpisode { policy, memory })
            .collect();
        let started = Instant::now();
        let report = trainer
            .train_policy_gradient_batch_with_candidate_memory(
                &trajectories,
                config.lr,
                PolicyGradientConfig::default(),
            )
            .map_err(|error| error.to_string())?;
        pg_updates.push(json!({
            "update":update+1,
            "before_fingerprint":format!("{pre_update_fingerprint:016x}"),
            "after_fingerprint":format!("{:016x}",policy_fingerprint(trainer.model())),
            "episodes":training_rows,
            "pre_baseline_returns":pre_baseline_returns,
            "advantages":batch.iter().map(|episode|episode.advantage).collect::<Vec<_>>(),
            "sampled_tokens":report.sampled_tokens,
            "gradient_norm":report.grad_norm,
            "clipping_scale":report.clipping_scale,
            "step":report.step,
            "seconds":started.elapsed().as_secs_f64(),
        }));
    }
    let after_pg = trainer.model().clone();
    let pg_fingerprint = policy_fingerprint(trainer.model());
    let pg_checkpoint = stage_dir.join("after-policy-gradient.cra");
    trainer
        .save_checkpoint(&pg_checkpoint)
        .map_err(|error| error.to_string())?;
    let roundtrip = json!({
        "initial":save_and_verify_checkpoint(&Trainer::load_checkpoint(&initial_checkpoint).map_err(|error|error.to_string())?,&initial_model,&initial_checkpoint,trace,diagnostic_config(seed,2)?)?,
        "after_protocol_ce":save_and_verify_checkpoint(&Trainer::load_checkpoint(&demo_checkpoint).map_err(|error|error.to_string())?,&after_demo,&demo_checkpoint,trace,diagnostic_config(seed,2)?)?,
        "after_pg":save_and_verify_checkpoint(&Trainer::load_checkpoint(&pg_checkpoint).map_err(|error|error.to_string())?,&after_pg,&pg_checkpoint,trace,diagnostic_config(seed,2)?)?,
    });
    let original_report_path = Path::new("docs/evidence/conditional_complement_2026-12-06/raw")
        .join(format!("protocol_online-seed{seed}.json"));
    let original_report = if original_report_path.exists() {
        let report: Value = serde_json::from_slice(
            &fs::read(&original_report_path).map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        Some(json!({
            "path":original_report_path,
            "initial_fingerprint_matches":report["initial_fingerprint_fnv1a64"].as_str()==Some(&format!("{initial_fingerprint:016x}")),
            "final_fingerprint_matches":report["final_fingerprint_fnv1a64"].as_str()==Some(&format!("{pg_fingerprint:016x}")),
            "report_initial_fingerprint":report["initial_fingerprint_fnv1a64"],
            "reproduced_initial_fingerprint":format!("{initial_fingerprint:016x}"),
            "report_final_fingerprint":report["final_fingerprint_fnv1a64"],
            "reproduced_final_fingerprint":format!("{pg_fingerprint:016x}"),
        }))
    } else {
        None
    };
    let config_eval = diagnostic_config(seed, 2)?;
    let eval_budget = ProbeBudget {
        max_actions: config_eval.max_actions,
        max_probes: config_eval.eval_max_probes,
        action_cost: 0.01,
        probe_cost: 0.1,
    };
    let mut stage_rows = Vec::new();
    for (name, model, previous) in [
        ("cold", &initial_model, None),
        ("after_protocol_ce", &after_demo, Some(&initial_model)),
        ("after_policy_gradient", &after_pg, Some(&after_demo)),
    ] {
        let config = diagnostic_config(seed, 2)?;
        let checkpoint = match name {
            "cold" => &initial_checkpoint,
            "after_protocol_ce" => &demo_checkpoint,
            _ => &pg_checkpoint,
        };
        let loaded = Trainer::load_checkpoint(checkpoint).map_err(|error| error.to_string())?;
        let fixed_prefixes = score_trace(model, trace, config)?;
        let greedy_rollouts = saved_rollouts(
            model,
            config,
            eval_budget,
            seed,
            trace.scenario_seed,
            &trace.initial_model_input_tokens,
        )?;
        let stage_delta = previous.map(|previous| parameter_delta(previous, model));
        stage_rows.push(json!({
            "stage":name,
            "model_fingerprint":format!("{:016x}",policy_fingerprint(model)),
            "checkpoint_fingerprint":format!("{:016x}",policy_fingerprint(loaded.model())),
            "checkpoint_matches_stage":policy_fingerprint(model)==policy_fingerprint(loaded.model()),
            "parameter_delta_from_previous_stage":stage_delta,
            "fixed_prefix_probe":fixed_prefixes,
            "free_sampled_rollouts":greedy_rollouts,
            "free_rollout_successes":greedy_rollouts.iter().filter(|row|row["failure"].is_null()).count(),
        }));
    }
    Ok(json!({
        "seed":seed,
        "reproduction_protocol":{
            "arm":"protocol_online",
            "training_matches_previous_runner":"same width=2/slots=2/pairs=2/rounds=2, seed, init, 32 randomized protocol demonstrations (8 CE chunks), 4 updates ×4 episodes, budgets, mask, candidate-memory, baseline, LR, and proxy cost",
            "initial_fingerprint":format!("{initial_fingerprint:016x}"),
            "after_demo_fingerprint":format!("{demo_fingerprint:016x}"),
            "after_pg_fingerprint":format!("{pg_fingerprint:016x}"),
            "demo_accepted":examples.len(),
            "demo_requested":config.demo_episodes,
            "demo_target_tokens":demo_target_tokens,
            "demo_environment_seconds":demo_seconds,
            "ce_optimizer_seconds":ce_optimizer_seconds,
            "ce_updates":ce_updates,
            "policy_gradient_updates":pg_updates,
            "reference_report_match":original_report,
            "checkpoint_roundtrips":roundtrip,
        },
        "stages_on_same_positive_control_prefixes":stage_rows,
        "normalization_audit":{
            "finding":"No standard LayerNorm or RMSNorm module was found in the inspected CRA core/LM path. The occurrences of inv_sqrt(width) are attention score scaling; this does not imply width is otherwise adequate.",
            "inspected_paths":["crates/cra-general/src/core/build.rs","crates/cra-general/src/core/mod.rs","crates/cra-general/src/lm/mod.rs"],
        }
    }))
}

fn validate_resume_checkpoint(
    trainer: &Trainer,
    config: Config,
    expected_fingerprint: &str,
    expected_step: u64,
    path: &Path,
) -> Result<(), String> {
    let model = trainer.model();
    let lm = model.config();
    if lm.vocab_size != codec::VOCAB_SIZE
        || lm.width != config.width
        || lm.slots != config.slots
        || lm.pair_cap != config.pairs
        || lm.max_tokens != config.context
        || model.layer_count() != 1
        || model.round_count() != config.rounds
    {
        return Err(format!(
            "checkpoint architecture mismatch at {}: expected vocab={}, width={}, slots={}, pairs={}, context={}, layers=1, rounds={}",
            path.display(),
            codec::VOCAB_SIZE,
            config.width,
            config.slots,
            config.pairs,
            config.context,
            config.rounds
        ));
    }
    let expected_train_config = TrainConfig {
        lr: config.lr,
        beta1: 0.9,
        beta2: 0.95,
        epsilon: 1e-8,
        weight_decay: 0.0,
        max_grad_norm: 1.0,
    };
    if trainer.config() != &expected_train_config {
        return Err(format!(
            "checkpoint optimizer configuration mismatch at {}: expected {:?}, found {:?}",
            path.display(),
            expected_train_config,
            trainer.config()
        ));
    }
    if trainer.step_count() != expected_step {
        return Err(format!(
            "checkpoint optimizer step mismatch at {}: expected {}, found {}",
            path.display(),
            expected_step,
            trainer.step_count()
        ));
    }
    let actual_fingerprint = format!("{:016x}", policy_fingerprint(model));
    if !actual_fingerprint.eq_ignore_ascii_case(expected_fingerprint) {
        return Err(format!(
            "checkpoint parameter fingerprint mismatch at {}: expected {}, found {}",
            path.display(),
            expected_fingerprint,
            actual_fingerprint
        ));
    }
    Ok(())
}

fn repeated_fit(
    width: usize,
    seed: u64,
    max_steps: usize,
    eval_every: usize,
    output: &Path,
    resume_checkpoint: Option<&Path>,
    expected_fingerprint: Option<&str>,
    expected_checkpoint_step: Option<u64>,
) -> Result<Value, String> {
    let config = diagnostic_config(seed, width)?;
    let trace = initialize_trace(seed, config)?;
    let mut trainer = if let Some(path) = resume_checkpoint {
        let trainer = Trainer::load_checkpoint(path).map_err(|error| error.to_string())?;
        validate_resume_checkpoint(
            &trainer,
            config,
            expected_fingerprint.ok_or("missing expected checkpoint fingerprint")?,
            expected_checkpoint_step.ok_or("missing expected checkpoint step")?,
            path,
        )?;
        trainer
    } else {
        trainer_for(config)?
    };
    let starting_optimizer_step = trainer.step_count();
    let initial_model = trainer.model().clone();
    let initial_fingerprint = policy_fingerprint(trainer.model());
    let initial_nll = score_trace(trainer.model(), &trace, config)?;
    let fit_dir = output.join(format!("positive-control-width-{width}"));
    fs::create_dir_all(&fit_dir).map_err(|error| error.to_string())?;
    let start_checkpoint_name = if resume_checkpoint.is_some() {
        "resumed-start.cra"
    } else {
        "initial.cra"
    };
    let start_checkpoint_path = fit_dir.join(start_checkpoint_name);
    let start_checkpoint = save_and_verify_checkpoint(
        &trainer,
        trainer.model(),
        &start_checkpoint_path,
        &trace,
        config,
    )?;
    let mut history = Vec::new();
    let mut stop_reason = if max_steps == 0 {
        "pure_evaluation_only"
    } else {
        "maximum_updates_reached"
    };
    let stop_condition_met = initial_nll["stop_condition_met"].as_bool() == Some(true);
    if max_steps > 0 && stop_condition_met {
        stop_reason = "criterion_met_at_resume_start";
    }
    for step in 1..=max_steps {
        if stop_condition_met {
            break;
        }
        let started = Instant::now();
        let report = trainer
            .train_masked_supervised_batch(std::slice::from_ref(&trace.example), config.lr)
            .map_err(|error| error.to_string())?;
        let optimizer_seconds = started.elapsed().as_secs_f64();
        let should_evaluate = report.step as usize % eval_every == 0 || step == max_steps;
        let scored = if should_evaluate {
            Some(score_trace(trainer.model(), &trace, config)?)
        } else {
            None
        };
        let greedy_correct = scored.as_ref().and_then(|value| {
            value["all_four_gold_prefixes_greedily_continue_with_correct_action"].as_bool()
        });
        let finalize_nll = scored
            .as_ref()
            .and_then(|value| value["finalize_action_nll"].as_f64());
        let evaluated_stop_condition = scored
            .as_ref()
            .and_then(|value| value["stop_condition_met"].as_bool())
            .unwrap_or(false);
        history.push(json!({
            "additional_update":step,
            "optimizer_reported_step":report.step,
            "target_tokens":report.target_tokens,
            "gradient_norm":report.grad_norm,
            "clipping_scale":report.clipping_scale,
            "optimizer_seconds":optimizer_seconds,
            "parameter_fingerprint":format!("{:016x}",policy_fingerprint(trainer.model())),
            "all_four_gold_prefix_greedy_actions_correct":greedy_correct,
            "finalize_action_nll":finalize_nll,
            "mean_nonforced_token_nll":scored.as_ref().and_then(mean_nonforced_nll),
            "evaluation_performed":should_evaluate,
            "stop_condition_met":if should_evaluate { Some(evaluated_stop_condition) } else { None },
        }));
        if evaluated_stop_condition {
            stop_reason = "gold_prefix_greedy_actions_correct_and_finalize_nll_at_or_below_0.10";
            break;
        }
    }
    let final_model = trainer.model().clone();
    let final_path = fit_dir.join("after-bounded-ce.cra");
    trainer
        .save_checkpoint(&final_path)
        .map_err(|error| error.to_string())?;
    let final_nll = score_trace(trainer.model(), &trace, config)?;
    let restored = Trainer::load_checkpoint(&final_path).map_err(|error| error.to_string())?;
    let restored_nll = score_trace(restored.model(), &trace, config)?;
    let free_rollouts = saved_rollouts(
        trainer.model(),
        config,
        trace.budget,
        seed ^ 0x4652_4545_0000_0000,
        trace.scenario_seed,
        &trace.initial_model_input_tokens,
    )?;
    Ok(json!({
        "width":width,
        "seed":seed,
        "supervision_scope":"one real, valid Single(A) trajectory in the conditional-complement environment; no task outcome or hidden optimum is a target",
        "trace_seed":seed,
        "checkpoint_resume":resume_checkpoint.map(|path| path.display().to_string()),
        "checkpoint_resume_identity":resume_checkpoint.map(|_| json!({
            "parameter_fingerprint_validated":true,
            "architecture_validated":true,
            "optimizer_configuration_validated":true,
            "optimizer_step_validated":true,
            "seed_link":"trace uses the declared diagnostic seed; expected checkpoint parameter fingerprint is supplied from the seed-matched run2 report",
            "expected_fingerprint":expected_fingerprint,
            "expected_optimizer_step":expected_checkpoint_step,
        })),
        "max_additional_updates":max_steps,
        "eval_every_updates":eval_every,
        "starting_optimizer_step":starting_optimizer_step,
        "ending_optimizer_step":trainer.step_count(),
        "actual_updates":history.len(),
        "stop_reason":stop_reason,
        "stop_condition_met_at_start":initial_nll["stop_condition_met"],
        "stop_condition_met_at_end":final_nll["stop_condition_met"],
        "all_four_gold_prefix_greedy_actions_correct_at_end":final_nll["all_four_gold_prefixes_greedily_continue_with_correct_action"],
        "finalize_action_nll_at_end":final_nll["finalize_action_nll"],
        "checkpoint_roundtrip_at_start":start_checkpoint,
        "free_rollout_success_count":free_rollouts.iter().filter(|row|row["failure"].is_null()).count(),
        "free_rollout_count":free_rollouts.len(),
        "initial_fingerprint":format!("{initial_fingerprint:016x}"),
        "final_fingerprint":format!("{:016x}",policy_fingerprint(&final_model)),
        "parameter_delta":parameter_delta(&initial_model,&final_model),
        "initial_prefix_loss_and_distributions":initial_nll,
        "final_prefix_loss_and_distributions":final_nll,
        "checkpoint_roundtrip_max_probability_difference":probability_difference(&final_nll,&restored_nll),
        "training_curve":history,
        "free_sampled_rollouts":free_rollouts,
        "budget":trace.budget,
        "demo_action_tokens":trace.example.targets.len(),
        "demo_total_transcript_tokens":trace.example.token_ids.len(),
        "environment_events":trace.environment_events,
        "positive_control_replay_success":trace.replay_success,
        "final_policy":trace.final_policy,
    }))
}

fn mean_nonforced_nll(report: &Value) -> Option<f64> {
    let mut values = Vec::new();
    for row in report["prefix_distributions"].as_array()? {
        for token in row["token_distributions_conditioned_on_prefix"].as_array()? {
            if token["forced"].as_bool() == Some(false) {
                if let Some(nll) = token["expected_nll"].as_f64() {
                    values.push(nll);
                }
            }
        }
    }
    (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
}

fn probability_difference(left: &Value, right: &Value) -> f64 {
    collect_distribution_scalars(left)
        .iter()
        .zip(collect_distribution_scalars(right).iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

pub(super) fn run_diagnostic() -> Result<(), String> {
    let args = DiagnosticArgs::parse()?;
    fs::create_dir_all(&args.output).map_err(|error| error.to_string())?;
    let config = diagnostic_config(args.seed, 2)?;
    let positive_trace = initialize_trace(args.seed, config)?;
    let three_stages = if args.reproduce_three_stages {
        Some(train_three_stages(
            args.seed,
            &args.output,
            &positive_trace,
        )?)
    } else {
        None
    };
    let mut positive_controls = Vec::new();
    for width in &args.widths {
        positive_controls.push(repeated_fit(
            *width,
            args.seed,
            args.max_fit_steps,
            args.eval_every,
            &args.output,
            args.resume_checkpoint.as_deref(),
            args.expected_fingerprint.as_deref(),
            args.expected_checkpoint_step,
        )?);
    }
    let report = json!({
        "schema":"cra-cognitive-policy-training-action-diagnostic-v1",
        "diagnostic_scope":"separate supervised protocol positive control, matched cold/demo/PG policy reproduction, and prefix/free-rollout probes; do not infer conditional-complement ability from a protocol fit",
        "three_stage_reproduction":three_stages,
        "single_trajectory_positive_control":{
            "replay_success":positive_trace.replay_success,
            "environment_events":positive_trace.environment_events,
            "candidate":"Single(A)",
            "probe_scale":positive_trace.prefixes[2].observation.probe_feedback.last().map(|receipt|receipt.scale),
            "action_tokens_supervised":positive_trace.example.targets.len(),
            "transcript_tokens":positive_trace.example.token_ids.len(),
            "fits":positive_controls,
        },
        "reward_note":"This module records whether the environment protocol replays legally; parent runner reports reward ranking separately. No action is forced during free rollout.",
    });
    let path = args.output.join("training-action-diagnostic.json");
    fs::write(
        &path,
        serde_json::to_vec_pretty(&report).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    println!("wrote {}", path.display());
    println!(
        "{}",
        serde_json::to_string_pretty(&report).map_err(|error| error.to_string())?
    );
    Ok(())
}

pub(super) fn run_pg_diagnostic() -> Result<(), String> {
    pg_diagnostic::run_pg_diagnostic()
}

pub(super) fn run_protocol_generalization() -> Result<(), String> {
    protocol_generalization::run_protocol_generalization()
}
