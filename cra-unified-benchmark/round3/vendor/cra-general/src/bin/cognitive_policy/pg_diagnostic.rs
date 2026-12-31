//! One on-policy diagnostic update from a frozen single-trace positive-control
//! checkpoint. This deliberately delegates rollout, sampling, action parsing,
//! reward, baseline, and the actual PG update to the parent runner.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use cra_general::policy_gradient::{PolicyGradientConfig, policy_fingerprint};
use cra_general::train::{CandidateMemoryPolicyEpisode, Trainer};
use serde_json::{Value, json};

use super::*;

const DEFAULT_SEED: u64 = 11;
const PG_ROLLOUTS: usize = 4;
const PG_SAMPLE_SEED_DOMAIN: u64 = 0x4652_4545_0000_0000;

#[derive(Debug)]
struct PgDiagnosticArgs {
    seed: u64,
    checkpoint: PathBuf,
    expected_fingerprint: String,
    expected_step: u64,
    output: PathBuf,
}

impl PgDiagnosticArgs {
    fn parse() -> Result<Self, String> {
        let mut args = std::env::args().skip(1);
        let mut seed = DEFAULT_SEED;
        let mut checkpoint = None;
        let mut expected_fingerprint = None;
        let mut expected_step = None;
        let mut output = None;
        while let Some(flag) = args.next() {
            if flag == "--pg-diagnostic" {
                continue;
            }
            let value = args
                .next()
                .ok_or_else(|| format!("{flag} requires a value"))?;
            match flag.as_str() {
                "--pg-diagnostic-seed" => {
                    seed = value.parse().map_err(|_| "invalid --pg-diagnostic-seed")?
                }
                "--pg-diagnostic-checkpoint" => checkpoint = Some(PathBuf::from(value)),
                "--pg-diagnostic-expected-fingerprint" => expected_fingerprint = Some(value),
                "--pg-diagnostic-expected-step" => {
                    expected_step = Some(
                        value
                            .parse()
                            .map_err(|_| "invalid --pg-diagnostic-expected-step")?,
                    )
                }
                "--pg-diagnostic-output" => output = Some(PathBuf::from(value)),
                _ => return Err(format!("unknown PG diagnostic argument {flag}")),
            }
        }
        let expected_fingerprint =
            expected_fingerprint.ok_or("--pg-diagnostic-expected-fingerprint is required")?;
        if expected_fingerprint.len() != 16
            || !expected_fingerprint
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit())
        {
            return Err(
                "--pg-diagnostic-expected-fingerprint must be 16 hexadecimal digits".into(),
            );
        }
        Ok(Self {
            seed,
            checkpoint: checkpoint.ok_or("--pg-diagnostic-checkpoint PATH is required")?,
            expected_fingerprint,
            expected_step: expected_step.ok_or("--pg-diagnostic-expected-step is required")?,
            output: output.ok_or("--pg-diagnostic-output PATH is required")?,
        })
    }
}

fn ensure_fresh_output(output: &Path) -> Result<(), String> {
    for name in [
        "pg-training-action-diagnostic.json",
        "pre-update.cra",
        "post-update.cra",
    ] {
        if output.join(name).exists() {
            return Err(format!(
                "refusing to overwrite existing PG diagnostic artifact {}",
                output.join(name).display()
            ));
        }
    }
    fs::create_dir_all(output).map_err(|error| error.to_string())
}

fn probe_budget(config: Config) -> ProbeBudget {
    ProbeBudget {
        max_actions: config.max_actions,
        max_probes: config.train_max_probes,
        action_cost: 0.01,
        probe_cost: 0.1,
    }
}

fn rollout_seed(seed: u64, index: usize) -> u64 {
    (seed ^ PG_SAMPLE_SEED_DOMAIN) ^ 0x5341_4d50_4c45_0000 ^ index as u64
}

fn rollout_record(
    index: usize,
    sample_seed: u64,
    scenario_seed: u64,
    result: &Rollout,
    initial_input_matches: bool,
    probe_bonus: f64,
    reasoning_cost: f64,
    training_return: f64,
) -> Value {
    json!({
        "sample_index":index,
        "sample_seed":sample_seed,
        "split":"dev",
        "task_index":0,
        "scenario_seed":scenario_seed,
        "initial_observation_fingerprint":result.initial_observation_fingerprint,
        "initial_model_input_matches_gold_task":initial_input_matches,
        "reward":result.reward,
        "probe_bonus":probe_bonus,
        "generated_tokens":result.generated_tokens,
        "reasoning_token_cost_rate":1.0e-5,
        "reasoning_token_cost":reasoning_cost,
        "training_return_before_baseline":training_return,
        "failure":result.outcome.failure,
        "selected_policy_objective":result.outcome.policy_objective,
        "interaction_cost":result.outcome.interaction_cost,
        "objective_with_interaction_cost":result.outcome.objective_with_interaction_cost,
        "observed_probe_count":result.observed_probe_count,
        "actions_used":result.actions_used,
        "probes_used":result.probes_used,
        "probe_work_cost":result.probe_work_cost,
        "sampled_token_count":result.policy_episode.as_ref().map(|episode|episode.sampled_tokens.len()),
        "action_trace":result.trace.iter().filter(|row|row.get("parsed_action").is_some()).cloned().collect::<Vec<_>>(),
        "generation_seconds":result.generation_seconds,
        "environment_step_seconds":result.environment_step_seconds,
    })
}

pub(super) fn run_pg_diagnostic() -> Result<(), String> {
    let args = PgDiagnosticArgs::parse()?;
    ensure_fresh_output(&args.output)?;

    let config = diagnostic_config(args.seed, 32)?;
    let gold_trace = initialize_trace(args.seed, config)?;
    if !gold_trace.replay_success || gold_trace.prefixes.len() != 4 {
        return Err("PG diagnostic requires the four-prefix replayable positive trajectory".into());
    }
    let mut trainer = Trainer::load_checkpoint(&args.checkpoint)
        .map_err(|error| format!("could not load PG source checkpoint: {error}"))?;
    validate_resume_checkpoint(
        &trainer,
        config,
        &args.expected_fingerprint,
        args.expected_step,
        &args.checkpoint,
    )?;
    let start_step = trainer.step_count();
    let pre_model = trainer.model().clone();
    let pre_fingerprint = policy_fingerprint(trainer.model());
    let pre_gold_score = score_trace(trainer.model(), &gold_trace, config)?;
    let pre_checkpoint_path = args.output.join("pre-update.cra");
    let pre_checkpoint_roundtrip = save_and_verify_checkpoint(
        &trainer,
        trainer.model(),
        &pre_checkpoint_path,
        &gold_trace,
        config,
    )?;

    let mut episodes = Vec::with_capacity(PG_ROLLOUTS);
    let mut memory_plans = Vec::with_capacity(PG_ROLLOUTS);
    let mut returns_before_baseline = Vec::with_capacity(PG_ROLLOUTS);
    let mut rollout_rows = Vec::with_capacity(PG_ROLLOUTS);
    let budget = probe_budget(config);
    let mut common_initial_input: Option<Vec<i64>> = None;
    for index in 0..PG_ROLLOUTS {
        let sample_seed = rollout_seed(args.seed, index);
        let result = rollout(
            trainer.model(),
            Split::Dev,
            gold_trace.scenario_seed,
            0,
            sample_seed,
            budget,
            config,
            true,
        )?;
        let initial_matches =
            result.initial_model_input_tokens == gold_trace.initial_model_input_tokens;
        if !initial_matches {
            return Err(format!(
                "PG sample {index} did not use the positive-control initial input"
            ));
        }
        if let Some(previous) = &common_initial_input {
            if previous != &result.initial_model_input_tokens {
                return Err(format!(
                    "PG sample {index} task input diverged from the batch"
                ));
            }
        } else {
            common_initial_input = Some(result.initial_model_input_tokens.clone());
        }
        let probe_bonus = observed_probe_bonus(result.observed_probe_count, config.probe_bonus);
        let reasoning_cost = result.generated_tokens as f64 * config.reasoning_token_cost;
        let training_return = result.reward + probe_bonus - reasoning_cost;
        let mut episode = result
            .policy_episode
            .clone()
            .ok_or_else(|| format!("PG sample {index} produced no sampled policy episode"))?;
        if episode.behavior_policy_fingerprint != pre_fingerprint {
            return Err(format!(
                "PG sample {index} behavior-policy fingerprint differs from the loaded checkpoint"
            ));
        }
        episode.advantage += probe_bonus - reasoning_cost;
        if episode.advantage != training_return {
            return Err(format!(
                "PG sample {index} shaped return differs from the runner's sampled episode"
            ));
        }
        let memory = result
            .candidate_memory_plan
            .clone()
            .ok_or_else(|| format!("PG sample {index} lost its candidate-memory replay plan"))?;
        returns_before_baseline.push(training_return);
        episodes.push(episode);
        memory_plans.push(memory);
        rollout_rows.push(rollout_record(
            index,
            sample_seed,
            gold_trace.scenario_seed,
            &result,
            initial_matches,
            probe_bonus,
            reasoning_cost,
            training_return,
        ));
    }
    if episodes.len() != PG_ROLLOUTS || memory_plans.len() != PG_ROLLOUTS {
        return Err("PG diagnostic did not construct exactly four trajectories".into());
    }

    apply_batch_baseline(&mut episodes, config.baseline)?;
    let advantages_after_leave_one_out: Vec<f64> =
        episodes.iter().map(|episode| episode.advantage).collect();
    let trajectories: Vec<CandidateMemoryPolicyEpisode> = episodes
        .into_iter()
        .zip(memory_plans)
        .map(|(policy, memory)| CandidateMemoryPolicyEpisode { policy, memory })
        .collect();
    let pg_config = PolicyGradientConfig::default();
    let update_started = Instant::now();
    let pg_report = trainer
        .train_policy_gradient_batch_with_candidate_memory(&trajectories, config.lr, pg_config)
        .map_err(|error| format!("runner PG batch update failed: {error}"))?;
    let optimizer_seconds = update_started.elapsed().as_secs_f64();
    let end_step = trainer.step_count();
    if end_step != start_step + 1 {
        return Err(format!(
            "PG diagnostic expected one optimizer update ({} -> {}), got {}",
            start_step,
            start_step + 1,
            end_step
        ));
    }

    let post_model = trainer.model().clone();
    let post_fingerprint = policy_fingerprint(trainer.model());
    let post_gold_score = score_trace(trainer.model(), &gold_trace, config)?;
    let post_checkpoint_path = args.output.join("post-update.cra");
    let post_checkpoint_roundtrip = save_and_verify_checkpoint(
        &trainer,
        trainer.model(),
        &post_checkpoint_path,
        &gold_trace,
        config,
    )?;
    let parameter_delta = parameter_delta(&pre_model, &post_model);
    let returns_exactly_equal = returns_before_baseline
        .first()
        .is_some_and(|first| returns_before_baseline.iter().all(|value| value == first));
    let return_range = returns_before_baseline
        .iter()
        .copied()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), value| {
            (min.min(value), max.max(value))
        });
    let max_abs_advantage = advantages_after_leave_one_out
        .iter()
        .map(|advantage| advantage.abs())
        .fold(0.0_f64, f64::max);
    let parameters_changed = parameter_delta["changed_elements"].as_u64().unwrap_or(0) > 0;
    let report = json!({
        "schema":"cra-cognitive-policy-pg-state-transition-v1",
        "experiment":"one real candidate-memory policy-gradient update from the run3 width32 CE checkpoint; four unforced rollouts use the same conditional-complement Dev task/input and run3's first four sample seeds",
        "source_checkpoint":{
            "path":args.checkpoint,
            "expected_fingerprint":args.expected_fingerprint,
            "loaded_fingerprint":format!("{pre_fingerprint:016x}"),
            "expected_optimizer_step":args.expected_step,
            "loaded_optimizer_step":start_step,
            "architecture_validation":"passed: width32, slots2, pair_cap2, context384, one layer, two shared refinement rounds",
            "optimizer_validation":"passed: lr=.001, beta1=.9, beta2=.95, epsilon=1e-8, weight_decay=0, max_grad_norm=1",
            "seed":args.seed,
            "same_task_scenario_seed":gold_trace.scenario_seed,
        },
        "training_contract":{
            "rollouts":PG_ROLLOUTS,
            "forced_actions":false,
            "split":"dev",
            "task":"conditional-complement",
            "same_task_index":0,
            "same_initial_model_input":true,
            "mask":"public-parameters",
            "candidate_memory":true,
            "feedback_visible":true,
            "feedback_writeback":false,
            "probe_bonus_rate":config.probe_bonus,
            "reasoning_token_cost_rate":config.reasoning_token_cost,
            "baseline":"leave-one-out",
            "leave_one_out_formula":"advantage_i = shaped_return_i - sum_{j != i}(shaped_return_j)/(N-1), applied by the runner's apply_batch_baseline",
            "pg_config_replay_logprob_tolerance":pg_config.replay_logprob_tolerance,
            "learning_rate":config.lr,
            "rollout_seed_formula":"(seed XOR 0x4652454500000000) XOR 0x53414d504c450000 XOR sample_index",
        },
        "rollouts":rollout_rows,
        "returns_before_baseline":returns_before_baseline,
        "leave_one_out_advantages":advantages_after_leave_one_out,
        "reward_equality":{
            "raw_returns_exactly_equal":returns_exactly_equal,
            "minimum_shaped_return":return_range.0,
            "maximum_shaped_return":return_range.1,
            "max_absolute_leave_one_out_advantage":max_abs_advantage,
        },
        "policy_gradient_update":{
            "episodes":pg_report.episodes,
            "sampled_tokens":pg_report.sampled_tokens,
            "mean_advantage_before_update":pg_report.mean_advantage,
            "preclip_gradient_norm":pg_report.grad_norm,
            "clipping_scale":pg_report.clipping_scale,
            "optimizer_step":pg_report.step,
            "optimizer_seconds":optimizer_seconds,
            "fingerprint_before":format!("{pre_fingerprint:016x}"),
            "fingerprint_after":format!("{post_fingerprint:016x}"),
            "parameters_changed":parameters_changed,
            "parameter_delta":parameter_delta,
            "momentum_interpretation":"when returns and leave-one-out advantages are equal/zero, the current PG gradient is zero; with weight_decay=0, any nonzero parameter delta after this single resumed AdamW step is attributable to restored Adam moments (up to floating-point zero residuals), not a new reward contrast",
        },
        "gold_prefixes_before_update":pre_gold_score,
        "gold_prefixes_after_update":post_gold_score,
        "finalize_nll_before":pre_gold_score["finalize_action_nll"],
        "finalize_nll_after":post_gold_score["finalize_action_nll"],
        "checkpoints":{
            "pre_update_path":pre_checkpoint_path,
            "pre_update_roundtrip":pre_checkpoint_roundtrip,
            "post_update_path":post_checkpoint_path,
            "post_update_roundtrip":post_checkpoint_roundtrip,
            "step_before":start_step,
            "step_after":end_step,
        },
    });
    let report_path = args.output.join("pg-training-action-diagnostic.json");
    fs::write(
        &report_path,
        serde_json::to_vec_pretty(&report).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    println!("wrote {}", report_path.display());
    println!(
        "{}",
        serde_json::to_string_pretty(&report).map_err(|error| error.to_string())?
    );
    Ok(())
}
