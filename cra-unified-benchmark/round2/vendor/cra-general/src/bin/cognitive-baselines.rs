//! Deterministic, budget-capped non-learning controls for `cognitive-probe`.
//!
//! This binary deliberately keeps decision logic small and inspectable. All
//! proposal and selection decisions use only the public observation and probe
//! receipts. `Episode::evaluate_final` is called after each arm has terminated
//! and is used only to write the offline report.

use std::env;
use std::fs;
use std::process::ExitCode;
use std::time::Instant;

use cra_general::cognitive_probe::{
    Action, ActionEvent, Candidate, CandidatePolicy, Episode, Evaluation, OperationId, ProbeBudget,
    ScenarioFamily, Split, make_episode,
};
use serde::Serialize;

const MAX_ACTIONS: u32 = 15;
const MAX_PROBES: u32 = 5;
const ACTION_COST: f64 = 0.01;
const PROBE_COST: f64 = 0.1;
const HELDOUT_FAMILIES: usize = 3;
const MODEL_DEV_SEED_XOR: u64 = 0x4445_5600_0000_0000;
const MODEL_HELDOUT_SEED_XOR: u64 = 0x4845_4c44_4f55_5400;
const SEED_STRIDE: u64 = 0x9e37_79b9_7f4a_7c15;

#[derive(Debug, Clone)]
struct Config {
    seed: u64,
    seed_count: usize,
    dev_episodes: usize,
    heldout_episodes: usize,
    max_actions: u32,
    max_probes: u32,
    model_report: Option<String>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            seed: 42,
            seed_count: 1,
            dev_episodes: 2,
            heldout_episodes: 3,
            max_actions: MAX_ACTIONS,
            max_probes: MAX_PROBES,
            model_report: None,
        }
    }
}

impl Config {
    fn parse(args: impl IntoIterator<Item = String>) -> Result<Option<Self>, String> {
        let mut config = Self::default();
        let mut args = args.into_iter();
        while let Some(flag) = args.next() {
            if flag == "--help" || flag == "-h" {
                return Ok(None);
            }
            let raw = args
                .next()
                .ok_or_else(|| format!("{flag} requires a value"))?;
            match flag.as_str() {
                "--seed" => config.seed = raw.parse().map_err(|_| "invalid --seed")?,
                "--seed-count" => {
                    config.seed_count = raw.parse().map_err(|_| "invalid --seed-count")?
                }
                "--dev-episodes" => {
                    config.dev_episodes = raw.parse().map_err(|_| "invalid --dev-episodes")?
                }
                "--heldout-episodes" => {
                    config.heldout_episodes =
                        raw.parse().map_err(|_| "invalid --heldout-episodes")?
                }
                "--max-actions" => {
                    config.max_actions = raw.parse().map_err(|_| "invalid --max-actions")?
                }
                "--max-probes" => {
                    config.max_probes = raw.parse().map_err(|_| "invalid --max-probes")?
                }
                "--model-report" => config.model_report = Some(raw),
                _ => return Err(format!("unknown argument {flag}\n{}", usage())),
            }
        }
        if config.seed_count == 0
            || config.seed_count > 64
            || config.dev_episodes == 0
            || config.dev_episodes > 128
            || config.heldout_episodes < HELDOUT_FAMILIES
            || config.heldout_episodes > 128
            || !(4..=MAX_ACTIONS).contains(&config.max_actions)
            || config.max_probes == 0
            || config.max_probes > MAX_PROBES
        {
            return Err(format!(
                "invalid run bounds; heldout needs at least {HELDOUT_FAMILIES} episodes to cover all heldout families; use --help"
            ));
        }
        if config.model_report.is_some() && config.seed_count != 1 {
            return Err(
                "--model-report requires --seed-count 1 so episode keys can be paired exactly"
                    .into(),
            );
        }
        Ok(Some(config))
    }
}

fn usage() -> &'static str {
    "usage: cognitive-baselines [--seed N] [--seed-count N] [--dev-episodes N] [--heldout-episodes N] [--max-actions N] [--max-probes N] [--model-report PATH]\nRuns fixed-single, seeded-random, and bounded-enumeration controls over a declared public policy-catalog subset (not the full policy DSL). Defaults are 15 actions/5 probes; cognitive-policy defaults are 8/3, so pass matching --max-actions/--max-probes and episode counts when using --model-report. Action/probe prices are 0.01/0.1. HeldOut requires at least 3 indices to cover its three families. Model reports using cra-on-policy-cognitive-v1 or cra-general-cognitive-probe-v1 are quality comparisons only; compute costs are reported separately."
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("cognitive-baselines: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let Some(config) = Config::parse(env::args().skip(1))? else {
        println!("{}", usage());
        return Ok(());
    };
    let started = Instant::now();
    let budget = ProbeBudget {
        max_actions: config.max_actions,
        max_probes: config.max_probes,
        action_cost: ACTION_COST,
        probe_cost: PROBE_COST,
    };
    let mut episodes = Vec::new();
    for replicate in 0..config.seed_count {
        let root_seed = config
            .seed
            .wrapping_add((replicate as u64).wrapping_mul(SEED_STRIDE));
        for (split, episode_count, seed_xor) in [
            (Split::Dev, config.dev_episodes, MODEL_DEV_SEED_XOR),
            (
                Split::HeldOut,
                config.heldout_episodes,
                MODEL_HELDOUT_SEED_XOR,
            ),
        ] {
            let split_seed = root_seed ^ seed_xor;
            for index in 0..episode_count {
                for arm in [Arm::Single, Arm::Random, Arm::BoundedEnumeration] {
                    episodes.push(run_episode(
                        arm, split, split_seed, index, replicate, budget,
                    )?);
                }
            }
        }
    }

    let model_group = if let Some(path) = &config.model_report {
        Some(compare_model_report(path, &config, &episodes, budget)?)
    } else {
        None
    };
    let report = serde_json::json!({
        "schema": "cra-general-cognitive-baselines-v1",
        "claim_scope": "deterministic synthetic non-learning controls; not evidence of learned or human-like reasoning",
        "decision_information": "all proposals and choices use only PublicObservation and probe receipts, plus the seeded-random arm's exogenous experiment RNG; hidden family, final workloads, best-fixed score, and oracle are read only by evaluate_final after termination",
        "arms": [
            {"id":"single_a", "description":"one fixed Single(A) candidate; one midpoint probe"},
            {"id":"seeded_random", "description":"seeded sample without replacement from the declared public policy-catalog subset; one common midpoint probe per candidate; choose the lowest observed receipt"},
            {"id":"bounded_enumeration", "description":"systematic prefix of the declared public policy-catalog subset; one common midpoint probe per candidate; choose the lowest observed receipt; action/probe caps limit this subset search"}
        ],
        "run_config": {
            "seed": config.seed,
            "seed_count": config.seed_count,
            "dev_episodes_per_seed": config.dev_episodes,
            "heldout_episodes_per_seed": config.heldout_episodes,
            "max_actions": budget.max_actions,
            "max_probes": budget.max_probes,
            "heldout_family_coverage": "the first three HeldOut indices cover ReversedCrossover, AdversarialProbeTrap, and HeldOutConditionalSequence; split assignments are unchanged",
            "paired_seed_rule": "each arm receives the same split seed and index; replicate 0 uses the exact cognitive-probe Dev/HeldOut seed derivation",
        },
        "budget": {
            "max_actions": budget.max_actions,
            "max_probes": budget.max_probes,
            "action_cost": budget.action_cost,
            "probe_cost": budget.probe_cost,
            "matching_rule": "same hard action/probe caps and interaction prices for every arm and the cognitive-probe model runner; unused budget is not charged",
        },
        "cost_scope": {
            "task_objective": "policy objective on hidden final workloads, accessed only after episode termination",
            "environment_end_to_end": "task objective plus action/probe interaction cost; this excludes policy-generation CPU, model forward FLOPs, memory traffic, energy, and training",
            "runner_compute": "per-episode process CPU time and elapsed wall time cover episode construction and decisions, stopping before evaluate_final; model reports include their own generation time/token counts; these numbers do not establish matched FLOPs or total compute",
            "offline_scoring_time": "evaluate_final and its terminal oracle/reference calculations are excluded from per-arm episode CPU/wall timers; whole_process_wall_seconds includes them",
            "oracle": "terminal reference field only; never read by any arm's candidate-generation or selection code",
        },
        "summary": summarize(&episodes),
        "episodes": episodes,
        "model_report_comparison": model_group,
        "runtime": {"whole_process_wall_seconds": started.elapsed().as_secs_f64()},
        "statistical_note": "episode rows are paired by seed/split/index; seed-level rows are the independent replication unit. One seed is descriptive only; use multiple seeds and report seed-level intervals before making general claims.",
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&report).map_err(|error| error.to_string())?
    );
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Arm {
    Single,
    Random,
    BoundedEnumeration,
}

impl Arm {
    fn id(self) -> &'static str {
        match self {
            Self::Single => "single_a",
            Self::Random => "seeded_random",
            Self::BoundedEnumeration => "bounded_enumeration",
        }
    }
}

#[derive(Debug, Serialize)]
struct EpisodeRow {
    arm: Arm,
    split: Split,
    seed: u64,
    index: usize,
    replicate: usize,
    family: ScenarioFamily,
    action_budget_max: u32,
    probe_budget_max: u32,
    candidate_count: usize,
    candidate_policies: Vec<CandidatePolicy>,
    selected_candidate_id: String,
    actions_used: u32,
    probes_used: u32,
    successful_probes: u32,
    invalid_actions: u32,
    duplicate_actions: u32,
    policy_error: Option<String>,
    interaction_cost: f64,
    policy_objective: f64,
    best_fixed_objective: f64,
    improvement_over_best_fixed: f64,
    end_to_end_objective: f64,
    oracle_objective_terminal_reference: f64,
    oracle_regret_terminal_reference: f64,
    failure: Option<cra_general::cognitive_probe::EvaluationFailure>,
    process_cpu_seconds: Option<f64>,
    runner_elapsed_wall_seconds: f64,
    evaluation: Evaluation,
}

fn run_episode(
    arm: Arm,
    split: Split,
    seed: u64,
    index: usize,
    replicate: usize,
    budget: ProbeBudget,
) -> Result<EpisodeRow, String> {
    let wall_started = Instant::now();
    let cpu_started = process_cpu_seconds();
    let mut episode =
        make_episode(split, seed, index, budget).map_err(|error| error.to_string())?;
    let mut proposed_policies = Vec::new();
    let policy_error = match arm {
        Arm::Single => run_single_a(&mut episode, &mut proposed_policies),
        Arm::Random => run_feedback_search(&mut episode, &mut proposed_policies, true, seed, index),
        Arm::BoundedEnumeration => {
            run_feedback_search(&mut episode, &mut proposed_policies, false, seed, index)
        }
    }
    .err()
    .map(|error| format!("{} {split:?} seed={seed} index={index}: {error}", arm.id()));
    if !episode.is_terminal() {
        // Internal policy errors remain a scored harness failure instead of
        // silently dropping this assigned task from the report denominator.
        episode.abort();
    }
    let cpu_finished = process_cpu_seconds();
    let cpu_seconds = cpu_started
        .zip(cpu_finished)
        .map(|(start, end)| (end - start).max(0.0));
    let wall_seconds = wall_started.elapsed().as_secs_f64();
    let evaluation = episode
        .evaluate_final()
        .map_err(|error| error.to_string())?;
    let final_observation = episode.observe();
    Ok(EpisodeRow {
        arm,
        split,
        seed,
        index,
        replicate,
        family: evaluation.family,
        action_budget_max: final_observation.budget.max_actions,
        probe_budget_max: final_observation.budget.max_probes,
        candidate_count: evaluation.candidates.len(),
        candidate_policies: proposed_policies,
        selected_candidate_id: evaluation.selected_candidate_id.clone(),
        actions_used: evaluation.actions_used,
        probes_used: evaluation.probes_used,
        successful_probes: evaluation.successful_probes,
        invalid_actions: evaluation.invalid_actions,
        duplicate_actions: evaluation.duplicate_actions,
        policy_error,
        interaction_cost: evaluation.interaction_cost,
        policy_objective: evaluation.policy_objective,
        best_fixed_objective: evaluation.best_fixed_objective,
        improvement_over_best_fixed: evaluation.improvement_over_best_fixed,
        end_to_end_objective: evaluation.end_to_end_objective,
        oracle_objective_terminal_reference: evaluation.oracle_objective,
        oracle_regret_terminal_reference: evaluation.oracle_regret,
        failure: evaluation.failure,
        process_cpu_seconds: cpu_seconds,
        runner_elapsed_wall_seconds: wall_seconds,
        evaluation,
    })
}

fn run_single_a(episode: &mut Episode, policies: &mut Vec<CandidatePolicy>) -> Result<(), String> {
    let policy = CandidatePolicy::Single {
        operation: OperationId::A,
    };
    let candidate = Candidate {
        id: "c0".into(),
        policy: policy.clone(),
        parents: Vec::new(),
    };
    policies.push(policy);
    checked_step(episode, Action::Propose { candidate }, |event| {
        matches!(event, ActionEvent::CandidateProposed { .. })
    })?;
    let scale = midpoint(episode);
    checked_step(
        episode,
        Action::Probe {
            candidate_id: "c0".into(),
            scale,
        },
        |event| matches!(event, ActionEvent::ProbeObserved { .. }),
    )?;
    finish_candidate(episode, "c0")
}

fn run_feedback_search(
    episode: &mut Episode,
    proposed_policies: &mut Vec<CandidatePolicy>,
    randomize: bool,
    seed: u64,
    index: usize,
) -> Result<(), String> {
    let mut catalog = public_policy_catalog(episode);
    if randomize {
        deterministic_shuffle(&mut catalog, seed ^ (index as u64).rotate_left(31));
    }
    let available_by_actions = episode.observe().budget.max_actions.saturating_sub(2) / 2;
    let proposal_limit = usize::try_from(
        episode
            .observe()
            .budget
            .max_probes
            .min(available_by_actions)
            .min(8),
    )
    .unwrap_or(0)
    .min(catalog.len());
    let scale = midpoint(episode);
    let mut observed_scores = Vec::<(String, f64)>::with_capacity(proposal_limit);
    for (ordinal, policy) in catalog.into_iter().take(proposal_limit).enumerate() {
        let id = format!("c{ordinal}");
        let candidate = Candidate {
            id: id.clone(),
            policy: policy.clone(),
            parents: Vec::new(),
        };
        proposed_policies.push(policy);
        checked_step(episode, Action::Propose { candidate }, |event| {
            matches!(event, ActionEvent::CandidateProposed { .. })
        })?;
        checked_step(
            episode,
            Action::Probe {
                candidate_id: id.clone(),
                scale,
            },
            |event| matches!(event, ActionEvent::ProbeObserved { .. }),
        )?;
        let receipt = episode
            .observe()
            .probe_feedback
            .iter()
            .find(|feedback| feedback.candidate_id == id && feedback.scale == scale)
            .ok_or_else(|| format!("missing public probe receipt for {id}"))?;
        observed_scores.push((id, receipt.objective_cost));
    }
    let selected = observed_scores
        .into_iter()
        .min_by(|left, right| {
            left.1
                .total_cmp(&right.1)
                .then_with(|| left.0.cmp(&right.0))
        })
        .map(|(id, _)| id)
        .ok_or("no public probe feedback available for selection")?;
    finish_candidate(episode, &selected)
}

fn finish_candidate(episode: &mut Episode, candidate_id: &str) -> Result<(), String> {
    checked_step(
        episode,
        Action::Accept {
            candidate_id: candidate_id.to_owned(),
        },
        |event| matches!(event, ActionEvent::CandidateAccepted { .. }),
    )?;
    checked_step(
        episode,
        Action::Finalize {
            candidate_id: candidate_id.to_owned(),
        },
        |event| matches!(event, ActionEvent::Finalized { .. }),
    )?;
    Ok(())
}

fn checked_step(
    episode: &mut Episode,
    action: Action,
    accepted: impl FnOnce(&ActionEvent) -> bool,
) -> Result<(), String> {
    let outcome = episode.step(action);
    if accepted(&outcome.event) {
        Ok(())
    } else {
        Err(format!(
            "unexpected public action event {:?}",
            outcome.event
        ))
    }
}

fn midpoint(episode: &Episode) -> u32 {
    let domain = episode.observe().legal_operations.scale_domain;
    domain.min + (domain.max - domain.min) / 2
}

/// A small public grammar, not a teacher trajectory. It is shared by the
/// randomized and bounded-enumeration controls and never consults scores.
fn public_policy_catalog(episode: &Episode) -> Vec<CandidatePolicy> {
    let operations = episode
        .observe()
        .legal_operations
        .operations
        .iter()
        .map(|operation| operation.id)
        .collect::<Vec<_>>();
    let domain = episode.observe().legal_operations.scale_domain;
    let threshold = (domain.min + (domain.max - domain.min) / 2).clamp(domain.min, domain.max - 1);
    let mut catalog = operations
        .iter()
        .copied()
        .map(|operation| CandidatePolicy::Single { operation })
        .collect::<Vec<_>>();
    let pairs = [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)];
    for (first, second) in pairs {
        let (Some(first), Some(second)) = (operations.get(first), operations.get(second)) else {
            continue;
        };
        if first != second {
            catalog.push(CandidatePolicy::Sequence {
                first: *first,
                second: *second,
            });
        }
    }
    for &below in &operations {
        for &at_or_above in &operations {
            if below != at_or_above {
                catalog.push(CandidatePolicy::ByScale {
                    threshold,
                    below,
                    at_or_above,
                });
            }
        }
    }
    catalog
}

fn deterministic_shuffle<T>(items: &mut [T], seed: u64) {
    let mut state = seed;
    for index in (1..items.len()).rev() {
        state = mix64(state);
        let selected = (state as usize) % (index + 1);
        items.swap(index, selected);
    }
}

fn mix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn summarize(episodes: &[EpisodeRow]) -> serde_json::Value {
    let mut totals = Vec::<(Arm, Split, Vec<&EpisodeRow>)>::new();
    for episode in episodes {
        if let Some((_, _, rows)) = totals
            .iter_mut()
            .find(|(arm, split, _)| *arm == episode.arm && *split == episode.split)
        {
            rows.push(episode);
        } else {
            totals.push((episode.arm, episode.split, vec![episode]));
        }
    }
    let mut groups = Vec::new();
    for (arm, split, rows) in totals {
        let denominator = rows.len();
        let failure_count = rows.iter().filter(|row| row.failure.is_some()).count();
        let mean = |value: fn(&EpisodeRow) -> f64| {
            if denominator == 0 {
                None
            } else {
                Some(rows.iter().map(|row| value(row)).sum::<f64>() / denominator as f64)
            }
        };
        let mean_cpu = |value: fn(&EpisodeRow) -> Option<f64>| {
            let available = rows.iter().filter_map(|row| value(row)).collect::<Vec<_>>();
            if available.is_empty() {
                None
            } else {
                Some(available.iter().sum::<f64>() / available.len() as f64)
            }
        };
        let by_seed = (0..rows.iter().map(|row| row.replicate).max().unwrap_or(0) + 1)
            .map(|replicate| {
                let selected = rows
                    .iter()
                    .copied()
                    .filter(|row| row.replicate == replicate)
                    .collect::<Vec<_>>();
                let n = selected.len();
                let seed_mean = |value: fn(&EpisodeRow) -> f64| {
                    if n == 0 {
                        None
                    } else {
                        Some(selected.iter().map(|row| value(row)).sum::<f64>() / n as f64)
                    }
                };
                let seed_mean_cpu = |value: fn(&EpisodeRow) -> Option<f64>| {
                    let available = selected
                        .iter()
                        .filter_map(|row| value(row))
                        .collect::<Vec<_>>();
                    if available.is_empty() {
                        None
                    } else {
                        Some(available.iter().sum::<f64>() / available.len() as f64)
                    }
                };
                serde_json::json!({
                    "replicate": replicate,
                    "assigned_episodes": n,
                    "mean_end_to_end_objective_all_assigned": seed_mean(|row| row.end_to_end_objective),
                    "mean_policy_objective_all_assigned": seed_mean(|row| row.policy_objective),
                    "mean_interaction_cost": seed_mean(|row| row.interaction_cost),
                    "mean_process_cpu_seconds": seed_mean_cpu(|row| row.process_cpu_seconds),
                    "process_cpu_time_sample_count": selected.iter().filter(|row| row.process_cpu_seconds.is_some()).count(),
                })
            })
            .collect::<Vec<_>>();
        groups.push(serde_json::json!({
            "arm": arm,
            "split": split,
            "assigned_episodes": denominator,
            "failed_episodes": failure_count,
            "all_assigned_mean_denominator": denominator,
            "mean_policy_objective_all_assigned": mean(|row| row.policy_objective),
            "mean_interaction_cost": mean(|row| row.interaction_cost),
            "mean_end_to_end_objective_all_assigned": mean(|row| row.end_to_end_objective),
            "mean_improvement_over_best_fixed": mean(|row| row.improvement_over_best_fixed),
            "mean_actions_used": mean(|row| row.actions_used as f64),
            "mean_probes_used": mean(|row| row.probes_used as f64),
            "mean_candidate_count": mean(|row| row.candidate_count as f64),
            "mean_process_cpu_seconds": mean_cpu(|row| row.process_cpu_seconds),
            "process_cpu_time_sample_count": rows.iter().filter(|row| row.process_cpu_seconds.is_some()).count(),
            "mean_runner_elapsed_wall_seconds": mean(|row| row.runner_elapsed_wall_seconds),
            "per_seed_means": by_seed,
        }));
    }
    serde_json::Value::Array(groups)
}

fn compare_model_report(
    path: &str,
    config: &Config,
    baselines: &[EpisodeRow],
    budget: ProbeBudget,
) -> Result<serde_json::Value, String> {
    let content = fs::read_to_string(path)
        .map_err(|error| format!("failed to read model report {path:?}: {error}"))?;
    let report: serde_json::Value = serde_json::from_str(&content)
        .map_err(|error| format!("invalid model report JSON: {error}"))?;
    let schema = report
        .get("schema")
        .and_then(serde_json::Value::as_str)
        .ok_or("model report lacks schema")?;
    let includes_terminal_family = match schema {
        "cra-on-policy-cognitive-v1" => false,
        "cra-general-cognitive-probe-v1" => true,
        _ => return Err(format!("unsupported model report schema {schema:?}")),
    };
    let model_config = report
        .get("run_config")
        .ok_or("model report lacks run_config")?;
    if model_config.get("seed").and_then(serde_json::Value::as_u64) != Some(config.seed)
        || model_config
            .get("dev_episodes")
            .and_then(serde_json::Value::as_u64)
            != Some(config.dev_episodes as u64)
        || model_config
            .get("heldout_episodes")
            .and_then(serde_json::Value::as_u64)
            != Some(config.heldout_episodes as u64)
    {
        return Err(
            "model report seed and Dev/HeldOut episode counts must exactly match this run".into(),
        );
    }
    let model_budget = report.get("budget").ok_or("model report lacks budget")?;
    if model_budget
        .get("max_actions")
        .and_then(serde_json::Value::as_u64)
        != Some(u64::from(budget.max_actions))
        || model_budget
            .get("max_probes")
            .and_then(serde_json::Value::as_u64)
            != Some(u64::from(budget.max_probes))
        || model_budget
            .get("action_cost")
            .and_then(serde_json::Value::as_f64)
            != Some(budget.action_cost)
        || model_budget
            .get("probe_cost")
            .and_then(serde_json::Value::as_f64)
            != Some(budget.probe_cost)
    {
        return Err(
            "model report action/probe caps and interaction costs must exactly match".into(),
        );
    }
    let evaluations = report
        .get("evaluation")
        .ok_or("model report lacks evaluation")?;
    let mut paired = Vec::new();
    for split in [Split::Dev, Split::HeldOut] {
        let key = match split {
            Split::Dev => "dev",
            Split::HeldOut => "heldout",
            Split::Train => unreachable!(),
        };
        let model_episodes = evaluations
            .get(key)
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| format!("model report lacks evaluation.{key}"))?;
        let baseline_split = baselines
            .iter()
            .filter(|row| row.split == split)
            .collect::<Vec<_>>();
        let baseline_keys = baseline_split
            .iter()
            .filter(|row| row.arm == Arm::Single)
            .map(|row| (row.seed, row.index))
            .collect::<Vec<_>>();
        if model_episodes.len() != baseline_keys.len() {
            return Err(format!(
                "model report {key} count {} does not match paired baseline count {}",
                model_episodes.len(),
                baseline_keys.len()
            ));
        }
        let expected_split = serde_json::to_value(split).map_err(|error| error.to_string())?;
        let mut model_keys = std::collections::BTreeSet::new();
        for episode in model_episodes {
            if episode.get("split") != Some(&expected_split) {
                return Err(format!(
                    "model report evaluation.{key} contains a row with the wrong split"
                ));
            }
            let episode_seed = episode
                .get("seed")
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| format!("model report evaluation.{key} row lacks a valid seed"))?;
            let episode_index = episode
                .get("index")
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| format!("model report evaluation.{key} row lacks a valid index"))?;
            if !model_keys.insert((episode_seed, episode_index)) {
                return Err(format!(
                    "model report evaluation.{key} contains duplicate seed/index rows"
                ));
            }
        }
        for (seed, index) in baseline_keys {
            let model_episode = model_episodes
                .iter()
                .find(|episode| {
                    episode.get("seed").and_then(serde_json::Value::as_u64) == Some(seed)
                        && episode.get("index").and_then(serde_json::Value::as_u64)
                            == Some(index as u64)
                })
                .ok_or_else(|| {
                    format!("model report is missing paired {key} seed={seed} index={index}")
                })?;
            let evaluation = model_episode
                .get("evaluation")
                .ok_or("model episode lacks terminal evaluation")?;
            let baseline_row = baseline_split
                .iter()
                .find(|row| row.arm == Arm::Single && row.seed == seed && row.index == index)
                .ok_or_else(|| {
                    format!("baseline is missing paired {key} seed={seed} index={index}")
                })?;
            let family = serde_json::to_value(baseline_row.family)
                .map_err(|error| format!("failed to serialize paired family: {error}"))?;
            if includes_terminal_family && evaluation.get("family") != Some(&family) {
                return Err(format!(
                    "model report {key} seed={seed} index={index} has a family that disagrees with the paired baseline"
                ));
            }
            if let Some(model_family) = evaluation.get("family") {
                if !model_family.is_null() && model_family != &family {
                    return Err(format!(
                        "model report {key} seed={seed} index={index} has a family that disagrees with the paired baseline"
                    ));
                }
            }
            for metric in [
                "policy_objective",
                "interaction_cost",
                "end_to_end_objective",
            ] {
                let value = evaluation
                    .get(metric)
                    .and_then(serde_json::Value::as_f64)
                    .filter(|value| value.is_finite())
                    .ok_or_else(|| {
                        format!("model report {key} seed={seed} index={index} lacks numeric evaluation.{metric}")
                    })?;
                if metric == "interaction_cost" && value < 0.0 {
                    return Err(format!(
                        "model report {key} seed={seed} index={index} has negative interaction cost"
                    ));
                }
            }
            if evaluation.get("failure").is_none() {
                return Err(format!(
                    "model report {key} seed={seed} index={index} lacks evaluation.failure"
                ));
            }
            let generation_seconds = model_episode
                .get("lm_generation_seconds")
                .and_then(serde_json::Value::as_f64)
                .filter(|value| value.is_finite() && *value >= 0.0)
                .ok_or_else(|| {
                    format!("model report {key} seed={seed} index={index} lacks valid lm_generation_seconds")
                })?;
            let generated_tokens = model_episode
                .get("generated_token_count")
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| {
                    format!("model report {key} seed={seed} index={index} lacks valid generated_token_count")
                })?;
            paired.push(serde_json::json!({
                "split": split,
                "seed": seed,
                "index": index,
                "family": family,
                "model_policy_objective": evaluation.get("policy_objective"),
                "model_interaction_cost": evaluation.get("interaction_cost"),
                "model_end_to_end_objective": evaluation.get("end_to_end_objective"),
                "model_failure": evaluation.get("failure"),
                "model_generation_seconds": generation_seconds,
                "model_generated_tokens": generated_tokens,
                "baseline_arms": baseline_split.iter().filter(|row| row.seed == seed && row.index == index).map(|row| serde_json::json!({
                    "arm": row.arm,
                    "policy_objective": row.policy_objective,
                    "interaction_cost": row.interaction_cost,
                    "end_to_end_objective": row.end_to_end_objective,
                    "failure": row.failure,
                    "process_cpu_seconds": row.process_cpu_seconds,
                    "runner_elapsed_wall_seconds": row.runner_elapsed_wall_seconds,
                })).collect::<Vec<_>>(),
            }));
        }
    }
    Ok(serde_json::json!({
        "paired_episode_rows": paired,
        "model_report_schema": schema,
        "family_source": "paired baseline terminal evaluation; model family is cross-checked when its schema includes it",
        "quality_comparison_only": true,
        "compute_matching_claim": false,
        "model_compute_fields": "generation seconds and generated-token counts are copied from the model report; training cost is not represented here",
        "baseline_compute_fields": "process CPU seconds and elapsed wall time are measured by this runner; candidate search is non-learning and does not share the model forward-pass compute path",
    }))
}

#[cfg(unix)]
fn process_cpu_seconds() -> Option<f64> {
    use std::os::raw::{c_int, c_long};

    #[repr(C)]
    struct TimeVal {
        seconds: c_long,
        microseconds: c_long,
    }
    #[repr(C)]
    struct ResourceUsage {
        user: TimeVal,
        system: TimeVal,
        // Linux and Darwin rusage both begin with these two timevals and then
        // a sequence of long fields. The spare tail keeps the caller buffer
        // large enough for the platform structure while reading only time.
        rest: [c_long; 16],
    }
    unsafe extern "C" {
        fn getrusage(who: c_int, usage: *mut ResourceUsage) -> c_int;
    }

    let mut usage = ResourceUsage {
        user: TimeVal {
            seconds: 0,
            microseconds: 0,
        },
        system: TimeVal {
            seconds: 0,
            microseconds: 0,
        },
        rest: [0; 16],
    };
    // RUSAGE_SELF is 0 on supported Unix systems.
    let result = unsafe { getrusage(0, &mut usage) };
    if result != 0 {
        return None;
    }
    let as_seconds = |time: TimeVal| time.seconds as f64 + time.microseconds as f64 / 1_000_000.0;
    Some(as_seconds(usage.user) + as_seconds(usage.system))
}

#[cfg(not(unix))]
fn process_cpu_seconds() -> Option<f64> {
    None
}

#[cfg(test)]
mod tests {
    use super::{
        ACTION_COST, Arm, Config, MAX_ACTIONS, MAX_PROBES, PROBE_COST, compare_model_report,
        public_policy_catalog, run_episode,
    };
    use cra_general::cognitive_probe::Split;
    use std::collections::BTreeSet;

    const ACTIONS_IF_SINGLE: u32 = 4;

    #[test]
    fn all_arms_share_episode_keys_and_the_same_hard_budget() {
        let budget = cra_general::cognitive_probe::ProbeBudget {
            max_actions: MAX_ACTIONS,
            max_probes: MAX_PROBES,
            action_cost: ACTION_COST,
            probe_cost: PROBE_COST,
        };
        let rows = [Arm::Single, Arm::Random, Arm::BoundedEnumeration]
            .into_iter()
            .map(|arm| run_episode(arm, Split::HeldOut, 123, 1, 0, budget).unwrap())
            .collect::<Vec<_>>();
        assert!(rows.iter().all(|row| row.seed == 123 && row.index == 1));
        assert!(rows.iter().all(|row| row.action_budget_max == MAX_ACTIONS));
        assert!(rows.iter().all(|row| row.probe_budget_max == MAX_PROBES));
        assert!(rows.iter().all(|row| row.failure.is_none()));
        assert!(rows.iter().all(|row| row.actions_used <= MAX_ACTIONS));
        assert!(rows.iter().all(|row| row.probes_used <= MAX_PROBES));
        assert_eq!(rows[0].actions_used, ACTIONS_IF_SINGLE);
        assert_eq!(rows[0].probes_used, 1);
        assert_eq!(rows[1].candidate_count, MAX_PROBES as usize);
        assert_eq!(rows[2].candidate_count, MAX_PROBES as usize);
    }

    #[test]
    fn seeded_random_candidate_order_is_reproducible() {
        let budget = cra_general::cognitive_probe::ProbeBudget {
            max_actions: MAX_ACTIONS,
            max_probes: MAX_PROBES,
            action_cost: ACTION_COST,
            probe_cost: PROBE_COST,
        };
        let first = run_episode(Arm::Random, Split::Dev, 456, 0, 0, budget).unwrap();
        let second = run_episode(Arm::Random, Split::Dev, 456, 0, 0, budget).unwrap();
        assert_eq!(first.candidate_policies, second.candidate_policies);
        assert_eq!(first.selected_candidate_id, second.selected_candidate_id);
        assert_eq!(first.policy_objective, second.policy_objective);
        assert_eq!(first.probes_used, second.probes_used);
    }

    #[test]
    fn three_heldout_indices_cover_every_heldout_family() {
        let budget = cra_general::cognitive_probe::ProbeBudget {
            max_actions: MAX_ACTIONS,
            max_probes: MAX_PROBES,
            action_cost: ACTION_COST,
            probe_cost: PROBE_COST,
        };
        let families = (0..3)
            .map(|index| {
                run_episode(Arm::Single, Split::HeldOut, 789, index, 0, budget)
                    .unwrap()
                    .family
            })
            .map(|family| format!("{family:?}"))
            .collect::<BTreeSet<_>>();
        assert_eq!(families.len(), 3);
        assert!(families.contains("ReversedCrossover"));
        assert!(families.contains("AdversarialProbeTrap"));
        assert!(families.contains("HeldOutConditionalSequence"));
    }

    #[test]
    fn public_catalog_contains_single_sequence_and_scale_dispatch_hypotheses() {
        let budget = cra_general::cognitive_probe::ProbeBudget {
            max_actions: MAX_ACTIONS,
            max_probes: MAX_PROBES,
            action_cost: ACTION_COST,
            probe_cost: PROBE_COST,
        };
        let episode =
            cra_general::cognitive_probe::make_episode(Split::Dev, 42, 0, budget).unwrap();
        let policies = public_policy_catalog(&episode);
        assert!(policies.iter().any(|policy| matches!(
            policy,
            cra_general::cognitive_probe::CandidatePolicy::Single { .. }
        )));
        assert!(policies.iter().any(|policy| matches!(
            policy,
            cra_general::cognitive_probe::CandidatePolicy::Sequence { .. }
        )));
        assert!(policies.iter().any(|policy| matches!(
            policy,
            cra_general::cognitive_probe::CandidatePolicy::ByScale { .. }
        )));
    }

    fn paired_fixture() -> (
        Config,
        cra_general::cognitive_probe::ProbeBudget,
        Vec<super::EpisodeRow>,
    ) {
        let config = Config {
            seed: 42,
            seed_count: 1,
            dev_episodes: 1,
            heldout_episodes: 3,
            max_actions: 4,
            max_probes: 1,
            model_report: None,
        };
        let budget = cra_general::cognitive_probe::ProbeBudget {
            max_actions: config.max_actions,
            max_probes: config.max_probes,
            action_cost: ACTION_COST,
            probe_cost: PROBE_COST,
        };
        let mut baselines = Vec::new();
        for (split, count, domain_seed) in [
            (Split::Dev, config.dev_episodes, 0x4445_5600_0000_0000),
            (
                Split::HeldOut,
                config.heldout_episodes,
                0x4845_4c44_4f55_5400,
            ),
        ] {
            let seed = config.seed ^ domain_seed;
            for index in 0..count {
                baselines.push(run_episode(Arm::Single, split, seed, index, 0, budget).unwrap());
            }
        }
        (config, budget, baselines)
    }

    fn paired_model_report(
        schema: &str,
        config: &Config,
        budget: cra_general::cognitive_probe::ProbeBudget,
        baselines: &[super::EpisodeRow],
    ) -> serde_json::Value {
        let rows_for = |split: Split| {
            baselines
                .iter()
                .filter(|row| row.split == split)
                .map(|row| {
                    let mut evaluation = serde_json::json!({
                        "failure": row.failure,
                        "policy_objective": row.policy_objective,
                        "interaction_cost": row.interaction_cost,
                        "end_to_end_objective": row.end_to_end_objective,
                    });
                    if schema == "cra-general-cognitive-probe-v1" {
                        evaluation["family"] = serde_json::to_value(row.family).unwrap();
                    }
                    serde_json::json!({
                        "split": split,
                        "seed": row.seed,
                        "index": row.index,
                        "evaluation": evaluation,
                        "lm_generation_seconds": 0.25,
                        "generated_token_count": 12,
                    })
                })
                .collect::<Vec<_>>()
        };
        serde_json::json!({
            "schema": schema,
            "run_config": {
                "seed": config.seed,
                "dev_episodes": config.dev_episodes,
                "heldout_episodes": config.heldout_episodes,
            },
            "budget": budget,
            "evaluation": {
                "dev": rows_for(Split::Dev),
                "heldout": rows_for(Split::HeldOut),
            },
        })
    }

    fn compare_fixture(
        report: &serde_json::Value,
        config: &Config,
        baselines: &[super::EpisodeRow],
        budget: cra_general::cognitive_probe::ProbeBudget,
    ) -> Result<serde_json::Value, String> {
        use std::time::{SystemTime, UNIX_EPOCH};

        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "cra-cognitive-baseline-{}-{nonce}.json",
            std::process::id()
        ));
        std::fs::write(&path, serde_json::to_vec(report).unwrap()).unwrap();
        let result = compare_model_report(path.to_str().unwrap(), config, baselines, budget);
        let _ = std::fs::remove_file(path);
        result
    }

    #[test]
    fn paired_comparison_accepts_current_and_existing_model_schemas_and_uses_baseline_family() {
        let (config, budget, baselines) = paired_fixture();
        for schema in [
            "cra-on-policy-cognitive-v1",
            "cra-general-cognitive-probe-v1",
        ] {
            let report = paired_model_report(schema, &config, budget, &baselines);
            let comparison = compare_fixture(&report, &config, &baselines, budget).unwrap();
            assert_eq!(comparison["model_report_schema"], schema);
            let rows = comparison["paired_episode_rows"].as_array().unwrap();
            assert_eq!(rows.len(), config.dev_episodes + config.heldout_episodes);
            assert!(rows.iter().all(|row| !row["family"].is_null()));
            assert!(
                rows.iter()
                    .all(|row| row["model_generation_seconds"] == 0.25)
            );
            assert!(rows.iter().all(|row| row["model_generated_tokens"] == 12));
        }
    }

    #[test]
    fn paired_comparison_rejects_wrong_split_missing_costs_and_schema_family_mismatch() {
        let (config, budget, baselines) = paired_fixture();

        let mut wrong_split =
            paired_model_report("cra-on-policy-cognitive-v1", &config, budget, &baselines);
        wrong_split["evaluation"]["dev"][0]["split"] = serde_json::json!("held_out");
        assert!(compare_fixture(&wrong_split, &config, &baselines, budget).is_err());

        let mut missing_cost =
            paired_model_report("cra-on-policy-cognitive-v1", &config, budget, &baselines);
        missing_cost["evaluation"]["dev"][0]
            .as_object_mut()
            .unwrap()
            .remove("lm_generation_seconds");
        assert!(compare_fixture(&missing_cost, &config, &baselines, budget).is_err());

        let mut wrong_family = paired_model_report(
            "cra-general-cognitive-probe-v1",
            &config,
            budget,
            &baselines,
        );
        wrong_family["evaluation"]["heldout"][0]["evaluation"]["family"] =
            serde_json::json!("wrong_family");
        assert!(compare_fixture(&wrong_family, &config, &baselines, budget).is_err());
    }
}
