//! Experimental on-policy CRA candidate/probe/accept action training.
//!
//! All actions are sampled from the Rust LM. The fixed syntax grammar only
//! bounds the token language; it never reads simulator state. Training reward
//! comes from the selected terminal policy, without a teacher or oracle search.
//! This bounded synthetic driver is not evidence of general cognition.

use std::env;
use std::process::ExitCode;
use std::time::Instant;

use cra_general::LmConfig;
use cra_general::Mask;
use cra_general::Tensor;
use cra_general::cognitive_probe::ScaleDomain;
use cra_general::cognitive_probe::{
    Action, ActionEvent, Candidate, CandidatePolicy, OfflineCandidateBenefit, OperationId,
    ProbeBudget, SelectedOutcome, Split, make_episode,
};
use cra_general::cognitive_reward::{
    CONDITIONAL_WORK_REWARD_SCALE, conditional_terminal_reward, legacy_terminal_reward,
};
use cra_general::conditional_env::{ConditionalFamily, ConditionalWorld, make_conditional_episode};
use cra_general::lm::{CandidateMemoryPlan, GeneralCraLm, TokenBatch};
use cra_general::policy_gradient::{
    PolicyEpisode, PolicyGradientConfig, SampledToken, masked_log_probability,
    masked_probabilities, policy_fingerprint,
};
use cra_general::rng::SplitMix64;
use cra_general::train::{
    CandidateMemoryPolicyEpisode, MaskedSupervisedEpisode, MaskedSupervisedReport,
    MaskedSupervisedTarget, TrainConfig, Trainer,
};
use cra_general::weights::init_lm;

#[path = "cognitive_probe/codec.rs"]
#[allow(dead_code)]
mod codec;

#[path = "cognitive_policy/legal_mask.rs"]
mod legal_mask;

#[path = "cognitive_policy/candidate_memory_plan.rs"]
mod candidate_memory_plan;

#[path = "cognitive_policy/feedback_diagnostic.rs"]
mod feedback_diagnostic;

#[path = "cognitive_policy/diagnostic.rs"]
mod diagnostic;

#[derive(Debug, Clone, Copy, serde::Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
enum MaskMode {
    Syntax,
    PublicState,
    PublicParameters,
}

#[derive(Debug, Clone, Copy, serde::Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
enum BaselineMode {
    Zero,
    LeaveOneOut,
}

#[derive(Debug, Clone, Copy, serde::Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
enum TaskMode {
    Legacy,
    ConditionalComplement,
}

#[derive(Debug, Clone, Copy, serde::Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
enum DemoMode {
    Off,
    Protocol,
    Compare,
    ProtocolThenCompare,
}

impl MaskMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Syntax => "syntax",
            Self::PublicState => "public-state",
            Self::PublicParameters => "public-parameters",
        }
    }
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
struct Config {
    task: TaskMode,
    demo_mode: DemoMode,
    demo_episodes: usize,
    eval_feedback_both: bool,
    seed: u64,
    updates: usize,
    episodes_per_update: usize,
    dev_episodes: usize,
    heldout_episodes: usize,
    width: usize,
    slots: usize,
    pairs: usize,
    rounds: usize,
    context: usize,
    max_action_tokens: usize,
    max_actions: u32,
    train_max_probes: u32,
    eval_max_probes: u32,
    lr: f64,
    reasoning_token_cost: f64,
    probe_bonus: f64,
    feedback_visible: bool,
    feedback_writeback: bool,
    candidate_memory: bool,
    mask: MaskMode,
    baseline: BaselineMode,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            task: TaskMode::Legacy,
            demo_mode: DemoMode::Off,
            demo_episodes: 0,
            eval_feedback_both: false,
            seed: 42,
            updates: 1,
            episodes_per_update: 2,
            dev_episodes: 1,
            heldout_episodes: 3,
            width: 4,
            slots: 2,
            pairs: 2,
            rounds: 1,
            context: 192,
            max_action_tokens: 16,
            max_actions: 8,
            train_max_probes: 3,
            eval_max_probes: 3,
            lr: 0.001,
            reasoning_token_cost: 0.0,
            probe_bonus: 0.0,
            feedback_visible: true,
            feedback_writeback: false,
            candidate_memory: false,
            mask: MaskMode::Syntax,
            baseline: BaselineMode::Zero,
        }
    }
}

impl Config {
    fn parse() -> Result<Option<Self>, String> {
        let mut config = Self::default();
        let mut max_actions_set = false;
        let mut context_set = false;
        let mut train_probes_set = false;
        let mut eval_probes_set = false;
        let mut episodes_set = false;
        let mut dev_episodes_set = false;
        let mut heldout_episodes_set = false;
        let mut eval_feedback_set = false;
        let mut args = env::args().skip(1);
        while let Some(flag) = args.next() {
            if flag == "--help" || flag == "-h" {
                return Ok(None);
            }
            let raw = args
                .next()
                .ok_or_else(|| format!("{flag} requires a value"))?;
            match flag.as_str() {
                "--task" => {
                    config.task = match raw.as_str() {
                        "legacy" => TaskMode::Legacy,
                        "conditional-complement" => TaskMode::ConditionalComplement,
                        _ => return Err("--task must be legacy or conditional-complement".into()),
                    }
                }
                "--demo-mode" => {
                    config.demo_mode = match raw.as_str() {
                        "off" => DemoMode::Off,
                        "protocol" => DemoMode::Protocol,
                        "compare" => DemoMode::Compare,
                        "protocol-then-compare" => DemoMode::ProtocolThenCompare,
                        _ => return Err(
                            "--demo-mode must be off, protocol, compare, or protocol-then-compare"
                                .into(),
                        ),
                    }
                }
                "--demo-episodes" => {
                    config.demo_episodes = raw.parse().map_err(|_| "invalid --demo-episodes")?
                }
                "--seed" => config.seed = raw.parse().map_err(|_| "invalid --seed")?,
                "--updates" => config.updates = raw.parse().map_err(|_| "invalid --updates")?,
                "--episodes-per-update" => {
                    config.episodes_per_update =
                        raw.parse().map_err(|_| "invalid --episodes-per-update")?;
                    episodes_set = true;
                }
                "--dev-episodes" => {
                    config.dev_episodes = raw.parse().map_err(|_| "invalid --dev-episodes")?;
                    dev_episodes_set = true;
                }
                "--heldout-episodes" => {
                    config.heldout_episodes =
                        raw.parse().map_err(|_| "invalid --heldout-episodes")?;
                    heldout_episodes_set = true;
                }
                "--width" => config.width = raw.parse().map_err(|_| "invalid --width")?,
                "--slots" => config.slots = raw.parse().map_err(|_| "invalid --slots")?,
                "--pairs" => config.pairs = raw.parse().map_err(|_| "invalid --pairs")?,
                "--rounds" => config.rounds = raw.parse().map_err(|_| "invalid --rounds")?,
                "--context" => {
                    config.context = raw.parse().map_err(|_| "invalid --context")?;
                    context_set = true;
                }
                "--max-action-tokens" => {
                    config.max_action_tokens =
                        raw.parse().map_err(|_| "invalid --max-action-tokens")?
                }
                "--max-actions" => {
                    config.max_actions = raw.parse().map_err(|_| "invalid --max-actions")?;
                    max_actions_set = true;
                }
                "--max-probes" => {
                    let probes = raw.parse().map_err(|_| "invalid --max-probes")?;
                    config.train_max_probes = probes;
                    config.eval_max_probes = probes;
                    train_probes_set = true;
                    eval_probes_set = true;
                }
                "--train-max-probes" => {
                    config.train_max_probes =
                        raw.parse().map_err(|_| "invalid --train-max-probes")?;
                    train_probes_set = true;
                }
                "--eval-max-probes" => {
                    config.eval_max_probes =
                        raw.parse().map_err(|_| "invalid --eval-max-probes")?;
                    eval_probes_set = true;
                }
                "--lr" => config.lr = raw.parse().map_err(|_| "invalid --lr")?,
                "--reasoning-token-cost" => {
                    config.reasoning_token_cost =
                        raw.parse().map_err(|_| "invalid --reasoning-token-cost")?
                }
                "--probe-bonus" => {
                    config.probe_bonus = raw.parse().map_err(|_| "invalid --probe-bonus")?
                }
                "--feedback" => {
                    config.feedback_visible = match raw.as_str() {
                        "visible" => true,
                        "hidden" => false,
                        _ => return Err("--feedback must be visible or hidden".into()),
                    }
                }
                "--eval-feedback" => {
                    config.eval_feedback_both = match raw.as_str() {
                        "match" => false,
                        "both" => true,
                        _ => return Err("--eval-feedback must be match or both".into()),
                    };
                    eval_feedback_set = true;
                }
                "--feedback-writeback" => {
                    config.feedback_writeback = match raw.as_str() {
                        "on" => true,
                        "off" => false,
                        _ => return Err("--feedback-writeback must be on or off".into()),
                    }
                }
                "--candidate-memory" => {
                    config.candidate_memory = match raw.as_str() {
                        "on" => true,
                        "off" => false,
                        _ => return Err("--candidate-memory must be on or off".into()),
                    }
                }
                "--mask" => {
                    config.mask = match raw.as_str() {
                        "syntax" => MaskMode::Syntax,
                        "public-state" => MaskMode::PublicState,
                        "public-parameters" => MaskMode::PublicParameters,
                        _ => {
                            return Err(
                                "--mask must be syntax, public-state, or public-parameters".into(),
                            );
                        }
                    }
                }
                "--baseline" => {
                    config.baseline = match raw.as_str() {
                        "zero" => BaselineMode::Zero,
                        "leave-one-out" => BaselineMode::LeaveOneOut,
                        _ => return Err("--baseline must be zero or leave-one-out".into()),
                    }
                }
                _ => return Err(format!("unknown argument {flag}")),
            }
        }
        if config.task == TaskMode::ConditionalComplement {
            if !episodes_set {
                config.episodes_per_update = 8;
            }
            if !dev_episodes_set {
                config.dev_episodes = 8;
            }
            if !heldout_episodes_set {
                config.heldout_episodes = 8;
            }
            if !max_actions_set {
                config.max_actions = 15;
            }
            if !context_set {
                config.context = 384;
            }
            if !train_probes_set {
                config.train_max_probes = 6;
            }
            if !eval_probes_set {
                config.eval_max_probes = 6;
            }
            if !eval_feedback_set {
                config.eval_feedback_both = true;
            }
        }
        if !(1..=32).contains(&config.width)
            || !(1..=8).contains(&config.slots)
            || !(1..=8).contains(&config.pairs)
            || !(1..=8).contains(&config.rounds)
            || !(32..=512).contains(&config.context)
            || !(1..=16).contains(&config.max_action_tokens)
            || !(1..=15).contains(&config.max_actions)
            || config.train_max_probes > config.max_actions
            || config.eval_max_probes > config.max_actions
            || !(1..=32).contains(&config.episodes_per_update)
            || config.updates > 32
            || config.demo_episodes > 64
            || config.dev_episodes > 32
            || config.heldout_episodes > 32
            || !config.lr.is_finite()
            || config.lr <= 0.0
            || !config.reasoning_token_cost.is_finite()
            || config.reasoning_token_cost < 0.0
            || !config.probe_bonus.is_finite()
            || !(0.0..=1.0).contains(&config.probe_bonus)
            || (config.candidate_memory && config.feedback_writeback)
            || (config.demo_mode == DemoMode::Off && config.demo_episodes != 0)
            || (config.demo_mode != DemoMode::Off
                && (config.demo_episodes == 0 || config.task != TaskMode::ConditionalComplement))
            || (matches!(
                config.demo_mode,
                DemoMode::Compare | DemoMode::ProtocolThenCompare
            ) && !config.feedback_visible)
            || (config.task == TaskMode::ConditionalComplement
                && (config.episodes_per_update % 2 != 0
                    || config.dev_episodes % 2 != 0
                    || config.heldout_episodes % 2 != 0))
        {
            return Err("invalid bounded experiment configuration".into());
        }
        Ok(Some(config))
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("cognitive-policy: {error}");
            ExitCode::FAILURE
        }
    }
}

#[derive(Debug)]
struct Rollout {
    policy_episode: Option<PolicyEpisode>,
    candidate_memory_plan: Option<CandidateMemoryPlan>,
    feedback_seen_mask: Vec<bool>,
    reward: f64,
    observed_probe_count: usize,
    outcome: SelectedOutcome,
    offline_benefit: Option<OfflineCandidateBenefit>,
    offline_evaluation_seconds: f64,
    scale_bucket_scores: Option<Vec<ScaleBucketScore>>,
    initial_observation_fingerprint: String,
    initial_model_input_tokens: Vec<i64>,
    first_action_tokens: Vec<i64>,
    first_action_distribution: Vec<(i64, f64)>,
    transcript_token_ids: Vec<i64>,
    trace: Vec<serde_json::Value>,
    action_decisions: usize,
    generated_tokens: usize,
    generation_seconds: f64,
    mask_seconds: f64,
    environment_step_seconds: f64,
    environment_probe_seconds: f64,
    actions_used: u32,
    probes_used: u32,
    probe_work_cost: f64,
    probe_cpu_wall_ns: Option<u64>,
    probe_cpu_task_wall_ns: Option<u64>,
    probe_cpu_kernel_wall_ns: Option<u64>,
    probe_cpu_work_units: Option<u64>,
    probe_cpu_kernel_work_operations: Option<u64>,
    forced_token_count: usize,
    state_mask_forced_token_count: usize,
    state_mask_pruned_token_count: usize,
    observation_omitted_after_abort: bool,
    max_transcript_tokens: usize,
}

#[derive(Debug, Clone, serde::Serialize)]
struct ScaleBucketScore {
    bucket: &'static str,
    min_scale: u32,
    max_scale: u32,
    workload_count: usize,
    mean_policy_objective: Option<f64>,
    mean_best_fixed_objective: Option<f64>,
    mean_regression_vs_best_fixed: Option<f64>,
    mean_net_regression_after_interaction_cost: Option<f64>,
    mean_policy_cpu_work_operations: Option<f64>,
    mean_policy_cpu_task_wall_ns: Option<f64>,
    mean_policy_cpu_kernel_wall_ns: Option<f64>,
    mean_best_fixed_cpu_work_operations: Option<f64>,
    mean_best_fixed_cpu_task_wall_ns: Option<f64>,
    mean_best_fixed_cpu_kernel_wall_ns: Option<f64>,
}

#[derive(Debug)]
struct DemoBuild {
    example: Option<MaskedSupervisedEpisode>,
    audit: serde_json::Value,
    target_tokens: usize,
    probe_count: usize,
    environment_seconds: f64,
    transcript_tokens: usize,
}

/// Detached inference state is retained across autoregressive and action
/// calls. Training reconstructs the same trajectory from an empty bank on a
/// single tape so gradients can cross public-event transitions.
struct CandidateOnline {
    ledger: candidate_memory_plan::CandidateMemoryLedger,
    bank: Option<Tensor>,
    processed_prefix_len: usize,
}

#[derive(Debug, Clone, serde::Serialize)]
struct TokenMaskTrace {
    position: usize,
    chosen: i64,
    allowed_token_ids: Vec<i64>,
    syntax_allowed_count: usize,
    allowed_count: usize,
    pruned_token_count: usize,
    forced: bool,
    forced_by_syntax: bool,
    forced_by_state_mask: bool,
    mask_seconds: f64,
}

/// Bounded terminal return. The simulator gives zero exploration bonus: the
/// reward depends on the actually selected policy and incurred interaction
/// cost, never on the enumerated optimum or a teacher action.
/// Conservative bound from the public CPU task contract: 255 queries, 64 keys,
/// at most a 16,384-element route profile, 15 actions, and 6 probes. It assumes
/// the worst permitted routed redundant-linear kernel at every confirmation
/// workload and every probe. This is an analytical accounting bound, not a
/// measured hardware-cost claim.
fn conditional_success_objective_upper_bound() -> f64 {
    const MAX_SCALE: f64 = 255.0;
    const KEY_COUNT: f64 = 64.0;
    const ROUTE_PROFILE: f64 = 16_384.0;
    const MAX_ACTIONS: f64 = 15.0;
    const MAX_PROBES: f64 = 6.0;
    const WORK_HORIZON: f64 = 64.0;
    const ACTION_COST: f64 = 0.01;
    const PROBE_COST: f64 = 0.1;

    let max_kernel_work = ROUTE_PROFILE + 1.0 + 2.0 * KEY_COUNT * MAX_SCALE;
    let max_preparation_work =
        KEY_COUNT + (KEY_COUNT - 1.0) * 3.0 + 3.0 * MAX_SCALE + ROUTE_PROFILE;
    let max_probe_work = max_preparation_work + max_kernel_work + MAX_SCALE;
    let max_interaction =
        MAX_ACTIONS * ACTION_COST + MAX_PROBES * (PROBE_COST + max_probe_work / WORK_HORIZON);
    max_kernel_work + max_interaction
}

fn task_reward(outcome: &SelectedOutcome, task: TaskMode) -> f64 {
    if task == TaskMode::Legacy {
        return legacy_terminal_reward(outcome);
    }
    // Conditional CPU work varies by orders of magnitude more than the old
    // analytic costs. Keep a public, monotonic, linear region so the REINFORCE
    // signal does not collapse near zero; the scale is not derived from any
    // hidden baseline or oracle.
    conditional_terminal_reward(outcome)
}

/// A training-only progress signal, independent of measured values and paid
/// at most once per episode. This is an auxiliary objective, not task quality.
fn observed_probe_bonus(count: usize, amount: f64) -> f64 {
    if count > 0 { amount } else { 0.0 }
}

fn conditional_family(pair_index: usize) -> ConditionalFamily {
    match pair_index % 4 {
        0 => ConditionalFamily::Complementary,
        1 => ConditionalFamily::NoComplement,
        2 => ConditionalFamily::HighRoutingCost,
        3 => ConditionalFamily::NoisyComplementary,
        _ => unreachable!("four conditional task families"),
    }
}

fn conditional_scale_domain(seed: u64, pair_index: usize) -> ScaleDomain {
    let maxima = [64, 128, 192, 255];
    let mut rng =
        SplitMix64::new(seed ^ (pair_index as u64).rotate_left(29) ^ 0x5343_414c_4500_0001);
    let max = maxima[(rng.next_u64() as usize) % maxima.len()];
    ScaleDomain { min: 1, max }
}

fn public_deployment_scales(domain: ScaleDomain) -> Vec<u32> {
    let mut scales = vec![domain.min, domain.max];
    let mut scale = 1_u32;
    while scale <= domain.max {
        if scale >= domain.min {
            scales.push(scale);
        }
        let Some(next) = scale.checked_mul(2) else {
            break;
        };
        scale = next;
    }
    scales.sort_unstable();
    scales.dedup();
    scales
}

fn episode_for_task(
    task: TaskMode,
    split: Split,
    seed: u64,
    public_domain_seed: u64,
    index: usize,
    budget: ProbeBudget,
) -> Result<cra_general::cognitive_probe::Episode, String> {
    match task {
        TaskMode::Legacy => {
            make_episode(split, seed, index, budget).map_err(|error| error.to_string())
        }
        TaskMode::ConditionalComplement => {
            let pair_index = index / 2;
            let world = if index % 2 == 0 {
                ConditionalWorld::Forward
            } else {
                ConditionalWorld::Reversed
            };
            make_conditional_episode(
                split,
                seed,
                pair_index,
                budget,
                conditional_family(pair_index),
                world,
                conditional_scale_domain(public_domain_seed, pair_index),
            )
            .map_err(|error| error.to_string())
        }
    }
}

fn conditional_assignment(index: usize) -> Option<(usize, ConditionalFamily, ConditionalWorld)> {
    let pair_index = index / 2;
    let world = if index % 2 == 0 {
        ConditionalWorld::Forward
    } else {
        ConditionalWorld::Reversed
    };
    Some((pair_index, conditional_family(pair_index), world))
}

fn task_episode_metadata(task: TaskMode, index: usize, seed: u64) -> serde_json::Value {
    if task != TaskMode::ConditionalComplement {
        return serde_json::Value::Null;
    }
    let (pair_index, family, world) = conditional_assignment(index).expect("conditional task");
    serde_json::json!({
        "pair_index": pair_index,
        "family": family,
        "world": world,
        "public_scale_domain": conditional_scale_domain(seed, pair_index),
        "public_deployment_scales": public_deployment_scales(conditional_scale_domain(seed, pair_index)),
        "cpu_work_horizon": 64,
        "pairing_note": "out-of-band harness metadata; not encoded in the model observation"
    })
}

fn fingerprint_bytes(bytes: &[u8]) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

fn sum_optional_u64(values: impl Iterator<Item = Option<u64>>) -> Option<u64> {
    let mut total = 0_u64;
    let mut found = false;
    for value in values.flatten() {
        found = true;
        total = total.checked_add(value)?;
    }
    found.then_some(total)
}

fn scale_bucket_scores(
    benefit: &OfflineCandidateBenefit,
    domain: ScaleDomain,
) -> Vec<ScaleBucketScore> {
    let span = domain.max.saturating_sub(domain.min).saturating_add(1);
    let first_width = (span / 3).max(1);
    let second_width = (span / 3).max(1);
    let ranges = [
        (
            "small",
            domain.min,
            domain.min.saturating_add(first_width - 1).min(domain.max),
        ),
        (
            "medium",
            domain.min.saturating_add(first_width).min(domain.max),
            domain
                .min
                .saturating_add(first_width + second_width - 1)
                .min(domain.max),
        ),
        (
            "large",
            domain
                .min
                .saturating_add(first_width + second_width)
                .min(domain.max),
            domain.max,
        ),
    ];
    ranges
        .into_iter()
        .map(|(bucket, min_scale, max_scale)| {
            let rows: Vec<_> = benefit
                .workloads
                .iter()
                .filter(|row| min_scale <= row.scale && row.scale <= max_scale)
                .collect();
            let mean = |value: fn(&cra_general::cognitive_probe::WorkloadScore) -> f64| {
                (!rows.is_empty())
                    .then(|| rows.iter().map(|row| value(row)).sum::<f64>() / rows.len() as f64)
            };
            let mean_optional =
                |value: fn(&cra_general::cognitive_probe::WorkloadScore) -> Option<u64>| {
                    let values: Vec<f64> = rows
                        .iter()
                        .filter_map(|row| value(row).map(|n| n as f64))
                        .collect();
                    (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
                };
            let mean_net_regression = mean(|row| row.regression_vs_best_fixed)
                .map(|value| value + benefit.interaction_cost);
            ScaleBucketScore {
                bucket,
                min_scale,
                max_scale,
                workload_count: rows.len(),
                mean_policy_objective: mean(|row| row.policy_objective),
                mean_best_fixed_objective: mean(|row| row.best_fixed_at_scale),
                mean_regression_vs_best_fixed: mean(|row| row.regression_vs_best_fixed),
                mean_net_regression_after_interaction_cost: mean_net_regression,
                mean_policy_cpu_work_operations: mean_optional(|row| {
                    row.policy_cpu_work_operations
                }),
                mean_policy_cpu_task_wall_ns: mean_optional(|row| row.policy_cpu_wall_ns),
                mean_policy_cpu_kernel_wall_ns: mean_optional(|row| row.policy_cpu_kernel_wall_ns),
                mean_best_fixed_cpu_work_operations: mean_optional(|row| {
                    row.best_fixed_cpu_work_operations
                }),
                mean_best_fixed_cpu_task_wall_ns: mean_optional(|row| row.best_fixed_cpu_wall_ns),
                mean_best_fixed_cpu_kernel_wall_ns: mean_optional(|row| {
                    row.best_fixed_cpu_kernel_wall_ns
                }),
            }
        })
        .collect()
}

fn worst_bucket_net_regression(scores: &[ScaleBucketScore]) -> Option<f64> {
    scores
        .iter()
        .filter_map(|score| score.mean_net_regression_after_interaction_cost)
        .max_by(f64::total_cmp)
}

fn random_index(rng: &mut SplitMix64, len: usize) -> usize {
    (rng.next_u64() as usize) % len
}

fn random_scale(rng: &mut SplitMix64, min: u32, max: u32) -> u32 {
    min + random_index(rng, (max - min + 1) as usize) as u32
}

fn randomize<T>(values: &mut [T], rng: &mut SplitMix64) {
    for index in (1..values.len()).rev() {
        let swap = random_index(rng, index + 1);
        values.swap(index, swap);
    }
}

#[cfg(test)]
fn single(id: &str, operation: OperationId) -> Candidate {
    Candidate {
        id: id.to_owned(),
        policy: CandidatePolicy::Single { operation },
        parents: Vec::new(),
    }
}

#[allow(clippy::too_many_arguments)]
fn append_demo_action(
    episode: &mut cra_general::cognitive_probe::Episode,
    action: &Action,
    config: Config,
    transcript: &mut Vec<i64>,
    feedback_seen_mask: &mut Vec<bool>,
    feedback_seen: &mut bool,
    feedback_count: &mut usize,
    targets: &mut Vec<MaskedSupervisedTarget>,
    supervise_action: bool,
    history: &mut legal_mask::PublicHistory,
    candidate_ledger: &mut Option<candidate_memory_plan::CandidateMemoryLedger>,
    trace: &mut Vec<serde_json::Value>,
) -> Result<ActionEvent, String> {
    let model_input_token_ids = transcript.clone();
    let action_tokens = codec::encode_action(action)?;
    let decoded_action = codec::decode_action(&action_tokens)?;
    if &decoded_action != action {
        return Err(
            "encoded demonstration action did not round-trip through the model parser".into(),
        );
    }
    let target_start = targets.len();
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
            MaskMode::PublicState => {
                legal_mask::allowed_next_tokens(&prefix_action, episode.observe(), history)?
            }
            MaskMode::PublicParameters => legal_mask::allowed_next_tokens_with_parameters(
                &prefix_action,
                episode.observe(),
                history,
            )?,
        };
        if !decision.allowed_token_ids.contains(token) {
            return Err(format!(
                "environment demo token {token} is outside public sampler support {:?}",
                decision.allowed_token_ids
            ));
        }
        let input_prefix = [transcript.as_slice(), prefix_action.as_slice()].concat();
        if let Some(ledger) = candidate_ledger.as_mut() {
            ledger.plan_prefix(&input_prefix, &decision.allowed_token_ids, 0)?;
        }
        if supervise_action && decision.allowed_token_ids.len() > 1 {
            targets.push(MaskedSupervisedTarget {
                token_position: transcript.len() + prefix_action.len(),
                allowed_token_ids: decision.allowed_token_ids,
                target_token_id: *token,
            });
        }
        prefix_action.push(*token);
    }

    let action_start = transcript.len();
    transcript.extend_from_slice(&action_tokens);
    feedback_seen_mask.extend(std::iter::repeat_n(*feedback_seen, action_tokens.len()));
    let prior_feedback_count = if config.feedback_visible {
        *feedback_count
    } else {
        0
    };
    let environment_started = Instant::now();
    let outcome = episode.step(decoded_action);
    let environment_seconds = environment_started.elapsed().as_secs_f64();
    history.acknowledge(action, &outcome);
    let public_outcome = observation_for_model(&outcome, config.feedback_visible);
    let encoded_result = codec::encode_step_outcome(&public_outcome, prior_feedback_count)?;
    let needed = transcript
        .len()
        .saturating_add(encoded_result.len())
        .saturating_add(usize::from(!episode.is_terminal()));
    if needed > config.context {
        return Err(format!(
            "environment demo transcript needs {needed} tokens, exceeding context {}",
            config.context
        ));
    }
    let next_action_prompt = !episode.is_terminal();
    if let Some(ledger) = candidate_ledger.as_mut() {
        ledger.commit_transition(
            action,
            &outcome,
            &action_tokens,
            &encoded_result,
            true,
            next_action_prompt,
        )?;
    }
    feedback_seen_mask.extend(std::iter::repeat_n(*feedback_seen, encoded_result.len()));
    transcript.extend_from_slice(&encoded_result);
    let new_probe = matches!(outcome.event, ActionEvent::ProbeObserved { .. });
    *feedback_count = if config.feedback_visible {
        outcome.observation.probe_feedback.len()
    } else {
        0
    };
    if config.feedback_writeback && new_probe {
        *feedback_seen = true;
    }
    if next_action_prompt {
        transcript.push(codec::ACTION_PROMPT);
        feedback_seen_mask.push(*feedback_seen);
    }
    trace.push(serde_json::json!({
        "model_input_token_ids": model_input_token_ids,
        "action": action,
        "action_token_start": action_start,
        "action_token_ids": action_tokens,
        "supervised_action_token_count": targets.len() - target_start,
        "event": public_outcome.event,
        "public_observation": public_outcome.observation,
        "result_token_ids": encoded_result,
        "result_appended": true,
        "environment_step_seconds": environment_seconds,
        "terminal": outcome.terminal,
    }));
    Ok(outcome.event)
}

fn random_comparison_demo(
    config: Config,
    demo_index: usize,
    scenario_seed: u64,
    demo_budget: ProbeBudget,
) -> Result<DemoBuild, String> {
    let pair_index = demo_index;
    let family = conditional_family(pair_index);
    let world = if random_index(&mut SplitMix64::new(scenario_seed ^ demo_index as u64), 2) == 0 {
        ConditionalWorld::Forward
    } else {
        ConditionalWorld::Reversed
    };
    let domain = conditional_scale_domain(config.seed, pair_index);
    let mut rng = SplitMix64::new(
        scenario_seed ^ (demo_index as u64).rotate_left(21) ^ 0x4445_4d4f_0000_0001,
    );
    let mut episode = make_conditional_episode(
        Split::Train,
        scenario_seed,
        pair_index,
        demo_budget,
        family,
        world,
        domain,
    )
    .map_err(|error| error.to_string())?;
    let mut transcript = vec![codec::BOS];
    transcript.extend(codec::encode_observation(episode.observe())?);
    transcript.push(codec::ACTION_PROMPT);
    let mut feedback_seen_mask = vec![false; transcript.len()];
    let mut feedback_seen = false;
    let mut feedback_count = 0usize;
    let mut targets = Vec::new();
    let mut trace = Vec::new();
    let mut history = legal_mask::PublicHistory::default();
    let mut candidate_ledger = if config.candidate_memory {
        Some(candidate_memory_plan::CandidateMemoryLedger::new(
            transcript.clone(),
        )?)
    } else {
        None
    };

    let mut operations = [OperationId::A, OperationId::B, OperationId::C];
    randomize(&mut operations, &mut rng);
    let mut candidate_ids: Vec<String> = (0..8).map(|index| format!("c{index}")).collect();
    randomize(&mut candidate_ids, &mut rng);
    candidate_ids.truncate(3);
    let components = [
        Candidate {
            id: candidate_ids[0].clone(),
            policy: CandidatePolicy::Single {
                operation: operations[0],
            },
            parents: Vec::new(),
        },
        Candidate {
            id: candidate_ids[1].clone(),
            policy: CandidatePolicy::Single {
                operation: operations[1],
            },
            parents: Vec::new(),
        },
    ];
    let threshold =
        domain.min + 1 + random_index(&mut rng, (domain.max - domain.min - 1) as usize) as u32;
    let (below_index, above_index) = if rng.next_u64() & 1 == 0 {
        (0, 1)
    } else {
        (1, 0)
    };
    let composite = Candidate {
        id: candidate_ids[2].clone(),
        policy: CandidatePolicy::ByScale {
            threshold,
            below: operations[below_index],
            at_or_above: operations[above_index],
        },
        parents: vec![
            candidate_ids[below_index].clone(),
            candidate_ids[above_index].clone(),
        ],
    };

    for index in [0, 1] {
        let event = append_demo_action(
            &mut episode,
            &Action::Propose {
                candidate: components[index].clone(),
            },
            config,
            &mut transcript,
            &mut feedback_seen_mask,
            &mut feedback_seen,
            &mut feedback_count,
            &mut targets,
            config.demo_mode == DemoMode::Protocol,
            &mut history,
            &mut candidate_ledger,
            &mut trace,
        )?;
        if !matches!(event, ActionEvent::CandidateProposed { .. }) {
            return Err(format!("random demo component proposal failed: {event:?}"));
        }
    }

    let span = domain.max - domain.min + 1;
    let low_width = (span / 3).max(1);
    let high_min = domain.min + (span * 2 / 3).min(span - 1);
    let low_point = random_scale(&mut rng, domain.min, domain.min + low_width - 1);
    let high_point = random_scale(&mut rng, high_min, domain.max);
    let probe_points = if low_point == high_point {
        [domain.min, domain.max]
    } else {
        [low_point, high_point]
    };
    let mut candidates_to_probe = [0usize, 1usize];
    for scale in probe_points {
        randomize(&mut candidates_to_probe, &mut rng);
        for candidate_index in candidates_to_probe {
            let event = append_demo_action(
                &mut episode,
                &Action::Probe {
                    candidate_id: components[candidate_index].id.clone(),
                    scale,
                },
                config,
                &mut transcript,
                &mut feedback_seen_mask,
                &mut feedback_seen,
                &mut feedback_count,
                &mut targets,
                config.demo_mode == DemoMode::Protocol,
                &mut history,
                &mut candidate_ledger,
                &mut trace,
            )?;
            if !matches!(event, ActionEvent::ProbeObserved { .. }) {
                return Err(format!("random demo component probe failed: {event:?}"));
            }
        }
    }

    let event = append_demo_action(
        &mut episode,
        &Action::Propose {
            candidate: composite.clone(),
        },
        config,
        &mut transcript,
        &mut feedback_seen_mask,
        &mut feedback_seen,
        &mut feedback_count,
        &mut targets,
        config.demo_mode == DemoMode::Protocol,
        &mut history,
        &mut candidate_ledger,
        &mut trace,
    )?;
    if !matches!(event, ActionEvent::CandidateProposed { .. }) {
        return Err(format!("random demo composite proposal failed: {event:?}"));
    }
    for scale in probe_points {
        let event = append_demo_action(
            &mut episode,
            &Action::Probe {
                candidate_id: composite.id.clone(),
                scale,
            },
            config,
            &mut transcript,
            &mut feedback_seen_mask,
            &mut feedback_seen,
            &mut feedback_count,
            &mut targets,
            config.demo_mode == DemoMode::Protocol,
            &mut history,
            &mut candidate_ledger,
            &mut trace,
        )?;
        if !matches!(event, ActionEvent::ProbeObserved { .. }) {
            return Err(format!("random demo composite probe failed: {event:?}"));
        }
    }

    let receipt_scores: Vec<(String, Vec<(u32, i64)>)> =
        [&components[0], &components[1], &composite]
            .iter()
            .map(|candidate| {
                let points = episode
                    .observe()
                    .probe_feedback
                    .iter()
                    .filter(|receipt| receipt.candidate_id == candidate.id)
                    .map(|receipt| (receipt.scale, codec::metric_token(receipt.objective_cost)))
                    .collect();
                (candidate.id.clone(), points)
            })
            .collect();
    let mut ranked: Vec<(String, f64)> = receipt_scores
        .iter()
        .map(|(candidate_id, points)| {
            if points.len() != 2 {
                return Err(format!(
                    "demo candidate {candidate_id} has {} visible probes",
                    points.len()
                ));
            }
            Ok((
                candidate_id.clone(),
                points.iter().map(|(_, token)| *token as f64).sum::<f64>() / points.len() as f64,
            ))
        })
        .collect::<Result<_, String>>()?;
    ranked.sort_by(|left, right| left.1.total_cmp(&right.1));
    let best_id = if config.demo_mode == DemoMode::Protocol {
        candidate_ids[random_index(&mut rng, candidate_ids.len())].clone()
    } else {
        let best = &ranked[0];
        let second = &ranked[1];
        let best_points = receipt_scores
            .iter()
            .find(|(id, _)| id == &best.0)
            .unwrap()
            .1
            .clone();
        let second_points = receipt_scores
            .iter()
            .find(|(id, _)| id == &second.0)
            .unwrap()
            .1
            .clone();
        let paired_differences: Vec<f64> = probe_points
            .iter()
            .map(|scale| {
                let a = best_points
                    .iter()
                    .find(|(point, _)| point == scale)
                    .unwrap()
                    .1 as f64;
                let b = second_points
                    .iter()
                    .find(|(point, _)| point == scale)
                    .unwrap()
                    .1 as f64;
                b - a
            })
            .collect();
        let margin = paired_differences.iter().sum::<f64>() / paired_differences.len() as f64;
        let variance = if paired_differences.len() > 1 {
            paired_differences
                .iter()
                .map(|delta| (delta - margin).powi(2))
                .sum::<f64>()
                / (paired_differences.len() - 1) as f64
        } else {
            0.0
        };
        let standard_error = (variance / paired_differences.len() as f64).sqrt();
        if margin <= 1.0 || margin <= 1.96 * standard_error {
            return Ok(DemoBuild {
                example: None,
                audit: serde_json::json!({
                    "demo_index": demo_index,
                    "source": "scripted_finite_public_receipt_comparison_demo",
                    "family_out_of_band": family,
                    "world_out_of_band": world,
                    "scale_domain_out_of_band": domain,
                    "random_probe_points": probe_points,
                    "quantized_candidate_scores": ranked,
                    "comparison_margin_in_metric_buckets": margin,
                    "comparison_standard_error": standard_error,
                    "margin_rule_status": "two-point heuristic only; not a significance test or proof of net/global benefit",
                    "skipped": "visible receipt costs tied or insufficiently separated after model-facing quantization",
                    "trace": trace,
                }),
                target_tokens: 0,
                probe_count: episode.observe().probe_feedback.len(),
                environment_seconds: trace
                    .iter()
                    .filter_map(|row| row["environment_step_seconds"].as_f64())
                    .sum(),
                transcript_tokens: transcript.len(),
            });
        }
        best.0.clone()
    };

    let mut losing_ids: Vec<String> = candidate_ids
        .iter()
        .cloned()
        .filter(|id| id != &best_id)
        .collect();
    randomize(&mut losing_ids, &mut rng);
    for candidate_id in losing_ids {
        let event = append_demo_action(
            &mut episode,
            &Action::Reject { candidate_id },
            config,
            &mut transcript,
            &mut feedback_seen_mask,
            &mut feedback_seen,
            &mut feedback_count,
            &mut targets,
            config.demo_mode == DemoMode::Protocol || config.demo_mode == DemoMode::Compare,
            &mut history,
            &mut candidate_ledger,
            &mut trace,
        )?;
        if !matches!(event, ActionEvent::CandidateRejected { .. }) {
            return Err(format!("random demo reject failed: {event:?}"));
        }
    }
    for action in [
        Action::Accept {
            candidate_id: best_id.clone(),
        },
        Action::Finalize {
            candidate_id: best_id.clone(),
        },
    ] {
        let expected_accept = matches!(action, Action::Accept { .. });
        let event = append_demo_action(
            &mut episode,
            &action,
            config,
            &mut transcript,
            &mut feedback_seen_mask,
            &mut feedback_seen,
            &mut feedback_count,
            &mut targets,
            config.demo_mode == DemoMode::Protocol || config.demo_mode == DemoMode::Compare,
            &mut history,
            &mut candidate_ledger,
            &mut trace,
        )?;
        if (expected_accept && !matches!(event, ActionEvent::CandidateAccepted { .. }))
            || (!expected_accept && !matches!(event, ActionEvent::Finalized { .. }))
        {
            return Err(format!("random demo final decision failed: {event:?}"));
        }
    }
    if !episode.is_terminal() {
        return Err("environment demonstration did not reach a terminal finalized state".into());
    }
    if feedback_seen_mask.len() != transcript.len() {
        return Err("demonstration feedback mask is not transcript-aligned".into());
    }
    if targets.is_empty() {
        return Ok(DemoBuild {
            example: None,
            audit: serde_json::json!({"demo_index":demo_index,"skipped":"no non-forced target tokens"}),
            target_tokens: 0,
            probe_count: episode.observe().probe_feedback.len(),
            environment_seconds: trace
                .iter()
                .filter_map(|row| row["environment_step_seconds"].as_f64())
                .sum(),
            transcript_tokens: transcript.len(),
        });
    }
    let memory_plan = if let Some(ledger) = &candidate_ledger {
        if ledger.transcript() != transcript {
            return Err("demonstration candidate-memory transcript diverged".into());
        }
        Some(ledger.full_replay_plan()?)
    } else {
        None
    };
    let feedback_seen = config
        .feedback_writeback
        .then_some(feedback_seen_mask.clone());
    let example = MaskedSupervisedEpisode {
        token_ids: transcript.clone(),
        targets: targets.clone(),
        candidate_memory: memory_plan,
        feedback_seen,
    };
    let audit = serde_json::json!({
        "demo_index": demo_index,
        "source": if config.demo_mode == DemoMode::Compare { "scripted_finite_public_receipt_comparison_demo" } else { "scripted_randomized_protocol_prior" },
        "family_out_of_band": family,
        "world_out_of_band": world,
        "scale_domain_out_of_band": domain,
        "selection_rule": if config.demo_mode == DemoMode::Compare { "choose the candidate with the lowest mean of its two same-condition objective feedback tokens, only when the paired margin exceeds 1 bucket and 1.96 estimated standard errors; this is a small-sample heuristic, not a significance test or proof of net/global benefit; values are quantized exactly as model input" } else { "winner chosen uniformly; all non-forced tokens in the scripted legal protocol are targets" },
        "probe_points_generated_from_public_domain": probe_points,
        "quantized_candidate_scores": ranked,
        "selected_candidate_id": best_id,
        "target_scope": if config.demo_mode == DemoMode::Compare { "accept/reject/finalize tokens only; proposal and probe choices are context, not teacher targets" } else { "all non-forced legal action tokens" },
        "feedback_visible_to_model": config.feedback_visible,
        "token_ids": transcript,
        "targets": targets.iter().map(|target| serde_json::json!({
            "token_position": target.token_position,
            "allowed_token_ids": target.allowed_token_ids,
            "target_token_id": target.target_token_id,
        })).collect::<Vec<_>>(),
        "trace": trace,
    });
    let target_tokens = targets.len();
    Ok(DemoBuild {
        example: Some(example),
        audit,
        target_tokens,
        probe_count: episode.observe().probe_feedback.len(),
        environment_seconds: trace
            .iter()
            .filter_map(|row| row["environment_step_seconds"].as_f64())
            .sum(),
        transcript_tokens: transcript.len(),
    })
}

fn apply_batch_baseline(batch: &mut [PolicyEpisode], mode: BaselineMode) -> Result<(), String> {
    if batch.iter().any(|episode| !episode.advantage.is_finite()) {
        return Err("policy batch contains a non-finite reward".into());
    }
    if mode == BaselineMode::Zero || batch.len() <= 1 {
        return Ok(());
    }
    let rewards: Vec<f64> = batch.iter().map(|episode| episode.advantage).collect();
    let total: f64 = rewards.iter().sum();
    let other_count = (batch.len() - 1) as f64;
    for (episode, reward) in batch.iter_mut().zip(rewards) {
        let baseline = (total - reward) / other_count;
        episode.advantage = reward - baseline;
    }
    Ok(())
}

fn observation_for_model(
    outcome: &cra_general::cognitive_probe::StepOutcome,
    feedback_visible: bool,
) -> cra_general::cognitive_probe::StepOutcome {
    let mut public = outcome.clone();
    if !feedback_visible {
        public.observation.probe_feedback.clear();
        let budget = &mut public.observation.budget;
        budget.accumulated_interaction_cost = f64::from(budget.actions_used) * budget.action_cost
            + f64::from(budget.probes_used) * budget.probe_cost;
    }
    public
}

fn sample_action(
    model: &GeneralCraLm,
    transcript: &[i64],
    max_tokens: usize,
    rng: &mut SplitMix64,
    mask_mode: MaskMode,
    feedback_writeback: bool,
    feedback_seen_prefix: &[bool],
    feedback_seen_for_action: bool,
    observation: &cra_general::cognitive_probe::PublicObservation,
    history: &legal_mask::PublicHistory,
    candidate_online: &mut Option<CandidateOnline>,
) -> Result<
    (
        Vec<i64>,
        Vec<SampledToken>,
        Vec<TokenMaskTrace>,
        Vec<(i64, f64)>,
    ),
    String,
> {
    let mut generated = Vec::new();
    let mut sampled = Vec::new();
    let mut mask_traces = Vec::new();
    let mut first_action_distribution = Vec::new();
    for _ in 0..max_tokens {
        let mask_started = Instant::now();
        let decision = match mask_mode {
            MaskMode::Syntax => {
                let allowed_token_ids = codec::allowed_next_tokens(&generated)?;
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
            MaskMode::PublicState => {
                legal_mask::allowed_next_tokens(&generated, observation, history)?
            }
            MaskMode::PublicParameters => {
                legal_mask::allowed_next_tokens_with_parameters(&generated, observation, history)?
            }
        };
        let mask_seconds = mask_started.elapsed().as_secs_f64();
        let allowed = &decision.allowed_token_ids;
        if allowed.is_empty() {
            return Err("action mask returned no allowed token".into());
        }
        let mut prefix = transcript.to_vec();
        prefix.extend(generated.iter().copied());
        let prefix_len = prefix.len();
        let candidate_plan = if let Some(session) = candidate_online.as_mut() {
            Some(
                session
                    .ledger
                    .plan_prefix(&prefix, allowed, session.processed_prefix_len)?,
            )
        } else {
            None
        };
        let batch = TokenBatch::from_i64(vec![1, prefix_len], prefix, None)
            .map_err(|error| error.to_string())?;
        let forward = if let (Some(session), Some(plan)) =
            (candidate_online.as_mut(), candidate_plan)
        {
            let forward = model
                .forward_low_memory_with_candidate_memory(&batch, &[plan], session.bank.as_ref())
                .map_err(|error| error.to_string())?;
            session.bank = Some(
                forward
                    .value("candidate_memory.final")
                    .ok_or("candidate-memory forward did not return final bank")?
                    .clone(),
            );
            session.processed_prefix_len = prefix_len;
            forward
        } else if feedback_writeback {
            let mut mask = feedback_seen_prefix.to_vec();
            mask.extend(std::iter::repeat_n(
                feedback_seen_for_action,
                generated.len(),
            ));
            if mask.len() != prefix_len {
                return Err("feedback mask must align with action prefix".into());
            }
            let feedback_mask =
                Mask::new(vec![1, prefix_len], mask).map_err(|error| error.to_string())?;
            model
                .forward_low_memory_with_feedback_mask(&batch, &feedback_mask)
                .map_err(|error| error.to_string())?
        } else {
            model
                .forward_low_memory(&batch)
                .map_err(|error| error.to_string())?
        };
        let values = forward.logits().data();
        let start = values
            .len()
            .checked_sub(codec::VOCAB_SIZE)
            .ok_or("missing logits row")?;
        let row = &values[start..];
        let weights = masked_probabilities(row, allowed, 1.0).map_err(|error| error.to_string())?;
        let sum: f64 = weights.iter().sum();
        if !sum.is_finite() || sum <= 0.0 {
            return Err("invalid masked policy distribution".into());
        }
        if generated.is_empty() {
            first_action_distribution = allowed
                .iter()
                .copied()
                .zip(weights.iter().map(|weight| weight / sum))
                .collect();
        }
        let draw = rng.unit() * sum;
        let mut cumulative = 0.0;
        let mut selected_index = weights.len() - 1;
        for (index, weight) in weights.iter().enumerate() {
            cumulative += weight;
            if draw < cumulative {
                selected_index = index;
                break;
            }
        }
        let chosen = allowed[selected_index];
        let log_probability =
            masked_log_probability(row, allowed, chosen, 1.0).map_err(|error| error.to_string())?;
        sampled.push(SampledToken {
            token_position: transcript.len() + generated.len(),
            allowed_token_ids: allowed.clone(),
            chosen_token_id: chosen,
            temperature: 1.0,
            behavior_log_probability: Some(log_probability),
        });
        mask_traces.push(TokenMaskTrace {
            position: transcript.len() + generated.len(),
            chosen,
            allowed_token_ids: allowed.clone(),
            syntax_allowed_count: decision.syntax_allowed_count,
            allowed_count: decision.allowed_count,
            pruned_token_count: decision.pruned_token_count,
            forced: decision.forced,
            forced_by_syntax: decision.forced_by_syntax,
            forced_by_state_mask: decision.forced_by_state_mask,
            mask_seconds,
        });
        generated.push(chosen);
        if chosen == codec::ACTION_END {
            break;
        }
    }
    Ok((generated, sampled, mask_traces, first_action_distribution))
}

fn rollout(
    model: &GeneralCraLm,
    split: Split,
    scenario_seed: u64,
    index: usize,
    sample_seed: u64,
    budget: ProbeBudget,
    config: Config,
    feedback_visible: bool,
) -> Result<Rollout, String> {
    let started = Instant::now();
    let mut episode = episode_for_task(
        config.task,
        split,
        scenario_seed,
        config.seed,
        index,
        budget,
    )?;
    let initial_observation_fingerprint = fingerprint_bytes(
        &serde_json::to_vec(episode.observe()).map_err(|error| error.to_string())?,
    );
    let mut transcript = vec![codec::BOS];
    transcript.extend(codec::encode_observation(episode.observe())?);
    transcript.push(codec::ACTION_PROMPT);
    let initial_model_input_tokens = transcript.clone();
    let mut feedback_seen_mask = vec![false; transcript.len()];
    let mut feedback_seen = false;
    let mut rng = SplitMix64::new(sample_seed);
    let mut decisions = Vec::new();
    let mut trace = Vec::new();
    let mut feedback_count = 0usize;
    let mut observed_probe_count = 0usize;
    let mut generation_seconds = 0.0;
    let mut mask_seconds = 0.0;
    let mut environment_step_seconds = 0.0;
    let mut environment_probe_seconds = 0.0;
    let mut forced_token_count = 0usize;
    let mut state_mask_forced_token_count = 0usize;
    let mut state_mask_pruned_token_count = 0usize;
    let mut observation_omitted_after_abort = false;
    let mut max_transcript_tokens = transcript.len();
    let mut first_action_tokens = Vec::new();
    let mut first_action_distribution = Vec::new();
    let mut history = legal_mask::PublicHistory::default();
    let mut candidate_online = if config.candidate_memory {
        Some(CandidateOnline {
            ledger: candidate_memory_plan::CandidateMemoryLedger::new(transcript.clone())?,
            bank: None,
            processed_prefix_len: 0,
        })
    } else {
        None
    };

    while !episode.is_terminal() {
        if transcript.len().saturating_add(config.max_action_tokens) > model.config().max_tokens {
            episode.abort();
            break;
        }
        let action_model_input_tokens = transcript.clone();
        let generation_start = Instant::now();
        let (raw, samples, token_masks, action_distribution) = sample_action(
            model,
            &transcript,
            config.max_action_tokens,
            &mut rng,
            config.mask,
            config.feedback_writeback,
            &feedback_seen_mask,
            feedback_seen,
            episode.observe(),
            &history,
            &mut candidate_online,
        )?;
        generation_seconds += generation_start.elapsed().as_secs_f64();
        for decision in &token_masks {
            mask_seconds += decision.mask_seconds;
            forced_token_count += usize::from(decision.forced);
            state_mask_forced_token_count += usize::from(decision.forced_by_state_mask);
            state_mask_pruned_token_count += decision.pruned_token_count;
        }
        let selected: Vec<_> = samples.iter().map(|s| serde_json::json!({
            "position": s.token_position, "chosen": s.chosen_token_id,
            "allowed": s.allowed_token_ids, "behavior_log_probability": s.behavior_log_probability,
        })).collect();
        if first_action_tokens.is_empty() {
            first_action_tokens = raw.clone();
            first_action_distribution = action_distribution;
        }
        transcript.extend(raw.iter().copied());
        max_transcript_tokens = max_transcript_tokens.max(transcript.len());
        feedback_seen_mask.extend(std::iter::repeat_n(feedback_seen, raw.len()));
        decisions.extend(samples);
        let environment_step_started = Instant::now();
        let (parsed, action, outcome) = match codec::decode_action(&raw) {
            Ok(action) => {
                let rendered = serde_json::to_value(&action).map_err(|e| e.to_string())?;
                let outcome = episode.step(action.clone());
                (Some(rendered), Some(action), outcome)
            }
            Err(_) => (
                None,
                None,
                episode.step_invalid("invalid model token sequence"),
            ),
        };
        let environment_action_seconds = environment_step_started.elapsed().as_secs_f64();
        environment_step_seconds += environment_action_seconds;
        let new_verified_probe = matches!(outcome.event, ActionEvent::ProbeObserved { .. });
        if new_verified_probe {
            environment_probe_seconds += environment_action_seconds;
        }
        if let Some(action) = &action {
            history.acknowledge(action, &outcome);
        }
        let public_outcome = observation_for_model(&outcome, feedback_visible);
        let previous = if feedback_visible { feedback_count } else { 0 };
        let encoded = codec::encode_step_outcome(&public_outcome, previous)?;
        feedback_count = if feedback_visible {
            outcome.observation.probe_feedback.len()
        } else {
            0
        };
        let needed = transcript
            .len()
            .saturating_add(encoded.len())
            .saturating_add(usize::from(!episode.is_terminal()));
        let result_appended = needed <= model.config().max_tokens;
        let next_action_prompt = result_appended && !episode.is_terminal();
        trace.push(serde_json::json!({
            "model_input_token_ids": action_model_input_tokens,
            "sampled_tokens": selected, "token_mask_decisions": token_masks,
            "raw_token_ids": raw, "parsed_action": parsed,
            "event": public_outcome.event, "public_observation": public_outcome.observation,
            "result_token_ids": encoded, "result_appended": result_appended,
            "environment_action_seconds": environment_action_seconds,
            "environment_probe_seconds": if new_verified_probe { environment_action_seconds } else { 0.0 },
            "terminal": outcome.terminal,
        }));
        if let Some(session) = candidate_online.as_mut() {
            if let Some(action) = &action {
                session.ledger.commit_transition(
                    action,
                    &outcome,
                    &raw,
                    &encoded,
                    result_appended,
                    next_action_prompt,
                )?;
            } else {
                session.ledger.commit_unparsed_transition(
                    &outcome,
                    &raw,
                    &encoded,
                    result_appended,
                    next_action_prompt,
                )?;
            }
        }
        if needed > model.config().max_tokens {
            if !episode.is_terminal() {
                episode.abort();
            }
            observation_omitted_after_abort = true;
            break;
        }
        feedback_seen_mask.extend(std::iter::repeat_n(feedback_seen, encoded.len()));
        transcript.extend(encoded);
        max_transcript_tokens = max_transcript_tokens.max(transcript.len());
        observed_probe_count += usize::from(new_verified_probe);
        if config.feedback_writeback && new_verified_probe {
            feedback_seen = true;
        }
        if !episode.is_terminal() {
            transcript.push(codec::ACTION_PROMPT);
            max_transcript_tokens = max_transcript_tokens.max(transcript.len());
            feedback_seen_mask.push(feedback_seen);
        }
    }
    let outcome = episode.selected_outcome().map_err(|e| e.to_string())?;
    let final_budget = episode.observe().budget;
    let probe_work_cost = episode
        .observe()
        .probe_feedback
        .iter()
        .map(|receipt| receipt.work_cost)
        .sum();
    let probe_cpu_wall_ns = sum_optional_u64(
        episode
            .observe()
            .probe_feedback
            .iter()
            .map(|receipt| receipt.cpu_wall_ns),
    );
    let probe_cpu_task_wall_ns = sum_optional_u64(
        episode
            .observe()
            .probe_feedback
            .iter()
            .map(|receipt| receipt.cpu_task_wall_ns),
    );
    let probe_cpu_kernel_wall_ns = sum_optional_u64(
        episode
            .observe()
            .probe_feedback
            .iter()
            .map(|receipt| receipt.cpu_kernel_wall_ns),
    );
    let probe_cpu_work_units = outcome.cpu_probe_work_units;
    let probe_cpu_kernel_work_operations = outcome.cpu_probe_kernel_work_operations;
    // Only post-episode evaluation receives the fixed-single comparison. It is
    // never created for training, used by a support mask, or sent to the model.
    let evaluation_started = Instant::now();
    let offline_benefit = if split == Split::Train {
        None
    } else {
        Some(
            episode
                .selected_candidate_benefit_offline()
                .map_err(|e| e.to_string())?,
        )
    };
    let scale_bucket_scores = offline_benefit.as_ref().map(|benefit| {
        scale_bucket_scores(benefit, episode.observe().legal_operations.scale_domain)
    });
    let offline_evaluation_seconds = if offline_benefit.is_some() {
        evaluation_started.elapsed().as_secs_f64()
    } else {
        0.0
    };
    let reward = task_reward(&outcome, config.task);
    let generated_tokens = decisions.len();
    let action_decisions = trace.len();
    let candidate_memory_plan = if let Some(session) = &candidate_online {
        if session.ledger.transcript() != transcript {
            return Err("candidate-memory ledger diverged from the model transcript".into());
        }
        Some(session.ledger.full_replay_plan()?)
    } else {
        None
    };
    let transcript_token_ids = transcript.clone();
    let policy_episode = if decisions.is_empty() {
        None
    } else {
        Some(PolicyEpisode {
            token_ids: transcript,
            sampled_tokens: decisions,
            advantage: reward,
            behavior_policy_fingerprint: policy_fingerprint(model),
        })
    };
    trace.push(serde_json::json!({"episode_seconds": started.elapsed().as_secs_f64()}));
    Ok(Rollout {
        policy_episode,
        candidate_memory_plan,
        feedback_seen_mask,
        reward,
        observed_probe_count,
        outcome,
        offline_benefit,
        offline_evaluation_seconds,
        scale_bucket_scores,
        initial_observation_fingerprint,
        initial_model_input_tokens,
        first_action_tokens,
        first_action_distribution,
        transcript_token_ids,
        trace,
        action_decisions,
        generated_tokens,
        generation_seconds,
        mask_seconds,
        environment_step_seconds,
        environment_probe_seconds,
        actions_used: final_budget.actions_used,
        probes_used: final_budget.probes_used,
        probe_work_cost,
        probe_cpu_wall_ns,
        probe_cpu_task_wall_ns,
        probe_cpu_kernel_wall_ns,
        probe_cpu_work_units,
        probe_cpu_kernel_work_operations,
        forced_token_count,
        state_mask_forced_token_count,
        state_mask_pruned_token_count,
        observation_omitted_after_abort,
        max_transcript_tokens,
    })
}

fn run() -> Result<(), String> {
    if env::args().nth(1).as_deref() == Some("--diagnostic") {
        return diagnostic::run_diagnostic();
    }
    if env::args().nth(1).as_deref() == Some("--pg-diagnostic") {
        return diagnostic::run_pg_diagnostic();
    }
    if env::args().nth(1).as_deref() == Some("--protocol-generalization") {
        return diagnostic::run_protocol_generalization();
    }
    if env::args().nth(1).as_deref() == Some("--feedback-diagnostic") {
        return feedback_diagnostic::run_feedback_diagnostic();
    }
    if env::args().nth(1).as_deref() == Some("--feedback-score") {
        return feedback_diagnostic::run_feedback_score();
    }
    if matches!(
        env::args().nth(1).as_deref(),
        Some("--binding-diagnostic" | "--binding-aux-diagnostic")
    ) {
        return feedback_diagnostic::run_binding_entry();
    }
    if env::args().nth(1).as_deref() == Some("--binding-isolation") {
        return feedback_diagnostic::run_binding_isolation_entry();
    }
    if env::args().nth(1).as_deref() == Some("--binding-jacobian") {
        return feedback_diagnostic::run_binding_jacobian_entry();
    }
    let Some(config) = Config::parse()? else {
        println!(
            "usage: cognitive-policy [--task legacy|conditional-complement] [--seed N] [--updates N] [--episodes-per-update N] [--dev-episodes N] [--heldout-episodes N] [--width N] [--slots N] [--pairs N] [--rounds N] [--context N] [--max-actions N] [--max-probes N | --train-max-probes N --eval-max-probes N] [--max-action-tokens N] [--demo-mode off|protocol|compare|protocol-then-compare --demo-episodes N] [--feedback visible|hidden] [--eval-feedback match|both] [--mask syntax|public-state|public-parameters] [--feedback-writeback on|off] [--candidate-memory on|off] [--baseline zero|leave-one-out] [--probe-bonus 0..1] [--reasoning-token-cost RATE] [--lr RATE]\nCPU-only bounded on-policy experiment; syntax is the default. public-state filters unavailable action types; public-parameters also filters argument values invalid under the public contract. These are legal-action constraints, not learned reasoning or teacher choices. Probe bonus is paid once per training episode with an observed probe, regardless of measurement. Optional scripted demonstrations use supervised targets; the on-policy phase has no online oracle."
        );
        println!(
            "Diagnostic entry points: --diagnostic, --pg-diagnostic, --protocol-generalization, --feedback-diagnostic, --feedback-score, --binding-diagnostic, --binding-aux-diagnostic, --binding-isolation, --binding-jacobian. See the diagnostic reports for their inputs and limits."
        );
        return Ok(());
    };
    let clock = Instant::now();
    let model_config = LmConfig::new(
        codec::VOCAB_SIZE,
        config.width,
        config.slots,
        config.pairs,
        config.context,
    )
    .map_err(|e| e.to_string())?;
    let model = GeneralCraLm::new_with_rounds(
        model_config,
        init_lm(&model_config, config.seed),
        config.rounds,
    )
    .map_err(|e| e.to_string())?;
    let mut trainer = Trainer::new(
        model,
        TrainConfig {
            lr: config.lr,
            beta1: 0.9,
            beta2: 0.95,
            epsilon: 1e-8,
            weight_decay: 0.0,
            max_grad_norm: 1.0,
        },
    )
    .map_err(|e| e.to_string())?;
    let training_budget = ProbeBudget {
        max_actions: config.max_actions,
        max_probes: config.train_max_probes,
        action_cost: 0.01,
        probe_cost: 0.1,
    };
    let evaluation_budget = ProbeBudget {
        max_actions: config.max_actions,
        max_probes: config.eval_max_probes,
        action_cost: 0.01,
        probe_cost: 0.1,
    };
    let initial_fingerprint = policy_fingerprint(trainer.model());
    let mut demonstration_training = Vec::new();
    let demo_modes: Vec<DemoMode> = match config.demo_mode {
        DemoMode::Off => Vec::new(),
        DemoMode::Protocol => vec![DemoMode::Protocol],
        DemoMode::Compare => vec![DemoMode::Compare],
        DemoMode::ProtocolThenCompare => vec![DemoMode::Protocol, DemoMode::Compare],
    };
    let demo_budget = ProbeBudget {
        max_actions: 15,
        max_probes: 6,
        action_cost: 0.01,
        probe_cost: 0.1,
    };
    for (phase_index, phase_mode) in demo_modes.into_iter().enumerate() {
        let phase_started = Instant::now();
        let mut phase_config = config;
        phase_config.demo_mode = phase_mode;
        let mut examples = Vec::new();
        let mut audits = Vec::new();
        let mut target_tokens = 0usize;
        let mut probes = 0usize;
        let mut environment_seconds = 0.0;
        let mut transcript_tokens = 0usize;
        for demo_index in 0..config.demo_episodes {
            let scenario_seed = config.seed
                ^ 0x4445_4d4f_0000_0000
                ^ ((phase_index as u64) << 32)
                ^ demo_index as u64;
            let generated =
                random_comparison_demo(phase_config, demo_index, scenario_seed, demo_budget)?;
            target_tokens += generated.target_tokens;
            probes += generated.probe_count;
            environment_seconds += generated.environment_seconds;
            transcript_tokens += generated.transcript_tokens;
            if let Some(example) = generated.example {
                examples.push(example);
            }
            audits.push(generated.audit);
        }
        let mut optimizer_updates = Vec::new();
        let mut optimizer_seconds = 0.0;
        for (chunk_index, chunk) in examples.chunks(config.episodes_per_update).enumerate() {
            let optimizer_started = Instant::now();
            let supervised_report: MaskedSupervisedReport = trainer
                .train_masked_supervised_batch(chunk, config.lr)
                .map_err(|error| error.to_string())?;
            let chunk_seconds = optimizer_started.elapsed().as_secs_f64();
            optimizer_seconds += chunk_seconds;
            optimizer_updates.push(serde_json::json!({
                "chunk_index": chunk_index,
                "episodes": supervised_report.episodes,
                "target_tokens": supervised_report.target_tokens,
                "gradient_norm": supervised_report.grad_norm,
                "clipping_scale": supervised_report.clipping_scale,
                "step": supervised_report.step,
                "optimizer_seconds": chunk_seconds,
            }));
        }
        let phase_source = match phase_mode {
            DemoMode::Protocol => "scripted_randomized_protocol_prior",
            DemoMode::Compare => "scripted_finite_public_receipt_comparison_demo",
            DemoMode::Off | DemoMode::ProtocolThenCompare => unreachable!(),
        };
        demonstration_training.push(serde_json::json!({
            "phase": phase_mode,
            "source": phase_source,
        "demo_scaffold": "scripted fixed protocol skeleton with randomized operation identities, candidate IDs from all c0..c7, threshold, test scales, and action order; comparison labels use only model-visible quantized probe receipts",
        "labels_use_only_public_feedback": phase_mode == DemoMode::Compare,
        "demonstrations_used_in_dev_or_heldout": false,
            "heldout_teacher_targets": false,
            "requested_trajectory_count": config.demo_episodes,
            "accepted_trajectory_count": examples.len(),
            "skipped_trajectory_count": config.demo_episodes.saturating_sub(examples.len()),
            "target_tokens": target_tokens,
            "probe_count": probes,
            "demo_action_budget": demo_budget,
            "environment_generation_seconds": environment_seconds,
            "masked_ce_optimizer_seconds": optimizer_seconds,
            "masked_ce_update_count": optimizer_updates.len(),
            "phase_wall_seconds": phase_started.elapsed().as_secs_f64(),
            "transcript_tokens": transcript_tokens,
            "optimizer_updates": optimizer_updates,
            "audit_traces": audits,
        }));
    }
    let mut training = Vec::new();
    for update in 0..config.updates {
        let fingerprint = policy_fingerprint(trainer.model());
        let mut batch = Vec::new();
        let mut feedback_masks = Vec::new();
        let mut candidate_plans = Vec::new();
        let mut episodes = Vec::new();
        for index in 0..config.episodes_per_update {
            let task_index = update * config.episodes_per_update + index;
            let scenario_seed = config.seed ^ 0x5452_4149_4e00_0000 ^ update as u64;
            let sample_index = if config.task == TaskMode::ConditionalComplement {
                task_index / 2
            } else {
                task_index
            };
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
                config.feedback_visible,
            )?;
            let exploration_bonus =
                observed_probe_bonus(result.observed_probe_count, config.probe_bonus);
            let reasoning_cost_proxy = result.generated_tokens as f64 * config.reasoning_token_cost;
            if let Some(mut policy_episode) = result.policy_episode.take() {
                policy_episode.advantage += exploration_bonus - reasoning_cost_proxy;
                batch.push(policy_episode);
                feedback_masks.push(result.feedback_seen_mask.clone());
                if config.candidate_memory {
                    candidate_plans.push(
                        result
                            .candidate_memory_plan
                            .clone()
                            .ok_or("candidate-memory rollout did not retain its replay plan")?,
                    );
                }
            }
            episodes.push(serde_json::json!({ "index":task_index, "batch_index":index, "scenario_seed":scenario_seed, "sample_seed":sample_seed,
                "task_episode":task_episode_metadata(config.task, task_index, config.seed),
                "reward":result.reward, "exploration_bonus":exploration_bonus,
                "reasoning_cost_proxy":reasoning_cost_proxy,
                "training_return_before_baseline":result.reward + exploration_bonus - reasoning_cost_proxy,
                "observed_probe_count":result.observed_probe_count,
                "candidate_memory_plan":result.candidate_memory_plan,
                "outcome":result.outcome, "trace":result.trace,
                "action_decisions":result.action_decisions, "autoregressive_forwards":result.generated_tokens,
                "generation_seconds":result.generation_seconds, "mask_seconds":result.mask_seconds,
                "environment_step_seconds":result.environment_step_seconds,
                "environment_probe_seconds":result.environment_probe_seconds,
                "interaction_cost":result.outcome.interaction_cost,
                "probe_work_cost":result.probe_work_cost,
                "probe_cpu_work_units":result.probe_cpu_work_units,
                "probe_cpu_kernel_work_operations":result.probe_cpu_kernel_work_operations,
                "probe_cpu_wall_ns":result.probe_cpu_wall_ns,
                "probe_cpu_task_wall_ns":result.probe_cpu_task_wall_ns,
                "probe_cpu_kernel_wall_ns":result.probe_cpu_kernel_wall_ns,
                "probes_used":result.probes_used,
                "actions_used":result.actions_used,
                "max_transcript_tokens":result.max_transcript_tokens,
                "forced_token_count":result.forced_token_count,
                "feedback_seen_token_count":result.feedback_seen_mask.iter().filter(|&&seen| seen).count(),
                "feedback_seen_mask":result.feedback_seen_mask,
                "state_mask_forced_token_count":result.state_mask_forced_token_count,
                "state_mask_pruned_token_count":result.state_mask_pruned_token_count,
                "observation_omitted_after_abort":result.observation_omitted_after_abort }));
        }
        if batch.len() != config.episodes_per_update {
            return Err(
                "training rollout contained no sampled tokens; refusing a partial policy batch"
                    .into(),
            );
        }
        let pre_baseline_returns: Vec<f64> =
            batch.iter().map(|episode| episode.advantage).collect();
        apply_batch_baseline(&mut batch, config.baseline)?;
        let optimizer_step_before = trainer.step_count();
        let update_started = Instant::now();
        let report = if config.candidate_memory {
            if candidate_plans.len() != batch.len() {
                return Err("candidate-memory plans do not match the policy batch".into());
            }
            let trajectories: Vec<_> = batch
                .iter()
                .cloned()
                .zip(candidate_plans)
                .map(|(policy, memory)| CandidateMemoryPolicyEpisode { policy, memory })
                .collect();
            trainer.train_policy_gradient_batch_with_candidate_memory(
                &trajectories,
                config.lr,
                PolicyGradientConfig::default(),
            )
        } else if config.feedback_writeback {
            trainer.train_policy_gradient_batch_with_feedback_masks(
                &batch,
                &feedback_masks,
                config.lr,
                PolicyGradientConfig::default(),
            )
        } else {
            trainer.train_policy_gradient_batch(&batch, config.lr, PolicyGradientConfig::default())
        }
        .map_err(|e| e.to_string())?;
        let update_seconds = update_started.elapsed().as_secs_f64();
        let after_fingerprint = policy_fingerprint(trainer.model());
        let all_advantages_zero = batch.iter().all(|episode| episode.advantage == 0.0);
        training.push(serde_json::json!({"update":update+1, "behavior_fingerprint":format!("{fingerprint:016x}"), "episodes":episodes,
            "gradient_norm":report.grad_norm, "clipping_scale":report.clipping_scale, "step":report.step,
            "sampled_tokens":report.sampled_tokens, "pre_baseline_returns":pre_baseline_returns,
            "advantages":batch.iter().map(|episode| episode.advantage).collect::<Vec<_>>(),
            "after_update_fingerprint":format!("{after_fingerprint:016x}"),
            "all_advantages_zero":all_advantages_zero,
            "has_nonzero_advantage":!all_advantages_zero,
            "optimizer_step_applied":trainer.step_count() > optimizer_step_before,
            "optimizer_moved_with_zero_gradient":report.grad_norm == 0.0 && fingerprint != after_fingerprint,
            "optimizer_motion_note":"Adam moments or weight decay can move parameters even when the current batch gradient is zero; this does not establish reward-driven learning",
            "forward_backward_optimizer_wall_seconds":update_seconds }));
    }
    let mut dev_visible = Vec::new();
    let mut dev_hidden = Vec::new();
    let mut heldout_visible = Vec::new();
    let mut heldout_hidden = Vec::new();
    let eval_weights_fingerprint = policy_fingerprint(trainer.model());
    let eval_feedback_variants: Vec<bool> = if config.eval_feedback_both {
        vec![true, false]
    } else {
        vec![config.feedback_visible]
    };
    for (split, count, domain_seed) in [
        (Split::Dev, config.dev_episodes, 0x4445_5600_0000_0000),
        (
            Split::HeldOut,
            config.heldout_episodes,
            0x4845_4c44_4f55_5400,
        ),
    ] {
        for feedback_visible in &eval_feedback_variants {
            let mut prior_pair: Option<(Vec<i64>, Vec<(i64, f64)>, Vec<i64>)> = None;
            for index in 0..count {
                let scenario_seed = config.seed ^ domain_seed;
                let sample_index = if config.task == TaskMode::ConditionalComplement {
                    index / 2
                } else {
                    index
                };
                let sample_seed =
                    config.seed ^ domain_seed ^ 0x5341_4d50_4c45_0000 ^ sample_index as u64;
                let result = rollout(
                    trainer.model(),
                    split,
                    scenario_seed,
                    index,
                    sample_seed,
                    evaluation_budget,
                    config,
                    *feedback_visible,
                )?;
                if config.task == TaskMode::ConditionalComplement {
                    if index % 2 == 0 {
                        prior_pair = Some((
                            result.initial_model_input_tokens.clone(),
                            result.first_action_distribution.clone(),
                            result.first_action_tokens.clone(),
                        ));
                    } else {
                        let (paired_input, paired_distribution, paired_action) = prior_pair
                            .take()
                            .ok_or("conditional evaluation pair is missing its forward world")?;
                        if result.initial_model_input_tokens != paired_input
                            || result.first_action_distribution != paired_distribution
                            || result.first_action_tokens != paired_action
                        {
                            return Err(format!(
                                "counterfactual pair {} did not have identical public input, first-token masked distribution, and sampled action",
                                index / 2
                            ));
                        }
                    }
                }
                let evaluation = serde_json::json!({"failure":result.outcome.failure, "policy_objective":result.outcome.policy_objective,
                "interaction_cost":result.outcome.interaction_cost, "end_to_end_objective":result.outcome.objective_with_interaction_cost,
                "cpu_work_operations":result.outcome.cpu_work_operations,
                "cpu_policy_wall_ns":result.outcome.cpu_wall_ns,
                "cpu_policy_kernel_wall_ns":result.outcome.cpu_kernel_wall_ns,
                "cpu_probe_work_units":result.probe_cpu_work_units,
                "cpu_probe_kernel_work_operations":result.probe_cpu_kernel_work_operations,
                "cpu_probe_step_wall_ns":result.probe_cpu_wall_ns,
                "cpu_probe_task_wall_ns":result.probe_cpu_task_wall_ns,
                "cpu_probe_kernel_wall_ns":result.probe_cpu_kernel_wall_ns,
                "offline_benefit":result.offline_benefit, "offline_evaluation_seconds":result.offline_evaluation_seconds,
                "scale_buckets":result.scale_bucket_scores,
                "worst_bucket_net_regression":result.scale_bucket_scores.as_deref().and_then(worst_bucket_net_regression) });
                let row = serde_json::json!({"split":split, "index":index, "seed":scenario_seed, "sample_seed":sample_seed,
                "task_episode":task_episode_metadata(config.task, index, config.seed),
                "feedback_visible":feedback_visible,
                "model_fingerprint_frozen_for_evaluation":format!("{eval_weights_fingerprint:016x}"),
                "initial_observation_fingerprint":result.initial_observation_fingerprint,
                "initial_model_input_token_ids":result.initial_model_input_tokens,
                "first_action_masked_distribution":result.first_action_distribution,
                "first_action_tokens":result.first_action_tokens,
                "model_input_token_ids":result.transcript_token_ids,
                "reward":result.reward, "evaluation":evaluation, "trace":result.trace, "action_decisions":result.action_decisions,
                "generated_token_count":result.generated_tokens, "autoregressive_forwards":result.generated_tokens,
                "lm_generation_seconds":result.generation_seconds,
                "mask_seconds":result.mask_seconds,
                "environment_step_seconds":result.environment_step_seconds,
                "environment_probe_seconds":result.environment_probe_seconds,
                "interaction_cost":result.outcome.interaction_cost,
                "observed_probe_count":result.observed_probe_count,
                "actions_used":result.actions_used,
                "probes_used":result.probes_used,
                "probe_work_cost":result.probe_work_cost,
                "probe_cpu_work_units":result.probe_cpu_work_units,
                "probe_cpu_kernel_work_operations":result.probe_cpu_kernel_work_operations,
                "probe_cpu_wall_ns":result.probe_cpu_wall_ns,
                "probe_cpu_task_wall_ns":result.probe_cpu_task_wall_ns,
                "probe_cpu_kernel_wall_ns":result.probe_cpu_kernel_wall_ns,
                "max_transcript_tokens":result.max_transcript_tokens,
                "context_utilization":result.max_transcript_tokens as f64 / config.context as f64,
                "forced_token_count":result.forced_token_count,
                "state_mask_forced_token_count":result.state_mask_forced_token_count,
                "state_mask_pruned_token_count":result.state_mask_pruned_token_count,
                "feedback_seen_token_count":result.feedback_seen_mask.iter().filter(|&&seen| seen).count(),
                "feedback_seen_mask":result.feedback_seen_mask,
                "candidate_memory_plan":result.candidate_memory_plan,
                "observation_omitted_after_abort":result.observation_omitted_after_abort });
                match (split, *feedback_visible) {
                    (Split::Dev, true) => dev_visible.push(row),
                    (Split::Dev, false) => dev_hidden.push(row),
                    (Split::HeldOut, true) => heldout_visible.push(row),
                    (Split::HeldOut, false) => heldout_hidden.push(row),
                    (Split::Train, _) => unreachable!(),
                }
            }
        }
    }
    let evaluation_report = if config.eval_feedback_both {
        serde_json::json!({
            "feedback_visible": {"dev": dev_visible, "heldout": heldout_visible},
            "feedback_hidden": {"dev": dev_hidden, "heldout": heldout_hidden},
            "aggregation_note": "visibility ablations use the same frozen weights and paired seeds but remain separate populations; do not pool their denominators"
        })
    } else {
        if config.feedback_visible {
            serde_json::json!({"dev":dev_visible, "heldout":heldout_visible})
        } else {
            serde_json::json!({"dev":dev_hidden, "heldout":heldout_hidden})
        }
    };
    let schema = if config.eval_feedback_both {
        "cra-on-policy-cognitive-v2"
    } else {
        "cra-on-policy-cognitive-v1"
    };
    let report = serde_json::json!({"schema":schema, "run_config":config, "training_budget":training_budget, "evaluation_budget":evaluation_budget,
        "evaluation_weights_frozen":true,
        "paired_counterfactual_eval":"conditional paired rows share public observation, model fingerprint, and sample seed; forward/reversed is the only hidden-world change. Full model-input and result-token traces are stored per action. The first sampled action is asserted identical before any receipt enters the transcript.",
        "mask_mode":config.mask.as_str(),
        "mask_semantics":match config.mask { MaskMode::Syntax => "fixed syntax grammar only", MaskMode::PublicState => "first action token filtered by public candidate acknowledgements and probe budget; arguments remain syntax-only", MaskMode::PublicParameters => "public candidate state, legal operation capabilities, scale/threshold domains, used candidate IDs, and valid parent lineage filter parameters; duplicate probes are filtered only when the public task contract disallows repeats, while conditional tasks publicly allow repeats; all remaining values are sampled by the model" },
        "method":if config.demo_mode == DemoMode::Off { "stochastic autoregressive policy gradient; each sampled token records the exact behavior-policy support; no fixed teacher or online oracle enumeration" } else { "optional finite scripted demonstrations are separately tagged and trained with masked supervised CE before on-policy policy gradient; the PG phase has no teacher or online oracle enumeration, and demonstrations never enter dev/heldout" },
        "mask_cost_note":"mask_seconds measures next-token support construction inside generation; LM forward cost remains in generation_seconds",
        "context_usage":"each episode records max_transcript_tokens and context_utilization; observation_omitted_after_abort marks a transcript that exceeded model context and is not counted as a successful episode",
        "reward":if config.task == TaskMode::ConditionalComplement { format!("conditional CPU task: successful return = 1 - end_to_end_objective/{CONDITIONAL_WORK_REWARD_SCALE}; failure = -1 - 0.01*c/(1+c), where c is incurred interaction cost. Public-contract analytical upper bound for a successful trajectory is {:.3}, which keeps every success above -1; kernel objective, probe interaction work, action/probe charges, and hardware wall time are reported separately. Training may add probe_bonus and subtract generated_token_count×reasoning_token_cost proxy; neither is used by evaluation.", conditional_success_objective_upper_bound()) } else { "legacy task: failure=-1-0.01*c/(1+c); success=1/(1+selected objective including interaction cost). Training optionally adds probe_bonus once if an actual public probe result entered the transcript and subtracts generated_token_count×reasoning_token_cost proxy; evaluation is unshaped.".to_owned() },
        "feedback_writeback_semantics":if config.feedback_writeback { "enabled: public ProbeObserved event opens recurrent slot write gate for the following prefix; visible/hidden groups share event gate; hidden mode still removes numeric measurements" } else { "disabled: ordinary recurrent write path" },
        "candidate_memory_semantics":if config.candidate_memory { "candidate lanes persist across action calls; public confirmed proposals compose chosen parent lanes, completed receipts update only their owner; training replays from empty bank through the full trajectory" } else { "disabled" },
        "feedback_ablation":"hidden removes measured probe values and measured-cost side channels from later model input; only nominal action/probe charges remain visible in cumulative cost. Per-step result_token_ids record exactly what was encoded, and result_appended marks context truncation.",
        "limitations":"small synthetic CPU experiment; simulator and interaction cost are reported separately from LM generation, masking, and optimizer compute; accepted candidates are external episode state unless candidate-memory is enabled",
        "initial_fingerprint_fnv1a64":format!("{initial_fingerprint:016x}"), "final_fingerprint_fnv1a64":format!("{:016x}",policy_fingerprint(trainer.model())),
        "training":training, "demonstration_training":demonstration_training, "evaluation":evaluation_report, "elapsed_seconds":clock.elapsed().as_secs_f64() });
    println!(
        "{}",
        serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cra_general::Tensor;
    use cra_general::cognitive_probe::{Action, Candidate, CandidatePolicy, OperationId};

    #[test]
    fn progress_bonus_is_optional_and_paid_only_once() {
        assert_eq!(observed_probe_bonus(0, 0.2), 0.0);
        assert_eq!(observed_probe_bonus(1, 0.2), 0.2);
        assert_eq!(observed_probe_bonus(5, 0.2), 0.2);
        assert_eq!(observed_probe_bonus(1, 0.0), 0.0);
    }

    #[test]
    fn conditional_reward_is_linear_and_all_feasible_cpu_successes_beat_failure() {
        let make = |cost: f64, failure| SelectedOutcome {
            failure,
            policy_objective: cost,
            interaction_cost: 0.0,
            objective_with_interaction_cost: cost,
            cpu_work_operations: None,
            cpu_wall_ns: None,
            cpu_kernel_wall_ns: None,
            cpu_probe_work_units: None,
            cpu_probe_kernel_work_operations: None,
            cpu_probe_wall_ns: None,
            cpu_probe_task_wall_ns: None,
            cpu_probe_kernel_wall_ns: None,
        };
        let low = make(10_000.0, None);
        let high = make(20_000.0, None);
        let failure = make(
            1_000_000.0,
            Some(cra_general::cognitive_probe::EvaluationFailure::StoppedWithoutFinal),
        );
        assert!(
            task_reward(&low, TaskMode::ConditionalComplement)
                > task_reward(&high, TaskMode::ConditionalComplement)
        );
        assert_eq!(task_reward(&low, TaskMode::ConditionalComplement), 0.9);
        assert_eq!(task_reward(&high, TaskMode::ConditionalComplement), 0.8);
        assert_eq!(task_reward(&failure, TaskMode::ConditionalComplement), -1.0);
        assert!(
            task_reward(&failure, TaskMode::ConditionalComplement)
                < task_reward(&high, TaskMode::ConditionalComplement)
        );
        assert!((task_reward(&low, TaskMode::Legacy) - 1.0 / 10_001.0).abs() < 1e-12);
    }

    #[test]
    fn conditional_reward_bound_keeps_every_success_above_failure() {
        let bound = conditional_success_objective_upper_bound();
        assert!(bound < 2.0 * CONDITIONAL_WORK_REWARD_SCALE);
        let worst_success = 1.0 - bound / CONDITIONAL_WORK_REWARD_SCALE;
        assert!(worst_success > -1.0);
        assert!(worst_success.is_finite());
    }

    #[test]
    fn public_cpu_cost_scale_keeps_feasible_workloads_inside_reward_range() {
        use cra_general::cognitive_probe::{Action, ScaleDomain};
        use cra_general::conditional_env::{
            ConditionalFamily, ConditionalWorld, make_conditional_episode,
        };

        for family in [
            ConditionalFamily::Complementary,
            ConditionalFamily::NoComplement,
            ConditionalFamily::HighRoutingCost,
            ConditionalFamily::NoisyComplementary,
        ] {
            for world in [ConditionalWorld::Forward, ConditionalWorld::Reversed] {
                let mut episode = make_conditional_episode(
                    Split::HeldOut,
                    91,
                    family as usize,
                    ProbeBudget {
                        max_actions: 4,
                        max_probes: 1,
                        action_cost: 0.01,
                        probe_cost: 0.1,
                    },
                    family,
                    world,
                    ScaleDomain { min: 1, max: 255 },
                )
                .unwrap();
                episode.step(Action::Propose {
                    candidate: single("c0", OperationId::A),
                });
                episode.step(Action::Probe {
                    candidate_id: "c0".into(),
                    scale: 255,
                });
                episode.step(Action::Accept {
                    candidate_id: "c0".into(),
                });
                episode.step(Action::Finalize {
                    candidate_id: "c0".into(),
                });
                let selected = episode.selected_outcome().unwrap();
                assert!(selected.failure.is_none());
                assert!(selected.objective_with_interaction_cost < CONDITIONAL_WORK_REWARD_SCALE);
                assert!(task_reward(&selected, TaskMode::ConditionalComplement) > 0.0);
            }
        }
    }

    /// An intervention test, not a claim of learned decision quality: changing
    /// one observed probe value must be able to affect a recurrent slot gate,
    /// and an action loss must have a gradient path to that gate's parameters.
    #[test]
    fn observed_probe_can_reach_multiround_write_gate_and_action_gradient() {
        let mut episode = make_episode(Split::Train, 41, 0, ProbeBudget::default()).unwrap();
        let mut prefix = vec![codec::BOS];
        prefix.extend(codec::encode_observation(episode.observe()).unwrap());
        prefix.push(codec::ACTION_PROMPT);
        let proposal = Action::Propose {
            candidate: Candidate {
                id: "c0".into(),
                policy: CandidatePolicy::Single {
                    operation: OperationId::A,
                },
                parents: vec![],
            },
        };
        prefix.extend(codec::encode_action(&proposal).unwrap());
        let proposed = episode.step(proposal);
        prefix.extend(codec::encode_step_outcome(&proposed, 0).unwrap());
        prefix.push(codec::ACTION_PROMPT);
        let scale = episode.observe().legal_operations.scale_domain.min;
        let probe = Action::Probe {
            candidate_id: "c0".into(),
            scale,
        };
        prefix.extend(codec::encode_action(&probe).unwrap());
        let mut first = episode.step(probe);
        assert_eq!(first.observation.probe_feedback.len(), 1);
        first.observation.probe_feedback[0].objective_cost = 1.0;
        let mut second = first.clone();
        second.observation.probe_feedback[0].objective_cost = 4.0;
        let make_prefix = |outcome: &cra_general::cognitive_probe::StepOutcome| {
            let mut ids = prefix.clone();
            ids.extend(codec::encode_step_outcome(outcome, 0).unwrap());
            ids.push(codec::ACTION_PROMPT);
            ids
        };
        let first_ids = make_prefix(&first);
        let second_ids = make_prefix(&second);
        assert_eq!(first_ids.len(), second_ids.len());
        assert_ne!(first_ids, second_ids);
        let config = LmConfig::new(codec::VOCAB_SIZE, 4, 2, 2, 128).unwrap();
        let model = GeneralCraLm::new_with_rounds(config, init_lm(&config, 11), 2).unwrap();
        let first_batch = TokenBatch::from_i64(vec![1, first_ids.len()], first_ids, None).unwrap();
        let second_batch =
            TokenBatch::from_i64(vec![1, second_ids.len()], second_ids, None).unwrap();
        let first_forward = model.forward_low_memory(&first_batch).unwrap();
        let second_forward = model.forward_low_memory(&second_batch).unwrap();
        let first_gate = first_forward
            .value("core.rounds.1.write_gate")
            .expect("round gate diagnostic");
        let second_gate = second_forward
            .value("core.rounds.1.write_gate")
            .expect("round gate diagnostic");
        let width = config.width * config.slots;
        assert_ne!(
            &first_gate.data()[first_gate.numel() - width..],
            &second_gate.data()[second_gate.numel() - width..],
            "a changed visible receipt should be able to alter the final target's gate"
        );

        let accept = codec::encode_action(&Action::Accept {
            candidate_id: "c0".into(),
        })
        .unwrap()[0];
        let allowed = codec::allowed_next_tokens(&[]).unwrap();
        let row_start = first_forward.logits().numel() - codec::VOCAB_SIZE;
        let probabilities =
            masked_probabilities(&first_forward.logits().data()[row_start..], &allowed, 1.0)
                .unwrap();
        let mut cotangent = vec![0.0; first_forward.logits().numel()];
        for (&token, probability) in allowed.iter().zip(probabilities) {
            cotangent[row_start + token as usize] =
                probability - if token == accept { 1.0 } else { 0.0 };
        }
        let seed = Tensor::from_vec(first_forward.logits().shape().to_vec(), cotangent).unwrap();
        let gradients = first_forward.backward(&seed).unwrap();
        let gate_grad = gradients.param("core.write_gate.weight").unwrap();
        assert!(gate_grad.iter().all(|v| v.is_finite()));
        assert!(
            gate_grad.iter().any(|v| *v != 0.0),
            "action loss must reach the shared write gate"
        );
    }

    #[test]
    fn feedback_ablation_removes_measurements_but_preserves_event_and_budget() {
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
        let scale = episode.observe().legal_operations.scale_domain.min;
        let probed = episode.step(Action::Probe {
            candidate_id: "c0".into(),
            scale,
        });
        assert_eq!(probed.observation.probe_feedback.len(), 1);
        let shown = observation_for_model(&probed, true);
        let hidden = observation_for_model(&probed, false);
        assert_eq!(shown, probed);
        assert_eq!(hidden.event, probed.event);
        assert_eq!(hidden.observation.budget, probed.observation.budget);
        assert!(hidden.observation.probe_feedback.is_empty());
    }

    #[test]
    fn hidden_feedback_removes_probe_values_and_cost_side_channels_from_tokens() {
        use cra_general::cognitive_probe::ScaleDomain;
        use cra_general::conditional_env::{
            ConditionalFamily, ConditionalWorld, make_conditional_episode,
        };

        let mut episode = make_conditional_episode(
            Split::Train,
            47,
            0,
            ProbeBudget {
                max_actions: 8,
                max_probes: 2,
                action_cost: 0.01,
                probe_cost: 0.1,
            },
            ConditionalFamily::Complementary,
            ConditionalWorld::Forward,
            ScaleDomain { min: 1, max: 64 },
        )
        .unwrap();
        episode.step(Action::Propose {
            candidate: single("c0", OperationId::A),
        });
        let probed = episode.step(Action::Probe {
            candidate_id: "c0".into(),
            scale: 32,
        });
        assert_eq!(probed.observation.probe_feedback.len(), 1);
        let mut lower_cost = probed.clone();
        let mut higher_cost = probed;
        lower_cost.observation.probe_feedback[0].objective_cost = 100.0;
        lower_cost.observation.probe_feedback[0].work_cost = 90.0;
        lower_cost.observation.probe_feedback[0].cpu_task_wall_ns = Some(1);
        lower_cost.observation.budget.accumulated_interaction_cost = 100.0;
        higher_cost.observation.probe_feedback[0].objective_cost = 8_000.0;
        higher_cost.observation.probe_feedback[0].work_cost = 8_100.0;
        higher_cost.observation.probe_feedback[0].cpu_task_wall_ns = Some(9_000_000);
        higher_cost.observation.budget.accumulated_interaction_cost = 9_000.0;

        let visible_low = observation_for_model(&lower_cost, true);
        let visible_high = observation_for_model(&higher_cost, true);
        assert_ne!(
            codec::encode_step_outcome(&visible_low, 0).unwrap(),
            codec::encode_step_outcome(&visible_high, 0).unwrap()
        );
        let hidden_low = observation_for_model(&lower_cost, false);
        let hidden_high = observation_for_model(&higher_cost, false);
        assert!(hidden_low.observation.probe_feedback.is_empty());
        assert!(hidden_high.observation.probe_feedback.is_empty());
        let nominal = |budget: cra_general::cognitive_probe::BudgetView| {
            f64::from(budget.actions_used) * budget.action_cost
                + f64::from(budget.probes_used) * budget.probe_cost
        };
        assert_eq!(
            hidden_low.observation.budget.accumulated_interaction_cost,
            nominal(hidden_low.observation.budget)
        );
        assert_eq!(
            hidden_high.observation.budget.accumulated_interaction_cost,
            nominal(hidden_high.observation.budget)
        );
        assert_eq!(
            codec::encode_step_outcome(&hidden_low, 0).unwrap(),
            codec::encode_step_outcome(&hidden_high, 0).unwrap(),
            "hidden costs must not leak through receipt or cumulative interaction accounting"
        );
    }

    #[test]
    fn sampled_multiround_episodes_update_policy_without_a_teacher() {
        let config = Config {
            task: TaskMode::Legacy,
            demo_mode: DemoMode::Off,
            demo_episodes: 0,
            eval_feedback_both: false,
            seed: 42,
            updates: 1,
            episodes_per_update: 2,
            dev_episodes: 0,
            heldout_episodes: 0,
            width: 2,
            slots: 2,
            pairs: 2,
            rounds: 2,
            context: 128,
            max_action_tokens: 16,
            max_actions: 6,
            train_max_probes: 2,
            eval_max_probes: 2,
            lr: 0.001,
            reasoning_token_cost: 0.0,
            probe_bonus: 0.0,
            feedback_visible: true,
            feedback_writeback: true,
            candidate_memory: false,
            mask: MaskMode::PublicParameters,
            baseline: BaselineMode::LeaveOneOut,
        };
        let lm = LmConfig::new(
            codec::VOCAB_SIZE,
            config.width,
            config.slots,
            config.pairs,
            config.context,
        )
        .unwrap();
        let model =
            GeneralCraLm::new_with_rounds(lm, init_lm(&lm, config.seed), config.rounds).unwrap();
        let mut trainer = Trainer::new(
            model,
            TrainConfig {
                lr: config.lr,
                beta1: 0.9,
                beta2: 0.95,
                epsilon: 1e-8,
                weight_decay: 0.0,
                max_grad_norm: 1.0,
            },
        )
        .unwrap();
        let before = policy_fingerprint(trainer.model());
        let budget = ProbeBudget {
            max_actions: 6,
            max_probes: 2,
            action_cost: 0.01,
            probe_cost: 0.1,
        };
        let mut trajectories = Vec::new();
        let mut feedback_masks = Vec::new();
        for index in 0..2 {
            let result = rollout(
                trainer.model(),
                Split::Train,
                500,
                index,
                900 + index as u64,
                budget,
                config,
                config.feedback_visible,
            )
            .unwrap();
            assert!(!result.trace.is_empty());
            assert!(result.offline_benefit.is_none());
            assert_eq!(result.offline_evaluation_seconds, 0.0);
            assert_eq!(
                result.feedback_seen_mask.len(),
                result.policy_episode.as_ref().unwrap().token_ids.len()
            );
            feedback_masks.push(result.feedback_seen_mask);
            trajectories.push(result.policy_episode.expect("model emitted action tokens"));
        }
        apply_batch_baseline(&mut trajectories, config.baseline).unwrap();
        let report = trainer
            .train_policy_gradient_batch_with_feedback_masks(
                &trajectories,
                &feedback_masks,
                config.lr,
                PolicyGradientConfig::default(),
            )
            .unwrap();
        assert_eq!(report.episodes, 2);
        assert_eq!(report.step, 1);
        assert!(report.grad_norm > 0.0 && report.grad_norm.is_finite());
        assert_ne!(before, policy_fingerprint(trainer.model()));
    }

    #[test]
    fn public_state_rollout_uses_pruned_support_in_policy_update() {
        let config = Config {
            context: 128,
            width: 2,
            slots: 2,
            pairs: 2,
            rounds: 2,
            max_actions: 2,
            train_max_probes: 1,
            eval_max_probes: 1,
            max_action_tokens: 16,
            mask: MaskMode::PublicParameters,
            ..Config::default()
        };
        let lm = LmConfig::new(codec::VOCAB_SIZE, 2, 2, 2, config.context).unwrap();
        let model = GeneralCraLm::new_with_rounds(lm, init_lm(&lm, 42), 2).unwrap();
        let mut trainer = Trainer::new(
            model,
            TrainConfig {
                lr: config.lr,
                beta1: 0.9,
                beta2: 0.95,
                epsilon: 1e-8,
                weight_decay: 0.0,
                max_grad_norm: 1.0,
            },
        )
        .unwrap();
        let result = rollout(
            trainer.model(),
            Split::Train,
            500,
            0,
            900,
            ProbeBudget {
                max_actions: 2,
                max_probes: 1,
                action_cost: 0.01,
                probe_cost: 0.1,
            },
            config,
            config.feedback_visible,
        )
        .unwrap();
        assert!(result.state_mask_pruned_token_count > 0);
        let episode = result.policy_episode.expect("model emitted action tokens");
        assert_eq!(episode.sampled_tokens[0].allowed_token_ids.len(), 2);
        let report = trainer
            .train_policy_gradient_batch(&[episode], config.lr, PolicyGradientConfig::default())
            .unwrap();
        assert_eq!(report.episodes, 1);
        assert!(report.grad_norm.is_finite());
    }

    #[test]
    fn sampled_probe_opens_feedback_writeback_and_replays() {
        let config = Config {
            seed: 42,
            width: 2,
            slots: 2,
            pairs: 2,
            rounds: 2,
            context: 128,
            mask: MaskMode::PublicParameters,
            feedback_writeback: true,
            ..Config::default()
        };
        let lm = LmConfig::new(codec::VOCAB_SIZE, 2, 2, 2, config.context).unwrap();
        let model = GeneralCraLm::new_with_rounds(lm, init_lm(&lm, config.seed), 2).unwrap();
        let mut trainer = Trainer::new(
            model,
            TrainConfig {
                lr: config.lr,
                beta1: 0.9,
                beta2: 0.95,
                epsilon: 1e-8,
                weight_decay: 0.0,
                max_grad_norm: 1.0,
            },
        )
        .unwrap();
        let result = rollout(
            trainer.model(),
            Split::Train,
            config.seed ^ 0x5452_4149_4e00_0000,
            3,
            config.seed ^ 0x5341_4d50_4c45_0000 ^ 3,
            ProbeBudget {
                max_actions: 8,
                max_probes: 3,
                action_cost: 0.01,
                probe_cost: 0.1,
            },
            config,
            config.feedback_visible,
        )
        .unwrap();
        assert!(result.observed_probe_count > 0);
        assert!(result.feedback_seen_mask.iter().any(|&seen| seen));
        let episode = result.policy_episode.expect("sampled tokens");
        let report = trainer
            .train_policy_gradient_batch_with_feedback_masks(
                &[episode],
                &[result.feedback_seen_mask],
                config.lr,
                PolicyGradientConfig::default(),
            )
            .unwrap();
        assert!(report.grad_norm.is_finite() && report.grad_norm > 0.0);
    }

    #[test]
    fn sampled_candidate_probe_replays_persistent_memory_in_policy_update() {
        let config = Config {
            seed: 42,
            width: 2,
            slots: 2,
            pairs: 2,
            rounds: 2,
            context: 128,
            mask: MaskMode::PublicParameters,
            candidate_memory: true,
            ..Config::default()
        };
        let lm = LmConfig::new(codec::VOCAB_SIZE, 2, 2, 2, config.context).unwrap();
        let model = GeneralCraLm::new_with_rounds(lm, init_lm(&lm, config.seed), 2).unwrap();
        let mut trainer = Trainer::new(
            model,
            TrainConfig {
                lr: config.lr,
                beta1: 0.9,
                beta2: 0.95,
                epsilon: 1e-8,
                weight_decay: 0.0,
                max_grad_norm: 1.0,
            },
        )
        .unwrap();
        let result = rollout(
            trainer.model(),
            Split::Train,
            config.seed ^ 0x5452_4149_4e00_0000,
            3,
            config.seed ^ 0x5341_4d50_4c45_0000 ^ 3,
            ProbeBudget {
                max_actions: 8,
                max_probes: 3,
                action_cost: 0.01,
                probe_cost: 0.1,
            },
            config,
            config.feedback_visible,
        )
        .unwrap();
        assert!(result.observed_probe_count > 0);
        assert!(result.offline_benefit.is_none());
        let memory = result.candidate_memory_plan.expect("candidate replay plan");
        let encoded = serde_json::to_value(&memory).unwrap();
        assert!(
            encoded["events_by_token"]
                .as_array()
                .unwrap()
                .iter()
                .any(|event| event.get("ProbeObserved").is_some())
        );
        let trajectory = CandidateMemoryPolicyEpisode {
            policy: result.policy_episode.expect("sampled trajectory"),
            memory,
        };
        let before = policy_fingerprint(trainer.model());
        let mut mismatched = trajectory.clone();
        mismatched.policy.token_ids[0] = 0;
        assert!(
            trainer
                .train_policy_gradient_batch_with_candidate_memory(
                    &[mismatched],
                    config.lr,
                    PolicyGradientConfig::default(),
                )
                .is_err()
        );
        assert_eq!(before, policy_fingerprint(trainer.model()));
        let report = trainer
            .train_policy_gradient_batch_with_candidate_memory(
                &[trajectory],
                config.lr,
                PolicyGradientConfig::default(),
            )
            .unwrap();
        assert!(report.grad_norm.is_finite() && report.grad_norm > 0.0);
    }
}
