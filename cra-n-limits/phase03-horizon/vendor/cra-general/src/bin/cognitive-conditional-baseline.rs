//! Independent heldout-only baselines for the controlled conditional CPU task.
//!
//! This binary does not train or update a model. It reads the public task
//! metadata and matched evaluation budget from a cognitive-policy report,
//! reconstructs each heldout episode, and runs two deterministic policies:
//! one fixed Single(A), and one small endpoint crossover heuristic. Policy
//! decisions use only public scale bounds and the same logarithmic receipt
//! buckets emitted by the LM token codec. Hidden family/world fields are used
//! only to reconstruct the evaluator after the decision policy is selected.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::time::Instant;

use cra_general::cognitive_probe::{
    Action, ActionEvent, Candidate, CandidatePolicy, Episode, OfflineCandidateBenefit, OperationId,
    ProbeBudget, ProbeFeedback, ScaleDomain, SelectedOutcome, Split, StepOutcome,
};
use cra_general::conditional_env::{ConditionalFamily, ConditionalWorld, make_conditional_episode};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Clone)]
struct Config {
    report_path: String,
}

impl Config {
    fn parse(args: impl IntoIterator<Item = String>) -> Result<Option<Self>, String> {
        let mut report_path = None;
        let mut args = args.into_iter();
        while let Some(flag) = args.next() {
            if flag == "--help" || flag == "-h" {
                return Ok(None);
            }
            let raw = args
                .next()
                .ok_or_else(|| format!("{flag} requires a value"))?;
            match flag.as_str() {
                "--model-report" => report_path = Some(raw),
                _ => return Err(format!("unknown argument {flag}\n{}", usage())),
            }
        }
        Ok(Some(Self {
            report_path: report_path.ok_or("--model-report is required")?,
        }))
    }
}

fn usage() -> &'static str {
    "usage: cognitive-conditional-baseline --model-report PATH\nReads evaluation.feedback_visible.heldout from a conditional cognitive-policy JSON report. Runs fixed Single(A) and a public-receipt endpoint-routing heuristic with the report's exact action/probe budget. This is an independent evaluation control; it is never used for model training."
}

#[derive(Debug, Clone, Deserialize)]
struct SourceTaskMetadata {
    pair_index: usize,
    family: ConditionalFamily,
    world: ConditionalWorld,
    public_scale_domain: ScaleDomain,
    public_deployment_scales: Vec<u32>,
    cpu_work_horizon: u32,
}

#[derive(Debug, Deserialize)]
struct SourceEpisode {
    index: usize,
    seed: u64,
    sample_seed: u64,
    task_episode: SourceTaskMetadata,
    initial_observation_fingerprint: String,
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
enum Arm {
    SingleA,
    EndpointRoute,
}

impl Arm {
    fn label(self) -> &'static str {
        match self {
            Self::SingleA => "single_a",
            Self::EndpointRoute => "endpoint_route_heuristic",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
struct PublicReceipt {
    candidate_id: String,
    scale: u32,
    /// Exact bucket used by cognitive-probe's public metric token codec.
    objective_bucket: u8,
    work_bucket: u8,
    residual_bucket: u8,
    /// Retained for audit only; policy selection never reads these raw values.
    objective_cost_raw_audit: f64,
    work_cost_raw_audit: f64,
    residual_work_raw_audit: f64,
}

impl PublicReceipt {
    fn from_feedback(feedback: &ProbeFeedback) -> Self {
        Self {
            candidate_id: feedback.candidate_id.clone(),
            scale: feedback.scale,
            objective_bucket: metric_bucket(feedback.objective_cost),
            work_bucket: metric_bucket(feedback.work_cost),
            residual_bucket: metric_bucket(feedback.residual_work),
            objective_cost_raw_audit: feedback.objective_cost,
            work_cost_raw_audit: feedback.work_cost,
            residual_work_raw_audit: feedback.residual_work,
        }
    }
}

#[derive(Debug, Serialize)]
struct TraceRow {
    action: Action,
    event: ActionEvent,
    action_count: u32,
    probe_count: u32,
    nominal_interaction_cost: f64,
    receipt: Option<PublicReceipt>,
}

#[derive(Debug, Serialize)]
struct BucketScore {
    name: &'static str,
    min_scale: u32,
    max_scale: u32,
    workload_count: usize,
    mean_policy_objective: Option<f64>,
    mean_best_fixed_objective: Option<f64>,
    mean_regression_vs_best_fixed: Option<f64>,
    mean_net_regression_after_interaction_cost: Option<f64>,
    mean_policy_cpu_work_operations: Option<f64>,
    mean_policy_cpu_task_wall_ns: Option<f64>,
}

#[derive(Debug, Serialize)]
struct EpisodeResult {
    arm: Arm,
    source_index: usize,
    source_seed: u64,
    source_sample_seed: u64,
    pair_index: usize,
    family: ConditionalFamily,
    world: ConditionalWorld,
    public_scale_domain: ScaleDomain,
    reconstructed_initial_observation_fingerprint: String,
    selected_policy: CandidatePolicy,
    decision_rule: String,
    actions_used: u32,
    probes_used: u32,
    decision_wall_seconds: f64,
    offline_evaluation_wall_seconds: f64,
    selected_outcome: SelectedOutcome,
    selected_candidate_benefit_offline: OfflineCandidateBenefit,
    bucket_scores: Vec<BucketScore>,
    trace: Vec<TraceRow>,
}

fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("cognitive-conditional-baseline: {error}");
            std::process::ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let Some(config) = Config::parse(env::args().skip(1))? else {
        println!("{}", usage());
        return Ok(());
    };
    let process_started = Instant::now();
    let report_text = fs::read_to_string(&config.report_path)
        .map_err(|error| format!("cannot read model report {}: {error}", config.report_path))?;
    let source: Value = serde_json::from_str(&report_text)
        .map_err(|error| format!("model report is not valid JSON: {error}"))?;
    if source["run_config"]["task"].as_str() != Some("conditional-complement") {
        return Err("model report must use --task conditional-complement".into());
    }
    let budget: ProbeBudget = serde_json::from_value(source["evaluation_budget"].clone())
        .map_err(|error| format!("model report has no valid evaluation_budget: {error}"))?;
    if budget.max_actions < 12 || budget.max_probes < 6 {
        return Err(format!(
            "endpoint confirmation needs at least 12 actions and 6 probes; report budget is {}/{}; rerun cognitive-policy with --max-actions 15 --eval-max-probes 6",
            budget.max_actions, budget.max_probes
        ));
    }
    let heldout = source
        .pointer("/evaluation/feedback_visible/heldout")
        .and_then(Value::as_array)
        .ok_or("model report must contain evaluation.feedback_visible.heldout")?;
    if heldout.is_empty() {
        return Err("evaluation.feedback_visible.heldout is empty".into());
    }

    let tasks = parse_heldout_tasks(heldout)?;
    let heldout_task_count = tasks.len();
    let mut results = Vec::with_capacity(heldout_task_count * 2);
    for task in &tasks {
        for arm in [Arm::SingleA, Arm::EndpointRoute] {
            let started = Instant::now();
            let mut episode = make_conditional_episode(
                Split::HeldOut,
                task.seed,
                task.metadata.pair_index,
                budget,
                task.metadata.family,
                task.metadata.world,
                task.metadata.public_scale_domain,
            )
            .map_err(|error| {
                format!("cannot reconstruct heldout episode {}: {error}", task.index)
            })?;
            let initial_observation = serde_json::to_vec(episode.observe())
                .map_err(|error| format!("cannot encode reconstructed observation: {error}"))?;
            let reconstructed_initial_observation_fingerprint =
                fingerprint_bytes(&initial_observation);
            if reconstructed_initial_observation_fingerprint != task.initial_observation_fingerprint
            {
                return Err(format!(
                    "reconstructed public observation fingerprint differs for source row {}",
                    task.index
                ));
            }
            if episode
                .observe()
                .legal_operations
                .objective
                .cpu_work_horizon
                != Some(task.metadata.cpu_work_horizon)
                || episode.observe().legal_operations.evaluation_scales
                    != task.metadata.public_deployment_scales
            {
                return Err(format!(
                    "reconstructed public CPU contract differs for source row {}",
                    task.index
                ));
            }
            // Decision code receives only the Episode's public observation and
            // public scale endpoints; family/world remain outside this call.
            let (selected_policy, decision_rule, trace) =
                run_policy(arm, &mut episode, task.metadata.public_scale_domain)?;
            let decision_wall_seconds = started.elapsed().as_secs_f64();
            if !episode.is_terminal() {
                return Err(format!(
                    "arm {} did not terminate episode {}",
                    arm.label(),
                    task.index
                ));
            }
            let actions_used = episode.observe().budget.actions_used;
            let probes_used = episode.observe().budget.probes_used;
            let eval_started = Instant::now();
            let selected_outcome = episode.selected_outcome().map_err(|error| {
                format!(
                    "selected outcome failed for episode {}: {error}",
                    task.index
                )
            })?;
            let selected_candidate_benefit_offline = episode
                .selected_candidate_benefit_offline()
                .map_err(|error| {
                format!(
                    "offline fixed-single comparison failed for episode {}: {error}",
                    task.index
                )
            })?;
            let offline_evaluation_wall_seconds = eval_started.elapsed().as_secs_f64();
            let bucket_scores = score_buckets(
                &selected_candidate_benefit_offline,
                task.metadata.public_scale_domain,
            );
            results.push(EpisodeResult {
                arm,
                source_index: task.index,
                source_seed: task.seed,
                source_sample_seed: task.sample_seed,
                pair_index: task.metadata.pair_index,
                family: task.metadata.family,
                world: task.metadata.world,
                public_scale_domain: task.metadata.public_scale_domain,
                reconstructed_initial_observation_fingerprint,
                selected_policy,
                decision_rule,
                actions_used,
                probes_used,
                decision_wall_seconds,
                offline_evaluation_wall_seconds,
                selected_outcome,
                selected_candidate_benefit_offline,
                bucket_scores,
                trace,
            });
        }
    }

    let report = json!({
        "schema": "cra-conditional-independent-baseline-v1",
        "claim_scope": "independent deterministic evaluation references; not training data, not learned reasoning, and not evidence of human-like cognition",
        "source_report": config.report_path,
        "source_selection": "only evaluation.feedback_visible.heldout is used; feedback_hidden rows are not pooled into the denominator",
        "decision_information": "policy code receives only public scale endpoints, supported-operation capabilities, and quantized public probe receipts. Family/world metadata is used solely to reconstruct the heldout evaluator and is never passed into the decision function. Raw receipt values are logged for audit after quantization but never used for a decision.",
        "arms": [
            {"id":"single_a", "description":"propose Single(A), probe at public min/max, accept and finalize"},
            {"id":"endpoint_route_heuristic", "description":"probe A/B at public min/max; if quantized endpoint winners differ, propose one midpoint ByScale route, probe both endpoints, and accept it only when its mean quantized receipt tuple beats both fixed candidates; otherwise select the best fixed endpoint mean"}
        ],
        "receipt_codec": {
            "decision_fields":["objective_bucket","work_bucket","residual_bucket"],
            "bucket_rule":"round(2 * log2(1 + max(value, 0))) clipped to 0..31; this matches cognitive-probe metric_token quantization",
            "tie_rule":"compare bucket tuples lexicographically; equal buckets choose A at a single endpoint; equal endpoint sums choose Single(A); no unquantized tie break"
        },
        "matching": {
            "heldout_rows": heldout_task_count,
            "arms_per_row": 2,
            "hard_budget": budget,
            "interaction_cost_rule":"Episode charges actual action/probe costs and CPU probe work at the public 64-work horizon; the baselines share the report's exact action/probe caps and prices",
            "pairing":"each source heldout row is reconstructed with its recorded seed, pair_index, family, world, and public scale domain; baseline arms share the same reconstructed episode inputs"
        },
        "score_summary": summarize(&results),
        "episodes": results,
        "runtime": {"process_wall_seconds": process_started.elapsed().as_secs_f64()},
        "statistical_note":"forward/reversed episodes are matched counterfactuals, not independent seeds; the source report may contain only one pair, so general claims require additional seeds",
        "compute_note":"decision wall time covers environment construction and policy actions; selected-outcome and bounded fixed-single offline scoring time is reported separately. CPU work operations, probe work units, kernel wall time, and task wall time are retained in each selected outcome/benefit and receipt trace. No full DSL oracle route search runs in this binary; these metrics do not represent matched LM FLOPs or hardware energy."
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&report).map_err(|error| error.to_string())?
    );
    Ok(())
}

#[derive(Debug, Clone)]
struct HeldoutTask {
    index: usize,
    seed: u64,
    sample_seed: u64,
    initial_observation_fingerprint: String,
    metadata: SourceTaskMetadata,
}

fn parse_heldout_tasks(rows: &[Value]) -> Result<Vec<HeldoutTask>, String> {
    let mut tasks = Vec::with_capacity(rows.len());
    for row in rows {
        let source: SourceEpisode = serde_json::from_value(row.clone()).map_err(|error| {
            format!("heldout row is missing conditional task metadata: {error}")
        })?;
        if row["split"].as_str() != Some("held_out") {
            return Err(format!("source row {} is not held out", source.index));
        }
        if tasks.iter().any(|existing: &HeldoutTask| {
            existing.metadata.pair_index == source.task_episode.pair_index
                && existing.metadata.world == source.task_episode.world
        }) {
            return Err(format!(
                "duplicate world row for pair {}",
                source.task_episode.pair_index
            ));
        }
        tasks.push(HeldoutTask {
            index: source.index,
            seed: source.seed,
            sample_seed: source.sample_seed,
            initial_observation_fingerprint: source.initial_observation_fingerprint,
            metadata: source.task_episode,
        });
    }
    let mut pairs: BTreeMap<usize, Vec<&HeldoutTask>> = BTreeMap::new();
    for task in &tasks {
        pairs
            .entry(task.metadata.pair_index)
            .or_default()
            .push(task);
    }
    for (pair_index, pair) in pairs {
        if pair.len() != 2
            || pair
                .iter()
                .filter(|task| task.metadata.world == ConditionalWorld::Forward)
                .count()
                != 1
            || pair
                .iter()
                .filter(|task| task.metadata.world == ConditionalWorld::Reversed)
                .count()
                != 1
        {
            return Err(format!(
                "heldout pair {pair_index} must contain one forward and one reversed world"
            ));
        }
        let left = pair[0];
        let right = pair[1];
        if left.seed != right.seed
            || left.sample_seed != right.sample_seed
            || left.metadata.family != right.metadata.family
            || left.metadata.public_scale_domain != right.metadata.public_scale_domain
            || left.metadata.public_deployment_scales != right.metadata.public_deployment_scales
            || left.metadata.cpu_work_horizon != right.metadata.cpu_work_horizon
        {
            return Err(format!(
                "heldout pair {pair_index} does not share seed/domain/family"
            ));
        }
    }
    tasks.sort_by_key(|task| task.index);
    Ok(tasks)
}

fn run_policy(
    arm: Arm,
    episode: &mut Episode,
    domain: ScaleDomain,
) -> Result<(CandidatePolicy, String, Vec<TraceRow>), String> {
    let public = episode.observe();
    if !public.legal_operations.scale_domain.contains(domain.min)
        || !public.legal_operations.scale_domain.contains(domain.max)
        || !public.legal_operations.allow_repeated_probes
        || !public
            .legal_operations
            .supported_policies
            .contains(&cra_general::cognitive_probe::PolicyForm::ByScale)
    {
        return Err("reconstructed public contract does not support endpoint routing".into());
    }
    for operation in [OperationId::A, OperationId::B] {
        if !public
            .legal_operations
            .operations
            .iter()
            .any(|spec| spec.id == operation && spec.can_run_alone)
        {
            return Err(format!(
                "public contract does not support Single({operation:?})"
            ));
        }
    }
    match arm {
        Arm::SingleA => run_single_a(episode, domain),
        Arm::EndpointRoute => run_endpoint_route(episode, domain),
    }
}

fn run_single_a(
    episode: &mut Episode,
    domain: ScaleDomain,
) -> Result<(CandidatePolicy, String, Vec<TraceRow>), String> {
    let mut trace = Vec::new();
    propose(
        episode,
        "c0",
        CandidatePolicy::Single {
            operation: OperationId::A,
        },
        vec![],
        &mut trace,
    )?;
    probe(episode, "c0", domain.min, &mut trace)?;
    probe(episode, "c0", domain.max, &mut trace)?;
    accept_and_finalize(episode, "c0", &mut trace)?;
    Ok((
        CandidatePolicy::Single {
            operation: OperationId::A,
        },
        "fixed public operation A; endpoint measurements do not change the policy".into(),
        trace,
    ))
}

fn run_endpoint_route(
    episode: &mut Episode,
    domain: ScaleDomain,
) -> Result<(CandidatePolicy, String, Vec<TraceRow>), String> {
    let mut trace = Vec::new();
    let single_a = CandidatePolicy::Single {
        operation: OperationId::A,
    };
    let single_b = CandidatePolicy::Single {
        operation: OperationId::B,
    };
    propose(episode, "c0", single_a, vec![], &mut trace)?;
    propose(episode, "c1", single_b, vec![], &mut trace)?;
    let a_low = probe(episode, "c0", domain.min, &mut trace)?;
    let b_low = probe(episode, "c1", domain.min, &mut trace)?;
    let a_high = probe(episode, "c0", domain.max, &mut trace)?;
    let b_high = probe(episode, "c1", domain.max, &mut trace)?;

    let low_winner = endpoint_winner(&a_low, &b_low);
    let high_winner = endpoint_winner(&a_high, &b_high);
    let best_fixed = fixed_winner(&a_low, &a_high, &b_low, &b_high);
    if low_winner == high_winner {
        accept_and_finalize(episode, candidate_for(best_fixed), &mut trace)?;
        return Ok((
            CandidatePolicy::Single {
                operation: best_fixed,
            },
            format!("quantized endpoint winners agree on {best_fixed:?}; no route was generated"),
            trace,
        ));
    }

    let threshold = domain.min + (domain.max - domain.min) / 2 + 1;
    let below = low_winner;
    let at_or_above = high_winner;
    let below_id = candidate_for(below);
    let above_id = candidate_for(at_or_above);
    let route_policy = CandidatePolicy::ByScale {
        threshold,
        below,
        at_or_above,
    };
    propose(
        episode,
        "c2",
        route_policy.clone(),
        vec![below_id.into(), above_id.into()],
        &mut trace,
    )?;
    let route_low = probe(episode, "c2", domain.min, &mut trace)?;
    let route_high = probe(episode, "c2", domain.max, &mut trace)?;
    let route_sum = receipt_sum(&route_low, &route_high);
    let a_sum = receipt_sum(&a_low, &a_high);
    let b_sum = receipt_sum(&b_low, &b_high);
    if route_sum < a_sum.min(b_sum) {
        accept_and_finalize(episode, "c2", &mut trace)?;
        Ok((
            route_policy,
            format!(
                "route's mean quantized endpoint receipt tuple beats both fixed candidates; threshold={threshold}"
            ),
            trace,
        ))
    } else {
        expect_event(
            act(
                episode,
                Action::Reject {
                    candidate_id: "c2".into(),
                },
                &mut trace,
            )?,
            |event| matches!(event, ActionEvent::CandidateRejected { candidate_id } if candidate_id == "c2"),
            "reject unhelpful endpoint route",
        )?;
        accept_and_finalize(episode, candidate_for(best_fixed), &mut trace)?;
        Ok((
            CandidatePolicy::Single {
                operation: best_fixed,
            },
            format!(
                "endpoint crossover did not survive route confirmation; selected {best_fixed:?}"
            ),
            trace,
        ))
    }
}

fn endpoint_winner(a: &PublicReceipt, b: &PublicReceipt) -> OperationId {
    if receipt_tuple(a) <= receipt_tuple(b) {
        OperationId::A
    } else {
        OperationId::B
    }
}

fn receipt_tuple(receipt: &PublicReceipt) -> [u8; 3] {
    [
        receipt.objective_bucket,
        receipt.work_bucket,
        receipt.residual_bucket,
    ]
}

fn receipt_sum(left: &PublicReceipt, right: &PublicReceipt) -> [u16; 3] {
    let a = receipt_tuple(left);
    let b = receipt_tuple(right);
    [
        u16::from(a[0]) + u16::from(b[0]),
        u16::from(a[1]) + u16::from(b[1]),
        u16::from(a[2]) + u16::from(b[2]),
    ]
}

fn fixed_winner(
    a_low: &PublicReceipt,
    a_high: &PublicReceipt,
    b_low: &PublicReceipt,
    b_high: &PublicReceipt,
) -> OperationId {
    let a = receipt_sum(a_low, a_high);
    let b = receipt_sum(b_low, b_high);
    if a <= b {
        OperationId::A
    } else {
        OperationId::B
    }
}

fn candidate_for(operation: OperationId) -> &'static str {
    match operation {
        OperationId::A => "c0",
        OperationId::B => "c1",
        OperationId::C => "c7",
    }
}

fn propose(
    episode: &mut Episode,
    id: &str,
    policy: CandidatePolicy,
    parents: Vec<String>,
    trace: &mut Vec<TraceRow>,
) -> Result<(), String> {
    let outcome = act(
        episode,
        Action::Propose {
            candidate: Candidate {
                id: id.into(),
                policy,
                parents,
            },
        },
        trace,
    )?;
    expect_event(
        outcome,
        |event| matches!(event, ActionEvent::CandidateProposed { candidate_id } if candidate_id == id),
        "propose candidate",
    )
}

fn probe(
    episode: &mut Episode,
    id: &str,
    scale: u32,
    trace: &mut Vec<TraceRow>,
) -> Result<PublicReceipt, String> {
    let outcome = act(
        episode,
        Action::Probe {
            candidate_id: id.into(),
            scale,
        },
        trace,
    )?;
    expect_event(
        outcome.clone(),
        |event| matches!(event, ActionEvent::ProbeObserved { candidate_id, scale: observed } if candidate_id == id && *observed == scale),
        "probe candidate",
    )?;
    let feedback = outcome
        .observation
        .probe_feedback
        .last()
        .filter(|receipt| receipt.candidate_id == id && receipt.scale == scale)
        .ok_or("probe succeeded without a public feedback receipt")?;
    Ok(PublicReceipt::from_feedback(feedback))
}

fn accept_and_finalize(
    episode: &mut Episode,
    id: &str,
    trace: &mut Vec<TraceRow>,
) -> Result<(), String> {
    expect_event(
        act(
            episode,
            Action::Accept {
                candidate_id: id.into(),
            },
            trace,
        )?,
        |event| matches!(event, ActionEvent::CandidateAccepted { candidate_id } if candidate_id == id),
        "accept candidate",
    )?;
    expect_event(
        act(
            episode,
            Action::Finalize {
                candidate_id: id.into(),
            },
            trace,
        )?,
        |event| matches!(event, ActionEvent::Finalized { candidate_id } if candidate_id == id),
        "finalize candidate",
    )
}

fn act(
    episode: &mut Episode,
    action: Action,
    trace: &mut Vec<TraceRow>,
) -> Result<StepOutcome, String> {
    if episode.is_terminal() {
        return Err("attempted an action after termination".into());
    }
    let outcome = episode.step(action.clone());
    let budget = &outcome.observation.budget;
    let receipt = if matches!(outcome.event, ActionEvent::ProbeObserved { .. }) {
        outcome
            .observation
            .probe_feedback
            .last()
            .map(PublicReceipt::from_feedback)
    } else {
        None
    };
    trace.push(TraceRow {
        action,
        event: outcome.event.clone(),
        action_count: budget.actions_used,
        probe_count: budget.probes_used,
        nominal_interaction_cost: f64::from(budget.actions_used) * budget.action_cost
            + f64::from(budget.probes_used) * budget.probe_cost,
        receipt,
    });
    if matches!(
        outcome.event,
        ActionEvent::Invalid { .. }
            | ActionEvent::Duplicate { .. }
            | ActionEvent::BudgetExhausted
            | ActionEvent::AlreadyTerminated
    ) {
        return Err(format!("baseline action failed: {:?}", outcome.event));
    }
    Ok(outcome)
}

fn expect_event(
    outcome: StepOutcome,
    predicate: impl FnOnce(&ActionEvent) -> bool,
    label: &str,
) -> Result<(), String> {
    if predicate(&outcome.event) {
        Ok(())
    } else {
        Err(format!("{label} failed with {:?}", outcome.event))
    }
}

/// Same bucket mapping as `cognitive_probe::codec::metric_token`.
fn metric_bucket(value: f64) -> u8 {
    if !value.is_finite() || value < 0.0 {
        31
    } else {
        (2.0 * (1.0 + value).log2()).round().clamp(0.0, 31.0) as u8
    }
}

fn fingerprint_bytes(bytes: &[u8]) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

fn score_buckets(benefit: &OfflineCandidateBenefit, domain: ScaleDomain) -> Vec<BucketScore> {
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
        .map(|(name, min_scale, max_scale)| {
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
            let mean_regression = mean(|row| row.regression_vs_best_fixed);
            BucketScore {
                name,
                min_scale,
                max_scale,
                workload_count: rows.len(),
                mean_policy_objective: mean(|row| row.policy_objective),
                mean_best_fixed_objective: mean(|row| row.best_fixed_at_scale),
                mean_regression_vs_best_fixed: mean_regression,
                mean_net_regression_after_interaction_cost: mean_regression
                    .map(|v| v + benefit.interaction_cost),
                mean_policy_cpu_work_operations: mean_optional(|row| {
                    row.policy_cpu_work_operations
                }),
                mean_policy_cpu_task_wall_ns: mean_optional(|row| row.policy_cpu_wall_ns),
            }
        })
        .collect()
}

fn summarize(results: &[EpisodeResult]) -> Value {
    let mut groups: BTreeMap<&str, Vec<&EpisodeResult>> = BTreeMap::new();
    for row in results {
        groups.entry(row.arm.label()).or_default().push(row);
    }
    let mut summary = serde_json::Map::new();
    for (arm, rows) in groups {
        let mean = |value: fn(&EpisodeResult) -> f64| {
            rows.iter().map(|row| value(row)).sum::<f64>() / rows.len().max(1) as f64
        };
        let mut buckets = serde_json::Map::new();
        for name in ["small", "medium", "large"] {
            let values: Vec<&BucketScore> = rows
                .iter()
                .flat_map(|row| row.bucket_scores.iter())
                .filter(|score| score.name == name)
                .collect();
            let obj: Vec<f64> = values
                .iter()
                .filter_map(|score| score.mean_policy_objective)
                .collect();
            let reg: Vec<f64> = values
                .iter()
                .filter_map(|score| score.mean_regression_vs_best_fixed)
                .collect();
            buckets.insert(name.into(), json!({
                "episode_bucket_count": values.len(),
                "mean_policy_objective": (!obj.is_empty()).then(|| obj.iter().sum::<f64>() / obj.len() as f64),
                "mean_regression_vs_best_fixed": (!reg.is_empty()).then(|| reg.iter().sum::<f64>() / reg.len() as f64),
            }));
        }
        summary.insert(arm.into(), json!({
            "episode_count": rows.len(),
            "mean_policy_objective": mean(|row| row.selected_outcome.policy_objective),
            "mean_best_fixed_objective": rows.iter().filter_map(|row| row.selected_candidate_benefit_offline.best_single_objective).sum::<f64>() / rows.iter().filter(|row| row.selected_candidate_benefit_offline.best_single_objective.is_some()).count().max(1) as f64,
            "mean_net_improvement_over_best_fixed_after_validation_cost": rows.iter().filter_map(|row| row.selected_candidate_benefit_offline.net_improvement_over_best_single).sum::<f64>() / rows.iter().filter(|row| row.selected_candidate_benefit_offline.net_improvement_over_best_single.is_some()).count().max(1) as f64,
            "mean_end_to_end_objective": mean(|row| row.selected_outcome.objective_with_interaction_cost),
            "mean_interaction_cost": mean(|row| row.selected_outcome.interaction_cost),
            "mean_probe_work_units": rows.iter().filter_map(|row| row.selected_outcome.cpu_probe_work_units).map(|n| n as f64).sum::<f64>() / rows.iter().filter(|row| row.selected_outcome.cpu_probe_work_units.is_some()).count().max(1) as f64,
            "mean_actions_used": mean(|row| row.actions_used as f64),
            "mean_probes_used": mean(|row| row.probes_used as f64),
            "mean_decision_wall_seconds": mean(|row| row.decision_wall_seconds),
            "mean_offline_evaluation_wall_seconds": mean(|row| row.offline_evaluation_wall_seconds),
            "small_medium_large_bucket_scores": buckets
        }));
    }
    Value::Object(summary)
}
