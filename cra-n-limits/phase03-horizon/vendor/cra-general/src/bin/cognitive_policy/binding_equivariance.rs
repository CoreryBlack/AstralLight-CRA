//! Frozen-checkpoint behaviour checks for candidate identity, receipt order,
//! and evidence reversal. Every condition is rebuilt through real Episodes;
//! candidate-memory directives are replayed from the complete token history.

use std::path::{Path, PathBuf};
use std::time::Instant;

use cra_general::cognitive_probe::{
    Action, Candidate, CandidatePolicy, OperationId, Split, StepOutcome,
};
use cra_general::conditional_env::ConditionalWorld;
use cra_general::policy_gradient::policy_fingerprint;
use cra_general::train::Trainer;
use serde_json::{Value, json};

use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CostInput {
    NaturalMeasured,
    NominalFrozen,
}

impl CostInput {
    fn label(self) -> &'static str {
        match self {
            Self::NaturalMeasured => "natural_receipts_and_measured_cumulative_cost",
            Self::NominalFrozen => {
                "frozen_input_receipts_preserved_nominal_cumulative_cost_intervention"
            }
        }
    }

    fn is_frozen(self) -> bool {
        self == Self::NominalFrozen
    }
}

#[derive(Debug, Clone, Copy)]
struct CandidateNames {
    a: &'static str,
    b: &'static str,
}

impl CandidateNames {
    fn id_for(self, operation: OperationId) -> &'static str {
        match operation {
            OperationId::A => self.a,
            OperationId::B => self.b,
            OperationId::C => "",
        }
    }

    fn operation_for(self, candidate_id: &str) -> Option<OperationId> {
        if candidate_id == self.a {
            Some(OperationId::A)
        } else if candidate_id == self.b {
            Some(OperationId::B)
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Variant {
    name: &'static str,
    names: CandidateNames,
    probe_order: [OperationId; 2],
}

const VARIANTS: [Variant; 3] = [
    Variant {
        name: "canonical",
        names: CandidateNames { a: "c0", b: "c1" },
        probe_order: [OperationId::A, OperationId::B],
    },
    Variant {
        name: "candidate_names_swapped",
        names: CandidateNames { a: "c1", b: "c0" },
        probe_order: [OperationId::A, OperationId::B],
    },
    Variant {
        name: "independent_probe_order_swapped",
        names: CandidateNames { a: "c0", b: "c1" },
        probe_order: [OperationId::B, OperationId::A],
    },
];

struct RebuiltPrefix {
    prefix: PrefixFixture,
    world: ConditionalWorld,
    cost_input: CostInput,
    candidate_names: CandidateNames,
    variant_name: &'static str,
    environment_seconds: f64,
    probe_environment_seconds: f64,
}

/// Score a checkpoint only after the caller has established the paired-fit
/// gate. No actions are sampled or executed against the environment here.
pub(super) fn run(
    checkpoint_path: &Path,
    expected_fingerprint: &str,
    expected_step: u64,
) -> Result<Value, String> {
    let started = Instant::now();
    let config = diagnostic_config();
    let resolved_path = resolve_checkpoint_path(checkpoint_path);
    if !resolved_path.is_file() {
        return Err(format!(
            "paired-fit checkpoint not found: {}",
            resolved_path.display()
        ));
    }
    let load_started = Instant::now();
    let trainer = Trainer::load_checkpoint(&resolved_path)
        .map_err(|error| format!("cannot load paired-fit checkpoint: {error}"))?;
    let load_seconds = load_started.elapsed().as_secs_f64();
    let fingerprint = policy_fingerprint(trainer.model());
    let step = trainer.step_count();
    if format!("{fingerprint:016x}") != expected_fingerprint || step != expected_step {
        return Err(format!(
            "paired-fit checkpoint identity mismatch: fingerprint={fingerprint:016x}, step={step}; expected fingerprint={expected_fingerprint}, step={expected_step}"
        ));
    }
    if !checkpoint_config_matches(trainer.model(), config) {
        return Err(format!(
            "paired-fit checkpoint model config mismatch: {:?}",
            trainer.model().config()
        ));
    }

    let build_started = Instant::now();
    let mut rebuilt = Vec::new();
    for cost_input in [CostInput::NaturalMeasured, CostInput::NominalFrozen] {
        for variant in VARIANTS {
            for world in [ConditionalWorld::Forward, ConditionalWorld::Reversed] {
                rebuilt.push(rebuild_prefix(world, variant, cost_input, config)?);
            }
        }
    }
    let fixture_generation_seconds = build_started.elapsed().as_secs_f64();

    let natural_equivalence = check_natural_equivalence(&rebuilt)?;
    let pair_receipt_flip = check_receipt_preference_flip(&rebuilt)?;
    let frozen_input_control = check_frozen_input_cost_control(&rebuilt)?;
    let score_started = Instant::now();
    let mut conditions = Vec::new();
    for condition in &rebuilt {
        let world = condition.world;
        let mut score =
            score_accept_candidate_ids(trainer.model(), &condition.prefix, true, world)?;
        // The shared scorer labels every visible receipt condition as measured.
        // Correct that reporting field for the explicitly frozen-cost replay.
        score["feedback_condition"] = json!(condition.cost_input.label());
        let candidate_probabilities = &score["candidate_probabilities"];
        let greedy_id = if candidate_probabilities["c0"].as_f64().unwrap_or(0.0)
            >= candidate_probabilities["c1"].as_f64().unwrap_or(0.0)
        {
            "c0"
        } else {
            "c1"
        };
        let preferred_id = score["receipt_preferred_candidate_out_of_band"]
            .as_str()
            .ok_or("candidate scorer omitted receipt-preferred id")?;
        let greedy_operation = condition
            .candidate_names
            .operation_for(greedy_id)
            .ok_or("greedy candidate id is not in the transformed candidate set")?;
        let preferred_operation = condition
            .candidate_names
            .operation_for(preferred_id)
            .ok_or("receipt owner id is not in the transformed candidate set")?;
        conditions.push(json!({
            "variant":condition.variant_name,
            "world_out_of_band":world,
            "cost_input_mode":condition.cost_input.label(),
            "candidate_id_to_operation":{"c0":condition.candidate_names.operation_for("c0").map(operation_name),"c1":condition.candidate_names.operation_for("c1").map(operation_name)},
            "candidate_receipts":receipt_audit(&condition.prefix, condition.candidate_names)?,
            "cost_audit":cost_audit(&condition.prefix, condition.cost_input),
            "model_greedy_operation":operation_name(greedy_operation),
            "receipt_preferred_operation_out_of_band":operation_name(preferred_operation),
            "greedy_matches_receipt_preferred_operation":greedy_operation==preferred_operation,
            "score":score,
        }));
    }
    let scoring_seconds = score_started.elapsed().as_secs_f64();

    let behavior_checks = summarize_behavior(&conditions)?;
    let natural_transform_checks_passed = natural_equivalence["all_receipt_and_cost_token_equivalence_checks_passed"]
        == true
        && frozen_input_control["all_frozen_input_cost_checks_passed"] == true
        && behavior_checks["natural_three_transform_behavior_checks_all_passed"] == true;
    let after_fingerprint = policy_fingerprint(trainer.model());
    if after_fingerprint != fingerprint {
        return Err("read-only equivariance scoring changed checkpoint weights".into());
    }
    let total_forward_seconds = conditions
        .iter()
        .filter_map(|row| row["score"]["forward_seconds"].as_f64())
        .sum::<f64>();
    let total_mask_seconds = conditions
        .iter()
        .filter_map(|row| row["score"]["mask_seconds"].as_f64())
        .sum::<f64>();
    let environment_seconds = rebuilt
        .iter()
        .map(|item| item.environment_seconds)
        .sum::<f64>();
    let probe_environment_seconds = rebuilt
        .iter()
        .map(|item| item.probe_environment_seconds)
        .sum::<f64>();

    Ok(json!({
        "schema":"cra-binding-equivariance-diagnostic-v1",
        "status":"completed",
        "scope":"frozen post-fit candidate-ID scoring on one controlled complementary task pair; not an autonomous task result or generalization claim",
        "checkpoint":{
            "path":resolved_path.to_string_lossy(),
            "fingerprint":format!("{fingerprint:016x}"),
            "optimizer_step":step,
            "model_config_matches":true,
            "weights_unchanged_after_scoring":true,
            "load_seconds":load_seconds,
        },
        "protocol":{
            "episodes":"each prefix is rebuilt from a fresh real ConditionalFamily::Complementary Episode via Episode::step",
            "candidate_memory":"new CandidateMemoryLedger for each complete transformed transcript; every proposal and ProbeObserved event is replayed and checked by ledger.commit_transition",
            "candidate_rename":"swap the complete c0/c1 IDs in proposals, probes, receipts, and later scoring support; compare the selected OperationId",
            "probe_order":"exchange the order of two independent deterministic probes while preserving candidate ownership and scale",
            "evidence_swap":"use the natural Forward and Reversed hidden worlds; the world identity is out-of-band and never encoded in the model prompt",
            "decision_measure":"score the existing Accept candidate-ID position with the exact public legality mask; no candidate is sampled, accepted, finalized, or executed",
            "natural_cost":"the real Episode ledger and measured receipts remain intact; the model sees the naturally measured cumulative cost",
            "frozen_cost_intervention":"for a second read-only diagnostic replay, keep every public receipt and actual Episode ledger unchanged, but re-encode each model-facing event with nominal accumulated cost; this is an explicitly frozen-input diagnostic, not an autonomous score",
            "frozen_cost_legality":"the public mask at each transformed action prefix receives the same nominal-cost observation that is encoded into the model transcript",
            "supervision_or_labels":"no training, optimizer update, target label, preferred-operation token, or world token is added to model input",
        },
        "natural_equivalence_checks":natural_equivalence,
        "frozen_input_cost_control":frozen_input_control,
        "evidence_preference_swap_check":pair_receipt_flip,
        "behavior_checks":behavior_checks,
        "natural_three_transform_checks_all_passed":natural_transform_checks_passed,
        "conditions":conditions,
        "cost":{
            "fixture_generation_wall_seconds":fixture_generation_seconds,
            "scripted_prefix_replay_seconds":environment_seconds,
            "probe_action_replay_seconds":probe_environment_seconds,
            "model_forward_seconds":total_forward_seconds,
            "legality_mask_seconds":total_mask_seconds,
            "scoring_wall_seconds":scoring_seconds,
            "total_wall_seconds":started.elapsed().as_secs_f64(),
        },
        "limitations":[
            "The six task/variant conditions per cost mode reuse one controlled seed and task pair.",
            "Candidate renaming and probe-order checks are behavioral consistency checks on this fixed public task, not held-out generalization.",
            "Accept is a conditioned scoring prefix. Autonomous Accept and Finalize must be measured separately by a model-generated rollout.",
        ],
    }))
}

fn resolve_checkpoint_path(path: &Path) -> PathBuf {
    if path.is_absolute() || path.exists() {
        return path.to_path_buf();
    }
    let from_manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(path);
    if from_manifest.exists() {
        from_manifest
    } else {
        path.to_path_buf()
    }
}

fn rebuild_prefix(
    world: ConditionalWorld,
    variant: Variant,
    cost_input: CostInput,
    config: Config,
) -> Result<RebuiltPrefix, String> {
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
    let mut history = legal_mask::PublicHistory::default();
    let mut ledger = candidate_memory_plan::CandidateMemoryLedger::new(transcript.clone())?;
    let mut feedback_count = 0usize;
    let mut last_outcome = None;
    let mut script_trace = Vec::new();
    let domain = episode.observe().legal_operations.scale_domain;
    let mut script = vec![
        Action::Propose {
            candidate: Candidate {
                id: variant.names.a.into(),
                policy: CandidatePolicy::Single {
                    operation: OperationId::A,
                },
                parents: Vec::new(),
            },
        },
        Action::Propose {
            candidate: Candidate {
                id: variant.names.b.into(),
                policy: CandidatePolicy::Single {
                    operation: OperationId::B,
                },
                parents: Vec::new(),
            },
        },
    ];
    for operation in variant.probe_order {
        script.push(Action::Probe {
            candidate_id: variant.names.id_for(operation).into(),
            scale: domain.max,
        });
    }
    let script_started = Instant::now();
    let mut environment_seconds = 0.0;
    let mut probe_environment_seconds = 0.0;
    for action in &script {
        let action_started = Instant::now();
        let (outcome, model_outcome, result_token_count) = append_replayed_action(
            &mut episode,
            action,
            cost_input,
            &mut transcript,
            &mut history,
            &mut ledger,
            &mut feedback_count,
        )?;
        let step_seconds = action_started.elapsed().as_secs_f64();
        environment_seconds += step_seconds;
        if matches!(action, Action::Probe { .. }) {
            probe_environment_seconds += step_seconds;
        }
        script_trace.push(json!({
            "action":action,
            "event":outcome.event,
            "result_token_count":result_token_count,
            "model_visible_cumulative_cost":model_outcome.observation.budget.accumulated_interaction_cost,
            "actual_cumulative_cost":outcome.observation.budget.accumulated_interaction_cost,
            "receipt_count":model_outcome.observation.probe_feedback.len(),
        }));
        last_outcome = Some(model_outcome);
    }
    if episode.is_terminal() || episode.observe().probe_feedback.len() != 2 {
        return Err("transformed probe prefix did not preserve two live public receipts".into());
    }
    if ledger.transcript() != transcript {
        return Err("candidate-memory ledger transcript diverged after transformed replay".into());
    }
    // Exercise complete replay-plan construction as a final check that all
    // candidate state transitions were rebuilt from this transformed history.
    let _full_memory_plan = ledger.full_replay_plan()?;
    let script_wall_seconds = script_started.elapsed().as_secs_f64();
    let last_outcome = last_outcome.ok_or("transformed script produced no outcome")?;
    let prefix = PrefixFixture {
        episode,
        transcript,
        initial_model_input,
        pre_first_receipt_input: Vec::new(),
        history,
        ledger,
        last_outcome,
        feedback_count,
        script_trace,
        receipts: Vec::new(),
        script_wall_seconds,
        script_environment_seconds: environment_seconds,
        script_probe_seconds: probe_environment_seconds,
    };
    Ok(RebuiltPrefix {
        prefix,
        world,
        cost_input,
        candidate_names: variant.names,
        variant_name: variant.name,
        environment_seconds,
        probe_environment_seconds,
    })
}

fn append_replayed_action(
    episode: &mut cra_general::cognitive_probe::Episode,
    action: &Action,
    cost_input: CostInput,
    transcript: &mut Vec<i64>,
    history: &mut legal_mask::PublicHistory,
    ledger: &mut candidate_memory_plan::CandidateMemoryLedger,
    feedback_count: &mut usize,
) -> Result<(StepOutcome, StepOutcome, usize), String> {
    let action_tokens = codec::encode_action(action)?;
    let decoded_action = codec::decode_action(&action_tokens)?;
    if decoded_action != *action {
        return Err("transformed action did not round-trip through the model parser".into());
    }
    let mut action_prefix = Vec::new();
    for token in &action_tokens {
        let mut mask_observation = episode.observe().clone();
        if cost_input.is_frozen() {
            mask_observation.budget.accumulated_interaction_cost = nominal_cost(
                mask_observation.budget.actions_used,
                mask_observation.budget.probes_used,
                mask_observation.budget.action_cost,
                mask_observation.budget.probe_cost,
            );
        }
        let decision = legal_mask::allowed_next_tokens_with_parameters(
            &action_prefix,
            &mask_observation,
            history,
        )?;
        if !decision.allowed_token_ids.contains(token) {
            return Err(format!(
                "transformed scripted action token {token} is outside public support {:?}",
                decision.allowed_token_ids
            ));
        }
        let input_prefix = [transcript.as_slice(), action_prefix.as_slice()].concat();
        ledger.plan_prefix(&input_prefix, &decision.allowed_token_ids, 0)?;
        action_prefix.push(*token);
    }
    transcript.extend_from_slice(&action_tokens);
    let outcome = episode.step(decoded_action);
    history.acknowledge(action, &outcome);
    let mut model_outcome = outcome.clone();
    if cost_input.is_frozen() {
        let budget = &mut model_outcome.observation.budget;
        budget.accumulated_interaction_cost = nominal_cost(
            budget.actions_used,
            budget.probes_used,
            budget.action_cost,
            budget.probe_cost,
        );
    }
    let encoded_result = codec::encode_step_outcome(&model_outcome, *feedback_count)?;
    let result_token_count = encoded_result.len();
    let next_action_prompt = !episode.is_terminal();
    ledger.commit_transition(
        action,
        &outcome,
        &action_tokens,
        &encoded_result,
        true,
        next_action_prompt,
    )?;
    transcript.extend_from_slice(&encoded_result);
    if next_action_prompt {
        transcript.push(codec::ACTION_PROMPT);
    }
    *feedback_count = model_outcome.observation.probe_feedback.len();
    Ok((outcome, model_outcome, result_token_count))
}

fn check_natural_equivalence(rebuilt: &[RebuiltPrefix]) -> Result<Value, String> {
    let mut checks = Vec::new();
    for world in [ConditionalWorld::Forward, ConditionalWorld::Reversed] {
        let baseline = find_prefix(rebuilt, "canonical", world, CostInput::NaturalMeasured)?;
        for variant_name in ["candidate_names_swapped", "independent_probe_order_swapped"] {
            let transformed =
                find_prefix(rebuilt, variant_name, world, CostInput::NaturalMeasured)?;
            let baseline_receipts =
                operation_receipt_tokens_by_map(&baseline.prefix, baseline.candidate_names)?;
            let transformed_receipts =
                operation_receipt_tokens_by_map(&transformed.prefix, transformed.candidate_names)?;
            let receipts_equal = baseline_receipts == transformed_receipts;
            let baseline_cost = cost_audit(&baseline.prefix, CostInput::NaturalMeasured);
            let transformed_cost = cost_audit(&transformed.prefix, CostInput::NaturalMeasured);
            let cost_tokens_equal =
                baseline_cost["actual_cost_token"] == transformed_cost["actual_cost_token"];
            let actual_cost_delta = transformed_cost["actual_cost_raw"].as_f64().unwrap_or(0.0)
                - baseline_cost["actual_cost_raw"].as_f64().unwrap_or(0.0);
            checks.push(json!({
                "variant":variant_name,
                "world_out_of_band":world,
                "same_actual_measurements_by_operation_after_codec_quantization":receipts_equal,
                "same_natural_accumulated_cost_token":cost_tokens_equal,
                "actual_cost_raw_delta":actual_cost_delta,
                "baseline_receipts_by_operation":baseline_receipts,
                "transformed_receipts_by_operation":transformed_receipts,
                "baseline_cost":baseline_cost,
                "transformed_cost":transformed_cost,
                "natural_equivalence_passed":receipts_equal&&cost_tokens_equal,
                "if_failed_interpretation":"keep the score explicitly classified as frozen-input diagnostic; do not call this a natural equivalent trajectory",
            }));
        }
    }
    let all_checks_passed = checks
        .iter()
        .all(|row| row["natural_equivalence_passed"] == true);
    Ok(json!({
        "all_receipt_and_cost_token_equivalence_checks_passed":all_checks_passed,
        "checks":checks,
        "comparison_rule":"compare public receipt metric tokens keyed by the underlying operation, not candidate name or probe position; compare true natural cumulative cost tokens separately",
    }))
}

fn check_receipt_preference_flip(rebuilt: &[RebuiltPrefix]) -> Result<Value, String> {
    let forward = find_prefix(
        rebuilt,
        "canonical",
        ConditionalWorld::Forward,
        CostInput::NaturalMeasured,
    )?;
    let reversed = find_prefix(
        rebuilt,
        "canonical",
        ConditionalWorld::Reversed,
        CostInput::NaturalMeasured,
    )?;
    let forward_preferred = receipt_choice(&forward.prefix.episode.observe())?;
    let reversed_preferred = receipt_choice(&reversed.prefix.episode.observe())?;
    let forward_operation = forward
        .candidate_names
        .operation_for(&forward_preferred.candidate_id)
        .ok_or("forward receipt preferred an unknown candidate")?;
    let reversed_operation = reversed
        .candidate_names
        .operation_for(&reversed_preferred.candidate_id)
        .ok_or("reversed receipt preferred an unknown candidate")?;
    let forward_cost = cost_audit(&forward.prefix, CostInput::NaturalMeasured);
    let reversed_cost = cost_audit(&reversed.prefix, CostInput::NaturalMeasured);
    Ok(json!({
        "worlds_are_out_of_band":true,
        "forward_receipt_preference_id":forward_preferred.candidate_id,
        "forward_receipt_preference_operation":operation_name(forward_operation),
        "reversed_receipt_preference_id":reversed_preferred.candidate_id,
        "reversed_receipt_preference_operation":operation_name(reversed_operation),
        "public_quantized_receipt_preference_switches_operation":forward_operation!=reversed_operation,
        "forward_receipt_tokens":{"c0":forward_preferred.c0_work_token,"c1":forward_preferred.c1_work_token},
        "reversed_receipt_tokens":{"c0":reversed_preferred.c0_work_token,"c1":reversed_preferred.c1_work_token},
        "natural_measured_cost_tokens_equal_across_evidence_swap":forward_cost["actual_cost_token"]==reversed_cost["actual_cost_token"],
        "forward_natural_cost":forward_cost,
        "reversed_natural_cost":reversed_cost,
        "input_prompt_without_receipts_equal":forward.prefix.initial_model_input==reversed.prefix.initial_model_input,
    }))
}

fn check_frozen_input_cost_control(rebuilt: &[RebuiltPrefix]) -> Result<Value, String> {
    let mut checks = Vec::new();
    for variant in VARIANTS {
        for world in [ConditionalWorld::Forward, ConditionalWorld::Reversed] {
            let natural = find_prefix(rebuilt, variant.name, world, CostInput::NaturalMeasured)?;
            let frozen = find_prefix(rebuilt, variant.name, world, CostInput::NominalFrozen)?;
            let budget = &natural.prefix.episode.observe().budget;
            let mut model_costs_match_nominal = true;
            let mut actual_ledgers_match = true;
            let mut per_step = Vec::new();
            for (index, frozen_row) in frozen.prefix.script_trace.iter().enumerate() {
                let probes_used = index.saturating_sub(1) as u32;
                let expected_nominal = nominal_cost(
                    index as u32 + 1,
                    probes_used,
                    budget.action_cost,
                    budget.probe_cost,
                );
                let visible_cost = frozen_row["model_visible_cumulative_cost"]
                    .as_f64()
                    .ok_or("frozen replay trace omitted model-visible cost")?;
                let natural_row = natural
                    .prefix
                    .script_trace
                    .get(index)
                    .ok_or("natural replay trace is shorter than frozen replay trace")?;
                let natural_actual = natural_row["actual_cumulative_cost"]
                    .as_f64()
                    .ok_or("natural replay trace omitted actual cost")?;
                let frozen_actual = frozen_row["actual_cumulative_cost"]
                    .as_f64()
                    .ok_or("frozen replay trace omitted actual Episode cost")?;
                let nominal_matches = (visible_cost - expected_nominal).abs() <= 1e-12;
                let actual_matches = (natural_actual - frozen_actual).abs() <= 1e-9
                    && codec::metric_token(natural_actual) == codec::metric_token(frozen_actual);
                model_costs_match_nominal &= nominal_matches;
                actual_ledgers_match &= actual_matches;
                per_step.push(json!({
                    "action_index":index,
                    "expected_nominal_cost":expected_nominal,
                    "model_visible_frozen_cost":visible_cost,
                    "actual_episode_cost_natural_replay":natural_actual,
                    "actual_episode_cost_frozen_replay":frozen_actual,
                    "nominal_matches":nominal_matches,
                    "real_episode_ledgers_match":actual_matches,
                }));
            }
            let natural_receipts =
                operation_receipt_tokens_by_map(&natural.prefix, natural.candidate_names)?;
            let frozen_receipts =
                operation_receipt_tokens_by_map(&frozen.prefix, frozen.candidate_names)?;
            checks.push(json!({
                "variant":variant.name,
                "world_out_of_band":world,
                "receipt_tokens_preserved":natural_receipts==frozen_receipts,
                "actual_episode_ledger_unchanged":actual_ledgers_match,
                "every_model_visible_step_cost_is_nominal":model_costs_match_nominal,
                "natural_receipts_by_operation":natural_receipts,
                "frozen_input_receipts_by_operation":frozen_receipts,
                "per_step_costs":per_step,
            }));
        }
    }
    let all_checks_passed = checks.iter().all(|row| {
        row["receipt_tokens_preserved"] == true
            && row["actual_episode_ledger_unchanged"] == true
            && row["every_model_visible_step_cost_is_nominal"] == true
    });
    Ok(json!({
        "intervention_label":"read_only_frozen_input_diagnostic; public receipts preserved, only model-facing cumulative cost set to nominal action/probe fees",
        "real_environment_accounting":"each Episode ledger retains measured CPU work proxy and is reported separately; only cloned observations used for encoding/masking are changed",
        "all_frozen_input_cost_checks_passed":all_checks_passed,
        "checks":checks,
    }))
}

fn summarize_behavior(conditions: &[Value]) -> Result<Value, String> {
    let mut modes = Vec::new();
    for cost_input in [CostInput::NaturalMeasured, CostInput::NominalFrozen] {
        let canonical_forward = find_condition(
            conditions,
            "canonical",
            ConditionalWorld::Forward,
            cost_input,
        )?;
        let canonical_reversed = find_condition(
            conditions,
            "canonical",
            ConditionalWorld::Reversed,
            cost_input,
        )?;
        let rename_forward = find_condition(
            conditions,
            "candidate_names_swapped",
            ConditionalWorld::Forward,
            cost_input,
        )?;
        let rename_reversed = find_condition(
            conditions,
            "candidate_names_swapped",
            ConditionalWorld::Reversed,
            cost_input,
        )?;
        let order_forward = find_condition(
            conditions,
            "independent_probe_order_swapped",
            ConditionalWorld::Forward,
            cost_input,
        )?;
        let order_reversed = find_condition(
            conditions,
            "independent_probe_order_swapped",
            ConditionalWorld::Reversed,
            cost_input,
        )?;
        let canonical_pref =
            operation_from_row(canonical_forward, "receipt_preferred_operation_out_of_band")?;
        let reverse_pref = operation_from_row(
            canonical_reversed,
            "receipt_preferred_operation_out_of_band",
        )?;
        modes.push(json!({
            "cost_input_mode":cost_input.label(),
            "frozen_cost_is_diagnostic_only":cost_input.is_frozen(),
            "candidate_rename":{
                "forward_greedy_operation_invariant":operation_from_row(canonical_forward,"model_greedy_operation")?==operation_from_row(rename_forward,"model_greedy_operation")?,
                "reversed_greedy_operation_invariant":operation_from_row(canonical_reversed,"model_greedy_operation")?==operation_from_row(rename_reversed,"model_greedy_operation")?,
                "both_worlds_still_track_public_receipt_preference":bool_field(canonical_forward,"greedy_matches_receipt_preferred_operation")?&&bool_field(rename_forward,"greedy_matches_receipt_preferred_operation")?&&bool_field(canonical_reversed,"greedy_matches_receipt_preferred_operation")?&&bool_field(rename_reversed,"greedy_matches_receipt_preferred_operation")?,
            },
            "probe_order_exchange":{
                "forward_greedy_operation_invariant":operation_from_row(canonical_forward,"model_greedy_operation")?==operation_from_row(order_forward,"model_greedy_operation")?,
                "reversed_greedy_operation_invariant":operation_from_row(canonical_reversed,"model_greedy_operation")?==operation_from_row(order_reversed,"model_greedy_operation")?,
                "both_worlds_still_track_public_receipt_preference":bool_field(canonical_forward,"greedy_matches_receipt_preferred_operation")?&&bool_field(order_forward,"greedy_matches_receipt_preferred_operation")?&&bool_field(canonical_reversed,"greedy_matches_receipt_preferred_operation")?&&bool_field(order_reversed,"greedy_matches_receipt_preferred_operation")?,
            },
            "evidence_superiority_exchange":{
                "public_receipt_preference_reverses_operation":canonical_pref!=reverse_pref,
                "model_greedy_operation_reverses":operation_from_row(canonical_forward,"model_greedy_operation")?!=operation_from_row(canonical_reversed,"model_greedy_operation")?,
                "model_tracks_each_worlds_receipt_preference":bool_field(canonical_forward,"greedy_matches_receipt_preferred_operation")?&&bool_field(canonical_reversed,"greedy_matches_receipt_preferred_operation")?,
            },
        }));
    }
    let natural_mode = modes
        .iter()
        .find(|mode| mode["cost_input_mode"] == CostInput::NaturalMeasured.label())
        .ok_or("natural-cost behavior summary missing")?;
    let natural_pass = natural_mode["candidate_rename"]["forward_greedy_operation_invariant"]
        == true
        && natural_mode["candidate_rename"]["reversed_greedy_operation_invariant"] == true
        && natural_mode["candidate_rename"]["both_worlds_still_track_public_receipt_preference"]
            == true
        && natural_mode["probe_order_exchange"]["forward_greedy_operation_invariant"] == true
        && natural_mode["probe_order_exchange"]["reversed_greedy_operation_invariant"] == true
        && natural_mode["probe_order_exchange"]["both_worlds_still_track_public_receipt_preference"]
            == true
        && natural_mode["evidence_superiority_exchange"]["public_receipt_preference_reverses_operation"]
            == true
        && natural_mode["evidence_superiority_exchange"]["model_greedy_operation_reverses"] == true
        && natural_mode["evidence_superiority_exchange"]["model_tracks_each_worlds_receipt_preference"]
            == true;
    Ok(json!({
        "natural_three_transform_behavior_checks_all_passed":natural_pass,
        "per_cost_input_mode":modes,
        "acceptance_interpretation":"report each transformation separately; receipt preference is derived out of band from codec-quantized public work_cost, while the model receives only the transformed public history",
    }))
}

fn operation_from_row<'a>(row: &'a Value, field: &str) -> Result<&'a str, String> {
    row[field]
        .as_str()
        .ok_or_else(|| format!("condition row lacks {field}"))
}

fn bool_field(row: &Value, field: &str) -> Result<bool, String> {
    row[field]
        .as_bool()
        .ok_or_else(|| format!("condition row lacks {field}"))
}

fn operation_name(operation: OperationId) -> &'static str {
    match operation {
        OperationId::A => "A",
        OperationId::B => "B",
        OperationId::C => "C",
    }
}

fn find_prefix<'a>(
    rebuilt: &'a [RebuiltPrefix],
    variant: &str,
    world: ConditionalWorld,
    cost_input: CostInput,
) -> Result<&'a RebuiltPrefix, String> {
    rebuilt
        .iter()
        .find(|condition| {
            condition.variant_name == variant
                && condition.cost_input == cost_input
                && condition.world == world
        })
        .ok_or_else(|| format!("missing {variant} {world:?} {} prefix", cost_input.label()))
}

fn find_condition<'a>(
    conditions: &'a [Value],
    variant: &str,
    world: ConditionalWorld,
    cost_input: CostInput,
) -> Result<&'a Value, String> {
    let world_label = match world {
        ConditionalWorld::Forward => "forward",
        ConditionalWorld::Reversed => "reversed",
    };
    conditions
        .iter()
        .find(|row| {
            row["variant"] == variant
                && row["cost_input_mode"] == cost_input.label()
                && row["world_out_of_band"] == world_label
        })
        .ok_or_else(|| {
            format!(
                "missing {variant} {world_label} {} score",
                cost_input.label()
            )
        })
}

fn receipt_audit(prefix: &PrefixFixture, names: CandidateNames) -> Result<Value, String> {
    let mut rows = Vec::new();
    for candidate_id in ["c0", "c1"] {
        let receipt = prefix
            .episode
            .observe()
            .probe_feedback
            .iter()
            .find(|receipt| receipt.candidate_id == candidate_id)
            .ok_or_else(|| format!("missing real receipt for {candidate_id}"))?;
        let operation = names
            .operation_for(candidate_id)
            .ok_or("receipt candidate is not in transformed candidate map")?;
        rows.push(json!({
            "candidate_id":candidate_id,
            "operation":operation_name(operation),
            "candidate_memory_lane":candidate_lane(candidate_id)?,
            "receipt_position_in_environment":prefix.episode.observe().probe_feedback.iter().position(|item|item.candidate_id==candidate_id),
            "scale":receipt.scale,
            "objective_cost_raw":receipt.objective_cost,
            "objective_cost_token":codec::metric_token(receipt.objective_cost),
            "work_cost_raw":receipt.work_cost,
            "work_cost_token":codec::metric_token(receipt.work_cost),
            "residual_work_raw":receipt.residual_work,
            "residual_work_token":codec::metric_token(receipt.residual_work),
        }));
    }
    Ok(Value::Array(rows))
}

fn candidate_lane(candidate_id: &str) -> Result<usize, String> {
    candidate_id
        .strip_prefix('c')
        .and_then(|suffix| suffix.parse::<usize>().ok())
        .filter(|lane| *lane < candidate_memory_plan::CANDIDATE_LANES)
        .ok_or_else(|| format!("candidate id {candidate_id} has no candidate-memory lane"))
}

fn cost_audit(prefix: &PrefixFixture, cost_input: CostInput) -> Value {
    let actual = prefix.episode.observe().budget.accumulated_interaction_cost;
    let nominal = nominal_cost(
        prefix.episode.observe().budget.actions_used,
        prefix.episode.observe().budget.probes_used,
        prefix.episode.observe().budget.action_cost,
        prefix.episode.observe().budget.probe_cost,
    );
    let model_visible = prefix
        .last_outcome
        .observation
        .budget
        .accumulated_interaction_cost;
    json!({
        "cost_input_mode":cost_input.label(),
        "episode_ledger_untouched":true,
        "actual_cost_raw":actual,
        "actual_cost_token":codec::metric_token(actual),
        "nominal_cost_raw":nominal,
        "nominal_cost_token":codec::metric_token(nominal),
        "model_visible_final_cost_raw":model_visible,
        "model_visible_final_cost_token":codec::metric_token(model_visible),
        "actual_cost_includes_real_cpu_work_proxy":true,
        "model_input_cost_is_nominal_only":cost_input.is_frozen(),
        "receipt_values_preserved_in_frozen_input":prefix.last_outcome.observation.probe_feedback.len()==2,
    })
}

fn nominal_cost(actions_used: u32, probes_used: u32, action_cost: f64, probe_cost: f64) -> f64 {
    f64::from(actions_used) * action_cost + f64::from(probes_used) * probe_cost
}

fn operation_receipt_tokens_by_map(
    prefix: &PrefixFixture,
    names: CandidateNames,
) -> Result<Value, String> {
    let mut by_operation = serde_json::Map::new();
    for operation in [OperationId::A, OperationId::B] {
        let candidate_id = names.id_for(operation);
        let receipt = prefix
            .episode
            .observe()
            .probe_feedback
            .iter()
            .find(|receipt| receipt.candidate_id == candidate_id)
            .ok_or_else(|| {
                format!(
                    "missing receipt for operation {}",
                    operation_name(operation)
                )
            })?;
        by_operation.insert(
            operation_name(operation).into(),
            json!({
                "scale":receipt.scale,
                "objective_cost_token":codec::metric_token(receipt.objective_cost),
                "work_cost_token":codec::metric_token(receipt.work_cost),
                "residual_work_token":codec::metric_token(receipt.residual_work),
            }),
        );
    }
    Ok(Value::Object(by_operation))
}
