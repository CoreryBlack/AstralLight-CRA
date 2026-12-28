//! Read-only receipt-to-candidate ownership interventions.
//!
//! The mixed rows are counterfactual model inputs built from real receipts.
//! They retain the receipt owner and the real Episode ledger, and are never
//! counted as natural task outcomes.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use cra_general::cognitive_probe::{Action, ProbeFeedback};
use cra_general::conditional_env::ConditionalWorld;
use cra_general::lm::{GeneralCraLm, TokenBatch};
use cra_general::policy_gradient::{masked_probabilities, policy_fingerprint};
use cra_general::train::Trainer;
use serde_json::{Value, json};

use super::*;

const STEP0_RELATIVE: &str = "../../docs/evidence/paired_binding_diagnostic_2026-12-06/pair-fit-step48-v2/checkpoint-step-0000.cra";
const STEP64_RELATIVE: &str = "../../docs/evidence/paired_binding_diagnostic_2026-12-06/pair-fit-step48-v2/checkpoint-step-0064.cra";
const SOURCE_REPORT_RELATIVE: &str = "../../docs/evidence/paired_binding_diagnostic_2026-12-06/pair-fit-step48-v2/binding-diagnostic.json";

struct IsolationArgs {
    output: PathBuf,
    step0: PathBuf,
    step64: PathBuf,
}

struct IsolationCase {
    name: &'static str,
    episode_world: ConditionalWorld,
    token_ids: Vec<i64>,
    allowed_token_ids: Vec<i64>,
    candidate_memory: cra_general::lm::CandidateMemoryPlan,
    prefix: PrefixFixture,
    receipt_override: Value,
}

fn parse_args() -> Result<IsolationArgs, String> {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut output = None;
    let mut step0 = None;
    let mut step64 = None;
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--binding-isolation" => {}
            "--binding-isolation-output" => {
                output = Some(PathBuf::from(
                    args.next()
                        .ok_or("--binding-isolation-output requires a path")?,
                ));
            }
            "--binding-step0-checkpoint" => {
                step0 = Some(PathBuf::from(
                    args.next()
                        .ok_or("--binding-step0-checkpoint requires a path")?,
                ));
            }
            "--binding-step64-checkpoint" => {
                step64 = Some(PathBuf::from(
                    args.next()
                        .ok_or("--binding-step64-checkpoint requires a path")?,
                ));
            }
            other => return Err(format!("unknown binding isolation argument {other}")),
        }
    }
    Ok(IsolationArgs {
        output: output.unwrap_or_else(|| {
            manifest.join(
                "../../docs/evidence/paired_binding_diagnostic_2026-12-06/binding-isolation-step0-vs64-v1",
            )
        }),
        step0: step0.unwrap_or_else(|| manifest.join(STEP0_RELATIVE)),
        step64: step64.unwrap_or_else(|| manifest.join(STEP64_RELATIVE)),
    })
}

fn output_model_observation(prefix: &PrefixFixture) -> Result<PublicObservation, String> {
    let observation = &prefix.last_outcome.observation;
    let frozen = freeze_public_cost(observation);
    let mut original = prefix.last_outcome.clone();
    original.observation = frozen;
    Ok(freeze_model_cost(&original).observation)
}

fn build_case(
    name: &'static str,
    world: ConditionalWorld,
    prefix: PrefixFixture,
    receipt_override: Value,
) -> Result<IsolationCase, String> {
    let observation = output_model_observation(&prefix)?;
    let c0_accept = codec::encode_action(&Action::Accept {
        candidate_id: "c0".into(),
    })?;
    let c1_accept = codec::encode_action(&Action::Accept {
        candidate_id: "c1".into(),
    })?;
    let root = *c0_accept
        .first()
        .ok_or("Accept codec omitted action root")?;
    let c0 = *c0_accept.get(1).ok_or("Accept codec omitted c0")?;
    let c1 = *c1_accept.get(1).ok_or("Accept codec omitted c1")?;
    if c1_accept.first() != Some(&root) {
        return Err("candidate Accept choices have different root tokens".into());
    }
    let decision =
        legal_mask::allowed_next_tokens_with_parameters(&[root], &observation, &prefix.history)?;
    if decision.forced
        || decision.allowed_token_ids.len() != 2
        || !decision.allowed_token_ids.contains(&c0)
        || !decision.allowed_token_ids.contains(&c1)
    {
        return Err(format!(
            "isolation Accept support must contain only c0/c1: {:?}",
            decision.allowed_token_ids
        ));
    }
    let token_ids = [prefix.transcript.as_slice(), std::slice::from_ref(&root)].concat();
    let mut ledger = prefix.ledger.clone();
    let candidate_memory = ledger.plan_prefix(&token_ids, &decision.allowed_token_ids, 0)?;
    if candidate_memory.transcript_ids() != token_ids {
        return Err("read-only plan is not bound to the exact Accept context".into());
    }
    Ok(IsolationCase {
        name,
        episode_world: world,
        token_ids,
        allowed_token_ids: decision.allowed_token_ids,
        candidate_memory,
        prefix,
        receipt_override,
    })
}

fn source_receipt(prefix: &PrefixFixture, owner: &str) -> Result<ProbeFeedback, String> {
    prefix
        .episode
        .observe()
        .probe_feedback
        .iter()
        .find(|receipt| receipt.candidate_id == owner)
        .cloned()
        .ok_or_else(|| format!("source Episode has no real receipt for {owner}"))
}

fn receipt_rows(receipts: &[ProbeFeedback]) -> Vec<Value> {
    receipts
        .iter()
        .map(|receipt| {
            json!({
                "candidate_id":receipt.candidate_id,
                "scale":receipt.scale,
                "objective_cost":receipt.objective_cost,
                "work_cost":receipt.work_cost,
                "residual_work":receipt.residual_work,
                "tokens":{"objective_cost":codec::metric_token(receipt.objective_cost),"work_cost":codec::metric_token(receipt.work_cost),"residual_work":codec::metric_token(receipt.residual_work)},
                "real_execution_timings":{"cpu_wall_ns":receipt.cpu_wall_ns,"cpu_task_wall_ns":receipt.cpu_task_wall_ns,"cpu_kernel_wall_ns":receipt.cpu_kernel_wall_ns},
            })
        })
        .collect()
}

fn probe_receipt_token_positions(prefix: &PrefixFixture, owner: &str) -> Result<Value, String> {
    let probe_action = prefix
        .script_trace
        .iter()
        .find(|row| row["action"]["type"] == "probe" && row["action"]["candidate_id"] == owner)
        .ok_or_else(|| format!("missing scripted probe action for {owner}"))?;
    let result_start = probe_action["result_start"]
        .as_u64()
        .map(|value| value as usize)
        .or_else(|| {
            probe_action["action_token_start"].as_u64().map(|start| {
                start as usize
                    + probe_action["action_token_ids"]
                        .as_array()
                        .map_or(0, Vec::len)
            })
        })
        .ok_or("probe trace omitted result start")?;
    let result_tokens: Vec<i64> = probe_action["result_token_ids"]
        .as_array()
        .ok_or("probe trace omitted result token IDs")?
        .iter()
        .map(|token| token.as_i64().ok_or("non-integer probe result token"))
        .collect::<Result<_, _>>()?;
    let lane = owner
        .strip_prefix('c')
        .and_then(|suffix| suffix.parse::<i64>().ok())
        .ok_or_else(|| format!("invalid candidate owner {owner}"))?;
    let id_token = 28 + lane;
    let local_owner = result_tokens
        .iter()
        .position(|token| *token == id_token)
        .ok_or_else(|| format!("new probe result omitted candidate owner {owner}"))?;
    let local_scale_start = local_owner + 1;
    let local_values_start = local_owner + 3;
    if local_values_start + 3 > result_tokens.len() {
        return Err("probe receipt numeric tokens were truncated".into());
    }
    Ok(json!({
        "owner_id_token_position":result_start+local_owner,
        "scale_token_positions":[result_start+local_scale_start,result_start+local_scale_start+1],
        "measurement_token_positions":{"objective_cost":result_start+local_values_start,"work_cost":result_start+local_values_start+1,"residual_work":result_start+local_values_start+2},
        "measurement_token_ids":{"objective_cost":result_tokens[local_values_start],"work_cost":result_tokens[local_values_start+1],"residual_work":result_tokens[local_values_start+2]},
    }))
}

fn validate_case_set(cases: &[IsolationCase; 4]) -> Result<Value, String> {
    let forward = &cases[0];
    let reversed = &cases[1];
    let c0_mix = &cases[2];
    let c1_mix = &cases[3];
    let expected_sequence = &forward.prefix.script_trace;
    let same_prefix_start = cases.iter().all(|case| {
        case.prefix.initial_model_input == forward.prefix.initial_model_input
            && case.prefix.pre_first_receipt_input == forward.prefix.pre_first_receipt_input
    });
    let same_action_token_sequence = cases.iter().all(|case| {
        case.prefix.script_trace.len() == expected_sequence.len()
            && case
                .prefix
                .script_trace
                .iter()
                .zip(expected_sequence)
                .all(|(left, right)| {
                    left["action_token_ids"] == right["action_token_ids"]
                        && left["event"] == right["event"]
                })
    });
    if !same_prefix_start || !same_action_token_sequence {
        return Err(
            "isolation cases changed the public start or scripted action/event sequence".into(),
        );
    }
    let logical_receipts = |receipts: &[ProbeFeedback]| {
        receipts
            .iter()
            .map(|receipt| {
                json!({
                    "candidate_id":receipt.candidate_id,
                    "scale":receipt.scale,
                    "objective_cost":receipt.objective_cost,
                    "work_cost":receipt.work_cost,
                    "residual_work":receipt.residual_work,
                })
            })
            .collect::<Vec<_>>()
    };
    let mut episode_snapshot_matches_trace = true;
    let mut mixed_logical_receipts_match_forward = true;
    let mut actual_cost_deltas = Vec::new();
    for case in cases {
        let actual_snapshot = serde_json::to_value(case.prefix.episode.observe())
            .map_err(|error| error.to_string())?;
        let traced_snapshot = case
            .prefix
            .script_trace
            .last()
            .map(|row| row["actual_episode_observation"].clone())
            .ok_or("scripted prefix omitted its last actual Episode observation")?;
        episode_snapshot_matches_trace &= actual_snapshot == traced_snapshot;
        if case.episode_world == ConditionalWorld::Forward {
            mixed_logical_receipts_match_forward &=
                logical_receipts(&case.prefix.episode.observe().probe_feedback)
                    == logical_receipts(&forward.prefix.episode.observe().probe_feedback);
            actual_cost_deltas.push(json!({
                "condition":case.name,
                "measured_episode_interaction_cost":case.prefix.episode.observe().budget.accumulated_interaction_cost,
                "forward_original_cost":forward.prefix.episode.observe().budget.accumulated_interaction_cost,
                "difference_due_to_independent_probe_timing":case.prefix.episode.observe().budget.accumulated_interaction_cost-forward.prefix.episode.observe().budget.accumulated_interaction_cost,
            }));
        }
    }
    if !episode_snapshot_matches_trace || !mixed_logical_receipts_match_forward {
        return Err(format!(
            "model-side edits failed real Episode ledger audit: episode_snapshot_matches_trace={episode_snapshot_matches_trace}, logical_receipts_match_forward={mixed_logical_receipts_match_forward}"
        ));
    }
    let nominal_costs_by_step = |case: &IsolationCase| -> Result<Vec<f64>, String> {
        case.prefix
            .script_trace
            .iter()
            .map(|row| {
                row["model_visible_nominal_cost"]
                    .as_f64()
                    .ok_or("frozen trace omitted model-visible nominal cost".into())
            })
            .collect()
    };
    let reference_nominal_costs = nominal_costs_by_step(forward)?;
    let model_visible_costs_match = cases.iter().all(|case| {
        nominal_costs_by_step(case).is_ok_and(|costs| costs == reference_nominal_costs)
    });
    if !model_visible_costs_match {
        return Err("frozen model-visible nominal costs differ across the four cases".into());
    }
    let nominal_formula_matches = cases.iter().all(|case| {
        case.prefix.script_trace.iter().all(|row| {
            let budget = &row["public_observation"]["budget"];
            let (
                Some(actions_used),
                Some(probes_used),
                Some(action_cost),
                Some(probe_cost),
                Some(displayed),
            ) = (
                budget["actions_used"].as_f64(),
                budget["probes_used"].as_f64(),
                budget["action_cost"].as_f64(),
                budget["probe_cost"].as_f64(),
                budget["accumulated_interaction_cost"].as_f64(),
            )
            else {
                return false;
            };
            let formula = actions_used * action_cost + probes_used * probe_cost;
            (formula - displayed).abs() <= 1e-12
        })
    });
    if !nominal_formula_matches {
        return Err(
            "model-visible frozen cost did not match the asserted nominal-fee formula".into(),
        );
    }
    let forward_tokens = &forward.prefix.transcript;
    let c0_positions = probe_receipt_token_positions(&forward.prefix, "c0")?;
    let c1_positions = probe_receipt_token_positions(&forward.prefix, "c1")?;
    let reversed_c0_positions = probe_receipt_token_positions(&reversed.prefix, "c0")?;
    let reversed_c1_positions = probe_receipt_token_positions(&reversed.prefix, "c1")?;
    let original_forward_reversed_changed: Vec<usize> = forward
        .prefix
        .transcript
        .iter()
        .zip(&reversed.prefix.transcript)
        .enumerate()
        .filter_map(|(index, (left, right))| (left != right).then_some(index))
        .collect();
    let receipt_metric_positions = [
        &c0_positions,
        &c1_positions,
        &reversed_c0_positions,
        &reversed_c1_positions,
    ]
    .iter()
    .flat_map(|positions| {
        positions["measurement_token_positions"]
            .as_object()
            .into_iter()
            .flat_map(|object| object.values())
    })
    .map(|position| {
        position
            .as_u64()
            .map(|value| value as usize)
            .ok_or("invalid receipt measurement token position")
    })
    .collect::<Result<Vec<_>, _>>()?;
    if forward.prefix.transcript.len() != reversed.prefix.transcript.len()
        || original_forward_reversed_changed.is_empty()
        || original_forward_reversed_changed
            .iter()
            .any(|position| !receipt_metric_positions.contains(position))
    {
        return Err(format!(
            "original Forward/Reversed transcript differs outside the two receipts' numeric tokens: {:?}",
            original_forward_reversed_changed
        ));
    }
    let validate_one_owner_override =
        |case: &IsolationCase, owner_positions: &Value| -> Result<Vec<usize>, String> {
            if case.prefix.transcript.len() != forward_tokens.len() {
                return Err("single receipt intervention changed transcript length".into());
            }
            let changed: Vec<usize> = forward_tokens
                .iter()
                .zip(&case.prefix.transcript)
                .enumerate()
                .filter_map(|(index, (base, changed))| (base != changed).then_some(index))
                .collect();
            let metric_positions = owner_positions["measurement_token_positions"]
                .as_object()
                .ok_or("receipt audit omitted measurement token positions")?
                .values()
                .map(|position| {
                    position
                        .as_u64()
                        .map(|value| value as usize)
                        .ok_or("invalid measurement token position")
                })
                .collect::<Result<Vec<_>, _>>()?;
            if changed.is_empty()
                || changed
                    .iter()
                    .any(|position| !metric_positions.contains(position))
            {
                return Err(format!(
                    "mixed row changed tokens outside receipt {owner_positions}: {changed:?}"
                ));
            }
            Ok(changed)
        };
    let c0_changed_positions = validate_one_owner_override(c0_mix, &c0_positions)?;
    let c1_changed_positions = validate_one_owner_override(c1_mix, &c1_positions)?;
    if reversed.prefix.episode.observe().probe_feedback.len() != 2 {
        return Err("original reversed control did not retain two actual receipts".into());
    }
    Ok(json!({
        "same_initial_and_preprobe_inputs":same_prefix_start,
        "same_candidate_ids_scales_and_action_event_order":same_action_token_sequence,
        "mixed_rows_preserve_actual_forward_logical_receipt_values":mixed_logical_receipts_match_forward,
        "each_real_episode_snapshot_matches_its_unmodified_action_result":episode_snapshot_matches_trace,
        "independent_probe_cpu_timing_is_preserved_but_not_required_to_match":cases.iter().map(|case|json!({"case":case.name,"real_receipts":receipt_rows(&case.prefix.episode.observe().probe_feedback)})).collect::<Vec<_>>(),
        "actual_episode_cost_differences_across_independent_reruns":actual_cost_deltas,
        "candidate_receipt_value_diff_positions":{"c0_only":c0_changed_positions,"c1_only":c1_changed_positions},
        "c0_receipt_token_positions":c0_positions,
        "c1_receipt_token_positions":c1_positions,
        "c0_c1_owner_and_scale_tokens_preserved":true,
        "original_forward_reversed_transcript_differs_only_at_receipt_measurement_tokens":true,
        "forward_reversed_changed_token_positions":original_forward_reversed_changed,
        "original_reversed_c0_receipt_token_positions":reversed_c0_positions,
        "original_reversed_c1_receipt_token_positions":reversed_c1_positions,
        "cost_view":"model-visible cumulative interaction cost was recomputed per action as actions_used*action_cost + probes_used*probe_cost; the actual Episode ledger and cpu timing fields remain untouched",
        "same_model_visible_nominal_cost_at_each_script_step_across_cases":model_visible_costs_match,
        "nominal_fee_formula_numerically_verified":nominal_formula_matches,
        "synthetic_input_intervention":true,
        "autonomous_or_natural_task_score":false,
    }))
}

fn score_case(model: &GeneralCraLm, case: &IsolationCase) -> Result<Value, String> {
    let batch = TokenBatch::from_i64(vec![1, case.token_ids.len()], case.token_ids.clone(), None)
        .map_err(|error| error.to_string())?;
    let forward = model
        .forward_low_memory_with_candidate_memory(
            &batch,
            std::slice::from_ref(&case.candidate_memory),
            None,
        )
        .map_err(|error| error.to_string())?;
    let row_position = case
        .token_ids
        .len()
        .checked_sub(1)
        .ok_or("empty frozen model context")?;
    let vocab = model.config().vocab_size;
    let logits = forward.logits().data();
    let row_start = row_position * vocab;
    let row = logits
        .get(row_start..row_start + vocab)
        .ok_or("candidate-ID decision logits row missing")?;
    let probabilities = masked_probabilities(row, &case.allowed_token_ids, 1.0)
        .map_err(|error| error.to_string())?;
    let prob = |token_id: i64| -> Result<f64, String> {
        let index = case
            .allowed_token_ids
            .iter()
            .position(|allowed| *allowed == token_id)
            .ok_or_else(|| format!("candidate token {token_id} is not legal"))?;
        Ok(probabilities[index])
    };
    let model_path = candidate_memory_path_audit(
        &forward,
        model,
        &case.token_ids,
        case.token_ids.len(),
        row_position,
    )?;
    let model_visible_receipts = &case.prefix.last_outcome.observation.probe_feedback;
    let actual_receipts = &case.prefix.episode.observe().probe_feedback;
    Ok(json!({
        "input_name":case.name,
        "episode_world_out_of_band":case.episode_world,
        "intervention":"frozen_input_diagnostic; never a natural task score",
        "model_input_token_ids":case.token_ids,
        "model_input_token_count":case.token_ids.len(),
        "allowed_candidate_id_token_ids":case.allowed_token_ids,
        "receipt_owner_provenance":{"model_visible_receipts":receipt_rows(model_visible_receipts),"actual_episode_receipts_unchanged":receipt_rows(actual_receipts),"override":case.receipt_override},
        "actual_episode_interaction_cost":case.prefix.episode.observe().budget.accumulated_interaction_cost,
        "model_visible_nominal_interaction_cost":case.prefix.last_outcome.observation.budget.accumulated_interaction_cost,
        "candidate_probabilities":{"c0":prob(28)?,"c1":prob(29)?},
        "final_candidate_id_logits":{"position":row_position,"c0_token_id":28,"c0":row[28],"c1_token_id":29,"c1":row[29]},
        "candidate_memory_path":model_path,
        "scripted_prefix_action_trace":case.prefix.script_trace,
    }))
}

fn fixed_query_readout_decomposition(
    rows: &mut [Value],
    model: &GeneralCraLm,
) -> Result<Value, String> {
    let reference = rows
        .iter()
        .find(|row| row["input_name"] == "forward_original_frozen_cost")
        .ok_or("fixed-query audit omitted its reference input")?;
    let reference_query: Vec<f64> = serde_json::from_value(
        reference["candidate_memory_path"]["candidate_scoring_query_at_accept"].clone(),
    )
    .map_err(|error| format!("cannot decode reference scoring query: {error}"))?;
    let layer = model
        .layer_count()
        .checked_sub(1)
        .ok_or("candidate memory model has no core layer")?;
    let weight_name = if model.layer_count() == 1 {
        "core.output.weight".to_owned()
    } else {
        format!("core.layers.{layer}.output.weight")
    };
    let weight = model
        .weights()
        .tensor(&weight_name)
        .ok_or_else(|| format!("model omitted candidate readout weight {weight_name}"))?;
    if weight.shape().len() != 2 || weight.shape()[0] != reference_query.len() {
        return Err(format!(
            "candidate readout weight {:?} is incompatible with query width {}",
            weight.shape(),
            reference_query.len()
        ));
    }
    let input_width = weight.shape()[1];
    let output_width = weight.shape()[0];
    let score_from_query = |slots: &[Vec<f64>], query: &[f64]| -> Result<f64, String> {
        if slots.is_empty()
            || slots.iter().any(|slot| slot.len() != input_width)
            || query.len() != output_width
        {
            return Err("candidate slot, query, and projection dimensions disagree".into());
        }
        let mut projected = vec![0.0; output_width];
        for input in 0..input_width {
            let lane_mean = slots.iter().map(|slot| slot[input]).sum::<f64>() / slots.len() as f64;
            for output in 0..output_width {
                projected[output] += lane_mean * weight.data()[output * input_width + input];
            }
        }
        Ok(projected
            .iter()
            .zip(query)
            .map(|(left, right)| left * right)
            .sum::<f64>()
            / (input_width as f64).sqrt())
    };
    let reference_memory = &reference["candidate_memory_path"]["candidate_memory_final"];
    let reference_slots: [Vec<Vec<f64>>; 2] = ["c0", "c1"]
        .map(|candidate| {
            serde_json::from_value(reference_memory[candidate]["slot_vectors"].clone())
                .map_err(|error| format!("cannot decode reference {candidate} slots: {error}"))
        })
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?
        .try_into()
        .map_err(|_| "expected exactly two candidate slot banks")?;
    let reference_scores = [
        score_from_query(&reference_slots[0], &reference_query)?,
        score_from_query(&reference_slots[1], &reference_query)?,
    ];
    let reference_native: Vec<f64> = ["c0", "c1"]
        .iter()
        .map(|id| {
            reference["candidate_memory_path"]["candidate_memory_candidate_scores"]
                ["at_accept_candidate_id_decision"][format!("{id}_lane{}", usize::from(*id == "c1"))]
                .as_f64()
                .ok_or_else(|| format!("reference omitted native score for {id}"))
        })
        .collect::<Result<_, _>>()?;
    let reference_reproduction_error = reference_scores
        .iter()
        .zip(&reference_native)
        .map(|(computed, native)| (computed - native).abs())
        .fold(0.0, f64::max);
    for row in rows.iter_mut() {
        let path = &mut row["candidate_memory_path"];
        let query: Vec<f64> =
            serde_json::from_value(path["candidate_scoring_query_at_accept"].clone())
                .map_err(|error| format!("cannot decode scoring query: {error}"))?;
        let memory = path["candidate_memory_final"].clone();
        let slots: [Vec<Vec<f64>>; 2] = ["c0", "c1"]
            .map(|candidate| {
                serde_json::from_value(memory[candidate]["slot_vectors"].clone())
                    .map_err(|error| format!("cannot decode {candidate} slots: {error}"))
            })
            .into_iter()
            .collect::<Result<Vec<_>, _>>()?
            .try_into()
            .map_err(|_| "expected exactly two candidate slot banks")?;
        let native: Vec<f64> = ["c0", "c1"]
            .iter()
            .map(|id| {
                path["candidate_memory_candidate_scores"]["at_accept_candidate_id_decision"]
                    [format!("{id}_lane{}", usize::from(*id == "c1"))]
                .as_f64()
                .ok_or_else(|| format!("row omitted native score for {id}"))
            })
            .collect::<Result<_, _>>()?;
        let native_recomputed = [
            score_from_query(&slots[0], &query)?,
            score_from_query(&slots[1], &query)?,
        ];
        let fixed_query_scores = [
            score_from_query(&slots[0], &reference_query)?,
            score_from_query(&slots[1], &reference_query)?,
        ];
        let slot_deltas_by_lane = [0usize, 1].map(|lane| {
            let by_slot: Vec<f64> = slots[lane]
                .iter()
                .zip(&reference_slots[lane])
                .map(|(current, base)| {
                    current
                        .iter()
                        .zip(base)
                        .map(|(left, right)| (left - right).powi(2))
                        .sum::<f64>()
                        .sqrt()
                })
                .collect();
            let whole_lane_l2 = by_slot
                .iter()
                .map(|value| value * value)
                .sum::<f64>()
                .sqrt();
            json!({"per_slot_l2":by_slot,"whole_lane_l2":whole_lane_l2})
        });
        let decomposition = json!({
            "reference_input":"forward_original_frozen_cost",
            "reference_query_fixed_for_all_conditions":reference_query,
            "native_candidate_score_recomputed_with_native_query":native_recomputed,
            "native_score_max_abs_reproduction_error":native.iter().zip(native_recomputed).map(|(a,b)|(a-b).abs()).fold(0.0,f64::max),
            "fixed_query_candidate_scores":[fixed_query_scores[0],fixed_query_scores[1]],
            "candidate_score_actual_delta_from_reference":[native[0]-reference_native[0],native[1]-reference_native[1]],
            "candidate_score_slot_component_at_fixed_query":[fixed_query_scores[0]-reference_scores[0],fixed_query_scores[1]-reference_scores[1]],
            "candidate_score_query_component_at_changed_slots":[native[0]-fixed_query_scores[0],native[1]-fixed_query_scores[1]],
            "relative_score_actual_delta_from_reference":(native[1]-native[0])-(reference_native[1]-reference_native[0]),
            "relative_score_slot_component_at_fixed_query":(fixed_query_scores[1]-fixed_query_scores[0])-(reference_scores[1]-reference_scores[0]),
            "relative_score_query_component_at_changed_slots":(native[1]-fixed_query_scores[1])-(native[0]-fixed_query_scores[0]),
            "slot_state_delta_l2_by_candidate": {"c0":slot_deltas_by_lane[0],"c1":slot_deltas_by_lane[1]},
            "scope":"read-only counterfactual decomposition; the query is held to the Forward baseline at scoring only, while each condition's slot state remains as produced by its own full input",
        });
        path["fixed_query_readout_decomposition"] = decomposition;
    }
    Ok(json!({
        "reference_input":"forward_original_frozen_cost",
        "candidate_readout_weight_parameter":weight_name,
        "weight_shape":weight.shape(),
        "reference_query_width":reference_query.len(),
        "fixed_query_reference_native_score_reproduction_max_abs_error":reference_reproduction_error,
        "reference_native_scores":reference_native,
        "reference_fixed_query_scores":reference_scores,
        "interpretation_limit":"This intervention isolates scoring-time query contribution conditional on each case's slot state. It does not freeze query influence during earlier writes and does not identify a unique causal module.",
    }))
}

fn load_checkpoint(path: &Path, expected_step: u64, config: Config) -> Result<Trainer, String> {
    if !path.is_file() {
        return Err(format!("checkpoint not found: {}", path.display()));
    }
    let trainer = Trainer::load_checkpoint(path)
        .map_err(|error| format!("cannot load {}: {error}", path.display()))?;
    if trainer.step_count() != expected_step || !checkpoint_config_matches(trainer.model(), config)
    {
        return Err(format!(
            "checkpoint identity mismatch at {}: step={}, config={:?}",
            path.display(),
            trainer.step_count(),
            trainer.model().config()
        ));
    }
    Ok(trainer)
}

fn write_report(path: &Path, value: &Value) -> Result<(), String> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|error| format!("refusing to overwrite {}: {error}", path.display()))?;
    file.write_all(&serde_json::to_vec_pretty(value).map_err(|error| error.to_string())?)
        .map_err(|error| error.to_string())?;
    file.sync_all().map_err(|error| error.to_string())
}

pub(super) fn run() -> Result<(), String> {
    let started = Instant::now();
    let args = parse_args()?;
    if args.output.exists() {
        return Err(format!(
            "isolation output already exists: {}",
            args.output.display()
        ));
    }
    fs::create_dir_all(&args.output).map_err(|error| error.to_string())?;
    let config = diagnostic_config();
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let source_report_path = manifest.join(SOURCE_REPORT_RELATIVE);
    let source_report: Value =
        serde_json::from_slice(&fs::read(&source_report_path).map_err(|error| error.to_string())?)
            .map_err(|error| error.to_string())?;
    let expected_step0_fingerprint = source_report["checkpoint_source"]["fingerprint"]
        .as_str()
        .ok_or("paired fit report omitted the step0 fingerprint")?;
    let expected_step64_fingerprint = source_report["training"]["final_fingerprint"]
        .as_str()
        .ok_or("paired fit report omitted the step64 fingerprint")?;
    let step0_path = if args.step0.is_absolute() {
        args.step0.clone()
    } else {
        std::env::current_dir()
            .map_err(|error| error.to_string())?
            .join(&args.step0)
    };
    let step64_path = if args.step64.is_absolute() {
        args.step64.clone()
    } else {
        std::env::current_dir()
            .map_err(|error| error.to_string())?
            .join(&args.step64)
    };
    let step0 = load_checkpoint(&step0_path, 0, config)?;
    let step64 = load_checkpoint(&step64_path, 64, config)?;
    let step0_fp = policy_fingerprint(step0.model());
    let step64_fp = policy_fingerprint(step64.model());
    if format!("{step0_fp:016x}") != expected_step0_fingerprint
        || format!("{step64_fp:016x}") != expected_step64_fingerprint
    {
        return Err(
            "step0/step64 checkpoint fingerprint differs from the paired-fit report".into(),
        );
    }

    let data_started = Instant::now();
    let forward_base = build_frozen_cost_prefix(ConditionalWorld::Forward, config)?;
    let reversed_base = build_frozen_cost_prefix(ConditionalWorld::Reversed, config)?;
    let reverse_c0 = source_receipt(&reversed_base, "c0")?;
    let reverse_c1 = source_receipt(&reversed_base, "c1")?;
    let c0_override = ReceiptNumericOverride {
        owner_id: "c0".into(),
        replacement: reverse_c0,
        source_world: ConditionalWorld::Reversed,
    };
    let c1_override = ReceiptNumericOverride {
        owner_id: "c1".into(),
        replacement: reverse_c1,
        source_world: ConditionalWorld::Reversed,
    };
    let c0_only = build_frozen_cost_prefix_with_override(
        ConditionalWorld::Forward,
        config,
        Some(&c0_override),
    )?;
    let c1_only = build_frozen_cost_prefix_with_override(
        ConditionalWorld::Forward,
        config,
        Some(&c1_override),
    )?;
    let cases_vec = vec![
        build_case(
            "forward_original_frozen_cost",
            ConditionalWorld::Forward,
            forward_base,
            Value::Null,
        )?,
        build_case(
            "reversed_original_frozen_cost",
            ConditionalWorld::Reversed,
            reversed_base,
            Value::Null,
        )?,
        build_case(
            "forward_only_c0_values_from_reversed_c0",
            ConditionalWorld::Forward,
            c0_only,
            json!({"owner_id":"c0","source_world":ConditionalWorld::Reversed,"values_replaced":["objective_cost","work_cost","residual_work"]}),
        )?,
        build_case(
            "forward_only_c1_values_from_reversed_c1",
            ConditionalWorld::Forward,
            c1_only,
            json!({"owner_id":"c1","source_world":ConditionalWorld::Reversed,"values_replaced":["objective_cost","work_cost","residual_work"]}),
        )?,
    ];
    let cases: [IsolationCase; 4] = cases_vec
        .try_into()
        .map_err(|_| "isolation needs exactly four cases")?;
    let validation = validate_case_set(&cases)?;
    let data_seconds = data_started.elapsed().as_secs_f64();

    let mut checkpoint_results = Vec::new();
    for (step, trainer, fingerprint) in [(0u64, &step0, step0_fp), (64u64, &step64, step64_fp)] {
        let mut rows = Vec::with_capacity(cases.len());
        for case in &cases {
            rows.push(score_case(trainer.model(), case)?);
        }
        let fixed_query_readout = fixed_query_readout_decomposition(&mut rows, trainer.model())?;
        let p1_by_name: BTreeMap<&str, f64> = rows
            .iter()
            .filter_map(|row| {
                Some((
                    row["input_name"].as_str()?,
                    row["candidate_probabilities"]["c1"].as_f64()?,
                ))
            })
            .collect();
        let original_direction_gap = p1_by_name["forward_original_frozen_cost"]
            - p1_by_name["reversed_original_frozen_cost"];
        let single_receipt_effects = json!({
            "forward_p_c1_minus_reversed_p_c1_on_original_receipts":original_direction_gap,
            "p_c1_change_after_only_c0_receipt_value_replacement":p1_by_name["forward_only_c0_values_from_reversed_c0"]-p1_by_name["forward_original_frozen_cost"],
            "p_c1_change_after_only_c1_receipt_value_replacement":p1_by_name["forward_only_c1_values_from_reversed_c1"]-p1_by_name["forward_original_frozen_cost"],
        });
        checkpoint_results.push(json!({
            "optimizer_step":step,
            "fingerprint":format!("{fingerprint:016x}"),
            "conditions":rows,
            "fixed_query_readout_decomposition":fixed_query_readout,
            "directional_and_single_receipt_probability_differences":single_receipt_effects,
            "interpretation_limit":"These are read-only conditional logit responses to controlled input edits. They do not establish learned binding, causality beyond these inputs, natural task success, or generalization.",
        }));
    }
    let report = json!({
        "schema":"cra-read-only-receipt-owner-isolation-v1",
        "status":"completed",
        "scope":"single fixed synthetic forward/reversed pair; four frozen-input conditions scored at step0 and step64; no training",
        "intervention":{"base":"receipt-visible original Forward and Reversed real environments; only cumulative model-visible interaction costs are frozen to per-step nominal fees","mixed":"start from the real Forward Episode; replace exactly one model-facing receipt's objective_cost/work_cost/residual_work with the real Reversed receipt values for that same candidate ID; preserve owner ID, scale, action tokens, event order and real Episode ledger","autonomous_result":false,"natural_task_score":false,"teacher_or_ranking_input":false},
        "checkpoint_source":{"report_path":source_report_path,"step0_path":step0_path,"step0_fingerprint":format!("{step0_fp:016x}"),"step64_path":step64_path,"step64_fingerprint":format!("{step64_fp:016x}"),"step64_training_passed":source_report["paired_fit_passed"]},
        "input_and_ledger_validation":validation,
        "cases":[
            {"name":cases[0].name,"episode_world":cases[0].episode_world,"model_input_token_ids":cases[0].token_ids,"model_visible_receipts":receipt_rows(&cases[0].prefix.last_outcome.observation.probe_feedback),"actual_episode_receipts":receipt_rows(&cases[0].prefix.episode.observe().probe_feedback),"owner_override":cases[0].receipt_override},
            {"name":cases[1].name,"episode_world":cases[1].episode_world,"model_input_token_ids":cases[1].token_ids,"model_visible_receipts":receipt_rows(&cases[1].prefix.last_outcome.observation.probe_feedback),"actual_episode_receipts":receipt_rows(&cases[1].prefix.episode.observe().probe_feedback),"owner_override":cases[1].receipt_override},
            {"name":cases[2].name,"episode_world":cases[2].episode_world,"model_input_token_ids":cases[2].token_ids,"model_visible_receipts":receipt_rows(&cases[2].prefix.last_outcome.observation.probe_feedback),"actual_episode_receipts":receipt_rows(&cases[2].prefix.episode.observe().probe_feedback),"owner_override":cases[2].receipt_override},
            {"name":cases[3].name,"episode_world":cases[3].episode_world,"model_input_token_ids":cases[3].token_ids,"model_visible_receipts":receipt_rows(&cases[3].prefix.last_outcome.observation.probe_feedback),"actual_episode_receipts":receipt_rows(&cases[3].prefix.episode.observe().probe_feedback),"owner_override":cases[3].receipt_override},
        ],
        "checkpoint_read_only_scores":checkpoint_results,
        "timing":{"fixture_rebuild_seconds":data_seconds,"total_seconds":started.elapsed().as_secs_f64()},
        "limitations":["Only one synthetic paired task is used.","Mixed inputs are counterfactual frozen-input diagnostics, not environment trajectories.","Candidate lane identities are explicitly routed by the public ledger; numeric score changes alone are not evidence that the model learned an owner-binding rule."],
    });
    let output_path = args.output.join("binding-isolation.json");
    write_report(&output_path, &report)?;
    println!(
        "read-only candidate binding isolation: {}",
        output_path.display()
    );
    Ok(())
}
