//! Gold-prefix protocol generalization checks for the trained cognitive policy.
//!
//! These are not free rollouts from the task start: the legal intermediate
//! prefixes are produced by the real environment using one explicitly scripted
//! demonstration. The model is only evaluated on the next action at each
//! prefix; no training update is performed here.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

use cra_general::cognitive_probe::{Action, ActionEvent, Candidate, CandidatePolicy, OperationId};
use cra_general::policy_gradient::policy_fingerprint;
use cra_general::train::{MaskedSupervisedTarget, Trainer};
use serde_json::{Value, json};

use super::*;

const STEP48_CHECKPOINT: &str = "docs/evidence/cognitive_learning_diagnostics_2026-12-06/run3/resume-width32/positive-control-width-32/after-bounded-ce.cra";
const STEP48_FINGERPRINT: u64 = 0x12e3_7a94_18f4_7f26;
const STEP48_OPTIMIZER_STEP: u64 = 48;
const DIAGNOSTIC_SEED: u64 = 11;
const OUTPUT_PATH: &str = "docs/evidence/cognitive_learning_diagnostics_2026-12-06/protocol-generalization/step48-gold-prefix.json";

struct VariantTrace {
    candidate_id: String,
    probe_scale: u32,
    prefixes: Vec<FixedPrefix>,
    environment_trace: Vec<Value>,
    events: Vec<ActionEvent>,
    initial_model_input_tokens: Vec<i64>,
    scenario_seed: u64,
    probe_receipt: Value,
    probe_result_token_ids: Vec<i64>,
}

fn build_real_variant_trace(
    seed: u64,
    config: Config,
    candidate_id: &str,
    probe_scale: u32,
) -> Result<VariantTrace, String> {
    let budget = ProbeBudget {
        max_actions: config.max_actions,
        max_probes: config.train_max_probes,
        action_cost: 0.01,
        probe_cost: 0.1,
    };
    let scenario_seed = seed ^ 0x4445_5600_0000_0000;
    let mut episode = episode_for_task(config.task, Split::Dev, scenario_seed, seed, 0, budget)?;
    let domain = episode.observe().legal_operations.scale_domain;
    if !domain.contains(probe_scale) {
        return Err(format!(
            "requested probe scale {probe_scale} is outside the actual task domain {}..={}",
            domain.min, domain.max
        ));
    }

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
    if ledger.is_none() {
        return Err("protocol generalization requires the configured candidate memory".into());
    }
    let mut history = legal_mask::PublicHistory::default();
    let mut feedback_seen_mask = vec![false; transcript.len()];
    let mut feedback_seen = false;
    let mut feedback_count = 0usize;
    let mut targets: Vec<MaskedSupervisedTarget> = Vec::new();
    let mut environment_trace = Vec::new();
    let mut events = Vec::new();

    let actions = [
        Action::Propose {
            candidate: Candidate {
                id: candidate_id.to_owned(),
                policy: CandidatePolicy::Single {
                    operation: OperationId::A,
                },
                parents: Vec::new(),
            },
        },
        Action::Probe {
            candidate_id: candidate_id.to_owned(),
            scale: probe_scale,
        },
        Action::Accept {
            candidate_id: candidate_id.to_owned(),
        },
        Action::Finalize {
            candidate_id: candidate_id.to_owned(),
        },
    ];
    let names = [
        "task_start",
        "candidate_established",
        "receipt_received",
        "ready_to_finalize",
    ];
    let mut prefixes = Vec::with_capacity(actions.len());
    for (index, action) in actions.iter().enumerate() {
        prefixes.push(FixedPrefix {
            name: names[index],
            transcript: transcript.clone(),
            observation: episode.observe().clone(),
            history: history.clone(),
            ledger: ledger
                .as_ref()
                .ok_or("candidate-memory ledger disappeared")?
                .clone(),
            next_action: action.clone(),
        });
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
            &mut environment_trace,
        )?;
        let valid = matches!(
            (index, &event),
            (0, ActionEvent::CandidateProposed { .. })
                | (1, ActionEvent::ProbeObserved { .. })
                | (2, ActionEvent::CandidateAccepted { .. })
                | (3, ActionEvent::Finalized { .. })
        );
        if !valid {
            return Err(format!(
                "real environment rejected the protocol prefix action {index} ({action:?}): {event:?}"
            ));
        }
        events.push(event);
    }

    let probe_step = environment_trace
        .get(1)
        .ok_or("real trace is missing its Probe step")?;
    let probe_receipt = probe_step["public_observation"]["probe_feedback"]
        .as_array()
        .and_then(|rows| rows.last())
        .cloned()
        .ok_or("real Probe did not return a public receipt")?;
    let probe_result_token_ids = probe_step["result_token_ids"]
        .as_array()
        .ok_or("real Probe trace is missing encoded result tokens")?
        .iter()
        .map(|token| token.as_i64().ok_or("invalid result token id"))
        .collect::<Result<Vec<_>, _>>()?;

    Ok(VariantTrace {
        candidate_id: candidate_id.to_owned(),
        probe_scale,
        prefixes,
        environment_trace,
        events,
        initial_model_input_tokens,
        scenario_seed,
        probe_receipt,
        probe_result_token_ids,
    })
}

fn quantized_receipt(receipt: &Value) -> Result<Value, String> {
    let metric = |key: &str| -> Result<Value, String> {
        let raw = receipt[key]
            .as_f64()
            .ok_or_else(|| format!("Probe receipt is missing numeric field {key}"))?;
        Ok(json!({
            "raw_value":raw,
            "codec_metric_token":codec::metric_token(raw),
        }))
    };
    Ok(json!({
        "candidate_id":receipt["candidate_id"],
        "scale":receipt["scale"],
        "objective_cost":metric("objective_cost")?,
        "work_cost":metric("work_cost")?,
        "residual_work":metric("residual_work")?,
        "timing_fields_are_not_in_action_context":true,
    }))
}

fn score_variant(
    model: &GeneralCraLm,
    config: Config,
    arm_name: &str,
    trace: &VariantTrace,
) -> Result<Value, String> {
    let mut prefix_rows = Vec::with_capacity(trace.prefixes.len());
    for point in &trace.prefixes {
        let reference = prefix_action_distribution(model, point, config, false)?;
        let greedy = prefix_action_distribution(model, point, config, true)?;
        prefix_rows.push(json!({
            "prefix_name":point.name,
            "gold_reference_action":point.next_action,
            "public_prefix_token_count":point.transcript.len(),
            "public_prefix_token_ids":point.transcript,
            "gold_prefix_full_masked_action_distribution":reference,
            "greedy_complete_action_from_same_prefix":greedy,
        }));
    }
    let all_greedy_match = prefix_rows.iter().all(|row| {
        row["greedy_complete_action_from_same_prefix"]["greedy_exact_action_match"].as_bool()
            == Some(true)
    });
    let nlls = prefix_rows
        .iter()
        .map(|row| {
            row["gold_prefix_full_masked_action_distribution"]["teacher_forced_action_nll"].as_f64()
        })
        .collect::<Option<Vec<_>>>();

    Ok(json!({
        "arm":arm_name,
        "provenance":"legal scripted prefix built by append_demo_action and real Episode::step; these prefixes are not model-generated",
        "candidate_id":trace.candidate_id,
        "probe_scale":trace.probe_scale,
        "scenario_seed":trace.scenario_seed,
        "initial_public_input_token_ids":trace.initial_model_input_tokens,
        "actual_probe_receipt":trace.probe_receipt,
        "quantized_probe_receipt":quantized_receipt(&trace.probe_receipt)?,
        "probe_step_result_token_ids":trace.probe_result_token_ids,
        "events":trace.events,
        "environment_trace":trace.environment_trace,
        "all_four_greedy_next_actions_match_reference":all_greedy_match,
        "gold_action_nlls_by_prefix":nlls,
        "prefixes":prefix_rows,
    }))
}

fn action_encoding_checks() -> Result<Value, String> {
    let propose = |id: &str| {
        codec::encode_action(&Action::Propose {
            candidate: Candidate {
                id: id.to_owned(),
                policy: CandidatePolicy::Single {
                    operation: OperationId::A,
                },
                parents: Vec::new(),
            },
        })
    };
    let probe = |scale| {
        codec::encode_action(&Action::Probe {
            candidate_id: "c0".into(),
            scale,
        })
    };
    let c0 = propose("c0")?;
    let c1 = propose("c1")?;
    let scale1 = probe(1)?;
    let scale2 = probe(2)?;
    let c0_decodes = codec::decode_action(&c0)?;
    let c1_decodes = codec::decode_action(&c1)?;
    let scale1_decodes = codec::decode_action(&scale1)?;
    let scale2_decodes = codec::decode_action(&scale2)?;
    let distinct_candidate = c0 != c1 && c0_decodes != c1_decodes;
    let distinct_scale = scale1 != scale2 && scale1_decodes != scale2_decodes;
    if !distinct_candidate || !distinct_scale {
        return Err(
            "candidate id or probe scale did not survive codec quantization distinctly".into(),
        );
    }
    Ok(json!({
        "c0_propose_token_ids":c0,
        "c1_propose_token_ids":c1,
        "candidate_encodings_distinct":distinct_candidate,
        "scale1_probe_token_ids":scale1,
        "scale2_probe_token_ids":scale2,
        "scale_encodings_distinct":distinct_scale,
        "round_trip_actions":{
            "c0":c0_decodes,
            "c1":c1_decodes,
            "scale1":scale1_decodes,
            "scale2":scale2_decodes,
        }
    }))
}

/// Load the accepted step-48 checkpoint without updating it and score legal
/// public gold prefixes that perturb candidate naming or a probe value.
pub(super) fn run_protocol_generalization() -> Result<(), String> {
    if !Path::new(STEP48_CHECKPOINT).is_file() {
        return Err(format!("step-48 checkpoint not found: {STEP48_CHECKPOINT}"));
    }
    let trainer = Trainer::load_checkpoint(STEP48_CHECKPOINT).map_err(|error| error.to_string())?;
    let before_fingerprint = policy_fingerprint(trainer.model());
    if trainer.step_count() != STEP48_OPTIMIZER_STEP || before_fingerprint != STEP48_FINGERPRINT {
        return Err(format!(
            "checkpoint identity mismatch: step={}, fingerprint={before_fingerprint:016x}; expected step={STEP48_OPTIMIZER_STEP}, fingerprint={STEP48_FINGERPRINT:016x}",
            trainer.step_count()
        ));
    }

    let config = diagnostic_config(DIAGNOSTIC_SEED, 32)?;
    let domain_trace = build_real_variant_trace(DIAGNOSTIC_SEED, config, "c0", 1)?;
    let domain = domain_trace.prefixes[0]
        .observation
        .legal_operations
        .scale_domain;
    if domain.min != 1 || !domain.contains(2) {
        return Err(format!(
            "the seed-matched task does not support the requested 1-to-2 scale mutation: {}..={}",
            domain.min, domain.max
        ));
    }
    let rename_trace = build_real_variant_trace(DIAGNOSTIC_SEED, config, "c1", 1)?;
    let scale_trace = build_real_variant_trace(DIAGNOSTIC_SEED, config, "c0", 2)?;

    let codec_checks = action_encoding_checks()?;
    let initial_public_input_match = domain_trace.initial_model_input_tokens
        == rename_trace.initial_model_input_tokens
        && domain_trace.initial_model_input_tokens == scale_trace.initial_model_input_tokens;
    let pre_probe_context_match =
        domain_trace.prefixes[1].transcript == scale_trace.prefixes[1].transcript;
    let renamed_candidate_context_differs =
        domain_trace.prefixes[1].transcript != rename_trace.prefixes[1].transcript;
    if !initial_public_input_match || !pre_probe_context_match || !renamed_candidate_context_differs
    {
        return Err(
            "variant traces did not preserve the common task prefix or distinct candidate token"
                .into(),
        );
    }
    let scale1_receipt_tokens = quantized_receipt(&domain_trace.probe_receipt)?;
    let scale2_receipt_tokens = quantized_receipt(&scale_trace.probe_receipt)?;
    let metric_token_equality = json!({
        "objective_cost_equal_after_quantization":scale1_receipt_tokens["objective_cost"]["codec_metric_token"] == scale2_receipt_tokens["objective_cost"]["codec_metric_token"],
        "work_cost_equal_after_quantization":scale1_receipt_tokens["work_cost"]["codec_metric_token"] == scale2_receipt_tokens["work_cost"]["codec_metric_token"],
        "residual_work_equal_after_quantization":scale1_receipt_tokens["residual_work"]["codec_metric_token"] == scale2_receipt_tokens["residual_work"]["codec_metric_token"],
    });
    let arms = vec![
        score_variant(
            trainer.model(),
            config,
            "reference_c0_scale1",
            &domain_trace,
        )?,
        score_variant(
            trainer.model(),
            config,
            "candidate_id_c1_scale1",
            &rename_trace,
        )?,
        score_variant(trainer.model(), config, "probe_scale2_c0", &scale_trace)?,
    ];
    let after_fingerprint = policy_fingerprint(trainer.model());
    let after_step = trainer.step_count();
    if after_fingerprint != before_fingerprint || after_step != STEP48_OPTIMIZER_STEP {
        return Err(
            "gold-prefix evaluation unexpectedly changed checkpoint parameters or step".into(),
        );
    }

    let report = json!({
        "schema":"cra-protocol-generalization-gold-prefix-v1",
        "scope":"teacher-constructed legal prefix stress test; not free rollout from the task start and not evidence that the model generated c1",
        "checkpoint":{
            "path":STEP48_CHECKPOINT,
            "optimizer_step":after_step,
            "fingerprint_before":format!("{before_fingerprint:016x}"),
            "fingerprint_after":format!("{after_fingerprint:016x}"),
            "read_only_identity_preserved":before_fingerprint==after_fingerprint && after_step==STEP48_OPTIMIZER_STEP,
        },
        "task_config":{
            "seed":DIAGNOSTIC_SEED,
            "split":"dev",
            "task":"conditional_complement",
            "width":32,
            "mask":config.mask,
            "candidate_memory":config.candidate_memory,
            "feedback_visible":config.feedback_visible,
            "feedback_writeback":config.feedback_writeback,
            "max_actions":config.max_actions,
            "max_probes":config.train_max_probes,
            "temperature":1.0,
            "decode":"same greedy complete-action scorer as the positive-control diagnostic",
        },
        "interpretation_limits":[
            "All prefixes, including c1, are supplied by a legal scripted trace and are not model-generated candidates.",
            "Gold-prefix NLLs and greedy next actions test continuation under changed names/values; they do not test autonomous discovery of c1 or scale 2.",
            "There is no sealed evaluation answer, oracle label, or hidden outcome in the model input; environment receipts are generated by real Episode::step calls.",
            "The original unmodified task-start free rollout result is recorded in run3; this report does not relabel the changed prefixes as free rollouts."
        ],
        "codec_identifiability":codec_checks,
        "matched_prefix_and_receipt_quantization":{
            "initial_public_input_token_sequences_equal":initial_public_input_match,
            "baseline_vs_scale2_candidate_established_prefix_equal":pre_probe_context_match,
            "baseline_vs_c1_candidate_established_prefix_distinct":renamed_candidate_context_differs,
            "scale1_receipt":scale1_receipt_tokens,
            "scale2_receipt":scale2_receipt_tokens,
            "scale1_scale2_metric_token_equality":metric_token_equality,
            "note":"The 32 log-bucket receipt codec may map nearby true numeric measurements to equal tokens; equality is reported as a result, never repaired by changing the probe or selecting another task. The scale itself remains separately encoded in the Probe action and receipt."
        },
        "arms":arms,
    });
    fs::create_dir_all(
        Path::new(OUTPUT_PATH)
            .parent()
            .ok_or("invalid output path")?,
    )
    .map_err(|error| error.to_string())?;
    let bytes = serde_json::to_vec_pretty(&report).map_err(|error| error.to_string())?;
    let mut output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(OUTPUT_PATH)
        .map_err(|error| {
            if error.kind() == std::io::ErrorKind::AlreadyExists {
                format!("refusing to overwrite existing diagnostic report: {OUTPUT_PATH}")
            } else {
                error.to_string()
            }
        })?;
    output
        .write_all(&bytes)
        .map_err(|error| error.to_string())?;
    output.sync_all().map_err(|error| error.to_string())?;
    println!("wrote {OUTPUT_PATH}");
    println!(
        "{}",
        serde_json::to_string_pretty(&report).map_err(|error| error.to_string())?
    );
    Ok(())
}
