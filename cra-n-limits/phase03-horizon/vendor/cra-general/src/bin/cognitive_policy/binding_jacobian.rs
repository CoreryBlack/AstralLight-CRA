//! Read-only paired candidate-margin Jacobian audit.
//!
//! This recomputes raw gradients of z = logit(c1) - logit(c0) for the same
//! transcript pair at cold, step48 and step64. The counterfactual corners use
//! actual same-owner receipt values and frozen nominal-cost model inputs.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use cra_general::cognitive_probe::ProbeFeedback;
use cra_general::conditional_env::ConditionalWorld;
use cra_general::lm::{GeneralCraLm, TokenBatch};
use cra_general::policy_gradient::{masked_probabilities, policy_fingerprint};
use cra_general::tensor::Tensor;
use cra_general::train::Trainer;
use serde_json::{Value, json};

use super::*;

const COLD_RELATIVE: &str = "../../docs/evidence/cognitive_learning_diagnostics_2026-12-06/run3/cold-width32/positive-control-width-32/resumed-start.cra";
const SOURCE_INITIAL_RELATIVE: &str = "../../docs/evidence/cognitive_learning_diagnostics_2026-12-06/run2/positive-control-width-32/initial.cra";
const STEP48_RELATIVE: &str = "../../docs/evidence/cognitive_learning_diagnostics_2026-12-06/run3/resume-width32/positive-control-width-32/after-bounded-ce.cra";
const STEP64_RELATIVE: &str = "../../docs/evidence/paired_binding_diagnostic_2026-12-06/pair-fit-step48-v2/checkpoint-step-0064.cra";
const STEP48_FINGERPRINT: &str = "12e37a9418f47f26";
const STEP64_FINGERPRINT: &str = "345e4afb561305a7";
const COLD_FINGERPRINT: &str = "58973496d28ddb14";

struct AuditedInput {
    name: &'static str,
    world: ConditionalWorld,
    kind: &'static str,
    case: BindingCase,
    scoring_label_is_natural: bool,
}

struct MarginProbe {
    z: f64,
    p_c0: f64,
    p_c1: f64,
    j: BTreeMap<String, Vec<f64>>,
    ce_identity: Option<Value>,
}

fn output_dir() -> Result<PathBuf, String> {
    let mut args = std::env::args().skip(1);
    let mut output = None;
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--binding-jacobian" => {}
            "--binding-jacobian-output" => {
                output = Some(PathBuf::from(
                    args.next()
                        .ok_or("--binding-jacobian-output requires a path")?,
                ));
            }
            other => return Err(format!("unknown binding Jacobian argument {other}")),
        }
    }
    Ok(output.unwrap_or_else(|| {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/evidence/paired_binding_diagnostic_2026-12-06/binding-jacobian-v1")
    }))
}

fn absolute_checkpoint(relative: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(relative)
}

fn load_model(
    label: &str,
    relative: &str,
    expected_step: u64,
    expected_fingerprint: Option<&str>,
    config: Config,
) -> Result<(Trainer, Value), String> {
    let path = absolute_checkpoint(relative);
    let trainer = Trainer::load_checkpoint(&path)
        .map_err(|error| format!("cannot load {label} checkpoint {}: {error}", path.display()))?;
    if trainer.step_count() != expected_step || !checkpoint_config_matches(trainer.model(), config)
    {
        return Err(format!(
            "{label} checkpoint step/config mismatch: path={}, step={}, model={:?}",
            path.display(),
            trainer.step_count(),
            trainer.model().config()
        ));
    }
    if let Some(expected) = expected_fingerprint {
        let actual = format!("{:016x}", policy_fingerprint(trainer.model()));
        if actual != expected {
            return Err(format!(
                "{label} fingerprint mismatch: expected={expected}, actual={actual}"
            ));
        }
    }
    let meta = json!({
        "label":label,
        "path":path,
        "optimizer_step":expected_step,
        "fingerprint":format!("{:016x}",policy_fingerprint(trainer.model())),
        "model_config":format!("{:?}",trainer.model().config()),
    });
    Ok((trainer, meta))
}

fn source_receipt(prefix: &PrefixFixture, owner: &str) -> Result<ProbeFeedback, String> {
    prefix
        .episode
        .observe()
        .probe_feedback
        .iter()
        .find(|receipt| receipt.candidate_id == owner)
        .cloned()
        .ok_or_else(|| format!("source episode has no real receipt for {owner}"))
}

fn make_inputs(config: Config) -> Result<Vec<AuditedInput>, String> {
    // Natural-cost contexts are reconstructed through the same real action
    // and receipt path as the paired-fit task.
    let mut inputs = Vec::new();
    for world in [ConditionalWorld::Forward, ConditionalWorld::Reversed] {
        let prefix = build_prefix(world, true, config)?;
        let case = make_case(prefix, world, "natural_measured_interaction_cost")?;
        inputs.push(AuditedInput {
            name: match world {
                ConditionalWorld::Forward => "natural_forward_83_80",
                ConditionalWorld::Reversed => "natural_reversed_80_83",
            },
            world,
            kind: "natural_measured_interaction_cost",
            case,
            scoring_label_is_natural: true,
        });
    }

    // The four controlled receipt corners share the frozen nominal fee view.
    // The two mixed inputs are counterfactual and intentionally have no
    // correctness label; only their raw output-margin Jacobians are reported.
    let forward = build_frozen_cost_prefix(ConditionalWorld::Forward, config)?;
    let reversed = build_frozen_cost_prefix(ConditionalWorld::Reversed, config)?;
    let reverse_c0 = source_receipt(&reversed, "c0")?;
    let reverse_c1 = source_receipt(&reversed, "c1")?;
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
    let corners = [
        (
            "frozen_corner_83_80",
            ConditionalWorld::Forward,
            forward,
            true,
        ),
        (
            "frozen_corner_80_83",
            ConditionalWorld::Reversed,
            reversed,
            true,
        ),
        (
            "frozen_corner_80_80_change_c0_only",
            ConditionalWorld::Forward,
            c0_only,
            false,
        ),
        (
            "frozen_corner_83_83_change_c1_only",
            ConditionalWorld::Forward,
            c1_only,
            false,
        ),
    ];
    for (name, world, prefix, natural_label) in corners {
        let case = make_case(prefix, world, "frozen_nominal_interaction_cost")?;
        inputs.push(AuditedInput {
            name,
            world,
            kind: "frozen_nominal_interaction_cost",
            case,
            scoring_label_is_natural: natural_label,
        });
    }
    Ok(inputs)
}

fn raw_margin_gradient(
    model: &GeneralCraLm,
    case: &BindingCase,
    include_ce_identity: bool,
) -> Result<MarginProbe, String> {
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
    let row_position = case.target.token_position - 1;
    let logits = forward.logits().data().to_vec();
    let row_start = row_position * vocab;
    let row = logits
        .get(row_start..row_start + vocab)
        .ok_or("candidate margin logit row missing")?;
    let p = masked_probabilities(row, &case.target.allowed_token_ids, 1.0)
        .map_err(|error| error.to_string())?;
    let prob = |token: i64| -> Result<f64, String> {
        let index = case
            .target
            .allowed_token_ids
            .iter()
            .position(|id| *id == token)
            .ok_or_else(|| format!("token {token} missing from candidate support"))?;
        Ok(p[index])
    };
    let p0 = prob(28)?;
    let p1 = prob(29)?;
    let z = row[29] - row[28];
    let mut margin_cotangent = vec![0.0; logits.len()];
    margin_cotangent[row_start + 28] = -1.0;
    margin_cotangent[row_start + 29] = 1.0;
    let cotangent = Tensor::from_vec(forward.logits().shape().to_vec(), margin_cotangent)
        .map_err(|error| error.to_string())?;
    let margin_params = forward
        .backward(&cotangent)
        .map_err(|error| error.to_string())?
        .params()
        .clone();

    let ce_identity = if include_ce_identity {
        let episode_weight = 0.5;
        let target_is_c1 = f64::from(case.target.target_token_id == 29);
        let coefficient = episode_weight * (p1 - target_is_c1);
        let mut ce_cotangent = vec![0.0; logits.len()];
        ce_cotangent[row_start + 28] =
            episode_weight * (p0 - f64::from(case.target.target_token_id == 28));
        ce_cotangent[row_start + 29] =
            episode_weight * (p1 - f64::from(case.target.target_token_id == 29));
        let ce_cotangent = Tensor::from_vec(vec![1, case.token_ids.len(), vocab], ce_cotangent)
            .map_err(|error| error.to_string())?;
        let ce_forward = model
            .forward_low_memory_with_candidate_memory(
                &batch,
                std::slice::from_ref(&case.candidate_memory),
                None,
            )
            .map_err(|error| error.to_string())?;
        let ce_params = ce_forward
            .backward(&ce_cotangent)
            .map_err(|error| error.to_string())?
            .params()
            .clone();
        let mut max_abs = 0.0f64;
        let mut squared_error = 0.0;
        let mut squared_ce = 0.0;
        let mut element_count = 0usize;
        for (name, raw) in &margin_params {
            let ce = ce_params
                .get(name)
                .ok_or_else(|| format!("CE gradient missing parameter {name}"))?;
            for (raw, ce) in raw.iter().zip(ce) {
                let expected = coefficient * raw;
                let error = (ce - expected).abs();
                max_abs = max_abs.max(error);
                squared_error += error * error;
                squared_ce += ce * ce;
                element_count += 1;
            }
        }
        Some(json!({
            "natural_label_used_only_for_algebraic_identity":true,
            "episode_weight":episode_weight,
            "d_ce_dz_coefficient":coefficient,
            "max_absolute_element_error_between_ce_gradient_and_coefficient_times_j":max_abs,
            "relative_l2_error":squared_error.sqrt()/squared_ce.sqrt().max(f64::MIN_POSITIVE),
            "parameter_element_count":element_count,
            "gradient_clipping_or_optimizer_scaling_included":false,
        }))
    } else {
        None
    };

    Ok(MarginProbe {
        z,
        p_c0: p0,
        p_c1: p1,
        j: margin_params,
        ce_identity,
    })
}

fn group_for_parameter(name: &str) -> &'static str {
    if name.starts_with("token_embedding.") {
        "token_embedding_shared_all_tokens"
    } else if name.starts_with("position_embedding.") {
        "position_embedding_shared_all_positions"
    } else if name.starts_with("lm_head.") {
        "lm_head_shared_token_output"
    } else if name.contains("write_gate") {
        "core.write_gate_shared"
    } else if name.contains("write_delta") || name.contains("state_payload") {
        "core.write_payload_shared"
    } else if name.contains("read_gate") || name.contains("read_payload") {
        "core.read_path_shared"
    } else if name.contains("output.weight") {
        "core.output_shared"
    } else if name.contains("pair_") {
        "core.pair_read_score_shared"
    } else if name.starts_with("core.") {
        "core.other_shared"
    } else {
        "other_shared"
    }
}

fn norm(values: &[f64]) -> f64 {
    values.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(x, y)| x * y).sum()
}

fn combine_group_vectors(params: &BTreeMap<String, Vec<f64>>) -> BTreeMap<String, Vec<f64>> {
    let mut groups = BTreeMap::<String, Vec<f64>>::new();
    for (parameter, values) in params {
        groups
            .entry(group_for_parameter(parameter).into())
            .or_default()
            .extend(values.iter().copied());
    }
    groups
}

fn pair_report(
    first_label: &str,
    first: &MarginProbe,
    second_label: &str,
    second: &MarginProbe,
) -> Result<Value, String> {
    let names: Vec<_> = first.j.keys().cloned().collect();
    if names != second.j.keys().cloned().collect::<Vec<_>>() {
        return Err("J+ and J- parameter sets differ".into());
    }
    let mut diff_params = BTreeMap::<String, Vec<f64>>::new();
    let mut mean_params = BTreeMap::<String, Vec<f64>>::new();
    let mut parameter_rows = Vec::new();
    for name in &names {
        let plus = &first.j[name];
        let minus = &second.j[name];
        let diff: Vec<f64> = plus.iter().zip(minus).map(|(p, m)| p - m).collect();
        let mean: Vec<f64> = plus.iter().zip(minus).map(|(p, m)| 0.5 * (p + m)).collect();
        let cosine = dot(plus, minus) / (norm(plus) * norm(minus)).max(f64::MIN_POSITIVE);
        let dnorm = norm(&diff);
        let mnorm = norm(&mean);
        parameter_rows.push(json!({
            "parameter":name,
            "group":group_for_parameter(name),
            "element_count":plus.len(),
            "j_plus_l2":norm(plus),
            "j_minus_l2":norm(minus),
            "j_cosine":cosine,
            "j_plus_minus_j_minus_l2":dnorm,
            "j_difference_over_common_mean":dnorm/mnorm.max(f64::MIN_POSITIVE),
        }));
        diff_params.insert(name.clone(), diff);
        mean_params.insert(name.clone(), mean);
    }
    let plus_groups = combine_group_vectors(&first.j);
    let minus_groups = combine_group_vectors(&second.j);
    let diff_groups = combine_group_vectors(&diff_params);
    let mean_groups = combine_group_vectors(&mean_params);
    let mut group_rows = Vec::new();
    for (group, plus) in &plus_groups {
        let minus = &minus_groups[group];
        let diff = &diff_groups[group];
        let mean = &mean_groups[group];
        group_rows.push(json!({
            "group":group,
            "parameter_count":parameter_rows.iter().filter(|r|r["group"]==*group).count(),
            "j_plus_l2":norm(plus),
            "j_minus_l2":norm(minus),
            "j_cosine":dot(plus,minus)/(norm(plus)*norm(minus)).max(f64::MIN_POSITIVE),
            "j_plus_minus_j_minus_l2":norm(diff),
            "j_difference_over_common_mean":norm(diff)/norm(mean).max(f64::MIN_POSITIVE),
        }));
    }
    let plus_flat: Vec<f64> = first.j.values().flatten().copied().collect();
    let minus_flat: Vec<f64> = second.j.values().flatten().copied().collect();
    let diff_flat: Vec<f64> = plus_flat
        .iter()
        .zip(&minus_flat)
        .map(|(p, m)| p - m)
        .collect();
    let mean_flat: Vec<f64> = plus_flat
        .iter()
        .zip(&minus_flat)
        .map(|(p, m)| 0.5 * (p + m))
        .collect();
    Ok(json!({
        "first_world_label":first_label,
        "second_world_label":second_label,
        "z_first":first.z,
        "z_second":second.z,
        "probabilities_first":{"c0":first.p_c0,"c1":first.p_c1},
        "probabilities_second":{"c0":second.p_c0,"c1":second.p_c1},
        "total":{"parameter_element_count":plus_flat.len(),"j_plus_l2":norm(&plus_flat),"j_minus_l2":norm(&minus_flat),"j_cosine":dot(&plus_flat,&minus_flat)/(norm(&plus_flat)*norm(&minus_flat)).max(f64::MIN_POSITIVE),"j_plus_minus_j_minus_l2":norm(&diff_flat),"j_common_mean_l2":norm(&mean_flat),"j_difference_over_common_mean":norm(&diff_flat)/norm(&mean_flat).max(f64::MIN_POSITIVE)},
        "parameter_groups":group_rows,
        "per_parameter":parameter_rows,
    }))
}

fn write_report(path: &PathBuf, report: &Value) -> Result<(), String> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|error| format!("refusing to overwrite {}: {error}", path.display()))?;
    file.write_all(&serde_json::to_vec_pretty(report).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    file.sync_all().map_err(|e| e.to_string())
}

pub(super) fn run() -> Result<(), String> {
    let started = Instant::now();
    let output = output_dir()?;
    if output.exists() {
        return Err(format!(
            "Jacobian output already exists: {}",
            output.display()
        ));
    }
    fs::create_dir_all(&output).map_err(|e| e.to_string())?;
    let config = diagnostic_config();
    let inputs = make_inputs(config)?;
    let checkpoints = [
        ("cold_step0", COLD_RELATIVE, 0, Some(COLD_FINGERPRINT)),
        ("step48", STEP48_RELATIVE, 48, Some(STEP48_FINGERPRINT)),
        (
            "paired_fit_step64",
            STEP64_RELATIVE,
            64,
            Some(STEP64_FINGERPRINT),
        ),
    ];
    let mut checkpoint_meta = Vec::new();
    let mut checkpoint_reports = Vec::new();
    for (label, relative, step, fingerprint) in checkpoints {
        let (trainer, meta) = load_model(label, relative, step, fingerprint, config)?;
        checkpoint_meta.push(meta.clone());
        let mut input_rows = Vec::new();
        let mut probes = BTreeMap::<&'static str, MarginProbe>::new();
        for input in &inputs {
            let natural_label = input.scoring_label_is_natural;
            let probe = raw_margin_gradient(trainer.model(), &input.case, natural_label)?;
            let input_row = json!({
                "input":input.name,
                "condition_out_of_band":input.world,
                "cost_view":input.kind,
                "synthetic_counterfactual":!natural_label && input.kind=="frozen_nominal_interaction_cost",
                "token_ids":input.case.token_ids,
                "receipt_work_tokens":{"c0":input.case.c0_work_token,"c1":input.case.c1_work_token},
                "actual_environment_cost":input.case.actual_interaction_cost,
                "model_visible_cost":input.case.model_interaction_cost,
                "z_c1_minus_c0":probe.z,
                "masked_candidate_probabilities":{"c0":probe.p_c0,"c1":probe.p_c1},
                "raw_parameter_jacobian_l2":probe.j.values().flatten().map(|x|x*x).sum::<f64>().sqrt(),
                "raw_jacobian_by_parameter":&probe.j,
                "ce_gradient_identity":probe.ce_identity,
                "correctness_label_is_natural":natural_label,
                "no_training":true,
            });
            input_rows.push(input_row);
            probes.insert(input.name, probe);
        }
        let natural_pair = pair_report(
            "forward_c1_gold",
            &probes["natural_forward_83_80"],
            "reversed_c0_gold",
            &probes["natural_reversed_80_83"],
        )?;
        let frozen_pair = pair_report(
            "forward_83_80",
            &probes["frozen_corner_83_80"],
            "reversed_80_83",
            &probes["frozen_corner_80_83"],
        )?;
        let frozen_c0_change = pair_report(
            "frozen_forward_83_80",
            &probes["frozen_corner_83_80"],
            "frozen_only_c0_changed_80_80",
            &probes["frozen_corner_80_80_change_c0_only"],
        )?;
        let frozen_c1_change = pair_report(
            "frozen_forward_83_80",
            &probes["frozen_corner_83_80"],
            "frozen_only_c1_changed_83_83",
            &probes["frozen_corner_83_83_change_c1_only"],
        )?;
        checkpoint_reports.push(json!({
            "checkpoint":meta,
            "inputs":input_rows,
            "natural_world_jacobian_pair":natural_pair,
            "frozen_world_jacobian_pair":frozen_pair,
            "frozen_c0_receipt_intervention_jacobian_pair":frozen_c0_change,
            "frozen_c1_receipt_intervention_jacobian_pair":frozen_c1_change,
            "interpretation_limit":"Parameter groups are shared across sequence positions and CRA paths. Their Jacobians localize parameter response, not unique causal responsibility to the named operation.",
        }));
    }
    let source_initial_path = absolute_checkpoint(SOURCE_INITIAL_RELATIVE);
    let cold_fingerprint = checkpoint_meta[0]["fingerprint"].clone();
    let source_trainer = Trainer::load_checkpoint(&source_initial_path)
        .map_err(|error| format!("cannot load source cold initializer: {error}"))?;
    let source_initial_fingerprint = format!("{:016x}", policy_fingerprint(source_trainer.model()));
    let cold_matches_initial = source_initial_fingerprint == COLD_FINGERPRINT
        && cold_fingerprint.as_str() == Some(COLD_FINGERPRINT);
    let report = json!({
        "schema":"cra-paired-candidate-margin-jacobian-v1",
        "status":"completed",
        "scope":"read-only direct elementwise Jacobian audit for z=logit(c1)-logit(c0), at cold/step48/step64 and natural/frozen-cost inputs",
        "objective":"J_plus=grad_theta[z_+], J_minus=grad_theta[z_-], with J_plus_minus_J_minus formed elementwise before norms and cosines",
        "checkpoints":{"models":checkpoint_reports,"cold_initialization_identity":{"source_initial_checkpoint":source_initial_path,"source_initial_fingerprint":source_initial_fingerprint,"cold_fingerprint":cold_fingerprint,"same_initial_weights_bitwise":cold_matches_initial,"step48_derivation":"same run2 seed-matched initialization, followed by 32 positive-control CE updates and 16 bounded-resume updates; see run2/run3 training-action diagnostics"}},
        "input_construction":{"all_inputs":inputs.iter().map(|input|json!({"name":input.name,"world_out_of_band":input.world,"cost_view":input.kind,"receipt_work_tokens":{"c0":input.case.c0_work_token,"c1":input.case.c1_work_token},"model_visible_cost":input.case.model_interaction_cost,"actual_environment_cost":input.case.actual_interaction_cost,"synthetic_counterfactual":!input.scoring_label_is_natural})).collect::<Vec<_>>(),"synthetic_corners":"The 80/80 and 83/83 rows replace only one same-owner receipt's objective/work/residual tokens with a real receipt from the opposite world, retain real Forward Episode ledger values, and are not task scores.","natural_cost_pair":"Real cumulative measured interaction cost is preserved in both transcript and Episode.","frozen_cost_pair":"Only model-visible cumulative interaction-cost fields are recomputed from nominal action/probe fees; measured Episode ledger remains intact."},
        "ce_gradient_identity":"For the true forward c1 and reversed c0 labels only, the report recomputes the raw CE gradient and checks elementwise g = 0.5*(p1-y1)*J. These are unclipped pre-optimizer gradients; no regularizer or Adam state is included.",
        "parameter_group_semantics":{"core.write_gate_shared":"shared write-gate weights","core.write_payload_shared":"shared write payload/state weights","core.read_path_shared":"shared read-gate/payload weights","core.pair_read_score_shared":"shared pair/query/scoring weights","core.output_shared":"shared CRA core output projection","lm_head_shared_token_output":"shared vocabulary projection","token_embedding_shared_all_tokens":"embedding rows are shared by repeated token identities; this is not receipt-position-only attribution","core.other_shared":"shared address/content/pool/query/init/slot parameters","limitation":"Every parameter is reused over many token positions and operations. A group response cannot be assigned uniquely to receipt encoding, candidate write, candidate read or ordinary token prediction without path intervention. In particular, core.output, write/read, pair and embedding weights affect multiple paths."},
        "timing":{"total_seconds":started.elapsed().as_secs_f64()},
        "limitations":["One fixed synthetic candidate pair.","Frozen-cost and mixed-corner cases are controlled diagnostics, not natural trajectories.","Jacobian similarity is a local first-order fact at the listed checkpoint and input.","No training or architecture update was performed by this command."],
    });
    let path = output.join("binding-jacobian.json");
    write_report(&path, &report)?;
    println!("candidate margin Jacobian audit: {}", path.display());
    Ok(())
}
