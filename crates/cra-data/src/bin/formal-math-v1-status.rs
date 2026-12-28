#![forbid(unsafe_code)]

use std::error::Error;
use std::fs;
use std::path::Path;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;
const BASE: &str = "experiments/corpora/programmatic-math-v2/manifest.json";
const RESERVE: &str = "experiments/corpora/programmatic-math-reserve-v2/manifest.json";
const CORPUS: &str = "experiments/manifests/corpus_manifest.json";
const TOKENIZER: &str = "experiments/manifests/tokenizer_manifest.json";
const LEARNING: &str = "experiments/verification/corpus-learning-profile-v1.json";
const QUALITY: &str = "experiments/verification/programmatic-quality-v2.json";
const HARDWARE: &str = "experiments/formal-pretraining/cra-v1-three-arm/gate-status.json";
const DIR: &str = "experiments/data-specialist/cra-math-v1";
const BASE_STEPS: &str = "experiments/data-specialist/cra-math-v1/base-steps-v3.json";
const PUBLIC_CANDIDATES: [&str; 5] = [
    "development-manifest.json",
    "research-test-manifest.json",
    "exam-exclusion-index.json",
    "dataset-leakage-report.json",
    "generator-manifest.json",
];
const VERIFIER_LIMIT: u64 = 64 * 1024 * 1024;
const BUDGETS: [u64; 8] = [
    8_388_608,
    16_777_216,
    33_554_432,
    67_108_864,
    134_217_728,
    268_435_456,
    500_000_000,
    1_000_000_000,
];

fn read(root: &Path, rel: &str) -> Result<(Value, String)> {
    let path = root.join(rel);
    let bytes = fs::read(path)?;
    Ok((
        serde_json::from_slice(&bytes)?,
        format!("{:x}", Sha256::digest(bytes)),
    ))
}

fn read_pinned(root: &Path, rel: &str, expected: &str) -> Result<Value> {
    let (value, digest) = read(root, rel)?;
    if digest != expected {
        return Err(format!("historical input changed: {rel}").into());
    }
    Ok(value)
}

fn count(value: &Value, key: &str) -> Result<u64> {
    value[key]
        .as_u64()
        .ok_or_else(|| format!("missing integer: {key}").into())
}

fn main() -> Result<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let [mode, root] = args.as_slice() else {
        return Err("usage: formal-math-v1-status gate|budget <CRA-root>".into());
    };
    let report = match mode.to_str() {
        Some("gate") => gate(Path::new(root))?,
        Some("budget") => budget(Path::new(root))?,
        _ => return Err("unknown status mode".into()),
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn base(root: &Path) -> Result<Value> {
    read_pinned(
        root,
        BASE,
        "a56c44b6b8c4130e37c69d06c0deb13490b0550df9d0003cb06ce17144c941d9",
    )
}

fn gate(root: &Path) -> Result<Value> {
    let (authority, authority_sha) = read(root, CORPUS)?;
    let (tokenizer, tokenizer_sha) = read(root, TOKENIZER)?;
    if authority["experiment"] != "CRA-EXP-001" || tokenizer["experiment"] != "CRA-EXP-001" {
        return Err("unexpected experiment authority".into());
    }
    if authority["formal_training_ready"] != false
        || authority["formal_training_shards"] != json!([])
        || !authority["formal_tokenizer_release"].is_null()
        || !tokenizer["selected_tokenizer"].is_null()
    {
        return Err(
            "authority has changed; this blocked-state mapper cannot certify a release".into(),
        );
    }
    let verifier_error = match cra_data::formal_fit::check(root) {
        Err(error)
            if error.to_string()
                == "BLOCKED: no formal tokenizer release in the corpus manifest" =>
        {
            error.to_string()
        }
        Err(error) => return Err(error),
        Ok(_) => return Err("unexpected formal-fit receipt".into()),
    };
    let base = base(root)?;
    let reserve = read_pinned(
        root,
        RESERVE,
        "7393cf8b5e0cb13eecd4afd167d407e091589ef24cd1f0327e7ebc5001b35656",
    )?;
    let learning = read_pinned(
        root,
        LEARNING,
        "65d5e572c66b1177afafd8c91214743f8381fa159ed9e1f14ee2223cf5517e25",
    )?;
    let quality = read_pinned(
        root,
        QUALITY,
        "c9e8e8b623a24d336678bdb94936b87da605bfcf9ec2743cd893746728ca7686",
    )?;
    if quality
        .as_array()
        .is_none_or(|rows| rows.len() != 2 || rows.iter().any(|r| r["passed"] != true))
    {
        return Err("unexpected historical quality verdict".into());
    }
    let (hardware, hardware_sha) = read(root, HARDWARE)?;
    let steps_sha = "af0a1a7ec9843d607c7278ebac34c2662c6e49070be34453438c7bf108dec926";
    let steps = read_pinned(root, BASE_STEPS, steps_sha)?;
    let base_rows = count(&base["counts"], "train")?;
    if count(&steps, "checked_rows")? != base_rows || count(&steps, "failed_rows")? != 0 {
        return Err("base worked-step evidence is incomplete".into());
    }
    let base_bytes = count(&base["model_text_bytes"], "train")?;
    let validation_bytes = count(&base["model_text_bytes"], "validation")?;
    let public_candidates = PUBLIC_CANDIDATES
        .into_iter()
        .map(|name| {
            let path = format!("{DIR}/{name}");
            let (value, sha256) = read(root, &path)?;
            if value["formal"] != false {
                return Err(format!("unexpected non-candidate evidence: {name}").into());
            }
            Ok((name, json!({"path":path,"sha256":sha256,"formal":false})))
        })
        .collect::<Result<std::collections::BTreeMap<_, _>>>()?;
    Ok(json!({
        "gate_schema_version":1,"gate_status":"BLOCKED","experiment":"CRA-EXP-001",
        "corpus_admitted":false,"authorize_train_read":false,"admitted_example_count":0,"unique_corpus_token_count":null,
        "candidate_evidence":public_candidates,
        "train_manifest_hash":null,"development_manifest_hash":null,"research_test_manifest_hash":null,
        "blind_test_manifest_hash":null,"exclusion_index_hash":null,"tokenizer_hash":null,"actual_vocab_size":null,
        "candidate_vocab_size":8192,"special_token_ids":null,"context_length":1024,
        "packing_policy":{"status":"not_frozen","proposal":"common segment-local next-token loss; overlap one preceding token on continuation, no train target credited again; end-of-document and padding never predict across segments"},
        "supervised_token_counting_policy":{"status":"not_measured","unit":"causal nonpadding within-document target edges; publish corpus-token, supervised target, delivered input, padded-position counters separately"},
        "license_audit_status":"partial_not_approved","verification_status":"independent_rendered_steps_pass_for_v2_train_only",
        "leakage_audit_status":"partial_public_and_existing_candidate_checks_only",
        "blocking_reasons":[
            {"id":"missing_independent_holdouts","detail":"No accepted independently held final blind bank or frozen exam and per-cohort exclusion index is bound to the authoritative release."},
            {"id":"candidate_not_formally_adjudicated","detail":"The v2 train-only independent worked-step check passed; rights, reserve scope, policy-specific equivalence and release exclusion are not cleared."},
            {"id":"iid_family_compatibility","detail":"Verified formal-fit rejects any source group or family shared by different splits. Same-family IID is a candidate concept only and has not been released under this schema."},
            {"id":"current_single_artifact_cap","detail":"All 285000 base train document bodies already exceed the current bound before JSON metadata or validation."},
            {"id":"no_frozen_tokenizer","detail":"Formal fit is downstream of verified release. Actual vocabulary and token counts unknown."}
        ],
        "candidate_step_check":{"path":BASE_STEPS,"sha256":steps_sha,"checked_base_train_rows":base_rows,"failed_rows":0,"formal_admission":false},
        "authorities":{"corpus_sha256":authority_sha,"tokenizer_sha256":tokenizer_sha,"existing_formal_fit_error":verifier_error,"training_specialist_gate_sha256":hardware_sha,"formal_optimizer_steps_from_separate_specialist_snapshot":hardware["formal_optimizer_steps"]},
        "candidates":{"base_train_rows":base_rows,"base_validation_rows":count(&base["counts"],"validation")?,"reserve_train_rows":count(&reserve["counts"],"train")?,
          "pooled_profile_rows":learning["corpus_train_rows"],"base_fit_train_raw_text_bytes_lower_bound":base_bytes,
          "base_fit_train_plus_validation_raw_text_bytes_lower_bound":base_bytes + validation_bytes,"current_max_single_artifact_bytes":VERIFIER_LIMIT,
          "whole_base_fails_size_lower_bound":base_bytes > VERIFIER_LIMIT,"candidates_are_not_formal_shards":true},
        "artifact_paths":{"corpus_authority":CORPUS,"tokenizer_authority":TOKENIZER,"base_candidate":BASE,"reserve_candidate":RESERVE,"previous_quality":QUALITY,"previous_profile":LEARNING,
          "formal_verifier_negative_controls":"experiments/data-specialist/cra-math-v1/gate-tests.log","hardware_gate_snapshot":HARDWARE,
          "data_interface":"experiments/data-specialist/cra-math-v1/training-data-interface.md","token_budget":"experiments/data-specialist/cra-math-v1/token-budget-report.json"}
    }))
}

fn budget(root: &Path) -> Result<Value> {
    let base = base(root)?;
    let estimate = count(&base["token_estimate"], "tokens_mid")?;
    if estimate == 0 {
        return Err("zero sizing estimate".into());
    }
    Ok(json!({
        "state":"BLOCKED_NO_FROZEN_TOKENIZER","actual_vocab_size":null,"unique_examples_admitted":0,
        "unique_mathematical_structures_admitted":null,"unique_corpus_tokens":null,"nonpadding_tokens":null,
        "supervised_prediction_tokens":null,"packing_efficiency":null,"estimated_optimizer_steps_under_real_packing":null,
        "budget_268435456_unchanged":true,
        "effective_epochs_formula":"budget consumption on same token-count convention / independent corpus tokens; not a count of whole traversals",
        "illustration_denominator":{"source":BASE,"count":estimate,"type":"estimated decoded training UTF-8 bytes / 3.5; not a tokenizer measurement; excludes reserve"},
        "targets": BUDGETS.map(|target|json!({"requested_consumed_tokens":target,"effective_epochs_measured":null,
                "illustrative_repeat_ratio_if_estimate_were_denominator":target as f64 / estimate as f64,
                "estimated_optimizer_steps":null,"actual_consumed_tokens":null,"actual_family_exposures":null})),
        "alternatives":[
            {"id":"A","method":"approved capped repeats with exact epochs/exposures","tradeoff":"No new structure; memorization and resampling interactions complicate generalization. Similar compute to same consumed-token budget; preregister per-family caps."},
            {"id":"B","method":"approved new structures and independently verified source text","tradeoff":"Expands coverage and reduces repeat pressure; slower acquisition and possible mixture confounds. Freeze source mixture and audit again."},
            {"id":"C","method":"smaller predeclared common pilot endpoint","tradeoff":"Less compute and lower immediate repetition, noisier sample-efficiency inference and no 268M evidence. Keep 268M unchanged as formal target; separate approval."}
        ]
    }))
}

#[cfg(test)]
#[path = "formal-math-v1-status/tests.rs"]
mod tests;
