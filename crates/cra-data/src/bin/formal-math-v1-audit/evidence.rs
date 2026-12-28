use std::fs;
use std::path::Path;

use serde_json::Value;
use sha2::{Digest, Sha256};

use super::{AuditResult, bundle::BundleScan};

const PROFILE_PATH: &str = "experiments/verification/corpus-learning-profile-v1.json";
const QUALITY_PATH: &str = "experiments/verification/programmatic-quality-v2.json";
const PROFILE_SHA256: &str = "65d5e572c66b1177afafd8c91214743f8381fa159ed9e1f14ee2223cf5517e25";
const QUALITY_SHA256: &str = "c9e8e8b623a24d336678bdb94936b87da605bfcf9ec2743cd893746728ca7686";
const MAIN_STEPS_PATH: &str = "experiments/data-specialist/cra-math-v1/base-steps-v3.json";
const MAIN_STEPS_SHA256: &str = "af0a1a7ec9843d607c7278ebac34c2662c6e49070be34453438c7bf108dec926";

#[derive(Clone)]
pub(super) struct BundlePin {
    pub name: &'static str,
    pub relative_path: &'static str,
    pub manifest_sha256: &'static str,
    pub profile_bundle: Value,
    pub quality_record: Value,
}

pub(super) struct Evidence {
    pub profile: Value,
    pub quality: Value,
    pub profile_sha256: String,
    pub quality_sha256: String,
    pub main_steps: Value,
    pub main_steps_sha256: String,
    pub base: BundlePin,
    pub reserve: BundlePin,
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn read_pinned(root: &Path, relative: &str, expected: &str) -> AuditResult<(Value, String)> {
    let bytes = fs::read(root.join(relative))?;
    let actual = digest(&bytes);
    if actual != expected {
        return Err(format!("pinned evidence changed: {relative}: {actual}").into());
    }
    Ok((serde_json::from_slice(&bytes)?, actual))
}

fn bundle<'a>(profile: &'a Value, name: &str) -> AuditResult<&'a Value> {
    profile["input_bundles"]
        .as_array()
        .and_then(|rows| rows.iter().find(|row| row["name"] == name))
        .ok_or_else(|| format!("missing pinned profile bundle {name}").into())
}

fn quality_record<'a>(quality: &'a Value, relative_path: &str) -> AuditResult<&'a Value> {
    quality
        .as_array()
        .and_then(|rows| {
            rows.iter().find(|row| {
                row["bundle"].as_str()
                    == Some(format!("experiments/corpora/{relative_path}").as_str())
            })
        })
        .ok_or_else(|| format!("missing pinned quality record for {relative_path}").into())
}

fn number(value: &Value, path: &[&str]) -> AuditResult<u64> {
    let mut current = value;
    for key in path {
        current = &current[*key];
    }
    current
        .as_u64()
        .ok_or_else(|| format!("missing numeric evidence at {}", path.join(".")).into())
}

fn verify_quality_record(
    row: &Value,
    expected_train: u64,
    expected_validation: u64,
) -> AuditResult<()> {
    if row["passed"] != true
        || number(row, &["train_rows"])? != expected_train
        || number(row, &["validation_rows"])? != expected_validation
        || number(row, &["rows_replayed"])? != expected_train + expected_validation
        || number(row, &["answers_recomputed"])? != expected_train + expected_validation
        || number(row, &["answer_mismatches"])? != 0
        || number(row, &["malformed_text"])? != 0
        || number(row, &["misleading_text"])? != 0
    {
        return Err("pinned historical quality evidence has unexpected counts or verdict".into());
    }
    Ok(())
}

pub(super) fn load(root: &Path) -> AuditResult<Evidence> {
    let (profile, profile_sha256) = read_pinned(root, PROFILE_PATH, PROFILE_SHA256)?;
    let (quality, quality_sha256) = read_pinned(root, QUALITY_PATH, QUALITY_SHA256)?;
    let (main_steps, main_steps_sha256) = read_pinned(root, MAIN_STEPS_PATH, MAIN_STEPS_SHA256)?;
    if profile["schema"] != "corpus-learning-profile-v1"
        || profile["status"] != "profile_complete_not_training_admission"
        || profile["corpus_train_rows"] != 1_381_000
        || profile["corpus_validation_rows"] != 10_500
        || quality.as_array().is_none_or(|rows| rows.len() != 2)
    {
        return Err("pinned profile or quality report scope changed".into());
    }

    let base_name = "programmatic-math-v2";
    let reserve_name = "programmatic-math-reserve-v2";
    let base_profile = bundle(&profile, base_name)?.clone();
    let reserve_profile = bundle(&profile, reserve_name)?.clone();
    let base_quality = quality_record(&quality, base_name)?.clone();
    let reserve_quality = quality_record(&quality, reserve_name)?.clone();
    let base = BundlePin {
        name: base_name,
        relative_path: "experiments/corpora/programmatic-math-v2",
        manifest_sha256: "a56c44b6b8c4130e37c69d06c0deb13490b0550df9d0003cb06ce17144c941d9",
        profile_bundle: base_profile,
        quality_record: base_quality,
    };
    let reserve = BundlePin {
        name: reserve_name,
        relative_path: "experiments/corpora/programmatic-math-reserve-v2",
        manifest_sha256: "7393cf8b5e0cb13eecd4afd167d407e091589ef24cd1f0327e7ebc5001b35656",
        profile_bundle: reserve_profile,
        quality_record: reserve_quality,
    };

    if base.profile_bundle["manifest_sha256"] != base.manifest_sha256
        || reserve.profile_bundle["manifest_sha256"] != reserve.manifest_sha256
        || base.quality_record["manifest_sha256"] != base.manifest_sha256
        || reserve.quality_record["manifest_sha256"] != reserve.manifest_sha256
    {
        return Err("profile, quality, and expected manifest hashes disagree".into());
    }
    verify_quality_record(&base.quality_record, 285_000, 10_500)?;
    verify_quality_record(&reserve.quality_record, 1_096_000, 0)?;
    let base_artifacts = &base.profile_bundle["files_verified"];
    if main_steps["schema"] != "cra-base-v2-independent-rendered-algebra-step-audit-v1"
        || main_steps["state"] != "passed_scoped_only"
        || main_steps["bundle"] != base.relative_path
        || main_steps["manifest_sha256"] != base.manifest_sha256
        || main_steps["index_sha256"] != base_artifacts["index.jsonl"]["sha256"]
        || main_steps["train_text_sha256"] != base_artifacts["train.text.jsonl"]["sha256"]
        || number(&main_steps, &["aligned_train_rows"])? != 285_000
        || number(&main_steps, &["checked_rows"])? != 285_000
        || number(&main_steps, &["failed_rows"])? != 0
        || number(&main_steps, &["not_step_checked_rows"])? != 0
        || main_steps["formal_admission"] != false
    {
        return Err("supplemental main step evidence does not match pinned v2 inputs".into());
    }

    Ok(Evidence {
        profile,
        quality,
        profile_sha256,
        quality_sha256,
        main_steps,
        main_steps_sha256,
        base,
        reserve,
    })
}

pub(super) fn validate_scans(
    evidence: &Evidence,
    base: &BundleScan,
    reserve: &BundleScan,
) -> AuditResult<()> {
    if base.train_rows != 285_000
        || base.validation_rows != 10_500
        || reserve.train_rows != 1_096_000
        || reserve.validation_rows != 0
    {
        return Err("streamed corpus row counts disagree with pinned evidence".into());
    }

    let base_repair_zero = number(
        &evidence.profile,
        &[
            "profiles",
            "base_train",
            "per_template",
            "repair-linear-proposal",
            "answer_conditions",
            "proposal_sign",
            "zero/no",
        ],
    )?;
    let reserve_repair_zero = number(
        &evidence.profile,
        &[
            "profiles",
            "reserve_train",
            "per_template",
            "repair-linear-proposal",
            "answer_conditions",
            "proposal_sign",
            "zero/no",
        ],
    )?;
    let base_repair_scanned = base
        .shortcut_counts
        .get("repair_zero_proposal_all_no")
        .copied()
        .unwrap_or(0);
    let reserve_repair_scanned = reserve
        .shortcut_counts
        .get("repair_zero_proposal_all_no")
        .copied()
        .unwrap_or(0);
    if base_repair_zero != 107
        || reserve_repair_zero != 488
        || base_repair_scanned != base_repair_zero
        || reserve_repair_scanned != reserve_repair_zero
    {
        return Err("indexed zero-proposal rows disagree with pinned profile counts".into());
    }

    let pooled_series_degenerate = base.series_degenerate_rows + reserve.series_degenerate_rows;
    let expected_series_degenerate = number(
        &evidence.profile,
        &[
            "identifiability",
            "conditions",
            "series_remainder_both_modular_coefficients_nonzero",
            "fails",
        ],
    )?;
    if pooled_series_degenerate != expected_series_degenerate || expected_series_degenerate != 5_020
    {
        return Err("indexed series coefficient degeneracies disagree with pinned profile".into());
    }

    let reserve_signature_count = number(
        &evidence.profile,
        &[
            "profiles",
            "reserve_train",
            "per_template",
            "gcd-lcm",
            "reviewed_task_signatures",
            "gcd-lcm/euclid-13",
        ],
    )?;
    let base_has_signature = evidence.profile["profiles"]["base_train"]["per_template"]["gcd-lcm"]
        ["reviewed_task_signatures"]["gcd-lcm/euclid-13"]
        .as_u64()
        .unwrap_or(0);
    if reserve_signature_count != 3
        || base_has_signature != 0
        || reserve.rare_candidates.len() as u64 != reserve_signature_count
        || reserve
            .rare_candidates
            .iter()
            .any(|candidate| candidate["independent_verification"]["status"] != "PASS")
    {
        return Err("reserve-only Euclidean signature selection or verification failed".into());
    }
    if base.gcd_chain_counts.get(&13).copied().unwrap_or(0) != 0 {
        return Err(
            "main candidate unexpectedly contains the reserve-only Euclidean signature".into(),
        );
    }
    Ok(())
}
