use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::evidence::BundlePin;
use super::{AuditResult, shortcut, verify};

#[derive(Default)]
pub(super) struct BundleScan {
    pub name: String,
    pub manifest_sha256: String,
    pub train_rows: u64,
    pub validation_rows: u64,
    pub family_counts: BTreeMap<String, u64>,
    pub validation_family_counts: BTreeMap<String, u64>,
    pub file_integrity: BTreeMap<String, Value>,
    pub gcd_chain_counts: BTreeMap<usize, u64>,
    pub rare_candidates: Vec<Value>,
    pub shortcut_records: Vec<shortcut::ShortcutRecord>,
    pub shortcut_counts: BTreeMap<String, u64>,
    pub series_degenerate_rows: u64,
}

#[derive(Deserialize)]
pub(super) struct IndexRow {
    pub id: String,
    pub split: String,
    pub family: String,
    pub canonical_key: String,
    pub bytes: usize,
    pub text_sha256: String,
}

#[derive(Deserialize)]
struct TextRecord {
    text: String,
}

#[derive(Clone)]
struct FamilyPin {
    split: String,
    count: u64,
}

fn digest(hasher: Sha256) -> String {
    format!("{:x}", hasher.finalize())
}

fn expected_artifact(bundle: &BundlePin, name: &str) -> AuditResult<(u64, String)> {
    let artifact = &bundle.profile_bundle["files_verified"][name];
    let bytes = artifact["bytes"]
        .as_u64()
        .ok_or_else(|| format!("missing pinned byte count for {name}"))?;
    let sha = artifact["sha256"]
        .as_str()
        .ok_or_else(|| format!("missing pinned digest for {name}"))?
        .to_owned();
    Ok((bytes, sha))
}

fn read_families(manifest: &Value) -> AuditResult<BTreeMap<String, FamilyPin>> {
    let rows = manifest["families"]
        .as_array()
        .ok_or("manifest is missing family inventory")?;
    let mut families = BTreeMap::new();
    for row in rows {
        let id = row["id"].as_str().ok_or("family id missing")?;
        let split = row["split"].as_str().ok_or("family split missing")?;
        let count = row["count"].as_u64().ok_or("family count missing")?;
        if !matches!(split, "train" | "validation")
            || families
                .insert(
                    id.to_owned(),
                    FamilyPin {
                        split: split.to_owned(),
                        count,
                    },
                )
                .is_some()
        {
            return Err(format!("invalid or duplicate manifest family {id}").into());
        }
    }
    Ok(families)
}

pub(super) fn scan(root: &Path, bundle: &BundlePin) -> AuditResult<BundleScan> {
    let bundle_path = root.join(bundle.relative_path);
    let manifest_bytes = std::fs::read(bundle_path.join("manifest.json"))?;
    let manifest_sha256 = format!("{:x}", Sha256::digest(&manifest_bytes));
    if manifest_sha256 != bundle.manifest_sha256 {
        return Err(format!("manifest digest changed for {}", bundle.name).into());
    }
    let manifest: Value = serde_json::from_slice(&manifest_bytes)?;
    let provenance_ok = if bundle.name == "programmatic-math-reserve-v2" {
        manifest["excluded_training_manifest_sha256"]
            == "a56c44b6b8c4130e37c69d06c0deb13490b0550df9d0003cb06ce17144c941d9"
            && manifest["validation_policy"] == "use_validation_from_excluded_bundle"
    } else {
        manifest["excluded_training_manifest_sha256"].is_null()
    };
    if manifest["generator"] != "programmatic-math-v2"
        || manifest["experiment"] != "CRA-EXP-001"
        || manifest["status"] != "training_candidate_not_admitted"
        || manifest["formal_admission"]
            != json!({"training":false,"validation":false,"tokenizer_fit":false,"retrieval":false})
        || !provenance_ok
    {
        return Err(format!(
            "unexpected admission or provenance state in {}",
            bundle.name
        )
        .into());
    }

    let pins = read_families(&manifest)?;
    let mut scan = BundleScan {
        name: bundle.name.into(),
        manifest_sha256,
        ..BundleScan::default()
    };
    let mut index_hasher = Sha256::new();
    let mut train_hasher = Sha256::new();
    let mut validation_hasher = Sha256::new();
    let mut index_bytes = 0_u64;
    let mut train_bytes = 0_u64;
    let mut validation_bytes = 0_u64;
    let mut index_reader = BufReader::new(File::open(bundle_path.join("index.jsonl"))?);
    let mut train_reader = BufReader::new(File::open(bundle_path.join("train.text.jsonl"))?);
    let mut validation_reader =
        BufReader::new(File::open(bundle_path.join("validation.text.jsonl"))?);
    let mut index_line = Vec::new();
    let mut train_line = Vec::new();
    let mut validation_line = Vec::new();
    let mut scanned_family_counts = BTreeMap::<String, u64>::new();
    let mut shortcut_ids = HashSet::new();

    loop {
        index_line.clear();
        let index_len = index_reader.read_until(b'\n', &mut index_line)?;
        if index_len == 0 {
            break;
        }
        index_bytes += index_len as u64;
        index_hasher.update(&index_line);
        let row: IndexRow = serde_json::from_slice(&index_line)?;
        let family_pin = pins
            .get(&row.family)
            .ok_or_else(|| format!("unknown indexed family {}", row.family))?;
        if row.split != family_pin.split {
            return Err(format!("split mismatch for indexed row {}", row.id).into());
        }

        let (text_line, text_hasher, text_bytes) = match row.split.as_str() {
            "train" => {
                train_line.clear();
                let len = train_reader.read_until(b'\n', &mut train_line)?;
                if len == 0 {
                    return Err(format!("train text is truncated before {}", row.id).into());
                }
                (train_line.as_slice(), &mut train_hasher, &mut train_bytes)
            }
            "validation" => {
                validation_line.clear();
                let len = validation_reader.read_until(b'\n', &mut validation_line)?;
                if len == 0 {
                    return Err(format!("validation text is truncated before {}", row.id).into());
                }
                (
                    validation_line.as_slice(),
                    &mut validation_hasher,
                    &mut validation_bytes,
                )
            }
            other => return Err(format!("unexpected split {other} in {}", row.id).into()),
        };
        *text_bytes += text_line.len() as u64;
        text_hasher.update(text_line);
        *scanned_family_counts.entry(row.family.clone()).or_default() += 1;
        match row.split.as_str() {
            "train" => scan.train_rows += 1,
            "validation" => {
                scan.validation_rows += 1;
                *scan
                    .validation_family_counts
                    .entry(row.family.clone())
                    .or_default() += 1;
            }
            _ => unreachable!(),
        }

        if row.family == "gcd-lcm" {
            let (left, right) = verify::gcd_key(&row.canonical_key)?;
            let chain_length = verify::euclidean_chain(left, right).0.len();
            *scan.gcd_chain_counts.entry(chain_length).or_default() += 1;
            if bundle.name == "programmatic-math-reserve-v2" && chain_length == 13 {
                let record: TextRecord = serde_json::from_slice(text_line)?;
                if record.text.len() != row.bytes
                    || verify::text_digest(&record.text) != row.text_sha256
                {
                    return Err(
                        format!("selected reserve row payload mismatch for {}", row.id).into(),
                    );
                }
                let verification = verify::verify_gcd_steps(&row.canonical_key, &record.text)?;
                scan.rare_candidates.push(json!({
                    "id": row.id,
                    "family": row.family,
                    "split": row.split,
                    "canonical_key": row.canonical_key,
                    "text_sha256": row.text_sha256,
                    "independent_verification": verification,
                    "text": record.text,
                    "formal_admission": false
                }));
            }
        }

        if row.split == "train" {
            if let Some(candidate) = shortcut::classify(&row)? {
                if !shortcut_ids.insert(candidate.id.clone()) {
                    return Err(format!("duplicate shortcut quarantine ID {}", candidate.id).into());
                }
                *scan
                    .shortcut_counts
                    .entry(candidate.reason.clone())
                    .or_default() += 1;
                if candidate.reason.starts_with("series_") {
                    scan.series_degenerate_rows += 1;
                }
                scan.shortcut_records.push(candidate);
            }
        }
    }

    if !train_reader.read_until(b'\n', &mut train_line)?.eq(&0)
        || !validation_reader
            .read_until(b'\n', &mut validation_line)?
            .eq(&0)
    {
        return Err(format!("unpaired text rows in {}", bundle.name).into());
    }

    for (family, expected) in &pins {
        let actual = scanned_family_counts.get(family).copied().unwrap_or(0);
        if actual != expected.count {
            return Err(format!(
                "manifest family count mismatch for {}:{family}",
                bundle.name
            )
            .into());
        }
        *scan.family_counts.entry(family.clone()).or_default() = actual;
    }
    if scan.train_rows
        != manifest["counts"]["train"]
            .as_u64()
            .ok_or("train count missing")?
        || scan.validation_rows
            != manifest["counts"]["validation"]
                .as_u64()
                .ok_or("validation count missing")?
        || scan.train_rows + scan.validation_rows
            != manifest["counts"]["total"]
                .as_u64()
                .ok_or("total count missing")?
    {
        return Err(format!("manifest split totals mismatch for {}", bundle.name).into());
    }

    scan.file_integrity.insert(
        "index.jsonl".into(),
        check_artifact(bundle, "index.jsonl", index_bytes, digest(index_hasher))?,
    );
    scan.file_integrity.insert(
        "train.text.jsonl".into(),
        check_artifact(
            bundle,
            "train.text.jsonl",
            train_bytes,
            digest(train_hasher),
        )?,
    );
    scan.file_integrity.insert(
        "validation.text.jsonl".into(),
        check_artifact(
            bundle,
            "validation.text.jsonl",
            validation_bytes,
            digest(validation_hasher),
        )?,
    );
    Ok(scan)
}

fn check_artifact(
    bundle: &BundlePin,
    name: &str,
    actual_bytes: u64,
    actual_sha256: String,
) -> AuditResult<Value> {
    let (expected_bytes, expected_sha256) = expected_artifact(bundle, name)?;
    if actual_bytes != expected_bytes || actual_sha256 != expected_sha256 {
        return Err(format!("pinned artifact digest mismatch: {}/{}", bundle.name, name).into());
    }
    Ok(json!({
        "bytes": actual_bytes,
        "sha256": actual_sha256,
        "matches_profile_pin": true
    }))
}
