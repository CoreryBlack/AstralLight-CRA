#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::error::Error;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const MANIFEST: &str = "experiments/manifests/test_data_manifest.json";

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

struct AssetSpec {
    id: &'static str,
    kind: &'static str,
    path: &'static str,
    role: &'static str,
    status: &'static str,
    blind: Option<bool>,
    excluded_from: &'static [&'static str],
    related_code: &'static [&'static str],
    files: &'static [(&'static str, &'static str)],
}

const EXCLUDED: &[&str] = &[
    "formal_training",
    "formal_tokenizer_fit",
    "formal_retrieval",
];
const EVAL_EXCLUDED: &[&str] = &[
    "formal_training",
    "formal_tokenizer_fit",
    "formal_retrieval",
    "formal_blind_evaluation",
];

const ASSETS: &[AssetSpec] = &[
    AssetSpec {
        id: "synthetic-smoke-v1",
        kind: "synthetic_evaluation_bundle",
        path: "experiments/evaluations/synthetic-smoke-v1",
        role: "generated scoring, packing, tokenizer and causal-loss smoke input; not evidence of learning",
        status: "smoke_only_not_evidence",
        blind: Some(false),
        excluded_from: EVAL_EXCLUDED,
        related_code: &[
            "crates/cra-data/tests/packed_tokenizer_smoke.rs",
            "crates/cra-data/src/bin/score-smoke.rs",
            "crates/cra-data/src/bin/composition-audit.rs",
        ],
        files: &[
            (
                "index.jsonl",
                "split, family and counterfactual-group index",
            ),
            ("manifest.json", "bundle manifest and pinned file hashes"),
            (
                "test.answers.jsonl",
                "reference answers kept apart from prompts",
            ),
            ("test.problems.jsonl", "held-out smoke problems"),
            (
                "train.text.jsonl",
                "smoke tokenizer and packing input only; not the training corpus",
            ),
            (
                "validation.answers.jsonl",
                "reference answers kept apart from prompts",
            ),
            ("validation.problems.jsonl", "validation smoke problems"),
        ],
    },
    AssetSpec {
        id: "relation-revision-smoke-v1",
        kind: "public_smoke_bundle",
        path: "experiments/evaluations/relation-revision-smoke-v1",
        role: "public modular keep/revise paired fixture; not a blind or independent holdout",
        status: "public_smoke_only",
        blind: Some(false),
        excluded_from: EVAL_EXCLUDED,
        related_code: &[
            "crates/cra-data/src/bin/relation-revision-smoke.rs",
            "crates/cra-data/src/bin/score-smoke.rs",
        ],
        files: &[
            (
                "answers.jsonl",
                "enumerated answers and necessity certificates",
            ),
            ("cohorts.jsonl", "keep/revise cohort and pairing metadata"),
            (
                "manifest.json",
                "bundle manifest, pinned hashes and stated limits",
            ),
            ("prompts.jsonl", "problem prompts without answers"),
        ],
    },
    AssetSpec {
        id: "tokenizer-smoke-v1",
        kind: "tokenizer_smoke_artifact",
        path: "experiments/verification/tokenizer-smoke-v1",
        role: "byte-BPE smoke vocabularies saturated at 1,035 entries; not a selection candidate",
        status: "smoke_only_saturated",
        blind: Some(false),
        excluded_from: EVAL_EXCLUDED,
        related_code: &[
            "crates/cra-data/tests/packed_tokenizer_smoke.rs",
            "crates/cra-data/src/bin/corpus-freeze.rs",
        ],
        files: &[
            (
                "byte-bpe-16384.json",
                "requested 16K smoke vocabulary that saturated",
            ),
            (
                "byte-bpe-4096.json",
                "requested 4K smoke vocabulary that saturated",
            ),
            (
                "byte-bpe-8192.json",
                "requested 8K smoke vocabulary that saturated",
            ),
            (
                "report.json",
                "smoke comparison report; no selected tokenizer",
            ),
        ],
    },
    AssetSpec {
        id: "cra-fixed-torch-v1",
        kind: "verification_fixture",
        path: "experiments/verification/backward/cra-fixed-torch-v1",
        role: "FP64 PyTorch reference forward/gradient fixtures for analytic VJP and CUDA-parity tests",
        status: "verification_fixture_fp64",
        blind: None,
        excluded_from: EXCLUDED,
        related_code: &[
            "crates/cra-reference/tests/pytorch_oracle.rs",
            "crates/cra-reference/tests/cuda_fixed.rs",
        ],
        files: &[
            ("SHA256SUMS", "artifact checksums"),
            (
                "causal-gradient-isolation.json",
                "prefix-only gradient isolation fixture",
            ),
            (
                "dual-read-rope.json",
                "dual-read fixed-round reference fixture",
            ),
            ("oracle.Cargo.lock", "pinned oracle dependency lock"),
            ("run.log", "fixture generation log"),
            ("single-read.json", "single-read reference fixture"),
            ("source.SHA256SUMS", "pinned generator and source checksums"),
        ],
    },
    AssetSpec {
        id: "composition-ambiguity-smoke-v1",
        kind: "derived_audit",
        path: "experiments/verification/composition-ambiguity-smoke-v1",
        role: "clue-removal audit of the synthetic smoke set: 265 of 276 items need both clues",
        status: "derived_audit",
        blind: None,
        excluded_from: EXCLUDED,
        related_code: &["crates/cra-data/src/bin/composition-audit.rs"],
        files: &[
            ("SHA256SUMS", "artifact checksums"),
            (
                "report.json",
                "per-item shortcut versus joint-clue classification",
            ),
            ("run.log", "audit run log"),
            ("source.SHA256SUMS", "pinned generator and input checksums"),
        ],
    },
    AssetSpec {
        id: "nemotron-candidate-audit-v1",
        kind: "derived_audit",
        path: "experiments/verification/nemotron-candidate-audit-v1",
        role: "bounded Nemotron candidate audit; every candidate remains quarantined",
        status: "derived_candidate_audit",
        blind: None,
        excluded_from: EXCLUDED,
        related_code: &[
            "crates/cra-data/src/bin/nemotron-audit.rs",
            "crates/cra-data/src/bin/formal-corpus-audit.rs",
        ],
        files: &[
            ("SHA256SUMS", "artifact checksums"),
            (
                "report.json",
                "candidate, source-post and answer-variant audit",
            ),
            ("run.log", "audit run log"),
            ("source.SHA256SUMS", "pinned generator and shard checksums"),
        ],
    },
    AssetSpec {
        id: "formal-corpus-admission-v1",
        kind: "derived_admission_evidence",
        path: "experiments/verification/formal-corpus-admission-v1",
        role: "fail-closed formal corpus admission decision; zero training, dev, test or exam admissions",
        status: "derived_admission_evidence",
        blind: None,
        excluded_from: EXCLUDED,
        related_code: &[
            "crates/cra-data/src/bin/formal-corpus-audit.rs",
            "crates/cra-data/src/bin/open-logic-review.rs",
        ],
        files: &[
            ("SHA256SUMS", "artifact checksums"),
            ("admission.json", "admission decision, gates and blockers"),
            (
                "basic-analysis-inventory.json",
                "Basic Analysis review inventory with open dependencies",
            ),
            ("nemotron-quarantine.json", "Nemotron quarantine summary"),
            (
                "source-excerpts.jsonl",
                "verbatim pinned-source excerpts, review candidates only",
            ),
        ],
    },
];

fn build(root: &Path, specs: &[AssetSpec]) -> Result<Value> {
    let mut used = BTreeSet::new();
    let mut assets = Vec::with_capacity(specs.len());
    for spec in specs {
        validate_spec(spec)?;
        if !used.insert(spec.path) {
            return Err(format!("duplicate asset path: {}", spec.path).into());
        }
        let dir = root.join(spec.path);
        if !dir.is_dir() {
            return Err(format!("missing asset directory: {}", spec.path).into());
        }
        let mut present = BTreeSet::new();
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let name = entry
                .file_name()
                .into_string()
                .map_err(|_| format!("{}: non-UTF-8 file name", spec.path))?;
            if !entry.file_type()?.is_file() {
                return Err(format!(
                    "{}: unclassified directory or special file {name}",
                    spec.path
                )
                .into());
            }
            if !spec.files.iter().any(|(known, _)| *known == name) {
                return Err(format!("{}: unclassified file {name}", spec.path).into());
            }
            present.insert(name);
        }
        let mut files = Vec::with_capacity(spec.files.len());
        for (name, role) in spec.files {
            if !present.contains(*name) {
                return Err(format!("{}: missing file {name}", spec.path).into());
            }
            let bytes = fs::read(dir.join(name))?;
            files.push(json!({
                "path": format!("{}/{name}", spec.path),
                "role": role,
                "bytes": bytes.len(),
                "sha256": hash(&bytes),
            }));
        }
        for code in spec.related_code {
            if !root.join(code).is_file() {
                return Err(format!("{}: missing related code {code}", spec.id).into());
            }
        }
        assets.push(json!({
            "id": spec.id,
            "kind": spec.kind,
            "path": spec.path,
            "role": spec.role,
            "status": spec.status,
            "blind": spec.blind,
            "excluded_from": spec.excluded_from,
            "related_code": spec.related_code,
            "files": files,
        }));
    }
    Ok(json!({
        "schema_version": 1,
        "experiment": "CRA-EXP-001",
        "policy": {
            "test_data_is_not_training_data": true,
            "smoke_bundles_are_not_blind_evaluation": true,
            "formal_training_release_authority": "experiments/manifests/corpus_manifest.json#formal_tokenizer_release",
            "formal_blind_test_assets": [],
            "missing": [
                "independent blind composition bank",
                "frozen exam manifests and exclusion index",
            ],
        },
        "assets": assets,
    }))
}

fn validate_spec(spec: &AssetSpec) -> Result<()> {
    if spec.id.is_empty()
        || spec.kind.is_empty()
        || spec.role.is_empty()
        || spec.status.is_empty()
        || spec.files.is_empty()
    {
        return Err(format!("incomplete asset spec: {}", spec.id).into());
    }
    let mut names = BTreeSet::new();
    for (name, role) in spec.files {
        if name.is_empty() || role.is_empty() || !names.insert(*name) {
            return Err(format!("{}: blank or duplicate file classification", spec.id).into());
        }
    }
    if spec.blind.is_some()
        && (spec.blind != Some(false) || !spec.excluded_from.contains(&"formal_blind_evaluation"))
    {
        return Err(format!(
            "{}: smoke/evaluation assets must be non-blind and excluded from formal evaluation",
            spec.id
        )
        .into());
    }
    if !spec.excluded_from.contains(&"formal_training")
        || !spec.excluded_from.contains(&"formal_tokenizer_fit")
    {
        return Err(format!(
            "{}: test data must be excluded from formal training and tokenizer fitting",
            spec.id
        )
        .into());
    }
    Ok(())
}

fn first_difference(expected: &Value, actual: &Value, path: &str) -> Option<String> {
    match (expected, actual) {
        (Value::Object(expected), Value::Object(actual)) => {
            for (key, expected) in expected {
                match actual.get(key) {
                    Some(actual) => {
                        if let Some(difference) =
                            first_difference(expected, actual, &format!("{path}.{key}"))
                        {
                            return Some(difference);
                        }
                    }
                    None => return Some(format!("{path}.{key}: missing from the manifest")),
                }
            }
            actual
                .keys()
                .find(|key| !expected.contains_key(*key))
                .map(|key| format!("{path}.{key}: unexpected in the manifest"))
        }
        (Value::Array(expected), Value::Array(actual)) => {
            if expected.len() != actual.len() {
                return Some(format!(
                    "{path}: expected {} entries, found {}",
                    expected.len(),
                    actual.len()
                ));
            }
            expected
                .iter()
                .zip(actual)
                .enumerate()
                .find_map(|(index, (expected, actual))| {
                    first_difference(expected, actual, &format!("{path}[{index}]"))
                })
        }
        _ if expected == actual => None,
        _ => Some(format!("{path}: expected {expected}, found {actual}")),
    }
}

fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn write_new(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

fn main() -> Result<()> {
    let mut root = PathBuf::from(".");
    let mut write = false;
    let mut force = false;
    let mut args = std::env::args().skip(1);
    while let Some(argument) = args.next() {
        match argument.as_str() {
            "--root" => {
                root = PathBuf::from(args.next().ok_or("missing value for --root")?);
            }
            "--write" => write = true,
            "--force" => force = true,
            _ => return Err("usage: test-data-index [--root <dir>] [--write [--force]]".into()),
        }
    }
    let expected = build(&root, ASSETS)?;
    let path = root.join(MANIFEST);
    if write {
        if path.exists() && !force {
            return Err(format!("{MANIFEST} already exists; pass --force to rewrite").into());
        }
        if path.exists() {
            fs::remove_file(&path)?;
        }
        let mut bytes = serde_json::to_vec_pretty(&expected)?;
        bytes.push(b'\n');
        write_new(&path, &bytes)?;
        println!(
            "{}",
            json!({"written": MANIFEST, "assets": ASSETS.len(), "schema_version": 1})
        );
        return Ok(());
    }
    let actual: Value = serde_json::from_slice(&fs::read(&path)?)?;
    if let Some(difference) = first_difference(&expected, &actual, "$") {
        return Err(format!("test-data manifest drift: {difference}").into());
    }
    println!(
        "{}",
        json!({"verified": MANIFEST, "assets": ASSETS.len(), "schema_version": 1})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    const SINGLE: &[(&str, &str)] = &[("rows.jsonl", "rows")];

    fn spec(
        blind: Option<bool>,
        excluded_from: &'static [&'static str],
        related_code: &'static [&'static str],
    ) -> [AssetSpec; 1] {
        [AssetSpec {
            id: "fixture",
            kind: "synthetic_evaluation_bundle",
            path: "fixture",
            role: "test fixture",
            status: "smoke_only",
            blind,
            excluded_from,
            related_code,
            files: SINGLE,
        }]
    }

    struct Project(PathBuf);

    impl Project {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "cra-test-data-{}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos(),
                NEXT.fetch_add(1, Ordering::Relaxed),
            ));
            fs::create_dir_all(path.join("fixture")).unwrap();
            fs::write(path.join("fixture/rows.jsonl"), b"one row\n").unwrap();
            Self(path)
        }
    }

    impl Drop for Project {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn builds_deterministically_and_detects_hash_and_shape_drift() {
        let project = Project::new();
        let specs = spec(Some(false), EVAL_EXCLUDED, &[]);
        let first = build(&project.0, &specs).unwrap();
        assert_eq!(first, build(&project.0, &specs).unwrap());
        assert!(first_difference(&first, &first, "$").is_none());

        fs::write(project.0.join("fixture/rows.jsonl"), b"changed\n").unwrap();
        let changed = build(&project.0, &specs).unwrap();
        assert!(first_difference(&first, &changed, "$").is_some());

        fs::write(project.0.join("fixture/extra.log"), b"stray\n").unwrap();
        assert!(
            build(&project.0, &specs)
                .err()
                .unwrap()
                .to_string()
                .contains("unclassified file extra.log")
        );
    }

    #[test]
    fn rejects_missing_files_directories_and_unclassified_code() {
        let project = Project::new();
        let specs = spec(Some(false), EVAL_EXCLUDED, &[]);
        fs::remove_file(project.0.join("fixture/rows.jsonl")).unwrap();
        assert!(build(&project.0, &specs).is_err());

        fs::write(project.0.join("fixture/rows.jsonl"), b"one row\n").unwrap();
        fs::create_dir(project.0.join("fixture/subdir")).unwrap();
        assert!(build(&project.0, &specs).is_err());

        fs::remove_dir(project.0.join("fixture/subdir")).unwrap();
        assert!(
            build(
                &project.0,
                &spec(Some(false), EVAL_EXCLUDED, &["missing.rs"])
            )
            .err()
            .unwrap()
            .to_string()
            .contains("missing related code missing.rs")
        );
    }

    #[test]
    fn refuses_blind_or_trainable_test_data() {
        let project = Project::new();
        assert!(build(&project.0, &spec(Some(true), EVAL_EXCLUDED, &[])).is_err());
        assert!(build(&project.0, &spec(Some(false), &["formal_retrieval"], &[])).is_err());
    }
}
