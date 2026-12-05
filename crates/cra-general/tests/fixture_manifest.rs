//! The fixture manifest must cover every committed fixture and case.
//!
//! The parity tests load fixtures directly by filename. This test closes the
//! bookkeeping gap: every file named by the manifest must match its recorded
//! byte length and SHA-256, every manifest case must exist in the corresponding
//! JSON, and every case in the JSON must be listed by the manifest.

mod support;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;

use serde_json::Value;
use sha2::{Digest, Sha256};

use support::{
    fixture_path, load_adamw_fixture, load_forward_cases, load_gradient_cases, load_lm_cases,
    load_manifest,
};

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn read_json(name: &str) -> Value {
    let path = fixture_path(name);
    let text = fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("cannot read fixture {path}: {error}"));
    serde_json::from_str(&text)
        .unwrap_or_else(|error| panic!("cannot parse fixture {path}: {error}"))
}

#[test]
fn manifest_covers_every_fixture_and_case() {
    let manifest = load_manifest();
    assert_eq!(manifest.files.len(), 7, "manifest file count");

    for (name, metadata) in &manifest.files {
        let path = fixture_path(name);
        let bytes = fs::read(&path)
            .unwrap_or_else(|error| panic!("cannot read manifest file {path}: {error}"));
        assert_eq!(
            bytes.len() as u64,
            metadata.bytes,
            "byte length mismatch for {name}"
        );
        assert_eq!(
            sha256_hex(&bytes),
            metadata.sha256,
            "SHA-256 mismatch for {name}"
        );
    }

    let forward = load_forward_cases();
    let gradients = load_gradient_cases();
    let lm = load_lm_cases();
    let mut cases_by_file: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    cases_by_file.insert(
        "forward.json",
        forward.iter().map(|case| case.case.as_str()).collect(),
    );
    cases_by_file.insert(
        "gradients.json",
        gradients.iter().map(|case| case.case.as_str()).collect(),
    );
    cases_by_file.insert(
        "lm.json",
        lm.iter().map(|case| case.case.as_str()).collect(),
    );

    for case in &manifest.cases {
        let cases = cases_by_file.get(case.file.as_str()).unwrap_or_else(|| {
            panic!(
                "manifest case {} names unknown file {}",
                case.case, case.file
            )
        });
        assert!(
            cases.contains(case.case.as_str()),
            "manifest case {} is missing from {}",
            case.case,
            case.file
        );
    }

    let manifest_cases: BTreeSet<(&str, &str)> = manifest
        .cases
        .iter()
        .map(|case| (case.file.as_str(), case.case.as_str()))
        .collect();
    for (file, cases) in &cases_by_file {
        for case in cases {
            assert!(
                manifest_cases.contains(&(*file, *case)),
                "fixture case {file}:{case} is missing from the manifest"
            );
        }
    }

    assert_eq!(
        manifest.files["forward.json"].case_count,
        Some(forward.len() as u64)
    );
    assert_eq!(
        manifest.files["gradients.json"].case_count,
        Some(gradients.len() as u64)
    );
    assert_eq!(manifest.files["lm.json"].case_count, Some(lm.len() as u64));

    let adamw = load_adamw_fixture();
    assert_eq!(
        manifest.files["adamw.json"].step_count,
        Some(adamw.updates.len() as u64),
        "AdamW manifest step count"
    );
    assert_eq!(adamw.steps.len(), adamw.updates.len());

    let erf = read_json("erf_table.json");
    let points = manifest.files["erf_table.json"].points.expect("erf points");
    assert_eq!(erf["points"].as_u64(), Some(points));
    assert_eq!(erf["x"].as_array().map(Vec::len), Some(points as usize));
    assert_eq!(erf["erf"].as_array().map(Vec::len), Some(points as usize));

    let lm_init = read_json("lm_init.json");
    let tensor_count = manifest.files["lm_init.json"]
        .tensor_count
        .expect("LM init tensor count");
    assert_eq!(
        lm_init["tensors"].as_object().map(serde_json::Map::len),
        Some(tensor_count as usize)
    );

    let calibration = read_json("training_calibration.json");
    let steps = manifest.files["training_calibration.json"]
        .steps
        .expect("training calibration steps");
    assert_eq!(calibration["steps"].as_u64(), Some(steps));
    let marks = manifest.files["training_calibration.json"]
        .marks
        .as_ref()
        .expect("training calibration marks");
    assert_eq!(
        marks.iter().map(String::as_str).collect::<Vec<_>>(),
        vec!["initial", "step50", "step100"]
    );
    for mark in marks {
        assert!(
            calibration.get(mark.as_str()).is_some(),
            "training calibration is missing mark {mark}"
        );
    }
}
