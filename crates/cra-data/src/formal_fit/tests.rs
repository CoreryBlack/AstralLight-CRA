use super::*;
use serde_json::json;
use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};

struct Project(PathBuf);

impl Project {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "cra-formal-fit-{}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&root).unwrap();
        Self(root)
    }

    fn write(&self, path: &str, value: serde_json::Value) -> String {
        let path = self.0.join(path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let bytes = serde_json::to_vec(&value).unwrap();
        fs::write(path, &bytes).unwrap();
        hash(&bytes)
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn row(id: &str, split: Split, text: &str) -> IndexedRow {
    IndexedRow {
        id: id.into(),
        split,
        source_group: format!("source-{id}"),
        family: format!("family-{id}"),
        canonical_identity: format!("structure-{id}"),
        normalized_content_sha256: hash(text.as_bytes()),
        approved_text_sha256: matches!(split, Split::Train | Split::Validation)
            .then(|| hash(text.as_bytes())),
    }
}

fn payload(id: &str, text: &str) -> TokenizerRow {
    TokenizerRow {
        id: id.into(),
        family: format!("family-{id}"),
        text: text.into(),
    }
}

fn fixture() -> (SplitIndex, TokenizerInput) {
    let index = SplitIndex {
        schema_version: 1,
        experiment: "CRA-EXP-001".into(),
        rows: vec![
            row("fit", Split::Train, "Train text"),
            row("dev", Split::Validation, "Validation text"),
            row("test", Split::BlindTest, "Sealed test text"),
            row("exam", Split::Exam, "Sealed exam text"),
        ],
    };
    let input = TokenizerInput {
        schema_version: 1,
        admission: "approved".into(),
        fit: vec![payload("fit", "Train text")],
        validation: vec![payload("dev", "Validation text")],
    };
    (index, input)
}

#[test]
fn only_approved_train_and_validation_payloads_pass() {
    let (index, mut input) = fixture();
    verify(&index, &input).unwrap();
    input.fit.push(payload("test", "Sealed test text"));
    assert!(verify(&index, &input).is_err());
    input.fit.pop();
    input.validation[0] = payload("exam", "Sealed exam text");
    assert!(verify(&index, &input).is_err());
}

#[test]
fn source_family_structure_and_content_conflicts_are_independently_rejected() {
    for key in 0..4 {
        let (mut index, input) = fixture();
        let (head, tail) = index.rows.split_at_mut(2);
        match key {
            0 => tail[0].source_group.clone_from(&head[0].source_group),
            1 => tail[0].family.clone_from(&head[0].family),
            2 => tail[0]
                .canonical_identity
                .clone_from(&head[0].canonical_identity),
            _ => tail[0]
                .normalized_content_sha256
                .clone_from(&head[0].normalized_content_sha256),
        }
        assert!(verify(&index, &input).is_err());
    }
}

#[test]
fn needs_heldout_index_and_exact_payload_not_just_normalized_match() {
    let (mut index, mut input) = fixture();
    input.fit[0].text = "Train\ttext".into();
    assert!(verify(&index, &input).is_err());
    input.fit[0].text = "Train text".into();
    index.rows.pop();
    assert!(verify(&index, &input).is_err());
}

#[test]
fn only_manifest_pinned_approved_artifacts_pass() {
    let project = Project::new();
    project.write(AUTHORITY, json!({"experiment":"CRA-EXP-001"}));
    assert!(
        check(&project.0)
            .err()
            .unwrap()
            .to_string()
            .contains("BLOCKED")
    );

    let (index, input) = fixture();
    let rows: Vec<_> = index
        .rows
        .iter()
        .zip(["train", "validation", "blind_test", "exam"])
        .map(|(r, split)| {
            json!({
                "id": r.id, "split": split, "source_group": r.source_group, "family": r.family,
                "canonical_identity": r.canonical_identity,
                "normalized_content_sha256": r.normalized_content_sha256,
                "approved_text_sha256": r.approved_text_sha256,
            })
        })
        .collect();
    let payload = |r: &TokenizerRow| json!({"id": r.id, "family": r.family, "text": r.text});
    let input = json!({
        "schema_version": 1, "admission": "approved", "fit": [payload(&input.fit[0])],
        "validation": [payload(&input.validation[0])],
    });
    let index_path = "data/corpus-store/approved/regression/split.json";
    let input_path = "data/corpus-store/approved/regression/input.json";
    let index_digest = project.write(
        index_path,
        json!({
            "schema_version": 1, "experiment": "CRA-EXP-001", "rows": rows,
        }),
    );
    let input_digest = project.write(input_path, input.clone());
    let manifest = |path: &str| {
        json!({
            "experiment": "CRA-EXP-001", "formal_tokenizer_release": {
                "split_index": {"path": index_path, "sha256": index_digest},
                "tokenizer_input": {"path": path, "sha256": input_digest},
            },
        })
    };
    project.write(AUTHORITY, manifest(input_path));
    let approved = check(&project.0).unwrap();
    assert_eq!(approved.input_sha256, input_digest);
    assert_eq!((approved.fit_rows, approved.validation_rows), (1, 1));

    let quarantine = "data/quarantine/retired/input.json";
    project.write(quarantine, input);
    project.write(AUTHORITY, manifest(quarantine));
    assert!(check(&project.0).is_err());

    project.write(AUTHORITY, manifest(input_path));
    project.write(input_path, json!({}));
    assert!(
        check(&project.0)
            .err()
            .unwrap()
            .to_string()
            .contains("digest mismatch")
    );
}
