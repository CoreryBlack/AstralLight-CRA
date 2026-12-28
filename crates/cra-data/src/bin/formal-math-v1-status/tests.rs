use super::*;
use std::sync::atomic::{AtomicU64, Ordering};

struct Fixture(std::path::PathBuf);

impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let name = format!(
            "cra-formal-contract-{}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        let root = std::env::temp_dir().join(name);
        fs::create_dir(&root).unwrap();
        fs::create_dir_all(root.join("data/corpus-store/approved")).unwrap();
        fs::create_dir_all(root.join("experiments/manifests")).unwrap();
        Self(root)
    }

    fn publish_fixture(&self, index: &Value) {
        let input = json!({"schema_version":1,"admission":"approved","fit":[{"id":"t","family":"train-family","text":"synthetic train fixture"}],
            "validation":[{"id":"v","family":"validation-family","text":"synthetic validation fixture"}]});
        let install = |name: &str, value: &Value| {
            let path = format!("data/corpus-store/approved/{name}.json");
            let bytes = serde_json::to_vec(value).unwrap();
            let sha256 = format!("{:x}", Sha256::digest(&bytes));
            fs::write(self.0.join(&path), bytes).unwrap();
            json!({"path": path,"sha256":sha256})
        };
        let corpus = json!({"experiment":"CRA-EXP-001", "formal_tokenizer_release":{"split_index":install("index",index),"tokenizer_input":install("input",&input)}});
        fs::write(self.0.join(CORPUS), serde_json::to_vec(&corpus).unwrap()).unwrap();
    }

    fn error(&self) -> String {
        match cra_data::formal_fit::check(&self.0) {
            Err(err) => err.to_string(),
            Ok(_) => panic!("negative fixture unexpectedly got a receipt"),
        }
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn index() -> Value {
    let hash = |text: &str| format!("{:x}", Sha256::digest(text));
    let row = |id: &str, split: &str, family: &str, text: &str, payload: bool| {
        json!({
            "id":id,"split":split,"source_group":format!("synthetic-{id}"),"family":family,"canonical_identity":format!("fixture-{id}"),
            "normalized_content_sha256":hash(text),"approved_text_sha256":payload.then(|| hash(text)),
        })
    };
    json!({"schema_version":1,"experiment":"CRA-EXP-001","rows":[
        row("t","train","train-family","synthetic train fixture",true),
        row("v","validation","validation-family","synthetic validation fixture",true),
        row("b","blind_test","blind-family","synthetic blind fixture",false),
        row("e","exam","exam-family","synthetic exam fixture",false),
    ]})
}

#[test]
fn reports_per_group_iid_conflict_without_changing_the_verifier() {
    let root = Fixture::new();
    let mut rows = index();
    root.publish_fixture(&rows);
    assert!(cra_data::formal_fit::check(&root.0).is_ok()); // Positive transport control only.
    rows["rows"][3]["family"] = json!("train-family");
    root.publish_fixture(&rows);
    assert_eq!(
        root.error(),
        "family occurs in multiple splits: train-family"
    );
    rows["rows"][3]["family"] = json!("exam-family");
    rows["rows"][3]["source_group"] = json!("synthetic-t");
    root.publish_fixture(&rows);
    assert_eq!(
        root.error(),
        "source occurs in multiple splits: synthetic-t"
    );
}

#[test]
fn actual_gate_rejects_missing_holdout_and_refuses_heldout_payload() {
    let root = Fixture::new();
    let mut rows = index();
    rows["rows"].as_array_mut().unwrap().pop();
    root.publish_fixture(&rows);
    assert_eq!(
        root.error(),
        "formal train, validation, blind-test and exam indexes are required"
    );
    let mut rows = index();
    rows["rows"][2]["approved_text_sha256"] = json!("a".repeat(64));
    root.publish_fixture(&rows);
    assert_eq!(
        root.error(),
        "missing approved payload or held-out payload exposed"
    );
}

#[test]
fn actual_gate_enforces_single_artifact_size() {
    let root = Fixture::new();
    root.publish_fixture(&index());
    let input = root.0.join("data/corpus-store/approved/input.json");
    fs::OpenOptions::new()
        .write(true)
        .open(input)
        .unwrap()
        .set_len(VERIFIER_LIMIT + 1)
        .unwrap();
    assert_eq!(
        root.error(),
        "artifact exceeds the bounded local verifier size"
    );
}

#[test]
fn declared_milestones_preserve_requested_formal_budget() {
    assert!(BUDGETS.windows(2).all(|window| window[0] < window[1]));
    assert_eq!(BUDGETS[5], 1 << 28);
}
