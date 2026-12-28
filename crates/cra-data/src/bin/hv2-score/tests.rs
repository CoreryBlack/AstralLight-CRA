use crate::evaluate;
use crate::math;
use crate::model::{
    self, AcceptedAnswer, AnswerKind, Dataset, Prediction, Reference, StepValue, Variant,
};
use serde_json::Value;
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

struct TempFiles {
    root: PathBuf,
}

impl TempFiles {
    fn new() -> Self {
        let serial = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "cra-hv2-score-test-{}-{serial}",
            std::process::id()
        ));
        fs::create_dir(&root).expect("create isolated test directory");
        Self { root }
    }

    fn write(&self, name: &str, contents: &str) -> PathBuf {
        let path = self.root.join(name);
        fs::write(&path, contents).expect("write test fixture");
        path
    }
}

impl Drop for TempFiles {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn reference(
    id: &str,
    answer: &str,
    kind: AnswerKind,
    cluster: &str,
    variant: Option<Variant>,
) -> Reference {
    Reference {
        id: id.to_owned(),
        group: "g".to_owned(),
        stratum: "s".to_owned(),
        answer_kind: kind,
        steps: BTreeMap::new(),
        accepted_answers: vec![AcceptedAnswer {
            text: answer.to_owned(),
            signature: math::normalize(kind.as_str(), answer).expect("valid reference"),
        }],
        cluster: cluster.to_owned(),
        variant,
    }
}

fn prediction(_id: &str, output: &str, truncated: bool) -> Prediction {
    Prediction {
        output: output.to_owned(),
        truncated,
    }
}

fn report_value(dataset: Dataset) -> Value {
    evaluate::score(dataset).expect("score valid test dataset")
}

#[test]
fn scalar_normalizes_decimals_fractions_and_arithmetic_exactly() {
    assert_eq!(
        math::normalize("scalar", "0.5").unwrap(),
        math::normalize("scalar", "1/2").unwrap()
    );
    assert_eq!(
        math::normalize("scalar", "1/2 + 1/3").unwrap(),
        math::normalize("scalar", "5/6").unwrap()
    );
    assert_eq!(
        math::normalize("scalar", "-(2.5 - 4)").unwrap(),
        math::normalize("scalar", "3/2").unwrap()
    );
    assert!(math::normalize("scalar", "x + 1").is_err());
    assert!(math::normalize("scalar", "1e3").is_err());
}

#[test]
fn formal_expression_normalizes_polynomial_identities() {
    assert_eq!(
        math::normalize("formal_expression", "(x + 1)^2").unwrap(),
        math::normalize("formal_expression", "x^2 + 2*x + 1").unwrap()
    );
    assert_eq!(
        math::normalize("formal_expression", "x/3 + x/6").unwrap(),
        math::normalize("formal_expression", "x/2").unwrap()
    );
    assert_eq!(
        math::normalize("formal_expression", "y*x + x*y").unwrap(),
        math::normalize("formal_expression", "2*x*y").unwrap()
    );
}

#[test]
fn formal_parser_rejects_symbolic_denominators_and_unbounded_forms() {
    assert!(math::normalize("formal_expression", "x/y").is_err());
    assert!(math::normalize("formal_expression", "sqrt(x)").is_err());
    assert!(math::normalize("formal_expression", "x^9").is_err());
    assert!(math::normalize("formal_expression", "1/0").is_err());
    assert!(math::normalize("formal_expression", "2x").is_err());
}

#[test]
fn ordered_pairs_preserve_component_order_and_require_two_values() {
    assert_eq!(
        math::normalize("pair", "(1/2, x + 1)").unwrap(),
        math::normalize("pair", "0.5, 1 + x").unwrap()
    );
    assert_ne!(
        math::normalize("pair", "(1, 2)").unwrap(),
        math::normalize("pair", "(2, 1)").unwrap()
    );
    assert!(math::normalize("pair", "(1)").is_err());
    assert!(math::normalize("pair", "(1, 2, 3)").is_err());
}

#[test]
fn sets_ignore_order_accept_empty_and_reject_duplicate_members() {
    assert_eq!(
        math::normalize("set", "{1/2, 2, x+1}").unwrap(),
        math::normalize("set", "{x + 1, 2.0, 0.5}").unwrap()
    );
    assert_eq!(math::normalize("set", "{}").unwrap(), "set:{}");
    assert!(math::normalize("set", "{1, 1.0}").is_err());
    assert!(math::normalize("set", "{1,}").is_err());
    assert!(math::normalize("set", "1,2").is_err());
}

#[test]
fn matrices_preserve_dimensions_and_compare_entries_exactly() {
    assert_eq!(
        math::normalize("matrix", "[[1, 2/2], [x, 4]]").unwrap(),
        math::normalize("matrix", "[[1.0, 1], [x, 4/1]]").unwrap()
    );
    assert_ne!(
        math::normalize("matrix", "[[1, 2], [3, 4]]").unwrap(),
        math::normalize("matrix", "[[1, 2, 3], [4, 0, 0]]").unwrap()
    );
    assert_ne!(
        math::normalize("matrix", "[]").unwrap(),
        math::normalize("matrix", "[[], []]").unwrap()
    );
    assert!(math::normalize("matrix", "[[1,2],[3]]").is_err());
    assert!(math::normalize("matrix", "[1,2]").is_err());
}

#[test]
fn exact_integer_minimum_is_reduced_without_overflow() {
    assert!(math::normalize("scalar", "170141183460469231731687303715884105728").is_err());
}

#[test]
fn extraction_uses_last_answer_and_requires_explicit_marker() {
    let extracted = evaluate::extract("work\nStep calc: x+x\nAnswer: 4\nAnswer: 5\n");
    assert_eq!(extracted.answer.as_deref(), Some("5"));
    assert_eq!(extracted.steps.get("calc").map(String::as_str), Some("x+x"));
    assert!(evaluate::extract("work\n42").answer.is_none());
    assert!(
        evaluate::extract("Answer: 2\nStep calc: 1\nStep calc: 2")
            .malformed
            .is_some()
    );
    assert!(evaluate::extract("Answer 2").malformed.is_some());
}

#[test]
fn exact_and_normalized_final_matches_are_reported_separately() {
    let ref_row = reference("r", "1/2", AnswerKind::Scalar, "r", None);
    let data = Dataset {
        references: vec![ref_row],
        predictions: BTreeMap::from([("r".to_owned(), prediction("r", "Answer: 0.5", false))]),
    };
    let report = report_value(data);
    assert_eq!(report["exact_matches"], 0);
    assert_eq!(report["normalized_matches"], 1);
    assert_eq!(report["correct"], 1);
    assert_eq!(report["outcomes"]["normalized_correct"], 1);
    assert_eq!(report["teacher_forced_loss"]["status"], "NOT_RUN");
    assert!(report["teacher_forced_loss"]["value"].is_null());
}

#[test]
fn accepted_alternatives_and_step_checks_do_not_gate_final_answer() {
    let mut ref_row = reference("r", "2", AnswerKind::Scalar, "r", None);
    ref_row.steps.insert(
        "simplify".to_owned(),
        StepValue {
            answer_kind: "formal_expression".to_owned(),
            text: "x+x".to_owned(),
        },
    );
    ref_row.accepted_answers.push(AcceptedAnswer {
        text: "1+1".to_owned(),
        signature: math::normalize("scalar", "1+1").unwrap(),
    });
    let data = Dataset {
        references: vec![ref_row],
        predictions: BTreeMap::from([(
            "r".to_owned(),
            prediction("r", "Step simplify: 2*x\nAnswer: 1+1", false),
        )]),
    };
    let report = report_value(data);
    assert_eq!(report["correct"], 1);
    assert_eq!(
        report["steps"]["by_label"]["simplify"]["normalized_matches"],
        1
    );
    assert_eq!(report["steps"]["by_label"]["simplify"]["total"], 1);
}

#[test]
fn named_steps_infer_tuple_set_matrix_and_scalar_types() {
    assert_eq!(math::infer_step_kind("(x + 1, 2)").unwrap(), "pair");
    assert_eq!(math::infer_step_kind("{}").unwrap(), "set");
    assert_eq!(math::infer_step_kind("[[1, 2], [3, 4]]").unwrap(), "matrix");
    assert_eq!(math::infer_step_kind("1/2 + 1/2").unwrap(), "scalar");
    assert_eq!(math::infer_step_kind("x + 1").unwrap(), "formal_expression");
    assert_eq!(math::infer_step_kind("(1 + 2)").unwrap(), "scalar");
}

#[test]
fn typed_step_values_are_compared_without_cross_kind_coercion() {
    let mut ref_row = reference("r", "7", AnswerKind::Scalar, "r", None);
    for (label, answer_kind, text) in [
        ("tuple", "pair", "(1, 2)"),
        ("set", "set", "{}"),
        ("matrix", "matrix", "[[1, 2], [3, 4]]"),
        ("scalar", "scalar", "1/2"),
    ] {
        ref_row.steps.insert(
            label.to_owned(),
            StepValue {
                answer_kind: answer_kind.to_owned(),
                text: text.to_owned(),
            },
        );
    }
    let output = concat!(
        "Step tuple: 1, 2\n",
        "Step set: {}\n",
        "Step matrix: [[1, 2], [3, 4]]\n",
        "Step scalar: 0.5\n",
        "Answer: 7"
    );
    let report = report_value(Dataset {
        references: vec![ref_row],
        predictions: BTreeMap::from([("r".to_owned(), prediction("r", output, false))]),
    });
    for label in ["tuple", "set", "matrix", "scalar"] {
        assert_eq!(report["steps"]["by_label"][label]["normalized_matches"], 1);
    }

    let mut wrong_kind = reference("w", "7", AnswerKind::Scalar, "w", None);
    wrong_kind.steps.insert(
        "shape".to_owned(),
        StepValue {
            answer_kind: "matrix".to_owned(),
            text: "[[1, 2]]".to_owned(),
        },
    );
    let report = report_value(Dataset {
        references: vec![wrong_kind],
        predictions: BTreeMap::from([(
            "w".to_owned(),
            prediction("w", "Step shape: {1, 2}\nAnswer: 7", false),
        )]),
    });
    assert_eq!(report["steps"]["by_label"]["shape"]["provided"], 1);
    assert_eq!(
        report["steps"]["by_label"]["shape"]["normalized_matches"],
        0
    );
    assert_eq!(report["correct"], 1);
}

#[test]
fn input_loading_preserves_inferred_named_step_types() {
    let temp = TempFiles::new();
    let refs = temp.write(
        "refs.jsonl",
        "{\"id\":\"r\",\"group\":\"g\",\"stratum\":\"s\",\"answer\":\"1\",\"answer_kind\":\"scalar\",\"steps\":{\"tuple\":\"(1, 2)\",\"set\":\"{}\",\"matrix\":\"[[1]]\"},\"cluster\":\"c\"}\n",
    );
    let preds = temp.write("preds.jsonl", "");
    let dataset = model::load(OsString::from(refs), OsString::from(preds)).unwrap();
    assert_eq!(dataset.references[0].steps["tuple"].answer_kind, "pair");
    assert_eq!(dataset.references[0].steps["set"].answer_kind, "set");
    assert_eq!(dataset.references[0].steps["matrix"].answer_kind, "matrix");
}

#[test]
fn missing_truncated_malformed_and_wrong_predictions_fail_closed() {
    let references = vec![
        reference("missing", "1", AnswerKind::Scalar, "missing", None),
        reference("truncated", "1", AnswerKind::Scalar, "truncated", None),
        reference("malformed", "1", AnswerKind::Scalar, "malformed", None),
        reference("wrong", "1", AnswerKind::Scalar, "wrong", None),
    ];
    let predictions = BTreeMap::from([
        (
            "truncated".to_owned(),
            prediction("truncated", "Answer: 1", true),
        ),
        (
            "malformed".to_owned(),
            prediction("malformed", "Step x: 1\nStep x: 1\nAnswer: 1", false),
        ),
        ("wrong".to_owned(), prediction("wrong", "Answer: 2", false)),
    ]);
    let report = report_value(Dataset {
        references,
        predictions,
    });
    assert_eq!(report["correct"], 0);
    assert_eq!(report["outcomes"]["missing"], 1);
    assert_eq!(report["outcomes"]["truncated"], 1);
    assert_eq!(report["outcomes"]["malformed"], 1);
    assert_eq!(report["outcomes"]["incorrect"], 1);
}

#[test]
fn missing_answer_marker_does_not_fall_back_to_last_line() {
    let data = Dataset {
        references: vec![reference("r", "42", AnswerKind::Scalar, "r", None)],
        predictions: BTreeMap::from([("r".to_owned(), prediction("r", "42", false))]),
    };
    let report = report_value(data);
    assert_eq!(report["correct"], 0);
    assert_eq!(report["outcomes"]["missing_answer"], 1);
}

#[test]
fn counterfactual_both_correct_and_model_relation_are_separate() {
    let references = vec![
        reference("base", "1", AnswerKind::Scalar, "pair", Some(Variant::Base)),
        reference(
            "sensitivity",
            "2",
            AnswerKind::Scalar,
            "pair",
            Some(Variant::Sensitivity),
        ),
        reference(
            "invariance",
            "1",
            AnswerKind::Scalar,
            "pair",
            Some(Variant::Invariance),
        ),
    ];
    let predictions = BTreeMap::from([
        ("base".to_owned(), prediction("base", "Answer: 1", false)),
        (
            "sensitivity".to_owned(),
            prediction("sensitivity", "Answer: 3", false),
        ),
        (
            "invariance".to_owned(),
            prediction("invariance", "Answer: 1.0", false),
        ),
    ]);
    let report = report_value(Dataset {
        references,
        predictions,
    });
    let pairs = &report["counterfactual_pairs"];
    assert_eq!(pairs["valid_pairs"], 2);
    assert_eq!(pairs["sensitivity"]["both_correct"]["count"], 0);
    assert_eq!(pairs["sensitivity"]["model_relation"]["conforming"], 1);
    assert_eq!(pairs["sensitivity"]["model_relation"]["evaluable"], 1);
    assert_eq!(pairs["invariance"]["both_correct"]["count"], 1);
    assert_eq!(pairs["invariance"]["model_relation"]["conforming"], 1);
}

#[test]
fn invalid_counterfactual_reference_relation_is_excluded() {
    let references = vec![
        reference("base", "1", AnswerKind::Scalar, "pair", Some(Variant::Base)),
        reference(
            "should-change",
            "1.0",
            AnswerKind::Scalar,
            "pair",
            Some(Variant::Sensitivity),
        ),
    ];
    let report = report_value(Dataset {
        references,
        predictions: BTreeMap::new(),
    });
    assert_eq!(report["counterfactual_pairs"]["valid_pairs"], 0);
    assert_eq!(report["counterfactual_pairs"]["invalid_pairs"], 1);
}

#[test]
fn jsonl_rejects_duplicate_ids_and_duplicate_step_object_keys() {
    let temp = TempFiles::new();
    let refs = temp.write(
        "refs.jsonl",
        "{\"id\":\"r\",\"group\":\"g\",\"stratum\":\"s\",\"answer\":\"1\",\"answer_kind\":\"scalar\",\"steps\":{\"a\":\"1\",\"a\":\"2\"},\"cluster\":\"c\"}\n",
    );
    let preds = temp.write("preds.jsonl", "");
    let error = model::load(OsString::from(refs), OsString::from(preds)).unwrap_err();
    assert!(error.contains("duplicate steps key"));

    let refs = temp.write(
        "duplicate-refs.jsonl",
        concat!(
            "{\"id\":\"r\",\"group\":\"g\",\"stratum\":\"s\",\"answer\":\"1\",\"answer_kind\":\"scalar\",\"steps\":{},\"cluster\":\"c\"}\n",
            "{\"id\":\"r\",\"group\":\"g\",\"stratum\":\"s\",\"answer\":\"1\",\"answer_kind\":\"scalar\",\"steps\":{},\"cluster\":\"c2\"}\n"
        ),
    );
    let preds = temp.write("empty-preds.jsonl", "");
    let error = model::load(OsString::from(refs), OsString::from(preds)).unwrap_err();
    assert!(error.contains("duplicate reference id"));
}

#[test]
fn jsonl_rejects_duplicate_prediction_ids_unknown_ids_and_duplicate_alternatives() {
    let temp = TempFiles::new();
    let refs = temp.write(
        "refs.jsonl",
        "{\"id\":\"r\",\"group\":\"g\",\"stratum\":\"s\",\"answer\":\"1\",\"answer_kind\":\"scalar\",\"steps\":{},\"cluster\":\"c\"}\n",
    );
    let preds = temp.write(
        "duplicate-preds.jsonl",
        "{\"id\":\"r\",\"output\":\"Answer: 1\"}\n{\"id\":\"r\",\"output\":\"Answer: 1\"}\n",
    );
    assert!(
        model::load(OsString::from(refs.clone()), OsString::from(preds))
            .unwrap_err()
            .contains("duplicate prediction id")
    );

    let preds = temp.write(
        "unknown-preds.jsonl",
        "{\"id\":\"unknown\",\"output\":\"Answer: 1\"}\n",
    );
    assert!(
        model::load(OsString::from(refs.clone()), OsString::from(preds))
            .unwrap_err()
            .contains("has no reference")
    );

    let refs = temp.write(
        "duplicate-answers.jsonl",
        "{\"id\":\"r\",\"group\":\"g\",\"stratum\":\"s\",\"answer\":\"1\",\"answer_kind\":\"scalar\",\"steps\":{},\"cluster\":\"c\",\"accepted_answers\":[\"1\"]}\n",
    );
    let preds = temp.write("empty-preds-2.jsonl", "");
    assert!(
        model::load(OsString::from(refs), OsString::from(preds))
            .unwrap_err()
            .contains("duplicate accepted answer")
    );
}

#[test]
fn group_and_stratum_buckets_include_unpredicted_reference_rows() {
    let first = reference("a", "1", AnswerKind::Scalar, "a", None);
    let mut second = reference("b", "2", AnswerKind::Scalar, "b", None);
    second.group = "other".to_owned();
    second.stratum = "hard".to_owned();
    let report = report_value(Dataset {
        references: vec![first, second],
        predictions: BTreeMap::from([("a".to_owned(), prediction("a", "Answer: 1", false))]),
    });
    assert_eq!(report["by_group"]["g"]["total"], 1);
    assert_eq!(report["by_group"]["other"]["total"], 1);
    assert_eq!(report["by_stratum"]["hard"]["correct"], 0);
}
