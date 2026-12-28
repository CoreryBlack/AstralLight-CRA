use crate::math;
use crate::model::{Dataset, Reference, StepValue, Variant};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
struct Bucket {
    total: u64,
    exact_matches: u64,
    normalized_matches: u64,
    correct: u64,
    outcomes: BTreeMap<String, u64>,
}

impl Bucket {
    fn add(&mut self, outcome: &str, exact: bool, normalized: bool) {
        self.total += 1;
        self.exact_matches += u64::from(exact);
        self.normalized_matches += u64::from(normalized);
        self.correct += u64::from(exact || normalized);
        *self.outcomes.entry(outcome.to_owned()).or_default() += 1;
    }

    fn report(&self) -> Value {
        json!({
            "correct": self.correct,
            "total": self.total,
            "accuracy": rate(self.correct, self.total),
            "exact_matches": self.exact_matches,
            "normalized_matches": self.normalized_matches,
            "outcomes": self.outcomes,
        })
    }
}

#[derive(Default)]
struct StepBucket {
    total: u64,
    provided: u64,
    exact_matches: u64,
    normalized_matches: u64,
    answer_kinds: BTreeMap<String, u64>,
}

impl StepBucket {
    fn add(&mut self, candidate: Option<&str>, expected: &StepValue) {
        self.total += 1;
        *self
            .answer_kinds
            .entry(expected.answer_kind.clone())
            .or_default() += 1;
        let Some(candidate) = candidate else { return };
        self.provided += 1;
        let exact = candidate.trim() == expected.text.trim();
        let normalized = math::normalize(&expected.answer_kind, candidate)
            .ok()
            .zip(math::normalize(&expected.answer_kind, &expected.text).ok())
            .is_some_and(|(left, right)| left == right);
        self.exact_matches += u64::from(exact);
        self.normalized_matches += u64::from(normalized);
    }

    fn report(&self) -> Value {
        json!({
            "correct": self.normalized_matches,
            "total": self.total,
            "provided": self.provided,
            "exact_matches": self.exact_matches,
            "normalized_matches": self.normalized_matches,
            "answer_kinds": self.answer_kinds,
            "accuracy": rate(self.normalized_matches, self.total),
        })
    }
}

pub(super) struct Extracted {
    pub(super) answer: Option<String>,
    pub(super) steps: BTreeMap<String, String>,
    pub(super) malformed: Option<String>,
}

pub(super) fn extract(output: &str) -> Extracted {
    if output.len() > 65_536 {
        return Extracted {
            answer: None,
            steps: BTreeMap::new(),
            malformed: Some("output exceeds 65536 bytes".to_owned()),
        };
    }
    let mut answer = None;
    let mut steps = BTreeMap::new();
    for (line_number, line) in output.lines().enumerate() {
        let line = line.trim();
        if let Some(payload) = line.strip_prefix("Answer:") {
            answer = Some(payload.trim().to_owned());
            continue;
        }
        if line == "Answer" || line.starts_with("Answer ") || line.starts_with("Answer\t") {
            return Extracted {
                answer,
                steps,
                malformed: Some(format!(
                    "malformed Answer marker on line {}",
                    line_number + 1
                )),
            };
        }
        if let Some(rest) = line.strip_prefix("Step ") {
            let Some((label, value)) = rest.split_once(':') else {
                return Extracted {
                    answer,
                    steps,
                    malformed: Some(format!("malformed Step marker on line {}", line_number + 1)),
                };
            };
            let label = label.trim();
            let value = value.trim();
            if label.is_empty()
                || !label
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
                || value.is_empty()
            {
                return Extracted {
                    answer,
                    steps,
                    malformed: Some(format!("malformed Step record on line {}", line_number + 1)),
                };
            }
            if steps.insert(label.to_owned(), value.to_owned()).is_some() {
                return Extracted {
                    answer,
                    steps,
                    malformed: Some(format!("duplicate Step label '{label}'")),
                };
            }
            continue;
        }
        if line == "Step" || line.starts_with("Step:") || line.starts_with("Step\t") {
            return Extracted {
                answer,
                steps,
                malformed: Some(format!("malformed Step marker on line {}", line_number + 1)),
            };
        }
    }
    Extracted {
        answer,
        steps,
        malformed: None,
    }
}

#[derive(Clone)]
struct ItemResult {
    outcome: String,
    exact_match: bool,
    normalized_match: bool,
    signature: Option<String>,
    reason: Option<String>,
}

fn accepted_match(
    reference: &Reference,
    candidate: &str,
) -> (bool, bool, Option<String>, Option<String>) {
    let exact = reference
        .accepted_answers
        .iter()
        .any(|accepted| accepted.text == candidate.trim());
    match math::normalize(reference.answer_kind.as_str(), candidate) {
        Ok(signature) => {
            let normalized = reference
                .accepted_answers
                .iter()
                .any(|accepted| accepted.signature == signature);
            (exact, normalized, Some(signature), None)
        }
        Err(error) => (exact, false, None, Some(error)),
    }
}

fn item_result(
    reference: &Reference,
    prediction: Option<&crate::model::Prediction>,
) -> (ItemResult, BTreeMap<String, String>) {
    let Some(prediction) = prediction else {
        return (
            ItemResult {
                outcome: "missing".to_owned(),
                exact_match: false,
                normalized_match: false,
                signature: None,
                reason: Some("no prediction row".to_owned()),
            },
            BTreeMap::new(),
        );
    };
    if prediction.truncated {
        return (
            ItemResult {
                outcome: "truncated".to_owned(),
                exact_match: false,
                normalized_match: false,
                signature: None,
                reason: Some("prediction marked truncated".to_owned()),
            },
            BTreeMap::new(),
        );
    }
    let extracted = extract(&prediction.output);
    if let Some(reason) = extracted.malformed {
        return (
            ItemResult {
                outcome: "malformed".to_owned(),
                exact_match: false,
                normalized_match: false,
                signature: None,
                reason: Some(reason),
            },
            BTreeMap::new(),
        );
    }
    let Some(answer) = extracted.answer else {
        return (
            ItemResult {
                outcome: "missing_answer".to_owned(),
                exact_match: false,
                normalized_match: false,
                signature: None,
                reason: Some("no Answer: line".to_owned()),
            },
            extracted.steps,
        );
    };
    if answer.is_empty() {
        return (
            ItemResult {
                outcome: "malformed".to_owned(),
                exact_match: false,
                normalized_match: false,
                signature: None,
                reason: Some("empty Answer: payload".to_owned()),
            },
            extracted.steps,
        );
    }
    let (exact, normalized, signature, parse_error) = accepted_match(reference, &answer);
    let outcome = if exact {
        "exact_correct"
    } else if normalized {
        "normalized_correct"
    } else if parse_error.is_some() {
        "malformed"
    } else {
        "incorrect"
    };
    (
        ItemResult {
            outcome: outcome.to_owned(),
            exact_match: exact,
            normalized_match: normalized,
            signature,
            reason: parse_error,
        },
        extracted.steps,
    )
}

#[derive(Clone, Copy)]
struct RelationPair {
    base: usize,
    changed: usize,
    variant: Variant,
}

#[derive(Default)]
struct PairMetric {
    pairs: u64,
    both_correct: u64,
    relation_evaluable: u64,
    relation_conforming: u64,
}

impl PairMetric {
    fn report(&self) -> Value {
        json!({
            "pairs": self.pairs,
            "both_correct": {
                "count": self.both_correct,
                "total": self.pairs,
                "rate": rate(self.both_correct, self.pairs),
            },
            "model_relation": {
                "conforming": self.relation_conforming,
                "evaluable": self.relation_evaluable,
                "rate": rate(self.relation_conforming, self.relation_evaluable),
            }
        })
    }
}

fn validate_pairs(references: &[Reference]) -> (Vec<RelationPair>, u64, u64) {
    let mut clusters = BTreeMap::<&str, Vec<usize>>::new();
    for (index, reference) in references.iter().enumerate() {
        clusters.entry(&reference.cluster).or_default().push(index);
    }
    let mut pairs = Vec::new();
    let mut invalid_clusters = 0;
    let mut invalid_pairs = 0;
    for members in clusters.values() {
        if members
            .iter()
            .all(|index| references[*index].variant.is_none())
        {
            continue;
        }
        let base_members = members
            .iter()
            .copied()
            .filter(|index| references[*index].variant == Some(Variant::Base))
            .collect::<Vec<_>>();
        let sensitivity_members = members
            .iter()
            .copied()
            .filter(|index| references[*index].variant == Some(Variant::Sensitivity))
            .collect::<Vec<_>>();
        let invariance_members = members
            .iter()
            .copied()
            .filter(|index| references[*index].variant == Some(Variant::Invariance))
            .collect::<Vec<_>>();
        let untyped_members = members
            .iter()
            .filter(|index| references[**index].variant.is_none())
            .count();
        if base_members.len() != 1
            || sensitivity_members.len() > 1
            || invariance_members.len() > 1
            || untyped_members > 0
        {
            invalid_clusters += 1;
            continue;
        }
        let base = base_members[0];
        for (changed_members, variant) in [
            (&sensitivity_members, Variant::Sensitivity),
            (&invariance_members, Variant::Invariance),
        ] {
            let Some(&changed) = changed_members.first() else {
                continue;
            };
            let base_reference = &references[base];
            let changed_reference = &references[changed];
            if base_reference.group != changed_reference.group
                || base_reference.stratum != changed_reference.stratum
                || base_reference.answer_kind != changed_reference.answer_kind
            {
                invalid_pairs += 1;
                continue;
            }
            let base_signatures = base_reference
                .accepted_answers
                .iter()
                .map(|answer| answer.signature.as_str())
                .collect::<BTreeSet<_>>();
            let changed_signatures = changed_reference
                .accepted_answers
                .iter()
                .map(|answer| answer.signature.as_str())
                .collect::<BTreeSet<_>>();
            let overlaps = base_signatures
                .iter()
                .any(|signature| changed_signatures.contains(signature));
            let reference_relation_valid = match variant {
                Variant::Sensitivity => !overlaps,
                Variant::Invariance => overlaps,
                Variant::Base => false,
            };
            if reference_relation_valid {
                pairs.push(RelationPair {
                    base,
                    changed,
                    variant,
                });
            } else {
                invalid_pairs += 1;
            }
        }
    }
    (pairs, invalid_clusters, invalid_pairs)
}

pub fn score(dataset: Dataset) -> Result<Value, String> {
    let references = dataset.references;
    let predictions = dataset.predictions;
    let mut outcomes = BTreeMap::<String, u64>::new();
    let mut total = Bucket::default();
    let mut by_group = BTreeMap::<String, Bucket>::new();
    let mut by_stratum = BTreeMap::<String, Bucket>::new();
    let mut step_by_label = BTreeMap::<String, StepBucket>::new();
    let mut step_by_group = BTreeMap::<String, BTreeMap<String, StepBucket>>::new();
    let mut step_by_stratum = BTreeMap::<String, BTreeMap<String, StepBucket>>::new();
    let mut results = Vec::with_capacity(references.len());
    let mut item_reports = Vec::with_capacity(references.len());

    for reference in &references {
        let prediction = predictions.get(&reference.id);
        let (result, predicted_steps) = item_result(reference, prediction);
        *outcomes.entry(result.outcome.clone()).or_default() += 1;
        total.add(&result.outcome, result.exact_match, result.normalized_match);
        by_group.entry(reference.group.clone()).or_default().add(
            &result.outcome,
            result.exact_match,
            result.normalized_match,
        );
        by_stratum
            .entry(reference.stratum.clone())
            .or_default()
            .add(&result.outcome, result.exact_match, result.normalized_match);

        let can_score_steps = prediction.is_some_and(|row| !row.truncated)
            && !matches!(result.outcome.as_str(), "malformed" | "truncated");
        let mut item_step_matches = BTreeMap::new();
        for (label, expected) in &reference.steps {
            let candidate = can_score_steps
                .then(|| predicted_steps.get(label).map(String::as_str))
                .flatten();
            let bucket = step_by_label.entry(label.clone()).or_default();
            bucket.add(candidate, expected);
            step_by_group
                .entry(reference.group.clone())
                .or_default()
                .entry(label.clone())
                .or_default()
                .add(candidate, expected);
            step_by_stratum
                .entry(reference.stratum.clone())
                .or_default()
                .entry(label.clone())
                .or_default()
                .add(candidate, expected);
            let exact = candidate.is_some_and(|value| value.trim() == expected.text.trim());
            let normalized = candidate
                .and_then(|value| math::normalize(&expected.answer_kind, value).ok())
                .zip(math::normalize(&expected.answer_kind, &expected.text).ok())
                .is_some_and(|(left, right)| left == right);
            item_step_matches.insert(
                label.clone(),
                json!({
                    "answer_kind": expected.answer_kind,
                    "provided": candidate.is_some(),
                    "exact_match": exact,
                    "normalized_match": normalized,
                }),
            );
        }
        item_reports.push(json!({
            "id": reference.id,
            "outcome": result.outcome,
            "exact_match": result.exact_match,
            "normalized_match": result.normalized_match,
            "correct": result.exact_match || result.normalized_match,
            "reason": result.reason,
            "steps": item_step_matches,
        }));
        results.push(result);
    }

    let (pairs, invalid_clusters, invalid_pairs) = validate_pairs(&references);
    let mut sensitivity = PairMetric::default();
    let mut invariance = PairMetric::default();
    for pair in &pairs {
        let metric = match pair.variant {
            Variant::Sensitivity => &mut sensitivity,
            Variant::Invariance => &mut invariance,
            Variant::Base => continue,
        };
        metric.pairs += 1;
        let base_result = &results[pair.base];
        let changed_result = &results[pair.changed];
        metric.both_correct += u64::from(
            (base_result.exact_match || base_result.normalized_match)
                && (changed_result.exact_match || changed_result.normalized_match),
        );
        if let (Some(base_signature), Some(changed_signature)) =
            (&base_result.signature, &changed_result.signature)
        {
            metric.relation_evaluable += 1;
            let conforming = match pair.variant {
                Variant::Sensitivity => base_signature != changed_signature,
                Variant::Invariance => base_signature == changed_signature,
                Variant::Base => false,
            };
            metric.relation_conforming += u64::from(conforming);
        }
    }

    let map_report = |buckets: &BTreeMap<String, Bucket>| {
        buckets
            .iter()
            .map(|(name, bucket)| (name.clone(), bucket.report()))
            .collect::<BTreeMap<_, _>>()
    };
    let step_map_report = |buckets: &BTreeMap<String, BTreeMap<String, StepBucket>>| {
        buckets
            .iter()
            .map(|(name, labels)| {
                (
                    name.clone(),
                    labels
                        .iter()
                        .map(|(label, bucket)| (label.clone(), bucket.report()))
                        .collect::<BTreeMap<_, _>>(),
                )
            })
            .collect::<BTreeMap<_, _>>()
    };
    let step_by_label_report = step_by_label
        .iter()
        .map(|(label, bucket)| (label.clone(), bucket.report()))
        .collect::<BTreeMap<_, _>>();
    let accepted_answer_count: usize = references
        .iter()
        .map(|reference| reference.accepted_answers.len())
        .sum();
    let report = json!({
        "schema": "cra-hv2-score-v1",
        "status": "complete",
        "references": references.len(),
        "predictions": predictions.len(),
        "accepted_answers": accepted_answer_count,
        "outcomes": outcomes,
        "exact_matches": total.exact_matches,
        "normalized_matches": total.normalized_matches,
        "correct": total.correct,
        "accuracy": rate(total.correct, total.total),
        "by_group": map_report(&by_group),
        "by_stratum": map_report(&by_stratum),
        "items": item_reports,
        "steps": {
            "by_label": step_by_label_report,
            "by_group": step_map_report(&step_by_group),
            "by_stratum": step_map_report(&step_by_stratum),
            "note": "expected labels are scored independently; step correctness does not gate final-answer correctness"
        },
        "counterfactual_pairs": {
            "valid_pairs": pairs.len(),
            "invalid_clusters": invalid_clusters,
            "invalid_pairs": invalid_pairs,
            "sensitivity": sensitivity.report(),
            "invariance": invariance.report(),
            "note": "both_correct and model_relation are independent metrics; pair members are clustered"
        },
        "teacher_forced_loss": {
            "status": "NOT_RUN",
            "value": Value::Null,
            "reason": "hv2-score evaluates references and generated text only"
        },
        "parser": {
            "answer_kinds": ["scalar", "pair", "set", "matrix", "formal_expression"],
            "expression_grammar": "sum := product (('+' | '-') product)*; product := unary (('*' | '/') unary)*; unary := ('+' | '-') unary | power; power := atom ['^' unsigned_integer_literal]; atom := decimal_or_integer | ASCII_identifier | '(' sum ')'. Implicit multiplication is unsupported.",
            "formal_domain": "bounded rational-coefficient multivariate polynomials; division is allowed only by a nonzero constant expression; powers are integers 0..=8; no rational functions, functions, radicals, equations, or inequalities",
            "limits": {
                "expression_bytes": 4096,
                "tokens": 512,
                "terms": 256,
                "nesting": 64,
                "identifier_bytes": 32,
                "decimal_places": 18,
                "total_degree": 24,
                "numeric_domain": "checked signed i128 numerators and positive i128 denominators"
            },
            "pair_grammar": "two comma-separated expressions, optionally enclosed in parentheses; order is significant",
            "set_grammar": "comma-separated expressions enclosed in braces; order is ignored; empty {} is valid; duplicate equivalent members are malformed",
            "matrix_grammar": "rectangular rows of comma-separated expressions, e.g. [[1,2],[3,4]]; dimensions and row/column order are significant; [] is 0x0",
            "extraction": "For each prediction, parse unique lines beginning 'Step <id>:' and use the payload of the last trimmed line beginning exactly 'Answer:'. No unmarked-line fallback. Missing answer, malformed protocol, and explicit truncation are unscorable and incorrect.",
            "accepted_answers": "The reference answer plus optional accepted_answers strings are valid outcomes; exact text and normalized signatures are compared independently.",
            "step_syntax": "Reference steps maps ASCII labels [A-Za-z0-9_.-]+ to strings; expected kind is inferred once from the reference value: braces=set, brackets=matrix, a parenthesized two-component tuple=ordered pair, otherwise numeric expression=scalar and symbolic polynomial=formal_expression. The candidate uses exactly the inferred kind. Output lines use Step <id>: <value>.",
            "counterfactual_validation": "Each paired cluster requires one base and at most one sensitivity and invariance member, with matching group, stratum, and answer_kind. Sensitivity reference accepted-answer signature sets must be disjoint; invariance sets must intersect. Invalid pairs/clusters are excluded.",
            "exact_match": "trimmed extracted payload equals a trimmed accepted answer string",
            "normalized_match": "the answer-kind-specific canonical value is equal"
        }
    });
    Ok(report)
}

fn rate(count: u64, total: u64) -> f64 {
    if total == 0 {
        0.0
    } else {
        count as f64 / total as f64
    }
}
