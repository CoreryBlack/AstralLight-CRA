use crate::Sections;
use crate::catalog::{Spec, Structure};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};

pub type Counts = BTreeMap<String, usize>;
type Answers = HashMap<String, usize>;

fn count(map: &mut Counts, key: impl Into<String>) {
    *map.entry(key.into()).or_default() += 1;
}

pub fn bump(map: &mut Answers, key: &str) {
    if let Some(n) = map.get_mut(key) {
        *n += 1;
    } else {
        map.insert(key.to_owned(), 1);
    }
}

fn sorted(answers: &Answers) -> Vec<(&str, usize)> {
    let mut pairs: Vec<_> = answers.iter().map(|(a, &n)| (a.as_str(), n)).collect();
    pairs.sort_unstable_by(|(a, n), (b, m)| m.cmp(n).then(a.cmp(b)));
    pairs
}

fn modes(groups: &HashMap<String, Answers>) -> HashMap<String, String> {
    groups
        .iter()
        .filter_map(|(key, values)| mode(values).map(|(a, _)| (key.clone(), a.into())))
        .collect()
}

fn mode(answers: &Answers) -> Option<(&str, usize)> {
    answers
        .iter()
        .map(|(a, &n)| (a.as_str(), n))
        .max_by(|(a, n), (b, m)| n.cmp(m).then(b.cmp(a)))
}

fn answer_profile(answers: &Answers, top: usize) -> Value {
    let total: usize = answers.values().sum();
    let mut histogram = BTreeMap::<usize, usize>::new();
    let mut entropy_bits = 0.0;
    for &n in answers.values() {
        *histogram.entry(n).or_default() += 1;
    }
    for (&n, &labels) in &histogram {
        let p = n as f64 / total as f64;
        entropy_bits -= labels as f64 * p * p.log2();
    }
    let tops: Vec<_> = sorted(answers)
        .into_iter()
        .take(top)
        .map(|(answer, rows)| json!({"answer": answer, "rows": rows}))
        .collect();
    json!({"rows": total, "distinct_labels": answers.len(), "entropy_bits": entropy_bits,
        "histogram_rows_per_answer_to_distinct_labels": histogram, "tops": tops})
}

pub fn normalize(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

// ASCII signed integer runs. An attached minus belongs to the literal, a spaced operator does not.
fn number_bounds(s: &str) -> impl Iterator<Item = (usize, usize)> + '_ {
    let b = s.as_bytes();
    let mut i = 0;
    std::iter::from_fn(move || {
        while i < b.len()
            && !(b[i].is_ascii_digit()
                || b[i] == b'-' && b.get(i + 1).is_some_and(u8::is_ascii_digit))
        {
            i += 1;
        }
        if i == b.len() {
            return None;
        }
        let start = i;
        i += 1;
        while b.get(i).is_some_and(u8::is_ascii_digit) {
            i += 1;
        }
        Some((start, i))
    })
}

pub fn numbers(s: &str) -> impl DoubleEndedIterator<Item = &str> {
    number_bounds(s)
        .map(|(a, b)| &s[a..b])
        .collect::<Vec<_>>()
        .into_iter()
}

pub fn mask(s: &str) -> String {
    let mut out = String::new();
    let mut i = 0;
    for (a, b) in number_bounds(s) {
        out.push_str(&s[i..a]);
        out.push('#');
        i = b;
    }
    out.push_str(&s[i..]);
    out
}

pub fn answer_parts(answer: &str) -> (&str, Vec<&str>) {
    let parts: Vec<_> = answer.split(", ").collect();
    match parts.as_slice() {
        [a] if a.contains('/') => ("fraction", parts),
        [_] => ("integer", parts),
        ["yes" | "no", _] => ("decision-integer", parts),
        ["yes" | "no", _, _] => ("decision-pair", parts),
        [_, _] => ("integer-pair", parts),
        _ => ("other", parts),
    }
}

fn sign(value: i64) -> &'static str {
    match value.cmp(&0) {
        std::cmp::Ordering::Less => "negative",
        std::cmp::Ordering::Equal => "zero",
        std::cmp::Ordering::Greater => "positive",
    }
}

#[derive(Default)]
pub struct CaseStats {
    rows: usize,
    answers: Answers,
    lengths: BTreeMap<&'static str, BTreeMap<usize, usize>>,
    labels: Counts,
    positions: BTreeMap<String, Counts>,
    levels: Counts,
    numbered_steps: Counts,
    dependency_depth: Counts,
    shapes: HashMap<String, Answers>,
    worked_shapes: Counts,
    signatures: Counts,
    slots: Vec<HashSet<i64>>,
    conditions: BTreeMap<String, Counts>,
}

impl CaseStats {
    pub fn observe(
        &mut self,
        text: &Sections<'_>,
        full_bytes: usize,
        level: u8,
        structure: &Structure,
        shape: &str,
        worked_shape: &str,
    ) {
        self.rows += 1;
        bump(&mut self.answers, text.answer);
        let (kind, parts) = answer_parts(text.answer);
        count(&mut self.labels, kind);
        if kind == "decision-integer" {
            count(&mut self.labels, parts[0]);
        }
        let prompt_bank: Vec<_> = numbers(text.prompt).collect();
        for (i, part) in parts.into_iter().enumerate() {
            let position = format!("{kind}/{}", i + 1);
            let counts = self.positions.entry(position).or_default();
            let kind = if let Ok(v) = part.parse::<i64>() {
                sign(v)
            } else if part.starts_with('-') && kind == "fraction" {
                "negative-fraction"
            } else if kind == "fraction" {
                "positive-fraction"
            } else {
                part
            };
            count(counts, kind);
            count(
                counts,
                if prompt_bank.contains(&part) {
                    "visible_as_literal"
                } else {
                    "not_visible_as_literal"
                },
            );
            for (j, _) in prompt_bank
                .iter()
                .enumerate()
                .filter(|(_, literal)| **literal == part)
            {
                count(
                    counts,
                    format!("exact_match_prompt_literal_position_{}", j + 1),
                );
            }
        }
        for (name, length) in [
            ("prompt_utf8_bytes", text.prompt.len()),
            ("solution_utf8_bytes", text.solution.len()),
            ("answer_utf8_bytes", text.answer.len()),
            ("full_utf8_bytes", full_bytes),
            ("full_whitespace_terms", text.whitespace_terms),
        ] {
            *self
                .lengths
                .entry(name)
                .or_default()
                .entry(length)
                .or_default() += 1;
        }
        count(&mut self.levels, level.to_string());
        count(&mut self.numbered_steps, text.steps.len().to_string());
        count(&mut self.dependency_depth, structure.depth.to_string());
        count(&mut self.signatures, &structure.signature);
        if let Some(answers) = self.shapes.get_mut(shape) {
            bump(answers, text.answer);
        } else {
            self.shapes.insert(
                shape.to_owned(),
                HashMap::from([(text.answer.to_owned(), 1)]),
            );
        }
        if let Some(n) = self.worked_shapes.get_mut(worked_shape) {
            *n += 1;
        } else {
            count(&mut self.worked_shapes, worked_shape);
        }
    }

    pub fn parameters(&mut self, spec: &Spec, args: &[i64], answer: &str, level: u8) {
        self.slots.resize_with(args.len(), HashSet::new);
        for (set, &arg) in self.slots.iter_mut().zip(args) {
            set.insert(arg);
        }
        match spec.family {
            "repair-linear-proposal" => {
                let decision = answer
                    .split_once(", ")
                    .map_or("missing", |(label, _)| label);
                for (feature, value) in [
                    ("proposal_minus_indexed_x", (args[3] - args[2]).to_string()),
                    ("proposal_sign", sign(args[3]).into()),
                    ("offset_sign", sign(args[1]).into()),
                ] {
                    count(
                        self.conditions.entry(feature.into()).or_default(),
                        format!("{value}/{decision}"),
                    );
                }
            }
            "definite-integral" => count(
                self.conditions
                    .entry("level_by_answer_form".into())
                    .or_default(),
                format!("L{level}/{}", answer_parts(answer).0),
            ),
            "integer-inequality-count" => count(
                self.conditions
                    .entry("interval_cardinality_class".into())
                    .or_default(),
                match answer {
                    "0" => "empty",
                    "1" => "singleton",
                    _ => "multiple",
                },
            ),
            "series-then-remainder" => count(
                self.conditions
                    .entry("label_zero_vs_nonzero".into())
                    .or_default(),
                if answer == "0" { "zero" } else { "nonzero" },
            ),
            _ => (),
        }
    }

    pub fn json(&self, spec: Option<&Spec>) -> Value {
        let mut surface_groups: Vec<_> = self
            .shapes
            .iter()
            .map(|(shape, labels)| {
                let rows: usize = labels.values().sum();
                (
                    shape,
                    rows,
                    labels.len(),
                    mode(labels).map_or(0, |(_, n)| n),
                )
            })
            .collect();
        surface_groups.sort_unstable_by(|(a, n, ..), (b, m, ..)| m.cmp(n).then(a.cmp(b)));
        let distinct_surfaces = surface_groups.len();
        let multiple_label_rows: usize =
            surface_groups.iter().filter(|s| s.2 > 1).map(|s| s.1).sum();
        let modal_correct: usize = surface_groups.iter().map(|s| s.3).sum();
        let tops: Vec<_> = surface_groups.iter().take(if spec.is_some() { 4 } else { 10 }).map(|(shape, rows, distinct, mode)| json!({"masked_prompt": shape, "rows": rows, "distinct_answers": distinct, "modal_rows": mode})).collect();
        let lengths: BTreeMap<_, _> = self.lengths.iter().map(|(name, hist)| {
            let rank = |p: usize| {
                let mut cumulative = 0;
                hist.iter().find_map(|(&length, &n)| { cumulative += n; (cumulative >= (self.rows * p).div_ceil(100)).then_some(length) })
            };
            let sum: usize = hist.iter().map(|(length, n)| length * n).sum();
            let mut bins = BTreeMap::<usize, usize>::new();
            if spec.is_none() { for (&length, &n) in hist { *bins.entry(length / 25 * 25).or_default() += n; } }
            (*name, json!({"min": hist.keys().next(), "mean": sum as f64 / self.rows as f64, "p50": rank(50), "p90": rank(90), "p99": rank(99), "max": hist.keys().next_back(), "aggregate_histogram_bin_width_25": bins}))
        }).collect();
        let slots: BTreeMap<_,_> = spec.into_iter().flat_map(|s| s.slots.iter().zip(&self.slots)).map(|(&name, set)| (name, json!({"distinct": set.len(), "min": set.iter().min(), "max": set.iter().max()}))).collect();
        json!({"rows": self.rows, "reviewed_task_signatures": self.signatures,
            "level_counts": self.levels, "numbered_step_counts": self.numbered_steps, "worked_answer_dependency_depth_counts": self.dependency_depth,
            "lengths": lengths, "answer_forms_and_decision_labels": self.labels, "answer_conditions": self.conditions, "answer_component_positions": self.positions,
            "answers": answer_profile(&self.answers, if spec.is_some() { 5 } else { 20 }), "indexed_parameter_support": slots,
            "prompt_surface_diversity": {"unique": distinct_surfaces, "repeat_rows_beyond_first": self.rows - distinct_surfaces,
                "shapes_with_multiple_labels": surface_groups.iter().filter(|s| s.2 > 1).count(), "rows_in_multiple_label_shapes": multiple_label_rows,
                "in_sample_shape_mode_correct": modal_correct, "most_frequent": tops},
            "worked_surface_diversity": {"unique": self.worked_shapes.len(), "repeat_rows_beyond_first": self.rows - self.worked_shapes.len()}})
    }
}

#[derive(Default)]
pub struct BaselineFit {
    global: Answers,
    family: HashMap<String, Answers>,
    shape: HashMap<String, Answers>,
    decision: Answers,
    copy_by_shape: HashMap<String, Vec<usize>>,
}

impl BaselineFit {
    pub fn observe(&mut self, family: &str, shape: &str, prompt: &str, answer: &str) {
        let counts = self.copy_by_shape.entry(shape.to_owned()).or_default();
        for (i, literal) in numbers(prompt).enumerate() {
            if i == counts.len() {
                counts.push(0);
            }
            if literal == answer {
                counts[i] += 1;
            }
        }
        bump(&mut self.global, answer);
        bump(self.family.entry(family.to_owned()).or_default(), answer);
        bump(self.shape.entry(shape.to_owned()).or_default(), answer);
        if let Some((label @ ("yes" | "no"), _)) = answer.split_once(", ") {
            bump(&mut self.decision, label);
        }
    }
    pub fn freeze(&self) -> BaselineModel {
        BaselineModel {
            global: mode(&self.global).unwrap().0.into(),
            family: modes(&self.family),
            shape: modes(&self.shape),
            decision: mode(&self.decision).unwrap().0.into(),
            copy_by_shape: self
                .copy_by_shape
                .iter()
                .filter_map(|(shape, counts)| {
                    let (i, &n) = counts
                        .iter()
                        .enumerate()
                        .max_by_key(|&(i, &n)| (n, std::cmp::Reverse(i)))?;
                    (n > 0).then(|| (shape.clone(), i))
                })
                .collect(),
        }
    }
}

pub struct BaselineModel {
    pub global: String,
    family: HashMap<String, String>,
    shape: HashMap<String, String>,
    pub decision: String,
    copy_by_shape: HashMap<String, usize>,
}

#[derive(Default)]
pub struct Baselines {
    rows: usize,
    score: BTreeMap<&'static str, Score>,
    pub by_family: BTreeMap<String, Baselines>,
}

#[derive(Default)]
struct Score {
    eligible: usize,
    correct: usize,
}

impl Baselines {
    fn record(&mut self, name: &'static str, prediction: Option<&str>, answer: &str) {
        let score = self.score.entry(name).or_default();
        score.eligible += usize::from(prediction.is_some());
        score.correct += usize::from(prediction == Some(answer));
    }
    fn observe(
        &mut self,
        model: &BaselineModel,
        family: &str,
        shape: &str,
        prompt: &str,
        answer: &str,
    ) {
        self.rows += 1;
        self.record(
            "global_mode_main_train",
            Some(model.global.as_str()),
            answer,
        );
        self.record(
            "family_mode_main_train_metadata_oracle",
            model.family.get(family).map(String::as_str),
            answer,
        );
        self.record(
            "masked_prompt_mode_main_train_prompt_only",
            model.shape.get(shape).map(String::as_str),
            answer,
        );
        let nums: Vec<_> = numbers(prompt).collect();
        self.record(
            "copy_position_by_masked_prompt_fitted_main_train",
            model
                .copy_by_shape
                .get(shape)
                .and_then(|&i| nums.get(i).copied()),
            answer,
        );
        self.record("copy_first_prompt_integer", nums.first().copied(), answer);
        self.record("copy_last_prompt_integer", nums.last().copied(), answer);
        let joined = nums
            .get(nums.len().saturating_sub(2)..)
            .filter(|seg| seg.len() == 2)
            .map(|seg| seg.join(", "));
        self.record("copy_last_two_prompt_integers", joined.as_deref(), answer);
        if family == "repair-linear-proposal" {
            let (label, _) = answer.split_once(", ").unwrap_or(("", ""));
            self.record(
                "repair_label_mode_main_train",
                Some(model.decision.as_str()),
                label,
            );
            let copy_proposal = nums.last().map(|p| format!("{}, {p}", model.decision));
            self.record(
                "repair_mode_label_and_copy_proposal",
                copy_proposal.as_deref(),
                answer,
            );
        }
        let (form, parts) = answer_parts(answer);
        let answer_numbers: Vec<_> = if form.starts_with("decision") {
            parts[1..].to_vec()
        } else {
            parts
        };
        let all_visible = answer_numbers.iter().all(|part| nums.contains(part));
        self.record(
            "gold_numeric_components_all_visible_in_prompt_copy_opportunity_NOT_PREDICTION",
            Some(if all_visible { "yes" } else { "no" }),
            "yes",
        );
    }
    pub fn add(
        &mut self,
        model: &BaselineModel,
        family: &str,
        shape: &str,
        prompt: &str,
        answer: &str,
    ) {
        self.observe(model, family, shape, prompt, answer);
        self.by_family
            .entry(family.into())
            .or_default()
            .observe(model, family, shape, prompt, answer);
    }
    pub fn json(&self) -> Value {
        let metrics: BTreeMap<_, _> = self.score.iter().map(|(&name, s)| (name, json!({"eligible": s.eligible, "correct_or_visible": s.correct, "fraction_all_rows": s.correct as f64 / self.rows as f64,
            "fraction_eligible": (s.eligible != 0).then(|| s.correct as f64 / s.eligible as f64)}))).collect();
        json!({"rows": self.rows, "metrics": metrics, "by_family_or_role": self.by_family.iter().map(|(f,s)| (f,s.json())).collect::<BTreeMap<_,_>>()})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masking_preserves_nonliteral_operators_and_support_changes() {
        assert_eq!(mask("2x - 3 ≤ -12, x^2"), "#x - # ≤ #, x^#");
        assert_eq!(
            numbers("2x - 3 ≤ -12, x^2").collect::<Vec<_>>(),
            ["2", "3", "-12", "2"]
        );
        assert_ne!(mask("2x = 4"), mask("2x + 1 = 4"));
    }

    #[test]
    fn answer_frequency_accounts_for_all_labels_and_rows() {
        let freq = answer_profile(
            &HashMap::from([("a".into(), 3), ("b".into(), 2), ("c".into(), 2)]),
            1,
        );
        assert_eq!(freq["rows"], 7);
        assert_eq!(
            freq["histogram_rows_per_answer_to_distinct_labels"],
            json!({"2": 2, "3": 1})
        );
        assert_eq!(freq["tops"][0]["answer"], "a");
    }
}
