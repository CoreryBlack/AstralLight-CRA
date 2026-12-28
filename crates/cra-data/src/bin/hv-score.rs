#![forbid(unsafe_code)]

use serde::Deserialize;
use serde_json::json;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Deserialize)]
struct Reference {
    id: String,
    answer: String,
    answer_type: String,
}

#[derive(Deserialize)]
struct Prediction {
    id: String,
    output: String,
    #[serde(default)]
    truncated: bool,
}

#[derive(Deserialize)]
struct Entry {
    id: String,
    recipe: String,
    stratum: String,
    cluster_id: String,
}

#[derive(Deserialize)]
struct IrRow {
    id: String,
    #[serde(default)]
    pair: Option<Pair>,
}

#[derive(Deserialize)]
struct Pair {
    kind: String,
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.max(1)
}

fn parse_rational(text: &str) -> Option<(i128, i128)> {
    let text = text.trim();
    if let Some((numerator, denominator)) = text.split_once('/') {
        let numerator: i128 = numerator.trim().parse().ok()?;
        let denominator: i128 = denominator.trim().parse().ok()?;
        if denominator == 0 {
            return None;
        }
        let sign = if denominator < 0 { -1 } else { 1 };
        let g = gcd(numerator, denominator);
        Some((numerator / g * sign, denominator.abs() / g))
    } else {
        Some((text.parse().ok()?, 1))
    }
}

fn parse_pair(text: &str) -> Option<(i128, i128)> {
    let (left, right) = text.split_once(',')?;
    Some((left.trim().parse().ok()?, right.trim().parse().ok()?))
}

enum Parsed {
    Rational(i128, i128),
    Pair(i128, i128),
    Invalid,
}

fn extract(output: &str) -> Option<String> {
    let mut answer = None;
    let mut last = None;
    for line in output.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        last = Some(trimmed.to_owned());
        if let Some(rest) = trimmed.strip_prefix("Answer:") {
            answer = Some(rest.trim().to_owned());
        }
    }
    answer.or(last)
}

fn score_text(output: &str, kind: &str) -> Parsed {
    match extract(output) {
        Some(text) => parse_output(&text, kind),
        None => Parsed::Invalid,
    }
}

fn parse_output(text: &str, kind: &str) -> Parsed {
    match kind {
        "fraction" | "integer" => parse_rational(text)
            .map(|(n, d)| Parsed::Rational(n, d))
            .unwrap_or(Parsed::Invalid),
        "pair" => parse_pair(text)
            .map(|(a, b)| Parsed::Pair(a, b))
            .unwrap_or(Parsed::Invalid),
        _ => Parsed::Invalid,
    }
}

fn reference_parsed(reference: &Reference) -> Parsed {
    parse_output(&reference.answer, &reference.answer_type)
}

fn correct(reference: &Reference, submitted: &Parsed) -> bool {
    match (reference_parsed(reference), submitted) {
        (Parsed::Rational(a, b), Parsed::Rational(c, d)) => a == *c && b == *d,
        (Parsed::Pair(a, b), Parsed::Pair(c, d)) => a == *c && b == *d,
        _ => false,
    }
}

fn read_jsonl<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<Vec<T>> {
    let reader = BufReader::new(File::open(path)?);
    let mut rows = Vec::new();
    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        rows.push(serde_json::from_str(&line)?);
    }
    Ok(rows)
}

#[derive(Default)]
struct Bucket {
    correct: u64,
    total: u64,
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.len() != 3 {
        return Err("usage: hv-score <split-dir> <references.jsonl> <predictions.jsonl>".into());
    }
    let split = Path::new(&args[0]);
    let references: BTreeMap<String, Reference> = read_jsonl::<Reference>(Path::new(&args[1]))?
        .into_iter()
        .map(|row| (row.id.clone(), row))
        .collect();
    let entries: BTreeMap<String, Entry> =
        read_jsonl::<Entry>(&split.join("exclusion-index.jsonl"))?
            .into_iter()
            .map(|row| (row.id.clone(), row))
            .collect();
    let ir: BTreeMap<String, IrRow> = read_jsonl::<IrRow>(&split.join("ir.jsonl"))?
        .into_iter()
        .map(|row| (row.id.clone(), row))
        .collect();
    let predictions = read_jsonl::<Prediction>(Path::new(&args[2]))?;
    let mut per_recipe = BTreeMap::<String, Bucket>::new();
    let mut per_stratum = BTreeMap::<String, Bucket>::new();
    let mut outcomes = BTreeMap::<String, u64>::new();
    let mut seen = std::collections::BTreeSet::new();
    let mut scored = BTreeMap::<String, bool>::new();
    for prediction in &predictions {
        if !seen.insert(prediction.id.clone()) {
            return Err("duplicate prediction id".into());
        }
        let entry = entries.get(&prediction.id).ok_or("unknown prediction id")?;
        let reference = references
            .get(&prediction.id)
            .ok_or("prediction without reference")?;
        let outcome = if prediction.truncated {
            "truncated"
        } else {
            match score_text(&prediction.output, &reference.answer_type) {
                Parsed::Invalid if extract(&prediction.output).is_none() => "unparseable",
                Parsed::Invalid => "format_error",
                parsed => {
                    if correct(reference, &parsed) {
                        "correct"
                    } else {
                        "incorrect"
                    }
                }
            }
        };
        *outcomes.entry(outcome.to_owned()).or_default() += 1;
        let scored_correctly = outcome == "correct";
        scored.insert(prediction.id.clone(), scored_correctly);
        per_recipe.entry(entry.recipe.clone()).or_default().total += 1;
        per_stratum.entry(entry.stratum.clone()).or_default().total += 1;
        if scored_correctly {
            per_recipe.get_mut(&entry.recipe).unwrap().correct += 1;
            per_stratum.get_mut(&entry.stratum).unwrap().correct += 1;
        } else {
            per_recipe.entry(entry.recipe.clone()).or_default();
            per_stratum.entry(entry.stratum.clone()).or_default();
        }
    }
    // Pair metrics over complete clusters present in predictions.
    let mut clusters = BTreeMap::<String, Vec<String>>::new();
    for entry in entries.values() {
        clusters
            .entry(entry.cluster_id.clone())
            .or_default()
            .push(entry.id.clone());
    }
    let mut sensitivity = [0u64; 2];
    let mut invariance = [0u64; 2];
    for members in clusters.values() {
        if members.len() != 3 || !members.iter().all(|id| scored.contains_key(id)) {
            continue;
        }
        let base = members
            .iter()
            .find(|id| ir.get(*id).is_some_and(|row| row.pair.is_none()));
        let Some(base) = base else { continue };
        for member in members {
            if member == base {
                continue;
            }
            let Some(pair) = ir.get(member).and_then(|row| row.pair.as_ref()) else {
                continue;
            };
            let both = scored[base] && scored[member];
            let same_answer = references[base].answer == references[member].answer;
            if pair.kind == "sensitivity" {
                sensitivity[1] += 1;
                if both && !same_answer {
                    sensitivity[0] += 1;
                }
            } else if pair.kind == "invariance" {
                invariance[1] += 1;
                if both && same_answer {
                    invariance[0] += 1;
                }
            }
        }
    }
    let summary = |buckets: &BTreeMap<String, Bucket>| {
        buckets
            .iter()
            .map(|(name, bucket)| {
                (
                    name.clone(),
                    json!({"correct":bucket.correct,"total":bucket.total,
                        "accuracy":if bucket.total==0{0.0}else{bucket.correct as f64/bucket.total as f64}}),
                )
            })
            .collect::<BTreeMap<_, _>>()
    };
    let report = json!({
        "schema":"cra-hv-score-v1",
        "predictions":predictions.len(),
        "outcomes":outcomes,
        "final_correct":outcomes.get("correct").copied().unwrap_or(0),
        "accuracy":if predictions.is_empty(){0.0}else{outcomes.get("correct").copied().unwrap_or(0) as f64/predictions.len() as f64},
        "per_recipe":summary(&per_recipe),
        "per_stratum":summary(&per_stratum),
        "pair_metrics":{
            "sensitivity_pairs":sensitivity[1],"sensitivity_both_correct":sensitivity[0],
            "invariance_pairs":invariance[1],"invariance_both_correct":invariance[0],
            "note":"pair members are clustered; they are not independent samples"
        },
        "steps_valid":"NOT_RUN",
        "relation_identification":"NOT_RUN",
        "prompt_format":"problem text only; see exam-protocol.md",
        "extraction":"last line beginning Answer:, otherwise last non-empty line",
        "truncation":"explicit flag makes the prediction unscorable"
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(answer: &str, kind: &str) -> Reference {
        Reference {
            id: "r".into(),
            answer: answer.into(),
            answer_type: kind.into(),
        }
    }

    #[test]
    fn exact_fraction_and_pair_normalization() {
        assert!(correct(
            &reference("7/3", "fraction"),
            &score_text("Answer: 14/6", "fraction")
        ));
        assert!(!correct(
            &reference("7/3", "fraction"),
            &score_text("Answer: 2.333", "fraction")
        ));
        assert!(correct(
            &reference("3, -4", "pair"),
            &score_text("Answer: 3,-4", "pair")
        ));
        assert!(!correct(
            &reference("3, -4", "pair"),
            &score_text("Answer: 3", "pair")
        ));
        assert!(matches!(
            score_text("Answer: 1/0", "fraction"),
            Parsed::Invalid
        ));
    }

    #[test]
    fn extraction_prefers_last_answer_line() {
        assert_eq!(extract("work\nAnswer: 4\nAnswer: 5").as_deref(), Some("5"));
        assert_eq!(extract("no marker\n42").as_deref(), Some("42"));
        assert_eq!(extract("").as_deref(), None);
    }
}
