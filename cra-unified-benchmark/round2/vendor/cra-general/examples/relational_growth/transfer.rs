//! Independent test. Join two known transitions by their recorded boundary.
//! No evaluation queries or composed records are available in study or review.
use super::{Example, R, SEEDS, conditional, load, study::read};
use cra_general::train::Trainer;
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

// Restrict the test to two successive +/- changes to avoid assuming precedence.
// Build answers by copying the recorded end of the second transition.
fn parts(e: &Example) -> Option<(&str, &str, &str)> {
    let q = e.prompt.strip_suffix('=')?;
    let i = q.find(['+', '-'])?;
    let (start, change) = q.split_at(i);
    if !start
        .bytes()
        .chain(change[1..].bytes())
        .all(|b| b.is_ascii_digit())
    {
        return None;
    }
    Some((start, change, &e.answer))
}

pub(super) fn compose(first: &[Example], second: &[Example]) -> R<Vec<Example>> {
    let mut result = BTreeMap::new();
    for (x, change, middle) in first.iter().filter_map(parts) {
        for (y, next, end) in second.iter().filter_map(parts) {
            if middle == y && result.insert(format!("{x}{change}{next}="), end).is_some() {
                return Err("non-unique path".into());
            }
        }
    }
    Ok(result
        .into_iter()
        .map(|(p, y)| Example::new(p, y))
        .collect())
}

pub fn transfer(fit: &Path, run: &Path, review: &Path, data: &Path) -> R<()> {
    let feedback = read(&data.join("lesson-b.txt"))?;
    let related = read(&data.join("probe-b.txt"))?;
    let mut reports = vec![];
    for seed in SEEDS {
        let (t, bank) = load(seed)?;
        let sets = [
            ("feedback-first", compose(&feedback, &bank)?),
            ("feedback-last", compose(&bank, &feedback)?),
            ("related-first", compose(&related, &bank)?),
            ("related-last", compose(&bank, &related)?),
        ];
        let mut seen: BTreeSet<String> = bank
            .iter()
            .chain(&feedback)
            .chain(&related)
            .map(|e| e.prompt.clone())
            .collect();
        for arm in super::study::ARMS {
            let logs: Vec<serde_json::Value> =
                serde_json::from_slice(&fs::read(run.join(format!("{arm}-{seed}.json")))?)?;
            for entry in logs {
                if let Some(items) = entry["hypotheses"]["promoted"].as_array() {
                    for item in items {
                        seen.insert(
                            super::unpack(item.as_str().ok_or("invalid hypothesis")?)?.prompt,
                        );
                    }
                }
            }
        }
        for (_, items) in &sets {
            if items.is_empty() || items.iter().any(|e| !seen.insert(e.prompt.clone())) {
                return Err("missing or contaminated composition set".into());
            }
        }
        let mut results = BTreeMap::new();
        for name in [
            "parent", "linked", "linked-a", "linked-d", "direct-d", "broken-d",
        ] {
            let p = match name {
                "parent" => None,
                "linked" => Some(fit.join(format!("linked-{seed}.ckpt"))),
                "linked-a" => Some(run.join(format!("linked-{seed}-a.ckpt"))),
                _ => Some(review.join(format!(
                    "{}-{seed}-d.ckpt",
                    name.strip_suffix("-d").unwrap()
                ))),
            };
            let checkpoint = p.map(Trainer::load_checkpoint).transpose()?;
            let m = checkpoint.as_ref().unwrap_or(&t).model();
            let mut scores = BTreeMap::new();
            for (tag, items) in &sets {
                scores.insert(*tag, super::audit::grade(m, items, true)?);
            }
            let mut challenges = vec![];
            for line in fs::read_to_string(data.join("challenge.txt"))?.lines() {
                let (fact, query) = line.split_once(' ').ok_or("bad challenge")?;
                challenges.push(json!({"given":fact,"query":query,"prediction":conditional::answer(m,fact,query)?}));
            }
            results.insert(name, json!({"compositions":scores,"challenges":challenges}));
        }
        reports.push(json!({"seed":seed,"checkpoints":results}));
    }
    println!("{}", serde_json::to_string(&reports)?);
    Ok(())
}
