#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fs;
use std::io;
use std::path::Path;

use serde::{Deserialize, Serialize, de::DeserializeOwned};
use sha2::{Digest, Sha256};

#[derive(Deserialize)]
struct Manifest {
    corpus_id: String,
    status: String,
    blind_test: bool,
    counts: BTreeMap<String, usize>,
    sha256: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct Meta {
    id: String,
    split: String,
    stratum: String,
    counterfactual_group: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Answer {
    id: String,
    answer: String,
}

#[derive(Serialize, Default)]
struct Hits {
    correct: usize,
    total: usize,
}

impl Hits {
    fn push(&mut self, hit: bool) {
        self.correct += usize::from(hit);
        self.total += 1;
    }
}

#[derive(Serialize)]
struct Score {
    items: Hits,
    strata: BTreeMap<String, Hits>,
    counterfactual_groups_both_correct: Hits,
}

#[derive(Deserialize)]
struct CompositionAudit {
    input_manifest_sha256: String,
    items: Vec<CompositionItem>,
}

#[derive(Deserialize)]
struct CompositionItem {
    id: String,
    product_only_count: usize,
    sum_only_count: usize,
}

const COMPOSITION_AUDIT_SHA256: &str =
    "aabbe88908a03efdc546663b1ae3c58e838bd2eca83f2f38342e3f0afb897cdc";

#[derive(Serialize)]
struct CompositionHits {
    both_clues_needed: Hits,
    at_least_one_clue_sufficient: Hits,
}

fn composition_hits(
    split: &str,
    index: &[Meta],
    refs: &[Answer],
    predictions: &[Answer],
    audit: CompositionAudit,
) -> io::Result<CompositionHits> {
    let expected = index
        .iter()
        .filter(|row| row.split == split && row.stratum == "composition")
        .map(|row| row.id.as_str())
        .collect::<BTreeSet<_>>();
    let observed = audit
        .items
        .iter()
        .map(|row| row.id.as_str())
        .collect::<BTreeSet<_>>();
    if expected.is_empty() || observed != expected || audit.items.len() != expected.len() {
        return Err(invalid(
            "composition certificate does not cover the scored cohort",
        ));
    }
    let by_id = |rows: &[Answer]| {
        rows.iter()
            .map(|row| (row.id.clone(), canonical(&row.answer)))
            .collect::<BTreeMap<_, _>>()
    };
    let refs = by_id(refs);
    let predictions = by_id(predictions);
    let mut both = Hits::default();
    let mut shortcut = Hits::default();
    for row in audit.items {
        if row.product_only_count == 0 || row.sum_only_count == 0 {
            return Err(invalid("inconsistent single-clue certificate"));
        }
        let expected = refs
            .get(&row.id)
            .ok_or_else(|| invalid("missing joint-clue reference"))?;
        let predicted = predictions
            .get(&row.id)
            .ok_or_else(|| invalid("missing joint-clue prediction"))?;
        let hit = predicted == expected;
        if row.product_only_count > 1 && row.sum_only_count > 1 {
            both.push(hit);
        } else {
            shortcut.push(hit);
        }
    }
    Ok(CompositionHits {
        both_clues_needed: both,
        at_least_one_clue_sufficient: shortcut,
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let usage = "usage: score-smoke <synthetic-bundle> <validation|test> <predictions.jsonl> [--composition-audit report.json]";
    let root = args.next().ok_or(usage)?;
    let split = args.next().ok_or(usage)?;
    let predictions = args.next().ok_or(usage)?;
    let audit_path = match args.next().as_deref() {
        None => None,
        Some(flag) if flag == "--composition-audit" && split == "test" => {
            Some(args.next().ok_or(usage)?)
        }
        _ => return Err(usage.into()),
    };
    if args.next().is_some() {
        return Err(usage.into());
    }
    let split = split
        .to_str()
        .filter(|s| matches!(*s, "validation" | "test"))
        .ok_or(usage)?;
    let root = Path::new(&root);
    let manifest_bytes = fs::read(root.join("manifest.json"))?;
    let manifest: Manifest = serde_json::from_slice(&manifest_bytes)?;
    if manifest.corpus_id != "cra-exp-001-synthetic-smoke-v1"
        || manifest.status != "synthetic_smoke_only"
        || manifest.blind_test
    {
        return Err(invalid("only the non-blind synthetic smoke bundle is supported").into());
    }
    let refs: Vec<Answer> = rows(&checked_read(
        root,
        &manifest,
        &format!("{split}.answers.jsonl"),
    )?)?;
    if manifest.counts.get(split) != Some(&refs.len()) {
        return Err(invalid("manifest count differs from the answer shard").into());
    }
    let index: Vec<Meta> = rows(&checked_read(root, &manifest, "index.jsonl")?)?;
    let predictions: Vec<Answer> = rows(&fs::read(predictions)?)?;
    let cohort = if let Some(path) = audit_path {
        let bytes = fs::read(path)?;
        if format!("{:x}", Sha256::digest(&bytes)) != COMPOSITION_AUDIT_SHA256 {
            return Err(invalid("composition certificate hash mismatch").into());
        }
        let audit: CompositionAudit = serde_json::from_slice(&bytes)?;
        if audit.input_manifest_sha256 != format!("{:x}", Sha256::digest(&manifest_bytes)) {
            return Err(invalid("composition certificate belongs to a different bundle").into());
        }
        Some(composition_hits(split, &index, &refs, &predictions, audit)?)
    } else {
        None
    };
    let result = score(split, index, refs, predictions)?;
    let mut output = serde_json::json!({
        "status":"synthetic_smoke_only", "blind_test":false, "split":split, "score":result
    });
    if let Some(cohort) = cohort {
        output["composition_cohorts"] = serde_json::to_value(cohort)?;
    }
    println!("{}", serde_json::to_string_pretty(&output)?);
    Ok(())
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn rows<T: DeserializeOwned>(bytes: &[u8]) -> Result<Vec<T>, Box<dyn Error>> {
    Ok(std::str::from_utf8(bytes)?
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?)
}

fn checked_read(root: &Path, manifest: &Manifest, name: &str) -> io::Result<Vec<u8>> {
    let bytes = fs::read(root.join(name))?;
    let digest = format!("{:x}", Sha256::digest(&bytes));
    if manifest.sha256.get(name) != Some(&digest) {
        return Err(invalid("artifact hash mismatch"));
    }
    Ok(bytes)
}

fn score(
    split: &str,
    index: Vec<Meta>,
    refs: Vec<Answer>,
    predictions: Vec<Answer>,
) -> io::Result<Score> {
    let metadata = index
        .into_iter()
        .filter(|row| row.split == split)
        .collect::<Vec<_>>();
    let counts = [metadata.len(), refs.len(), predictions.len()];
    let ids = metadata
        .iter()
        .map(|row| row.id.as_str())
        .collect::<BTreeSet<_>>();
    let ref_ids = refs
        .iter()
        .map(|row| row.id.as_str())
        .collect::<BTreeSet<_>>();
    let pred_ids = predictions
        .iter()
        .map(|row| row.id.as_str())
        .collect::<BTreeSet<_>>();
    if ids.is_empty() || counts.iter().any(|&n| n != ids.len()) || ids != ref_ids || ids != pred_ids
    {
        return Err(invalid(
            "expected exactly one answer per ID in the selected split",
        ));
    }
    let refs = refs
        .into_iter()
        .map(|row| (row.id, row.answer))
        .collect::<BTreeMap<_, _>>();
    let predictions = predictions
        .into_iter()
        .map(|row| (row.id, row.answer))
        .collect::<BTreeMap<_, _>>();
    let mut result = Score {
        items: Hits::default(),
        strata: BTreeMap::new(),
        counterfactual_groups_both_correct: Hits::default(),
    };
    let mut pairs = BTreeMap::<String, Hits>::new();
    for row in metadata {
        let hit = canonical(&predictions[&row.id]) == canonical(&refs[&row.id]);
        result.items.push(hit);
        result.strata.entry(row.stratum).or_default().push(hit);
        if let Some(group) = row.counterfactual_group {
            pairs.entry(group).or_default().push(hit);
        }
    }
    for pair in pairs.into_values() {
        if pair.total != 2 {
            return Err(invalid("incomplete counterfactual pair"));
        }
        result
            .counterfactual_groups_both_correct
            .push(pair.correct == 2);
    }
    Ok(result)
}

fn canonical(answer: &str) -> String {
    answer
        .split(',')
        .map(|part| part.trim().to_ascii_lowercase())
        .collect::<Vec<_>>()
        .join(",")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn group() -> Vec<Meta> {
        ["a", "b"]
            .into_iter()
            .map(|id| Meta {
                id: id.into(),
                split: "test".into(),
                stratum: "reconstruction".into(),
                counterfactual_group: Some("pair".into()),
            })
            .collect()
    }

    fn answer(id: &str, value: &str) -> Answer {
        Answer {
            id: id.into(),
            answer: value.into(),
        }
    }

    #[test]
    fn shortcut_credit_cannot_inflate_the_joint_clue_cohort() {
        let index: Vec<_> = group()
            .into_iter()
            .map(|mut row| {
                row.stratum = "composition".into();
                row.counterfactual_group = None;
                row
            })
            .collect();
        let refs = [answer("a", "1, 2"), answer("b", "3, 4")];
        let predictions = [answer("a", "1, 2"), answer("b", "2, 5")];
        let audit = |second_id: &str| CompositionAudit {
            input_manifest_sha256: String::new(),
            items: vec![
                CompositionItem {
                    id: "a".into(),
                    product_only_count: 1,
                    sum_only_count: 2,
                },
                CompositionItem {
                    id: second_id.into(),
                    product_only_count: 3,
                    sum_only_count: 4,
                },
            ],
        };
        let hits = composition_hits("test", &index, &refs, &predictions, audit("b")).unwrap();
        assert_eq!(
            (hits.both_clues_needed.correct, hits.both_clues_needed.total),
            (0, 1)
        );
        assert_eq!(
            (
                hits.at_least_one_clue_sufficient.correct,
                hits.at_least_one_clue_sufficient.total
            ),
            (1, 1)
        );
        assert!(composition_hits("test", &index, &refs, &predictions, audit("a")).is_err());
    }

    #[test]
    fn pair_credit_requires_both_revision_and_no_unnecessary_revision() {
        let refs = || vec![answer("a", "yes, 3"), answer("b", "no, -3")];
        let both = score(
            "test",
            group(),
            refs(),
            vec![answer("b", "No,-3"), answer("a", "yes, 3")],
        )
        .unwrap();
        assert_eq!(
            (
                both.items.correct,
                both.counterfactual_groups_both_correct.correct
            ),
            (2, 1)
        );
        let one = score(
            "test",
            group(),
            refs(),
            vec![answer("b", "no, -3"), answer("a", "no, 3")],
        )
        .unwrap();
        assert_eq!(
            (
                one.items.correct,
                one.counterfactual_groups_both_correct.correct
            ),
            (1, 0)
        );
        assert!(
            score(
                "test",
                group(),
                refs(),
                vec![answer("a", "yes, 3"), answer("a", "yes, 3")]
            )
            .is_err()
        );
    }
}
