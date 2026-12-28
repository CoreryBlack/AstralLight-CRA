#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufRead, BufReader};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Deserialize)]
struct AnnotationRow {
    id: String,
    annotations: serde_json::Value,
}

#[derive(Deserialize)]
struct Candidate {
    label: String,
    class: Class,
}

#[derive(Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum Class {
    Legal,
    Alternate,
    Distractor,
}

#[derive(Deserialize)]
struct Trace {
    id: String,
    pre_cap: Vec<String>,
    post_cap: Vec<String>,
}

#[derive(Default, Serialize)]
struct Totals {
    questions: usize,
    traced: usize,
    missing_traces: usize,
    eligible_gold_labels: usize,
    pre_cap_gold_labels: usize,
    post_cap_gold_labels: usize,
    pre_cap_any_gold: usize,
    post_cap_any_gold: usize,
    pre_cap_alternate_labels: usize,
    post_cap_alternate_labels: usize,
    pre_cap_decoys: usize,
    post_cap_decoys: usize,
    pre_cap_other: usize,
    post_cap_other: usize,
    rows_losing_all_gold_to_cap: usize,
}

fn distinct_labels(labels: &[String]) -> Result<BTreeSet<&str>> {
    let set = labels.iter().map(String::as_str).collect::<BTreeSet<_>>();
    if set.len() != labels.len() || set.contains("") {
        return Err("duplicate or empty trace candidate label".into());
    }
    Ok(set)
}

fn add(
    totals: &mut Totals,
    candidates: &[Candidate],
    trace: Option<&Trace>,
    cap: usize,
) -> Result<()> {
    let gold = candidates
        .iter()
        .filter(|c| c.class != Class::Distractor)
        .count();
    let labels = candidates
        .iter()
        .map(|x| x.label.clone())
        .collect::<Vec<_>>();
    let refs = distinct_labels(&labels)?;
    if gold == 0 {
        return Err("empty legal candidate set".into());
    }
    totals.questions += 1;
    totals.eligible_gold_labels += gold;
    let Some(trace) = trace else {
        totals.missing_traces += 1;
        return Ok(());
    };
    let (before, after) = (
        distinct_labels(&trace.pre_cap)?,
        distinct_labels(&trace.post_cap)?,
    );
    if !after.is_subset(&before) || after.len() > cap {
        return Err(format!(
            "{}: post-cap set is not an admissible capped subset",
            trace.id
        )
        .into());
    }
    totals.traced += 1;
    let (mut pre_gold, mut post_gold) = (0, 0);
    for candidate in candidates {
        let pre = usize::from(before.contains(candidate.label.as_str()));
        let post = usize::from(after.contains(candidate.label.as_str()));
        if candidate.class == Class::Distractor {
            totals.pre_cap_decoys += pre;
            totals.post_cap_decoys += post;
            continue;
        }
        pre_gold += pre;
        post_gold += post;
        if candidate.class == Class::Alternate {
            totals.pre_cap_alternate_labels += pre;
            totals.post_cap_alternate_labels += post;
        }
    }
    totals.pre_cap_other += before.difference(&refs).count();
    totals.post_cap_other += after.difference(&refs).count();
    totals.pre_cap_gold_labels += pre_gold;
    totals.post_cap_gold_labels += post_gold;
    totals.pre_cap_any_gold += usize::from(pre_gold != 0);
    totals.post_cap_any_gold += usize::from(post_gold != 0);
    totals.rows_losing_all_gold_to_cap += usize::from(pre_gold != 0 && post_gold == 0);
    Ok(())
}

fn read_rows<T: serde::de::DeserializeOwned>(path: &str) -> Result<Vec<T>> {
    BufReader::new(File::open(path)?)
        .lines()
        .map(|line| Ok(serde_json::from_str(&line?)?))
        .collect()
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [annotations, traces, cap] = args.as_slice() else {
        return Err("usage: hv2-relations ANNOTATIONS.jsonl TRACE.jsonl PAIR_CAP".into());
    };
    let cap = cap.parse::<usize>()?;
    if cap == 0 {
        return Err("pair cap must be positive".into());
    }
    let mut observed = BTreeMap::new();
    for row in read_rows::<Trace>(traces)? {
        if observed.insert(row.id.clone(), row).is_some() {
            return Err("duplicate trace row".into());
        }
    }
    let mut seen = BTreeSet::new();
    let mut totals = Totals::default();
    for row in read_rows::<AnnotationRow>(annotations)? {
        if !seen.insert(row.id.clone()) {
            return Err("duplicate annotation row".into());
        }
        let Some(candidates) = row.annotations.get("candidates") else {
            continue;
        };
        let candidates = serde_json::from_value::<Vec<Candidate>>(candidates.clone())?;
        add(
            &mut totals,
            &candidates,
            observed.remove(&row.id).as_ref(),
            cap,
        )?;
    }
    if !observed.is_empty() || totals.questions == 0 {
        return Err("trace includes unidentified G4 question or no G4 data were supplied".into());
    }
    let lost = totals.pre_cap_gold_labels - totals.post_cap_gold_labels;
    let rate = |numerator, denominator| {
        (totals.traced != 0 && denominator != 0).then(|| numerator as f64 / denominator as f64)
    };
    let result = json!({
        "schema": "cra-hv2-relation-trace-v1", "pair_cap": cap,
        "status": match totals.traced { 0 => "NOT_RUN", _ if totals.missing_traces > 0 => "PARTIAL", _ => "MEASURED" },
        "totals": totals,
        "eligible_label_recall_before_cap": rate(totals.pre_cap_gold_labels, totals.eligible_gold_labels),
        "eligible_label_recall_after_cap": rate(totals.post_cap_gold_labels, totals.eligible_gold_labels),
        "fraction_discovered_legal_labels_lost_to_cap": rate(lost, totals.pre_cap_gold_labels),
        "scope": "Frozen G4 candidate universe; counts legal plus alternative. Unmapped proposals require a frozen endpoint-to-label adapter; unknown labels are reported separately.",
    });
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Vec<Candidate> {
        serde_json::from_value(json!([
            {"label": "A", "class": "legal"}, {"label": "B", "class": "alternate"},
            {"label": "C", "class": "distractor"}
        ]))
        .unwrap()
    }

    #[test]
    fn alternate_alone_is_success_and_missing_has_a_denominator() {
        let mut totals = Totals::default();
        add(
            &mut totals,
            &fixture(),
            Some(&Trace {
                id: "one".into(),
                pre_cap: vec!["B".into(), "C".into()],
                post_cap: vec!["B".into()],
            }),
            1,
        )
        .unwrap();
        add(&mut totals, &fixture(), None, 1).unwrap();
        assert_eq!(
            (
                totals.questions,
                totals.missing_traces,
                totals.eligible_gold_labels
            ),
            (2, 1, 4)
        );
        assert_eq!(
            (
                totals.post_cap_any_gold,
                totals.post_cap_alternate_labels,
                totals.post_cap_decoys
            ),
            (1, 1, 0)
        );
    }

    #[test]
    fn cap_loss_differs_from_proposal_failure() {
        let mut totals = Totals::default();
        add(
            &mut totals,
            &fixture(),
            Some(&Trace {
                id: "one".into(),
                pre_cap: vec!["A".into(), "C".into()],
                post_cap: vec!["C".into()],
            }),
            1,
        )
        .unwrap();
        assert_eq!(
            (
                totals.rows_losing_all_gold_to_cap,
                totals.pre_cap_gold_labels,
                totals.post_cap_gold_labels
            ),
            (1, 1, 0)
        );
        assert!(
            add(
                &mut totals,
                &fixture(),
                Some(&Trace {
                    id: "bad".into(),
                    pre_cap: vec!["A".into()],
                    post_cap: vec!["B".into()]
                }),
                1
            )
            .is_err()
        );
    }
}
