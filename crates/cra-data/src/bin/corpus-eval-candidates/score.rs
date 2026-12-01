use super::{Candidate, Result, STATUS, require};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, BufReader, Read};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Prediction {
    id: String,
    answer: String,
}

#[derive(Default)]
struct Hits {
    total: usize,
    correct: usize,
}
impl Hits {
    fn add(&mut self, correct: bool) {
        self.total += 1;
        self.correct += usize::from(correct);
    }
    fn json(&self) -> Value {
        json!({"correct":self.correct,"total":self.total})
    }
}

#[derive(Default)]
struct Roles {
    exact: Hits,
    verdict: Hits,
    assignment: Hits,
}

fn fields(s: &str) -> Vec<String> {
    s.split(',')
        .map(|p| p.trim().to_ascii_lowercase())
        .collect()
}

pub fn score(cases: &[Candidate], input: impl Read) -> Result<Value> {
    let lookup: HashMap<_, _> = cases.iter().map(|c| (c.id.as_str(), c)).collect();
    let mut remaining = lookup;
    let mut totals = BTreeMap::<(&str, &str), Hits>::new();
    let mut strata = BTreeMap::<&str, Hits>::new();
    let mut roles = BTreeMap::<&str, Roles>::new();
    let mut groups = BTreeMap::<&str, [Option<(bool, bool)>; 2]>::new();
    let mut blocks = BTreeMap::<&str, (usize, bool)>::new();
    let mut all = Hits::default();
    for line in BufReader::new(input).lines() {
        let prediction: Prediction = serde_json::from_str(&line?)?;
        let c = remaining
            .remove(prediction.id.as_str())
            .ok_or("prediction has duplicate or unexpected ID")?;
        let (actual, expected) = (fields(&prediction.answer), fields(&c.answer));
        let exact = actual == expected;
        all.add(exact);
        strata.entry(c.stratum).or_default().add(exact);
        totals.entry((c.stratum, c.family)).or_default().add(exact);
        if c.stratum == "keep-revise" {
            let role = c.details["role"].as_str().ok_or("missing proposal role")?;
            let index = match role {
                "Keep" => 0,
                "Revise" => 1,
                _ => return Err("bad role".into()),
            };
            let verdict = actual[0] == expected[0];
            let hits = roles.entry(role).or_default();
            hits.exact.add(exact);
            hits.verdict.add(verdict);
            hits.assignment.add(actual[1..] == expected[1..]);
            let pair = groups.entry(&c.group).or_default();
            require(
                pair[index].replace((exact, verdict)).is_none(),
                "duplicate pair role",
            )?;
            let block = c.block.as_deref().ok_or("missing crossed block")?;
            let entry = blocks.entry(block).or_insert((0, true));
            entry.0 += 1;
            entry.1 &= exact;
        }
    }
    require(remaining.is_empty(), "missing prediction IDs")?;
    let mut both_exact = Hits::default();
    let mut both_verdict = Hits::default();
    let mut all_exact = Hits::default();
    for pair in groups.values() {
        let [Some((a, av)), Some((b, bv))] = pair else {
            return Err("incomplete counterfactual pair".into());
        };
        both_exact.add(*a && *b);
        both_verdict.add(*av && *bv);
    }
    for (n, exact) in blocks.into_values() {
        require(n == 4, "incomplete crossed block")?;
        all_exact.add(exact);
    }
    let item = strata
        .into_iter()
        .map(|(name, hits)| (name, hits.json()))
        .collect::<BTreeMap<_, _>>();
    let family = totals.into_iter().map(|((stratum,family),hits)| json!({"stratum":stratum,"family":family,"exact":hits.json()})).collect::<Vec<_>>();
    let roles = roles.into_iter().map(|(role,h)| (role,json!({"exact":h.exact.json(),"verdict":h.verdict.json(),"assignment":h.assignment.json()}))).collect::<BTreeMap<_,_>>();
    Ok(
        json!({"status":STATUS,"blind":false,"exact":all.json(),"items_by_stratum":item,"items_by_family":family,"keep_revise":{
            "roles":roles,"paired_both_exact":both_exact.json(),"paired_both_verdict":both_verdict.json(),"crossed_block_all_exact":all_exact.json()
        }}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cases() -> Vec<Candidate> {
        [
            ("Keep", 3, 4),
            ("Revise", 1, 9),
            ("Keep", 3, 8),
            ("Revise", 7, 2),
        ]
        .into_iter()
        .enumerate()
        .map(|(i, (role, x, y))| {
            Candidate::novel(
                "keep-revise",
                "pair",
                i.to_string(),
                format!("{role}, {x}, {y}"),
                &i.to_string(),
            )
            .group((i / 2).to_string(), Some("block".into()))
            .details(json!({"role":role}))
        })
        .collect()
    }
    fn encode(rows: &[(&str, &str)]) -> String {
        rows.iter()
            .map(|(id, answer)| format!("{}\n", json!({"id":id,"answer":answer})))
            .collect()
    }

    #[test]
    fn separates_verdict_assignment_pair_and_block_accuracy() {
        let c = cases();
        let prediction = encode(&[
            (&c[0].id, "keep, 3,4"),
            (&c[1].id, "Revise,1,9"),
            (&c[2].id, "Revise,3,8"),
            (&c[3].id, "Revise,7,9"),
        ]);
        let scored = score(&c, prediction.as_bytes()).unwrap();
        assert_eq!(scored["exact"]["correct"], 2);
        assert_eq!(
            scored["keep_revise"]["roles"]["Revise"]["verdict"]["correct"],
            2
        );
        assert_eq!(scored["keep_revise"]["paired_both_exact"]["correct"], 1);
        assert_eq!(scored["keep_revise"]["paired_both_exact"]["total"], 2);
        assert_eq!(
            scored["keep_revise"]["crossed_block_all_exact"]["correct"],
            0
        );
    }

    #[test]
    fn rejects_missing_duplicate_and_unexpected_rows() {
        let c = cases();
        for rows in [
            vec![(&*c[0].id, "keep,3,4")],
            vec![(&*c[0].id, "keep,3,4"), (&*c[0].id, "keep,3,4")],
            vec![("invalid", "unrelated")],
        ] {
            assert!(score(&c, encode(&rows).as_bytes()).is_err());
        }
    }
}
