#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::Path;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const ID: &str = "cra-exp-001-relation-revision-smoke-v1";
type Pair = (i64, i64);

#[derive(Clone, Copy)]
enum Readout {
    Sum(i64),
    Difference(i64),
    Weighted(i64),
}

impl Readout {
    fn matches(self, (a, b): Pair, modulus: i64) -> bool {
        let (observed, predicted) = match self {
            Self::Sum(value) => (value, a + b),
            Self::Difference(value) => (value, b - a),
            Self::Weighted(value) => (value, a + 2 * b),
        };
        predicted.rem_euclid(modulus) == observed
    }
}

fn solve(modulus: i64, observations: &[Readout]) -> Vec<Pair> {
    let mut answers = Vec::new();
    for a in 1..=modulus {
        for b in 1..=modulus {
            if observations
                .iter()
                .all(|&readout| readout.matches((a, b), modulus))
            {
                answers.push((a, b));
            }
        }
    }
    answers
}

fn invalid(reason: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason)
}

fn certify(modulus: i64, observations: [Readout; 2], expected: Pair) -> io::Result<Value> {
    let joint = solve(modulus, &observations);
    let alternatives = observations.map(|clue| solve(modulus, &[clue]));
    if joint != [expected] || alternatives.iter().any(|pairs| pairs.len() < 2) {
        return Err(invalid(
            "intended solution is not jointly unique or a clue is sufficient alone",
        ));
    }
    let witnesses = alternatives.each_ref().map(|pairs| {
        pairs
            .iter()
            .copied()
            .find(|&pair| pair != expected)
            .unwrap()
    });
    Ok(
        json!({"joint_count":joint.len(), "single_clue_counts":alternatives.each_ref().map(Vec::len), "alternative_witnesses":witnesses}),
    )
}

fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[derive(Default)]
struct Bundle(BTreeMap<&'static str, Vec<u8>>);

impl Bundle {
    fn append(&mut self, file: &'static str, row: Value) -> io::Result<()> {
        let out = self.0.entry(file).or_default();
        serde_json::to_writer(&mut *out, &row)?;
        out.push(b'\n');
        Ok(())
    }

    fn build() -> io::Result<Self> {
        let mut out = Self::default();
        let mut groups = 0;
        for m in [7_i64, 11] {
            for a in 1..=m {
                for b in 1..=m {
                    let group = hash(format!("{ID}/{m}/{a}/{b}").as_bytes());
                    let sum = (a + b) % m;
                    let diff = (b - a).rem_euclid(m);
                    let region = format!(
                        "Two secret integers A and B are each between 1 and {m}, inclusive. All remainders are in 0 through {}.",
                        m - 1
                    );
                    let id = hash(format!("{group}/joint").as_bytes());
                    let prompt = format!(
                        "{region} Dividing A + B by {m} leaves remainder {sum}. Dividing B - A by {m} leaves remainder {diff}. What are A and B? Answer with A, B in that order."
                    );
                    let certificate =
                        certify(m, [Readout::Sum(sum), Readout::Difference(diff)], (a, b))?;
                    out.append("prompts.jsonl", json!({"id":id,"prompt":prompt}))?;
                    out.append(
                        "answers.jsonl",
                        json!({"id":id,"answer":format!("{a}, {b}")}),
                    )?;
                    out.append("cohorts.jsonl", json!({"id":id,"group":group,"family":"modular-sensor-cross-reading","role":"joint","modulus":m,"certificate":certificate}))?;

                    // A new measurement replaces the old one in both variants.
                    // The proposal and prior record stay fixed within the group.
                    let shift = 1 + (a * b + a + 3 * b) % (m - 1);
                    let shifted = ((a - shift - 1).rem_euclid(m) + 1, (b + shift - 1) % m + 1);
                    for (role, (x, y), verdict) in
                        [("keep", (a, b), "yes"), ("revise", shifted, "no")]
                    {
                        let current = (x + 2 * y) % m;
                        let certificate =
                            certify(m, [Readout::Sum(sum), Readout::Weighted(current)], (x, y))?;
                        let id = hash(format!("{group}/{role}").as_bytes());
                        let prompt = format!(
                            "{region} Dividing A + B by {m} still leaves remainder {sum}. Based on a previous report, the proposed values are A = {a}, B = {b}. The previous report is withdrawn and must not be used. Its replacement says dividing A + 2B by {m} leaves remainder {current}. Is the proposal correct under the current reports? Answer yes or no, followed by the unique A and B, separated by commas."
                        );
                        out.append("prompts.jsonl", json!({"id":id,"prompt":prompt}))?;
                        out.append(
                            "answers.jsonl",
                            json!({"id":id,"answer":format!("{verdict}, {x}, {y}")}),
                        )?;
                        out.append("cohorts.jsonl", json!({"id":id,"group":group,"family":"modular-sensor-revision","role":role,"modulus":m,"certificate":certificate}))?;
                    }
                    groups += 1;
                }
            }
        }
        let hashes: BTreeMap<_, _> = out
            .0
            .iter()
            .map(|(&path, bytes)| (path, hash(bytes)))
            .collect();
        let mut manifest = serde_json::to_vec_pretty(&json!({
            "id": ID, "status":"public_smoke_only", "blind":false, "formal_benchmark_ready":false,
            "training_admitted":false,"tokenizer_fit_admitted":false,"retrieval_admitted":false,
            "splits":{"public_eval_smoke":{"joint":groups,"keep":groups,"revise":groups}},
            "groups":groups,"split_unit":"group; do not split variants or use this public fixture as an independent holdout",
            "model_input":"only prompt from prompts.jsonl; exclude IDs, answer files, and certificates",
            "limits":"two modular template families at two moduli; no proof, language-diversity, or blind-evaluation claim",
            "source_sha256":hash(include_bytes!("relation-revision-smoke.rs")), "sha256":hashes,
        }))?;
        manifest.push(b'\n');
        out.0.insert("manifest.json", manifest);
        Ok(out)
    }

    fn score(&self, predictions: &str) -> io::Result<Value> {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Prediction {
            id: String,
            answer: String,
        }
        let mut submitted = BTreeMap::new();
        for row in predictions.lines() {
            let Prediction { id, answer } = serde_json::from_str(row)?;
            if submitted.insert(id, answer).is_some() {
                return Err(invalid("duplicate prediction"));
            }
        }
        let records = |name| {
            std::str::from_utf8(&self.0[name])
                .expect("generated UTF-8")
                .lines()
        };
        let answers = records("answers.jsonl").map(serde_json::from_str::<Prediction>);
        let cohorts = records("cohorts.jsonl").map(serde_json::from_str::<Value>);
        let mut singles = BTreeMap::<String, (usize, usize)>::new();
        let mut directional = BTreeMap::<String, [bool; 2]>::new();
        for (answer, cohort) in answers.zip(cohorts) {
            let Prediction { id, answer } = answer?;
            let cohort = cohort?;
            if cohort["id"].as_str() != Some(&id) {
                return Err(invalid("misaligned answer and cohort"));
            }
            let prediction = submitted
                .remove(&id)
                .ok_or_else(|| invalid("missing prediction"))?;
            let normalize = |text: &str| {
                text.split(',')
                    .map(|part| part.trim().to_ascii_lowercase())
                    .collect::<Vec<_>>()
            };
            let hit = normalize(&prediction) == normalize(&answer);
            let role = cohort["role"].as_str().unwrap();
            let count = singles.entry(role.into()).or_default();
            count.0 += usize::from(hit);
            count.1 += 1;
            if matches!(role, "keep" | "revise") {
                let group = cohort["group"].as_str().unwrap();
                directional.entry(group.into()).or_default()[usize::from(role == "revise")] = hit;
            }
        }
        if !submitted.is_empty() {
            return Err(invalid("unexpected prediction IDs"));
        }
        let singles: BTreeMap<_, _> = singles
            .into_iter()
            .map(|(role, (correct, total))| (role, json!({"correct":correct,"total":total})))
            .collect();
        let both = directional
            .values()
            .filter(|flags| flags.iter().all(|&x| x))
            .count();
        Ok(
            json!({"status":"public_smoke_only", "blind":false, "items":singles, "paired_revision":{"correct":both,"total":directional.len()}}),
        )
    }

    fn publish(&self, root: &Path) -> io::Result<()> {
        fs::create_dir(root)?;
        for name in [
            "prompts.jsonl",
            "answers.jsonl",
            "cohorts.jsonl",
            "manifest.json",
        ] {
            OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(root.join(name))?
                .write_all(&self.0[name])?;
        }
        Ok(())
    }

    fn verify(&self, root: &Path) -> io::Result<()> {
        if fs::read_dir(root)?.count() != self.0.len() {
            return Err(invalid("unexpected bundle entries"));
        }
        for (&name, bytes) in &self.0 {
            if fs::read(root.join(name))? != *bytes {
                return Err(invalid("bundle differs from the reconstructed oracle"));
            }
        }
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let usage = || {
        invalid(
            "usage: relation-revision-smoke <build|verify|score> <bundle-directory> [predictions.jsonl]",
        )
    };
    let cmd = args.next().ok_or_else(usage)?;
    let root = args.next().ok_or_else(usage)?;
    let predictions = args.next();
    if args.next().is_some() {
        return Err(usage().into());
    }
    let bundle = Bundle::build()?;
    match (cmd.to_str(), predictions) {
        (Some("build"), None) => bundle.publish(Path::new(&root))?,
        (Some("verify"), None) => bundle.verify(Path::new(&root))?,
        (Some("score"), Some(path)) => {
            bundle.verify(Path::new(&root))?;
            let score = bundle.score(&fs::read_to_string(path)?)?;
            println!("{}", serde_json::to_string_pretty(&score)?);
        }
        _ => return Err(usage().into()),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn full_problem_is_unique_but_neither_clue_alone_is_sufficient() {
        let audit = certify(7, [Readout::Sum(5), Readout::Difference(1)], (2, 3)).unwrap();
        assert_eq!(audit["single_clue_counts"], json!([7, 7]));
        assert!(certify(7, [Readout::Sum(5), Readout::Sum(5)], (2, 3)).is_err());
        assert!(certify(8, [Readout::Sum(5), Readout::Difference(1)], (2, 3)).is_err());
    }

    #[test]
    fn both_counterfactual_branches_are_required_for_paired_credit() {
        let bundle = Bundle::build().unwrap();
        let expected = std::str::from_utf8(&bundle.0["answers.jsonl"]).unwrap();
        let clean = bundle.score(expected).unwrap();
        assert_eq!(clean["paired_revision"], json!({"correct":170,"total":170}));
        let always_revise = expected.replace("yes,", "no,");
        let score = bundle.score(&always_revise).unwrap();
        assert_eq!(score["items"]["revise"], json!({"correct":170,"total":170}));
        assert_eq!(score["items"]["keep"], json!({"correct":0,"total":170}));
        assert_eq!(score["paired_revision"], json!({"correct":0,"total":170}));
        assert!(bundle.score("").is_err());
        assert!(bundle.score(&format!("{expected}{expected}")).is_err());
    }

    #[test]
    fn groups_have_unique_ids_and_both_revision_branches() {
        let bundle = Bundle::build().unwrap();
        let records = |name| {
            std::str::from_utf8(&bundle.0[name])
                .unwrap()
                .lines()
                .map(|line| serde_json::from_str::<Value>(line).unwrap())
                .collect::<Vec<_>>()
        };
        let prompts = records("prompts.jsonl");
        let answer_rows = records("answers.jsonl");
        let ids = |rows: Vec<Value>| {
            rows.into_iter()
                .map(|x| x["id"].as_str().unwrap().to_owned())
                .collect::<BTreeSet<_>>()
        };
        assert_eq!(prompts.len(), 510);
        assert_eq!(answer_rows.len(), 510);
        assert!(prompts.iter().all(|x| x.as_object().unwrap().len() == 2));
        let prompt_ids = ids(prompts);
        assert_eq!(prompt_ids.len(), 510);
        assert_eq!(prompt_ids, ids(answer_rows));
        let mut groups = BTreeMap::<String, BTreeSet<String>>::new();
        let cohorts = records("cohorts.jsonl");
        assert_eq!(prompt_ids, ids(cohorts.clone()));
        for row in cohorts {
            groups
                .entry(row["group"].as_str().unwrap().into())
                .or_default()
                .insert(row["role"].as_str().unwrap().into());
            assert_eq!(row["certificate"]["joint_count"], 1);
        }
        assert_eq!(groups.len(), 170);
        let want = BTreeSet::from(["joint".into(), "keep".into(), "revise".into()]);
        assert!(groups.values().all(|roles| roles == &want));
    }
}
