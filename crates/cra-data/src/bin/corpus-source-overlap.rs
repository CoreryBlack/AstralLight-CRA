#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const INPUTS: [(&str, &str, usize); 2] = [
    (
        "programmatic-math-v2",
        "a56c44b6b8c4130e37c69d06c0deb13490b0550df9d0003cb06ce17144c941d9",
        285_000,
    ),
    (
        "programmatic-math-reserve-v2",
        "7393cf8b5e0cb13eecd4afd167d407e091589ef24cd1f0327e7ebc5001b35656",
        1_096_000,
    ),
];

#[derive(Default)]
struct External {
    exact: BTreeMap<String, Vec<String>>,
    normalized: BTreeMap<String, Vec<String>>,
    ids: BTreeSet<String>,
}

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn valid_hash(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

impl External {
    fn read(value: &Value) -> Result<Self> {
        if value["fingerprint_version"] != "cra-corpus-text-v1" {
            return Err("source ledger fingerprint version mismatch".into());
        }
        let mut output = Self::default();
        for record in list(&value["real_math_candidates"]["records"])? {
            output.add("real", record)?;
        }
        for source in ["open_logic", "basic_analysis"] {
            for record in list(&value["theorem_spans"][source]["records"])? {
                for span in list(&record["spans"])? {
                    output.add(source, span)?;
                }
            }
        }
        if output.ids.is_empty() {
            return Err("no source units".into());
        }
        Ok(output)
    }

    fn add(&mut self, source: &str, row: &Value) -> Result<()> {
        let id = row["id"]
            .as_str()
            .filter(|value| !value.is_empty())
            .ok_or("missing source id")?;
        let id = format!("{source}/{id}");
        if !self.ids.insert(id.clone()) {
            return Err(format!("duplicate source unit: {id}").into());
        }
        for (key, table) in [
            ("exact_sha256", &mut self.exact),
            ("normalized_sha256", &mut self.normalized),
        ] {
            let fingerprint = row[key]
                .as_str()
                .filter(|value| valid_hash(value))
                .ok_or("bad source digest")?;
            table
                .entry(fingerprint.to_string())
                .or_default()
                .push(id.clone());
        }
        Ok(())
    }

    fn compare(&self, prompt: &str) -> (Option<&[String]>, Option<&[String]>) {
        let normalized = prompt.split_whitespace().collect::<Vec<_>>().join(" ");
        (
            self.exact.get(&sha(prompt.as_bytes())).map(Vec::as_slice),
            self.normalized
                .get(&sha(normalized.as_bytes()))
                .map(Vec::as_slice),
        )
    }
}

fn list(value: &Value) -> Result<&[Value]> {
    Ok(value.as_array().ok_or("expected source ledger array")?)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Payload<'a> {
    text: std::borrow::Cow<'a, str>,
}

fn prompt(text: &str) -> Result<&str> {
    text.strip_prefix("Problem: ")
        .and_then(|t| t.split_once("\nSolution:\n"))
        .map(|(p, _)| p)
        .filter(|p| !p.trim().is_empty())
        .ok_or_else(|| "v2 text does not have an isolated problem prompt".into())
}

#[derive(Default)]
struct Matches {
    exact: BTreeMap<String, u64>,
    normalized: BTreeMap<String, u64>,
    exact_prompts: usize,
    normalized_prompts: usize,
}

fn scan(root: &Path, input: (&str, &str, usize), ledger: &External) -> Result<Value> {
    let (id, expected, expected_count) = input;
    let dir = root.join("experiments/corpora").join(id);
    let manifest_bytes = fs::read(dir.join("manifest.json"))?;
    if sha(&manifest_bytes) != expected {
        return Err(format!("manifest pin mismatch: {id}").into());
    }
    let manifest: Value = serde_json::from_slice(&manifest_bytes)?;
    let path = dir.join("train.text.jsonl");
    if !path.symlink_metadata()?.is_file() {
        return Err("expected regular train payload".into());
    }
    let mut reader = BufReader::new(File::open(path)?);
    let mut buf = Vec::new();
    let mut count = 0usize;
    let mut bytes = 0u64;
    let mut hasher = Sha256::new();
    let mut matches = Matches::default();
    loop {
        buf.clear();
        let size = (&mut reader).take(8193).read_until(b'\n', &mut buf)?;
        if size == 0 {
            break;
        }
        if size > 8192 || buf.last() != Some(&b'\n') {
            return Err("invalid JSONL framing".into());
        }
        hasher.update(&buf);
        count += 1;
        bytes += size as u64;
        let row: Payload<'_> = serde_json::from_slice(&buf)?;
        let (exact, normalized) = ledger.compare(prompt(&row.text)?);
        for (hit, total, hits) in [
            (exact, &mut matches.exact_prompts, &mut matches.exact),
            (
                normalized,
                &mut matches.normalized_prompts,
                &mut matches.normalized,
            ),
        ] {
            if let Some(ids) = hit {
                *total += 1;
                for id in ids {
                    *hits.entry(id.clone()).or_default() += 1;
                }
            }
        }
    }
    let digest = format!("{:x}", hasher.finalize());
    let pin = &manifest["files"]["train.text.jsonl"];
    if count != expected_count
        || manifest["counts"]["train"] != count
        || pin["bytes"] != bytes
        || pin["sha256"] != digest
    {
        return Err(format!("training stream pin/count mismatch: {id}").into());
    }
    Ok(
        json!({"id":id,"manifest_sha256":expected,"train_payload_sha256":digest,"train_prompts":count,
        "exact_matching_train_prompts":matches.exact_prompts,"normalized_matching_train_prompts":matches.normalized_prompts,
        "exact_counts_by_review_unit":matches.exact,"normalized_counts_by_review_unit":matches.normalized}),
    )
}

fn main() -> Result<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let [root, ledger] = args.as_slice() else {
        return Err("usage: corpus-source-overlap <cra-root> <source-ledger-json>".into());
    };
    let bytes = fs::read(ledger)?;
    let ledger = External::read(&serde_json::from_slice(&bytes)?)?;
    let streams = INPUTS
        .into_iter()
        .map(|input| scan(Path::new(root), input, &ledger))
        .collect::<Result<Vec<_>>>()?;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "schema_version":1,"scope":"complete programmatic v2 train prompts versus individually fingerprinted theorem spans and real candidate prompts",
            "source_ledger_sha256":sha(&bytes),"fingerprint_version":"cra-corpus-text-v1","review_units":ledger.ids.len(),
            "distinct_review_exact":ledger.exact.len(),"distinct_review_normalized":ledger.normalized.len(),"streams":streams,
            "semantic_clearance":false,"blind_exam_exclusion_checked":false,"formal_admission":false,
            "not_compared":["unsegmented textbook contents", "paraphrases", "mathematical equivalence", "private blind/exam payloads"]
        }))?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whitespace_overlap_does_not_fold_case_or_use_answer_payload() {
        let mut src = External::default();
        src.add("fixture", &json!({"id":"one","exact_sha256":sha(b"Find  X."),"normalized_sha256":sha(b"Find X.")})).unwrap();
        let seen = prompt("Problem: Find\nX.\nSolution:\n1. ignored\nAnswer: private").unwrap();
        let (exact, normalized) = src.compare(seen);
        assert!(exact.is_none());
        assert_eq!(normalized.unwrap(), ["fixture/one"]);
        assert!(src.compare("find X.").1.is_none());
        assert!(src.compare("private").1.is_none());
    }

    #[test]
    fn refuses_wrong_schema_and_malformed_prompt() {
        assert!(External::read(&json!({"fingerprint_version":"other"})).is_err());
        assert!(prompt("Problem: only").is_err());
        assert!(prompt("Problem: \nSolution:\n1. junk").is_err());
    }
}
