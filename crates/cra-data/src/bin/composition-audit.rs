#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fs;
use std::io;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const FAMILY: &str = "positive-ordered-pair-from-sum-and-product";
type Pair = (u64, u64);

#[derive(Deserialize)]
struct Manifest {
    corpus_id: String,
    blind_test: bool,
    formal_training_ready: bool,
    sha256: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct Index {
    id: String,
    split: String,
    family: String,
    canonical_key: String,
}

#[derive(Deserialize)]
struct Prompt {
    id: String,
    prompt: String,
}

#[derive(Deserialize)]
struct Answer {
    id: String,
    answer: String,
}

#[derive(Serialize)]
struct Audit {
    id: String,
    answer: Pair,
    sum_only_count: usize,
    product_only_count: usize,
    sum_only_alternative: Option<Pair>,
    product_only_alternative: Option<Pair>,
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn read_rows<T: for<'a> Deserialize<'a>>(
    root: &Path,
    manifest: &Manifest,
    file: &str,
) -> Result<Vec<T>, Box<dyn Error>> {
    let bytes = fs::read(root.join(file))?;
    if manifest.sha256.get(file) != Some(&digest(&bytes)) {
        return Err(invalid(format!("hash mismatch: {file}")).into());
    }
    std::str::from_utf8(&bytes)?
        .lines()
        .map(|row| serde_json::from_str(row).map_err(Into::into))
        .collect()
}

fn index_rows<T, K>(
    rows: impl IntoIterator<Item = T>,
    key: impl Fn(&T) -> K,
) -> io::Result<BTreeMap<K, T>>
where
    K: Ord,
{
    let mut index = BTreeMap::new();
    for row in rows {
        if index.insert(key(&row), row).is_some() {
            return Err(invalid("duplicate record ID"));
        }
    }
    Ok(index)
}

fn audit(id: String, sum: u64, product: u64) -> io::Result<Audit> {
    if !(3..=1_000).contains(&sum) || !(2..=1_000_000).contains(&product) {
        return Err(invalid("unsupported sum or product"));
    }
    // These lists enumerate all positive x < y under each single clue.
    let from_sum: Vec<Pair> = (1..=(sum - 1) / 2).map(|x| (x, sum - x)).collect();
    let from_product: Vec<Pair> = (1..)
        .take_while(|&x| x < product.div_ceil(x))
        .filter(|&x| product % x == 0)
        .map(|x| (x, product / x))
        .collect();
    let full: Vec<_> = from_product
        .iter()
        .copied()
        .filter(|&(x, y)| x + y == sum)
        .collect();
    let [answer] = full.as_slice() else {
        return Err(invalid(
            "full clues do not identify exactly one ordered pair",
        ));
    };
    let alternative = |candidates: &[Pair]| candidates.iter().copied().find(|pair| pair != answer);
    Ok(Audit {
        id,
        answer: *answer,
        sum_only_count: from_sum.len(),
        product_only_count: from_product.len(),
        sum_only_alternative: alternative(&from_sum),
        product_only_alternative: alternative(&from_product),
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let [root] = std::env::args_os()
        .skip(1)
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| invalid("usage: composition-audit <synthetic-smoke-v1>"))?;
    let root = Path::new(&root);
    let manifest_bytes = fs::read(root.join("manifest.json"))?;
    let manifest: Manifest = serde_json::from_slice(&manifest_bytes)?;
    if manifest.corpus_id != "cra-exp-001-synthetic-smoke-v1"
        || manifest.blind_test
        || manifest.formal_training_ready
    {
        return Err(invalid("expected the non-blind smoke bundle").into());
    }
    let index = index_rows(read_rows::<Index>(root, &manifest, "index.jsonl")?, |row| {
        row.id.clone()
    })?;
    let prompts = index_rows(
        read_rows::<Prompt>(root, &manifest, "test.problems.jsonl")?,
        |row| row.id.clone(),
    )?;
    let answers = index_rows(
        read_rows::<Answer>(root, &manifest, "test.answers.jsonl")?,
        |row| row.id.clone(),
    )?;
    let test_ids: BTreeSet<_> = index
        .values()
        .filter(|row| row.split == "test")
        .map(|row| &row.id)
        .collect();
    if prompts.keys().collect::<BTreeSet<_>>() != test_ids
        || answers.keys().collect::<BTreeSet<_>>() != test_ids
    {
        return Err(invalid("test records do not cover the indexed IDs exactly").into());
    }

    let mut rows = Vec::new();
    for row in index.values().filter(|row| row.family == FAMILY) {
        let (sum, product) = row
            .canonical_key
            .strip_prefix(FAMILY)
            .and_then(|key| key.strip_prefix(':'))
            .and_then(|key| key.split_once('/'))
            .ok_or_else(|| invalid("invalid sum-product canonical key"))?;
        let (sum, product) = (sum.parse::<u64>()?, product.parse::<u64>()?);
        if row.split != "test" || digest(row.canonical_key.as_bytes()) != row.id {
            return Err(invalid("invalid composition partition or key identity").into());
        }
        let expected_prompt = format!(
            "Find positive integers x < y such that x + y = {sum} and xy = {product}. Give x and y, separated by a comma."
        );
        if prompts[&row.id].prompt != expected_prompt {
            return Err(invalid("prompt and checked constraints differ").into());
        }
        let audit = audit(row.id.clone(), sum, product)?;
        let (x, y) = audit.answer;
        if answers[&row.id].answer != format!("{x}, {y}") {
            return Err(invalid("answer differs from independently enumerated solution").into());
        }
        rows.push(audit);
    }
    if rows.is_empty() {
        return Err(invalid("no composition items").into());
    }
    let ambiguous = rows
        .iter()
        .filter(|row| row.sum_only_alternative.is_some() && row.product_only_alternative.is_some())
        .count();
    let sum_only_unique = rows.iter().filter(|row| row.sum_only_count == 1).count();
    let product_only_unique = rows
        .iter()
        .filter(|row| row.product_only_count == 1)
        .count();
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "status":"non_blind_smoke_audit_only", "family":FAMILY, "input_manifest_sha256":digest(&manifest_bytes),
            "full_clues_unique":rows.len(), "both_clues_needed":ambiguous, "sum_only_unique":sum_only_unique,
            "product_only_unique":product_only_unique, "not_joint_composition":rows.len()-ambiguous,
            "training_admitted":false, "formal_benchmark_ready":false, "items":rows,
        }))?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ambiguity_requires_an_alternative_after_removing_either_clue() {
        let joint = audit("joint".into(), 7, 12).unwrap();
        assert_eq!(joint.answer, (3, 4));
        assert_eq!((joint.sum_only_count, joint.product_only_count), (3, 3));
        assert_eq!(joint.sum_only_alternative, Some((1, 6)));
        assert_eq!(joint.product_only_alternative, Some((1, 12)));
        let redundant = audit("redundant".into(), 6, 5).unwrap();
        assert!(redundant.sum_only_alternative.is_some());
        assert!(redundant.product_only_alternative.is_none());
        assert!(audit("no answer".into(), 7, 11).is_err());
    }

    #[test]
    fn excludes_equal_factors_and_bounds_the_search() {
        let square = audit("square".into(), 9, 18).unwrap();
        assert_eq!(square.answer, (3, 6));
        let square = audit("square".into(), 10, 9).unwrap();
        assert_eq!(square.product_only_count, 1); // (3, 3) is illegal.
        assert!(audit("invalid".into(), 0, 1).is_err());
    }
}
