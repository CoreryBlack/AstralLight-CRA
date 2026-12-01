use super::{Result, digest, require};
use crate::quality_keys::stem_digest;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;

const MAIN: &str = "a56c44b6b8c4130e37c69d06c0deb13490b0550df9d0003cb06ce17144c941d9";
const RESERVE: &str = "7393cf8b5e0cb13eecd4afd167d407e091589ef24cd1f0327e7ebc5001b35656";
type Hash = [u8; 32];

#[derive(Deserialize)]
struct IndexRow {
    family: String,
    id: String,
    split: String,
    canonical_key: String,
    text_sha256: String,
    bytes: usize,
}
#[derive(Deserialize)]
struct TextRow {
    text: String,
}

#[derive(Default)]
pub struct Train {
    pub sources: BTreeMap<String, Value>,
    pub families: BTreeMap<String, usize>,
    pub max_prompt_bytes: usize,
    pub max_linear_solution_abs: i64,
    pub linear_coefficients: HashSet<i64>,
    pub linear_offsets: HashSet<i64>,
    pub(crate) stems: HashSet<Hash>,
    prompts: HashSet<Hash>,
    shapes: HashMap<String, String>,
    arithmetic_train: HashMap<(i64, i64, i64), Hash>,
    pub composition_inputs: Vec<([i64; 4], Hash)>,
}

fn next_line(reader: &mut impl BufRead, buffer: &mut Vec<u8>, hash: &mut Sha256) -> Result<bool> {
    buffer.clear();
    if reader.read_until(b'\n', buffer)? == 0 {
        return Ok(false);
    }
    require(buffer.ends_with(b"\n"), "unterminated corpus row")?;
    hash.update(&*buffer);
    Ok(true)
}

pub fn v2_prompt(text: &str) -> Result<&str> {
    let (prompt, _) = text
        .strip_prefix("Problem: ")
        .and_then(|text| text.split_once("\nSolution:"))
        .ok_or("unexpected v2 text framing")?;
    Ok(prompt)
}

// This intentionally preserves sign, whitespace and punctuation, in addition to words.
fn shape(prompt: &str) -> String {
    let mut prior = false;
    let mut result = String::with_capacity(prompt.len());
    for c in prompt.chars() {
        if c.is_ascii_digit() {
            if !prior {
                result.push('#');
            }
            prior = true;
        } else {
            result.push(c);
            prior = false;
        }
    }
    result
}

impl Train {
    pub fn load(main: &Path, reserve: &Path) -> Result<Self> {
        let mut train = Self::default();
        train.load_source(main, "programmatic-math-v2", MAIN, None)?;
        train.load_source(reserve, "programmatic-math-reserve-v2", RESERVE, Some(MAIN))?;
        Ok(train)
    }

    fn load_source(
        &mut self,
        root: &Path,
        name: &str,
        expected_hash: &str,
        excluded_main: Option<&str>,
    ) -> Result<()> {
        let manifest = fs::read(root.join("manifest.json"))?;
        require(
            digest(&manifest) == expected_hash,
            format!("not the pinned {name} bundle"),
        )?;
        let manifest: Value = serde_json::from_slice(&manifest)?;
        require(
            manifest["excluded_training_manifest_sha256"].as_str() == excluded_main,
            "unexpected reserve ancestry",
        )?;
        let train = self;
        let mut source_families = BTreeMap::new();
        let mut source_count = 0u64;
        let mut index = BufReader::new(File::open(root.join("index.jsonl"))?);
        let mut text = BufReader::new(File::open(root.join("train.text.jsonl"))?);
        let (mut index_hash, mut text_hash) = (Sha256::new(), Sha256::new());
        let (mut a, mut b) = (Vec::new(), Vec::new());
        let mut ids = HashSet::new();
        let mut validation_count = 0u64;
        while next_line(&mut index, &mut a, &mut index_hash)? {
            let row: IndexRow = serde_json::from_slice(&a)?;
            require(ids.insert(row.id), "duplicate v2 index ID")?;
            if row.split == "validation" {
                validation_count += 1;
                continue;
            }
            require(row.split == "train", "unexpected v2 split")?;
            require(
                next_line(&mut text, &mut b, &mut text_hash)?,
                "truncated v2 train text",
            )?;
            let TextRow { text } = serde_json::from_slice(&b)?;
            require(
                text.len() == row.bytes && digest(text.as_bytes()) == row.text_sha256,
                "index/text mismatch",
            )?;
            let prompt = v2_prompt(&text)?;
            train.max_prompt_bytes = train.max_prompt_bytes.max(prompt.len());
            *train.families.entry(row.family.clone()).or_default() += 1;
            *source_families.entry(row.family.clone()).or_default() += 1;
            source_count += 1;
            let stem = stem_digest(&row.canonical_key)?;
            require(train.stems.insert(stem), "duplicate v2 training stem")?;
            require(
                train.prompts.insert(Sha256::digest(prompt).into()),
                "duplicate v2 training prompt",
            )?;
            train
                .shapes
                .entry(shape(prompt))
                .or_insert_with(|| row.family.clone());
            let mut args = row.canonical_key.split(':');
            let kind = args.next().ok_or("missing v2 key kind")?;
            match kind {
                "linear" | "repair" => {
                    let mut num = args.map(str::parse::<i64>);
                    train
                        .linear_coefficients
                        .insert(num.next().ok_or("missing linear coefficient")??);
                    train
                        .linear_offsets
                        .insert(num.next().ok_or("missing linear offset")??);
                    train.max_linear_solution_abs = train
                        .max_linear_solution_abs
                        .max(num.next().ok_or("missing linear solution")??.abs());
                }
                "arith" | "m2" => {
                    let values = args
                        .map(str::parse::<i64>)
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    match (kind, values.as_slice()) {
                        ("arith", [a, d, n]) => {
                            train.arithmetic_train.insert((*a, *d, *n), stem);
                        }
                        ("m2", [a, b, c, d])
                            if values.iter().all(|v| *v != 0)
                                && (1..=90).contains(&(a * d - b * c).abs()) =>
                        {
                            train.composition_inputs.push(([*a, *b, *c, *d], stem))
                        }
                        ("m2", [_, _, _, _]) => (),
                        _ => return Err("bad v2 component key".into()),
                    }
                }
                _ => (),
            }
        }
        require(
            !next_line(&mut text, &mut b, &mut text_hash)?,
            "unindexed v2 train text",
        )?;
        let index_hash = format!("{:x}", index_hash.finalize());
        let train_hash = format!("{:x}", text_hash.finalize());
        require(
            manifest["files"]["index.jsonl"]["sha256"] == index_hash
                && manifest["files"]["train.text.jsonl"]["sha256"] == train_hash,
            "v2 content hash mismatch",
        )?;
        require(
            manifest["counts"]["train"].as_u64() == Some(source_count)
                && manifest["counts"]["validation"].as_u64() == Some(validation_count),
            "v2 split count mismatch",
        )?;
        let expected = manifest["families"]
            .as_array()
            .ok_or("missing v2 manifest families")?
            .iter()
            .filter(|f| f["split"] == "train")
            .map(|f| {
                Ok((
                    f["id"].as_str().ok_or("no v2 family ID")?.to_owned(),
                    f["count"].as_u64().ok_or("no v2 family count")? as usize,
                ))
            })
            .collect::<Result<BTreeMap<_, _>>>()?;
        require(expected == source_families, "v2 family counts mismatch")?;
        train.sources.insert(name.into(), json!({"manifest_sha256":expected_hash,"index_sha256":index_hash,"train_text_sha256":train_hash,"joined_train_rows":source_count,"validation_index_rows":validation_count,"train_families":source_families}));
        Ok(())
    }

    pub fn prompt_seen(&self, prompt: &str) -> bool {
        self.prompts.contains(&Hash::from(Sha256::digest(prompt)))
    }

    pub fn shape_match(&self, prompt: &str) -> Option<&str> {
        self.shapes.get(&shape(prompt)).map(String::as_str)
    }

    pub fn arithmetic_component(&self, first: i64, difference: i64, terms: i64) -> Option<Hash> {
        self.arithmetic_train
            .get(&(first, difference, terms))
            .copied()
    }
}
