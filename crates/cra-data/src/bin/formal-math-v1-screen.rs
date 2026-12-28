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
const BASE: &str = "experiments/corpora/programmatic-math-v2";
const RESERVE: &str = "experiments/corpora/programmatic-math-reserve-v2";
const PINS: [(&str, &str, u64); 2] = [
    (
        BASE,
        "a56c44b6b8c4130e37c69d06c0deb13490b0550df9d0003cb06ce17144c941d9",
        285_000,
    ),
    (
        RESERVE,
        "7393cf8b5e0cb13eecd4afd167d407e091589ef24cd1f0327e7ebc5001b35656",
        1_096_000,
    ),
];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Text {
    text: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Prompt {
    id: String,
    prompt: String,
}

type Label = String;
#[derive(Default)]
struct Keys {
    exact: BTreeMap<String, Vec<Label>>,
    normalized: BTreeMap<String, Vec<Label>>,
    digits: BTreeMap<String, Vec<Label>>,
}

fn hash(b: impl AsRef<[u8]>) -> String {
    format!("{:x}", Sha256::digest(b))
}
fn normalized(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}
fn normalized_digits(s: &str) -> String {
    let mut output = String::with_capacity(s.len());
    let mut digit = false;
    for c in s.chars() {
        if c.is_ascii_digit() {
            if !digit {
                output.push('#');
            }
            digit = true;
        } else {
            digit = false;
            output.push(c);
        }
    }
    output
}

impl Keys {
    fn add(&mut self, label: &str, prompt: &str) {
        let n = normalized(prompt);
        for (map, d) in [
            (&mut self.exact, hash(prompt)),
            (&mut self.normalized, hash(&n)),
            (&mut self.digits, hash(normalized_digits(&n))),
        ] {
            map.entry(d).or_default().push(label.to_owned());
        }
    }
}

fn lines(path: &Path, mut callback: impl FnMut(&[u8]) -> Result<()>) -> Result<(u64, String)> {
    if !path.symlink_metadata()?.is_file() {
        return Err("not a regular comparison member".into());
    }
    let mut reader = BufReader::new(File::open(path)?);
    let mut buffer = Vec::new();
    let mut n = 0u64;
    let mut h = Sha256::new();
    loop {
        buffer.clear();
        let len = (&mut reader).take(8193).read_until(b'\n', &mut buffer)?;
        if len == 0 {
            break;
        }
        if len > 8192 || buffer.last() != Some(&b'\n') {
            return Err("invalid comparison JSONL framing".into());
        }
        h.update(&buffer);
        n += 1;
        callback(&buffer)?;
    }
    Ok((n, format!("{:x}", h.finalize())))
}

type MatchCounts = [BTreeMap<String, u64>; 3];

fn scan_train(path: &Path, keys: &Keys) -> Result<(u64, String, MatchCounts)> {
    let mut counts = std::array::from_fn(|_| BTreeMap::new());
    let (rows, digest) = lines(path, |raw| {
        let Text { text } = serde_json::from_slice(raw)?;
        let prompt = text
            .strip_prefix("Problem: ")
            .and_then(|s| s.split_once("\nSolution:\n"))
            .map(|(p, _)| p)
            .ok_or("unsegmented candidate payload")?;
        let n = normalized(prompt);
        for ((table, key), counts) in [
            (&keys.exact, hash(prompt)),
            (&keys.normalized, hash(&n)),
            (&keys.digits, hash(normalized_digits(&n))),
        ]
        .into_iter()
        .zip(&mut counts)
        {
            if let Some(ids) = table.get(&key) {
                for id in ids {
                    *counts.entry(id.clone()).or_default() += 1;
                }
            }
        }
        Ok(())
    })?;
    Ok((rows, digest, counts))
}

#[derive(Deserialize)]
struct ExclusionRow {
    id: String,
    split: String,
    e_code: String,
    match_group_id: String,
    normalized_question_sha256: String,
}

fn exclusions(path: &Path, pin: &str) -> Result<BTreeMap<String, ExclusionRow>> {
    let mut rows = BTreeMap::new();
    let mut groups = BTreeMap::new();
    let (count, digest) = lines(path, |raw| {
        let value: Value = serde_json::from_slice(raw)?;
        if [
            "prompt",
            "answer",
            "solution",
            "reference",
            "worked_reference",
        ]
        .iter()
        .any(|key| value.get(key).is_some())
        {
            return Err("public exclusion index contains payload fields".into());
        }
        let mut row: ExclusionRow = serde_json::from_value(value)?;
        if let Some(code) = row.e_code.strip_prefix("E0") {
            row.e_code = format!("E{code}");
        }
        let cohort = format!("{}/{}", row.split, row.e_code);
        if row.match_group_id.is_empty()
            || groups
                .entry(row.match_group_id.clone())
                .or_insert(cohort.clone())
                != &cohort
            || !matches!(
                row.e_code.as_str(),
                "E1" | "E2" | "E3" | "E4" | "E5" | "E6" | "E7" | "E8"
            )
            || rows.insert(row.id.clone(), row).is_some()
        {
            return Err("invalid exclusion cohort or duplicate identity".into());
        }
        Ok(())
    })?;
    if count == 0 || digest != pin {
        return Err("unpinned or empty public exclusion index".into());
    }
    Ok(rows)
}

fn cohort_counts(
    cohorts: &BTreeMap<String, String>,
    counts: &MatchCounts,
) -> BTreeMap<String, [u64; 3]> {
    let mut totals = BTreeMap::new();
    for (id, cohort) in cohorts {
        let sum = totals.entry(cohort.clone()).or_insert([0; 3]);
        for (out, table) in sum.iter_mut().zip(counts) {
            *out += table.get(id).copied().unwrap_or_default();
        }
    }
    totals
}

fn read_report(
    root: &Path,
    inputs: [(&str, &Path, &str); 2],
    index: (&Path, &str),
    additional: &[(String, String)],
) -> Result<Value> {
    let mut keys = Keys::default();
    let mut seen = BTreeSet::new();
    let mut authorities = BTreeMap::new();
    let mut index_rows = exclusions(index.0, index.1)?;
    let mut cohorts = BTreeMap::new();
    let mut cohort_sizes = BTreeMap::<String, u64>::new();
    for (name, path, expected) in inputs {
        let (n, digest) = lines(path, |raw| {
            let row: Prompt = serde_json::from_slice(raw)?;
            if row.prompt.trim().is_empty()
                || row.id != hash(&row.prompt)
                || !seen.insert(row.id.clone())
            {
                return Err("evaluation prompt, identity or cross-split duplicate mismatch".into());
            }
            let exclusion = index_rows
                .remove(&row.id)
                .ok_or("public prompt missing from exclusion index")?;
            if exclusion.split != name
                || exclusion.normalized_question_sha256 != hash(normalized(&row.prompt))
            {
                return Err("public prompt/index normalized identity mismatch".into());
            }
            let label = format!("{name}/{}", row.id);
            let cohort = format!("{name}/{}", exclusion.e_code);
            *cohort_sizes.entry(cohort.clone()).or_default() += 1;
            keys.add(&label, &row.prompt);
            cohorts.insert(label, cohort);
            Ok(())
        })?;
        if n == 0 || digest != expected {
            return Err("unpinned or empty evaluation input".into());
        }
        authorities.insert(name, json!({"rows":n,"sha256":digest}));
    }
    if !index_rows.is_empty() {
        return Err("unjoined public exclusion identities".into());
    }
    let mut streams = Vec::new();
    for (path, pin, rows) in PINS {
        let dir = root.join(path);
        let bytes = fs::read(dir.join("manifest.json"))?;
        if hash(&bytes) != pin {
            return Err("historical comparison manifest drift".into());
        }
        let m: Value = serde_json::from_slice(&bytes)?;
        let (n, digest, counts) = scan_train(&dir.join("train.text.jsonl"), &keys)?;
        if rows != n || m["files"]["train.text.jsonl"]["sha256"] != digest {
            return Err("historical comparison payload drift".into());
        }
        let by_cohort = cohort_counts(&cohorts, &counts);
        let [exact, normalized, lexical_digit_mask] = counts;
        streams.push(json!({"source":path,"train_rows":n,"manifest_sha256":pin,"train_sha256":digest,"counts_by_cohort":by_cohort,
            "exact_by_evaluation_id":exact,"whitespace_normalized_by_evaluation_id":normalized,"lexical_digit_mask_candidate_by_evaluation_id":lexical_digit_mask}));
    }
    for (path, expected) in additional {
        let source = Path::new(path);
        if !source
            .components()
            .all(|c| matches!(c, std::path::Component::Normal(_)))
        {
            return Err("additional comparison path must be project-relative".into());
        }
        let (n, digest, counts) = scan_train(&root.join(source), &keys)?;
        if n == 0 || digest != *expected {
            return Err("additional train content not pinned".into());
        }
        let by_cohort = cohort_counts(&cohorts, &counts);
        let [exact, normalized, lexical_digit_mask] = counts;
        streams.push(json!({"source":path,"train_rows":n,"train_sha256":digest,"counts_by_cohort":by_cohort,
            "exact_by_evaluation_id":exact,"whitespace_normalized_by_evaluation_id":normalized,"lexical_digit_mask_candidate_by_evaluation_id":lexical_digit_mask}));
    }
    Ok(
        json!({"schema":"cra-formal-math-v1-public-eval-v2-text-screen-v1","status":"public_text_screen_only","formal_clearance":false,
        "evaluation":authorities,"exclusion_index_sha256":index.1,"evaluation_rows_by_cohort":cohort_sizes,
        "streams":streams,"cohort_count_order":["exact","whitespace_normalized","lexical_digit_mask"],
        "predicate":"case-sensitive exact strings; Unicode whitespace normalized; digit-run masked diagnostic",
        "unverified":["canonical mathematical equivalence of cross-schema examples", "paraphrase and translations", "private final blind and external exam", "unreviewed external material", "train inputs not listed in streams"]}),
    )
}

fn main() -> Result<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let [
        root,
        dev,
        research,
        dev_sha,
        research_sha,
        index,
        index_sha,
        additional @ ..,
    ] = args.as_slice()
    else {
        return Err("usage: formal-math-v1-screen <CRA-root> <dev-prompts.jsonl> <research-prompts.jsonl> <dev-sha256> <research-sha256> <exclusion-index.jsonl> <index-sha256> [<project-relative-train.jsonl> <train-sha256>]...".into());
    };
    let utf8 =
        |value: &std::ffi::OsString| value.to_str().map(str::to_owned).ok_or("non-UTF8 argument");
    let mut pairs = additional.chunks_exact(2);
    let additional = pairs
        .by_ref()
        .map(|pair| Ok((utf8(&pair[0])?, utf8(&pair[1])?)))
        .collect::<std::result::Result<Vec<_>, &str>>()?;
    if !pairs.remainder().is_empty() {
        return Err("additional train path requires a SHA-256 pin".into());
    }
    let result = read_report(
        Path::new(root),
        [
            ("development", Path::new(dev), &utf8(dev_sha)?),
            ("research-v1", Path::new(research), &utf8(research_sha)?),
        ],
        (Path::new(index), &utf8(index_sha)?),
        &additional,
    )?;
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_cross_split_groups_and_bad_index_pins() {
        let path =
            std::env::temp_dir().join(format!("cra-public-screen-{}.jsonl", std::process::id()));
        struct Fixture(std::path::PathBuf);
        impl Drop for Fixture {
            fn drop(&mut self) {
                let _ = fs::remove_file(&self.0);
            }
        }
        let mut file = fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)
            .unwrap();
        let fixture = Fixture(path);
        use std::io::Write;
        let row = |id, split, group| {
            json!({"id":id,"split":split,"e_code":"E01","match_group_id":group,
            "normalized_question_sha256":hash("synthetic prompt")})
        };
        let dev = row("d", "development", "g");
        let valid = format!("{dev}\n{}\n", row("r", "research-v1", "h"));
        file.write_all(valid.as_bytes()).unwrap();
        assert_eq!(
            exclusions(&fixture.0, &hash(&valid)).unwrap()["d"].e_code,
            "E1"
        );
        assert!(exclusions(&fixture.0, &hash("not the index")).is_err());
        let invalid = format!("{dev}\n{}\n", row("r", "research-v1", "g"));
        fs::write(&fixture.0, &invalid).unwrap();
        let err = exclusions(&fixture.0, &hash(&invalid)).err().unwrap();
        assert_eq!(
            err.to_string(),
            "invalid exclusion cohort or duplicate identity"
        );
    }

    #[test]
    fn keeps_exact_whitespace_and_structure_hint_separate() {
        let mut keys = Keys::default();
        keys.add("development/one", "Find  2 + 3.");
        assert!(!keys.exact.contains_key(&hash("Find 2 + 3.")));
        assert!(
            keys.normalized
                .contains_key(&hash(normalized("Find\t2 + 3.")))
        );
        assert!(
            keys.digits
                .contains_key(&hash(normalized_digits("Find 100 + 40.")))
        );
        assert!(
            !keys
                .digits
                .contains_key(&hash(normalized_digits("Find 100 - 40.")))
        );
    }
}
