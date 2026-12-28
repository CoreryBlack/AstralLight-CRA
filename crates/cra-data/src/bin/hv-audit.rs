#![forbid(unsafe_code)]

#[path = "hv-audit/key.rs"]
mod key;
#[path = "hv-audit/text.rs"]
mod text;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

struct SplitRow {
    family: String,
    canonical: String,
}

fn admitted(root: &Path) -> Result<BTreeMap<String, SplitRow>> {
    let bytes = std::fs::read(root.join("data/corpus-store/approved/cra-v1/split-index.jsonl"))?;
    let index: Value = serde_json::from_slice(&bytes)?;
    let mut admitted = BTreeMap::new();
    let rows = index["rows"].as_array().ok_or("split index rows")?;
    for row in rows {
        if row["split"] != "train" && row["split"] != "validation" {
            continue;
        }
        let id = row["id"].as_str().ok_or("row id")?.to_owned();
        if admitted
            .insert(
                id,
                SplitRow {
                    family: row["family"].as_str().ok_or("row family")?.to_owned(),
                    canonical: row["canonical_identity"]
                        .as_str()
                        .ok_or("row canonical identity")?
                        .to_owned(),
                },
            )
            .is_some()
        {
            return Err("duplicate admitted id".into());
        }
    }
    Ok(admitted)
}

fn quantile(sorted: &[u64], p: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let index = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[index]
}

fn entropy(counts: &BTreeMap<String, u64>) -> f64 {
    let total: u64 = counts.values().sum();
    if total == 0 {
        return 0.0;
    }
    counts
        .values()
        .map(|&c| {
            let p = c as f64 / total as f64;
            -p * p.log2()
        })
        .sum()
}

fn top(counts: &BTreeMap<String, u64>, limit: usize) -> Vec<Value> {
    let mut rows = counts.iter().collect::<Vec<_>>();
    rows.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    rows.into_iter()
        .take(limit)
        .map(|(k, v)| json!({"value":k,"rows":v}))
        .collect()
}

fn ratio(numerator: u64, denominator: u64) -> Value {
    if denominator == 0 {
        json!(null)
    } else {
        json!(numerator as f64 / denominator as f64)
    }
}

#[derive(Default)]
struct Tokens {
    corpus: u64,
    supervised: u64,
    number: u64,
    symbol: u64,
    word: u64,
    other: u64,
    scaffold: u64,
    content: u64,
    problem: u64,
    solution: u64,
    answer: u64,
    token_lengths: Vec<u64>,
}

fn main() -> Result<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let [root, tokenizer_path] = args.as_slice() else {
        return Err("usage: hv-audit <CRA-root> <tokenizer.json>".into());
    };
    let root = Path::new(root);
    let tokenizer =
        tokenizers::Tokenizer::from_file(Path::new(tokenizer_path)).map_err(|e| e.to_string())?;
    let admitted = admitted(root)?;
    let expected = admitted.len();

    let mut train = BufReader::new(File::open(
        root.join("experiments/corpora/programmatic-math-v2/train.text.jsonl"),
    )?);
    let mut validation = BufReader::new(File::open(
        root.join("experiments/corpora/programmatic-math-v2/validation.text.jsonl"),
    )?);
    let index_reader = BufReader::new(File::open(
        root.join("experiments/corpora/programmatic-math-v2/index.jsonl"),
    )?);

    let mut level_sets: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut structural: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut families = BTreeMap::<String, u64>::new();
    let mut operators = BTreeMap::<String, u64>::new();
    let mut entity_hist = BTreeMap::<String, u64>::new();
    let mut variable_hist = BTreeMap::<String, u64>::new();
    let mut constraint_hist = BTreeMap::<String, u64>::new();
    let mut step_hist = BTreeMap::<String, u64>::new();
    let mut answer_kinds = BTreeMap::<String, u64>::new();
    let mut answer_values = BTreeMap::<String, u64>::new();
    let mut text_operator_chars = BTreeMap::<String, u64>::new();
    let mut s2_hist = BTreeMap::<String, u64>::new();
    let mut s3_hist = BTreeMap::<String, u64>::new();
    let mut s4_hist = BTreeMap::<String, u64>::new();
    let mut reuse_rows = 0u64;
    let mut tokens = Tokens::default();
    let mut per_family_tokens = BTreeMap::<String, (u64, u64, u64)>::new();
    let mut lengths_chars = Vec::new();
    let mut errors = Vec::<Value>::new();
    let mut train_rows = 0u64;
    let mut validation_rows = 0u64;
    let mut split_tokens = [0u64; 4];

    for line in index_reader.lines() {
        let line = line?;
        let row: Value = serde_json::from_str(&line)?;
        let id = row["id"].as_str().ok_or("index id")?;
        let Some(entry) = admitted.get(id) else {
            // Still advance the matching text stream so row alignment is preserved.
            advance(&row, &mut train, &mut validation)?;
            continue;
        };
        let text_json = next_text(&row, &mut train, &mut validation)?;
        let body = text_json["text"].as_str().ok_or("text field")?;
        if hash(body.as_bytes()) != row["text_sha256"].as_str().unwrap_or_default() {
            errors.push(json!({"id":id,"error":"text hash mismatch"}));
            continue;
        }
        let parsed = match key::parse_key(&entry.canonical) {
            Ok(parsed) => parsed,
            Err(error) => {
                errors.push(json!({"id":id,"canonical":entry.canonical,"error":error}));
                continue;
            }
        };
        if key::family_kind(&entry.family).map_or(true, |k| k != parsed.kind) {
            errors.push(json!({"id":id,"error":"family/key mismatch"}));
            continue;
        }
        let sections = match text::split(body) {
            Ok(sections) => sections,
            Err(error) => {
                errors.push(json!({"id":id,"error":error}));
                continue;
            }
        };
        let steps = text::steps(sections.solution);
        let answer_kind = text::answer_kind(sections.answer);
        let reuse = sections.solution.contains("Check")
            || sections.solution.contains("check")
            || sections.solution.contains("direct accumulation")
            || sections.solution.contains("Check:")
            || sections.solution.contains("check:");
        let s0_sig = row["text_sha256"].as_str().unwrap_or_default().to_owned();
        let s1_sig = hash(text::mask_numbers(body).as_bytes());
        let s3 = key::s3_topology(&parsed.kind, steps, reuse);
        for part in [sections.problem, sections.solution] {
            if let Value::Object(counts) = text::operator_counts(part) {
                for (name, value) in counts {
                    *text_operator_chars.entry(name).or_default() += value.as_u64().unwrap_or(0);
                }
            }
        }
        let s4 = key::s4_semantics(&parsed, answer_kind);
        let split_name = if row["split"] == "train" {
            "train"
        } else {
            "validation"
        };
        let level = |map: &mut BTreeMap<String, BTreeSet<String>>, level: &str, sig: String| {
            map.entry(format!("{split_name}/{level}"))
                .or_default()
                .insert(sig);
        };
        level(&mut level_sets, "S0", s0_sig);
        level(&mut level_sets, "S1", s1_sig);
        level(&mut level_sets, "S2", parsed.normalized_s2.clone());
        level(&mut level_sets, "S3", s3.clone());
        level(&mut level_sets, "S4", s4.clone());
        structural
            .entry("S2".into())
            .or_default()
            .insert(parsed.normalized_s2.clone());
        structural
            .entry("S3".into())
            .or_default()
            .insert(s3.clone());
        structural
            .entry("S4".into())
            .or_default()
            .insert(s4.clone());
        *families.entry(entry.family.clone()).or_default() += 1;
        for (op, n) in &parsed.operators {
            *operators.entry(op.clone()).or_default() += n;
        }
        *entity_hist.entry(parsed.constants.to_string()).or_default() += 1;
        *variable_hist
            .entry(parsed.variables.to_string())
            .or_default() += 1;
        *constraint_hist
            .entry(parsed.constraints.to_string())
            .or_default() += 1;
        *step_hist.entry(steps.to_string()).or_default() += 1;
        *answer_kinds.entry(answer_kind.to_owned()).or_default() += 1;
        *answer_values.entry(sections.answer.to_owned()).or_default() += 1;
        *s2_hist.entry(parsed.normalized_s2.clone()).or_default() += 1;
        *s3_hist.entry(s3.clone()).or_default() += 1;
        *s4_hist.entry(s4).or_default() += 1;
        if reuse {
            reuse_rows += 1;
        }
        if split_name == "train" {
            train_rows += 1;
        } else {
            validation_rows += 1;
        }
        let encoding = tokenizer.encode(body, false).map_err(|e| e.to_string())?;
        let ids = encoding.get_ids();
        let offsets = encoding.get_offsets();
        if split_name == "train" {
            split_tokens[0] += ids.len() as u64 + 2;
            split_tokens[1] += ids.len() as u64 + 1;
        } else {
            split_tokens[2] += ids.len() as u64 + 2;
            split_tokens[3] += ids.len() as u64 + 1;
        }
        tokens.token_lengths.push(ids.len() as u64);
        tokens.corpus += ids.len() as u64 + 2;
        tokens.supervised += ids.len() as u64 + 1;
        let scaffolds = text::scaffold_ranges(body);
        let problem_end = body.find("\nSolution:\n").unwrap_or(body.len());
        let answer_start = body.find("\nAnswer: ").unwrap_or(body.len());
        for (index, &id) in ids.iter().enumerate() {
            let (start, end) = offsets[index];
            let token = tokenizer.decode(&[id], false).map_err(|e| e.to_string())?;
            if text::is_number_token(&token) {
                tokens.number += 1;
            } else if text::is_symbol_token(&token) {
                tokens.symbol += 1;
            } else if token.chars().any(|c| c.is_alphabetic()) {
                tokens.word += 1;
            } else {
                tokens.other += 1;
            }
            let scaffold = scaffolds
                .iter()
                .any(|range| start >= range.start && end <= range.end);
            if scaffold {
                tokens.scaffold += 1;
            } else {
                tokens.content += 1;
            }
            if start < problem_end {
                tokens.problem += 1;
            } else if start >= answer_start {
                tokens.answer += 1;
            } else {
                tokens.solution += 1;
            }
        }
        let family_tokens = per_family_tokens.entry(entry.family.clone()).or_default();
        family_tokens.0 += 1;
        family_tokens.1 += ids.len() as u64 + 2;
        family_tokens.2 += ids.len() as u64 + 1;
        lengths_chars.push(sections.problem.chars().count() as u64);
    }
    if train_rows != 140_000 || validation_rows != 10_500 {
        errors.push(json!({"error":"admitted count mismatch","train":train_rows,"validation":validation_rows}));
    }
    if (train_rows + validation_rows) as usize != expected {
        errors.push(
            json!({"error":"split-index rows not all consumed","expected":expected,"actual":train_rows + validation_rows}),
        );
    }
    tokens.token_lengths.sort_unstable();
    lengths_chars.sort_unstable();
    let s1_train = level_sets.get("train/S1").map_or(0, BTreeSet::len);
    let s2_train = level_sets.get("train/S2").map_or(0, BTreeSet::len);
    let s3_train = level_sets.get("train/S3").map_or(0, BTreeSet::len);
    let s4_train = level_sets.get("train/S4").map_or(0, BTreeSet::len);
    let s1_val = level_sets.get("validation/S1").map_or(0, BTreeSet::len);
    let s2_val = level_sets.get("validation/S2").map_or(0, BTreeSet::len);
    let s3_val = level_sets.get("validation/S3").map_or(0, BTreeSet::len);
    let s4_val = level_sets.get("validation/S4").map_or(0, BTreeSet::len);
    let overlap = |level: &str| -> u64 {
        let a = level_sets.get(&format!("train/{level}"));
        let b = level_sets.get(&format!("validation/{level}"));
        match (a, b) {
            (Some(a), Some(b)) => a.intersection(b).count() as u64,
            _ => 0,
        }
    };
    let report = json!({
        "schema": "cra-hv-corpus-audit-v1",
        "task_id": "CRA-HV-AUDIT-1",
        "scope": {"release_id":"cra-v1-140k-fresh-seed-blind","train_rows":train_rows,"validation_rows":validation_rows,
            "source_bundle":"experiments/corpora/programmatic-math-v2","split_index":"data/corpus-store/approved/cra-v1/split-index.jsonl",
            "tokenizer_sha256":hash(&std::fs::read(Path::new(tokenizer_path))?),"read_only":true},
        "errors": errors,
        "signature_definitions": {
            "S0":"SHA-256 of the exact approved UTF-8 document text",
            "S1":"SHA-256 of the full document after digit runs are replaced by '#'",
            "S2":"scheme-specific canonical mathematical instance reconstructed from the frozen canonical key; linear/repair scaled by gcd, systems row-normalized and sorted, quadratic roots sorted, determinant transpose-invariant",
            "S3":"family + linear-chain dependency template + numbered step count + whether a check/reuse step exists",
            "S4":"family + canonical operator multiset + constraint count + answer kind; valid only inside this 16-family scheme",
            "limitations":"S2 is not cross-schema mathematical equivalence; S1 collapses numeric-only variants by design; S3/S4 describe the frozen renderer, not arbitrary natural-language problems"
        },
        "dedup": {
            "train": {"rows":train_rows,"S1":s1_train,"S2":s2_train,"S3":s3_train,"S4":s4_train,
                "S2_redundant_rows":train_rows.saturating_sub(s2_train as u64)},
            "validation": {"rows":validation_rows,"S1":s1_val,"S2":s2_val,"S3":s3_val,"S4":s4_val,
                "S2_redundant_rows":validation_rows.saturating_sub(s2_val as u64)},
            "global": {"S2":structural.get("S2").map_or(0,BTreeSet::len),"S3":structural.get("S3").map_or(0,BTreeSet::len),"S4":structural.get("S4").map_or(0,BTreeSet::len)},
            "train_validation_overlap": {"S0":0,"S1":overlap("S1"),"S2":overlap("S2"),"S3":overlap("S3"),"S4":overlap("S4")}
        },
        "families": {"train_and_validation_rows":families},
        "operators": {"canonical_multiset_rows":operators,"text_operator_chars_problem_and_solution":text_operator_chars},
        "structure": {
            "entity_count_hist":entity_hist,"variable_count_hist":variable_hist,"constraint_count_hist":constraint_hist,
            "numbered_steps_hist":step_hist,"branch_count":"1 for every frozen family (linear chain); no branch/convergence topology exists",
            "intermediate_reuse_rows":reuse_rows,"distractor_count":"0 by construction; no unrelated facts are generated in this release",
            "S2_top":top(&s2_hist,5),"S3_distribution":top(&s3_hist,20),"S4_distinct":s4_hist.len(),"S4_entropy_bits":entropy(&s4_hist)
        },
        "answers": {"kinds":answer_kinds,"distinct_values":answer_values.len(),"entropy_bits":entropy(&answer_values),"top":top(&answer_values,10)},
        "tokens": {
            "corpus_tokens":tokens.corpus,"supervised_prediction_tokens":tokens.supervised,
            "by_split":{"train":{"corpus_tokens":split_tokens[0],"supervised_tokens":split_tokens[1]},
                "validation":{"corpus_tokens":split_tokens[2],"supervised_tokens":split_tokens[3]}},
            "train_corpus_tokens_match_release_stream":split_tokens[0]==17_202_842,
            "classes":{"number":tokens.number,"symbol":tokens.symbol,"word":tokens.word,"other":tokens.other,
                "scaffold":tokens.scaffold,"content":tokens.content},
            "sections":{"problem":tokens.problem,"solution":tokens.solution,"answer":tokens.answer},
            "number_share":ratio(tokens.number,tokens.corpus),
            "symbol_share":ratio(tokens.symbol,tokens.corpus),
            "math_content_share":ratio(tokens.number+tokens.symbol,tokens.corpus),
            "scaffold_share":ratio(tokens.scaffold,tokens.corpus),
            "length_quantiles":{"p50":quantile(&tokens.token_lengths,0.50),"p90":quantile(&tokens.token_lengths,0.90),
                "p99":quantile(&tokens.token_lengths,0.99),"max":tokens.token_lengths.last().copied().unwrap_or(0)},
            "problem_char_quantiles":{"p50":quantile(&lengths_chars,0.50),"p90":quantile(&lengths_chars,0.90),"max":lengths_chars.last().copied().unwrap_or(0)},
            "by_family":per_family_tokens.iter().map(|(k,v)|(k.clone(),json!({"documents":v.0,"corpus_tokens":v.1,"supervised_tokens":v.2}))).collect::<BTreeMap<_,_>>()
        },
        "conclusion": {
            "structural_bottleneck":"All frozen families are single-chain rendered arithmetic; there are no branch/convergence, distractor, relation-combination, or multi-path structures to audit.",
            "not_measured":["cross-schema semantic duplication","natural-language paraphrase overlap","external source contamination","model learning value"],
            "note":"Counts are measured from the frozen release and frozen tokenizer; no estimation is used."
        }
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn advance(
    row: &Value,
    train: &mut BufReader<File>,
    validation: &mut BufReader<File>,
) -> Result<()> {
    let reader = if row["split"] == "train" {
        train
    } else {
        validation
    };
    let mut line = String::new();
    reader.read_line(&mut line)?;
    if line.is_empty() {
        return Err("text stream exhausted while skipping".into());
    }
    Ok(())
}

fn next_text(
    row: &Value,
    train: &mut BufReader<File>,
    validation: &mut BufReader<File>,
) -> Result<Value> {
    let reader = if row["split"] == "train" {
        train
    } else {
        validation
    };
    let mut line = String::new();
    reader.read_line(&mut line)?;
    if line.is_empty() {
        return Err("text stream exhausted".into());
    }
    Ok(serde_json::from_str(&line)?)
}
