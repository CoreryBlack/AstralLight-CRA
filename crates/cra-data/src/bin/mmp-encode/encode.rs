use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

const TOKENIZER: &str = "data/corpus-store/approved/cra-v1/tokenizer.json";
const TOKENIZER_SHA: &str = "346e10ff8f2b4a440365970b0f0ffcf52390aaca8898759537ecf26ad020dfa7";
const CONTEXT: usize = 1024;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

struct Ledger {
    documents: usize,
    corpus_tokens: usize,
    supervised_tokens: usize,
    lengths: Vec<usize>,
    over_context: usize,
    spans: usize,
    span_failures: usize,
}

pub fn run() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [root, pilot] = args.as_slice() else {
        return Err("usage: mmp-encode ROOT PILOT_DIR".into());
    };
    let root = Path::new(root);
    let pilot = Path::new(pilot);
    for output in [
        "token-ledger.json",
        "token-spans.jsonl",
        "token-lengths.jsonl",
    ] {
        if pilot.join(output).exists() {
            return Err(format!("refusing to overwrite {output}").into());
        }
    }
    let bytes = fs::read(root.join(TOKENIZER))?;
    if digest(&bytes) != TOKENIZER_SHA {
        return Err("frozen tokenizer digest mismatch".into());
    }
    let tokenizer = tokenizers::Tokenizer::from_bytes(bytes).map_err(|e| e.to_string())?;
    if tokenizer.get_vocab_size(true) != 8192 {
        return Err("frozen tokenizer vocabulary mismatch".into());
    }
    let mut sidecars: BTreeMap<String, Value> = BTreeMap::new();
    for line in BufReader::new(File::open(pilot.join("relation-sidecars.jsonl"))?).lines() {
        let row: Value = serde_json::from_str(&line?)?;
        let path_id = row["path_id"].as_str().ok_or("sidecar path id")?.to_owned();
        sidecars.insert(path_id, row);
    }
    let mut ledger = Ledger {
        documents: 0,
        corpus_tokens: 0,
        supervised_tokens: 0,
        lengths: Vec::new(),
        over_context: 0,
        spans: 0,
        span_failures: 0,
    };
    let mut spans_out = BufWriter::new(File::create(pilot.join("token-spans.jsonl"))?);
    let mut lengths_out = BufWriter::new(File::create(pilot.join("token-lengths.jsonl"))?);
    for line in BufReader::new(File::open(pilot.join("solution-graphs.jsonl"))?).lines() {
        let row: Value = serde_json::from_str(&line?)?;
        let path_id = row["path_id"].as_str().ok_or("path id")?.to_owned();
        let text = row["solution_text"].as_str().ok_or("solution text")?;
        let encoding = tokenizer.encode(text, false).map_err(|e| e.to_string())?;
        let ids = encoding.get_ids();
        let corpus = ids.len() + 2;
        ledger.documents += 1;
        ledger.corpus_tokens += corpus;
        ledger.supervised_tokens += ids.len() + 1;
        ledger.lengths.push(corpus);
        if corpus > CONTEXT {
            ledger.over_context += 1;
        }
        let mut spans = Vec::new();
        if let Some(sidecar) = sidecars.get(&path_id) {
            for entity in sidecar["entities"].as_array().into_iter().flatten() {
                let start = entity["start_byte"].as_u64().ok_or("entity start")? as usize;
                let end = entity["end_byte"].as_u64().ok_or("entity end")? as usize;
                if start >= end || end > text.len() {
                    ledger.span_failures += 1;
                    continue;
                }
                let overlaps = |(a, b): &(usize, usize)| *a < end && start < *b;
                let first = encoding.get_offsets().iter().position(overlaps);
                let last = encoding.get_offsets().iter().rposition(overlaps);
                if let (Some(first), Some(last)) = (first, last) {
                    spans.push(json!({
                        "entity_id": entity["entity_id"], "label": entity["label"],
                        "start_byte": start, "end_byte": end,
                        "first_token_with_bos": first + 1,
                        "end_token_exclusive_with_bos": last + 2,
                        "exact_token_boundaries": encoding.get_offsets()[first].0 == start
                            && encoding.get_offsets()[last].1 == end,
                        "visible_after_step": entity["visible_after_step"],
                    }));
                    ledger.spans += 1;
                } else {
                    ledger.span_failures += 1;
                }
            }
        }
        writeln!(
            spans_out,
            "{}",
            json!({"path_id": path_id, "problem_id": row["problem_id"], "spans": spans})
        )?;
        writeln!(
            lengths_out,
            "{}",
            json!({"path_id": path_id, "problem_id": row["problem_id"], "corpus_tokens": corpus,
                   "supervised_tokens": corpus - 1})
        )?;
    }
    spans_out.flush()?;
    lengths_out.flush()?;
    ledger.lengths.sort_unstable();
    let n = ledger.lengths.len();
    let quantile = |p: usize| ledger.lengths[(p * n).div_ceil(100).max(1) - 1];
    let ledger_json = json!({
        "schema": "cra-mmp-token-ledger-v1", "tokenizer_sha256": TOKENIZER_SHA,
        "vocab": 8192, "special_tokens": {"bos": 0, "eos": 1, "pad": 2}, "context": CONTEXT,
        "documents": ledger.documents, "corpus_tokens": ledger.corpus_tokens,
        "supervised_tokens": ledger.supervised_tokens,
        "supervised_fraction": ledger.supervised_tokens as f64 / ledger.corpus_tokens as f64,
        "mean_corpus_tokens": ledger.corpus_tokens as f64 / n as f64,
        "max_document_tokens": ledger.lengths[n - 1],
        "quantiles": {"p50": quantile(50), "p90": quantile(90), "p99": quantile(99)},
        "documents_over_context": ledger.over_context,
        "truncation": "none; over-context documents are isolated, never truncated",
        "token_spans": ledger.spans, "token_span_failures": ledger.span_failures,
        "packing": "NOT_RUN for Pilot (documents are independent; no packed stream was built)",
        "note": "corpus counts include BOS and EOS; supervised counts exclude BOS and include EOS",
    });
    fs::write(
        pilot.join("token-ledger.json"),
        serde_json::to_string_pretty(&ledger_json)? + "\n",
    )?;
    println!(
        "{}",
        json!({"documents": ledger.documents, "corpus_tokens": ledger.corpus_tokens,
                          "spans": ledger.spans, "span_failures": ledger.span_failures,
                          "over_context": ledger.over_context})
    );
    Ok(())
}
