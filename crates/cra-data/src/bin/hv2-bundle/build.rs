use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

const TOKENIZER: &str = "data/corpus-store/approved/cra-v1/tokenizer.json";
const TOKENIZER_SHA: &str = "346e10ff8f2b4a440365970b0f0ffcf52390aaca8898759537ecf26ad020dfa7";
const CONTEXT: usize = 1024;
const GENERATION_BUDGET: usize = 192;
const INSTRUCTION: &str =
    "\n\nSolve the problem. Give the final result on its own line as Answer: <value>.";

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Deserialize)]
struct Row {
    id: String,
    split: String,
    group: String,
    stratum: String,
    prompt: String,
    answer: String,
    answer_kind: String,
    steps: BTreeMap<String, String>,
    #[serde(default)]
    accepted_answers: Vec<String>,
    cluster: String,
    variant: Option<String>,
    structure: Value,
    annotations: Value,
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn writer(dir: &Path, file: &str) -> Result<BufWriter<File>> {
    Ok(BufWriter::new(File::create_new(dir.join(file))?))
}

fn json_line(file: &mut impl Write, value: Value) -> Result<()> {
    serde_json::to_writer(&mut *file, &value)?;
    file.write_all(b"\n")?;
    Ok(())
}

fn encode(tokenizer: &tokenizers::Tokenizer, text: &str) -> Result<tokenizers::Encoding> {
    let encoding = tokenizer.encode(text, false).map_err(|e| e.to_string())?;
    if encoding.get_ids().iter().any(|id| *id < 3 || *id >= 8192) {
        return Err("special or out-of-vocabulary token in text".into());
    }
    Ok(encoding)
}

fn align_spans(
    value: &Value,
    path: &mut Vec<String>,
    raw_prompt: &str,
    offsets: &[(usize, usize)],
    out: &mut Vec<Value>,
) -> Result<()> {
    match value {
        Value::Object(fields) => {
            if fields.contains_key("start_byte") || fields.contains_key("end_byte") {
                let position = |key| {
                    fields
                        .get(key)
                        .and_then(Value::as_u64)
                        .and_then(|n| usize::try_from(n).ok())
                        .ok_or("invalid annotation offset")
                };
                let (start, end) = (position("start_byte")?, position("end_byte")?);
                let anchor = raw_prompt
                    .get(start..end)
                    .filter(|text| !text.is_empty())
                    .ok_or("annotation outside raw visible prompt")?;
                if fields.get("text").and_then(Value::as_str) != Some(anchor) {
                    return Err("annotation bytes do not match the annotated surface form".into());
                }
                let overlaps = |&(a, b): &(usize, usize)| a < end && start < b;
                let first = offsets
                    .iter()
                    .position(overlaps)
                    .ok_or("annotation has no token alignment")?;
                let last = offsets
                    .iter()
                    .rposition(overlaps)
                    .ok_or("annotation has no last token")?;
                out.push(json!({
                    "path": path, "start_byte": start, "end_byte": end,
                    "first_token_with_bos": first + 1, "end_token_exclusive_with_bos": last + 2,
                    "exact_token_boundaries": offsets[first].0 == start && offsets[last].1 == end,
                }));
            }
            for (key, item) in fields {
                path.push(key.clone());
                align_spans(item, path, raw_prompt, offsets, out)?;
                path.pop();
            }
        }
        Value::Array(items) => {
            for (index, item) in items.iter().enumerate() {
                path.push(index.to_string());
                align_spans(item, path, raw_prompt, offsets, out)?;
                path.pop();
            }
        }
        _ => {}
    }
    Ok(())
}

struct Bundle {
    prompts: BufWriter<File>,
    references: BufWriter<File>,
    annotations: BufWriter<File>,
    index: BufWriter<File>,
    prefix_ids: BufWriter<File>,
    target_ids: BufWriter<File>,
    lengths: Vec<usize>,
    prompt_tokens: usize,
    supervised_tokens: usize,
    longest_prompt: usize,
    strata: BTreeMap<String, usize>,
}

impl Bundle {
    fn new(dir: &Path) -> Result<Self> {
        fs::create_dir(dir)?;
        Ok(Self {
            prompts: writer(dir, "prompts.jsonl")?,
            references: writer(dir, "references.jsonl")?,
            annotations: writer(dir, "annotations.jsonl")?,
            index: writer(dir, "structure-index.jsonl")?,
            prefix_ids: writer(dir, "prefix-ids.jsonl")?,
            target_ids: writer(dir, "teacher-forced-targets.jsonl")?,
            lengths: Vec::new(),
            prompt_tokens: 0,
            supervised_tokens: 0,
            longest_prompt: 0,
            strata: BTreeMap::new(),
        })
    }

    fn add(&mut self, row: Row, tokenizer: &tokenizers::Tokenizer) -> Result<()> {
        let prompt = format!("{}{}", row.prompt, INSTRUCTION);
        let encoded = encode(tokenizer, &prompt)?;
        let mut prefix = vec![0];
        prefix.extend_from_slice(encoded.get_ids());
        let response = format!("\nAnswer: {}", row.answer);
        let mut target = encode(tokenizer, &response)?.get_ids().to_vec();
        let mut spans = Vec::new();
        align_spans(
            &row.annotations,
            &mut Vec::new(),
            &row.prompt,
            encoded.get_offsets(),
            &mut spans,
        )?;
        target.push(1);
        if prefix.len() + GENERATION_BUDGET > CONTEXT || target.len() > GENERATION_BUDGET {
            return Err(format!("{} exceeds independently reserved context/budget", row.id).into());
        }
        self.longest_prompt = self.longest_prompt.max(prefix.len());
        self.prompt_tokens += prefix.len();
        self.supervised_tokens += target.len();
        self.lengths.push(prefix.len() + target.len());
        *self
            .strata
            .entry(format!("{}/{}", row.group, row.stratum))
            .or_default() += 1;
        json_line(&mut self.prompts, json!({"id": row.id, "prompt": prompt}))?;
        let mut reference = json!({
            "id": row.id, "group": row.group, "stratum": row.stratum, "answer": row.answer,
            "answer_kind": row.answer_kind, "steps": row.steps, "accepted_answers": row.accepted_answers,
            "cluster": row.cluster,
        });
        if let Some(variant) = &row.variant {
            reference["variant"] = json!(variant);
        }
        json_line(&mut self.references, reference)?;
        json_line(
            &mut self.annotations,
            json!({"id": row.id, "annotations": row.annotations, "token_spans": spans}),
        )?;
        json_line(
            &mut self.index,
            json!({
                "id": row.id, "group": row.group, "stratum": row.stratum, "cluster": row.cluster,
                "raw_prompt_sha256": digest(row.prompt.as_bytes()), "structure": row.structure,
            }),
        )?;
        json_line(
            &mut self.prefix_ids,
            json!({"id": row.id, "prefix_ids": prefix}),
        )?;
        json_line(
            &mut self.target_ids,
            json!({"id": row.id, "target_ids": target}),
        )?;
        Ok(())
    }

    fn finish(mut self, dir: &Path) -> Result<()> {
        for writer in [
            &mut self.prompts,
            &mut self.references,
            &mut self.annotations,
            &mut self.index,
            &mut self.prefix_ids,
            &mut self.target_ids,
        ] {
            writer.flush()?;
        }
        if self.lengths.is_empty() {
            return Err("empty split".into());
        }
        self.lengths.sort_unstable();
        let n = self.lengths.len();
        let quantile = |p: usize| self.lengths[(p * n).div_ceil(100) - 1];
        let corpus_tokens = self.prompt_tokens + self.supervised_tokens;
        let metrics = json!({
            "schema": "cra-hv2-evaluation-stream-v1", "tokenizer_sha256": TOKENIZER_SHA,
            "vocab": 8192, "context": CONTEXT, "generation_budget": GENERATION_BUDGET,
            "documents": n, "input_tokens_including_bos": self.prompt_tokens,
            "teacher_forced_target_tokens_including_eos": self.supervised_tokens,
            "evaluation_transcript_tokens": corpus_tokens,
            "target_token_ratio": self.supervised_tokens as f64 / corpus_tokens as f64,
            "mean_transcript_tokens": corpus_tokens as f64 / n as f64,
            "longest_prompt_including_bos": self.longest_prompt,
            "transcript_quantiles": {"p50": quantile(50), "p90": quantile(90), "p99": quantile(99), "max": quantile(100)},
            "padding_or_truncation": 0, "packing": "unpacked; each question is an independent context", "by_stratum": self.strata,
        });
        let mut file = writer(dir, "token-metrics.json")?;
        serde_json::to_writer_pretty(&mut file, &metrics)?;
        file.write_all(b"\n")?;
        file.flush()?;
        Ok(())
    }
}

pub fn run() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [root, output, inputs @ ..] = args.as_slice() else {
        return Err("usage: hv2-bundle ROOT NEW-OUTPUT INPUT.jsonl ...".into());
    };
    if inputs.is_empty() {
        return Err("no inputs".into());
    }
    let bytes = fs::read(Path::new(root).join(TOKENIZER))?;
    if digest(&bytes) != TOKENIZER_SHA {
        return Err("frozen tokenizer SHA-256 mismatch".into());
    }
    let tokenizer = tokenizers::Tokenizer::from_bytes(bytes).map_err(|e| e.to_string())?;
    if tokenizer.get_vocab_size(true) != 8192 {
        return Err("frozen tokenizer vocabulary mismatch".into());
    }
    let output = Path::new(output);
    fs::create_dir(output)?;
    let dev = output.join("dev-ood");
    let research = output.join("research");
    let mut bundles = [Bundle::new(&dev)?, Bundle::new(&research)?];
    let mut ids = BTreeSet::new();
    let mut cluster_splits = BTreeMap::<String, usize>::new();
    for input in inputs {
        for line in BufReader::new(File::open(input)?).lines() {
            let row: Row = serde_json::from_str(&line?)?;
            let split = match row.split.as_str() {
                "dev-ood" => 0,
                "research" => 1,
                _ => {
                    return Err(
                        format!("{}: only public evaluation splits are supported", row.id).into(),
                    );
                }
            };
            if !ids.insert(row.id.clone())
                || row.cluster.is_empty()
                || row.prompt.trim().is_empty()
                || row.answer.trim().is_empty()
                || row.answer.contains(['\r', '\n'])
                || row
                    .prompt
                    .lines()
                    .any(|line| line.trim_start().starts_with("Answer:"))
            {
                return Err(format!("invalid or duplicate row {}", row.id).into());
            }
            if !matches!(
                row.group.as_str(),
                "binding" | "width" | "numeric" | "independent"
            ) && split != 1
            {
                return Err("mechanism groups must reside in Research".into());
            }
            if cluster_splits
                .insert(row.cluster.clone(), split)
                .is_some_and(|prior| prior != split)
            {
                return Err(format!("cluster shared by different splits: {}", row.cluster).into());
            }
            bundles[split].add(row, &tokenizer)?;
        }
    }
    let [a, b] = bundles;
    a.finish(&dev)?;
    b.finish(&research)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frozen_manifest_and_packer_constants_agree() {
        let protocol: Value = serde_json::from_str(include_str!(
            "../../../../../experiments/data-specialist/cra-math-hv-v2/decoder.json"
        ))
        .unwrap();
        assert_eq!(protocol["context_tokens"], CONTEXT);
        assert_eq!(protocol["generation"]["max_new_tokens"], GENERATION_BUDGET);
        assert_eq!(protocol["prompt"]["suffix"], INSTRUCTION);
        assert_eq!(protocol["tokenizer_sha256"], TOKENIZER_SHA);
        assert_eq!(protocol["token_ids"], json!({"bos": 0, "eos": 1, "pad": 2}));
        assert_eq!(protocol["prompt"]["auxiliary_metadata_visible"], false);
    }
}
