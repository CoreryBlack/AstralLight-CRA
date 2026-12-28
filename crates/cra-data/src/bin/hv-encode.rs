#![forbid(unsafe_code)]

use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Component, Path};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const TOKENIZER_MANIFEST: &str = "experiments/manifests/tokenizer_manifest.json";
const SHARD_BYTES: usize = 32 * 1024 * 1024;
const MAX_LINE: usize = 65_536;

fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[derive(Deserialize)]
struct Manifest {
    selected_tokenizer: Option<Selected>,
}

#[derive(Deserialize)]
struct Selected {
    path: String,
    sha256: String,
    actual_vocab_size: usize,
    special_token_ids: Special,
}

#[derive(Deserialize, Clone, Copy)]
struct Special {
    bos: u32,
    eos: u32,
    pad: u32,
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let mut root = None;
    let mut split_dir = None;
    let mut out = None;
    let mut budget: Option<u64> = None;
    let mut seed: u64 = 20_261_202;
    let mut i = 0;
    while i < args.len() {
        let value = args.get(i + 1).ok_or("missing argument value")?.clone();
        match args[i].as_str() {
            "--root" => root = Some(value),
            "--split-dir" => split_dir = Some(value),
            "--out" => out = Some(value),
            "--budget" => budget = Some(value.parse()?),
            "--seed" => seed = value.parse()?,
            other => return Err(format!("unknown argument {other}").into()),
        }
        i += 2;
    }
    let root_value = root.ok_or("--root is required")?;
    let split_value = split_dir.ok_or("--split-dir is required")?;
    let out_value = out.ok_or("--out is required")?;
    let root = Path::new(&root_value);
    let split_dir = Path::new(&split_value);
    let out = Path::new(&out_value);
    let manifest: Manifest = serde_json::from_slice(&fs::read(root.join(TOKENIZER_MANIFEST))?)?;
    let selected = manifest
        .selected_tokenizer
        .ok_or("no frozen tokenizer selected")?;
    if selected.actual_vocab_size != 8192 {
        return Err("unexpected frozen vocabulary size".into());
    }
    if !Path::new(&selected.path)
        .components()
        .all(|c| matches!(c, Component::Normal(_)))
    {
        return Err("invalid frozen tokenizer path".into());
    }
    let tokenizer_path = root.join(&selected.path);
    let tokenizer_bytes = fs::read(&tokenizer_path)?;
    if hash(&tokenizer_bytes) != selected.sha256 {
        return Err("frozen tokenizer digest mismatch".into());
    }
    let tokenizer =
        tokenizers::Tokenizer::from_bytes(&tokenizer_bytes).map_err(|e| e.to_string())?;
    if tokenizer.get_vocab_size(true) != 8192 {
        return Err("tokenizer vocabulary changed".into());
    }
    if out.exists() {
        return Err("output directory already exists".into());
    }

    let split_manifest: Value =
        serde_json::from_slice(&fs::read(split_dir.join("manifest.json"))?)?;
    let expected_text = split_manifest["files"]["text.jsonl"]
        .as_str()
        .ok_or("split manifest text hash")?
        .to_owned();
    let references_expected = split_manifest["files"]["references.jsonl"]
        .as_str()
        .ok_or("split manifest references hash")?
        .to_owned();
    let mut references = BTreeMap::<String, String>::new();
    {
        let reader = BufReader::new(File::open(split_dir.join("references.jsonl"))?);
        for line in reader.lines() {
            let row: Value = serde_json::from_str(&line?)?;
            references.insert(
                row["id"].as_str().ok_or("reference id")?.to_owned(),
                row["answer"].as_str().ok_or("reference answer")?.to_owned(),
            );
        }
    }
    if hash(&fs::read(split_dir.join("references.jsonl"))?) != references_expected {
        return Err("reference file hash mismatch".into());
    }

    let mut rows = Vec::new();
    let mut text_hash = Sha256::new();
    {
        let reader = BufReader::new(File::open(split_dir.join("text.jsonl"))?);
        for line in reader.lines() {
            let line = line?;
            if line.len() > MAX_LINE {
                return Err("oversized split line".into());
            }
            text_hash.update(line.as_bytes());
            text_hash.update(b"\n");
            let row: Value = serde_json::from_str(&line)?;
            let id = row["id"].as_str().ok_or("text id")?.to_owned();
            let text = row["text"].as_str().ok_or("text body")?;
            if !references.contains_key(&id) {
                return Err("text row without reference".into());
            }
            rows.push((id, text.to_owned()));
        }
    }
    let text_digest = format!("{:x}", text_hash.finalize());
    if text_digest != expected_text {
        return Err("text file hash mismatch".into());
    }

    let mut selected_rows = rows;
    let mut selection = None;
    if let Some(budget) = budget {
        let mut rng = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut order = (0..selected_rows.len()).collect::<Vec<_>>();
        for i in (1..order.len()).rev() {
            rng = rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut x = rng;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^= x >> 31;
            let j = (x % (i as u64 + 1)) as usize;
            order.swap(i, j);
        }
        let mut chosen = Vec::new();
        let mut total = 0u64;
        for index in order {
            let encoded = tokenizer
                .encode(selected_rows[index].1.as_str(), false)
                .map_err(|e| e.to_string())?;
            let cost = encoded.get_ids().len() as u64 + 2;
            if total + cost > budget {
                continue;
            }
            total += cost;
            chosen.push((selected_rows[index].0.clone(), index));
        }
        let ids = chosen
            .iter()
            .map(|(id, _)| id.clone())
            .collect::<BTreeSet<_>>();
        selected_rows = chosen
            .iter()
            .map(|(_, index)| selected_rows[*index].clone())
            .collect();
        selection = Some(json!({
            "budget_corpus_tokens":budget,"selected_rows":selected_rows.len(),
            "selected_corpus_tokens":total,"selection":"deterministic shuffled order; no document repeated; no partial document",
            "selected_ids_sha256":hash(ids.iter().cloned().collect::<Vec<_>>().join("\n").as_bytes()),
            "seed":seed
        }));
    }

    fs::create_dir_all(out)?;
    let mut buffer = Vec::new();
    let mut shards = Vec::new();
    let mut shard_index = 0usize;
    let mut rows_in_shard = 0usize;
    let mut by_recipe = BTreeMap::<String, (u64, u64)>::new();
    let mut recipe_of = BTreeMap::<String, String>::new();
    {
        let ir_reader = BufReader::new(File::open(split_dir.join("ir.jsonl"))?);
        for line in ir_reader.lines() {
            let row: Value = serde_json::from_str(&line?)?;
            recipe_of.insert(
                row["id"].as_str().ok_or("ir id")?.to_owned(),
                row["recipe"].as_str().ok_or("ir recipe")?.to_owned(),
            );
        }
    }
    let mut aux: BTreeMap<String, Vec<(String, usize, usize)>> = BTreeMap::new();
    if split_dir.join("aux.jsonl").exists() {
        let reader = BufReader::new(File::open(split_dir.join("aux.jsonl"))?);
        for line in reader.lines() {
            let row: Value = serde_json::from_str(&line?)?;
            let id = row["id"].as_str().ok_or("aux id")?.to_owned();
            let mut spans = Vec::new();
            if let Some(items) = row["entity_spans"].as_array() {
                for item in items {
                    spans.push((
                        item["entity"].as_str().unwrap_or_default().to_owned(),
                        item["byte_start"].as_u64().unwrap_or(0) as usize,
                        item["byte_end"].as_u64().unwrap_or(0) as usize,
                    ));
                }
            }
            aux.insert(id, spans);
        }
    }
    let mut aux_out = Vec::new();
    let mut class_cache: Vec<Option<(bool, bool)>> = vec![None; 8192];
    let mut lengths = Vec::new();
    let mut total_corpus = 0u64;
    let mut total_supervised = 0u64;
    let mut number_tokens = 0u64;
    let mut symbol_tokens = 0u64;
    for (id, text) in &selected_rows {
        let encoded = tokenizer
            .encode(text.as_str(), false)
            .map_err(|e| e.to_string())?;
        let ids = encoded.get_ids();
        if ids.is_empty() || ids.iter().any(|id| *id as usize >= 8192) {
            return Err("invalid encoded payload".into());
        }
        if tokenizer.decode(ids, false).map_err(|e| e.to_string())? != *text {
            return Err(format!("round trip failed: {id}").into());
        }
        let mut tokens = Vec::with_capacity(ids.len() + 2);
        tokens.push(selected.special_token_ids.bos);
        tokens.extend_from_slice(ids);
        tokens.push(selected.special_token_ids.eos);
        if tokens.len() > 1024 {
            return Err(format!("document exceeds context: {id}").into());
        }
        if let Some(spans) = aux.get(id) {
            let mut mapped = Vec::new();
            for (entity, start, end) in spans {
                let mut first = None;
                let mut last = 0usize;
                for (index, (token_start, token_end)) in encoded.get_offsets().iter().enumerate() {
                    if *token_end > *start && *token_start < *end {
                        if first.is_none() {
                            first = Some(index + 1);
                        }
                        last = index + 1;
                    }
                }
                if let Some(first) = first {
                    mapped.push(json!({"entity":entity,"byte_start":start,"byte_end":end,"token_start":first,"token_end":last+1}));
                }
            }
            aux_out.push(json!({"id":id,"spans":mapped}));
        }
        for &id in ids {
            let index = id as usize;
            if class_cache[index].is_none() {
                let token = tokenizer.decode(&[id], false).map_err(|e| e.to_string())?;
                let number = !token.is_empty() && token.chars().all(|c| c.is_ascii_digit());
                let symbol = !token.is_empty()
                    && token
                        .chars()
                        .all(|c| "+-−*·×/÷^=<>≤≥≡∫√()[],.{}".contains(c));
                class_cache[index] = Some((number, symbol));
            }
            if let Some((number, symbol)) = class_cache[index] {
                if number {
                    number_tokens += 1;
                } else if symbol {
                    symbol_tokens += 1;
                }
            }
        }
        lengths.push(ids.len() as u64);
        total_corpus += tokens.len() as u64;
        total_supervised += ids.len() as u64 + 1;
        let recipe = recipe_of.get(id).ok_or("missing recipe")?;
        let entry = by_recipe.entry(recipe.clone()).or_default();
        entry.0 += 1;
        entry.1 += tokens.len() as u64;
        let line = serde_json::to_vec(&json!({"id":id,"tokens":tokens}))?;
        buffer.extend_from_slice(&line);
        buffer.push(b'\n');
        rows_in_shard += 1;
        if buffer.len() >= SHARD_BYTES {
            let name = format!("train-{shard_index:04}.jsonl");
            let mut file = OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(out.join(&name))?;
            file.write_all(&buffer)?;
            shards.push(json!({"path":name,"rows":rows_in_shard,"bytes":buffer.len(),"sha256":hash(&buffer)}));
            buffer.clear();
            rows_in_shard = 0;
            shard_index += 1;
        }
    }
    if rows_in_shard > 0 || shards.is_empty() {
        let name = format!("train-{shard_index:04}.jsonl");
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(out.join(&name))?;
        file.write_all(&buffer)?;
        shards.push(
            json!({"path":name,"rows":rows_in_shard,"bytes":buffer.len(),"sha256":hash(&buffer)}),
        );
    }
    lengths.sort_unstable();
    let quantile = |p: f64| -> u64 {
        if lengths.is_empty() {
            0
        } else {
            lengths[((lengths.len() - 1) as f64 * p).round() as usize]
        }
    };
    let context = 1024u64;
    let rows_needed = total_corpus.div_ceil(context - 1);
    let allocated = rows_needed * context;
    let continuation = rows_needed.saturating_sub(1);
    let padding = allocated - total_corpus - continuation;
    let metrics = json!({
        "schema":"cra-hv-token-metrics-v1",
        "tokenizer_sha256":selected.sha256,
        "vocab":8192,
        "context":context,
        "special_token_ids":{"bos":selected.special_token_ids.bos,"eos":selected.special_token_ids.eos,"pad":selected.special_token_ids.pad},
        "documents":selected_rows.len(),
        "corpus_tokens":total_corpus,
        "supervised_prediction_tokens":total_supervised,
        "number_token_share":if total_corpus==0{0.0}else{number_tokens as f64/total_corpus as f64},
        "symbol_token_share":if total_corpus==0{0.0}else{symbol_tokens as f64/total_corpus as f64},
        "document_token_quantiles":{"p50":quantile(0.5),"p90":quantile(0.9),"p99":quantile(0.99),"max":lengths.last().copied().unwrap_or(0)},
        "documents_over_context":0,
        "truncated_documents":0,
        "packing":{"policy":"packed-single-pass-v1 analogue: concatenate BOS/payload/EOS; one preceding context token replayed on continuation; padding only at the final context",
            "allocated_positions":allocated,"complete_contexts":rows_needed,"continuation_replayed_tokens":continuation,"padding_positions":padding,
            "packing_efficiency":if allocated==0{0.0}else{total_corpus as f64/allocated as f64}},
        "by_recipe":by_recipe.iter().map(|(k,(docs,tokens))|(k.clone(),json!({"documents":docs,"corpus_tokens":tokens}))).collect::<BTreeMap<_,_>>(),
        "selection":selection,
        "notes":["counts are measured with the frozen 8192 byte-BPE tokenizer; no estimation",
            "optimizer step counts are not frozen because rows-per-update belongs to the training specialist",
            "per-family exposure counts are document and corpus-token counts; exposure by target family requires the packed stream order"]
    });
    let mut bytes = serde_json::to_vec_pretty(&metrics)?;
    bytes.push(b'\n');
    fs::write(out.join("token-metrics.json"), bytes)?;
    let mut aux_bytes = Vec::new();
    for row in &aux_out {
        serde_json::to_writer(&mut aux_bytes, row)?;
        aux_bytes.push(b'\n');
    }
    fs::write(out.join("aux-token-spans.jsonl"), &aux_bytes)?;
    let manifest = json!({
        "schema":"cra-hv-stream-v1",
        "format":"jsonl rows of {id, tokens} with BOS/EOS",
        "shards":shards,
        "documents":selected_rows.len(),
        "corpus_tokens":total_corpus,
        "tokenizer_sha256":selected.sha256,
        "source_text_sha256":expected_text,
        "aux_token_spans_sha256":hash(&aux_bytes),
        "context":context
    });
    let mut bytes = serde_json::to_vec_pretty(&manifest)?;
    bytes.push(b'\n');
    fs::write(out.join("stream-manifest.json"), bytes)?;
    println!("{}", serde_json::to_string_pretty(&metrics)?);
    Ok(())
}
