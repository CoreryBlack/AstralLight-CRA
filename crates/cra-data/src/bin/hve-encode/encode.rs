use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

const TOKENIZER: &str = "data/corpus-store/approved/cra-v1/tokenizer.json";
const TOKENIZER_SHA: &str = "346e10ff8f2b4a440365970b0f0ffcf52390aaca8898759537ecf26ad020dfa7";
const CONTEXT: usize = 1024;
const BUDGETS: [usize; 6] = [65_536, 131_072, 262_144, 524_288, 1_048_576, 2_097_152];

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn number_present(text: &str, value: &str) -> bool {
    text.split(|c: char| !c.is_ascii_digit())
        .any(|part| part == value)
}

fn load(path: &Path) -> Result<Vec<Value>> {
    let mut rows = Vec::new();
    for line in BufReader::new(File::open(path)?).lines() {
        let line = line?;
        if !line.trim().is_empty() {
            rows.push(serde_json::from_str(&line)?);
        }
    }
    Ok(rows)
}

pub fn run() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [raw, out] = args.as_slice() else {
        return Err("usage: hve-encode RAW_DIR NEW-OUTPUT-DIR".into());
    };
    let raw = Path::new(raw);
    let out = Path::new(out);
    if out.exists() {
        return Err("refusing to overwrite existing output".into());
    }
    fs::create_dir_all(out.join("budgets"))?;
    let bytes = fs::read(TOKENIZER)?;
    if digest(&bytes) != TOKENIZER_SHA {
        return Err("frozen tokenizer digest mismatch".into());
    }
    let tokenizer = tokenizers::Tokenizer::from_bytes(bytes).map_err(|e| e.to_string())?;
    if tokenizer.get_vocab_size(true) != 8192 || tokenizer.get_vocab_size(false) != 8192 {
        return Err("frozen tokenizer vocabulary mismatch".into());
    }
    let samples = load(&raw.join("execution-samples.jsonl"))?;
    let mut event_counts: BTreeMap<String, usize> = BTreeMap::new();
    for row in load(&raw.join("execution-events.jsonl"))? {
        *event_counts
            .entry(row["doc_id"].as_str().unwrap_or_default().to_string())
            .or_insert(0) += 1;
    }
    let mut signatures: BTreeMap<String, String> = BTreeMap::new();
    for row in load(&raw.join("numerical-execution-samples.jsonl"))? {
        if let (Some(doc_id), Some(signature)) = (
            row["doc_id"].as_str(),
            row["signature"]["execution_signature"].as_str(),
        ) {
            signatures.insert(doc_id.to_string(), signature.to_string());
        }
    }
    let mut sidecars = BTreeMap::new();
    for row in load(&raw.join("supervision-sidecars.jsonl"))? {
        sidecars.insert(row["doc_id"].as_str().unwrap_or_default().to_string(), row);
    }
    let mut streams = BufWriter::new(File::create(out.join("tokenized-samples.jsonl"))?);
    let mut spans_out = BufWriter::new(File::create(out.join("token-spans.jsonl"))?);
    let mut train_order = Vec::new();
    let mut token_by_doc = BTreeMap::new();
    let mut all_tokens = 0usize;
    let mut train_tokens = 0usize;
    let mut docs = 0usize;
    let mut over_context = 0usize;
    let mut span_failures = 0usize;
    let mut span_count = 0usize;
    let mut category_counts = BTreeMap::new();
    let mut strict_boundaries = 0usize;
    let mut aligned_boundaries = 0usize;
    let mut decode_equals = 0usize;
    let mut decode_contains = 0usize;
    let mut numeric_literal_spans = 0usize;
    let mut numeric_tokens = 0usize;
    let mut numeric_single = 0usize;
    let mut numeric_multi = 0usize;
    let mut widths: BTreeMap<String, usize> = BTreeMap::new();
    let mut answer_in_problem = 0usize;
    let mut masks_written = 0usize;
    for sample in &samples {
        let doc_id = sample["id"].as_str().ok_or("sample id")?.to_string();
        let split = sample["split"].as_str().ok_or("sample split")?.to_string();
        let kind = sample["type"].as_str().unwrap_or("?").to_string();
        let text = sample["text"].as_str().ok_or("sample text")?;
        let encoding = tokenizer.encode(text, false).map_err(|e| e.to_string())?;
        let ids = encoding.get_ids();
        let corpus = ids.len() + 2;
        let supervised = ids.len() + 1;
        docs += 1;
        all_tokens += corpus;
        if split == "train" {
            train_tokens += corpus;
            train_order.push((doc_id.clone(), corpus, kind.clone()));
        }
        if corpus > CONTEXT {
            over_context += 1;
        }
        if let Some((problem, _)) = text.split_once("\nSolution:\n") {
            let answer = text.rsplit("Answer: ").next().unwrap_or_default().trim();
            if !answer.is_empty() && number_present(problem, answer) {
                answer_in_problem += 1;
            }
        }
        let problem_bytes = text.find("\nSolution:\n").unwrap_or(text.len());
        let mut spans = Vec::new();
        if let Some(sidecar) = sidecars.get(&doc_id) {
            for span in sidecar["spans"].as_array().into_iter().flatten() {
                let start = span["start_byte"].as_u64().unwrap_or(0) as usize;
                let end = span["end_byte"].as_u64().unwrap_or(0) as usize;
                if start >= end || end > text.len() {
                    span_failures += 1;
                    continue;
                }
                let overlaps = |(a, b): &(usize, usize)| *a < end && start < *b;
                let first = encoding.get_offsets().iter().position(overlaps);
                let last = encoding.get_offsets().iter().rposition(overlaps);
                let (Some(first), Some(last)) = (first, last) else {
                    span_failures += 1;
                    continue;
                };
                let strict = encoding.get_offsets()[first].0 == start
                    && encoding.get_offsets()[last].1 == end;
                let aligned = encoding.get_offsets()[first].0 <= start
                    && encoding.get_offsets()[last].1 >= end;
                if strict {
                    strict_boundaries += 1;
                }
                if aligned {
                    aligned_boundaries += 1;
                }
                let category = span["category"].as_str().unwrap_or("?");
                *category_counts
                    .entry(category.to_string())
                    .or_insert(0usize) += 1;
                let token_text = tokenizer
                    .decode(&ids[first..=last], false)
                    .map_err(|e| e.to_string())?;
                let expected = &text[start..end];
                let equals = token_text.trim() == expected.trim();
                let contains = token_text.trim().contains(expected.trim());
                if equals {
                    decode_equals += 1;
                }
                if contains {
                    decode_contains += 1;
                }
                if category.contains("NUMERIC") || category.contains("VALUE") {
                    numeric_literal_spans += 1;
                    numeric_tokens += last - first + 1;
                    if first == last {
                        numeric_single += 1;
                    } else {
                        numeric_multi += 1;
                    }
                    *widths
                        .entry(expected.trim().len().to_string())
                        .or_insert(0usize) += 1;
                }
                spans.push(json!({
                    "category": category, "text": expected,
                    "event": span.get("event").cloned(),
                    "object_id": span.get("object_id").cloned(),
                    "dependencies": span.get("dependencies").cloned().unwrap_or(json!([])),
                    "start_byte": start, "end_byte": end,
                    "first_token_with_bos": first + 1,
                    "end_token_exclusive_with_bos": last + 2,
                    "token_offsets_within_payload": [encoding.get_offsets()[first], encoding.get_offsets()[last]],
                    "strict_token_boundaries": strict,
                    "covered_by_token_range": aligned,
                    "decoded_token_text": token_text,
                    "decoded_equals_literal": equals,
                }));
            }
        }
        span_count += spans.len();
        let mut mask = vec![1u8; supervised];
        let problem_end_token = encoding
            .get_offsets()
            .iter()
            .position(|(_, b)| *b > problem_bytes)
            .unwrap_or(ids.len());
        for value in mask.iter_mut().take(problem_end_token.min(supervised)) {
            *value = 0;
        }
        masks_written += 1;
        token_by_doc.insert(doc_id.clone(), (corpus, ids.to_vec(), mask.clone()));
        writeln!(
            streams,
            "{}",
            json!({
                "doc_id": doc_id, "split": split, "type": kind, "text": text,
                "ids": ids, "corpus_tokens": corpus, "supervised_tokens": supervised,
                "supervision_mask": mask,
                "problem_token_count": problem_end_token.min(supervised),
            })
        )?;
        writeln!(
            spans_out,
            "{}",
            json!({"doc_id": doc_id, "split": split, "type": kind, "spans": spans})
        )?;
    }
    streams.flush()?;
    spans_out.flush()?;

    // Stratified execution-density order: within each type, prefer more verified events per token,
    // then interleave types so every budget retains family coverage.
    let mut groups: BTreeMap<String, Vec<(String, usize, usize)>> = BTreeMap::new();
    for (doc_id, cost, kind) in &train_order {
        groups.entry(kind.clone()).or_default().push((
            doc_id.clone(),
            *cost,
            *event_counts.get(doc_id).unwrap_or(&0),
        ));
    }
    for rows in groups.values_mut() {
        rows.sort_by(|a, b| b.2.cmp(&a.2).then(a.1.cmp(&b.1)).then(a.0.cmp(&b.0)));
    }
    let weights: BTreeMap<String, usize> = groups
        .keys()
        .map(|kind| {
            let weight = match kind.as_str() {
                "E-deep-chain" => 16,
                "E-state-chain" => 5,
                "B-primitive-squares" | "C-formula-instantiation" => 4,
                "F-variable-binding" | "I-state-recovery" => 3,
                "H-error-repair" | "D-intermediate-state" => 2,
                _ => 1,
            };
            (kind.clone(), weight)
        })
        .collect();
    let mut cursors: BTreeMap<String, usize> = BTreeMap::new();
    let mut selection_order = Vec::new();
    loop {
        let mut pushed = false;
        for (kind, rows) in &groups {
            let cursor = *cursors.get(kind).unwrap_or(&0);
            let weight = *weights.get(kind).unwrap_or(&1);
            let end = (cursor + weight).min(rows.len());
            for (doc_id, cost, _events) in &rows[cursor..end] {
                selection_order.push((doc_id.clone(), *cost, kind.clone()));
                pushed = true;
            }
            cursors.insert(kind.clone(), end);
        }
        if !pushed {
            break;
        }
    }
    // Limit pilot-level repetition of one execution signature while keeping larger
    // budgets as a prefix superset: capped documents first, overflow appended after.
    let mut pilot_tier = Vec::new();
    let mut extended_tier = Vec::new();
    let mut large_tier = Vec::new();
    let mut signature_counts: BTreeMap<String, usize> = BTreeMap::new();
    for row in selection_order.drain(..) {
        let signature = signatures.get(&row.0).cloned().unwrap_or_default();
        let count = signature_counts.entry(signature).or_insert(0);
        if *count < 20 {
            *count += 1;
            pilot_tier.push(row);
        } else if *count < 100 {
            *count += 1;
            extended_tier.push(row);
        } else if *count < 1000 {
            *count += 1;
            large_tier.push(row);
        }
    }
    // 20 per signature is the pilot tier; 21..100 is admitted to larger budgets;
    // 101..1000 is admitted only to the multi-million-token budgets. Documents above
    // 1000 remain in the raw corpus but are not in a training stream.
    pilot_tier.extend(extended_tier);
    pilot_tier.extend(large_tier);
    let selection_order = pilot_tier;
    let mut budget_rows = Vec::new();
    let mut previous: BTreeSet<String> = BTreeSet::new();
    let mut pilot_ids = Vec::new();
    let mut pilot_tokens = 0usize;
    for budget in BUDGETS {
        let mut selected = Vec::new();
        let mut tokens = 0usize;
        let mut per_type: BTreeMap<String, usize> = BTreeMap::new();
        for (doc_id, cost, kind) in &selection_order {
            if tokens + cost > budget {
                break;
            }
            tokens += cost;
            selected.push(doc_id.clone());
            *per_type.entry(kind.clone()).or_insert(0) += 1;
        }
        let ids = selected.iter().cloned().collect::<BTreeSet<_>>();
        if !previous.is_subset(&ids) {
            return Err("budget selections are not nested".into());
        }
        previous = ids;
        let status = if train_tokens < budget {
            "INSUFFICIENT_UNIQUE_DOCUMENTS"
        } else if tokens == budget {
            "COMPLETE"
        } else {
            "FULL_WITH_TAIL_GAP"
        };
        writeln!(
            File::create(out.join("budgets").join(format!("hve-{budget}.json")))?,
            "{}",
            serde_json::to_string_pretty(
                &json!({"budget_tokens": budget, "selected_tokens": tokens,
                "unallocated_tokens": budget.saturating_sub(tokens),
                "total_train_tokens_available": train_tokens,
                "selected_documents": selected.len(), "documents": selected, "per_type": per_type, "status": status})
            )?
        )?;
        if budget == 65_536 {
            pilot_ids = selected.clone();
            pilot_tokens = tokens;
        }
        budget_rows.push(json!({"budget_tokens": budget, "selected_tokens": tokens,
            "unallocated_tokens": budget.saturating_sub(tokens),
            "total_train_tokens_available": train_tokens,
            "selected_documents": selected.len(), "per_type": per_type, "status": status}));
    }

    // Packed streams preserve BOS/EOS and the per-document supervision mask.
    fn write_packed(
        out: &Path,
        name: &str,
        selection: &[String],
        token_by_doc: &BTreeMap<String, (usize, Vec<u32>, Vec<u8>)>,
    ) -> Result<(usize, usize, usize, usize)> {
        let mut stream = Vec::new();
        let mut mask = Vec::new();
        let mut segments = Vec::new();
        let mut spans = Vec::new();
        for (segment, doc_id) in selection.iter().enumerate() {
            let Some((_corpus, ids, doc_mask)) = token_by_doc.get(doc_id) else {
                return Err(format!("missing tokenized document {doc_id}").into());
            };
            let start = stream.len();
            stream.push(0u32);
            stream.extend(ids.iter().copied());
            stream.push(1u32);
            mask.push(0u8);
            mask.extend(doc_mask.iter().copied());
            segments.push(segment as i32);
            segments.extend(std::iter::repeat(segment as i32).take(ids.len() + 1));
            spans.push(
                json!({"doc_id": doc_id, "segment": segment, "start": start, "end": stream.len()}),
            );
        }
        let tokens = stream.len();
        let rows = tokens.div_ceil(CONTEXT);
        let padding = rows * CONTEXT - tokens;
        stream.resize(rows * CONTEXT, 2u32);
        mask.resize(rows * CONTEXT, 0u8);
        segments.resize(rows * CONTEXT, -1);
        let mut writer = BufWriter::new(File::create(out.join(name))?);
        for row in 0..rows {
            let start = row * CONTEXT;
            writeln!(
                writer,
                "{}",
                json!({
                    "row": row, "ids": &stream[start..start + CONTEXT],
                    "supervision_mask": &mask[start..start + CONTEXT],
                    "segment_ids": &segments[start..start + CONTEXT],
                })
            )?;
        }
        writer.flush()?;
        let span_name = name.replace(".jsonl", "-doc-spans.jsonl");
        let mut span_writer = BufWriter::new(File::create(out.join(&span_name))?);
        for span in &spans {
            writeln!(span_writer, "{span}")?;
        }
        span_writer.flush()?;
        Ok((tokens, rows, padding, spans.len()))
    }
    let (pilot_tokens_packed, rows, padding, pilot_docs_packed) =
        write_packed(out, "packed-65536.jsonl", &pilot_ids, &token_by_doc)?;
    let mid_ids = serde_json::from_str::<Value>(&fs::read_to_string(
        out.join("budgets").join("hve-262144.json"),
    )?)?["documents"]
        .as_array()
        .ok_or("256K budget documents")?
        .iter()
        .filter_map(|value| value.as_str().map(str::to_string))
        .collect::<Vec<_>>();
    let (mid_tokens, mid_rows, mid_padding, mid_docs) =
        write_packed(out, "packed-262144.jsonl", &mid_ids, &token_by_doc)?;
    let mut large = Vec::new();
    for (budget, name) in [
        (1_048_576usize, "packed-1048576.jsonl"),
        (2_097_152usize, "packed-2097152.jsonl"),
    ] {
        let selection = serde_json::from_str::<Value>(&fs::read_to_string(
            out.join("budgets").join(format!("hve-{budget}.json")),
        )?)?["documents"]
            .as_array()
            .ok_or("large budget documents")?
            .iter()
            .filter_map(|value| value.as_str().map(str::to_string))
            .collect::<Vec<_>>();
        let (tokens, packed_rows, packed_padding, packed_docs) =
            write_packed(out, name, &selection, &token_by_doc)?;
        large.push(
            json!({"budget": budget, "file": name, "documents": packed_docs,
                          "tokens": tokens, "rows": packed_rows, "padding": packed_padding}),
        );
    }
    fs::write(
        out.join("packed-streams.json"),
        serde_json::to_string_pretty(&json!({
            "schema": "cra-hve-packed-streams-v1",
            "pilot": {"file": "packed-65536.jsonl", "documents": pilot_docs_packed,
                      "tokens": pilot_tokens_packed, "rows": rows, "padding": padding},
            "hve_256k": {"file": "packed-262144.jsonl", "documents": mid_docs,
                         "tokens": mid_tokens, "rows": mid_rows, "padding": mid_padding},
            "large_budgets": large,
            "context": CONTEXT, "pad_token": 2,
        }))? + "\n",
    )?;
    let mut tail_batches = Vec::new();
    for microbatch in [8usize, 16, 32] {
        let full = rows / microbatch;
        let tail = rows % microbatch;
        tail_batches.push(json!({
            "microbatch_rows": microbatch, "full_batches": full, "tail_rows": tail,
            "tail_is_partial": tail != 0, "empty_tail": tail == 0,
            "last_batch_fraction": if tail == 0 { 1.0 } else { tail as f64 / microbatch as f64 },
        }));
    }
    let packing = json!({
        "schema": "cra-hve-packing-audit-v1", "context": CONTEXT,
        "pilot_documents": pilot_ids.len(), "pilot_corpus_tokens": pilot_tokens,
        "stream_tokens": pilot_tokens_packed, "complete_contexts": pilot_tokens_packed / CONTEXT,
        "rows": rows, "padding_tokens": padding,
        "token_efficiency": pilot_tokens_packed as f64 / (rows * CONTEXT) as f64,
        "document_boundaries": "BOS/EOS retained per document; no document is truncated",
        "tail_batches": tail_batches,
        "tail_batch_rule": "the final partial microbatch must be reported as partial, never silently padded to a full batch",
    });
    fs::write(
        out.join("packing-audit.json"),
        serde_json::to_string_pretty(&packing)? + "\n",
    )?;

    let token_ledger = json!({
        "schema": "cra-hve-token-ledger-v1", "tokenizer_sha256": TOKENIZER_SHA,
        "vocab": 8192, "special_tokens": {"bos": 0, "eos": 1, "pad": 2}, "context": CONTEXT,
        "documents": docs, "corpus_tokens": all_tokens,
        "train_corpus_tokens": train_tokens,
        "documents_over_context": over_context,
        "answer_literal_in_problem_section": answer_in_problem,
        "budgets": budget_rows,
        "token_spans": span_count, "token_span_failures": span_failures,
        "strict_token_boundaries": strict_boundaries,
        "token_ranges_covering_span": aligned_boundaries,
        "decode_equals_literal": decode_equals,
        "decode_contains_literal": decode_contains,
        "supervision_masks": masks_written,
        "numeric_token_audit": {
            "numeric_literal_spans": numeric_literal_spans,
            "numeric_token_count": numeric_tokens,
            "single_token_spans": numeric_single,
            "multi_token_spans": numeric_multi,
            "digit_width_histogram": widths,
        },
        "categories": category_counts,
        "note": "corpus tokens include BOS/EOS; supervised tokens exclude BOS and include EOS",
    });
    fs::write(
        out.join("token-ledger.json"),
        serde_json::to_string_pretty(&token_ledger)? + "\n",
    )?;
    fs::write(
        out.join("budget-ledger.json"),
        serde_json::to_string_pretty(&json!({
            "schema": "cra-hve-budget-ledger-v1", "budgets": budget_rows,
            "rule": "each larger budget is a prefix superset of the smaller budget; no document is truncated",
        }))? + "\n",
    )?;
    println!(
        "{}",
        json!({"documents": docs, "corpus_tokens": all_tokens, "train_tokens": train_tokens,
        "pilot_documents": pilot_ids.len(), "pilot_tokens": pilot_tokens, "span_failures": span_failures})
    );
    Ok(())
}
