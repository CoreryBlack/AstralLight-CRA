use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::cases;
use crate::generator;
use crate::model::{
    GENERATOR_ID, MAX_CANDIDATES, MetadataRow, STATUS, Task, TextRow, normalized_prompt,
    render_text, sha256,
};
use crate::verify;

pub const BANK_REL: &str = "experiments/data-specialist/cra-math-v1/bank";
const TEXT_FILE: &str = "train.text.jsonl";
const META_FILE: &str = "train.metadata.jsonl";
const DIAGNOSTICS_FILE: &str = "diagnostics.json";
const MANIFEST_FILE: &str = "manifest.json";
const CHECKSUMS_FILE: &str = "SHA256SUMS";

pub struct BankFiles {
    pub text_rows: Vec<TextRow>,
    pub metadata_rows: Vec<MetadataRow>,
    pub files: BTreeMap<String, Vec<u8>>,
}

pub fn build() -> Result<BankFiles, Box<dyn std::error::Error + Send + Sync>> {
    let tasks = cases::cases();
    if tasks.len() != MAX_CANDIDATES {
        return Err("fixed task inventory does not match bounded corpus cap".into());
    }
    let mut text_rows = Vec::with_capacity(tasks.len());
    let mut metadata_rows = Vec::with_capacity(tasks.len());
    let mut per_gap = BTreeMap::<String, usize>::new();
    for (index, task) in tasks.iter().enumerate() {
        let built = generator::derive(task);
        let text = render_text(&built.question, &built.graph, &built.answer);
        let text_hash = sha256(text.as_bytes());
        let canonical = serde_json::to_vec(task)?;
        let prompt_hash = sha256(normalized_prompt(&built.question).as_bytes());
        let canonical_hash = sha256(&canonical);
        let gap = task.gap_id().to_owned();
        let ordinal = per_gap.entry(gap.clone()).or_default();
        *ordinal += 1;
        let metadata = MetadataRow {
            row_index: index + 1,
            instance_id: format!("cra-math-v1-{gap}-{ordinal:02}"),
            status: STATUS.to_owned(),
            gap_id: gap,
            expression_schema: task.expression_schema().to_owned(),
            question: built.question,
            prompt_sha256: prompt_hash,
            canonical_instance_sha256: canonical_hash,
            text_sha256: text_hash,
            instance: task.clone(),
            answer: built.answer,
            proof_graph: built.graph,
        };
        text_rows.push(TextRow { text });
        metadata_rows.push(metadata);
    }
    verify::verify_bank(&text_rows, &metadata_rows)
        .map_err(|e| std::io::Error::other(format!("independent validation failed: {e}")))?;
    let text_bytes = jsonl(&text_rows)?;
    let meta_bytes = jsonl(&metadata_rows)?;
    let diagnostics = diagnostics(&text_rows, &metadata_rows)?;
    let diagnostic_bytes = pretty_json(&diagnostics)?;
    let manifest = manifest(&text_bytes, &meta_bytes, &diagnostic_bytes, &metadata_rows);
    let manifest_bytes = pretty_json(&manifest)?;
    let checksums = checksum_file(&[
        (DIAGNOSTICS_FILE, &diagnostic_bytes),
        (MANIFEST_FILE, &manifest_bytes),
        (META_FILE, &meta_bytes),
        (TEXT_FILE, &text_bytes),
    ]);
    let files = BTreeMap::from([
        (TEXT_FILE.to_owned(), text_bytes),
        (META_FILE.to_owned(), meta_bytes),
        (DIAGNOSTICS_FILE.to_owned(), diagnostic_bytes),
        (MANIFEST_FILE.to_owned(), manifest_bytes),
        (CHECKSUMS_FILE.to_owned(), checksums),
    ]);
    Ok(BankFiles {
        text_rows,
        metadata_rows,
        files,
    })
}

fn jsonl<T: serde::Serialize>(rows: &[T]) -> Result<Vec<u8>, serde_json::Error> {
    let mut bytes = Vec::new();
    for row in rows {
        serde_json::to_writer(&mut bytes, row)?;
        bytes.push(b'\n');
    }
    Ok(bytes)
}

fn pretty_json(value: &Value) -> Result<Vec<u8>, serde_json::Error> {
    let mut bytes = serde_json::to_vec_pretty(value)?;
    bytes.push(b'\n');
    Ok(bytes)
}

fn manifest(text: &[u8], metadata: &[u8], diagnostics: &[u8], rows: &[MetadataRow]) -> Value {
    let mut by_gap = BTreeMap::<String, usize>::new();
    let mut by_expression = BTreeMap::<String, usize>::new();
    for row in rows {
        *by_gap.entry(row.gap_id.clone()).or_default() += 1;
        *by_expression
            .entry(row.expression_schema.clone())
            .or_default() += 1;
    }
    json!({
        "schema_version": 1,
        "generator": GENERATOR_ID,
        "candidate_status": STATUS,
        "admitted": false,
        "training_authorized": false,
        "row_count": rows.len(),
        "max_rows": MAX_CANDIDATES,
        "split": "train_candidate_only",
        "evaluation_content_included": false,
        "public_evaluation_rows": 0,
        "hidden_evaluation_rows": 0,
        "model_text_contract": "train.text.jsonl is JSONL with exactly one field, text; prompt, numbered worked solution, and typed-answer rendering are model-facing.",
        "metadata_contract": "train.metadata.jsonl aligns 1:1 by row_index and instance_id; text_sha256 binds exact UTF-8 text, prompt_sha256 binds lowercase ASCII-whitespace-collapsed question, canonical_instance_sha256 binds serde_json serialization of the tagged Task enum.",
        "prompt_hash_contract": "SHA-256 of question after split_ascii_whitespace, lowercase ASCII, and single-space join. This is a prompt identity check only, not mathematical equivalence or cross-schema normalization.",
        "canonical_instance_contract": "Task enum serialized as compact UTF-8 JSON using serde field order; hash is scheme-local and does not imply equivalence across schemas.",
        "taxonomy": {
            "A": "number: exact rational addition and multiplication, decimal milli-unit addition, percent of money",
            "B": "algebra: binomial expansion, linear equation solving, quadratic evaluation",
            "C": "relations: absolute-value cases, rational-domain cancellation, piecewise branch selection",
            "D": "dependencies: discount then tax, proportional recipe scaling, two-leg rate-time calculation",
            "E": "linear algebra: matrix-vector product, determinant, 2x2 linear system",
            "F": "composition: affine composition evaluation and preimage, ordered matrix composition"
        },
        "counts_by_gap": by_gap,
        "counts_by_expression_schema": by_expression,
        "parameters": {
            "integer_scalar_magnitude_exclusive_bound": 10000,
            "money_cents_exclusive_bound": 100000,
            "fraction_denominators": "positive integers; exact answers reduced with positive denominator",
            "decimal_representation": "integer thousandths, rendered to exactly three decimal places",
            "money_representation": "integer cents",
            "percent_representation": "integer basis points where 10000 basis points equals 100 percent",
            "matrix_shape": "2x2 signed integer matrices; vector length 2",
            "case_support": "two absolute-value cases; rational cancellation with one allowed and one excluded candidate; piecewise x at the boundary and above it",
            "generator_method": "fixed, enumerated instances; no RNG, external source, or unbounded rejection loop"
        },
        "proof_graph_contract": "Each metadata row has a topologically ordered DAG with typed exact node outputs, explicit dependency IDs, one answer node, no orphan nodes, and independently recomputed operations.",
        "files": {
            "train.text.jsonl": {"sha256": sha256(text), "bytes": text.len(), "rows": rows.len()},
            "train.metadata.jsonl": {"sha256": sha256(metadata), "bytes": metadata.len(), "rows": rows.len()},
            "diagnostics.json": {"sha256": sha256(diagnostics), "bytes": diagnostics.len()}
        },
        "restrictions": [
            "candidate data only; no admission, release, tokenizer fitting, model training, or retrieval use",
            "no public evaluation, hidden evaluation, blind-test, or exam payload is present",
            "aggregate diagnostics are in a separate file and are not an evaluation set",
            "canonical hashes are local to this schema and are not cross-scheme equivalence claims"
        ]
    })
}

fn diagnostics(
    texts: &[TextRow],
    metadata: &[MetadataRow],
) -> Result<Value, Box<dyn std::error::Error + Send + Sync>> {
    let mut by_gap = BTreeMap::<String, usize>::new();
    let mut by_expression = BTreeMap::<String, usize>::new();
    let mut answer_kinds = BTreeMap::<String, usize>::new();
    let mut prompt_hashes = BTreeSet::new();
    let mut instance_hashes = BTreeSet::new();
    let mut graph_nodes = 0usize;
    let mut graph_edges = 0usize;
    let mut graph_depth_max = 0usize;
    let mut text_lengths = Vec::new();
    let mut relation_outcomes = BTreeMap::<String, usize>::new();
    let mut piecewise_branches = BTreeMap::<String, usize>::new();
    let mut task_counts = BTreeMap::<String, usize>::new();
    for (text, row) in texts.iter().zip(metadata) {
        *by_gap.entry(row.gap_id.clone()).or_default() += 1;
        *by_expression
            .entry(row.expression_schema.clone())
            .or_default() += 1;
        *task_counts
            .entry(
                format!("{:?}", row.instance)
                    .split('{')
                    .next()
                    .unwrap_or("unknown")
                    .to_owned(),
            )
            .or_default() += 1;
        *answer_kinds
            .entry(answer_kind(&row.answer).to_owned())
            .or_default() += 1;
        prompt_hashes.insert(row.prompt_sha256.clone());
        instance_hashes.insert(row.canonical_instance_sha256.clone());
        graph_nodes += row.proof_graph.nodes.len();
        graph_edges += row
            .proof_graph
            .nodes
            .iter()
            .map(|n| n.depends_on.len())
            .sum::<usize>();
        graph_depth_max = graph_depth_max.max(graph_depth(&row.proof_graph));
        text_lengths.push(text.text.len());
        match &row.instance {
            Task::RestrictedCancellation { .. } => {
                let outcome = match &row.answer {
                    crate::model::ExactValue::IntegerSet(values) if values.is_empty() => {
                        "excluded_candidate_no_solution"
                    }
                    _ => "allowed_solution",
                };
                *relation_outcomes.entry(outcome.to_owned()).or_default() += 1;
            }
            Task::PiecewiseEvaluation { x, threshold, .. } => {
                let branch = if x <= threshold {
                    "at_or_below"
                } else {
                    "above"
                };
                *piecewise_branches.entry(branch.to_owned()).or_default() += 1;
            }
            _ => {}
        }
    }
    text_lengths.sort_unstable();
    let total_text_bytes = text_lengths.iter().sum::<usize>();
    Ok(json!({
        "status": "aggregate_candidate_diagnostics_only",
        "rows": texts.len(),
        "rows_by_gap": by_gap,
        "rows_by_expression_schema": by_expression,
        "rows_by_task_kind": task_counts,
        "typed_answer_kind_counts": answer_kinds,
        "unique_normalized_prompt_hashes": prompt_hashes.len(),
        "unique_canonical_instance_hashes": instance_hashes.len(),
        "proof_graph": {
            "total_nodes_including_input_leaves": graph_nodes,
            "total_dependency_edges": graph_edges,
            "maximum_dependency_depth": graph_depth_max
        },
        "text_utf8_bytes": {
            "total": total_text_bytes,
            "min": text_lengths.first().copied().unwrap_or(0),
            "median": text_lengths.get(text_lengths.len() / 2).copied().unwrap_or(0),
            "max": text_lengths.last().copied().unwrap_or(0),
            "hard_per_row_cap": crate::model::MAX_TEXT_BYTES
        },
        "condition_diagnostics": {
            "restricted_cancellation": relation_outcomes,
            "piecewise_branch": piecewise_branches
        },
        "training_or_evaluation_claim": "none; no model outputs, tokenizer measurements, leakage screen, source adjudication, or eval bank included"
    }))
}

fn answer_kind(value: &crate::model::ExactValue) -> &'static str {
    use crate::model::ExactValue as V;
    match value {
        V::Integer(_) => "integer",
        V::Rational { .. } => "rational",
        V::DecimalMilli(_) => "decimal_milli",
        V::MoneyCents(_) => "money_cents",
        V::Polynomial(_) => "polynomial",
        V::Vector(_) => "vector",
        V::Matrix(_) => "matrix",
        V::IntegerPair(_, _) => "integer_pair",
        V::IntegerSet(_) => "integer_set",
    }
}

fn graph_depth(graph: &crate::model::ProofGraph) -> usize {
    let mut depth = BTreeMap::<&str, usize>::new();
    for node in &graph.nodes {
        let node_depth = node
            .depends_on
            .iter()
            .filter_map(|dep| depth.get(dep.as_str()))
            .max()
            .map_or(0, |d| d + 1);
        depth.insert(&node.id, node_depth);
    }
    depth.get(graph.answer_node.as_str()).copied().unwrap_or(0)
}

fn checksum_file(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = String::new();
    for (name, bytes) in files {
        out.push_str(&format!("{}  {name}\n", sha256(bytes)));
    }
    out.into_bytes()
}

pub fn write_new(
    root: &Path,
    files: &BTreeMap<String, Vec<u8>>,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let bank = root.join(BANK_REL);
    fs::create_dir_all(&bank)?;
    if fs::read_dir(&bank)?.next().is_some() {
        return Err(format!(
            "refusing to overwrite non-empty candidate bank: {}",
            bank.display()
        )
        .into());
    }
    for (name, bytes) in files {
        let path = bank.join(name);
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
    }
    Ok(())
}

pub fn verify_on_disk(
    root: &Path,
    generated: &BankFiles,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    verify::verify_bank(&generated.text_rows, &generated.metadata_rows)
        .map_err(std::io::Error::other)?;
    let bank = root.join(BANK_REL);
    for (name, expected) in &generated.files {
        let path: PathBuf = bank.join(name);
        let actual = fs::read(&path).map_err(|e| {
            std::io::Error::other(format!("missing or unreadable {}: {e}", path.display()))
        })?;
        if &actual != expected {
            return Err(format!("deterministic replay mismatch for {}", path.display()).into());
        }
    }
    let entries = fs::read_dir(&bank)?.count();
    if entries != generated.files.len() {
        return Err(format!(
            "unexpected bank artifact count: expected {}, found {entries}",
            generated.files.len()
        )
        .into());
    }
    let _ = Path::new(BANK_REL);
    Ok(())
}
