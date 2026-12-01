#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const OPEN_LOGIC_SOURCE_SHA: &str =
    "929f594f4d99d8604e852e4c9ef5b7b6d421e8f33e9b2158431ef38164aecc3f";
const OPEN_LOGIC_PDF_SHA: &str = "4a9a8a82347628b5509ad44970acedd3daeb459b51e41b4c70497d538f1e3464";
const OPEN_LOGIC_REVISION: &str = "2e19d0957dca5effe1e739efb13018573bbc41ce";
const BASIC_ANALYSIS_SOURCE_SHA: &str =
    "02fe5a7abf5ca82fefbdb04c1ea60da8ff3fc153ec0abcbf0486be9b4faf05a1";
const BASIC_ANALYSIS_PDF_SHA: &str =
    "9c204ae1f1ee1641fa604a6456c0d13db4390db44633ee2df9c9d97b5486b7a6";
const BASIC_ANALYSIS_REVISION: &str = "00f5a8635cfba0d908cd95da53068572f30687b1";

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn read_json(path: &Path) -> Result<Value> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

fn required_str<'a>(value: &'a Value, path: &str) -> Result<&'a str> {
    value
        .get(path)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("missing string field {path}").into())
}

fn required_value<'a>(value: &'a Value, path: &str) -> Result<&'a Value> {
    value
        .get(path)
        .ok_or_else(|| format!("missing field {path}").into())
}

fn verify_file(path: &Path, expected: &str) -> Result<()> {
    let actual = digest(&fs::read(path)?);
    if actual != expected {
        return Err(format!("unexpected SHA-256 for {}: {actual}", path.display()).into());
    }
    Ok(())
}

fn create_new(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = OpenOptions::new().create_new(true).write(true).open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

fn json_bytes(value: &Value) -> Result<Vec<u8>> {
    let mut bytes = serde_json::to_vec_pretty(value)?;
    bytes.push(b'\n');
    Ok(bytes)
}

fn write_json(path: &Path, value: &Value) -> Result<Vec<u8>> {
    let bytes = json_bytes(value)?;
    create_new(path, &bytes)?;
    Ok(bytes)
}

fn write_jsonl(path: &Path, values: &[Value]) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    for value in values {
        serde_json::to_writer(&mut bytes, value)?;
        bytes.push(b'\n');
    }
    create_new(path, &bytes)?;
    Ok(bytes)
}

fn span_with_hash(value: &Value) -> Result<Value> {
    let mut object = value
        .as_object()
        .ok_or_else(|| "source span is not an object".to_string())?
        .clone();
    let raw = object
        .get("raw_latex")
        .and_then(Value::as_str)
        .ok_or_else(|| "source span is missing raw_latex".to_string())?
        .to_owned();
    object.insert("exact_byte_length".into(), Value::from(raw.len() as u64));
    object.insert(
        "exact_bytes_sha256".into(),
        Value::from(digest(raw.as_bytes())),
    );
    Ok(Value::Object(object))
}

fn open_logic_excerpt(
    review: &Value,
    payload: &Value,
    record_id: &str,
    role: &str,
    span_key: &str,
    raw_key: &str,
) -> Result<Value> {
    let record = required_value(
        review
            .get("records")
            .ok_or_else(|| "Open Logic records missing".to_string())?,
        record_id,
    )?;
    let span = required_value(record, span_key)?;
    let raw = required_str(payload, raw_key)?;
    let expected_hash = required_str(span, "sha256")?;
    let actual_hash = digest(raw.as_bytes());
    if actual_hash != expected_hash {
        return Err(format!("raw hash mismatch for {record_id} {role}").into());
    }
    let mut source_span = span_with_hash(&json!({
        "path": required_str(span, "path")?,
        "first_line": required_value(span, "first_line")?,
        "last_line": required_value(span, "last_line")?,
        "sha256": expected_hash,
        "source_url": required_str(span, "source_url")?,
        "raw_latex": raw,
    }))?;
    if source_span
        .get("exact_bytes_sha256")
        .and_then(Value::as_str)
        != Some(expected_hash)
    {
        return Err(format!("source span digest mismatch for {record_id} {role}").into());
    }
    if let Some(object) = source_span.as_object_mut() {
        object.remove("raw_latex");
    }
    let raw_bytes = raw.as_bytes();
    Ok(json!({
        "record_id": record_id,
        "excerpt_id": format!("{record_id}-{role}"),
        "excerpt_role": role,
        "assertion_kind": required_str(record, "kind")?,
        "chapter": required_str(record, "chapter")?,
        "section": required_str(record, "section")?,
        "printed_number": required_str(record, "printed_number")?,
        "printed_page": required_value(record, "printed_page")?,
        "physical_pdf_page": required_value(record, "physical_pdf_page")?,
        "pdf_url": required_str(record, "pdf_url")?,
        "author": required_str(review, "author")?,
        "book": required_str(review, "book")?,
        "edition": required_str(review, "edition")?,
        "language": required_str(review, "language")?,
        "license": required_str(review, "license")?,
        "license_source": required_str(review, "license_source")?,
        "license_url": required_str(review, "license_url")?,
        "source_revision": required_str(review, "source_revision")?,
        "source_archive_sha256": required_str(review, "source_archive_sha256")?,
        "pdf_sha256": required_str(review, "pdf_sha256")?,
        "raw_latex": raw,
        "encoding": "UTF-8",
        "exact_byte_length": raw_bytes.len(),
        "exact_bytes_sha256": actual_hash,
        "source_span": source_span,
        "status": "source_validated_review_candidate",
        "context_closed": false,
        "gates": {
            "source_revision_and_locator": "PASS",
            "license_attribution": "PASS",
            "exact_source_bytes": "PASS",
            "formula_and_macro_preservation": "PASS",
            "context_closure": "BLOCKED",
            "mathematical_dependency_closure": "BLOCKED",
            "source_family_holdout": "PENDING",
            "train_dev_test_exam_separation": "PENDING"
        },
        "blockers": [
            "context_closed is false in the pinned review record",
            "source macros and edition-specific tags are retained, not rendered or equivalence-checked",
            "proof dependency closure is not verified for this review corpus",
            "formal source-family and holdout split is not frozen"
        ],
        "formal_training_admitted": false,
        "retrieval_admitted": false,
        "dev_test_admitted": false,
        "exam_eligible": false
    }))
}

fn parse_tsv(path: &Path, expected_columns: usize) -> Result<Vec<Vec<String>>> {
    let text = fs::read_to_string(path)?;
    let mut rows = Vec::new();
    for line in text.lines().filter(|line| !line.trim().is_empty()).skip(1) {
        let fields = line
            .trim_end_matches('\r')
            .split('\t')
            .map(str::to_owned)
            .collect::<Vec<_>>();
        if fields.len() != expected_columns {
            return Err(format!("unexpected TSV width in {}", path.display()).into());
        }
        rows.push(fields);
    }
    Ok(rows)
}

fn basic_excerpt(value: Option<&Value>) -> Result<Option<Value>> {
    let Some(value) = value else { return Ok(None) };
    let mut object = value
        .as_object()
        .ok_or_else(|| "Basic Analysis excerpt is not an object".to_string())?
        .clone();
    if let Some(raw) = object
        .get("raw_latex")
        .and_then(Value::as_str)
        .map(str::to_owned)
    {
        object.insert("exact_byte_length".into(), Value::from(raw.len() as u64));
        object.insert(
            "exact_bytes_sha256".into(),
            Value::from(digest(raw.as_bytes())),
        );
    }
    Ok(Some(Value::Object(object)))
}

fn basic_dependency_inventory(
    root: &Path,
    selection_path: &Path,
    review_path: &Path,
) -> Result<Value> {
    let selection = parse_tsv(selection_path, 11)?;
    let mut selection_rows = Vec::new();
    for fields in &selection {
        selection_rows.push(json!({
            "number": fields[0],
            "volume": fields[1],
            "section": fields[2],
            "source_path": fields[3],
            "kind": fields[4],
            "statement_lines": fields[5],
            "proof_lines": fields[6],
            "context_lines": fields[7],
            "printed_pages": fields[8],
            "pdf_pages": fields[9],
            "review_reason": fields[10],
            "status": "review_only",
            "training_admitted": false,
            "retrieval_admitted": false
        }));
    }

    let archive = root.join("textbooks/basic-analysis-v6.3-source/source.tar.gz");
    let pdf = root.join("textbooks/basic-analysis-i/book.pdf");
    verify_file(&archive, BASIC_ANALYSIS_SOURCE_SHA)?;
    verify_file(&pdf, BASIC_ANALYSIS_PDF_SHA)?;

    let review_text = fs::read_to_string(review_path)?;
    let mut dependency_records = Vec::new();
    for line in review_text.lines().filter(|line| !line.trim().is_empty()) {
        let record: Value = serde_json::from_str(line)?;
        let reason = required_str(&record, "reason")?;
        let statement = basic_excerpt(record.get("statement"))?;
        let proof = basic_excerpt(record.get("proof"))?;
        dependency_records.push(json!({
            "record_id": required_str(&record, "id")?,
            "kind": required_str(&record, "kind")?,
            "source_path": required_str(&record, "source_path")?,
            "source_revision": required_str(&record, "source_revision")?,
            "source_archive_sha256": required_str(&record, "source_archive_sha256")?,
            "pdf_sha256": required_str(&record, "pdf_sha256")?,
            "license": required_str(&record, "license")?,
            "license_evidence": required_str(&record, "license_evidence")?,
            "statement": statement,
            "proof": proof,
            "context_entry_count": record.get("context").and_then(Value::as_array).map_or(0, Vec::len),
            "review_reason": reason,
            "status": "review_only",
            "gates": {
                "source_revision_and_hashes": "PASS",
                "license_attribution": "PASS",
                "exact_author_text": "PASS",
                "context_closure": "BLOCKED",
                "transitive_dependency_closure": "BLOCKED",
                "source_family_holdout": "PENDING"
            },
            "blockers": [
                reason,
                "formal source-family and holdout split is not frozen"
            ],
            "training_admitted": false,
            "retrieval_admitted": false,
            "dev_test_admitted": false,
            "exam_eligible": false
        }));
    }
    if dependency_records.is_empty() {
        return Err("Basic Analysis dependency review is empty".into());
    }
    Ok(json!({
        "source": "Jiří Lebl, Basic Analysis, v6.3, Volume I",
        "source_revision": BASIC_ANALYSIS_REVISION,
        "source_archive_sha256": BASIC_ANALYSIS_SOURCE_SHA,
        "pdf_sha256": BASIC_ANALYSIS_PDF_SHA,
        "selection_manifest": "data/al-mathcorpus/acquisition/basic-analysis-verbatim-v0.1.tsv",
        "dependency_review": "data/corpus-store/processed/theorem-cards/basic-analysis-v6.3-dependencies-v0.1/review.jsonl",
        "selection_entry_count": selection_rows.len(),
        "dependency_review_entry_count": dependency_records.len(),
        "total_review_entry_count": selection_rows.len() + dependency_records.len(),
        "selection_rows": selection_rows,
        "dependency_review_records": dependency_records,
        "formal_training_admitted": false,
        "retrieval_admitted": false,
        "closure_status": {
            "I-3.3.8": "open_transitive_prerequisites",
            "I-4.2.3": "open_missing_context",
            "I-4.2.4": "open_transitive_prerequisites"
        }
    }))
}

fn verify_extractor_rerun(rerun_dir: &Path, review: &Value, payload: &Value) -> Result<()> {
    let rerun_review = read_json(&rerun_dir.join("review.json"))?;
    let rerun_payload = read_json(&rerun_dir.join("payloads.json"))?;
    for field in [
        "source_revision",
        "source_archive_sha256",
        "pdf_sha256",
        "author",
        "book",
        "edition",
        "license",
    ] {
        if rerun_review.get(field) != review.get(field) {
            return Err(
                format!("Open Logic extractor rerun differs in review field {field}").into(),
            );
        }
    }
    if rerun_review.get("records") != review.get("records") {
        return Err("Open Logic extractor rerun records differ from the reviewed evidence".into());
    }
    if rerun_payload != *payload {
        return Err("Open Logic extractor rerun payloads differ from the reviewed evidence".into());
    }
    Ok(())
}

fn nemotron_inventory(root: &Path) -> Result<Value> {
    let report_path = root.join("experiments/verification/nemotron-candidate-audit-v1/report.json");
    let report = read_json(&report_path)?;
    let limitations = required_value(&report, "limitations")?.clone();
    Ok(json!({
        "status": "sample_candidate_audit_only_quarantined",
        "candidate_rows": required_value(&report, "candidate_rows")?,
        "collision_components": required_value(&report, "collision_components")?,
        "collision_components_with_expected_answer_string_variants": required_value(&report, "collision_components_with_expected_answer_string_variants")?,
        "distinct_publisher_posts": required_value(&report, "distinct_publisher_posts")?,
        "missing_source_rows": required_value(&report, "missing_source_rows")?,
        "pinned_dataset_revision": required_value(&report, "pinned_dataset_revision")?,
        "shards_sha256": required_value(&report, "shards_sha256")?,
        "limitations": limitations,
        "gates": {
            "original_problem_rights": "BLOCKED",
            "source_revision_and_attribution": "BLOCKED",
            "mathematical_truth_and_equivalence": "BLOCKED",
            "semantic_contamination_clearance": "BLOCKED",
            "source_family_holdout": "BLOCKED"
        },
        "blockers": [
            "AoPS rows have no distinct source URLs in the bounded candidate sample",
            "publisher post IDs do not pin source revision or rights",
            "answer strings are not checked for mathematical equivalence or truth",
            "semantic contamination and held-out family clearance are absent"
        ],
        "training_admitted": false,
        "retrieval_admitted": false,
        "exam_eligible": false
    }))
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.len() != 3 {
        return Err(
            "usage: formal-corpus-audit <cra-root> <new-output-directory> <open-logic-rerun-directory>"
                .into(),
        );
    }
    let root = PathBuf::from(&args[0]);
    let out = PathBuf::from(&args[1]);
    let extractor_rerun = PathBuf::from(&args[2]);
    if !out.is_dir() {
        return Err("output directory must already exist and be empty".into());
    }
    if fs::read_dir(&out)?.next().is_some() {
        return Err("output directory must be empty; refusing to overwrite artifacts".into());
    }
    if !extractor_rerun.is_dir() {
        return Err("Open Logic extractor rerun directory must exist".into());
    }

    let open_review_path = root.join(
        "data/corpus-store/processed/theorem-cards/open-logic-2e19d09-review-v0.1/review.json",
    );
    let open_payload_path = root.join(
        "data/corpus-store/processed/theorem-cards/open-logic-2e19d09-review-v0.1/payloads.json",
    );
    let open_review = read_json(&open_review_path)?;
    let open_payload = read_json(&open_payload_path)?;
    if required_str(&open_review, "source_revision")? != OPEN_LOGIC_REVISION
        || required_str(&open_review, "source_archive_sha256")? != OPEN_LOGIC_SOURCE_SHA
        || required_str(&open_review, "pdf_sha256")? != OPEN_LOGIC_PDF_SHA
    {
        return Err(
            "Open Logic review metadata is not pinned to the expected revision and hashes".into(),
        );
    }
    verify_file(
        &root.join("data/corpus-store/textbooks/open-logic-2e19d09-source/source.tar.gz"),
        OPEN_LOGIC_SOURCE_SHA,
    )?;
    verify_file(
        &root.join("data/corpus-store/textbooks/open-logic-complete/book.pdf"),
        OPEN_LOGIC_PDF_SHA,
    )?;
    verify_extractor_rerun(&extractor_rerun, &open_review, &open_payload)?;

    let records = open_review
        .get("records")
        .and_then(Value::as_object)
        .ok_or_else(|| "Open Logic records are not an object".to_string())?;
    let payloads = open_payload
        .as_object()
        .ok_or_else(|| "Open Logic payloads are not an object".to_string())?;
    let mut ids = records.keys().cloned().collect::<Vec<_>>();
    ids.sort();
    let mut excerpts = Vec::new();
    for id in &ids {
        let payload = payloads
            .get(id)
            .ok_or_else(|| format!("missing payload for {id}"))?;
        excerpts.push(open_logic_excerpt(
            &open_review,
            payload,
            id,
            "statement",
            "statement",
            "statement_raw_latex",
        )?);
        if records[id]
            .get("proof")
            .is_some_and(|proof| !proof.is_null())
        {
            excerpts.push(open_logic_excerpt(
                &open_review,
                payload,
                id,
                "proof",
                "proof",
                "proof_raw_latex",
            )?);
        }
    }
    if ids.len() != 7 || excerpts.len() != 9 {
        return Err(format!(
            "unexpected Open Logic evidence counts: {} records, {} excerpts",
            ids.len(),
            excerpts.len()
        )
        .into());
    }

    let basic_inventory = basic_dependency_inventory(
        &root.join("data/corpus-store"),
        &root.join("data/al-mathcorpus/acquisition/basic-analysis-verbatim-v0.1.tsv"),
        &root.join(
            "data/corpus-store/processed/theorem-cards/basic-analysis-v6.3-dependencies-v0.1/review.jsonl",
        ),
    )?;
    let nemotron = nemotron_inventory(&root)?;
    let admission_policy = read_json(&root.join("data/al-mathcorpus/theorem-admission.json"))?;
    if !admission_policy
        .get("training_shards")
        .and_then(Value::as_array)
        .is_some_and(Vec::is_empty)
        || !admission_policy
            .get("knowledge_retrieval_shards")
            .and_then(Value::as_array)
            .is_some_and(Vec::is_empty)
    {
        return Err("existing admission policy is not fail-closed".into());
    }

    let extractor_command = format!(
        "cargo run -p cra-data --bin open-logic-review -- {} {}",
        root.join("data/corpus-store").display(),
        extractor_rerun.display()
    );

    let basic_path = "basic-analysis-inventory.json";
    let nemotron_path = "nemotron-quarantine.json";
    let excerpts_path = "source-excerpts.jsonl";
    let basic_bytes = write_json(&out.join(basic_path), &basic_inventory)?;
    let nemotron_bytes = write_json(&out.join(nemotron_path), &nemotron)?;
    let excerpts_bytes = write_jsonl(&out.join(excerpts_path), &excerpts)?;

    let admission = json!({
        "artifact": "CRA-ADMISSION-20261201",
        "generated_on": "2026-12-01",
        "status": "formal_admission_closed_fail_closed",
        "decision": "NO_FORMAL_ADMISSION",
        "scope": "bounded pinned-source evidence only; no wide-source expansion",
        "machine_readable_report": "experiments/verification/formal-corpus-admission-v1/admission.json",
        "policy": {
            "policy_id": required_str(&admission_policy, "policy_id")?,
            "language": required_str(&admission_policy, "language")?,
            "payload_policy": required_str(&admission_policy, "payload_policy")?,
            "required_source_fields": required_value(&admission_policy, "require_source_fields")?,
            "admission_authority": "data/al-mathcorpus/theorem-admission.json"
        },
        "counts": {
            "open_logic_assertions": ids.len(),
            "open_logic_exact_source_spans": excerpts.len(),
            "open_logic_statement_spans": ids.len(),
            "open_logic_proof_spans": excerpts.len() - ids.len(),
            "basic_analysis_selection_entries": basic_inventory["selection_entry_count"],
            "basic_analysis_dependency_review_entries": basic_inventory["dependency_review_entry_count"],
            "basic_analysis_total_review_entries": basic_inventory["total_review_entry_count"],
            "formal_training_admitted": 0,
            "formal_retrieval_admitted": 0,
            "formal_dev_admitted": 0,
            "formal_test_admitted": 0,
            "formal_exam_admitted": 0
        },
        "formal_split_assignment": {
            "train": [],
            "dev": [],
            "test": [],
            "exam": [],
            "status": "not_frozen"
        },
        "source_extraction": {
            "status": "verified_by_existing_open_logic_review_extractor",
            "extractor": "crates/cra-data/src/bin/open-logic-review.rs",
            "cwd": root.display().to_string(),
            "command": extractor_command,
            "rerun_output_directory": extractor_rerun.display().to_string(),
            "archive_open_member_extraction_and_line_slicing": "PASS",
            "source_boundary_and_pdf_locator_checks": "PASS",
            "payload_reproduction_match": "PASS",
            "formal_corpus_audit_independent_archive_slicing": false
        },
        "open_logic": {
            "status": "source_validated_review_candidates_only",
            "author": required_str(&open_review, "author")?,
            "book": required_str(&open_review, "book")?,
            "edition": required_str(&open_review, "edition")?,
            "license": required_str(&open_review, "license")?,
            "license_source": required_str(&open_review, "license_source")?,
            "source_revision": OPEN_LOGIC_REVISION,
            "source_archive_sha256": OPEN_LOGIC_SOURCE_SHA,
            "pdf_sha256": OPEN_LOGIC_PDF_SHA,
            "assertion_count": ids.len(),
            "exact_source_span_count": excerpts.len(),
            "training_admitted": 0,
            "retrieval_admitted": 0,
            "records": ids,
            "review_evidence": "data/corpus-store/processed/theorem-cards/open-logic-2e19d09-review-v0.1/review.json",
            "raw_payload_evidence": "data/corpus-store/processed/theorem-cards/open-logic-2e19d09-review-v0.1/payloads.json",
            "limitations": required_value(&open_review, "limitations")?
        },
        "basic_analysis": {
            "status": "review_only",
            "evidence": "basic-analysis-inventory.json",
            "source_revision": BASIC_ANALYSIS_REVISION,
            "source_archive_sha256": BASIC_ANALYSIS_SOURCE_SHA,
            "pdf_sha256": BASIC_ANALYSIS_PDF_SHA,
            "training_admitted": 0,
            "retrieval_admitted": 0,
            "closure_status": basic_inventory["closure_status"]
        },
        "nemotron": {
            "status": "sample_candidate_audit_only_quarantined",
            "evidence": nemotron_path,
            "training_admitted": false,
            "retrieval_admitted": false,
            "exam_eligible": false
        },
        "retired_source_exclusion": {
            "status": "verified_in_existing_policy",
            "policy_evidence": "data/al-mathcorpus/theorem-admission.json",
            "permanently_retired": required_value(&admission_policy, "permanently_retired")?,
            "derived_reentry": false,
            "retired_chinese_cards_in_this_export": 0
        },
        "gate_matrix": {
            "exact_open_english_originals": "PASS for the 9 Open Logic source spans only",
            "source_revision_and_license": "PASS for Open Logic and Basic Analysis evidence cited here",
            "attributable_exact_bytes": "PASS for the 9 Open Logic raw slices; Basic Analysis raw evidence remains review-only",
            "mathematical_context_closure": "BLOCKED",
            "dependency_closure": "BLOCKED",
            "source_family_disjoint_splits": "BLOCKED",
            "blind_exam_independence": "BLOCKED",
            "nemotron_original_rights_and_source_verification": "BLOCKED",
            "retired_chinese_seed_reentry": "PASS: excluded and not re-entered"
        },
        "blockers": [
            "Open Logic records have context_closed=false; macros and edition-specific tags are retained without equivalence review",
            "Open Logic proof dependency closure is not verified",
            "Basic Analysis has open transitive prerequisites, missing context, figure assets, and source exercises in the reviewed evidence",
            "No formal train/dev/test source-family split or blind exam manifest is frozen",
            "Nemotron lacks complete original-problem rights/source revision verification and mathematical/holdout clearance",
            "The evaluation protocol remains draft_not_frozen"
        ],
        "evidence_paths": [
            excerpts_path,
            basic_path,
            nemotron_path,
            "data/al-mathcorpus/theorem-admission.json",
            "experiments/manifests/theorem_manifest.json",
            "experiments/protocol/evaluation_protocol.yaml",
            "experiments/reports/readiness-audit.md",
            "data/al-mathcorpus/acquisition/textbook-sources.tsv"
        ],
        "source_inventory_reference": {
            "path": "data/al-mathcorpus/acquisition/textbook-sources.tsv",
            "status": "linked_existing_inventory_not_reinventoried"
        },
        "formal_training_release": false,
        "formal_retrieval_release": false,
        "formal_exam_release": false
    });
    let admission_bytes = write_json(&out.join("admission.json"), &admission)?;

    let mut sums = BTreeMap::new();
    sums.insert("admission.json", digest(&admission_bytes));
    sums.insert(basic_path, digest(&basic_bytes));
    sums.insert(nemotron_path, digest(&nemotron_bytes));
    sums.insert(excerpts_path, digest(&excerpts_bytes));
    let mut checksum_text = String::new();
    for (path, sha) in sums {
        checksum_text.push_str(&format!("{sha}  {path}\n"));
    }
    create_new(&out.join("SHA256SUMS"), checksum_text.as_bytes())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn digest_is_sha256() {
        assert_eq!(
            digest(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn create_new_refuses_overwrite() {
        let directory =
            std::env::temp_dir().join(format!("formal-corpus-audit-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir(&directory).unwrap();
        let path = directory.join("artifact");
        create_new(&path, b"one").unwrap();
        assert!(create_new(&path, b"two").is_err());
        let _ = fs::remove_dir_all(directory);
    }
}
