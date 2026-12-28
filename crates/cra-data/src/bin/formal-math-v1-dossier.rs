#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const DIR: &str = "experiments/data-specialist/cra-math-v1";
const PACKETS: [&str; 4] = ["affine-exam", "relation-exam", "recurrence-exam", "exams"];
const SPLITS: [&str; 2] = ["development", "research-v1"];

fn member(root: &Path, name: &str) -> Result<Vec<u8>> {
    let p = root.join(name);
    if !p.symlink_metadata()?.is_file() {
        return Err(format!("non-regular dossier member: {name}").into());
    }
    Ok(fs::read(p)?)
}

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn load(root: &Path, name: &str) -> Result<(Value, String)> {
    let bytes = member(root, name)?;
    Ok((serde_json::from_slice(&bytes)?, sha(&bytes)))
}

fn field<'a>(row: &'a Value, name: &str) -> Result<&'a str> {
    row[name]
        .as_str()
        .ok_or_else(|| format!("missing string field {name}").into())
}

fn rows(bytes: &[u8]) -> Result<Vec<Value>> {
    if bytes.last() != Some(&b'\n') {
        return Err("dossier JSONL lacks terminal newline".into());
    }
    bytes[..bytes.len() - 1]
        .split(|&b| b == b'\n')
        .map(|line| Ok(serde_json::from_slice(line)?))
        .collect()
}

fn validate_member(
    root: &Path,
    packet: &str,
    manifest: &Value,
    member_name: &str,
) -> Result<(Value, Vec<Value>)> {
    let path = format!("{packet}/{member_name}");
    let bytes = member(root, &path)?;
    let hash = sha(&bytes);
    if manifest["files"][member_name]["sha256"] != hash {
        return Err(format!("packet member hash mismatch: {path}").into());
    }
    let rows = rows(&bytes)?;
    Ok((json!({"path":path,"sha256":hash,"rows":rows.len()}), rows))
}

fn eval(root: &Path) -> Result<BTreeMap<&'static str, Value>> {
    let mut split_counts = BTreeMap::<String, u64>::new();
    let mut split_groups: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut ids = BTreeSet::new();
    let mut group_owner = BTreeMap::new();
    let mut packet_records = Vec::new();
    let mut screens = Vec::new();
    let mut split_records: BTreeMap<&str, Vec<Value>> = BTreeMap::new();
    let mut train_pins = BTreeMap::new();
    for (name, rows) in [
        ("programmatic-math-v2", 285_000),
        ("programmatic-math-reserve-v2", 1_096_000),
    ] {
        let (input, _) = load(root, &format!("../../corpora/{name}/manifest.json"))?;
        let digest = field(&input["files"]["train.text.jsonl"], "sha256")?.to_owned();
        train_pins.insert(format!("experiments/corpora/{name}"), (rows, digest));
    }
    for (name, key) in [("bank", "row_count"), ("repair-balance", "training_rows")] {
        let (input, _) = load(root, &format!("{name}/manifest.json"))?;
        let digest = field(&input["files"]["train.text.jsonl"], "sha256")?.to_owned();
        let rows = input[key].as_u64().ok_or("missing train inventory")?;
        train_pins.insert(format!("{DIR}/{name}/train.text.jsonl"), (rows, digest));
    }
    for packet in PACKETS {
        let manifest_path = format!("{packet}/manifest.json");
        let (manifest, manifest_hash) = load(root, &manifest_path)?;
        if manifest["blind"] != false
            || manifest["formal_ready"] == true
            || manifest["formal_benchmark_ready"] == true
        {
            return Err("unexpected public candidate status".into());
        }
        let (exclusion_member, index) =
            validate_member(root, packet, &manifest, "exclusion-index.jsonl")?;
        let (screen, screen_sha) = load(root, &format!("{packet}-public-screen.json"))?;
        if screen["formal_clearance"] != false
            || screen["exclusion_index_sha256"] != exclusion_member["sha256"]
        {
            return Err("public screen is not bound to the exact exclusion index".into());
        }
        let streams = screen["streams"]
            .as_array()
            .ok_or("missing screen streams")?;
        let mut expected = train_pins.clone();
        for stream in streams {
            let name = field(stream, "source")?;
            if expected.remove(name).is_none_or(|(rows, digest)| {
                stream["train_rows"] != rows || stream["train_sha256"] != digest
            }) {
                return Err("public screen train inputs are incomplete or inconsistent".into());
            }
        }
        if !expected.is_empty() {
            return Err("public screen is missing train comparison sources".into());
        }
        let mut indexed = BTreeMap::new();
        for row in index {
            let id = field(&row, "id")?.to_owned();
            let split = field(&row, "split")?.to_owned();
            let code = field(&row, "e_code")?;
            let code = code
                .strip_prefix("E0")
                .map_or_else(|| code.to_owned(), |v| format!("E{v}"));
            let group = field(&row, "match_group_id")?.to_owned();
            let cohort = format!("{packet}/{split}/{code}");
            if !SPLITS.contains(&split.as_str())
                || !ids.insert(id.clone())
                || indexed.insert(id, split).is_some()
                || group_owner.entry(group.clone()).or_insert(cohort.clone()) != &cohort
            {
                return Err("duplicate public ID or group crossed a split or cohort".into());
            }
            *split_counts.entry(cohort.clone()).or_default() += 1;
            split_groups.entry(cohort).or_default().insert(group);
        }
        for split in SPLITS {
            let (prompts, p) =
                validate_member(root, packet, &manifest, &format!("{split}/prompts.jsonl"))?;
            let (references, r) = validate_member(
                root,
                packet,
                &manifest,
                &format!("{split}/references.jsonl"),
            )?;
            if prompts["sha256"] != screen["evaluation"][split]["sha256"]
                || p.len() != r.len()
                || p.is_empty()
            {
                return Err("unmatched public prompt or reference stream".into());
            }
            let reference_ids: BTreeSet<_> = r
                .iter()
                .map(|row| field(row, "id"))
                .collect::<Result<_>>()?;
            for row in &p {
                let id = field(row, "id")?;
                if !reference_ids.contains(id)
                    || indexed.remove(id).as_deref() != Some(split)
                    || sha(field(row, "prompt")?.as_bytes()) != id
                {
                    return Err("unmatched public prompt identity".into());
                }
            }
            split_records
                .entry(split)
                .or_default()
                .push(json!({"packet":packet,"prompts":prompts,"references":references}));
        }
        if !indexed.is_empty() {
            return Err("public exclusion rows missing prompts".into());
        }
        packet_records.push(json!({"packet":packet,"path":manifest_path,"sha256":manifest_hash,"index":exclusion_member}));
        screens.push(json!({"path":format!("{packet}-public-screen.json"),"sha256":screen_sha,"rows_by_cohort":screen["evaluation_rows_by_cohort"],
            "streams":screen["streams"].as_array().ok_or("missing screen streams")?.iter().map(|r|json!({"source":r["source"],"rows":r["train_rows"],"sha256":r["train_sha256"],"counts_by_cohort":r["counts_by_cohort"],"exact_eval_ids":r["exact_by_evaluation_id"].as_object().map_or(0,|o|o.len()),"whitespace_eval_ids":r["whitespace_normalized_by_evaluation_id"].as_object().map_or(0,|o|o.len()),"digit_mask_eval_ids":r["lexical_digit_mask_candidate_by_evaluation_id"].as_object().map_or(0,|o|o.len())})).collect::<Vec<_>>() }));
    }
    let groups = split_groups
        .iter()
        .map(|(k, v)| (k, v.len()))
        .collect::<BTreeMap<_, _>>();
    let mut output = BTreeMap::new();
    for (split, file) in [
        ("development", "development-manifest.json"),
        ("research-v1", "research-test-manifest.json"),
    ] {
        let rows = split_counts
            .iter()
            .filter(|(k, _)| k.split('/').nth(1) == Some(split))
            .map(|(_, n)| n)
            .sum::<u64>();
        output.insert(file, json!({"schema_version":1,"split":split,"status":"public_fingerprint_frozen_candidates_only","formal":false,"blind":false,"rows":rows,
            "minimum_formal_target":if split=="development"{2_000}else{5_000},"packets":split_records[split],"train_or_tokenizer_fit":false}));
    }
    output.insert("exam-exclusion-index.json",json!({"schema_version":1,"status":"public_candidates_only_missing_formal_and_private_authority","formal":false,"index_rows":ids.len(),"group_count":group_owner.len(),"counts_by_packet_split_group":split_counts,"evaluation_group_counts_including_singletons":groups,"packets":packet_records,
        "group_code_policy":"Packet identity is part of the cohort. The 32 exact-DAG probes use task codes, not claims that scientific IID or OOD axes were isolated; use affine, relation and recurrence matched contrasts for those questions.",
        "disallowed_overlap":["exact or normalized question","same canonical mathematical instance","adjudicated paraphrase","cohort-reserved expression, template, relation, composition, depth or source where applicable"],
        "can_share":"E1 permits the same actual task family and template in the science protocol; no automatic waiver to existing verifier.","external_exam_items":null,"private_blind_index_hash":null}));
    output.insert("dataset-leakage-report.json",json!({"schema_version":1,"status":"partial_public_checks_not_formally_cleared","formal":false,"screens":screens,
        "counts_are_train_eval_pairs":true,"digit_mask_meaning":"shape hint, not equivalence or detection of paraphrase; deliberate IID or surface sharing is reported rather than counted as a leak",
        "affine_canonical":"255000 indexed historic linear/repair rows checked; selected keys disjoint from them, and across eval groups; paired renderings intentionally share keys within a group",
        "relational_canonical":"canonical active arithmetic paths deduplicated across relation-control groups; graph bundle uses distinct graph IDs. Cross-schema equivalence not assessed.",
        "prior_source_evidence":"../../verification/corpus-source-overlap-v1.json","holdout_contamination":"unknown; no E9 body or independent private package has been cleared"}));
    Ok(output)
}

fn training_candidates(root: &Path) -> Result<BTreeMap<&'static str, Value>> {
    let (bank, bank_hash) = load(root, "bank/manifest.json")?;
    let (repair, repair_hash) = load(root, "repair-balance/manifest.json")?;
    let (steps, steps_hash) = load(root, "base-steps-v3.json")?;
    if bank["admitted"] != false
        || bank["training_authorized"] != false
        || repair["status"] != "training_candidate_not_admitted"
        || steps["failed_rows"] != 0
    {
        return Err("unexpected training candidate evidence state".into());
    }
    let (bank_text, _) = validate_member(root, "bank", &bank, "train.text.jsonl")?;
    let (bank_meta, _) = validate_member(root, "bank", &bank, "train.metadata.jsonl")?;
    let (repair_text, _) = validate_member(root, "repair-balance", &repair, "train.text.jsonl")?;
    let (repair_meta, _) =
        validate_member(root, "repair-balance", &repair, "train.metadata.jsonl")?;
    if bank_text["rows"] != bank["row_count"]
        || bank_meta["rows"] != bank["row_count"]
        || repair_text["rows"] != repair["training_rows"]
        || repair_meta["rows"] != repair["training_rows"]
    {
        return Err("candidate text/metadata counts mismatch".into());
    }
    Ok(BTreeMap::from([
        (
            "generator-manifest.json",
            json!({"schema_version":1,"formal":false,"admitted":0,"status":"candidate_outputs_only","generators":[
            {"entry":"formal-math-v1-generate","manifest":"bank/manifest.json","manifest_sha256":bank_hash,"model_text":bank_text,"metadata":bank_meta},
            {"entry":"formal-math-v1-remediate","manifest":"repair-balance/manifest.json","manifest_sha256":repair_hash,"model_text":repair_text,"metadata":repair_meta}],
            "historical_manifest":"../../corpora/programmatic-math-v2/manifest.json","model_text_has_no_metadata":true,
            "scope":"Files are reproducible candidates, not a global uniqueness or licensing receipt; separate comparison schemas do not imply matching canonical IDs."}),
        ),
        (
            "coverage-report.json",
            json!({"schema_version":1,"status":"observed_coverage_not_sufficient_for_formal_training","taxonomic_axes":"math-topic-taxonomy.md",
            "v2_base":{"checked":steps["checked_rows"],"failed":steps["failed_rows"],"report_sha256":steps_hash,"worked_families":steps["families"]},
            "gap_bank":{"rows":bank["row_count"],"counts_by_leaf":bank["counts_by_gap"],"taxonomy":bank["taxonomy"],"counts_by_expression_schema":bank["counts_by_expression_schema"],"manifest_sha256":bank_hash},
            "affine_repair":{"rows":repair["training_rows"],"conditional_zero_proposal_counts":repair["proposal_zero_counts"],"same_algorithm_as_existing":true,"manifest_sha256":repair_hash},
            "external":{"reviewed_public_source_records":1,"admitted_examples":0,"open_logic_semantic_scope":"definitions and two exact source results; no training release"},
            "missing":["sufficient independent depth, domain, and expression support per leaf","fully closed natural-language proof context","representative long-context/English distribution","train-to-eval cross-schema equivalence audit","empirical sample efficiency of any arm"],
            "actual_admitted_mathematical_structures":null}),
        ),
    ]))
}

fn main() -> Result<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let [root, name] = args.as_slice() else {
        return Err("usage: formal-math-v1-dossier <CRA-root> <artifact-name>".into());
    };
    let root = Path::new(root).join(DIR);
    let name = name.to_str().ok_or("invalid dossier file name")?;
    let files = match name {
        "generator-manifest.json" | "coverage-report.json" => training_candidates(&root)?,
        _ => eval(&root)?,
    };
    let value = files.get(name).ok_or("unknown dossier file")?;
    println!("{}", serde_json::to_string_pretty(value)?);
    Ok(())
}
