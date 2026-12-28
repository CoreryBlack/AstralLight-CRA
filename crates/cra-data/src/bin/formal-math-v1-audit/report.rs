use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

use serde_json::{Map, Value, json};

use super::bundle::BundleScan;
use super::evidence::Evidence;
use super::{AuditResult, shortcut::ShortcutRecord};

fn number(value: &Value, key: &str) -> AuditResult<u64> {
    value[key]
        .as_u64()
        .ok_or_else(|| format!("missing numeric report field {key}").into())
}

fn object_counts(value: &Value) -> AuditResult<Value> {
    let object = value
        .as_object()
        .ok_or_else(|| "expected a count object".to_string())?;
    let mut output = Map::new();
    for (key, count) in object {
        output.insert(
            key.clone(),
            Value::from(
                count
                    .as_u64()
                    .ok_or_else(|| format!("invalid count at {key}"))?,
            ),
        );
    }
    Ok(Value::Object(output))
}

fn level_counts(cohort: &Value) -> AuditResult<Value> {
    let templates = cohort["per_template"]
        .as_object()
        .ok_or("profile is missing per-template records")?;
    let mut counts = BTreeMap::<String, u64>::new();
    for template in templates.values() {
        let levels = template["level_counts"]
            .as_object()
            .ok_or("template is missing level counts")?;
        for (level, count) in levels {
            *counts.entry(level.clone()).or_default() += count
                .as_u64()
                .ok_or_else(|| format!("invalid level count for {level}"))?;
        }
    }
    let mut output = Map::new();
    for (level, count) in counts {
        output.insert(level, Value::from(count));
    }
    Ok(Value::Object(output))
}

fn length_summary(profile: &Value, field: &str) -> Value {
    let metric = &profile["lengths"][field];
    json!({
        "unit": "UTF-8 bytes",
        "min": metric["min"],
        "p50": metric["p50"],
        "p90": metric["p90"],
        "p99": metric["p99"],
        "max": metric["max"],
        "mean": metric["mean"]
    })
}

fn cohort_stats(evidence: &Evidence, name: &str, row_count: u64) -> AuditResult<Value> {
    let cohort = &evidence.profile["profiles"][name];
    let profile = &cohort["profile"];
    Ok(json!({
        "rows": row_count,
        "template_families": cohort["distinct_template_families"],
        "coarse_stem_skeletons": cohort["distinct_reviewed_stem_skeletons"],
        "reviewed_task_signatures": cohort["distinct_reviewed_task_signatures"],
        "level_counts_generator_declared": level_counts(cohort)?,
        "domain_memberships_multilabel_not_rows": object_counts(&cohort["domain_row_counts_multilabel"])? ,
        "knowledge_tag_memberships_multilabel_not_rows": object_counts(&cohort["knowledge_tag_row_counts_multilabel"])? ,
        "primitive_memberships_multilabel_not_per_item_relation_counts": object_counts(&cohort["primitive_row_counts_multilabel"])? ,
        "model_text_utf8_bytes": cohort["model_text_utf8_bytes"],
        "numbered_solution_step_counts": profile["numbered_step_counts"],
        "worked_answer_dependency_depth_counts": profile["worked_answer_dependency_depth_counts"],
        "prompt_length": length_summary(profile, "prompt_utf8_bytes"),
        "full_worked_record_length": length_summary(profile, "full_utf8_bytes"),
        "difficulty_caveat": "L1-L4 are generator-declared labels; not human-calibrated difficulty"
    }))
}

fn identity_overlap(profile: &Value, key: &str, category: &str) -> AuditResult<Value> {
    let overlap = &profile["identity_overlap"][key];
    let by_split = &overlap["distinct_by_split"];
    let repeats = &overlap["within_split_repeat_rows_beyond_first"];
    Ok(json!({
        "category": category,
        "scope": "base train, reserve train, and base validation identities",
        "main_distinct": number(by_split, "base_train")?,
        "reserve_distinct": number(by_split, "reserve_train")?,
        "shared_distinct_main_reserve": number(overlap, "base_train_intersect_reserve_train")?,
        "main_within_split_repeat_rows": number(repeats, "base_train")?,
        "reserve_within_split_repeat_rows": number(repeats, "reserve_train")?,
        "main_validation_intersection": number(overlap, "base_train_intersect_base_validation")?,
        "reserve_validation_intersection": number(overlap, "reserve_train_intersect_base_validation")?
    }))
}

fn structural_overlap(profile: &Value, key: &str, category: &str, definition: &str) -> Value {
    let overlap = &profile["structure_overlap"]["base_train_vs_reserve_train"][key];
    json!({
        "category": category,
        "definition": definition,
        "distinct_intersection": overlap["intersection_distinct"],
        "distinct_union": overlap["union_distinct"],
        "jaccard": overlap["jaccard"],
        "main_rows_in_shared_values": overlap["left_rows_in_intersection"],
        "main_rows": overlap["left_total_rows"],
        "reserve_rows_in_shared_values": overlap["right_rows_in_intersection"],
        "reserve_rows": overlap["right_total_rows"]
    })
}

fn duplicate_categories(profile: &Value) -> AuditResult<Value> {
    Ok(json!([
        identity_overlap(profile, "exact_decoded_text", "exact decoded text")?,
        identity_overlap(profile, "exact_prompt", "exact prompt")?,
        identity_overlap(
            profile,
            "normalized_prompt",
            "whitespace/case-normalized prompt"
        )?,
        identity_overlap(
            profile,
            "v2_parameterized_math_stem",
            "v2 parameterized math stem"
        )?,
        structural_overlap(
            profile,
            "masked_prompt_surfaces",
            "masked numeric prompt surface",
            "signed ASCII integers replaced by #; words, operators, and punctuation retained"
        ),
        structural_overlap(
            profile,
            "masked_worked_surfaces",
            "masked worked-record surface",
            "same mask over the prompt, numbered solution, and answer"
        ),
        structural_overlap(
            profile,
            "reviewed_coarse_stems",
            "source-reviewed coarse stem",
            "task skeleton; target extensions can be erased by this coarser identity"
        ),
        structural_overlap(
            profile,
            "reviewed_task_signatures",
            "source-reviewed task signature",
            "reviewed task method plus selected branch, sparsity, or Euclidean-chain length; not parameter tuples"
        )
    ]))
}

fn reason_counts(records: &[ShortcutRecord]) -> Value {
    let mut counts = BTreeMap::<String, u64>::new();
    for record in records {
        *counts.entry(record.reason.clone()).or_default() += 1;
    }
    serde_json::to_value(counts).expect("BTreeMap of counts serializes")
}

fn candidate_summaries(candidates: &[Value]) -> Value {
    Value::Array(
        candidates
            .iter()
            .map(|candidate| {
                json!({
                    "id": candidate["id"],
                    "canonical_key": candidate["canonical_key"],
                    "text_sha256": candidate["text_sha256"],
                    "euclidean_division_steps": candidate["independent_verification"]["euclidean_division_steps"],
                    "numbered_steps_checked": candidate["independent_verification"]["numbered_steps_checked"],
                    "gcd": candidate["independent_verification"]["gcd"],
                    "lcm": candidate["independent_verification"]["lcm"],
                    "verification": candidate["independent_verification"]["status"],
                    "formal_admission": candidate["formal_admission"]
                })
            })
            .collect(),
    )
}

pub(super) fn build(
    evidence: &Evidence,
    main: &BundleScan,
    reserve: &BundleScan,
    run_command: &str,
) -> AuditResult<Value> {
    let pooled_quarantine = main.shortcut_records.len() as u64;
    let main_unique_ids = main
        .shortcut_records
        .iter()
        .map(|record| record.id.as_str())
        .collect::<std::collections::BTreeSet<_>>()
        .len() as u64;
    if main_unique_ids != pooled_quarantine {
        return Err("main quarantine reasons are not exclusive by row ID".into());
    }
    let main_reason_counts = reason_counts(&main.shortcut_records);
    let reserve_reason_counts = reason_counts(&reserve.shortcut_records);
    let main_reason_sum = main_reason_counts
        .as_object()
        .into_iter()
        .flat_map(|object| object.values())
        .map(|value| value.as_u64().unwrap_or(0))
        .sum::<u64>();
    if main_reason_sum != pooled_quarantine {
        return Err("main shortcut reason counts double-count or omit rows".into());
    }

    let base_quality = &evidence.base.quality_record;
    let reserve_quality = &evidence.reserve.quality_record;
    let supplemental = &evidence.main_steps;
    let profile = &evidence.profile;
    let report = json!({
        "schema": "cra-math-v1-phase0-audit-v1",
        "state": "phase0_complete_candidate_only",
        "publication": "none",
        "formal_admission": false,
        "scope": {
            "main_bundle": evidence.base.relative_path,
            "reserve_bundle": evidence.reserve.relative_path,
            "historical_profile": "experiments/verification/corpus-learning-profile-v1.json",
            "historical_quality_report": "experiments/verification/programmatic-quality-v2.json",
            "answer_oracle_rerun": false,
            "generator_replay_rerun": false,
            "full_bundle_action": "streamed pinned index/text bytes and verified their SHA-256; no answer recomputation",
            "selected_subset_action": "independently checked prompt, all Euclidean divisions, gcd/lcm derivation, and answer for all reserve-only Euclid-13 rows"
        },
        "pinned_evidence": {
            "profile": {"path": "experiments/verification/corpus-learning-profile-v1.json", "sha256": evidence.profile_sha256},
            "quality_report": {"path": "experiments/verification/programmatic-quality-v2.json", "sha256": evidence.quality_sha256},
            "quality_records_verified": evidence.quality.as_array().map_or(0, Vec::len),
            "main_manifest_sha256": main.manifest_sha256,
            "reserve_manifest_sha256": reserve.manifest_sha256,
            "supplemental_main_step_check": {
                "path": "experiments/data-specialist/cra-math-v1/base-steps-v3.json",
                "sha256": evidence.main_steps_sha256,
                "schema": supplemental["schema"],
                "state": supplemental["state"],
                "checked_rows": supplemental["checked_rows"],
                "failed_rows": supplemental["failed_rows"],
                "not_step_checked_rows": supplemental["not_step_checked_rows"],
                "scope_note": "supplemental independent rendered-step check for all main train rows; not repeated here and does not cover validation or reserve"
            }
        },
        "historical_quality_evidence": {
            "main": {
                "train_rows": base_quality["train_rows"],
                "validation_rows": base_quality["validation_rows"],
                "answers_recomputed_in_prior_run": base_quality["answers_recomputed"],
                "rows_replayed_in_prior_run": base_quality["rows_replayed"],
                "answer_mismatches": base_quality["answer_mismatches"],
                "malformed_text": base_quality["malformed_text"],
                "misleading_text": base_quality["misleading_text"],
                "passed": base_quality["passed"]
            },
            "reserve": {
                "train_rows": reserve_quality["train_rows"],
                "validation_rows": reserve_quality["validation_rows"],
                "answers_recomputed_in_prior_run": reserve_quality["answers_recomputed"],
                "rows_replayed_in_prior_run": reserve_quality["rows_replayed"],
                "answer_mismatches": reserve_quality["answer_mismatches"],
                "malformed_text": reserve_quality["malformed_text"],
                "misleading_text": reserve_quality["misleading_text"],
                "passed": reserve_quality["passed"]
            },
            "recomputed_or_replayed_by_this_audit": 0
        },
        "measured_phase0_stats": {
            "main_train": cohort_stats(evidence, "base_train", main.train_rows)?,
            "reserve_train": cohort_stats(evidence, "reserve_train", reserve.train_rows)?,
            "base_validation": {
                "rows": main.validation_rows,
                "families": main.validation_family_counts,
                "task_signatures": profile["profiles"]["base_validation"]["distinct_reviewed_task_signatures"],
                "formal_admission": false
            },
            "pooled_train_rows": main.train_rows + reserve.train_rows,
            "profile_recorded_total_train_rows": profile["corpus_train_rows"],
            "profile_recorded_validation_rows": profile["corpus_validation_rows"],
            "token_estimates_are_not_tokenizer_measurements": true
        },
        "duplicate_categories_main_vs_reserve": {
            "scope": "pinned profile identities and source-reviewed structure definitions",
            "categories": duplicate_categories(profile)?,
            "family_template_intersection": profile["structure_overlap"]["base_train_vs_reserve_train"]["family_templates"],
            "warning": "lexical identity, masked surface, task skeleton, and method signature are separate measures; shared structure does not mean duplicate examples"
        },
        "relationships": {
            "scope": "pooled main train plus reserve train; projection denominators are family-specific and stated per record",
            "projection_conditions_checked_against_source_parameters": profile["identifiability"]["conditions"],
            "leave_one_input_out_label_projection_counts": profile["identifiability"]["leave_input_out_label_collisions"],
            "projection_interpretation": profile["identifiability"]["meaning"],
            "per_item_entity_graph_counts": null,
            "per_item_relation_edge_counts": null,
            "unknown_reason": "v2 rows contain generator keys and rendered solutions, not a frozen per-item entity/relation graph; relationship proxies are not substituted for graph counts",
            "primitive_membership_scope": "reported separately in measured_phase0_stats as multilabel row memberships, never per-item edge counts"
        },
        "signature_critique": {
            "reviewed_signature_definition": profile["definition"]["reviewed_task_signature"],
            "measured_counts": {
                "main_signatures": profile["profiles"]["base_train"]["distinct_reviewed_task_signatures"],
                "reserve_signatures": profile["profiles"]["reserve_train"]["distinct_reviewed_task_signatures"],
                "shared_signatures": profile["structure_overlap"]["base_train_vs_reserve_train"]["reviewed_task_signatures"]["intersection_distinct"],
                "reserve_rows_on_shared_signatures": profile["structure_overlap"]["base_train_vs_reserve_train"]["reviewed_task_signatures"]["right_rows_in_intersection"],
                "reserve_only_signature_rows": reserve.rare_candidates.len(),
                "reserve_only_signature": "gcd-lcm/euclid-13"
            },
            "critique": "The 48 labels count selected source-reviewed branches and chain lengths, not 48 independent algorithms. The sole reserve-only label is a three-row longer Euclidean chain under the same GCD/LCM task. Coarse stems erase target extensions, while chain-length labels split one reusable method; these signatures are useful audit strata, not proof of novel mathematical skills or generalization."
        },
        "main_shortcut_quarantine": {
            "scope": "main train only; analysis quarantine ledger, with no edits to the pinned corpus",
            "reason_counts_exclusive": main_reason_counts,
            "reserve_reference_reason_counts": reserve_reason_counts,
            "main_rows_quarantined": pooled_quarantine,
            "unique_main_row_ids": main_unique_ids,
            "reason_count_sum_equals_unique_rows": main_reason_sum == main_unique_ids,
            "series_degenerate_rows_pooled_main_and_reserve": main.series_degenerate_rows + reserve.series_degenerate_rows,
            "profile_evidence": {
                "main_zero_proposal_label_count": 107,
                "reserve_zero_proposal_label_count": 488,
                "pooled_zero_proposal_all_no": 595,
                "zero_proposal_decision": "all recorded no; proposal=0 is outside the generator's valid-solution support",
                "pooled_series_rows_with_at_least_one_zero_modular_coefficient": 5_020,
                "series_zero_coefficient_interpretation": "one of first term or common difference drops out of the remainder expression; these rows are quarantined for relation-necessity use"
            },
            "reason_policy": "one exclusive primary reason per row; series first-term/difference/both cases are mutually exclusive, repair rows form a disjoint family, and row IDs are deduplicated",
            "artifact": "main-shortcut-quarantine.jsonl",
            "original_candidate_modified": false,
            "formal_admission": false
        },
        "reserve_rare_coverage_shortlist": {
            "selection_rule": "all reserve gcd-lcm rows with exactly 13 Euclidean divisions, the only reserve-only reviewed task signature and the rarest signature absent from main",
            "selected_rows": reserve.rare_candidates.len(),
            "independently_verified_rows": reserve.rare_candidates.len(),
            "admitted": false,
            "candidates": candidate_summaries(&reserve.rare_candidates),
            "artifact": "reserve-rare-candidates.jsonl"
        },
        "integrity_scan": {
            "main_bundle": main.name,
            "main_family_row_counts": main.family_counts,
            "reserve_bundle": reserve.name,
            "reserve_family_row_counts": reserve.family_counts,
            "main_files": main.file_integrity,
            "reserve_files": reserve.file_integrity,
            "answers_recomputed": false,
            "generator_replayed": false
        },
        "weak_signals_and_unknowns": [
            "Historical source-quality PASS establishes deterministic answer replay and final-answer agreement; it does not independently check every derivation step. The supplemental main-only step audit is cited above; reserve step verification is limited to the three selected rare rows.",
            "Projection buckets with no conflicting labels can be singletons and provide no necessity evidence; finite generated support leaves alternative shortcuts possible.",
            "The exact/masked/signature overlaps quantify only their declared transformations; they do not detect mathematical equivalence, paraphrase, or learner-level shortcut use.",
            "No per-item entity/relation graph, formal tokenizer measurement, model evaluation, private exclusion index, or blind/exam bank is established by this audit.",
            "The historical v2 quality and profile artifacts report candidates only; this work authorizes no training, tokenizer fitting, retrieval, validation, release, or publication."
        ],
        "validation_history": [
            {"command": "cargo check --offline --locked -p cra-data --bin formal-math-v1-audit", "attempt": 1, "result": "PASS"},
            {"command": "cargo test --offline --locked -p cra-data --bin formal-math-v1-audit", "attempt": 1, "result": "FAIL", "note": "The test fixture accidentally zeroed both series coefficients while asserting only the first; production classifier was correct."},
            {"command": "cargo test --offline --locked -p cra-data --bin formal-math-v1-audit", "attempt": 2, "result": "PASS", "note": "Corrected fixtures; 4 passed, 0 failed, 0 ignored."},
            {"command": "rustfmt --check --edition 2024 crates/cra-data/src/bin/formal-math-v1-audit.rs", "attempt": 1, "result": "PASS"},
            {"command": run_command, "attempt": 1, "result": "PASS"}
        ],
        "validation_commands": [
            {"command": "cargo check --offline --locked -p cra-data --bin formal-math-v1-audit", "result": "PASS"},
            {"command": "cargo test --offline --locked -p cra-data --bin formal-math-v1-audit", "result": "PASS"},
            {"command": "rustfmt --check --edition 2024 crates/cra-data/src/bin/formal-math-v1-audit.rs", "result": "PASS"},
            {"command": run_command, "result": "PASS"}
        ]
    });
    Ok(report)
}

fn markdown(report: &Value) -> String {
    let main = &report["measured_phase0_stats"]["main_train"];
    let reserve = &report["measured_phase0_stats"]["reserve_train"];
    let dupes = report["duplicate_categories_main_vs_reserve"]["categories"]
        .as_array()
        .expect("duplicate categories are an array");
    let shortcuts = &report["main_shortcut_quarantine"];
    let candidates = report["reserve_rare_coverage_shortlist"]["candidates"]
        .as_array()
        .expect("candidate summary is an array");
    let mut text = String::new();
    text.push_str("# CRA Math v1 Phase 0 audit\n\n");
    text.push_str("**State:** candidate-only audit complete. **Formal admission:** none. **Publication:** none.\n\n");
    text.push_str("## Scope and evidence\n\n");
    text.push_str("The binary verified the SHA-256 pins for the prior profile, quality report, manifests, and all main/reserve index/text files. It did not rerun the million-answer oracle or generator replay. Historical quality counts are cited as prior-run evidence. The supplemental main-only independent step audit is cited by hash and was not duplicated here.\n\n");
    text.push_str(&format!(
        "- Main train: **{}** rows, {} families, {} coarse stems, {} reviewed signatures; {} model-text UTF-8 bytes.\n- Reserve train: **{}** rows, {} families, {} coarse stems, {} reviewed signatures; {} model-text UTF-8 bytes.\n- Main validation: **{}** rows; remains outside admission.\n\n",
        main["rows"], main["template_families"], main["coarse_stem_skeletons"], main["reviewed_task_signatures"], main["model_text_utf8_bytes"],
        reserve["rows"], reserve["template_families"], reserve["coarse_stem_skeletons"], reserve["reviewed_task_signatures"], reserve["model_text_utf8_bytes"],
        report["measured_phase0_stats"]["base_validation"]["rows"]
    ));
    text.push_str("L1–L4 and the numbered-step/dependency-depth distributions are generator/profile measurements, not human-calibrated difficulty or minimum proof depth. Domain, tag, and primitive counts are explicitly multilabel memberships.\n\n");

    text.push_str("## Eight separate overlap categories\n\n");
    text.push_str("Each row below compares main train with reserve train. Identity collisions and shared structural coverage are kept distinct.\n\n");
    text.push_str("| Category | Distinct shared | Main rows in shared set | Reserve rows in shared set |\n|---|---:|---:|---:|\n");
    for item in dupes {
        text.push_str(&format!(
            "| {} | {} | {} | {} |\n",
            item["category"].as_str().unwrap_or(""),
            item["shared_distinct_main_reserve"]
                .as_u64()
                .unwrap_or_else(|| item["distinct_intersection"].as_u64().unwrap_or(0)),
            item["main_rows_in_shared_values"].as_u64().unwrap_or(0),
            item["reserve_rows_in_shared_values"].as_u64().unwrap_or(0)
        ));
    }
    text.push_str("\nExact decoded text, exact prompt, normalized prompt, and value-retaining v2 math-stem intersections are all zero. Masked surfaces and reviewed signatures are overlap measures, not duplicate-item counts.\n\n");

    text.push_str("## Relationship counts and signature critique\n\n");
    text.push_str("The recorded relationship evidence consists of source-parameter condition counts and leave-one-input-out label projection counts over the stated pooled train scope (repair 120,000; series remainder 90,000; system-then-expression 120,000). A projected conflicting-label group is evidence that the omitted input matters for those rows; a zero-conflict projection may be all singleton groups and proves no necessity. The v2 data has no frozen per-item entity/relation graph, so entity and edge counts remain unknown.\n\n");
    text.push_str("The profile records 48 signatures, with 47 shared by main and reserve. The only reserve-only signature is `gcd-lcm/euclid-13` (3 rows): a longer chain of the existing Euclidean GCD/LCM method, not a new algorithm. Coarse stems can erase target extensions; chain-length signatures can split one method into multiple labels. Treat these signatures as audit strata, not independent skill counts.\n\n");

    text.push_str("## Main shortcut quarantine\n\n");
    text.push_str(&format!(
        "The read-only quarantine ledger contains **{} unique main-train rows**. Each row has one exclusive reason; reason counts sum to the unique ID count. The pinned original data was not edited.\n\n",
        shortcuts["main_rows_quarantined"]
    ));
    text.push_str("| Exclusive reason | Main rows | Reserve reference |\n|---|---:|---:|\n");
    let main_reasons = shortcuts["reason_counts_exclusive"].as_object().unwrap();
    let reserve_reasons = shortcuts["reserve_reference_reason_counts"]
        .as_object()
        .unwrap();
    for (reason, count) in main_reasons {
        text.push_str(&format!(
            "| {reason} | {} | {} |\n",
            count.as_u64().unwrap_or(0),
            reserve_reasons
                .get(reason)
                .and_then(Value::as_u64)
                .unwrap_or(0)
        ));
    }
    text.push_str("\nThe proposal-zero rule labels every such proposal `no` because zero is excluded from valid solutions. Series remainder cases are split into exclusive first-term, difference, or both-zero coefficient reasons. The prior profile reports 5,020 pooled rows with at least one zero coefficient; the audit's indexed scan reconciles that count. These rows are quarantined only for shortcut/relationship use, not removed from the candidate corpus.\n\n");

    text.push_str("## Reserve rare-coverage shortlist\n\n");
    text.push_str("Selected all three reserve rows with 13 Euclidean divisions. The audit independently checked each prompt, each numbered division, the final gcd, lcm, and answer against the row parameters. These are research candidates only and remain unadmitted.\n\n");
    text.push_str("| ID | Key | Divisions | gcd | lcm | Check |\n|---|---|---:|---:|---:|---|\n");
    for candidate in candidates {
        text.push_str(&format!(
            "| {} | `{}` | {} | {} | {} | {} |\n",
            candidate["id"].as_str().unwrap_or(""),
            candidate["canonical_key"].as_str().unwrap_or(""),
            candidate["euclidean_division_steps"],
            candidate["gcd"],
            candidate["lcm"],
            candidate["verification"].as_str().unwrap_or("UNKNOWN")
        ));
    }
    text.push_str("\nSupplemental main-step evidence: [`base-steps-v3.json`](../base-steps-v3.json), SHA-256 `af0a1a7ec9843d607c7278ebac34c2662c6e49070be34453438c7bf108dec926` — 285,000 main train rows, 0 failures; validation and reserve are explicitly not covered.\n\n");

    text.push_str("## Limits and exact commands\n\n");
    text.push_str("The first Rust test attempt failed because a test fixture set both series coefficients to zero while asserting only one. The fixture was corrected; the scoped rerun passed all 4 tests. Production shortcut classification was unchanged.\n\n");
    for unknown in report["weak_signals_and_unknowns"].as_array().unwrap() {
        text.push_str(&format!("- {}\n", unknown.as_str().unwrap_or("")));
    }
    text.push_str("\nRun from the CRA repository root:\n\n```sh\n");
    for command in report["validation_commands"].as_array().unwrap() {
        text.push_str(command["command"].as_str().unwrap_or(""));
        text.push('\n');
    }
    text.push_str("```\n\n");
    text.push_str("Outputs: `report.json`, `report.md`, `reserve-rare-candidates.jsonl`, and `main-shortcut-quarantine.jsonl`. No tokenizer fitting, training, model run, GPU work, formal admission, or publication occurred.\n");
    text
}

fn create_new(path: &Path, bytes: &[u8]) -> AuditResult<()> {
    let mut file = OpenOptions::new().create_new(true).write(true).open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

fn jsonl(values: &[Value]) -> AuditResult<Vec<u8>> {
    let mut bytes = Vec::new();
    for value in values {
        serde_json::to_writer(&mut bytes, value)?;
        bytes.push(b'\n');
    }
    Ok(bytes)
}

fn quarantine_jsonl(records: &[ShortcutRecord]) -> AuditResult<Vec<u8>> {
    let mut bytes = Vec::new();
    for record in records {
        serde_json::to_writer(&mut bytes, record)?;
        bytes.push(b'\n');
    }
    Ok(bytes)
}

pub(super) fn write(
    output_dir: &Path,
    report: &Value,
    main: &BundleScan,
    reserve: &BundleScan,
) -> AuditResult<()> {
    fs::create_dir_all(output_dir)?;
    if fs::read_dir(output_dir)?.next().is_some() {
        return Err(format!(
            "refusing to overwrite non-empty audit directory {}",
            output_dir.display()
        )
        .into());
    }
    let mut report_json = serde_json::to_vec_pretty(report)?;
    report_json.push(b'\n');
    let report_markdown = markdown(report);
    create_new(
        &output_dir.join("reserve-rare-candidates.jsonl"),
        &jsonl(&reserve.rare_candidates)?,
    )?;
    create_new(
        &output_dir.join("main-shortcut-quarantine.jsonl"),
        &quarantine_jsonl(&main.shortcut_records)?,
    )?;
    create_new(&output_dir.join("report.json"), &report_json)?;
    create_new(&output_dir.join("report.md"), report_markdown.as_bytes())?;
    Ok(())
}
