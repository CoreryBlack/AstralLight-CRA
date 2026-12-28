#![forbid(unsafe_code)]

#[path = "formal-math-v1-exam/artifact.rs"]
mod artifact;
#[path = "formal-math-v1-exam/candidates.rs"]
mod candidates;
#[path = "formal-math-v1-exam/exact.rs"]
mod exact;
#[path = "formal-math-v1-exam/graph.rs"]
mod graph;

use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

fn main() -> Result<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let result = match args.as_slice() {
        [mode, output] if mode == "--build" => {
            let bundle = artifact::Bundle::build()?;
            bundle.publish(Path::new(output))?;
            bundle.verify(Path::new(output))?;
            bundle.summary()
        }
        [mode, output] if mode == "--verify" => {
            let bundle = artifact::Bundle::build()?;
            bundle.verify(Path::new(output))?;
            bundle.summary()
        }
        [mode, output, cohort, predictions] if mode == "--score" => {
            let bundle = artifact::Bundle::build()?;
            bundle.verify(Path::new(output))?;
            let cohort = cohort.to_str().ok_or("invalid cohort")?;
            artifact::score(&bundle, cohort, Path::new(predictions))
        }
        _ => Err("usage: formal-math-v1-exam --build OUTPUT_DIR | --verify OUTPUT_DIR | --score OUTPUT_DIR development|research-v1 PREDICTIONS.jsonl".into()),
    }?;
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn controlled_candidates_are_matched_scored_and_prompt_free_in_exclusions() {
        let bundle = artifact::Bundle::build().unwrap();
        assert_eq!(bundle.candidates.len(), 32);
        assert_eq!(bundle.group_rows.len(), 16);
        assert_eq!(bundle.exclusion_rows.len(), 32);
        assert_eq!(bundle.public_prompt_count, 512);
        assert_eq!(bundle.public_exact_prompt_hits, 0);

        let mut topology_hashes = std::collections::HashSet::new();
        for group in &bundle.group_rows {
            let ids = group["item_ids"].as_array().unwrap();
            assert_eq!(ids.len(), 2);
            let pair = ids
                .iter()
                .map(|id| {
                    let id = id.as_str().unwrap();
                    bundle
                        .candidates
                        .iter()
                        .find(|candidate| candidate.id == id)
                        .unwrap()
                })
                .collect::<Vec<_>>();
            let [first, second] = pair.as_slice() else {
                panic!("group pair must have two items");
            };
            assert_eq!(first.split, second.split);
            assert_eq!(first.e_code, second.e_code);
            assert_eq!(first.group_id, second.group_id);
            assert_eq!(first.answer, second.answer);
            assert_eq!(first.graph_metrics, second.graph_metrics);
            assert_ne!(first.canonical_graph_sha256, second.canonical_graph_sha256);
            assert_eq!(first.query_signature, second.query_signature);
            assert_eq!(first.query_signature_sha256, second.query_signature_sha256);
            for candidate in pair {
                assert!(topology_hashes.insert(candidate.canonical_graph_sha256.as_str()));
                assert_eq!(
                    exact::solve_enumeration(&candidate.graph, candidate.e_code).unwrap(),
                    exact::solve_dynamic_programming(&candidate.graph, candidate.e_code).unwrap()
                );
                assert_eq!(
                    candidates::normalized_whitespace_sha256(&candidate.prompt),
                    candidate.normalized_question_sha256
                );
                assert!(candidate.prompt.contains("Use the directed graph"));
                assert!(candidate.prompt.is_ascii());
            }
        }
        assert_eq!(topology_hashes.len(), 32);
        assert!(bundle.exclusion_rows.iter().all(|row| {
            row.get("prompt").is_none()
                && row["iid_claim"] == false
                && row["iid_status"] == "not_sampled"
                && row["canonical_graph"].is_object()
                && row["source_id"].is_string()
                && row["normalized_question_sha256"].is_string()
                && row["query_signature_sha256"].is_string()
        }));
        for candidate in &bundle.candidates {
            let directory = if candidate.split == "research-v1" {
                "research-v1"
            } else {
                "development"
            };
            let prompt_bytes = &bundle.files[&format!("{directory}/prompts.jsonl")];
            let prompt_present = std::str::from_utf8(prompt_bytes)
                .unwrap()
                .lines()
                .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
                .any(|row| row["id"] == candidate.id && row["prompt"] == candidate.prompt);
            assert!(prompt_present);
            let reference_bytes = &bundle.files[&format!("{directory}/references.jsonl")];
            let reference_rows = std::str::from_utf8(reference_bytes).unwrap();
            assert!(!reference_rows.contains(&candidate.prompt));
            let question = candidates::render_question(candidate.e_code, &candidate.graph).unwrap();
            assert!(candidate.prompt.ends_with(&question));
        }

        let correct = bundle
            .candidates
            .iter()
            .filter(|candidate| candidate.split == "development")
            .map(|candidate| {
                format!(
                    "{{\"id\":\"{}\",\"answer\":\"{}\"}}\n",
                    candidate.id, candidate.answer
                )
            })
            .collect::<String>();
        let scored =
            artifact::score_predictions(&bundle, "development", correct.as_bytes()).unwrap();
        assert_eq!(scored["exact"]["correct"], 16);
        assert_eq!(scored["exact"]["total"], 16);
        let wrong = correct.replacen("\"answer\":\"", "\"answer\":\" ", 1);
        let wrong_score =
            artifact::score_predictions(&bundle, "development", wrong.as_bytes()).unwrap();
        assert_eq!(wrong_score["exact"]["correct"], 15);
        assert!(artifact::score_predictions(&bundle, "development", &b"{}\n"[..]).is_err());
    }
}
