#![forbid(unsafe_code)]

#[path = "scaling-stream/schedule.rs"]
mod schedule;

use std::error::Error;
use std::fs;
use std::path::Path;

use schedule::{Plan, Source};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const CHECKPOINTS: [u64; 6] = [
    32_000_000,
    64_000_000,
    128_000_000,
    268_435_456,
    500_000_000,
    1_000_000_000,
];
const SEEDS: [u64; 3] = [42, 43, 44];
const CORPUS: &str = "experiments/manifests/corpus_manifest.json";
const TOKENIZER: &str = "experiments/manifests/tokenizer_manifest.json";

fn main() -> Result<(), Box<dyn Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let report = match args.as_slice() {
        [command] if command == "--synthetic" => synthetic()?,
        [command, root] if command == "--readiness" => readiness(Path::new(root))?,
        _ => return Err("usage: scaling-stream --readiness <project-root> | --synthetic".into()),
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn readiness(root: &Path) -> Result<Value, Box<dyn Error>> {
    let corpus = fs::read(root.join(CORPUS))?;
    let tokenizer = fs::read(root.join(TOKENIZER))?;
    let cm: Value = serde_json::from_slice(&corpus)?;
    let tm: Value = serde_json::from_slice(&tokenizer)?;
    if cm["experiment"] != "CRA-EXP-001" || tm["experiment"] != "CRA-EXP-001" {
        return Err("unexpected scaling authority".into());
    }
    let shards = cm["formal_training_shards"]
        .as_array()
        .ok_or("missing formal shard array")?;
    let checkpoints = CHECKPOINTS.map(|target| {
        json!({
            "requested": target,
            "state": "blocked_not_materialized",
            "measured_unique_corpus_tokens": null,
            "planned_realized_source_mix": null,
            "run_consumed_target_tokens": null,
            "run_consumed_input_tokens": null,
            "complete_retraversals": null,
            "prefix_sha256": null,
        })
    });
    Ok(json!({
        "schema_version": 1,
        "experiment": "CRA-EXP-001",
        "mode": "read_only_readiness_no_production_stream",
        "arms": ["T0", "L0", "C0"], "seed_candidates": SEEDS,
        "checkpoint_unit_proposed": "loss-bearing non-padding causal target edges",
        "base_formal_budget_changed": false,
        "corpus_manifest_sha256": format!("{:x}", Sha256::digest(&corpus)),
        "tokenizer_manifest_sha256": format!("{:x}", Sha256::digest(&tokenizer)),
        "formal_registered_training_shards": shards.len(),
        "formal_manifest_training_ready": cm["formal_training_ready"],
        "tokenizer_release_present": !cm["formal_tokenizer_release"].is_null(),
        "selected_tokenizer_present": !tm["selected_tokenizer"].is_null(),
        "training_started_by_this_tool": false, "tokenizer_fitted_by_this_tool": false,
        "production_stream_materializer_implemented": false,
        "checkpoints": checkpoints,
    }))
}

fn synthetic() -> Result<Value, Box<dyn Error>> {
    let sources = [
        Source::new("synthetic-a", 2, 1, [0xa1; 32], vec![5, 7, 2]),
        Source::new("synthetic-b", 1, 1, [0xb1; 32], vec![3, 8, 4]),
    ];
    let reports = SEEDS
        .map(|seed| Plan::new(&sources, seed).and_then(|mut p| p.checkpoints(&[4, 9, 15, 23, 40])));
    let reports = reports.into_iter().collect::<Result<Vec<_>, _>>()?;
    Ok(json!({
        "schema_version": 1,
        "scope": "synthetic_scheduler_only_not_a_run_or_tokenizer_measurement",
        "sources": [{"id": "synthetic-a", "encoded_lengths": [5,7,2], "weight": 2}, {"id": "synthetic-b", "encoded_lengths": [3,8,4], "weight": 1}],
        "seeds": SEEDS,
        "reports": reports,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_checkpoint_targets_do_not_require_token_payload_allocation() {
        let sources = [
            Source::new(
                "aggregate-only-a",
                2,
                1,
                [1; 32],
                vec![268_435_457, 100_000_001],
            ),
            Source::new("aggregate-only-b", 1, 1, [2; 32], vec![400_000_001]),
        ];
        let reports = Plan::new(&sources, 44)
            .unwrap()
            .checkpoints(&CHECKPOINTS)
            .unwrap();
        for (index, target) in CHECKPOINTS.into_iter().enumerate() {
            let direct = Plan::new(&sources, 44)
                .unwrap()
                .checkpoints(&[target])
                .unwrap();
            assert_eq!(reports[index], direct[0]);
            let row = serde_json::to_value(&reports[index]).unwrap();
            assert_eq!(row["requested_targets"], target);
            assert_eq!(row["covered_targets"], target.min(768_435_456));
            assert_eq!(row["shortfall_targets"], target.saturating_sub(768_435_456));
        }
    }
}
