#![forbid(unsafe_code)]

use serde_json::{Value, json};
use std::fs::File;
use std::io::{BufWriter, Write};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

struct Match {
    initial: [i64; 4],
    deltas: [i64; 4],
    scales: [i64; 4],
}

fn vector(values: &[i64; 4]) -> String {
    format!(
        "({}, {}, {}, {})",
        values[0], values[1], values[2], values[3]
    )
}

fn state_controls(seed: u64) -> Vec<Value> {
    let mut rows = Vec::new();
    for index in 0..16 {
        let input = Match {
            initial: std::array::from_fn(|i| 31 + i as i64 * 9 + index + (seed % 4) as i64),
            deltas: std::array::from_fn(|i| {
                10 + (i as i64 * 13 + index * 3 + (seed % 9) as i64) % 19
            }),
            scales: std::array::from_fn(|i| 2 + (i as i64 * 3 + index + (seed % 17) as i64) % 7),
        };
        let stages: [i64; 4] =
            std::array::from_fn(|i| (input.initial[i] + input.deltas[i]) * input.scales[i]);
        let cluster = format!("hv2-mech-g2-{seed}-{index:02}");
        for active in 1..=4 {
            for reuse in 1..=3 {
                let sum: i64 = stages[..active].iter().sum();
                let answer = sum + reuse * stages[0];
                let prompt = format!(
                    "Registers A, B, C, D start respectively at {}. At the first update add {} component by component. At the second update multiply by {} component by component. Take the sum of the first {active} updated registers. Then count the updated A value {reuse} additional times in the total. What is the resulting total?",
                    vector(&input.initial),
                    vector(&input.deltas),
                    vector(&input.scales),
                );
                rows.push(json!({
                    "id": format!("{cluster}-{active}-{reuse}"), "split": "research", "group": "G2", "stratum": "matched-state-count-and-reuse", "cluster": cluster,
                    "prompt": prompt, "answer_kind": "scalar", "answer": answer.to_string(),
                    "steps": {"updated_A": stages[0].to_string(), "active_total": sum.to_string()}, "annotations": {},
                    "structure": {"canonical_instance": ["register_liveness", input.initial, input.deltas, input.scales, active, reuse],
                        "width": active, "active_states": active, "declared_states": 4, "independent_update_paths": 4,
                        "dependency_depth": 4, "additional_A_uses": reuse, "unused_states": 4 - active, "prompt_bytes": prompt.len(),
                        "controls": ["declared_states", "per-register updates", "prompt bytes", "scales", "deltas", "initial values"],
                        "confounds": ["use count changes operand multiplicity", "active states trade off with inactive distractor states"]},
                }));
            }
        }
    }
    rows
}

fn writeback_controls(seed: u64) -> Vec<Value> {
    let mut rows = Vec::new();
    for index in 0..24 {
        let start = 53 + index + (seed % 7) as i64;
        let first = 11 + index % 14;
        let correction = 16 + (index * 7 + (seed % 9) as i64) % 17;
        let multiply = 2 + index % 7;
        let advance = 13 + index % 12;
        let archive = 20 + (index * 5) % 31;
        let cluster = format!("hv2-mech-g5-{seed}-{index:02}");
        for (variant, corrected, archive_count) in [
            ("base", correction, archive),
            ("sensitivity", correction + 1, archive),
            ("invariance", correction, archive + 1),
        ] {
            let earlier = start + first;
            let current = start - corrected;
            let projected = current * multiply;
            let final_state = projected + advance;
            let answer = final_state + current - earlier;
            let prompt = format!(
                "An audit ledger begins with balance {start}. Post a credit of {first} and store that original balance as read R. Later correct the credit to a debit of {corrected}; replace that entry in the live ledger but do not change the stored R. Store the corrected live balance as C. Multiply the live balance by {multiply}, then add {advance}. The archive contains {archive_count} stamps that are not used by the ledger. Report the final live balance plus C minus R."
            );
            rows.push(json!({
                "id": format!("{cluster}-{variant}"), "split": "research", "group": "G5", "stratum": "revision-with-snapshot", "cluster": cluster, "variant": variant,
                "prompt": prompt, "answer_kind": "scalar", "answer": answer.to_string(),
                "steps": {"prior_snapshot": earlier.to_string(), "corrected_snapshot": current.to_string(), "final_balance": final_state.to_string()},
                "annotations": {}, "structure": {"canonical_instance": ["ledger_revision", start, first, corrected, multiply, advance],
                "width": 3, "dependency_depth": 4, "snapshots_reused": 2, "irrelevant_archive_count": archive_count, "prompt_bytes": prompt.len()},
            }));
        }
    }
    rows
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [seed, out] = args.as_slice() else {
        return Err("usage: hv2-mechanism-controls SEED NEW-OUTPUT.jsonl".into());
    };
    let seed = seed.parse()?;
    let mut file = BufWriter::new(File::create_new(out)?);
    for row in state_controls(seed)
        .into_iter()
        .chain(writeback_controls(seed))
    {
        serde_json::to_writer(&mut file, &row)?;
        file.write_all(b"\n")?;
    }
    file.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn exact_matched_factorial_and_distinct_instances() {
        let rows = state_controls(2026120407);
        assert_eq!(rows.len(), 192);
        for cluster in rows.chunks_exact(12) {
            assert!(
                cluster
                    .iter()
                    .all(|r| r["structure"]["prompt_bytes"]
                        == cluster[0]["structure"]["prompt_bytes"])
            );
            assert_eq!(
                cluster
                    .iter()
                    .map(|r| r["structure"]["canonical_instance"].to_string())
                    .collect::<BTreeSet<_>>()
                    .len(),
                12
            );
        }
    }

    #[test]
    fn correction_changes_live_answer_but_archive_does_not() {
        for cluster in writeback_controls(2026120407).chunks_exact(3) {
            assert_ne!(cluster[0]["answer"], cluster[1]["answer"]);
            assert_eq!(cluster[0]["answer"], cluster[2]["answer"]);
            assert_eq!(
                cluster[0]["structure"]["prompt_bytes"],
                cluster[2]["structure"]["prompt_bytes"]
            );
        }
    }
}
