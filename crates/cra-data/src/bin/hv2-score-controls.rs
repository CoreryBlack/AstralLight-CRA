#![forbid(unsafe_code)]

use serde_json::{Value, json};
use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::process::Command;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn run(scorer: &str, refs: &str, predictions: &Path) -> Result<Value> {
    let output = Command::new(scorer)
        .args([refs])
        .arg(predictions)
        .output()?;
    if !output.status.success() {
        return Err(format!("scorer failed: {}", String::from_utf8_lossy(&output.stderr)).into());
    }
    Ok(serde_json::from_slice(&output.stdout)?)
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [scorer, refs, scratch, report] = args.as_slice() else {
        return Err("usage: hv2-score-controls SCORER REFERENCES SCRATCH REPORT.json".into());
    };
    let paths = [
        Path::new(scratch).join("golden.jsonl"),
        Path::new(scratch).join("mixed.jsonl"),
    ];
    let mut golden = BufWriter::new(File::create_new(&paths[0])?);
    let mut mixed = BufWriter::new(File::create_new(&paths[1])?);
    let mut n = 0;
    let mut alternatives = 0;
    let mut equivalent_expressions = 0;
    for line in BufReader::new(File::open(refs)?).lines() {
        let row: Value = serde_json::from_str(&line?)?;
        let mut answer = String::new();
        for (label, value) in row["steps"].as_object().ok_or("steps object required")? {
            writeln!(
                &mut answer,
                "Step {}: {}",
                label,
                value.as_str().ok_or("step value")?
            )?;
        }
        let expected = row["answer"].as_str().ok_or("reference value")?;
        let full = format!("{answer}Answer: {expected}\n");
        writeln!(golden, "{}", json!({"id": row["id"], "output": full}))?;
        let prediction = match n {
            0 => Some(json!({"id": row["id"], "output": full, "truncated": true})),
            1 => Some(json!({"id": row["id"], "output": "Answer: 1/0\n"})),
            2 => None,
            3 => Some(json!({"id": row["id"], "output": "no marked final line"})),
            4 => {
                let wrong = match row["answer_kind"].as_str().ok_or("answer kind")? {
                    "scalar" | "formal_expression" => "1234567890123",
                    "pair" => "(1234567890123, 0)",
                    "set" => "{1234567890123}",
                    "matrix" => "[[1234567890123]]",
                    _ => return Err("unsupported wrong-answer control kind".into()),
                };
                Some(json!({"id": row["id"], "output": format!("Answer: {wrong}\n")}))
            }
            _ => {
                if let Some(alternative) = row["accepted_answers"].get(0).and_then(Value::as_str) {
                    alternatives += 1;
                    writeln!(&mut answer, "Answer: {alternative}")?;
                } else if row["answer_kind"] == "scalar" && n % 17 == 0 {
                    equivalent_expressions += 1;
                    writeln!(&mut answer, "Answer: ({expected}) / 1")?;
                } else {
                    answer = full;
                }
                Some(json!({"id": row["id"], "output": answer}))
            }
        };
        if let Some(prediction) = prediction {
            writeln!(mixed, "{prediction}")?;
        }
        n += 1;
    }
    golden.flush()?;
    mixed.flush()?;
    if n < 5 {
        return Err("controls require at least five references".into());
    }
    let correct = run(scorer, refs, &paths[0])?;
    let corrupt = run(scorer, refs, &paths[1])?;
    let steps = correct["steps"]["by_label"]
        .as_object()
        .ok_or("missing step report")?;
    let pairs = &correct["counterfactual_pairs"];
    let pass = correct["correct"] == n
        && correct["exact_matches"] == n
        && corrupt["correct"] == n - 5
        && corrupt["outcomes"]["incorrect"] == 1
        && corrupt["outcomes"]["truncated"] == 1
        && corrupt["outcomes"]["missing"] == 1
        && corrupt["outcomes"]["missing_answer"] == 1
        && !steps.is_empty()
        && steps.values().all(|step| step["correct"] == step["total"])
        && pairs["invalid_clusters"] == 0
        && pairs["invalid_pairs"] == 0
        && correct["teacher_forced_loss"]["status"] == "NOT_RUN";
    let evidence = json!({"status": if pass {"PASS"} else {"FAIL"}, "rows": n,
        "golden_control": correct, "mixed_control": corrupt, "synthetic_only": true,
        "alternative_answers_in_mixed": alternatives, "equivalent_expressions_in_mixed": equivalent_expressions});
    serde_json::to_writer_pretty(File::create_new(report)?, &evidence)?;
    if !pass {
        return Err("scorer controls did not satisfy expected outcomes".into());
    }
    Ok(())
}
