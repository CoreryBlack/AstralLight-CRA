use std::error::Error;

use cra_models::{Arm, Config, Decoder, Input};
use serde_json::json;

fn main() -> Result<(), Box<dyn Error>> {
    let base = Config::CANDIDATE_45M;
    let tolerance = 0.02_f64;
    let sample = [1, 2, 3, 4].map(|token| Some(Input { token, segment: 1 }));
    let mut counts = Vec::new();
    let mut rows = Vec::new();
    for arm in Arm::ALL {
        // Keep CRA's attention width and recurrence intact. Account for the
        // attention parameters using real, productive FFN parameters only.
        let config = if arm == Arm::Cra {
            Config { ffn: 1344, ..base }
        } else {
            base
        };
        let model = Decoder::new(config, arm, 42)?;
        let count = model.parameter_count();
        let logits = model.forward(&[&sample])?;
        let [sequence] = logits.as_slice() else {
            return Err(format!("{arm:?} returned the wrong batch size").into());
        };
        if sequence.len() != sample.len()
            || !sequence
                .iter()
                .all(|row| row.len() == config.vocab && row.iter().all(|value| value.is_finite()))
        {
            return Err(format!("{arm:?} returned malformed or nonfinite logits").into());
        }
        rows.push(
            json!({"arm": arm, "config": config, "parameter_count": count,
            "block_executions": model.stages().len(),
            "forward_smoke": {"logits_shape": [1, sample.len(), config.vocab], "finite": true},
            "tensors": model.tensor_inventory(), "stages": model.stages()}),
        );
        counts.push(count);
    }
    let min = *counts.iter().min().expect("three arms");
    let max = *counts.iter().max().expect("three arms");
    let span = (max - min) as f64 / min as f64;
    if span > tolerance {
        return Err(format!("parameter span {span:.6} exceeds tolerance {tolerance}").into());
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "status": "cpu_parameter_control_candidate_only", "seed": 42,
            "requested_vocabulary_size_not_frozen": base.vocab,
            "relative_parameter_span": span, "relative_parameter_tolerance": tolerance,
            "matching_axis": "unique trainable scalar parameters only",
            "limitations": ["CRA FFN width differs, so use this alongside the unchanged-backbone attention-only contrast", "No match or claim on training or inference FLOPs", "Not a formal training authorization"],
            "models": rows
        }))?
    );
    Ok(())
}
