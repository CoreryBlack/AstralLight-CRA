use std::error::Error;

use cra_models::{Arm, Config, Decoder, Input};
use serde_json::json;

fn main() -> Result<(), Box<dyn Error>> {
    let cfg = Config::CANDIDATE_45M;
    let sequence = (0..4)
        .map(|token| {
            Some(Input {
                token: token + 1,
                segment: 1,
            })
        })
        .collect::<Vec<_>>();
    let mut models = Vec::new();
    let mut dense_count = 0;
    // One multiply-add counts as two FLOPs. This analytic and deliberately
    // partial ledger leaves non-MAC and retrieval work out of the total.
    let n = cfg.context as u64;
    let d = cfg.width as u64;
    let h = cfg.slot_width as u64;
    let k = d / cfg.heads as u64;
    let a = cfg.relation as u64;
    let m = cfg.slots as u64;
    let r = cfg.rounds as u64;
    let heads = cfg.heads as u64;
    let pairs = (1..=n)
        .map(|prefix| {
            let depth = prefix.min(cfg.shortlist as u64);
            // Two role lists of the same length can overlap by at least 2d-n.
            let min_overlap = (2 * depth).saturating_sub(prefix);
            (depth * depth - min_overlap).min(cfg.pair_cap as u64)
        })
        .sum::<u64>();
    let prefix_sum = n * (n + 1) / 2;
    for arm in Arm::ALL {
        let model = Decoder::new(cfg, arm, 42)?;
        let total = model.parameter_count();
        if arm == Arm::Transformer {
            dense_count = total;
        }
        let logits = model.forward(&[&sequence])?;
        let mut parts = [0u64; 5];
        for stage in model.stages() {
            parts[0] += 4 * n * d * d;
            parts[1] += 3 * n * d * cfg.ffn as u64;
            if stage.attention == "cra_fixed" {
                parts[2] += heads * m * r * 2 * k * prefix_sum;
                parts[3] += heads
                    * (n * (2 * a * k + 2 * h * d)
                        + n * m * (h * h + h)
                        + n * m * r * (k * h + a * (d + h) + h * k + h * (d + h + k)));
                // Some pools are empty; count the mix projection on all rows as an upper bound.
                parts[4] += heads * m * r * (n * (d + h) + pairs * (a + k * (2 * k + a) + k));
            } else {
                parts[2] += heads * 2 * k * prefix_sum;
            }
        }
        models.push(json!({
            "arm":arm, "parameter_count":total, "tensors":model.tensor_inventory(), "stages":model.stages(),
            "embedding_output_alias":"embedding.weight",
            "relative_parameter_difference_vs_T0": (total as f64 / dense_count as f64 - 1.0),
            "forward_smoke": {"tokens":sequence.len(),"logits_per_token":logits[0][0].len(),"finite":logits[0].iter().flatten().all(|v|v.is_finite())},
            "analytic_forward_macs": {"standard_projections":parts[0],"swiglu_projections":parts[1],"position_reads":parts[2],"cra_state_and_endpoint_terms":parts[3],"cra_relation_terms_upper_bound":parts[4],"tied_lm_head":n * d * cfg.vocab as u64},
        }));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "status":"cpu_forward_candidate_only", "config":cfg, "seed":42,
            "retrieval_enabled":false,
            "counts_note":"MAC estimates for a single unpadded segment, not hardware measurements or complete FLOPs. Excludes retrieval, normalization, activation, bias, elementwise work, pooling read reductions, backward and optimizer.",
            "models":models
        }))?
    );
    Ok(())
}
