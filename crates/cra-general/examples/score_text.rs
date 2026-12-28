//! Score caller-supplied next-byte windows on an immutable checkpoint.
//! One JSON request per input line, one summary per line. The final input
//! byte of each window is a target only. No training corpus is opened.
//!
//! cargo run --release -p cra-general --example score_text -- CHECKPOINT.json
//! {"id":"abc","tail":1,"rows":[{"window":[97,98,99],"remote":[100]}]}
//! The optional remote bytes replace a prefix of the same length. At least
//! one preceding original byte per scored target must remain untouched.

use cra_general::multimodal::{Batch, Decoder};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    io::{self, BufRead},
};

type Any<T> = Result<T, Box<dyn std::error::Error>>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Window {
    window: Vec<u8>,
    #[serde(default)]
    remote: Vec<u8>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    id: String,
    tail: usize,
    rows: Vec<Window>,
}

#[derive(Default)]
struct Metrics {
    n: usize,
    correct: usize,
    sum_bits: f64,
    predictions: Sha256,
}

impl Metrics {
    fn add(&mut self, scores: &[f64], target: u8) -> Any<()> {
        if scores.len() != 256 || !scores.iter().all(|x| x.is_finite()) {
            return Err("invalid logits".into());
        }
        let best = (0..256)
            .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
            .unwrap();
        let top = scores[best];
        let normalization = scores.iter().map(|s| (s - top).exp()).sum::<f64>().ln();
        self.sum_bits += (top - scores[target as usize] + normalization) / std::f64::consts::LN_2;
        if !self.sum_bits.is_finite() {
            return Err("invalid loss".into());
        }
        self.n += 1;
        self.correct += usize::from(best == target as usize);
        self.predictions.update([best as u8]);
        Ok(())
    }

    fn summary(self) -> serde_json::Value {
        json!({
            "n":self.n, "correct":self.correct, "sum_bits":self.sum_bits,
            "prediction_sha256":format!("{:x}",self.predictions.finalize())
        })
    }
}

fn evaluate(model: &Decoder, task: Request) -> Any<serde_json::Value> {
    let first = task.rows.first().ok_or("empty input")?;
    let span = first.window.len().checked_sub(1).ok_or("empty window")?;
    let counter = !first.remote.is_empty();
    if task.id.is_empty()
        || task.tail == 0
        || task.tail > span
        || span > model.config().context
        || task.rows.iter().any(|r| {
            r.window.len() != span + 1
                || r.remote.is_empty() != first.remote.is_empty()
                || r.remote.len() > span - task.tail
        })
    {
        return Err("expected equally long windows with an unchanged suffix in context".into());
    }
    let mut full = Metrics::default();
    let mut tail = Metrics::default();
    let mut changed = Metrics::default();
    let mut target_digest = Sha256::new();
    // Limit activations for the dense control. Both passes select all
    // positions, including when scoring only the final, unchanged suffix.
    for rows in task.rows.chunks((1024 / span).clamp(1, 32)) {
        let mut batch = Batch {
            size: rows.len(),
            text: rows
                .iter()
                .flat_map(|r| r.window[..span].iter().copied())
                .collect(),
            positions: (0..span).collect(),
            patches: None,
        };
        for intervention in [false, true] {
            if intervention {
                if !counter {
                    break;
                }
                for (x, r) in batch.text.chunks_exact_mut(span).zip(rows) {
                    x[..r.remote.len()].copy_from_slice(&r.remote);
                }
            }
            let logits = model.logits(&batch)?;
            if logits.numel() != span * rows.len() * 256 {
                return Err("unexpected number of model outputs".into());
            }
            for (scores, row) in logits.data().chunks_exact(span * 256).zip(rows) {
                if !intervention {
                    target_digest.update(&row.window[1..]);
                }
                for (pos, (v, &y)) in scores.chunks_exact(256).zip(&row.window[1..]).enumerate() {
                    if !intervention {
                        full.add(v, y)?;
                    }
                    if pos >= span - task.tail {
                        if intervention {
                            changed.add(v, y)?;
                        } else {
                            tail.add(v, y)?;
                        }
                    }
                }
            }
        }
    }
    Ok(json!({
        "id": task.id, "span": span, "rows": task.rows.len(),
        "target_sha256":format!("{:x}",target_digest.finalize()),
        "all":full.summary(), "tail":tail.summary(),
        "changed_tail":counter.then(|| changed.summary())
    }))
}

fn main() -> Any<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [checkpoint] = args.as_slice() else {
        return Err("score_text CHECKPOINT.json < REQUESTS.jsonl".into());
    };
    let data = fs::read_to_string(checkpoint)?;
    let model = Decoder::from_json(&data)?;
    let sha = format!("{:x}", Sha256::digest(data.as_bytes()));
    for line in io::stdin().lock().lines() {
        let line = line?;
        let mut result = evaluate(&model, serde_json::from_str(&line)?)?;
        result["checkpoint_sha256"] = json!(sha);
        result["request_sha256"] = json!(format!("{:x}", Sha256::digest(line.as_bytes())));
        println!("{result}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cra_general::multimodal::{Config, Mixer};

    fn decoder(mixer: Mixer) -> Decoder {
        Decoder::new(
            Config {
                width: 8,
                ff: 16,
                layers: 1,
                context: 8,
                patch_width: 2,
                mixer,
            },
            41,
        )
        .unwrap()
    }

    #[test]
    fn compares_only_shared_targets_and_matches_streaming() -> Any<()> {
        for m in [
            Mixer::Filtered {
                groups: 2,
                window: 2,
                slots: 0,
            },
            Mixer::Relative(2),
        ] {
            let model = decoder(m);
            let rows = vec![
                Window {
                    window: b"abcdefgh".to_vec(),
                    remote: b"fg".to_vec(),
                },
                Window {
                    window: b"cbaxyz12".to_vec(),
                    remote: b"a".to_vec(),
                },
            ];
            let mut base = Metrics::default();
            let mut counter = Metrics::default();
            for r in &rows {
                let mut session = model.session();
                for pair in r.window.windows(2) {
                    base.add(&session.byte(pair[0])?, pair[1])?;
                }
                session.reset();
                let mut alt = r.window.clone();
                alt[..r.remote.len()].copy_from_slice(&r.remote);
                for (i, pair) in alt.windows(2).enumerate() {
                    let v = session.byte(pair[0])?;
                    if i >= 4 {
                        counter.add(&v, pair[1])?;
                    }
                }
            }
            let result = evaluate(
                &model,
                Request {
                    id: "test".into(),
                    tail: 3,
                    rows,
                },
            )?;
            assert_eq!(result["tail"]["n"], 6);
            for (label, stats) in [("all", base), ("changed_tail", counter)] {
                let reference = stats.summary();
                let value = &result[label];
                assert_eq!(value["n"], reference["n"]);
                assert_eq!(value["prediction_sha256"], reference["prediction_sha256"]);
                assert!(
                    (value["sum_bits"].as_f64().unwrap() - reference["sum_bits"].as_f64().unwrap())
                        .abs()
                        < 1e-9
                );
            }
        }
        Ok(())
    }

    #[test]
    fn reject_missing_inputs_or_overwritten_suffix() {
        let model = decoder(Mixer::Relative(2));
        let req = |rows| Request {
            id: "x".into(),
            tail: 2,
            rows,
        };
        assert!(evaluate(&model, req(vec![])).is_err());
        for (n, r) in [(0, 0), (1, 0), (2, 0), (3, 1), (10, 0)] {
            assert!(
                evaluate(
                    &model,
                    req(vec![Window {
                        window: vec![0; n],
                        remote: vec![1; r]
                    }])
                )
                .is_err()
            );
        }
        for (n, r) in [(4, 0), (5, 1)] {
            assert!(
                evaluate(
                    &model,
                    req(vec![
                        Window {
                            window: vec![2; 4],
                            remote: vec![1; 1]
                        },
                        Window {
                            window: vec![0; n],
                            remote: vec![1; r]
                        },
                    ])
                )
                .is_err()
            );
        }
    }
}
