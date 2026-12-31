//! Paired causal next-token comparison. No examples or learned state from previous runs.
use cra_general::{
    lm::{GeneralCraLm, TokenBatch},
    optim::AdamWConfig,
    rng::SplitMix64,
    train::{MaskedSupervisedEpisode, MaskedSupervisedTarget, TrainConfig, Trainer},
    transformer::{TrainableTransformer, TransformerConfig},
};
use serde_json::json;
use std::time::Instant;
const LR: f64 = 0.003;
const B: usize = 16;

type R<T> = Result<T, Box<dyn std::error::Error>>;
type Row = (Vec<usize>, usize);
// Two registers, noise, delayed register choice, then two symbolic updates.
// Zero denotes identity. Equal nonzero update pairs never occur during training.
fn row(x: usize, y: usize, c: usize, a: usize, b: usize, r: &mut SplitMix64) -> Row {
    let mut noise = || 15 + (r.next_u64() % 15) as usize;
    (
        vec![x, y, noise(), noise(), 8 + c, 10 + a, 10 + b],
        ([x, y][c] + [0, 1, 7, 2, 6][a] + [0, 1, 7, 2, 6][b]) % 8,
    )
}
fn batch(r: &mut SplitMix64, phase: usize) -> Vec<Row> {
    (0..B)
        .map(|_| {
            let mut pick = |n: u64| (r.next_u64() % n) as usize;
            let (x, y, c) = (pick(8), pick(8), pick(2));
            let (a, b) = loop {
                let pair = (pick(5), pick(5));
                if pair.0 == 0 || pair.0 != pair.1 {
                    break pair;
                }
            };
            let (a, b) = match phase {
                0 => (0, 0),
                1 if a != 0 && b != 0 => (a, 0),
                _ => (a, b),
            };
            row(x, y, c, a, b, r)
        })
        .collect()
}
fn evaluation() -> Vec<(&'static str, Row)> {
    let mut r = SplitMix64::new(80000);
    let mut out = vec![];
    for x in 0..8 {
        for y in 0..8 {
            for c in 0..2 {
                for a in 0..5 {
                    for b in 0..5 {
                        let kind = match (a, b) {
                            (0, 0) => "copy",
                            (0, _) | (_, 0) => "single",
                            _ if a == b => "unseen",
                            _ => "mixed",
                        };
                        out.push((kind, row(x, y, c, a, b, &mut r)));
                    }
                }
            }
        }
    }
    out
}
use cra_general::{
    core::evolution::ReadMode,
    lm::working::{EventBatch, WorkingMode},
};
// A fixed dictionary of single-token events. No task syntax or answers.
fn events(rows: &[Row]) -> R<EventBatch> {
    Ok(EventBatch {
        events: TokenBatch::from_i64(vec![30, 1], (0..30).collect(), None)?,
        steps: (0..7)
            .map(|i| rows.iter().map(|(p, _)| p[i] as u32).collect())
            .collect(),
    })
}
enum Model {
    Events(Trainer, WorkingMode),
    Cra(Trainer),
    Attention(TrainableTransformer),
}
impl Model {
    fn new(arm: usize, seed: u64) -> R<(Self, usize)> {
        if matches!(arm, 0 | 3 | 4) {
            let m = GeneralCraLm::fresh(30, 32, 8, seed)?;
            let count = m.weights().iter().map(|(_, t)| t.numel()).sum();
            let t = Trainer::new(
                m,
                TrainConfig {
                    lr: LR,
                    beta1: 0.9,
                    beta2: 0.95,
                    epsilon: 1e-8,
                    weight_decay: 0.,
                    max_grad_norm: 1.,
                },
            )?;
            return Ok((
                match arm {
                    3 => Self::Events(t, WorkingMode::Learned),
                    4 => Self::Events(t, WorkingMode::Adaptive),
                    _ => Self::Cra(t),
                },
                count,
            ));
        }
        let (width, ffn_width) = if arm == 1 { (24, 88) } else { (20, 42) };
        let t = TrainableTransformer::new(
            TransformerConfig {
                vocab_size: 30,
                max_seq_len: 7,
                width,
                heads: 4,
                ffn_width,
                layers: arm,
            },
            seed,
            AdamWConfig::new(0.9, 0.95, 1e-8, 0., 1.)?,
        )?;
        let n = t.parameter_count();
        Ok((Self::Attention(t), n))
    }
    fn train(&mut self, rows: &[Row]) -> R<()> {
        match self {
            Self::Cra(t) => {
                let examples: Vec<_> = rows
                    .iter()
                    .map(|(p, y)| MaskedSupervisedEpisode {
                        token_ids: p.iter().chain([y]).map(|&v| v as i64).collect(),
                        targets: vec![MaskedSupervisedTarget {
                            token_position: 7,
                            allowed_token_ids: (0..30).collect(),
                            target_token_id: *y as i64,
                        }],
                        candidate_memory: None,
                        feedback_seen: None,
                    })
                    .collect();
                t.train_masked_supervised_batch(&examples, LR)?;
            }
            Self::Events(t, mode) => {
                t.train_events(
                    &[],
                    &events(rows)?,
                    &rows.iter().map(|(_, y)| *y as i64).collect::<Vec<_>>(),
                    *mode,
                    LR,
                )?;
            }
            Self::Attention(t) => {
                let (x, y): (Vec<_>, Vec<_>) = rows.iter().cloned().unzip();
                t.train_batch(&x, &[6; B], &y, LR)?;
            }
        }
        Ok(())
    }
    fn predict(&self, p: &[usize]) -> R<usize> {
        let logits = match self {
            Self::Cra(t) => {
                let b =
                    TokenBatch::from_i64(vec![1, 7], p.iter().map(|&v| v as i64).collect(), None)?;
                t.model().forward(&b)?.logits().data()[180..210].to_vec()
            }
            Self::Events(t, mode) => t
                .model()
                .forward_events(&events(&[(p.to_vec(), 0)])?, ReadMode::Full, *mode)?
                .logits()
                .data()
                .to_vec(),
            Self::Attention(t) => t.predict(p, 6)?,
        };
        assert_eq!(logits.len(), 30);
        assert!(logits.iter().all(|v| v.is_finite()));
        Ok((0..30)
            .max_by(|&i, &j| logits[i].total_cmp(&logits[j]))
            .unwrap())
    }
}
fn main() -> R<()> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 4 {
        return Err("paired ARM SEED short|copy|long|staged".into());
    }
    let regime = args[3].as_str();
    let steps = match regime {
        "short" | "copy" => 1024,
        "long" | "staged" => 4096,
        _ => return Err("invalid regime".into()),
    };
    let arm = args[1].parse::<usize>()?;
    assert!(arm <= 4);
    let seed = args[2].parse::<u64>()?;
    let (mut model, count) = Model::new(arm, seed)?;
    eprintln!("arm={arm} seed={seed} params={count}");
    let mut r = SplitMix64::new(90000 + seed);
    let mut seen = std::collections::HashSet::new();
    let mut elapsed = 0.;
    let mut digest = 0xcbf29ce484222325u64;
    for step in 1..=steps {
        let phase = match regime {
            "copy" => 0,
            "staged" if step <= 1024 => 0,
            "staged" if step <= 2048 => 1,
            _ => 2,
        };
        let rows = batch(&mut r, phase);
        for (p, y) in &rows {
            for &v in p.iter().chain([y]) {
                digest = (digest ^ v as u64).wrapping_mul(1099511628211);
            }
        }
        seen.extend(rows.iter().map(|(p, _)| p.clone()));
        let start = Instant::now();
        model.train(&rows)?;
        elapsed += start.elapsed().as_secs_f64();
        if [64, 256, 512, 1024, 2048, steps].contains(&step) {
            eprintln!("{step} {elapsed:.3}s");
        }
    }
    let mut scores = std::collections::BTreeMap::new();
    let mut predictions = vec![];
    for (kind, (p, y)) in evaluation() {
        let guess = model.predict(&p)?;
        let hit = usize::from(guess == y);
        let entry = scores.entry(kind).or_insert([0usize; 4]);
        entry[0] += hit;
        entry[1] += 1;
        if !seen.contains(&p) {
            entry[2] += hit;
            entry[3] += 1;
        } else {
            assert_ne!(kind, "unseen")
        }
        predictions.push((kind, p, y, guess));
    }
    eprintln!("{scores:?}");
    println!(
        "{}",
        json!({"regime":regime,"stream":format!("{digest:016x}"),"steps":steps,"arm":arm,"seed":seed,"parameters":count,"seconds":elapsed,"scores":scores,"predictions":predictions})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn answer_cannot_affect_cra_prediction_row() -> R<()> {
        let (Model::Cra(t), _) = Model::new(0, 101)? else {
            unreachable!()
        };
        let mut ids = vec![2, 5, 15, 16, 9, 11, 14];
        let forward = |p: &[i64]| -> R<Vec<f64>> {
            let tokens = TokenBatch::from_i64(vec![1, p.len()], p.to_vec(), None)?;
            Ok(t.model().forward(&tokens)?.logits().data()[180..210].to_vec())
        };
        let before = forward(&ids)?;
        for y in 0..8 {
            ids.push(y);
            assert_eq!(before, forward(&ids)?);
            ids.pop();
        }
        Ok(())
    }

    #[test]
    fn repeated_updates_held_out() {
        let mut r = SplitMix64::new(90101);
        for phase in 0..3 {
            for _ in 0..1024 {
                for (p, _) in batch(&mut r, phase) {
                    assert!(p[5] == 10 || p[5] != p[6]);
                }
            }
        }
        assert_eq!(
            evaluation().iter().filter(|(k, _)| *k == "unseen").count(),
            512
        );
    }
}
