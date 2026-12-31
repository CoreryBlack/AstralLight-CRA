//! Paired N study: identical online examples and number of optimizer steps.
use cra_general::{
    lm::GeneralCraLm,
    optim::AdamWConfig,
    reversible::fold::Fold,
    rng::SplitMix64,
    train::{
        TrainConfig, Trainer,
        native::{Experiment, Feedback, NativeCra, Path},
    },
    transformer::{TrainableTransformer, TransformerConfig},
};
use serde_json::{Value, json};
use std::{collections::HashSet, fs, path::PathBuf, time::Instant};
type R<T> = Result<T, Box<dyn std::error::Error>>;
const B: usize = 16;
const LR: f64 = 0.003;
const NULL: u32 = 29;
const NAMES: [&str; 8] = [
    "N",
    "feature",
    "topology",
    "raw",
    "T1",
    "T2",
    "T1+feature",
    "T2+feature",
];
const PATHS: [Path; 4] = [Path::Full, Path::Feature, Path::Topology, Path::Raw];
pub(crate) fn encode(x: f64) -> u32 {
    (x as i64 + 6).rem_euclid(29) as u32
}
// Two base-23 digits cover [-115,413]. No arithmetic target or class ID
// enters this encoding. The one-token pilot intentionally aliases values.
fn emit<const K: usize>(x: f64) -> [u32; K] {
    let mut t = [encode(x); K];
    if K == 2 {
        assert!(x.fract() == 0. && (-115.0..=413.0).contains(&x));
        let code = (x + 115.) as u32;
        t[0] = code / 23;
        t[1] = code % 23;
    }
    t
}
pub(crate) fn world(task: usize, x: &[f64]) -> f64 {
    if task == 0 {
        3. + x[..5].iter().map(|v| v * v).sum::<f64>()
    } else {
        5. + x[0] * x[1] + x[2] * x[3] + x[4] * x[5]
    }
}
pub(crate) fn label(v: f64) -> i64 {
    [5, 1, 7, 2, 0, 6, 4, 3][(v as i64).rem_euclid(8) as usize]
}
pub(crate) fn draw(r: &mut SplitMix64, bound: u64) -> Vec<f64> {
    (0..6)
        .map(|_| (r.next_u64() % (2 * bound + 1)) as f64 - bound as f64)
        .collect()
}
pub(crate) fn key(x: &[f64]) -> Vec<u32> {
    x.iter().map(|&z| encode(z)).collect()
}
fn tokens<const K: usize>(
    rows: &[Vec<f64>],
    features: &[[u32; K]],
    use_graph: bool,
) -> Vec<Vec<usize>> {
    rows.iter()
        .zip(features)
        .map(|(x, &f)| {
            key(x)
                .into_iter()
                .chain(if use_graph { f } else { [NULL; K] })
                .map(|v| v as usize)
                .collect()
        })
        .collect()
}
fn guesses(logits: &[f64]) -> Vec<usize> {
    logits
        .chunks_exact(30)
        .map(|s| (0..30).max_by(|&i, &j| s[i].total_cmp(&s[j])).unwrap())
        .collect()
}
pub(crate) fn init(seed: u64) -> R<NativeCra> {
    let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let public = repo.join("experiments/verification/cra-novelty-v1/baseline");
    let root = std::env::var_os("CRA_N_BASE")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            if public.exists() {
                public
            } else {
                repo.join("experiments/runs/cra-genesis-v1/calibrated/M")
            }
        });
    let fold: Fold = serde_json::from_slice(&fs::read(root.join(format!("fold-{seed}.json")))?)?;
    let parent = Trainer::load_checkpoint(root.join(format!("state-{seed}.ckpt")))?;
    Ok(NativeCra::new(
        GeneralCraLm::fresh(30, 32, 8, seed)?,
        TrainConfig {
            lr: LR,
            beta1: 0.9,
            beta2: 0.95,
            epsilon: 1e-8,
            weight_decay: 0.,
            max_grad_norm: 1.,
        },
        &fold,
        parent.model(),
        seed + 501211,
    )?)
}
pub(crate) fn transformer<const K: usize>(i: usize, seed: u64) -> R<TrainableTransformer> {
    let (width, ffn_width, layers) = if i % 2 == 0 {
        (24, 89 - K, 1)
    } else {
        (20, 42, 2)
    };
    Ok(TrainableTransformer::new(
        TransformerConfig {
            vocab_size: 30,
            max_seq_len: 6 + K,
            width,
            heads: 4,
            ffn_width,
            layers,
        },
        seed,
        AdamWConfig::new(0.9, 0.95, 1e-8, 0., 1.)?,
    )?)
}
fn main() -> R<()> {
    match std::env::args().nth(4).as_deref() {
        Some("pilot") => run::<1>(),
        Some("digits") => run::<2>(),
        _ => Err("paired_n SEED STEPS OUT pilot|digits".into()),
    }
}
fn run<const K: usize>() -> R<()> {
    let args: Vec<_> = std::env::args().collect();
    let seed = args[1].parse::<u64>()?;
    let steps = args[2].parse::<usize>()?;
    let out = PathBuf::from(&args[3]);
    fs::create_dir_all(&out)?;
    let mut cra = (0..4).map(|_| init(seed)).collect::<R<Vec<_>>>()?;
    let mut tr = (0..4)
        .map(|i| transformer::<K>(i, seed))
        .collect::<R<Vec<_>>>()?;
    let mut timed = tr.clone();
    let params: usize = cra[0]
        .model()
        .weights()
        .iter()
        .map(|(_, w)| w.numel())
        .sum();
    assert_eq!(params, 8478);
    let mut report = vec![];
    let mut seen = HashSet::new();
    for task in 0..2 {
        let mut r = SplitMix64::new(210000 + seed + task as u64 * 3000);
        let mut probes: Vec<Vec<f64>> = vec![];
        let mut timing = [0.; 8];
        let mut timeline = vec![];
        let mut train = vec![];
        let mut training_features = vec![];
        let mut replay = 0;
        let mut fuel = 1_000_000;
        for i in 0..steps {
            let rows: Vec<_> = (0..B)
                .map(|j| {
                    if replay + j < probes.len() {
                        probes[replay + j].clone()
                    } else {
                        draw(&mut r, 3)
                    }
                })
                .collect();
            let y: Vec<_> = rows.iter().map(|x| world(task, x)).collect();
            let labels: Vec<_> = y.iter().copied().map(label).collect();
            for (x, &z) in rows.iter().zip(&y) {
                seen.insert(key(x));
                train.push((key(x), z, label(z)))
            }
            replay = (replay + B).min(probes.len());
            let offset = probes.len();
            let available = (B * (steps - i - 1))
                .saturating_sub(offset - replay)
                .min(8192 - offset);
            let mut spent = 0;
            let mut features = vec![];
            for (j, c) in cra.iter_mut().enumerate() {
                let mut cursor = 0;
                let mut act = |q: &[f64]| {
                    if j == 0 {
                        probes.push(q.to_vec())
                    } else {
                        assert_eq!(q, probes[offset + cursor]);
                    }
                    cursor += 1;
                    world(task, q)
                };
                let start = Instant::now();
                let feedback = Some(Feedback {
                    labels: &labels,
                    lr: LR,
                    experiment: Some(Experiment {
                        outcomes: &y,
                        query: &mut act,
                        queries: available,
                        fuel,
                    }),
                });
                let output = if j == 0 {
                    c.step(&rows, encode, emit::<K>, NULL, feedback)?
                } else {
                    c.step_controlled(&rows, encode, emit::<K>, NULL, PATHS[j], feedback)?
                };
                timing[j] += start.elapsed().as_secs_f64();
                if i == 0 || cursor > 0 || output.change.replaced {
                    assert_eq!(cursor, probes.len() - offset);
                    assert_eq!(output.change.calls, cursor);
                    if j == 0 {
                        eprintln!("{seed} task {task} {:?}", output.change);
                        spent = output.change.work;
                        timeline.push(json!([i, output.change]));
                    }
                }
                if j == 0 {
                    features = output.features;
                } else if j == 1 {
                    assert_eq!(features, output.features);
                }
            }
            training_features.extend_from_slice(&features);
            fuel -= spent;
            let targets: Vec<_> = labels.iter().map(|&v| v as usize).collect();
            for (j, t) in tr.iter_mut().enumerate() {
                let start = Instant::now();
                t.train_batch(&tokens(&rows, &features, j >= 2), &[5 + K; B], &targets, LR)?;
                timing[4 + j] += start.elapsed().as_secs_f64();
            }
        }
        assert_eq!(replay, probes.len());
        // Independent wall-time control. Reuse only the causal transcript.
        // The feature arms get the graph signal for free, favouring the baseline.
        let mut timed_steps = [0usize; 4];
        let mut timed_seconds = [0.; 4];
        for (j, t) in timed.iter_mut().enumerate() {
            let mut sampling = SplitMix64::new(seed + task as u64);
            let clock = Instant::now();
            while clock.elapsed().as_secs_f64() < timing[0] {
                let i = timed_steps[j];
                let k = if i < steps {
                    i
                } else {
                    sampling.next_u64() as usize % steps
                };
                let mut batch = Vec::with_capacity(B);
                let mut labels = Vec::with_capacity(B);
                for idx in k * B..(k + 1) * B {
                    let (p, _, y) = &train[idx];
                    let digits = if j >= 2 {
                        training_features[idx]
                    } else {
                        [NULL; K]
                    };
                    batch.push(
                        p.iter()
                            .copied()
                            .chain(digits)
                            .map(|v| v as usize)
                            .collect(),
                    );
                    labels.push(*y as usize);
                }
                t.train_batch(&batch, &[5 + K; B], &labels, LR)?;
                timed_steps[j] += 1;
            }
            timed_seconds[j] = clock.elapsed().as_secs_f64();
        }
        let mut timed_hits = [[0; 4]; 2];
        let mut timed_answers = vec![];
        for x in &probes {
            seen.insert(key(x));
        }
        let saved = cra[0].snapshot()?;
        fs::write(out.join(format!("{seed}-{task}.ckpt")), &saved)?;
        let mut restored = NativeCra::restore(&saved)?;
        let mut rows = vec![];
        let mut unique = HashSet::new();
        for bound in [3, 6] {
            for _ in 0..512 {
                loop {
                    let x = draw(&mut r, bound);
                    if bound == 6 && x.iter().all(|v| v.abs() <= 3.) {
                        continue;
                    }
                    if !seen.contains(&key(&x)) && unique.insert(key(&x)) {
                        rows.push(x);
                        break;
                    }
                }
            }
        }
        let mut records = vec![];
        let mut hits = [[0; 8]; 2];
        let mut changed = [0; 3];
        let mut ablated_hits = [[0; 3]; 2];
        for batch in rows.chunks(B) {
            let mut answers = vec![];
            let base = restored.step(batch, encode, emit::<K>, NULL, None)?;
            for (j, c) in cra.iter_mut().enumerate() {
                let p = c.step_controlled(batch, encode, emit::<K>, NULL, PATHS[j], None)?;
                if j == 0 {
                    assert_eq!(p.logits, base.logits)
                }
                answers.push(guesses(&p.logits));
            }
            for (j, path) in [Path::Feature, Path::Topology, Path::Raw]
                .into_iter()
                .enumerate()
            {
                let p = restored.step_controlled(batch, encode, emit::<K>, NULL, path, None)?;
                ablated_hits[records.len() / 512][j] += guesses(&p.logits)
                    .iter()
                    .zip(batch)
                    .filter(|(a, x)| **a == label(world(task, x)) as usize)
                    .count();
                changed[j] += guesses(&p.logits)
                    .iter()
                    .zip(&answers[0])
                    .filter(|(a, b)| a != b)
                    .count();
            }
            for (j, t) in tr.iter().enumerate() {
                let mut preds = vec![];
                for x in tokens(batch, &base.features, j >= 2) {
                    preds.push(guesses(&t.predict(&x, 5 + K)?)[0])
                }
                answers.push(preds);
            }
            let mut tp = vec![];
            for (j, t) in timed.iter().enumerate() {
                let mut guesses_t = vec![];
                for x in tokens(batch, &base.features, j >= 2) {
                    guesses_t.push(guesses(&t.predict(&x, 5 + K)?)[0]);
                }
                tp.push(guesses_t);
            }
            for (i, x) in batch.iter().enumerate() {
                let y = label(world(task, x)) as usize;
                let pred: Vec<_> = answers.iter().map(|p| p[i]).collect();
                for (j, &v) in pred.iter().enumerate() {
                    hits[records.len() / 512][j] += usize::from(y == v);
                }
                let ta: Vec<_> = tp.iter().map(|p| p[i]).collect();
                for (j, &v) in ta.iter().enumerate() {
                    timed_hits[records.len() / 512][j] += usize::from(y == v);
                }
                timed_answers.push(ta);
                records.push(json!([key(x), base.features[i].to_vec(), y, pred]));
            }
        }
        assert_eq!(saved, restored.snapshot()?);
        eprintln!("hits {hits:?} changed {changed:?}");
        report.push(json!({"task":task,"timed_steps":timed_steps,"timed_seconds":timed_seconds,"timed_hits":timed_hits,"timed_answers":timed_answers,"training_features":training_features.iter().map(|v|v.to_vec()).collect::<Vec<_>>(),"hits":hits,"changes":timeline,"ablated_hits":ablated_hits,"ablation":changed,"seconds":timing,"bytes":cra[0].structure_bytes(),"steps":steps,"records":records,"training":train,"probes":probes}));
    }
    let v: Value = json!({"seed":seed,"digits":K,"arms":NAMES,"params":[params,tr[0].parameter_count(),tr[1].parameter_count()],"tasks":report});
    fs::write(out.join(format!("{seed}.json")), serde_json::to_vec(&v)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn learn(
        model: &mut NativeCra,
        rows: &[Vec<f64>],
        path: Path,
        limit: usize,
    ) -> R<cra_general::train::native::Output<2>> {
        let ys: Vec<_> = rows.iter().map(|x| world(0, x)).collect();
        let labels: Vec<_> = ys.iter().copied().map(label).collect();
        Ok(model.step_controlled(
            rows,
            encode,
            emit::<2>,
            NULL,
            path,
            Some(Feedback {
                lr: LR,
                labels: &labels,
                experiment: Some(Experiment {
                    outcomes: &ys,
                    query: &mut |q| world(0, q),
                    queries: limit,
                    fuel: 1_000_000,
                }),
            }),
        )?)
    }
    #[test]
    fn joint_update_is_causal_and_resumable() -> R<()> {
        let mut m = init(101)?;
        let mut r = SplitMix64::new(210101);
        let rows: Vec<_> = (0..B).map(|_| draw(&mut r, 3)).collect();
        let before = m.step(&rows, encode, emit::<2>, NULL, None)?;
        let weights = |m: &NativeCra| {
            m.model()
                .weights()
                .tensor("core.pair_value.0.weight")
                .unwrap()
                .data()
                .to_vec()
        };
        let old = weights(&m);
        let update = learn(&mut m, &rows, Path::Full, 8192)?;
        assert_eq!(before.logits, update.logits);
        assert_ne!(old, weights(&m));
        assert!(update.change.failed && m.methods() > 0 && m.nodes() > 0);
        let checkpoint = m.snapshot()?;
        let mut other = NativeCra::restore(&checkpoint)?;
        let mut control = NativeCra::restore(&checkpoint)?;
        let full = learn(&mut m, &rows, Path::Full, 0)?;
        let resumed = learn(&mut other, &rows, Path::Full, 0)?;
        let without = learn(&mut control, &rows, Path::Feature, 0)?;
        assert_eq!(full.features, without.features);
        assert_ne!(full.logits, without.logits);
        assert_ne!(weights(&m), weights(&control));
        assert_eq!(full.logits, resumed.logits);
        assert_eq!(m.snapshot()?, other.snapshot()?);
        let x = &rows[0];
        assert_eq!(m.challenge(x, world(0, x), |q| world(0, q)), Some(true));
        assert_eq!(
            m.challenge(x, world(0, x) + 1., |q| world(0, q)),
            Some(false)
        );
        let mut corrupt = checkpoint;
        corrupt[16] ^= 1;
        assert!(NativeCra::restore(&corrupt).is_err());
        Ok(())
    }
    #[test]
    fn exhausted_queries_and_invalid_labels_never_install_a_graph() -> R<()> {
        let mut m = init(101)?;
        let rows = vec![vec![1.; 6]; B];
        let step = learn(&mut m, &rows, Path::Full, 1)?;
        assert_eq!((step.change.calls, m.methods(), m.nodes()), (1, 0, 0));
        let saved = m.snapshot()?;
        assert!(
            m.step_controlled(
                &rows,
                encode,
                emit::<2>,
                NULL,
                Path::Full,
                Some(Feedback {
                    lr: LR,
                    labels: &[30; B],
                    experiment: None
                })
            )
            .is_err()
        );
        assert_eq!(saved, m.snapshot()?);
        Ok(())
    }
}
