//! Environments and scoring only. No M/N checkpoints, graph, or local targets.
#[allow(dead_code)]
#[path = "working_memory.rs"]
mod wm;
use cra_general::{
    lm::{GeneralCraLm, relation::DeltaTrace},
    optim::AdamWConfig,
    rng::SplitMix64,
    train::Trainer,
    transformer::{ContinuousTransformer, TrainableTransformer, TransformerConfig},
};
use serde_json::json;
use std::{collections::HashSet, env, fs, path::PathBuf};
type R<T> = Result<T, Box<dyn std::error::Error>>;
fn outcome(t: usize, x: &[f64]) -> f64 {
    let [a, b, c, d, e, f] = x else {
        unreachable!()
    };
    match t {
        0 => 3. + a * a + b * b + c * c + d * d + e * e,
        1 => 5. + a * b + c * d + e * f,
        2 => 2. + a * a + b * c + d * e + f * f,
        3 => 4. + a * b + b * c + d * e + e * f,
        4 => a * b * c - d * e + f,
        5 => 2. * outcome(0, x) - outcome(1, x) + 3. * outcome(2, x),
        6 => outcome(3, x),
        _ => unreachable!(),
    }
}
fn sample(r: &mut SplitMix64, lo: i64, hi: i64, seen: &mut HashSet<[i64; 6]>) -> [f64; 6] {
    loop {
        let x = std::array::from_fn(|_| {
            let n = lo + (r.next_u64() % (hi - lo + 1) as u64) as i64;
            if r.next_u64() % 2 == 0 { n } else { -n }
        });
        if seen.insert(x) {
            return x.map(|z| z as f64);
        }
    }
}
fn main() -> R<()> {
    let seed = env::args().nth(1).unwrap().parse::<u64>()?;
    let dst = PathBuf::from(env::args().nth(2).unwrap());
    fs::create_dir_all(&dst)?;
    let old = Trainer::load_checkpoint(format!(
        "experiments/runs/cra-native-training-v2/run-02/paired-{seed}.ckpt"
    ))?;
    let mut m = old.model().clone();
    let mut fresh = GeneralCraLm::fresh(30, 32, 8, seed)?;
    let cfg = TransformerConfig {
        width: 32,
        ffn_width: 29,
        heads: 4,
        layers: 1,
        vocab_size: 30,
        max_seq_len: 8,
    };
    let mut tr = ContinuousTransformer::new(cfg, seed)?;
    let mut qk = tr.clone().into_pair_control();
    let mut adam =
        TrainableTransformer::new(cfg, seed, AdamWConfig::new(0.9, 0.95, 1e-8, 0., 1.)?)?;
    let mut independent = m.clone();
    let params = [
        m.weights().iter().map(|(_, t)| t.numel()).sum::<usize>(),
        tr.count(),
    ];
    eprintln!("params {params:?}");
    assert!(params[1] <= params[0] && params[0] == 8478);
    let before = wm::score::retention(&m)?;
    let mut r = SplitMix64::new(seed + 441000);
    let mut seen = HashSet::new();
    let mut training = vec![];
    let mut forks = vec![];
    for t in 0..4 {
        if t == 3 {
            for task in 4..=6 {
                forks.push(probe(task, &m, &tr, &qk, seed)?);
            }
        }
        let channel = t;
        let mut trace = DeltaTrace::with_history(32, channel)?;
        let mut matched = DeltaTrace::with_history(32, channel)?;
        let mut isolated = DeltaTrace::new(32, channel)?;
        let mut control = DeltaTrace::with_history(32, channel)?;
        let mut baseline = DeltaTrace::with_history(32, channel)?;
        let mut rows = vec![];
        for _ in 0..96 {
            let x = sample(&mut r, 0, 3, &mut seen);
            let y = outcome(t, &x);
            let pred = [
                m.observe_relation(&mut trace, &x, y)?,
                fresh.observe_relation(&mut control, &x, y)?,
                tr.observe(&mut baseline, &x, y)?,
                adam.continuous_step(channel, &x, Some((y, 0.003)))?,
                independent.observe_relation(&mut isolated, &x, y)?,
                qk.observe(&mut matched, &x, y)?,
            ];
            rows.push(json!([x, y, pred]));
        }
        training.push(rows);
    }
    let ckpt = dst.join(format!("{seed}.ckpt"));
    Trainer::new(m, *old.config())?.save_checkpoint(&ckpt)?;
    let saved = Trainer::load_checkpoint(ckpt)?;
    let m = saved.model();
    let after = wm::score::retention(m)?;
    for (k, v) in before.as_object().unwrap() {
        if v != &after[k] {
            eprintln!("{k} {v} -> {}", after[k]);
        }
    }
    // Test inputs come from a separate seed, independent of pilot runs.
    let mut r = SplitMix64::new(9014680 + seed);
    let mut tasks = vec![];
    for t in 0..4 {
        let mut bands = vec![];
        for (lo, hi) in [(0, 3), (4, 12), (13, 100), (101, 1000)] {
            let mut rows = vec![];
            let mut hits = [0; 6];
            for _ in 0..256 {
                let x = sample(&mut r, lo, hi, &mut seen);
                let channel = t;
                let pred = [
                    m.predict_relation(channel, &x)?,
                    fresh.predict_relation(channel, &x)?,
                    tr.predict(channel, &x)?,
                    adam.continuous_step(channel, &x, None)?,
                    independent.predict_relation(channel, &x)?,
                    qk.predict(channel, &x)?,
                ];
                let y = outcome(t, &x);
                for j in 0..6 {
                    hits[j] += usize::from(pred[j].round() == y);
                }
                rows.push(json!([x, y, pred]));
            }
            eprintln!("{seed} {t} {hi} {hits:?}");
            bands.push(rows);
        }
        tasks.push(bands);
    }
    fs::write(
        dst.join(format!("{seed}.json")),
        serde_json::to_vec(
            &json!({"seed":seed,"params":params,"before":before,"after":after,"training":training,"tasks":tasks,"forks":forks}),
        )?,
    )?;
    Ok(())
}

// Counterfactual continuations after three environments. No branch writes
// to the main individual or selects the checkpoint to keep.
fn probe(
    task: usize,
    m: &GeneralCraLm,
    t: &ContinuousTransformer,
    qk: &ContinuousTransformer,
    seed: u64,
) -> R<serde_json::Value> {
    let mut qk = qk.clone();
    let mut matched = DeltaTrace::with_history(32, 3)?;
    let mut a = m.clone();
    let mut b = m.clone();
    let mut t = t.clone();
    let mut rng = SplitMix64::new(918000 + seed);
    let mut seen = HashSet::new();
    let mut p = DeltaTrace::with_history(32, 3)?;
    let mut q = DeltaTrace::new(32, 3)?;
    let mut u = DeltaTrace::with_history(32, 3)?;
    let mut support = vec![];
    for _ in 0..if task == 4 { 96 } else { 8 } {
        let x = sample(&mut rng, 0, 3, &mut seen);
        let y = outcome(task, &x);
        a.observe_relation(&mut p, &x, y)?;
        b.observe_relation(&mut q, &x, y)?;
        t.observe(&mut u, &x, y)?;
        qk.observe(&mut matched, &x, y)?;
        support.push(json!([x, y]));
    }
    let mut rng = SplitMix64::new(12012400 + seed);
    let mut rows = vec![];
    for (lo, hi) in [(4, 12), (13, 100), (101, 1000)] {
        for _ in 0..256 {
            let x = sample(&mut rng, lo, hi, &mut seen);
            let pred = [
                a.predict_relation(3, &x)?,
                b.predict_relation(3, &x)?,
                t.predict(3, &x)?,
                qk.predict(3, &x)?,
            ];
            rows.push(json!([x, outcome(task, &x), pred]));
        }
    }
    Ok(json!({"task":task,"support":support,"rows":rows}))
}
