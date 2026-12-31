//! Two anonymous buttons. Only the world knows which devices change.
use super::*;
use cra_general::{core::evolution::ReadMode, lm::working::EventBatch};
use sha2::{Digest, Sha256};
const A: [u32; 2] = [6, 7];
fn devices(seed: u64) -> [u32; 8] {
    let mut r = SplitMix64::new(0x215477 + seed);
    let mut ids = [16, 17, 18, 19, 20, 21, 22, 23];
    for i in (1..8).rev() {
        ids.swap(i, pick(&mut r, i + 1));
    }
    ids
}
fn attempt(x: &mut Vec<u32>, k: u32, action: u32, target: u32) {
    x.extend([k, action, if target == action { 28 } else { 29 }]);
}
fn distract(r: &mut SplitMix64, n: usize) -> Vec<u32> {
    (0..n).map(|_| pick(r, 6) as u32).collect()
}
fn batch(m: &GeneralCraLm, x: &[Vec<u32>]) -> R<EventBatch> {
    if x.is_empty() || x.iter().any(|v| v.len() != x[0].len()) {
        return Err("ragged stream".into());
    }
    stream(m, x)
}
// First four devices have persistent outcomes. Others can change between
// trials. One more observed trial may concern a different device.
fn draw(r: &mut SplitMix64, ids: &[u32; 8], gap: usize, without: bool) -> (Vec<u32>, u32) {
    let j = pick(r, if without { 4 } else { 8 });
    let mut x = vec![25];
    let mut target = A[if j < 4 { j % 2 } else { pick(r, 2) }];
    if !without {
        attempt(&mut x, ids[j], A[pick(r, 2)], target);
        if pick(r, 2) == 0 {
            if j >= 4 {
                target = A[pick(r, 2)]
            }
            attempt(&mut x, ids[j], A[pick(r, 2)], target);
        } else {
            let other = (j + 1 + pick(r, 7)) % 8;
            let y = A[if other < 4 { other % 2 } else { pick(r, 2) }];
            attempt(&mut x, ids[other], A[pick(r, 2)], y);
        }
    }
    x.extend(distract(r, gap));
    x.push(ids[j]);
    (x, target)
}
pub fn fit(out: &Path, seed: u64, n: usize, mode: WorkingMode) -> R<()> {
    run(out, seed, n, mode, None)
}
pub fn run(out: &Path, seed: u64, n: usize, mode: WorkingMode, src: Option<&Path>) -> R<()> {
    let mut t = Trainer::load_checkpoint(
        src.map_or_else(|| inherited(seed), |d| d.join(format!("grown-{seed}.ckpt"))),
    )?;
    let initial = t.step_count();
    let mut ids = devices(seed);
    if src.is_some() {
        // A second environment replaces every device, leaving its answers
        // unobserved until the frozen exam on the original environment.
        ids = ids.map(|id| id - 8);
    }
    let mut r = SplitMix64::new(0x94a2 + seed + if src.is_some() { 0xab100 } else { 0 });
    let mut log = vec![];
    let mut hash = Sha256::new();
    let mut hits = 0;
    for i in 0..n {
        let gap = pick(&mut r, 6);
        let without = pick(&mut r, 3) == 0;
        let (x, y): (Vec<_>, Vec<_>) = (0..32).map(|_| draw(&mut r, &ids, gap, without)).unzip();
        let u = (0..32).map(|_| r.unit()).collect::<Vec<_>>();
        for row in &x {
            hash.update(row.iter().map(|&v| v as u8).collect::<Vec<_>>());
        }
        hash.update(y.iter().map(|&v| v as u8).collect::<Vec<_>>());
        let b = batch(t.model(), &x)?;
        let actions = t.act_and_learn(&b, mode, A, &u, 0.000012, |a| {
            a.iter()
                .zip(&y)
                .map(|(x, y)| if x == y { 1. } else { -1. })
                .collect()
        })?;
        hits += actions.iter().zip(&y).filter(|(x, y)| x == y).count();
        if (i + 1) % 400 == 0 || i + 1 == n {
            log.push(json!([i + 1, hits]));
            hits = 0;
            eprintln!("{seed} {mode:?} {}", i + 1);
            if i + 1 < n {
                t.save_checkpoint(out.join(format!("mid-{}-{seed}.ckpt", i + 1)))?;
            }
        }
    }
    assert_eq!(weights(&t), 8478);
    assert_eq!(initial + n as u64, t.step_count());
    t.save_checkpoint(out.join(format!("grown-{seed}.ckpt")))?;
    save(
        &out.join(format!("fit-{seed}.json")),
        &json!({"steps":t.step_count(),"initial":initial,"parameters":weights(&t),"hash":format!("{:x}",hash.finalize()),"log":log,"mode":format!("{mode:?}")}),
    )
}
fn predict(m: &GeneralCraLm, rows: &[Vec<u32>], mode: WorkingMode) -> R<Vec<u32>> {
    let mut result = vec![];
    for group in rows.chunks(64) {
        let f = m.forward_events(&batch(m, group)?, ReadMode::Full, mode)?;
        for row in f.logits().data().chunks_exact(m.config().vocab_size) {
            result.push(if row[6] >= row[7] { 6 } else { 7 });
        }
    }
    Ok(result)
}
pub fn test(m: &GeneralCraLm, seed: u64, mode: WorkingMode) -> R<Value> {
    let ids = devices(seed);
    let mut result = json!({});
    let mut rng = SplitMix64::new(seed + 0x428801);
    for gap in [0, 4, 12, 32] {
        for kind in ["cold", "retain", "replace", "latest", "stale", "stable"] {
            let mut rows = vec![];
            let mut goals = vec![];
            for i in 0..64 {
                let j = i % 4
                    + if kind == "stable" || kind == "cold" {
                        0
                    } else {
                        4
                    };
                let noise = distract(&mut rng, gap);
                for bit in 0..2 {
                    let mut x = vec![25];
                    let target = if j < 4 { A[j % 2] } else { A[bit] };
                    let a = A[(i / 4) % 2];
                    let b = A[(i / 8) % 2];
                    match kind {
                        "retain" => {
                            attempt(&mut x, ids[j], a, target);
                            attempt(&mut x, ids[(j + 1) % 4 + 4], b, A[(i / 16) % 2]);
                        }
                        "replace" => {
                            attempt(&mut x, ids[j], a, A[1 - bit]);
                            attempt(&mut x, ids[j], b, target);
                        }
                        "latest" => {
                            attempt(&mut x, ids[j], a, A[(i / 16) % 2]);
                            attempt(&mut x, ids[j], b, target);
                        }
                        "stale" => {
                            attempt(&mut x, ids[j], a, A[bit]);
                            let fixed = A[(i / 16) % 2];
                            attempt(&mut x, ids[j], b, fixed);
                            x.extend(noise.iter().copied());
                            x.push(ids[j]);
                            rows.push(x);
                            goals.push(fixed);
                            continue;
                        }
                        "stable" => {
                            attempt(&mut x, ids[4 + i % 4], a, A[bit]);
                            attempt(&mut x, ids[4 + i % 4], b, A[1 - bit]);
                        }
                        _ => {}
                    }
                    x.extend(noise.iter().copied());
                    x.push(ids[j]);
                    rows.push(x);
                    goals.push(target);
                }
            }
            if kind == "cold" && matches!(mode, WorkingMode::ClearTrace(_)) {
                continue;
            }
            let a = predict(m, &rows, mode)?;
            let hits = a
                .iter()
                .zip(&goals)
                .map(|(x, y)| u8::from(x == y))
                .collect::<Vec<_>>();
            result[format!("{kind}-{gap}")] = json!({"correct":hits.iter().sum::<u8>(),"both":hits.chunks_exact(2).filter(|r|r==&&[1,1]).count(),"hits":hits});
        }
    }
    Ok(result)
}

// Change only the first response, and then either supersede it with a
// reading on the same device or show a different device. Same actions,
// feedback symbols, delays and suffix noise across the two conditions.
pub fn inspect(m: &GeneralCraLm, seed: u64) -> R<Value> {
    let ids = devices(seed);
    let mut out = json!({});
    for same in [false, true] {
        let mut rng = SplitMix64::new(0x2551 + seed);
        let mut rows = Vec::new();
        for i in 0..32 {
            let j = 4 + i % 4;
            let noise = distract(&mut rng, 32);
            for bit in 0..2 {
                let mut x = vec![25];
                attempt(&mut x, ids[j], A[i / 4 % 2], A[bit]);
                attempt(
                    &mut x,
                    ids[if same { j } else { 4 + (j + 1) % 4 }],
                    A[i / 8 % 2],
                    A[i / 16 % 2],
                );
                x.extend_from_slice(&noise);
                x.push(ids[j]);
                rows.push(x);
            }
        }
        let f = m.forward_events(&batch(m, &rows)?, ReadMode::Full, WorkingMode::Adaptive)?;
        let width = m.config().width;
        let distance = |v: &[f64]| {
            v.chunks_exact(2 * width)
                .map(|pair| {
                    pair[..width]
                        .iter()
                        .zip(&pair[width..])
                        .map(|(x, y)| (x - y).powi(2))
                        .sum::<f64>()
                        .sqrt()
                })
                .sum::<f64>()
                / 32.
        };
        let key = if same { "stale" } else { "retain" };
        for t in [3, 6, 10, 18, 38] {
            let gate = f.retention(t).unwrap().data();
            out[key][t.to_string()] = json!({"state":distance(f.state(t).unwrap().data()),"trace":distance(f.trace(t).unwrap().data()),"gate":gate.iter().sum::<f64>()/gate.len() as f64});
        }
    }
    Ok(out)
}

#[test]
fn stable_assignment_balanced_and_transfer_disjoint() {
    for seed in SEEDS {
        let ids = devices(seed);
        let set = ids.into_iter().collect::<std::collections::BTreeSet<_>>();
        assert_eq!(set.len(), 8);
        assert!(ids.iter().all(|id| !set.contains(&(id - 8))));
    }
}
