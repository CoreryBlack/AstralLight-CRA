//! The world never passes its change flag or assignment to the student.
use super::{
    address::{World, test_with},
    *,
};
use cra_general::reversible::fold::circuit::{
    flux::{Flux, Mode},
    inquiry::Initiative,
};
use serde::Serialize;
const PREV: &str = "experiments/runs/cra-initiative-v1/recheck/active/G";
#[derive(Default, Serialize)]
struct Metrics {
    events: usize,
    online: usize,
    followup: usize,
    queries: usize,
    opened: usize,
    writes: usize,
    internal: usize,
    noise: usize,
    after_noise: usize,
    wrong_writes: usize,
    changes: usize,
    immediate: usize,
    within_three: usize,
    three_opportunities: usize,
    quiet_reopens: usize,
    successful_revisions: usize,
    peak: usize,
    settled: usize,
    finals: usize,
    steps: usize,
    complete: usize,
}
fn stream(
    a: &Flux,
    net: &Reader,
    seed: u64,
    n: usize,
    mode: Mode,
    eval: bool,
    stress: bool,
    conflicting: bool,
) -> R<Metrics> {
    let mut rng = SplitMix64::new(seed);
    let mut state = a.start(n, seed + 1103)?;
    let mut counts = Metrics::default();
    let mut w = World::new(&mut rng, n);
    let mut next = 0;
    let mut last = 0;
    let len = if eval { 72 } else { 30 };
    for t in 0..len {
        if t == next {
            if t != 0 {
                if stress && rng.next_u64() % 2 == 0 {
                    w.shift(&mut rng)
                } else {
                    w = World::new(&mut rng, n);
                }
                counts.changes += 1
            }
            last = t;
            next += 8 + rng.next_u64() as usize % 7;
        }
        let cue = rng.next_u64() as usize % 3;
        let x: Vec<_> = (0..n).map(|_| draw(&mut rng, -12, 25) as f64).collect();
        let input: Vec<_> = x.iter().map(|&v| Some([v, 1.])).collect();
        let y = w.answer(cue, &x);
        let prior = state.binding();
        let correct = same(a.tick(net, &prior, cue, &input), y as i64);
        let noise = if conflicting {
            t > last && rng.next_u64() % 4 == 0
        } else if stress {
            t - last > 0 && rng.next_u64() % 5 == 0
        } else if eval {
            t - last == 5 && rng.next_u64() % 2 == 0
        } else {
            t - last > 1 && rng.next_u64() % 5 == 0
        };
        let feedback = if !noise {
            y
        } else if conflicting {
            w.answer((cue + 1 + rng.next_u64() as usize % 2) % 3, &x)
        } else if stress {
            let d = draw(&mut rng, -29, 59);
            y + if d == 0 { 1. } else { d as f64 }
        } else {
            y + 17.
        };
        let action = a.observe(net, &mut state, cue, &x, feedback, mode, |k, q| {
            w.answer(k, q)
        })?;
        counts.peak = counts.peak.max(action.queries);
        counts.quiet_reopens += usize::from(action.opened && correct && !noise);
        counts.events += 1;
        counts.online += usize::from(correct);
        counts.opened += usize::from(action.opened);
        counts.writes += usize::from(action.changed);
        counts.queries += action.queries;
        counts.internal += action.internal;
        counts.noise += usize::from(noise);
        counts.after_noise += usize::from(noise && action.changed);
        if !eval {
            // Independent follow-up outcomes, never passed to the controller.
            let b = state.binding();
            let mut separate = SplitMix64::new(seed * 100 + t as u64);
            for k in 0..3 {
                let q: Vec<_> = (0..n)
                    .map(|_| draw(&mut separate, -12, 25) as f64)
                    .collect();
                let z: Vec<_> = q.iter().map(|&v| Some([v, 1.])).collect();
                counts.followup +=
                    usize::from(same(a.tick(net, &b, k, &z), w.answer(k, &q) as i64));
            }
        }
        if eval {
            let b = state.binding();
            let probe = |binding: &_| {
                test_with(binding, &w, seed * 100 + t as u64, |k, z| {
                    a.tick(net, binding, k, z)
                })
            };
            if action.changed
                && t > last
                && probe(&prior)["complete"] == 128
                && probe(&b)["complete"] != 128
            {
                counts.wrong_writes += 1
            }
            if t == last && t > 0 && probe(&b)["complete"] == 128 {
                counts.immediate += 1
            }
            if last > 0 && t == last + 2 {
                counts.three_opportunities += 1;
                counts.within_three += usize::from(probe(&b)["complete"] == 128);
            }
            if action.changed && probe(&prior)["complete"] != 128 && probe(&b)["complete"] == 128 {
                counts.successful_revisions += 1;
            }
            if t + 1 == next {
                let report = probe(&b);
                counts.settled += 1;
                counts.finals += report["finals"].as_u64().unwrap() as usize;
                counts.steps += report["steps"].as_u64().unwrap() as usize;
                counts.complete += report["complete"].as_u64().unwrap() as usize;
            }
        }
    }
    Ok(counts)
}
fn utility(a: &Flux, net: &Reader, seed: u64) -> R<i64> {
    let mut u = 0;
    for j in 0..6 {
        let c = stream(
            a,
            net,
            seed + j,
            [3, 5][j as usize % 2],
            Mode::Full,
            false,
            false,
            false,
        )?;
        u += 15 * c.online as i64 + 10 * c.followup as i64 - c.queries as i64 - c.opened as i64;
    }
    Ok(u)
}
fn train(dir: &Path, seed: u64) -> R<()> {
    let f: Fold = serde_json::from_slice(&fs::read(format!("{PREV}/fold-{seed}.json"))?)?;
    let t = Trainer::load_checkpoint(format!("{PREV}/state-{seed}.ckpt"))?;
    let (g, m) = Initiative::unpack(&f, t.model())?;
    let net = f.compile(&m)?;
    let mut a = Flux::new(g.model.bank.state.circuit);
    let mut rng = SplitMix64::new(seed + 810102);
    let mut log = vec![];
    // Cross-entropy search. Every member of a generation gets exactly the
    // same episode seeds. Compare finalists on a separate training stream.
    let mut mean = [0.; 16];
    let mut sigma = [1.5; 16];
    let mut best = i64::MIN;
    for i in 0..24 {
        let batch = rng.next_u64() % 100000000;
        let mut pool = vec![];
        for j in 0..40 {
            let mut p = a.clone();
            if j != 0 {
                for k in 0..16 {
                    let z = (0..6)
                        .map(|_| rng.next_u64() as f64 / u64::MAX as f64)
                        .sum::<f64>()
                        - 3.;
                    p.w[k] = mean[k] + sigma[k] * z * std::f64::consts::SQRT_2;
                }
            }
            let u = utility(&p, &net, batch)?;
            pool.push((u, p))
        }
        pool.sort_by_key(|p| std::cmp::Reverse(p.0));
        for k in 0..16 {
            let elite = &pool[..7];
            let avg = elite.iter().map(|p| p.1.w[k]).sum::<f64>() / 7.;
            let spread = (elite.iter().map(|p| (p.1.w[k] - avg).powi(2)).sum::<f64>() / 7.).sqrt();
            mean[k] = avg;
            sigma[k] = (0.25 * sigma[k] + 0.75 * spread).max(0.18);
        }
        for (_, p) in &pool[..3] {
            let mut score = 0;
            for b in 0..4 {
                score += utility(p, &net, seed * 1000 + b * 11)?;
            }
            if score > best {
                best = score;
                a = p.clone();
            }
        }
        log.push((i, pool[0].0, best, a.w));
    }
    let packed = a.pack(&f, &m)?;
    assert_eq!(
        packed
            .weights()
            .iter()
            .map(|(_, t)| t.numel())
            .sum::<usize>(),
        8478
    );
    assert_eq!(Flux::unpack(&f, &packed)?.0, a);
    Trainer::new(packed, *t.config())?.save_checkpoint(dir.join(format!("state-{seed}.ckpt")))?;
    fs::copy(
        format!("{PREV}/fold-{seed}.json"),
        dir.join(format!("fold-{seed}.json")),
    )?;
    save(&dir.join(format!("trace-{seed}.json")), json!(log))
}
// Continue from one checkpoint per seed. No grading labels or resets
// pass into the policy. Score the next queries much more heavily than cost.
fn adapt(model: &Flux, net: &Reader, seed: u64) -> R<(Flux, Value)> {
    let value = |a: &Flux, batch: u64| -> R<i64> {
        let mut sum = 0;
        for j in 0..6 {
            let c = stream(
                a,
                net,
                batch + j,
                [3, 5, 6][j as usize % 3],
                Mode::Full,
                false,
                true,
                false,
            )?;
            sum +=
                80 * c.followup as i64 + 20 * c.online as i64 - c.opened as i64 - c.queries as i64;
        }
        Ok(sum)
    };
    let mut rng = SplitMix64::new(715 + seed);
    let mut a = model.clone();
    let mut best = a.clone();
    let validate = |p: &Flux| -> R<i64> {
        let mut u = 0;
        for j in 0..5 {
            u += value(p, 201000 + seed * 101 + j * 10)?;
        }
        Ok(u)
    };
    let mut high = validate(&a)?;
    let mut log = vec![];
    for i in 0..240 {
        let mut p = a.clone();
        let group = rng.next_u64() as usize % 4;
        for (j, w) in p.w.iter_mut().enumerate() {
            if j / 4 == group || i % 4 == 0 {
                *w += [0.2, 0.7, 2.5][i % 3] * (2. * rng.next_u64() as f64 / u64::MAX as f64 - 1.);
            }
        }
        let key = rng.next_u64() % 10000000 + 140000000;
        let old = value(&a, key)?;
        let new = value(&p, key)?;
        if new > old {
            a = p;
            let score = validate(&a)?;
            if score > high {
                high = score;
                best = a.clone();
            }
        }
        log.push((i, old, new, high, best.w));
    }
    Ok((best, json!(log)))
}
// Last phase freezes generation and scoring. A mix of ordinary and
// unreliable feedback makes the cost of reopening stable links observable.
fn calibrate(model: &Flux, net: &Reader, seed: u64) -> R<(Flux, Value)> {
    let mut rng = SplitMix64::new(771 + seed);
    let mut best = model.clone();
    let mut log = vec![];
    let mut high = i64::MIN;
    for i in 0..192 {
        let mut p = best.clone();
        if i > 0 {
            for w in &mut p.w[..4] {
                let r = rng.next_u64() as f64 / (u64::MAX as f64) * 2. - 1.;
                if i % 2 == 0 {
                    *w = 3. * r
                } else {
                    *w += 0.55 * r
                }
            }
        }
        let mut score = 0;
        for j in 0..16 {
            let c = stream(
                &p,
                net,
                seed * 100 + 501131 + j,
                [3, 5, 6, 4][j as usize % 4],
                Mode::Full,
                false,
                j % 3 != 0,
                false,
            )?;
            score += 12 * c.followup as i64 + 18 * c.online as i64
                - 4 * c.opened as i64
                - c.queries as i64;
        }
        if score > high {
            best = p;
            high = score
        }
        log.push((i, score, high, best.w));
    }
    Ok((best, json!(log)))
}
// Paired challenges where ordinary observations sometimes give a valid
// response from a different method. The student is never told which.
fn challenge(a: &Flux, net: &Reader, seed: u64) -> R<(Flux, Value)> {
    let mut best = a.clone();
    let mut rng = SplitMix64::new(231415 + seed);
    let mut high = i64::MIN;
    let mut log = vec![];
    for i in 0..96 {
        let mut p = best.clone();
        if i != 0 {
            let scale = [0.25, 1., 4., 7.][i % 4];
            for k in [6, 7, 8, 14] {
                p.w[k] += scale * (rng.next_u64() as f64 / u64::MAX as f64 * 2. - 1.);
            }
        }
        let mut value = 0;
        for j in 0..24 {
            let c = stream(
                &p,
                net,
                4130071 + seed * 100 + j,
                [3, 5, 6][j as usize % 3],
                Mode::Full,
                false,
                true,
                j % 4 != 0,
            )?;
            value += 120 * c.followup as i64 + 20 * c.online as i64 - c.queries as i64;
        }
        if value > high {
            best = p;
            high = value
        }
        log.push((i, value, high, best.w));
    }
    Ok((best, json!(log)))
}
pub(super) fn run(root: &Path, mode: &str) -> R<()> {
    let dir = root.join("H");
    fs::create_dir_all(&dir)?;
    let mut rows = vec![];
    for seed in SEEDS {
        if mode == "flux-train" {
            train(&dir, seed)?;
            continue;
        }
        let pilot = mode == "flux-pilot";
        let locked = mode == "flux-locked";
        let audit = mode == "flux-audit" || locked;
        let reference = mode == "flux-reference" || audit;
        let fresh = mode == "flux-fresh" || reference;
        let stress = mode == "flux-stress" || fresh;
        if !pilot
            && !stress
            && mode != "flux-challenge"
            && mode != "flux-adapt"
            && mode != "flux-prune"
            && mode != "flux-calibrate"
            && mode != "flux-test"
        {
            return Err("unknown flux mode".into());
        }
        let f: Fold = serde_json::from_slice(&fs::read(dir.join(format!("fold-{seed}.json")))?)?;
        let t = Trainer::load_checkpoint(dir.join(format!("state-{seed}.ckpt")))?;
        let (a, m) = Flux::unpack(&f, t.model())?;
        let net = f.compile(&m)?;
        if mode == "flux-challenge" {
            let (next, log) = challenge(&a, &net, seed)?;
            let state = next.pack(&f, &m)?;
            assert_eq!(Flux::unpack(&f, &state)?.0, next);
            assert_eq!(
                state
                    .weights()
                    .iter()
                    .map(|(_, t)| t.numel())
                    .sum::<usize>(),
                8478
            );
            Trainer::new(state, *t.config())?
                .save_checkpoint(dir.join(format!("robust-{seed}.ckpt")))?;
            save(&dir.join(format!("challenge-{seed}.json")), log)?;
            continue;
        }
        if mode == "flux-prune" {
            let mut slim = a;
            slim.w[2] = 0.;
            let state = slim.pack(&f, &m)?;
            assert_eq!(Flux::unpack(&f, &state)?.0, slim);
            Trainer::new(state, *t.config())?
                .save_checkpoint(dir.join(format!("pruned-{seed}.ckpt")))?;
            continue;
        }
        if mode == "flux-calibrate" {
            let (next, log) = calibrate(&a, &net, seed)?;
            let state = next.pack(&f, &m)?;
            assert_eq!(Flux::unpack(&f, &state)?.0, next);
            assert_eq!(
                state
                    .weights()
                    .iter()
                    .map(|(_, w)| w.numel())
                    .sum::<usize>(),
                8478
            );
            Trainer::new(state, *t.config())?
                .save_checkpoint(dir.join(format!("calibrated-{seed}.ckpt")))?;
            save(&dir.join(format!("calibration-{seed}.json")), log)?;
            continue;
        }
        if mode == "flux-adapt" {
            let (next, log) = adapt(&a, &net, seed)?;
            let state = next.pack(&f, &m)?;
            assert_eq!(Flux::unpack(&f, &state)?.0, next);
            Trainer::new(state, *t.config())?
                .save_checkpoint(dir.join(format!("adapted-{seed}.ckpt")))?;
            save(&dir.join(format!("adapt-{seed}.json")), log)?;
            continue;
        }
        Trainer::new(m, *t.config())?.save_checkpoint(dir.join(format!("fold-{seed}.ckpt")))?;
        for n in [3, 5, 8, 16, 32] {
            if pilot && n > 8 {
                continue;
            }
            for ix in 0..if pilot {
                3
            } else if locked {
                10
            } else {
                6
            } {
                let key = if locked {
                    91273061
                } else if audit {
                    87110343
                } else if fresh {
                    61987210
                } else if pilot {
                    7715011
                } else if stress {
                    70113303
                } else {
                    13005101
                } + n as u64 * 1000
                    + ix;
                let mut arms = json!({});
                for mode in [
                    Mode::Full,
                    Mode::RandomInput,
                    Mode::RandomCue,
                    Mode::IgnoreTrace,
                    Mode::EqualTrust,
                    Mode::Hold,
                    Mode::FlatEvidence,
                    Mode::Always,
                ] {
                    if reference
                        && mode != Mode::Full
                        && !(locked
                            && n <= 8
                            && matches!(
                                mode,
                                Mode::EqualTrust
                                    | Mode::Hold
                                    | Mode::RandomInput
                                    | Mode::RandomCue
                                    | Mode::FlatEvidence
                            ))
                    {
                        continue;
                    }
                    if pilot && !matches!(mode, Mode::Full | Mode::Hold | Mode::RandomInput) {
                        continue;
                    }
                    if n > 8 && matches!(mode, Mode::Always | Mode::FlatEvidence) {
                        continue;
                    }
                    arms[format!("{mode:?}")] = json!(stream(
                        &a,
                        &net,
                        key,
                        n,
                        mode,
                        true,
                        stress,
                        locked && ix % 2 == 1
                    )?);
                }
                rows.push(json!({"seed":seed,"n":n,"ix":ix,"arms":arms,"weights":a.w}));
            }
        }
    }
    if !rows.is_empty() {
        save(&root.join("stream.json"), json!(rows))?
    }
    Ok(())
}
