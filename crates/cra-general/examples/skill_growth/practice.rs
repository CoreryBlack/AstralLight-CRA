//! Rehearsal protocols from the parent experiment. Only parent-generated
//! digit and control predictions and old training cases are accessible here.
use super::*;
use cra_general::{
    cognition::neural::{self, Decision},
    rng::SplitMix64,
};
pub fn memory(t: &mut Trainer, key: u64, lr: f64) -> R<()> {
    let (w, mut b, y) = earlier::train(key, 40, true)?;
    let mut rng = SplitMix64::new(key ^ 0xce21);
    if key % 2 == 1 {
        let gap = [5, 7, 11, 15, 19, 23, 27, 31, 35, 39][earlier::pick(&mut rng, 10)];
        for _ in b.steps.len() - 8..gap {
            let i = 6 + earlier::pick(&mut rng, b.steps.len() - 6);
            let v = (0..8)
                .flat_map(|_| {
                    let [a, b, c] = [0; 3].map(|_| 15 + earlier::pick(&mut rng, 4) as u32);
                    [a, b, b, c, c]
                })
                .collect();
            b.steps.insert(i, v);
        }
    }
    t.train_events(&w.support, &b, &y, WorkingMode::Learned, lr)?;
    Ok(())
}
fn shorter(t: &mut Trainer, key: u64, lr: f64) -> R<()> {
    let (w, mut b, y) = earlier::train(key, 40, true)?;
    for col in 0..y.len() {
        let at = (0..3)
            .map(|j| 2 * j)
            .find(|&j| b.steps[j][col] == 10)
            .ok_or("missing third role")?;
        for j in at..4 {
            b.steps[j][col] = b.steps[j + 2][col];
        }
    }
    b.steps.drain(4..6);
    t.train_events(&w.support, &b, &y, WorkingMode::Learned, lr)?;
    Ok(())
}

pub fn anchors(m: &GeneralCraLm) -> R<Vec<edit::Sample>> {
    let scheme = runtime::decode(m)?;
    let mut prompts = runtime::teach(&scheme)
        .into_iter()
        .map(|r| r.0)
        .collect::<Vec<_>>();
    let rt = runtime::Runtime::load(m, scheme.clone())?;
    for id in 0..scheme.sizes.len() {
        let mut live = vec![0];
        let mut j = 0;
        while j < live.len() {
            let s = live[j];
            j += 1;
            for a in 0..10 {
                for b in 0..10 {
                    prompts.push(runtime::probe(id as u8, s, a, b));
                    let t = rt.output((id as u8, s, a, b)).ok_or("absent leaf")? / 10;
                    if !live.contains(&t) {
                        live.push(t);
                    }
                }
            }
        }
    }
    let y = runtime::next(m, &prompts)?;
    Ok(prompts.into_iter().zip(y).collect())
}
fn compare(m: &GeneralCraLm, rows: &[Decision]) -> R<Vec<Decision>> {
    let y = m.cognitive_tokens(&rows.iter().map(|d| d.cue).collect::<Vec<_>>())?;
    Ok(rows
        .iter()
        .zip(y)
        .filter(|(d, y)| d.token != *y)
        .map(|(d, _)| *d)
        .collect())
}
pub fn fit(src: &Path, out: &Path, seed: u64) -> R<()> {
    let mut t = Trainer::load_checkpoint(parent(seed))?;
    let data: Value =
        serde_json::from_slice(&fs::read(src.join(format!("discovery-{seed}.json")))?)?;
    let (rows, questions) = grow::lesson(t.model(), &data)?;
    let tree = neural::consolidate(&cra_general::cognition::Catalog::new(
        serde_json::from_value(data["bodies"].clone())?,
    )?)?;
    let split = tree.len() + 12;
    let anchors = anchors(t.model())?;
    let old = read("history")?;
    let recent = Pool::new(&train::recent(seed)?)?;
    let assoc =
        association::Trajectories::new(&experience::Experience::collect(t.model(), &old)?.pairs)?;
    let (base, _) = edit::discover(t.model(), &old)?;
    let (mut views, _) = context::variations(&base, true);
    views.extend(base);
    let mut rng = SplitMix64::new(0xabc001 + seed);
    let mut log = vec![];
    let mut review = learner::Review::measure(t.model(), &old)?.0;
    let n = 14400;
    let mut missed = vec![];
    let mut streak = 0;
    for i in 0..=n {
        if i % 200 == 0 {
            let misses;
            (review, misses) = learner::Review::measure(t.model(), &old)?;
            let y = runtime::next(
                t.model(),
                &anchors.iter().map(|q| q.0.clone()).collect::<Vec<_>>(),
            )?;
            let old_bad = y.iter().zip(&anchors).filter(|(v, a)| **v != a.1).count();
            missed = compare(t.model(), &rows)?;
            let code = missed.iter().filter(|r| r.cue[0] == 26).count();
            log.push(json!([
                t.step_count(),
                code,
                missed.len() - code,
                old_bad,
                misses
            ]));
            if i % 1200 == 0 {
                eprintln!(
                    "{seed} {i} code {code}, graph {}, old cells {old_bad}, history {misses}",
                    missed.len() - code
                );
            }
            if old_bad + missed.len() + misses == 0 {
                streak += 1;
            } else {
                streak = 0;
            }
            if streak == 3 || i == n {
                break;
            }
        }
        let lr = 0.00049 * (1. - 0.96 * i as f64 / n as f64);
        match i % 16 {
            1 | 5 | 9 | 13 => {
                train::practice(&mut t, &anchors, &mut rng, lr)?;
            }
            3 | 7 | 11 => {
                review.update(&mut t, &mut rng, lr, i % 16 == 3)?;
            }
            15 => match i / 16 % 3 {
                0 => {
                    recent.update(&mut t, &mut rng, lr)?;
                }
                1 => {
                    assoc.update(&mut t, &mut rng, lr)?;
                }
                _ => {
                    train::practice(&mut t, &views, &mut rng, lr)?;
                }
            },
            _ => {
                let source = if i % 4 == 0 {
                    &rows[..split]
                } else {
                    &rows[split..]
                };
                let batch = (0..32)
                    .map(|j| {
                        let src = if i % 16 == 14 && j < 8 && !missed.is_empty() {
                            &missed[..]
                        } else {
                            source
                        };
                        src[earlier::pick(&mut rng, src.len())]
                    })
                    .collect::<Vec<_>>();
                t.rehearse_cognition(&batch, lr)?;
            }
        }
        if i % 8 == 7 {
            let key = 0x9050_0000 + i as u64 / 8;
            if i % 16 == 7 {
                shorter(&mut t, key, lr)?;
            } else {
                memory(&mut t, key, lr)?;
            }
        }
    }
    assert_eq!(weights(&t), 8478);
    t.save_checkpoint(out.join(format!("grown-{seed}.ckpt")))?;
    save(
        &out.join(format!("grown-{seed}.json")),
        &json!({"seed":seed,"log":log,"parameters":weights(&t),"steps":t.step_count(),"queries":questions,"tree":tree.len(),"keys":rows.len(),"anchors":anchors.len(),"wrong":missed.iter().map(|d|json!([d.cue,d.token])).collect::<Vec<_>>() }),
    )
}

use std::collections::BTreeSet;
fn trajectories(m: &GeneralCraLm, old: &[Example], filtered: bool) -> R<association::Trajectories> {
    let history = experience::Experience::collect(m, old)?;
    let mut forms = BTreeSet::new();
    let mut pairs = vec![];
    for e in old {
        let src = experience::Record::parse(&format!("{}{}", e.prompt, e.answer))?;
        if forms.insert(src.prefix()) {
            for (p, _) in association::decode(m, &src)? {
                let (confirm, conflict) = history.check(&src, &p);
                if if filtered {
                    confirm >= 2 && conflict == 0
                } else {
                    src.render(&p).is_some()
                } {
                    pairs.push((src.prefix(), p));
                }
            }
        }
    }
    association::Trajectories::new(&pairs)
}

pub fn retain(src: &Path, out: &Path, seed: u64) -> R<()> {
    let original = Trainer::load_checkpoint(parent(seed))?;
    let mut t = Trainer::load_checkpoint(src.join(format!("train/grown-{seed}.ckpt")))?;
    let data: Value = serde_json::from_slice(&fs::read(
        src.join(format!("discovery/discovery-{seed}.json")),
    )?)?;
    let (rows, _) = grow::lesson(original.model(), &data)?;
    let anchors = anchors(original.model())?;
    let old = read("history")?;
    let recent = Pool::new(&train::recent(seed)?)?;
    let assoc = trajectories(original.model(), &old, true)?;
    let mut rng = SplitMix64::new(0xabc221 + seed);
    let mut log = vec![];
    let mut review = learner::Review::measure(t.model(), &old)?.0;
    let n = 22400;
    let mut missed = vec![];
    let mut old_bad = vec![];
    let mut streak = 0;
    for i in 0..=n {
        if i % 200 == 0 {
            let misses;
            (review, misses) = learner::Review::measure(t.model(), &old)?;
            let y = runtime::next(
                t.model(),
                &anchors.iter().map(|q| q.0.clone()).collect::<Vec<_>>(),
            )?;
            old_bad = y
                .iter()
                .zip(&anchors)
                .filter(|(v, a)| **v != a.1)
                .map(|(_, a)| a.clone())
                .collect();
            missed = compare(t.model(), &rows)?;
            log.push(json!([t.step_count(), missed.len(), old_bad.len(), misses]));
            if i % 1600 == 0 {
                eprintln!(
                    "retain {seed} {i} errors {} {} {misses}",
                    missed.len(),
                    old_bad.len()
                );
            }
            if old_bad.len() + missed.len() + misses == 0 {
                streak += 1;
            } else {
                streak = 0;
            }
            if streak == 3 || i == n {
                break;
            }
        }
        let lr = 0.00032 * (1. - 0.96 * i as f64 / n as f64);
        match i % 16 {
            1 | 5 | 9 | 13 => {
                train::practice(
                    &mut t,
                    if i % 32 == 5 && !old_bad.is_empty() {
                        &old_bad
                    } else {
                        &anchors
                    },
                    &mut rng,
                    lr,
                )?;
            }
            2 | 6 | 10 | 14 => {
                let batch = (0..32)
                    .map(|j| {
                        let src = if i % 16 == 14 && j < 6 && !missed.is_empty() {
                            &missed
                        } else {
                            &rows
                        };
                        src[earlier::pick(&mut rng, src.len())]
                    })
                    .collect::<Vec<_>>();
                t.rehearse_cognition(&batch, lr)?;
            }
            7 => {
                recent.update(&mut t, &mut rng, lr)?;
            }
            15 => {
                assoc.update(&mut t, &mut rng, lr)?;
            }
            _ => {
                review.update(&mut t, &mut rng, lr, i % 16 == 4)?;
            }
        }
        if i % 4 == 3 {
            let key = 0x9070_0000 + i as u64 / 4;
            if i % 8 == 3 {
                shorter(&mut t, key, lr)?;
            } else {
                memory(&mut t, key, lr)?;
            }
        }
    }
    assert_eq!(weights(&t), 8478);
    t.save_checkpoint(out.join(format!("grown-{seed}.ckpt")))?;
    save(
        &out.join(format!("grown-{seed}.json")),
        &json!({"seed":seed,"log":log,"parameters":weights(&t),"steps":t.step_count(),"wrong":missed.iter().map(|d|json!([d.cue,d.token])).collect::<Vec<_>>() }),
    )
}

fn close_training_errors(
    t: &mut Trainer,
    old: &[Example],
    anchors: &[edit::Sample],
    rows: &[Decision],
    rng: &mut SplitMix64,
) -> R<Vec<Value>> {
    let prompts = anchors.iter().map(|q| q.0.clone()).collect::<Vec<_>>();
    let qs = old.iter().map(|e| e.prompt.as_str()).collect::<Vec<_>>();
    let mut close = vec![];
    for i in 0..=160 {
        let y = runtime::next(t.model(), &prompts)?;
        let bad = y
            .iter()
            .zip(anchors)
            .filter(|(v, a)| **v != a.1)
            .map(|(_, a)| a.clone())
            .collect::<Vec<_>>();
        let lost = compare(t.model(), rows)?;
        let replies = generate(t.model(), &qs, WorkingMode::Learned)?;
        let missed = old
            .iter()
            .zip(&replies)
            .filter(|(q, y)| q.answer != **y)
            .map(|(q, _)| q.clone())
            .collect::<Vec<_>>();
        close.push(json!([t.step_count(), lost.len(), bad.len(), missed.len()]));
        if missed.len() + bad.len() + lost.len() == 0 || i == 160 {
            break;
        }
        let pool = Pool::new(&missed)?;
        for _ in 0..4 {
            if !missed.is_empty() {
                pool.update(t, rng, 0.000018)?;
            }
            if !bad.is_empty() {
                train::practice(t, &bad, rng, 0.000018)?;
            }
            if !lost.is_empty() {
                t.rehearse_cognition(&lost, 0.000018)?;
            }
        }
    }
    Ok(close)
}

// Preserve diversity in the old network's relation proposals. A continuation
// rehearsed here is a previous prediction and never a new verified method.
pub fn stabilize(src: &Path, out: &Path, seed: u64) -> R<()> {
    let original = Trainer::load_checkpoint(parent(seed))?;
    let mut t = Trainer::load_checkpoint(src.join(format!("retain/grown-{seed}.ckpt")))?;
    let data: Value = serde_json::from_slice(&fs::read(
        src.join(format!("discovery/discovery-{seed}.json")),
    )?)?;
    let (rows, _) = grow::lesson(original.model(), &data)?;
    let anchors = anchors(original.model())?;
    let old = read("history")?;
    let recent = Pool::new(&train::recent(seed)?)?;
    let support = trajectories(original.model(), &old, true)?;
    let archive = trajectories(original.model(), &old, false)?;
    let mut rng = SplitMix64::new(0xabc321 + seed);
    let mut log = vec![];
    let mut review = learner::Review::measure(t.model(), &old)?.0;
    let n = 8000;
    for i in 0..n {
        if i % 200 == 0 {
            let misses;
            (review, misses) = learner::Review::measure(t.model(), &old)?;
            log.push(json!([
                t.step_count(),
                compare(t.model(), &rows)?.len(),
                misses
            ]));
        }
        let lr = 0.00022 * (1. - 0.96 * i as f64 / n as f64);
        match i % 16 {
            1 | 5 | 9 => {
                train::practice(&mut t, &anchors, &mut rng, lr)?;
            }
            2 | 6 | 10 => {
                let batch = (0..32)
                    .map(|_| rows[earlier::pick(&mut rng, rows.len())])
                    .collect::<Vec<_>>();
                t.rehearse_cognition(&batch, lr)?;
            }
            7 => {
                recent.update(&mut t, &mut rng, lr)?;
            }
            11 | 15 => {
                support.update(&mut t, &mut rng, lr)?;
            }
            3 | 13 | 14 => {
                archive.update(&mut t, &mut rng, lr)?;
            }
            _ => {
                review.update(&mut t, &mut rng, lr, i % 16 == 4)?;
            }
        }
        let key = 0x9080_0000 + i as u64;
        if i % 4 != 3 {
            shorter(&mut t, key, lr)?;
        } else {
            memory(&mut t, key, lr)?;
        }
    }
    let close = close_training_errors(&mut t, &old, &anchors, &rows, &mut rng)?;
    assert_eq!(weights(&t), 8478);
    eprintln!("stabilize {seed} {:?}", close.last());
    t.save_checkpoint(out.join(format!("grown-{seed}.ckpt")))?;
    save(
        &out.join(format!("grown-{seed}.json")),
        &json!({"seed":seed,"log":log,"parameters":weights(&t),"steps":t.step_count(),"close":close}),
    )
}

// An old relation can disappear from a beam despite perfect top-1 recall of
// its source. Rehearse the original alternatives on old teaching prompts,
// without access to their held-out consequences.
pub fn preserve(src: &Path, out: &Path, seed: u64, confirmed: bool) -> R<()> {
    let stage = if confirmed { "preserve" } else { "stabilize" };
    let original = Trainer::load_checkpoint(parent(seed))?;
    let mut t = Trainer::load_checkpoint(src.join(format!("{stage}/grown-{seed}.ckpt")))?;
    let data: Value = serde_json::from_slice(&fs::read(
        src.join(format!("discovery/discovery-{seed}.json")),
    )?)?;
    let (rows, _) = grow::lesson(original.model(), &data)?;
    let anchors = anchors(original.model())?;
    let prompts = anchors.iter().map(|q| q.0.clone()).collect::<Vec<_>>();
    let old = read("history")?;
    let examples = train::recent(seed)?;
    let recent = Pool::new(&examples)?;
    let mut seen = BTreeSet::new();
    let history = experience::Experience::collect(original.model(), &old)?;
    let mut sources = vec![];
    let mut all = vec![];
    for e in read("lesson-a")?.iter().chain(&read("lesson-b")?) {
        let s = experience::Record::parse(&format!("{}{}", e.prompt, e.answer))?;
        if !seen.insert(s.prefix()) {
            continue;
        }
        let mut beam = association::decode(original.model(), &s)?;
        if confirmed {
            beam.retain(|(p, _)| {
                let (yes, no) = history.check(&s, p);
                yes >= 2 && no == 0
            });
            for (prefix, p) in &history.pairs {
                if *prefix == s.prefix() && !beam.iter().any(|(k, _)| k == p) {
                    let (yes, no) = history.check(&s, p);
                    if yes >= 2 && no == 0 {
                        beam.push((p.clone(), 0.));
                    }
                }
            }
        }
        for (p, _) in &beam {
            all.push((s.prefix(), p.clone()));
        }
        sources.push((s, beam));
    }
    let archive = association::Trajectories::new(&all)?;
    let mut rng = SplitMix64::new(0xabb981 + seed + u64::from(confirmed));
    let mut log = vec![];
    let mut review = learner::Review::measure(t.model(), &old)?.0;
    let mut missing = None;
    let mut streak = 0;
    let n = if confirmed { 3200 } else { 4800 };
    for i in 0..=n {
        if i % 100 == 0 {
            let mut absent = vec![];
            for (s, prior) in &sources {
                let beam = association::decode(t.model(), s)?;
                for (p, _) in prior {
                    if !beam.iter().any(|(q, _)| q == p) {
                        absent.push((s.prefix(), p.clone()));
                    }
                }
            }
            let misses;
            (review, misses) = learner::Review::measure(t.model(), &old)?;
            let new = compare(t.model(), &rows)?.len();
            let bad = runtime::next(t.model(), &prompts)?
                .iter()
                .zip(&anchors)
                .filter(|(v, a)| **v != a.1)
                .count();
            let q = examples
                .iter()
                .map(|e| e.prompt.as_str())
                .collect::<Vec<_>>();
            let rec = generate(t.model(), &q, WorkingMode::Learned)?
                .iter()
                .zip(&examples)
                .filter(|(y, x)| **y != x.answer)
                .count();
            log.push(json!([t.step_count(), new, bad, misses, rec, absent.len()]));
            if absent.is_empty() && new + bad + misses + rec == 0 {
                streak += 1;
            } else {
                streak = 0;
            }
            if (streak == 3 && (!confirmed || i >= 1200)) || i == n {
                break;
            }
            missing = if absent.is_empty() {
                None
            } else {
                Some(association::Trajectories::new(&absent)?)
            };
        }
        let lr = 0.00015 * (1. - 0.96 * i as f64 / n as f64);
        match i % 16 {
            1 | 5 => {
                train::practice(&mut t, &anchors, &mut rng, lr)?;
            }
            2 | 6 => {
                let batch = (0..32)
                    .map(|_| rows[earlier::pick(&mut rng, rows.len())])
                    .collect::<Vec<_>>();
                t.rehearse_cognition(&batch, lr)?;
            }
            7 | 15 => {
                recent.update(&mut t, &mut rng, lr)?;
            }
            11 => {
                missing
                    .as_ref()
                    .unwrap_or(&archive)
                    .update(&mut t, &mut rng, lr)?;
            }
            3 | 9 | 10 | 13 | 14 => {
                archive.update(&mut t, &mut rng, lr)?;
            }
            _ => {
                review.update(&mut t, &mut rng, lr, i % 16 == 4)?;
            }
        }
        if i % 4 == 3 {
            let key = 0x9090_0000 + u64::from(confirmed) * 0x10000 + i as u64 / 4;
            if i % 8 == 3 {
                shorter(&mut t, key, lr)?;
            } else {
                memory(&mut t, key, lr)?;
            }
        }
    }
    assert_eq!(weights(&t), 8478);
    let mut seal = vec![];
    if confirmed {
        let mut cases = old.clone();
        cases.extend(examples);
        seal = close_training_errors(&mut t, &cases, &anchors, &rows, &mut rng)?;
    }
    eprintln!("preserve {seed} {:?} {:?}", log.last(), seal.last());
    t.save_checkpoint(out.join(format!("grown-{seed}.ckpt")))?;
    let mut report = json!({"seed":seed,"log":log,"parameters":weights(&t),"steps":t.step_count(),"beam_size":all.len()});
    if confirmed {
        report["seal"] = json!(seal);
    }
    save(&out.join(format!("grown-{seed}.json")), &report)
}
