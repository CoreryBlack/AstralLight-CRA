use super::*;
use cra_general::rng::SplitMix64;
use induce::Lesson;
use protocol::Scheme;
use runtime::{next, probe};
pub fn discover(dir: &Path) -> R<()> {
    let (fit, hold) = feedback::course();
    let (learned, audit) = induce::derive(&fit, &hold)?;
    eprintln!(
        "states {:?}, routes {}",
        learned.scheme.sizes,
        learned.scheme.routes.len()
    );
    save(&dir.join("lesson.json"), &json!(learned))?;
    save(&dir.join("audit.json"), &audit)
}
pub fn samples(data: &Lesson) -> Vec<edit::Sample> {
    data.targets
        .iter()
        .enumerate()
        .flat_map(|(k, table)| {
            table
                .iter()
                .map(move |&(s, x, y, d, t)| (probe(k as u8, s, x, y), i64::from(d + 10 * t)))
        })
        .collect()
}
pub fn replay_actions(seed: u64, t: &Trainer, old: &[Example]) -> R<Vec<Vec<edit::Sample>>> {
    let (base, _) = edit::discover(t.model(), old)?;
    let (var, _) = context::variations(&base, true);
    let mut class = vec![];
    let rows: Value = serde_json::from_slice(&fs::read(format!(
        "{ROOT}/cra-method-learning-v1/final/lexical-{seed}.json"
    ))?)?;
    let known = old
        .iter()
        .map(|x| (x.prompt.trim_end_matches('='), x.answer.clone()))
        .collect::<std::collections::BTreeMap<_, _>>();
    for entry in rows["accepted"]
        .as_array()
        .ok_or("missing previous history")?
    {
        let (world, text, start, n, l, r): (String, String, usize, usize, usize, usize) =
            serde_json::from_value(entry.clone())?;
        let mut w = edit::lex(&text);
        let key = context::mode(&world)?;
        for i in 0..w.len() {
            class.push((
                edit::view(&w, i, key),
                if i == start {
                    context::action(n, l, r)
                } else {
                    edit::SKIP
                } as i64,
            ));
        }
        let val = known[w[start..start + n].concat().as_str()].clone();
        w.splice(start - l..start + n + r, [val]);
        for i in 0..w.len() {
            class.push((
                edit::view(&w, i, key),
                if i == 0 {
                    context::action(w.len(), 0, 0)
                } else {
                    edit::SKIP
                } as i64,
            ));
        }
    }
    Ok(vec![base, var, class])
}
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
pub fn fit(input: &Path, out: &Path, arm: &str, seed: u64) -> R<()> {
    let mut t = Trainer::load_checkpoint(parent(seed))?;
    assert_eq!((weights(&t), t.step_count()), (8478, 45950));
    let lesson: Lesson = serde_json::from_slice(&fs::read(input.join("lesson.json"))?)?;
    let old = read("history")?;
    let recent = Pool::new(&train::recent(seed)?)?;
    let facts = Pool::new(&old)?;
    let actions = replay_actions(seed, &t, &old)?;
    let links =
        association::Trajectories::new(&experience::Experience::collect(t.model(), &old)?.pairs)?;
    let clean = samples(&lesson);
    let mut demo = clean.clone();
    if arm == "shuffle" {
        let mut r = SplitMix64::new(seed + 0x8103);
        for i in (1..demo.len()).rev() {
            let j = earlier::pick(&mut r, i + 1);
            let v = demo[i].1;
            demo[i].1 = demo[j].1;
            demo[j].1 = v;
        }
    } else if arm != "learn" {
        return Err("unknown condition".into());
    }
    let [mut focus, mut hist, mut control, mut prior, mut rel] =
        [0x8111, 0x8112, 0x8113, 0x8114, 0x8115].map(|x| SplitMix64::new(seed + x));
    let mut log = vec![];
    let mut cost = 0.;
    let n = 16000;
    for i in 0..n {
        let lr = 0.00065 * (1. - 0.9 * i as f64 / n as f64);
        match i % 16 {
            1 | 5 | 9 | 13 => {
                facts.update(&mut t, &mut hist, lr)?;
            }
            3 => {
                recent.update(&mut t, &mut prior, lr)?;
            }
            7 => {
                links.update(&mut t, &mut rel, lr)?;
            }
            11 | 15 => {
                let j = if i % 16 == 11 { (i / 16) % 2 } else { 2 };
                train::practice(&mut t, &actions[j], &mut control, lr)?;
            }
            _ => cost += train::practice(&mut t, &demo, &mut focus, lr)?,
        }
        if i % 8 == 7 {
            memory(&mut t, 0x8510_0000 + i as u64 / 8, lr)?;
        }
        if i % 1600 == 1599 {
            let got = next(
                t.model(),
                &clean.iter().map(|r| r.0.clone()).collect::<Vec<_>>(),
            )?;
            let hits = got.iter().zip(&clean).filter(|(y, q)| **y == q.1).count();
            eprintln!(
                "{arm} {seed} {} {hits}/{} {:.4}",
                i + 1,
                clean.len(),
                cost / 800.
            );
            log.push(json!([t.step_count(), hits, cost / 800.]));
            cost = 0.;
        }
    }
    let stem = format!("{arm}-{seed}");
    t.save_checkpoint(out.join(format!("{stem}.ckpt")))?;
    let scheme: &Scheme = &lesson.scheme;
    save(
        &out.join(format!("{stem}.json")),
        &json!({"seed":seed,"parameters":weights(&t),"steps":t.step_count(),"log":log,"scheme":scheme}),
    )
}

use super::runtime::{self, Runtime};
use std::collections::BTreeSet;
// Same model makes complete attempts. Revisit only local disagreements on
// failed episodes, never use a test answer to select any target.
fn failures(
    rt: &Runtime,
    data: &Lesson,
    trials: &[induce::Episode],
) -> (Vec<edit::Sample>, usize, usize) {
    let mut wrong = BTreeSet::new();
    let mut n = 0;
    let mut correct = 0;
    for e in trials {
        if !data.scheme.routes.iter().any(|r| r.key.0 == e.op) {
            continue;
        }
        let mut conflicts = vec![];
        let predicted = rt.predict(&e.a, e.op, &e.b, |(id, s, x, y), v| {
            if let Some(&(_, _, _, d, t)) =
                data.targets[id as usize].get(100 * s as usize + 10 * x as usize + y as usize)
            {
                if v != d + 10 * t {
                    conflicts.push((probe(id, s, x, y), (d + 10 * t) as i64));
                }
            }
        });
        n += 1;
        if predicted.as_ref() == Some(&e.y) {
            correct += 1;
        } else {
            wrong.extend(conflicts);
        }
    }
    (wrong.into_iter().collect(), correct, n)
}

pub fn refine(course: &Path, start: &Path, out: &Path, seed: u64) -> R<()> {
    let data: Lesson = serde_json::from_slice(&fs::read(course.join("lesson.json"))?)?;
    let mut t = Trainer::load_checkpoint(start.join(format!("learn-{seed}.ckpt")))?;
    assert_eq!((weights(&t), t.step_count()), (8478, 63950));
    let old = read("history")?;
    let recent = Pool::new(&train::recent(seed)?)?;
    let facts = Pool::new(&old)?;
    let actions = replay_actions(seed, &t, &old)?;
    let links =
        association::Trajectories::new(&experience::Experience::collect(t.model(), &old)?.pairs)?;
    let all = samples(&data);
    let headers = runtime::teach(&data.scheme);
    let episodes = feedback::course().0;
    let [
        mut focus,
        mut hist,
        mut control,
        mut prior,
        mut rel,
        mut cfg,
    ] = [0x9111, 0x9112, 0x9113, 0x9114, 0x9115, 0x9116].map(|x| SplitMix64::new(seed + x));
    let mut log = vec![];
    let mut active = vec![];
    let n = 19200;
    for i in 0..=n {
        if i % 400 == 0 {
            let rt = Runtime::load(t.model(), data.scheme.clone())?;
            let start = ((i / 400) % 18) * 16000;
            let (bad, hits, count) = failures(&rt, &data, &episodes[start..start + 16000]);
            let mistakes = bad.len();
            active = bad;
            let wrong = |rows: &[edit::Sample]| -> R<usize> {
                let y = next(
                    t.model(),
                    &rows.iter().map(|x| x.0.clone()).collect::<Vec<_>>(),
                )?;
                Ok(y.iter().zip(rows).filter(|(y, r)| **y != r.1).count())
            };
            let (a, b) = (wrong(&all)?, wrong(&headers)?);
            log.push(json!([t.step_count(), hits, count, mistakes, a, b]));
            if i % 1600 == 0 {
                eprintln!("refine {seed} {i}: {hits}/{count} (errors {a} + {b})");
            }
        }
        if i == n {
            break;
        }
        let lr = 0.00042 * (1. - 0.92 * i as f64 / n as f64);
        match i % 16 {
            1 | 5 | 9 | 13 => {
                facts.update(&mut t, &mut hist, lr)?;
            }
            3 => {
                recent.update(&mut t, &mut prior, lr)?;
            }
            7 => {
                links.update(&mut t, &mut rel, lr)?;
            }
            11 | 15 => {
                let j = if i % 16 == 11 { (i / 16) % 2 } else { 2 };
                train::practice(&mut t, &actions[j], &mut control, lr)?;
            }
            6 | 14 => {
                train::practice(&mut t, &headers, &mut cfg, lr)?;
            }
            10 if !active.is_empty() => {
                train::practice(&mut t, &active, &mut focus, lr)?;
            }
            _ => {
                train::practice(&mut t, &all, &mut focus, lr)?;
            }
        }
        if i % 8 == 7 {
            memory(&mut t, 0x8710_0000 + i as u64 / 8, lr)?;
        }
    }
    t.save_checkpoint(out.join(format!("refined-{seed}.ckpt")))?;
    save(
        &out.join(format!("refined-{seed}.json")),
        &json!({"seed":seed,"steps":t.step_count(),"log":log,"parameters":weights(&t)}),
    )
}

// Retain the older individual's responses on anonymous prompts. Numerical
// values are never attached to the replay of its alternative continuations.
fn archive(m: &GeneralCraLm, old: &[Example]) -> R<association::Trajectories> {
    let mut forms = BTreeSet::new();
    let mut pairs = vec![];
    for e in old {
        let src = experience::Record::parse(&format!("{}{}", e.prompt, e.answer))?;
        if forms.insert(src.prefix()) {
            for (p, _) in association::decode(m, &src)? {
                if src.render(&p).is_some() {
                    pairs.push((src.prefix(), p));
                }
            }
        }
    }
    association::Trajectories::new(&pairs)
}
// Probe longer editor contexts with generic glyphs. Only its own earlier
// choices are available here, no numerical values, order labels or grades.
fn prior_edits(m: &GeneralCraLm) -> R<Vec<edit::Sample>> {
    let mut inputs = BTreeSet::new();
    for i in 0..256 {
        let mut w = vec![String::from("a")];
        for j in 0..4 {
            w.push(["+", "-", "*", "/"][(i >> (2 * j)) & 3].into());
            w.push(String::from("b"));
            for k in 0..w.len() {
                inputs.insert(edit::view(&w, k, edit::MODE));
            }
        }
    }
    let x = inputs.into_iter().collect::<Vec<_>>();
    let y = next(m, &x)?;
    Ok(x.into_iter().zip(y).collect())
}
pub fn protect(dir: &Path, out: &Path, seed: u64) -> R<()> {
    let data: Lesson = serde_json::from_slice(&fs::read(dir.join("course/lesson.json"))?)?;
    let mut t = Trainer::load_checkpoint(dir.join(format!("refined/refined-{seed}.ckpt")))?;
    assert_eq!((weights(&t), t.step_count()), (8478, 85550));
    let base = Trainer::load_checkpoint(parent(seed))?;
    let old = read("history")?;
    let recent = Pool::new(&train::recent(seed)?)?;
    let actions = replay_actions(seed, &base, &old)?;
    let archive = archive(base.model(), &old)?;
    let views = prior_edits(base.model())?;
    let links = association::Trajectories::new(
        &experience::Experience::collect(base.model(), &old)?.pairs,
    )?;
    let all = samples(&data);
    let headers = runtime::teach(&data.scheme);
    let mut log = vec![];
    let mut r = SplitMix64::new(0x9345 + seed);
    let n = 14400;
    let mut review = learner::Review::measure(t.model(), &old)?.0;
    for i in 0..=n {
        if i % 200 == 0 {
            let misses;
            (review, misses) = learner::Review::measure(t.model(), &old)?;
            let errors = |rows: &[edit::Sample]| -> R<usize> {
                let y = next(
                    t.model(),
                    &rows.iter().map(|e| e.0.clone()).collect::<Vec<_>>(),
                )?;
                Ok(y.iter().zip(rows).filter(|(a, b)| **a != b.1).count())
            };
            let (a, b, c) = (errors(&all)?, errors(&headers)?, errors(&views)?);
            if i % 1600 == 0 {
                eprintln!("protect {seed} {i}: errors {misses} + {a} + {b} + {c}");
            }
            log.push(json!([t.step_count(), misses, a, b, c]));
        }
        if i == n {
            break;
        }
        let lr = 0.00024 * (1. - 0.94 * i as f64 / n as f64);
        match i % 16 {
            0 | 4 | 8 | 12 => {
                review.update(&mut t, &mut r, lr, i % 16 == 4)?;
            }
            1 | 5 | 9 | 13 => {
                train::practice(&mut t, &all, &mut r, lr)?;
            }
            2 => {
                links.update(&mut t, &mut r, lr)?;
            }
            3 => {
                recent.update(&mut t, &mut r, lr)?;
            }
            6 | 14 => {
                archive.update(&mut t, &mut r, lr)?;
            }
            7 => {
                train::practice(&mut t, &views, &mut r, lr)?;
            }
            10 => {
                train::practice(&mut t, &headers, &mut r, lr)?;
            }
            _ => {
                train::practice(
                    &mut t,
                    &actions[if i % 16 == 11 { (i / 16) % 2 } else { 2 }],
                    &mut r,
                    lr,
                )?;
            }
        }
        if i % 4 == 3 {
            memory(&mut t, 0x8910_0000 + i as u64 / 4, lr)?;
        }
    }
    t.save_checkpoint(out.join(format!("protected-{seed}.ckpt")))?;
    save(
        &out.join(format!("protected-{seed}.json")),
        &json!({"seed":seed,"steps":t.step_count(),"log":log,"parameters":weights(&t)}),
    )
}

// Replay only the previous individual's own anonymous continuations that
// survived independent observations. No probe inputs are visible here.
fn corroborated(m: &GeneralCraLm, old: &[Example]) -> R<association::Trajectories> {
    let history = experience::Experience::collect(m, old)?;
    let mut forms = BTreeSet::new();
    let mut pairs = vec![];
    for e in old {
        let src = experience::Record::parse(&format!("{}{}", e.prompt, e.answer))?;
        if forms.insert(src.prefix()) {
            for (p, _) in association::decode(m, &src)? {
                let (confirm, conflict) = history.check(&src, &p);
                if confirm >= 2 && conflict == 0 {
                    pairs.push((src.prefix(), p));
                }
            }
        }
    }
    association::Trajectories::new(&pairs)
}
pub fn balance(dir: &Path, out: &Path, seed: u64) -> R<()> {
    let data: Lesson = serde_json::from_slice(&fs::read(dir.join("course/lesson.json"))?)?;
    let mut t = Trainer::load_checkpoint(dir.join(format!("protected/protected-{seed}.ckpt")))?;
    assert_eq!((weights(&t), t.step_count()), (8478, 103550));
    let base = Trainer::load_checkpoint(parent(seed))?;
    let old = read("history")?;
    let recent = Pool::new(&train::recent(seed)?)?;
    let actions = replay_actions(seed, &base, &old)?;
    let selected = corroborated(base.model(), &old)?;
    let views = prior_edits(base.model())?;
    let links = association::Trajectories::new(
        &experience::Experience::collect(base.model(), &old)?.pairs,
    )?;
    let mut all = samples(&data);
    all.extend(runtime::teach(&data.scheme));
    let mut log = vec![];
    let mut r = SplitMix64::new(0x9845 + seed);
    let n = 9600;
    let mut review = learner::Review::measure(t.model(), &old)?.0;
    let mut good = 0;
    for i in 0..=n {
        if i % 100 == 0 {
            let misses;
            (review, misses) = learner::Review::measure(t.model(), &old)?;
            let y = next(
                t.model(),
                &all.iter().map(|e| e.0.clone()).collect::<Vec<_>>(),
            )?;
            let errors = y.iter().zip(&all).filter(|(a, b)| **a != b.1).count();
            if i % 800 == 0 {
                eprintln!("balance {seed} {i}: errors {misses} + {errors}");
            }
            log.push(json!([t.step_count(), misses, errors]));
            if misses + errors == 0 {
                good += 1;
            } else {
                good = 0;
            }
            if i >= 6400 && good >= 3 {
                break;
            }
        }
        if i == n {
            break;
        }
        let lr = 0.00013 * (1. - 0.95 * i as f64 / n as f64);
        match i % 16 {
            0 | 4 | 8 | 12 | 15 => {
                review.update(&mut t, &mut r, lr, i % 16 == 4)?;
            }
            1 | 5 | 9 | 13 => {
                train::practice(&mut t, &all, &mut r, lr)?;
            }
            2 => {
                links.update(&mut t, &mut r, lr)?;
            }
            3 => {
                recent.update(&mut t, &mut r, lr)?;
            }
            6 | 14 => {
                selected.update(&mut t, &mut r, lr)?;
            }
            7 | 11 => {
                train::practice(&mut t, &views, &mut r, lr)?;
            }
            _ => {
                train::practice(&mut t, &actions[(i / 16) % 3], &mut r, lr)?;
            }
        }
        if i % 2 == 1 {
            memory(&mut t, 0x8b10_0000 + i as u64 / 2, lr)?;
        }
    }
    t.save_checkpoint(out.join(format!("balanced-{seed}.ckpt")))?;
    save(
        &out.join(format!("balanced-{seed}.json")),
        &json!({"seed":seed,"steps":t.step_count(),"log":log,"parameters":weights(&t)}),
    )
}

// Only historical training mistakes can trigger more updates. The stopping
// rule cannot see any fresh questions, chain tests or memory worlds.
pub fn finish(dir: &Path, out: &Path, seed: u64) -> R<()> {
    let t = Trainer::load_checkpoint(dir.join(format!("balanced/balanced-{seed}.ckpt")))?;
    close_history(dir, out, seed, t, "final")
}
fn close_history(dir: &Path, out: &Path, seed: u64, mut t: Trainer, stage: &str) -> R<()> {
    let lesson: Lesson = serde_json::from_slice(&fs::read(dir.join("course/lesson.json"))?)?;
    let mut all = samples(&lesson);
    all.extend(runtime::teach(&lesson.scheme));
    let prompts = all.iter().map(|s| s.0.clone()).collect::<Vec<_>>();
    let old = read("history")?;
    let qs = old.iter().map(|e| e.prompt.as_str()).collect::<Vec<_>>();
    let mut r = SplitMix64::new(0x9955 + seed);
    let mut log = vec![];
    for i in 0..=160 {
        let replies = generate(t.model(), &qs, WorkingMode::Learned)?;
        let missed = old
            .iter()
            .zip(&replies)
            .filter(|(q, y)| q.answer != **y)
            .map(|(q, _)| q.clone())
            .collect::<Vec<_>>();
        let ys = next(t.model(), &prompts)?;
        let local = all
            .iter()
            .zip(ys)
            .filter(|(q, y)| q.1 != *y)
            .map(|(q, _)| q.clone())
            .collect::<Vec<_>>();
        log.push(json!([
            t.step_count(),
            missed.iter().map(|e| e.prompt.as_str()).collect::<Vec<_>>(),
            local.len()
        ]));
        if (missed.is_empty() && local.is_empty()) || i == 160 {
            eprintln!(
                "finish {seed} {} misses {} + {}",
                t.step_count(),
                missed.len(),
                local.len()
            );
            break;
        }
        let pool = Pool::new(&missed)?;
        for _ in 0..4 {
            if !missed.is_empty() {
                pool.update(&mut t, &mut r, 0.000018)?;
            }
            if !local.is_empty() {
                train::practice(&mut t, &local, &mut r, 0.000018)?;
            }
        }
    }
    t.save_checkpoint(out.join(format!("{stage}-{seed}.ckpt")))?;
    save(
        &out.join(format!("{stage}-{seed}.json")),
        &json!({"seed":seed,"steps":t.step_count(),"log":log,"parameters":weights(&t)}),
    )
}

// Change timing without changing the four permitted orders, the excluded
// value pairs, the event decoder, or any of the memory task's targets.
fn spaced(t: &mut Trainer, key: u64, lr: f64) -> R<()> {
    let (w, mut b, y) = earlier::train(key, 40, true)?;
    let mut rng = SplitMix64::new(key ^ 0xa17e);
    for position in [6, 4, 2, 0] {
        let n = earlier::pick(&mut rng, 4);
        for _ in 0..n {
            let v = (0..8)
                .flat_map(|_| {
                    let [a, b, c] = [0; 3].map(|_| 15 + earlier::pick(&mut rng, 4) as u32);
                    [a, b, b, c, c]
                })
                .collect();
            b.steps.insert(position, v);
        }
    }
    t.train_events(&w.support, &b, &y, WorkingMode::Learned, lr)?;
    Ok(())
}
// Short paired tasks omit the unused third role. Preserve the order of
// the two remaining observations, both cue alternatives and every label.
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

pub fn conserve(dir: &Path, out: &Path, seed: u64) -> R<()> {
    rehearsal(dir, out, seed, false)
}
pub fn compact(dir: &Path, out: &Path, seed: u64) -> R<()> {
    rehearsal(dir, out, seed, true)
}
fn rehearsal(dir: &Path, out: &Path, seed: u64, short: bool) -> R<()> {
    let (start, stage, offset, n, rate) = if short {
        ("conserved", "compact", 0x8e10_0000u64, 6400, 0.00024)
    } else {
        ("final", "conserved", 0x8d10_0000, 8000, 0.00027)
    };
    let data: Lesson = serde_json::from_slice(&fs::read(dir.join("course/lesson.json"))?)?;
    let mut t = Trainer::load_checkpoint(dir.join(format!("{start}/{start}-{seed}.ckpt")))?;
    let base = Trainer::load_checkpoint(parent(seed))?;
    let old = read("history")?;
    let recent = Pool::new(&train::recent(seed)?)?;
    let actions = replay_actions(seed, &base, &old)?;
    let selected = corroborated(base.model(), &old)?;
    let views = prior_edits(base.model())?;
    let archive = archive(base.model(), &old)?;
    let mut all = samples(&data);
    all.extend(runtime::teach(&data.scheme));
    let mut r = SplitMix64::new(0x9a51 + seed + u64::from(short));
    let mut review = learner::Review::measure(t.model(), &old)?.0;
    for i in 0..n {
        if i % 200 == 0 {
            let missed;
            (review, missed) = learner::Review::measure(t.model(), &old)?;
            if i % 1600 == 0 {
                eprintln!("{stage} {seed} {i} old errors {missed}");
            }
        }
        let lr = rate * (1. - 0.96 * i as f64 / n as f64);
        match i % 16 {
            0 | 4 | 8 | 12 | 15 => {
                review.update(&mut t, &mut r, lr, i % 16 == 4)?;
            }
            1 | 5 | 9 | 13 => {
                train::practice(&mut t, &all, &mut r, lr)?;
            }
            2 => {
                archive.update(&mut t, &mut r, lr)?;
            }
            3 => {
                recent.update(&mut t, &mut r, lr)?;
            }
            6 | 14 => {
                selected.update(&mut t, &mut r, lr)?;
            }
            7 | 11 => {
                train::practice(&mut t, &views, &mut r, lr)?;
            }
            _ => {
                train::practice(&mut t, &actions[(i / 16) % 3], &mut r, lr)?;
            }
        }
        let key = offset + i as u64;
        if short && i % 4 != 3 {
            shorter(&mut t, key, lr)?;
        } else if i % 4 == 2 {
            spaced(&mut t, key, lr)?;
        } else {
            memory(&mut t, key, lr)?;
        }
    }
    close_history(dir, out, seed, t, stage)
}
