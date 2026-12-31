//! Frozen scoring. No answer is written back. Each arm sees identical trials.
use super::{
    R, SEEDS, base, original,
    task::{ORDERS, Sample, World, apply, pick},
};
use cra_general::{
    Result, Tensor,
    core::evolution::ReadMode,
    lm::{
        GeneralCraLm, TokenBatch,
        working::{EventBatch, WorkingMode},
    },
    rng::SplitMix64,
    train::Trainer,
};
use serde::Serialize;
use serde_json::json;
use std::{collections::BTreeMap, path::Path};

const TEST: u64 = 0x7200_0000;
const WORLDS: u64 = 12;
const GAPS: [usize; 7] = [0, 1, 3, 4, 8, 16, 32];

#[derive(Default, Serialize)]
struct Count {
    correct: usize,
    n: usize,
}
type Stats = BTreeMap<String, Count>;
fn count(stats: &mut Stats, k: &str, hits: impl Iterator<Item = bool>) {
    let c = stats.entry(k.to_owned()).or_default();
    for hit in hits {
        c.n += 1;
        c.correct += usize::from(hit);
    }
}
fn predictions(logits: &Tensor) -> Vec<usize> {
    let t = logits.shape()[1];
    logits
        .data()
        .chunks_exact(30 * t)
        .map(|row| {
            let z = &row[(t - 1) * 30..];
            (0..30).max_by(|&i, &j| z[i].total_cmp(&z[j])).unwrap()
        })
        .collect()
}
fn live(m: &GeneralCraLm, support: &[(TokenBatch, i64)]) -> Result<GeneralCraLm> {
    let mut p = m.clone();
    for (x, y) in support {
        p.observe(p.forward_low_memory(x)?, *y)?;
    }
    Ok(p)
}

fn immediate(m: &GeneralCraLm, stats: &mut Stats, mode: WorkingMode) -> Result<()> {
    for i in 0..24 {
        for (name, cf, e) in [
            (
                "orders",
                false,
                original::world(0x2001_0000 + i, false, false)?,
            ),
            (
                "orders",
                true,
                original::world(0x2001_0000 + i, false, true)?,
            ),
            ("math", false, original::arithmetic(0x3001_0000 + i)?),
        ] {
            let p = live(m, &e.support)?;
            let raw = predictions(p.forward_low_memory(&e.queries)?.logits());
            let b = EventBatch {
                events: e.queries.clone(),
                steps: vec![(0..e.labels.len() as u32).collect()],
            };
            let stream = predictions(p.forward_events(&b, ReadMode::Full, mode)?.logits());
            for (prefix, pred) in [("raw", &raw), ("event", &stream)] {
                count(
                    stats,
                    &format!("old_{prefix}_{name}"),
                    pred.iter().zip(&e.labels).map(|(&x, &y)| x == y as usize),
                );
            }
            if name == "orders" {
                for gap in [1, 2] {
                    let delayed = original::world(0x2001_0000 + i, false, cf)?
                        .delayed(0x2001_0000 + i, gap)?;
                    assert_eq!(delayed.labels, e.labels);
                    let raw = predictions(p.forward_low_memory(&delayed.queries)?.logits());
                    count(
                        stats,
                        &format!("old_raw_gap{gap}"),
                        raw.iter().zip(&e.labels).map(|(&x, &y)| x == y as usize),
                    );
                }
            }
        }
    }
    Ok(())
}

// The two held-out orders both place role A in the middle. Its two
// relevant outcomes (a,b) also form a pair never seen during optimization.
fn cases(w: &World, key: u64, gap: usize, cue_at: usize, held: bool) -> Vec<Sample> {
    let mut r = SplitMix64::new(key ^ 0xb26e);
    let inv = |z| w.outcome.iter().position(|&x| x == z).unwrap() as u32;
    let mut rows = vec![];
    for &order in if held { &ORDERS[4..] } else { &ORDERS[..2] } {
        for a in 0..8 {
            let b = (a + if held { 1 } else { 3 }) % 8;
            let c = (a + 4 + pick(&mut r, 4)) % 8;
            let v = [a, b, c];
            let mut ids = vec![];
            for role in order {
                ids.extend([8 + role as u32, inv(v[role])]);
            }
            ids.extend((0..gap).map(|_| 15 + pick(&mut r, 4) as u32));
            for (cue, &selected) in v[..2].iter().enumerate() {
                for op in 0..2 {
                    let mut x = ids.clone();
                    x.insert(6 + cue_at, 11 + cue as u32);
                    x.push(13 + op as u32);
                    rows.push(Sample {
                        ids: x,
                        y: apply(selected, op),
                    });
                }
            }
        }
    }
    rows
}

fn run(m: &GeneralCraLm, w: &World, rows: &[Sample], mode: WorkingMode) -> Result<Vec<bool>> {
    let (b, labels) = w.batch(rows);
    let y = predictions(m.forward_events(&b, ReadMode::Full, mode)?.logits());
    Ok(y.into_iter()
        .zip(labels)
        .map(|(x, y)| x == y as usize)
        .collect())
}

fn causal(stats: &mut Stats, p: &GeneralCraLm, w: &World, key: u64) -> Result<()> {
    use WorkingMode::*;
    let rows = cases(w, key, 8, 4, true);
    let clean = run(p, w, &rows, Learned)?;
    // Matched changes to the cue or final operation, all other events identical.
    for (k, mask) in [("pair_cue", 2), ("pair_op", 1)] {
        count(
            stats,
            k,
            (0..rows.len())
                .filter(|&i| i & mask == 0)
                .map(|i| clean[i] && clean[i ^ mask]),
        );
    }
    // Move the cue, then inhibit the same exposure pathway at the cue
    // or another step. Keep all subsequent events and the cache intact.
    for (pos, label) in [(0, "early"), (4, "middle"), (8, "late")] {
        let shifted = cases(w, key, 8, pos, true);
        for (kind, t) in [("cue", 6 + pos), ("noise", if pos == 4 { 9 } else { 10 })] {
            let hits = run(p, w, &shifted, MuteRead(t))?;
            count(stats, &format!("mute_{kind}_{label}"), hits.into_iter());
        }
    }
    for (name, hit) in [("chosen_A", 0), ("chosen_B", 1)] {
        count(
            stats,
            name,
            clean
                .iter()
                .enumerate()
                .filter(|(i, _)| rows[*i].ids[10] == 11 + hit)
                .map(|(_, ok)| *ok),
        );
    }
    for (k, mode) in [
        ("cut_before_cue", ClearBefore(10)),
        ("omit_cue", SkipWrite(10)),
        ("open_read", OpenRead),
        ("force_overwrite", Overwrite),
    ] {
        count(stats, k, run(p, w, &rows, mode)?.into_iter());
    }
    for (k, role) in [("chosen", 0), ("unchosen", 1), ("decoy", 2)] {
        let mut changed = rows.clone();
        for s in &mut changed {
            let cue = s.ids[10] as usize - 11;
            let tag = 8 + if role == 2 { 2 } else { cue ^ role } as u32;
            let at = s.ids.iter().position(|&x| x == tag).unwrap() + 1;
            let replacement = (0..8).find(|x| !s.ids.contains(x)).unwrap();
            s.ids[at] = replacement;
            if role == 0 {
                let y = apply(
                    w.outcome[replacement as usize],
                    *s.ids.last().unwrap() as usize - 13,
                );
                assert_ne!(s.y, y);
                s.y = y;
            }
        }
        let hits = run(p, w, &changed, Learned)?;
        count(
            stats,
            &format!("pair_{k}"),
            clean.iter().zip(hits).map(|(&x, y)| x && y),
        );
    }
    // Omit the write of the computed result, not its tag. Grouping lets
    // each intervention affect the same physical step within a batch.
    for t in [1, 3, 5] {
        let hits = run(p, w, &rows, SkipWrite(t))?;
        for (s, hit) in rows.iter().zip(hits) {
            let role = s.ids[t - 1] - 8;
            let name = if role == 2 {
                "skip_decoy"
            } else if role == s.ids[10] - 11 {
                "skip_chosen"
            } else {
                "skip_unchosen"
            };
            count(stats, name, std::iter::once(hit));
        }
    }
    Ok(())
}

fn score_one(m: &GeneralCraLm, mode: WorkingMode, probe: bool) -> Result<Stats> {
    let mut stats = Stats::new();
    immediate(m, &mut stats, mode)?;
    for i in 0..WORLDS {
        let key = TEST + i;
        let w = World::new(key)?;
        let p = live(m, &w.support)?;
        let before = p.snapshot()?;
        let native = predictions(p.forward(&w.events)?.logits());
        // Native composition events have four valid tokens. Singleton
        // prompts have padding and are not part of this check.
        count(
            &mut stats,
            "native_two_hop",
            (0..8).map(|i| native[i] == w.outcome[i]),
        );
        let deeper = World::with_depth(key, true)?;
        assert_eq!(w.support, deeper.support);
        let deep = p.forward_low_memory(&deeper.events)?;
        let pred = predictions(deep.logits());
        count(
            &mut stats,
            "native_three_hop",
            (0..8).map(|i| pred[i] == deeper.outcome[i]),
        );
        count(
            &mut stats,
            "three_firings",
            (0..8).map(|i| deep.circuit(i, 5).is_some_and(|c| c.firings.len() == 3)),
        );
        let novel = cases(&deeper, key, 8, 4, true);
        count(
            &mut stats,
            "deep_gap8",
            run(&p, &deeper, &novel, mode)?.into_iter(),
        );
        for gap in GAPS {
            let rows = cases(&w, key, gap, gap / 2, true);
            count(
                &mut stats,
                &format!("gap{gap}"),
                run(&p, &w, &rows, mode)?.into_iter(),
            );
        }
        for (name, gap, at, held) in [
            ("familiar", 3, 1, false),
            ("early", 8, 0, true),
            ("late", 8, 8, true),
        ] {
            count(
                &mut stats,
                name,
                run(&p, &w, &cases(&w, key, gap, at, held), mode)?.into_iter(),
            );
        }
        // Replace two neutral symbols with a *real* additional tagged
        // computation. Length and the desired answer stay fixed.
        for (name, t) in [("extra_before", 8), ("extra_after", 12)] {
            let mut busy = cases(&w, key, 8, 4, true);
            for row in &mut busy {
                row.ids[t] = 10;
                row.ids[t + 1] = (0..8).find(|x| !row.ids.contains(x)).unwrap();
            }
            count(&mut stats, name, run(&p, &w, &busy, mode)?.into_iter());
        }
        let mut now = cases(&w, key, 8, 4, true);
        for (i, row) in now.iter_mut().enumerate() {
            *row.ids.last_mut().unwrap() = (i % 8) as u32;
            row.y = w.outcome[i % 8];
        }
        count(
            &mut stats,
            "new_immediate",
            run(&p, &w, &now, mode)?.into_iter(),
        );
        if probe {
            causal(&mut stats, &p, &w, key)?;
            let rows = cases(&w, key, 8, 4, true);
            count(
                &mut stats,
                "without_support",
                run(m, &w, &rows, mode)?.into_iter(),
            );
            let mut flipped = World::new(key)?;
            for (x, y) in &mut flipped.support {
                if x.token_count() == 3 {
                    *y = (*y + 2) % 8;
                }
            }
            let other = live(m, &flipped.support)?;
            let mut alt = rows.clone();
            for s in &mut alt {
                s.y = (s.y + 2) % 8;
            }
            let a = run(&p, &w, &rows, mode)?;
            let b = run(&other, &flipped, &alt, mode)?;
            count(
                &mut stats,
                "pair_world",
                a.into_iter().zip(b).map(|(x, y)| x && y),
            );
        }
        assert_eq!(before, p.snapshot()?);
    }
    Ok(stats)
}

// Archive the first four matched queries, whether they succeed or fail.
// A future cue must not change the representation before its arrival.
fn first_case(m: &GeneralCraLm, mode: WorkingMode) -> Result<serde_json::Value> {
    let w = World::new(TEST)?;
    let p = live(m, &w.support)?;
    let queries = cases(&w, TEST, 8, 4, true);
    let (b, y) = w.batch(&queries[..4]);
    let f = p.forward_events(&b, ReadMode::Full, mode)?;
    let state = f.state(9).unwrap().data();
    let width = m.config().width;
    assert!(state.chunks_exact(width).all(|row| row == &state[..width]));
    let events: Vec<Vec<_>> = b
        .steps
        .iter()
        .map(|row| {
            row.iter()
                .map(|&id| {
                    let k = id as usize * w.events.token_count();
                    w.events.ids[k..k + w.events.token_count()]
                        .iter()
                        .copied()
                        .filter(|&x| x >= 0)
                        .collect::<Vec<_>>()
                })
                .collect()
        })
        .collect();
    Ok(
        json!({"events_by_time":events,"labels":y,"predictions":predictions(f.logits()),
        "same_pre_cue_state":true,"outcomes_for_inputs_8_to_15":w.outcome}),
    )
}

pub fn score(dir: &Path) -> R<()> {
    let mut results = vec![];
    for arm in [
        "retain",
        "paired",
        "overwrite",
        "no_review",
        "unfiltered",
        "before",
    ] {
        std::thread::scope(|scope| -> R<()> {
            let jobs = SEEDS.map(|seed| {
                scope.spawn(move || -> R<_> {
                    let m = if arm == "before" {
                        base(seed)?
                    } else {
                        let t = Trainer::load_checkpoint(dir.join(format!("{arm}-{seed}.ckpt")))?;
                        assert_eq!(
                            t.step_count(),
                            if arm == "no_review" {
                                super::UPDATES
                            } else {
                                super::UPDATES + super::UPDATES / 8
                            }
                        );
                        t.model().clone()
                    };
                    let mode = match arm {
                        "overwrite" => WorkingMode::Overwrite,
                        "unfiltered" => WorkingMode::UnfilteredProposal,
                        _ => WorkingMode::Learned,
                    };
                    let stats = score_one(&m, mode, matches!(arm, "retain" | "paired"))?;
                    eprintln!(
                        "{seed} {arm} gap 3 {} gap 8 {} old {}",
                        stats["gap3"].correct,
                        stats["gap8"].correct,
                        stats["old_raw_orders"].correct
                    );
                    Ok(json!({"seed":seed,"arm":arm,"scores":stats,"first_case":first_case(&m,mode)?}))
                })
            });
            for j in jobs {
                results.push(j.join().expect("scoring worker")?);
            }
            Ok(())
        })?;
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({"worlds":WORLDS,"test_key":TEST,"runs":results}))?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn same_inputs_until_the_cue_and_equal_support_for_new_depth() -> Result<()> {
        let w = World::new(TEST)?;
        let d = World::with_depth(TEST, true)?;
        assert_eq!(w.support, d.support);
        let rows = cases(&w, TEST, 8, 4, true);
        for (i, s) in rows.iter().enumerate() {
            let other = &rows[i ^ 2];
            assert_eq!(s.ids.len(), 16);
            assert_eq!(s.ids[2], 8);
            assert_eq!(&s.ids[..10], &other.ids[..10]);
            assert_eq!(&s.ids[11..], &other.ids[11..]);
            assert_ne!(s.ids[10], other.ids[10]);
            assert_ne!(s.y, other.y);
            let b = s.ids.iter().position(|&x| x == 9).unwrap() + 1;
            assert_eq!(
                w.outcome[s.ids[b] as usize],
                (w.outcome[s.ids[3] as usize] + 1) % 8
            );
        }
        Ok(())
    }
    #[test]
    fn training_holds_out_orders_and_pairs_and_exposes_no_cue_masks() -> Result<()> {
        for i in 0..32 {
            for paired in [false, true] {
                let (w, b, y) = super::super::task::train(super::super::TRAIN + i, 40, paired)?;
                assert!(b.steps.len() >= 8 && b.steps.len() <= 11);
                for col in 0..40 {
                    let row: Vec<_> = b.steps.iter().map(|s| s[col]).collect();
                    let values = |tag| {
                        w.outcome[row[row.iter().position(|&z| z == tag).unwrap() + 1] as usize]
                    };
                    assert_ne!(row[2], 8);
                    assert_ne!(values(9), (values(8) + 1) % 8);
                    if col % 5 == 0 {
                        assert_eq!(y[col], w.outcome[*row.last().unwrap() as usize] as i64);
                        continue;
                    }
                    let cue = *row.iter().find(|&&x| x == 11 || x == 12).unwrap();
                    let label = apply(values(cue - 3), *row.last().unwrap() as usize - 13);
                    assert_eq!(y[col], label as i64);
                    if paired && matches!(col % 5, 2 | 4) {
                        assert_ne!(y[col], y[col - 1]);
                        assert_eq!(b.steps.iter().filter(|r| r[col] != r[col - 1]).count(), 1);
                    }
                }
            }
        }
        Ok(())
    }
}

/// Reuse the frozen V2 suite on an in-memory model before and after training.
#[allow(dead_code)]
pub fn retention(model: &GeneralCraLm) -> Result<serde_json::Value> {
    Ok(json!(score_one(model, WorkingMode::Learned, false)?))
}
