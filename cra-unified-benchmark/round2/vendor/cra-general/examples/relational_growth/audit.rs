//! Frozen scoring only. No feedback, associative decoding or updates here.
use super::{
    Example, GeneralCraLm, R, SEEDS, WorkingMode, earlier, load, predictions,
    study::{self, read},
};
use cra_general::{core::evolution::ReadMode, rng::SplitMix64, train::Trainer};
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::Path};

// Reproduce V2 held-out worlds and distractors. Replay their demonstrations
// on a disposable copy. Never carry short-term state into arithmetic.
fn memory(m: &GeneralCraLm, gap: usize) -> R<Value> {
    let (mut hits, mut total) = (0, 0);
    for key in 0x7200_0000..0x7200_000c {
        let w = earlier::World::new(key)?;
        let mut p = m.clone();
        for (x, y) in &w.support {
            p.observe(p.forward_low_memory(x)?, *y)?;
        }
        let mut r = SplitMix64::new(key ^ 0xb26e);
        let mut rows = vec![];
        for order in &earlier::ORDERS[4..] {
            for a in 0..8 {
                let v = [a, (a + 1) % 8, (a + 4 + earlier::pick(&mut r, 4)) % 8];
                let mut ids = vec![];
                for &role in order {
                    let ix = w.outcome.iter().position(|&x| x == v[role]).unwrap();
                    ids.extend([8 + role as u32, ix as u32]);
                }
                ids.extend((0..gap).map(|_| 15 + earlier::pick(&mut r, 4) as u32));
                for (cue, &selected) in v[..2].iter().enumerate() {
                    for op in 0..2 {
                        let mut q = ids.clone();
                        q.insert(6 + gap / 2, 11 + cue as u32);
                        q.push(13 + op as u32);
                        rows.push(earlier::Sample {
                            ids: q,
                            y: earlier::apply(selected, op),
                        });
                    }
                }
            }
        }
        let (events, labels) = w.batch(&rows);
        let f = p.forward_events(&events, ReadMode::Full, WorkingMode::Learned)?;
        for (z, y) in f.logits().data().chunks_exact(30).zip(labels) {
            total += 1;
            hits +=
                usize::from((0..30).max_by(|&i, &j| z[i].total_cmp(&z[j])).unwrap() as i64 == y);
        }
    }
    Ok(json!({"correct":hits,"n":total}))
}

pub(super) fn grade(m: &GeneralCraLm, items: &[Example], full: bool) -> R<Value> {
    let got = predictions(m, items)?;
    let mut correct = 0;
    let mut rows = vec![];
    for (q, y) in items.iter().zip(got) {
        correct += usize::from(q.answer == y);
        if full || q.answer != y {
            rows.push(json!([q.prompt, y, q.answer]));
        }
    }
    Ok(json!({"n":items.len(),"correct":correct,"rows":rows}))
}

fn score(m: &GeneralCraLm, bank: &[Example], data: &Path) -> R<Value> {
    let mut result = BTreeMap::new();
    for tag in [
        "lesson-a",
        "lesson-b",
        "probe-a",
        "probe-b",
        "unassisted",
        "chain",
    ] {
        let items = read(&data.join(format!("{tag}.txt")))?;
        result.insert(
            tag,
            grade(
                m,
                &items,
                tag.starts_with("lesson") || tag.starts_with("probe"),
            )?,
        );
    }
    result.insert("old", grade(m, bank, false)?);
    result.insert("gap8", memory(m, 8)?);
    result.insert("gap32", memory(m, 32)?);
    Ok(json!(result))
}
pub fn audit(fit: &Path, out: &Path, review: &Path, data: &Path) -> R<()> {
    let results = std::thread::scope(|scope| -> R<Vec<_>> {
        let jobs = SEEDS.map(|seed| {
            scope.spawn(move || -> R<_> {
                let (t, bank) = load(seed)?;
                let mut checkpoints = BTreeMap::new();
                checkpoints.insert("parent".to_string(), score(t.model(), &bank, data)?);
                for arm in ["linked", "broken"] {
                    let m = Trainer::load_checkpoint(fit.join(format!("{arm}-{seed}.ckpt")))?;
                    checkpoints.insert(format!("{arm}-base"), score(m.model(), &bank, data)?);
                }
                for arm in study::ARMS {
                    for phase in ["a", "b", "c", "d"] {
                        let out = if matches!(phase, "c" | "d") {
                            review
                        } else {
                            out
                        };
                        let m = Trainer::load_checkpoint(
                            out.join(format!("{arm}-{seed}-{phase}.ckpt")),
                        )?;
                        checkpoints
                            .insert(format!("{arm}-{phase}"), score(m.model(), &bank, data)?);
                    }
                }
                Ok(json!({"seed":seed,"checkpoints":checkpoints}))
            })
        });
        jobs.into_iter()
            .map(|j| j.join().expect("evaluation worker"))
            .collect()
    })?;
    println!("{}", serde_json::to_string(&results)?);
    Ok(())
}
