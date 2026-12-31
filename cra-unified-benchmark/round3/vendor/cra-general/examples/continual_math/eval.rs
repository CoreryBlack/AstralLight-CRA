//! Held-out questions are only constructed by the scorer. It never updates weights.
use super::{Example, Part, R, SEEDS, earlier, generate, school, start};
use cra_general::{
    core::evolution::ReadMode,
    lm::{GeneralCraLm, working::WorkingMode},
    rng::SplitMix64,
    train::Trainer,
};
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::Path};

fn grade(m: &GeneralCraLm, items: &[Example], mode: WorkingMode, details: bool) -> R<Value> {
    let prompts = items.iter().map(|x| x.prompt.as_str()).collect::<Vec<_>>();
    let answers = generate(m, &prompts, mode)?;
    let mut counts = BTreeMap::<String, [usize; 2]>::new();
    let mut correct = 0;
    let mut predictions = Vec::new();
    for (q, y) in items.iter().zip(&answers) {
        let ok = usize::from(*y == q.answer);
        correct += ok;
        let ops = q
            .prompt
            .chars()
            .filter(|&c| "+-*/".contains(c))
            .collect::<String>();
        let pair = counts.entry(ops).or_default();
        pair[0] += ok;
        pair[1] += 1;
        if details {
            predictions.push(json!([q.prompt, y, q.answer]));
        }
    }
    Ok(json!({"correct":correct,"n":items.len(),"by_op":counts,"rows":predictions}))
}

// Same V2 gap-8 test worlds and distractor stream. Only that test sees
// V2 demonstrations, on a disposable clone, never on the arithmetic solver.
fn memory(m: &GeneralCraLm) -> R<Value> {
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
                ids.extend((0..8).map(|_| 15 + earlier::pick(&mut r, 4) as u32));
                for (cue, &selected) in v[..2].iter().enumerate() {
                    for op in 0..2 {
                        let mut q = ids.clone();
                        q.insert(10, 11 + cue as u32);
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

pub fn score(dir: &Path, arms: &[String], dev: bool) -> R<()> {
    let mut runs = vec![];
    let lessons = school::lessons();
    let part = if dev { Part::Dev } else { Part::Test };
    let mut sets = vec![
        ("add", school::single(part, false)),
        ("mul", school::single(part, true)),
    ];
    if !dev {
        sets.push(("transfer", school::transfer()));
        sets.push(("chain", school::chains(true)));
        sets.push(("long", school::long()));
        for lesson in &lessons {
            sets.push((
                if lesson.name == "chain" {
                    "train_chain"
                } else {
                    lesson.name
                },
                lesson.questions.clone(),
            ));
        }
    }
    for arm in arms {
        for seed in SEEDS {
            let mut stages = vec!["initial", "sum", "product", "chain"];
            if matches!(arm.as_str(), "replay" | "fresh") {
                stages.extend(["uniform", "focus"]);
            }
            for stage in stages {
                let t = if stage == "initial" {
                    start(seed, arm == "fresh")?
                } else {
                    Trainer::load_checkpoint(dir.join(format!("{arm}-{seed}-{stage}.ckpt")))?
                };
                let m = t.model();
                let mut scores = BTreeMap::new();
                for (key, items) in &sets {
                    let key = *key;
                    let details = matches!(key, "add" | "mul" | "chain") && !dev;
                    scores.insert(key, grade(m, items, WorkingMode::Learned, details)?);
                }
                scores.insert("gap8", memory(m)?);
                if !dev && matches!(stage, "chain" | "focus" | "uniform") {
                    scores.insert(
                        "cleared",
                        grade(m, &school::chains(true), WorkingMode::ClearBefore(2), false)?,
                    );
                }
                runs.push(json!({"arm":arm,"seed":seed,"stage":stage,"step":t.step_count(),"scores":scores}));
            }
        }
    }
    println!(
        "{}",
        serde_json::to_string(&json!({"dev":dev,"runs":runs}))?
    );
    Ok(())
}

// Score all branches only after the two teaching sessions are over.
pub fn audit(run: &Path, dir: &Path, arm: &str) -> R<()> {
    use WorkingMode::Learned;
    let old: Vec<_> = school::lessons()
        .into_iter()
        .flat_map(|l| l.questions)
        .collect();
    let basic = school::single(Part::Test, false)
        .into_iter()
        .chain(school::single(Part::Test, true))
        .collect::<Vec<_>>();
    let mut results = vec![];
    for seed in SEEDS {
        for stage in ["before", "a", "b", "protect"] {
            let folder = dir.join(format!("{stage}-{seed}"));
            let (checkpoint, report) = if stage == "before" {
                (run.join(format!("{arm}-{seed}-uniform.ckpt")), Value::Null)
            } else {
                (
                    folder.join("model.ckpt"),
                    serde_json::from_slice::<Value>(&std::fs::read(folder.join("report.json"))?)?,
                )
            };
            let t = Trainer::load_checkpoint(checkpoint)?;
            let m = t.model();
            let mut scores = BTreeMap::new();
            for (name, qs, save) in [
                ("lesson_a", school::single(Part::Dev, false), true),
                ("lesson_b", school::single(Part::Dev, true), true),
                ("new_first", school::bridge(true), true),
                ("new_last", school::bridge(false), true),
                ("unseen", basic.clone(), true),
                ("prior", old.clone(), false),
                ("transfer", school::transfer(), false),
                ("chain", school::chains(true), false),
            ] {
                scores.insert(name, grade(m, &qs, Learned, save)?);
            }
            scores.insert("gap8", memory(m)?);
            let change = if report.is_null() {
                Value::Null
            } else {
                let mut r = report;
                r["prior"].as_object_mut().unwrap().remove("rows");
                r
            };
            results.push(json!({"seed":seed,"stage":stage,"step":t.step_count(),"scores":scores,"feedback":change}));
        }
    }
    println!("{}", serde_json::to_string(&results)?);
    Ok(())
}
