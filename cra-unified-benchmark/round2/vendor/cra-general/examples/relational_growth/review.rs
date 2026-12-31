//! Additional stability pass. A real observation always takes precedence.
//! Earlier hypotheses can be rehearsed but never used as validation evidence.
use super::{Example, Pool, R, WorkingMode, earlier, experience::unpack, load, study};
use cra_general::{rng::SplitMix64, train::Trainer};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, path::Path};

pub fn review(
    run: &Path,
    out: &Path,
    data: &Path,
    arm: &str,
    seed: u64,
    interleave: bool,
) -> R<()> {
    let (parent, old) = load(seed)?;
    let mix = if interleave {
        let history = study::replay_history(parent.model(), &old, seed, arm)?;
        Some(super::association::Trajectories::new(&history.pairs)?)
    } else {
        None
    };
    drop(parent);
    let mut rel = SplitMix64::new(0x68c0_0000 + seed);
    let reports: Vec<Value> =
        serde_json::from_slice(&fs::read(run.join(format!("{arm}-{seed}.json")))?)?;
    let mut facts = BTreeMap::new();
    for entry in reports {
        if let Some(promoted) = entry["hypotheses"]["promoted"].as_array() {
            for s in promoted {
                let q = unpack(s.as_str().ok_or("bad record")?)?;
                facts.insert(q.prompt, q.answer);
            }
        }
    }
    for name in ["lesson-a.txt", "lesson-b.txt"] {
        for x in study::read(&data.join(name))? {
            facts.insert(x.prompt, x.answer);
        }
    }
    let extra = facts
        .into_iter()
        .map(|(prompt, answer)| Example { prompt, answer })
        .collect::<Vec<_>>();
    let mut t = Trainer::load_checkpoint(run.join(format!("{arm}-{seed}-b.ckpt")))?;
    let known = Pool::new(&old)?;
    let acquired = Pool::new(&extra)?;
    let mut rng = SplitMix64::new(0x68b0_0000 + seed);
    // Both schedules get the same additional budget. In the final pass
    // favour original observations while continuing to exercise generation.
    for (stage, steps, rate, offset) in [("c", 800, 0.00035, 0), ("d", 2000, 0.0003, 100)] {
        let mut log = vec![];
        let mut loss = 0.;
        for i in 0..steps {
            let lr = rate * (1. - 0.8 * i as f64 / steps as f64);
            let step = match (i % 8, &mix) {
                (3, _) => acquired.update(&mut t, &mut rng, lr)?,
                (1 | 5, Some(pool)) if stage == "c" || i % 8 == 1 => {
                    pool.update(&mut t, &mut rel, lr)?
                }
                _ => known.update(&mut t, &mut rng, lr)?,
            };
            loss += step.loss / 200.;
            if i % 8 == 7 {
                let (w, b, y) = earlier::train(0x68a0_0000 + offset + i / 8, 40, true)?;
                t.train_events(&w.support, &b, &y, WorkingMode::Learned, lr)?;
            }
            if i % 200 == 199 {
                log.push(loss);
                loss = 0.;
            }
        }
        t.save_checkpoint(out.join(format!("{arm}-{seed}-{stage}.ckpt")))?;
        fs::write(
            out.join(format!("{arm}-{seed}-{stage}.json")),
            serde_json::to_vec(&json!({"loss":log,"steps":t.step_count()}))?,
        )?;
    }
    Ok(())
}
