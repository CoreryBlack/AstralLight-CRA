use super::{
    Example, OLD, Pool, R, Trainer, WorkingMode,
    association::{self, Trajectories},
    earlier,
    edit::{self, Sample},
    experience::Experience,
    parent, read, save, weights,
};
use cra_general::rng::SplitMix64;
use serde_json::{Value, json};
use std::{fs, path::Path};
pub fn recent(seed: u64) -> R<Vec<Example>> {
    let mut rows = read("lesson-a")?;
    rows.extend(read("lesson-b")?);
    let stages: Vec<Value> =
        serde_json::from_slice(&fs::read(format!("{OLD}/mixed/linked-{seed}.json"))?)?;
    for stage in stages {
        for s in stage["hypotheses"]["promoted"]
            .as_array()
            .ok_or("missing rehearsal")?
        {
            rows.push(super::experience::unpack(
                s.as_str().ok_or("bad promotion")?,
            )?);
        }
    }
    Ok(rows)
}
pub(super) fn practice(
    t: &mut Trainer,
    samples: &[Sample],
    rng: &mut SplitMix64,
    lr: f64,
) -> R<f64> {
    let mut rows = vec![];
    let mut labels = vec![];
    for _ in 0..32 {
        let (x, y) = &samples[rng.next_u64() as usize % samples.len()];
        rows.push(x.as_slice());
        labels.push(*y);
    }
    Ok(t.train_events(
        &[],
        &association::batch(&rows)?,
        &labels,
        WorkingMode::Learned,
        lr,
    )?
    .loss)
}

pub fn fit(seed: u64, arm: &str, dir: &Path) -> R<()> {
    let mut t = Trainer::load_checkpoint(parent(seed))?;
    assert_eq!((weights(&t), t.step_count()), (8478, 26350));
    let old = read("history")?;
    let (mut samples, log) = edit::discover(t.model(), &old)?;
    if samples.is_empty() {
        return Err("no evidence".into());
    }
    if arm == "induced" {
        save(&dir.join(format!("discovery-{seed}.json")), &log)?;
    }
    if arm == "scrambled" {
        let mut r = SplitMix64::new(0xa012 + seed);
        for i in (1..samples.len()).rev() {
            let j = r.next_u64() as usize % (i + 1);
            let y = samples[i].1;
            samples[i].1 = samples[j].1;
            samples[j].1 = y;
        }
    }
    let assoc = Trajectories::new(&Experience::collect(t.model(), &old)?.pairs)?;
    let facts = Pool::new(&old)?;
    let recent = Pool::new(&recent(seed)?)?;
    let [
        mut old_rng,
        mut new_rng,
        mut assoc_rng,
        mut task_rng,
        mut alt_rng,
    ] = [0x8131, 0x8123, 0x8124, 0x8125, 0x8126].map(|x| SplitMix64::new(x + seed));
    let mut losses = vec![];
    let mut loss = 0.;
    for i in 0..3200 {
        let lr = 0.00045 * (1. - 0.85 * i as f64 / 3200.);
        match i % 8 {
            1 | 5 => {
                loss += if arm == "replay" {
                    facts.update(&mut t, &mut alt_rng, lr)?.loss
                } else {
                    practice(&mut t, &samples, &mut task_rng, lr)?
                }
            }
            2 => {
                assoc.update(&mut t, &mut assoc_rng, lr)?;
            }
            3 => {
                recent.update(&mut t, &mut new_rng, lr)?;
            }
            _ => {
                facts.update(&mut t, &mut old_rng, lr)?;
            }
        }
        if i % 8 == 7 {
            let (w, b, y) = earlier::train(0x7890_0000 + i / 8, 40, true)?;
            t.train_events(&w.support, &b, &y, WorkingMode::Learned, lr)?;
        }
        if i % 400 == 399 {
            losses.push(loss / 100.);
            loss = 0.;
        }
    }
    let stem = format!("{arm}-{seed}");
    eprintln!("{stem} steps {} task loss {:?}", t.step_count(), losses);
    t.save_checkpoint(dir.join(format!("{stem}.ckpt")))?;
    save(
        &dir.join(format!("{stem}.json")),
        &json!({"seed":seed,"arm":arm,"parameters":weights(&t),"steps":t.step_count(),"views":samples.len(),"task_loss":losses}),
    )
}
