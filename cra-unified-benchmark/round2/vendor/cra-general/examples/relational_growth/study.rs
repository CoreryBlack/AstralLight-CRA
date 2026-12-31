//! Train on actual feedback and optionally rehearse previously corroborated
//! predictions. No evaluation questions are available to these functions.
use super::{
    Example, Pool, R, association, earlier,
    experience::{Experience, unpack},
    load,
};
use cra_general::{rng::SplitMix64, train::Trainer};
use serde_json::{Value, json};
use std::{collections::BTreeSet, fs, path::Path};

pub const ARMS: [&str; 3] = ["linked", "direct", "broken"];
pub fn read(path: &Path) -> R<Vec<Example>> {
    let examples = fs::read_to_string(path)?
        .lines()
        .map(unpack)
        .collect::<R<Vec<_>>>()?;
    if examples.is_empty() {
        return Err("empty feedback".into());
    }
    Ok(examples)
}
pub fn name(arm: &str) -> &str {
    if arm == "direct" { "linked" } else { arm }
}

pub fn replay_history(
    m: &super::GeneralCraLm,
    bank: &[Example],
    seed: u64,
    arm: &str,
) -> R<Experience> {
    let mut history = Experience::collect(m, bank)?;
    if arm == "broken" {
        super::experience::shuffle(&mut history.pairs, &mut SplitMix64::new(seed ^ 0x6801));
    }
    Ok(history)
}
fn consolidate(
    t: &mut Trainer,
    bank: &[Example],
    prior: &[Example],
    current: &[Example],
    seed: u64,
    round: u64,
    mix: Option<&association::Trajectories>,
) -> R<Value> {
    let old = Pool::new(bank)?;
    let recent = Pool::new(current)?;
    let first = if prior.is_empty() {
        None
    } else {
        Some(Pool::new(prior)?)
    };
    let mut replay_rng = SplitMix64::new(0x6610_0000 + seed + round);
    let mut episode_rng = SplitMix64::new(0x6620_0000 + seed + round);
    let mut relation_rng = SplitMix64::new(0x6630_0000 + seed + round);
    let mut loss = vec![];
    let mut total = [0.; 2];
    let steps = if round == 0 { 800 } else { 2400 };
    for step in 0..steps {
        let lr = 0.0009 * (1. - 0.8 * step as f64 / steps as f64);
        let batch = match (step % 16, mix, first.as_ref()) {
            (0 | 4 | 8 | 12, _, _) => recent.update(t, &mut episode_rng, lr)?,
            (6, _, Some(early)) => early.update(t, &mut episode_rng, lr)?,
            (1 | 5 | 9 | 13, Some(rehearse), _) => rehearse.update(t, &mut relation_rng, lr)?,
            _ => old.update(t, &mut replay_rng, lr)?,
        };
        total[usize::from(step % 4 == 0)] += batch.loss;
        if step % 8 == 7 {
            let (w, b, y) = earlier::train(0x6770_0000 + round * 1000 + step / 8, 40, true)?;
            t.train_events(&w.support, &b, &y, super::WorkingMode::Learned, lr)?;
        }
        if step % 200 == 199 {
            loss.push([total[0] / 150., total[1] / 50.]);
            total = [0.; 2];
        }
    }
    Ok(json!(loss))
}

pub fn study(
    fit: &Path,
    out: &Path,
    lesson_dir: &Path,
    seed: u64,
    arm: &str,
    interleave: bool,
) -> R<()> {
    let (parent, bank) = load(seed)?;
    let history = replay_history(parent.model(), &bank, seed, arm)?;
    let mix = interleave
        .then(|| association::Trajectories::new(&history.pairs))
        .transpose()?;
    drop(parent);
    let mut t = Trainer::load_checkpoint(fit.join(format!("{}-{seed}.ckpt", name(arm))))?;
    let mut prior = vec![];
    let mut log = vec![];
    for (i, stage) in ["a", "b"].iter().enumerate() {
        let observed = read(&lesson_dir.join(format!("lesson-{stage}.txt")))?;
        let seen = bank.iter().chain(&prior).cloned().collect::<Vec<_>>();
        let mut taken = seen
            .iter()
            .map(|x| x.prompt.as_str())
            .collect::<BTreeSet<_>>();
        if observed.iter().any(|item| !taken.insert(&item.prompt)) {
            return Err("feedback must be new".into());
        }
        let (inferred, proposals) = if arm == "direct" {
            (vec![], Value::Null)
        } else {
            association::imagine(t.model(), &history, &seen, &observed)?
        };
        let mut current = observed.clone();
        current.extend(inferred);
        let ce = consolidate(
            &mut t,
            &bank,
            &prior,
            &current,
            seed,
            i as u64,
            mix.as_ref(),
        )?;
        let path = out.join(format!("{arm}-{seed}-{stage}.ckpt"));
        t.save_checkpoint(&path)?;
        let loaded = Trainer::load_checkpoint(path)?;
        assert_eq!(t.model().weights(), loaded.model().weights());
        assert_eq!(t.step_count(), loaded.step_count());
        t = loaded;
        eprintln!(
            "{arm}-{seed}-{stage}: observed {} inferred {} step {}",
            observed.len(),
            current.len() - observed.len(),
            t.step_count()
        );
        log.push(json!({"stage":stage,"step":t.step_count(),"feedback":observed.len(),"hypotheses":proposals,"loss":ce}));
        prior.extend(current);
    }
    fs::write(
        out.join(format!("{arm}-{seed}.json")),
        serde_json::to_vec(&log)?,
    )?;
    Ok(())
}
