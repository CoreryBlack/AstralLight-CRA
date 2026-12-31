//! The arithmetic world owns all labels. Review sees anonymous event IDs.
use cra_general::{
    core::evolution::ReadMode,
    lm::{
        GeneralCraLm, TokenBatch,
        working::{EventBatch, WorkingMode},
    },
    review::{Mode, Review, restore},
    rng::SplitMix64,
    train::Trainer,
};
use serde_json::{Value, json};
use std::{env, fs, path::Path};
type R<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;
type Trace = [u32; 9];
fn pool(seed: u64) -> (Vec<Trace>, Vec<Trace>) {
    let mut rows = vec![];
    let mut rng = SplitMix64::new(seed + 0x92381);
    for a in 0..10i32 {
        for b in 0..10i32 {
            for c in 0..10i32 {
                for i in 0..2 {
                    for j in 0..2 {
                        let d = if i == 0 { a + b } else { a - b };
                        let e = if j == 0 { d + c } else { d - c };
                        if (0..10).contains(&d) && (0..10).contains(&e) {
                            rows.push([a, 16 + i, b, 14, d, 16 + j, c, 14, e].map(|x| x as u32));
                        }
                    }
                }
            }
        }
    }
    for i in (1..rows.len()).rev() {
        rows.swap(i, rng.next_u64() as usize % (i + 1));
    }
    let test = rows.split_off(rows.len() - 128);
    (rows, test)
}
fn logits(m: &GeneralCraLm, prompts: &[&[u32]]) -> cra_general::Result<Vec<Vec<f64>>> {
    let n = m.config().vocab_size;
    let b = EventBatch {
        events: TokenBatch::from_i64(vec![n, 1], (0..n as i64).collect(), None)?,
        steps: (0..prompts[0].len())
            .map(|i| prompts.iter().map(|p| p[i]).collect())
            .collect(),
    };
    let f = m.forward_events(&b, ReadMode::Full, WorkingMode::Adaptive)?;
    Ok(f.logits()
        .data()
        .chunks_exact(n)
        .map(|row| {
            let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let z = row.iter().map(|x| (x - max).exp()).sum::<f64>().ln();
            row.iter().map(|x| x - max - z).collect()
        })
        .collect())
}
fn best(v: &[f64]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32
}
fn act(m: &GeneralCraLm, q: &Trace) -> cra_general::Result<Trace> {
    let mut own = *q;
    own[4] = best(&logits(m, &[&q[..4]])?[0]);
    own[8] = best(&logits(m, &[&own[4..8]])?[0]);
    Ok(own)
}
fn exam(m: &GeneralCraLm, test: &[Trace]) -> R<Value> {
    let mut reports = vec![];
    for q in test {
        let own = act(m, q)?;
        let mut masked = vec![];
        for positions in [
            &[4][..],
            &[4, 8],
            &[0],
            &[2],
            &[6],
            &[0, 4],
            &[1],
            &[5],
            &[8],
        ] {
            let mut x = q.map(Some);
            for &i in positions {
                x[i] = None;
            }
            let y = restore(m, &x)?;
            masked.push(y);
        }
        reports.push(json!([q, own, masked]));
    }
    Ok(json!(reports))
}
fn run(seed: u64, root: &Path, mode: Mode, steps: usize, delayed: bool) -> R<()> {
    let parent = Trainer::load_checkpoint(format!(
        "experiments/runs/cra-unified-v1/linked/grown-{seed}.ckpt"
    ))?;
    let mut m = parent.model().clone();
    assert_eq!(
        m.weights().iter().map(|(_, v)| v.numel()).sum::<usize>(),
        8478
    );
    let (train, test) = pool(seed);
    let mut env = SplitMix64::new(seed + 0x15f67);
    let mut policy = Review::new(mode, seed + 0x8be12, 0.0003, 0.025)?;
    if delayed {
        policy = policy.gated();
    }
    let mut queue =
        std::collections::BTreeMap::<[u32; 4], Vec<(usize, cra_general::review::Pending)>>::new();
    let mut returns = vec![];
    let mut history = vec![];
    let mut records: Vec<Trace> = vec![];
    let mut exams = vec![];
    for t in 0..=steps {
        if t == 0 || t == steps / 2 || t == steps {
            exams.push(exam(&m, &test)?);
            eprintln!("{mode:?} {seed} {t}");
        }
        if t == steps {
            break;
        }
        let q = train[env.next_u64() as usize % train.len()];
        let own = act(&m, &q)?;
        // Physical inputs are identical for both branches, including the
        // live first prediction. The teacher returns the actual two targets.
        let first: [u32; 4] = q[..4].try_into().unwrap();
        // Match identical physical prompts, without inspecting answer tokens.
        if let Some(past) = queue.remove(&first) {
            for (time, pending) in past {
                let effect = policy.resolve(&mut m, pending, |model| {
                    Ok(logits(model, &[&first])?[0][q[4] as usize])
                })?;
                returns.push(json!([time, t, effect]));
            }
        }
        let gain = policy.settle(&mut m, |model| {
            let p = logits(model, &[&q[..4], &own[4..8]])?;
            Ok((p[0][q[4] as usize] + p[1][q[8] as usize]) * 0.5)
        })?;
        let mut feedback = [0.; 9];
        let mut demo = [0.; 9];
        for i in [4, 8] {
            feedback[i] = if q[i] == own[i] { 1. } else { -1. };
            demo[i] = 1.;
        }
        policy.remember(&m, &own, &feedback)?;
        policy.remember(&m, &q, &demo)?;
        records.extend([own, q]);
        let before = delayed.then(|| m.clone());
        let decision = if t + 1 < steps {
            Some(policy.consider(&mut m)?)
        } else {
            None
        };
        // Audit the effect on a past wrong action, never fed back into policy.
        let audit = if let Some(idx) = decision.as_ref().and_then(|d| d.index) {
            let old = records[idx];
            let truth = records[idx | 1];
            let after = act(&m, &truth)?;
            if delayed {
                if let Some(pending) = policy.defer() {
                    queue
                        .entry(old[..4].try_into().unwrap())
                        .or_default()
                        .push((t, pending));
                }
                let previous = before.as_ref().unwrap();
                let prior = act(previous, &truth)?;
                let probs = |model: &GeneralCraLm| -> R<Vec<f64>> {
                    let p = logits(model, &[&old[..4], &old[4..8]])?;
                    Ok(vec![p[0][old[4] as usize], p[1][old[8] as usize]])
                };
                Some(json!([
                    old,
                    truth,
                    after,
                    prior,
                    probs(previous)?,
                    probs(&m)?
                ]))
            } else {
                Some(json!([old, truth, after]))
            }
        } else {
            None
        };
        history.push(json!([q, own, gain, decision, audit]));
    }
    Trainer::new(m, *parent.config())?.save_checkpoint(root.join(format!("grown-{seed}.ckpt")))?;
    fs::write(
        root.join(format!("review-{seed}.json")),
        serde_json::to_vec(
            &json!({"seed":seed,"mode":format!("{mode:?}"),"history":history,"returns":returns,"exams":exams,"parameters":8478}),
        )?,
    )?;
    Ok(())
}
fn main() -> R<()> {
    let args: Vec<_> = env::args().collect();
    if args.len() != 4 {
        return Err("review DIR MODE STEPS or review DIR probe DEST".into());
    }
    if args[2] == "probe" {
        let dest = Path::new(&args[3]);
        fs::create_dir(dest)?;
        return std::thread::scope(|s| {
            let jobs = [101, 211, 307].map(|seed| {
                let src = Path::new(&args[1]);
                s.spawn(move || -> R<()> {
                    let t = Trainer::load_checkpoint(src.join(format!("grown-{seed}.ckpt")))?;
                    let (_, mut test) = pool(seed);
                    for q in &mut test {
                        q[1] -= 6;
                        q[5] -= 6;
                    }
                    let rows = exam(t.model(), &test)?;
                    fs::write(
                        dest.join(format!("familiar-{seed}.json")),
                        serde_json::to_vec(&rows)?,
                    )?;
                    Ok(())
                })
            });
            for j in jobs {
                j.join().unwrap()?;
            }
            Ok(())
        });
    }
    let delayed = args[2].starts_with("later-");
    let mode = match args[2].trim_start_matches("later-") {
        "learn" => Mode::Learn,
        "fixed" => Mode::Fixed,
        "random" => Mode::Random,
        "reverse" => Mode::Reverse,
        "off" => Mode::Off,
        _ => return Err("unknown review mode".into()),
    };
    let root = Path::new(&args[1]);
    let n = args[3].parse()?;
    fs::create_dir(root)?;
    std::thread::scope(|s| {
        let jobs = [101, 211, 307].map(|seed| s.spawn(move || run(seed, root, mode, n, delayed)));
        for j in jobs {
            j.join().unwrap()?;
        }
        Ok(())
    })
}
