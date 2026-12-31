//! Run the same native model through successive lessons. Never call the
//! exercise generator during prediction, and never optimize on scored items.
#[path = "working_memory/task.rs"]
mod earlier;
#[path = "continual_math/eval.rs"]
mod eval;
#[path = "continual_math/feedback.rs"]
mod feedback;
#[path = "continual_math/learner.rs"]
mod learner;
#[path = "continual_math/school.rs"]
mod school;

use cra_general::{
    lm::{GeneralCraLm, working::WorkingMode},
    rng::SplitMix64,
    train::{TrainConfig, Trainer},
};
use learner::{Example, Lesson, Pool, generate};
use school::Part;
use serde_json::{Value, json};
use std::{
    env, fs,
    path::{Path, PathBuf},
};
type R<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;
const PARENT: &str = "experiments/runs/cra-native-training-v2/run-02";
const LR: f64 = 0.003;
const SEEDS: [u64; 3] = [101, 211, 307];

fn start(seed: u64, fresh: bool) -> R<Trainer> {
    let m = if fresh {
        GeneralCraLm::fresh(30, 32, 8, seed)?
    } else {
        let root = env::var_os("CRA_V2_CHECKPOINTS")
            .map(PathBuf::from)
            .unwrap_or_else(|| PARENT.into());
        let p = Trainer::load_checkpoint(root.join(format!("paired-{seed}.ckpt")))?;
        assert_eq!(p.step_count(), 5400);
        p.model().clone()
    };
    assert_eq!(
        m.weights().iter().map(|(_, w)| w.numel()).sum::<usize>(),
        8478
    );
    Ok(Trainer::new(
        m,
        TrainConfig {
            lr: LR,
            beta1: 0.9,
            beta2: 0.95,
            epsilon: 1e-8,
            weight_decay: 0.,
            max_grad_norm: 1.,
        },
    )?)
}
fn hits(m: &GeneralCraLm, items: &[Example]) -> R<usize> {
    let prompts = items.iter().map(|e| e.prompt.as_str()).collect::<Vec<_>>();
    let ans = generate(m, &prompts, WorkingMode::Learned)?;
    Ok(ans
        .iter()
        .zip(items)
        .filter(|(v, e)| **v == e.answer)
        .count())
}
fn train(dir: &Path, seed: u64, arm: &str) -> R<Value> {
    let mut t = start(seed, arm == "fresh")?;
    let lessons = school::lessons();
    let pools = lessons
        .iter()
        .map(|l| Pool::new(&l.questions))
        .collect::<R<Vec<_>>>()?;
    let mut r = SplitMix64::new(seed ^ 0x2374);
    let mut trace = vec![];
    let mut blocks = vec![];
    let mut past = 0;
    for (stage, l) in lessons.iter().enumerate() {
        let mut loss = 0.;
        let mut reviews = 0;
        for i in 0..l.updates {
            let old = stage > 0 && i % 4 == 3 && arm != "last";
            let j = if old {
                reviews += 1;
                (reviews - 1) % stage
            } else {
                stage
            };
            let st = pools[j].update(&mut t, &mut r, LR)?;
            loss += st.loss;
            if (i + 1) % 200 == 0 {
                blocks.push(loss / 200.);
                loss = 0.;
            }
            if (i + 1) % 8 == 0 {
                let (w, b, y) = earlier::train(0x5310_0000 + past, 40, true)?;
                t.train_events(&w.support, &b, &y, WorkingMode::Learned, LR)?;
                past += 1;
            }
        }
        let path = dir.join(format!("{arm}-{seed}-{}.ckpt", l.name));
        t.save_checkpoint(&path)?;
        let loaded = Trainer::load_checkpoint(path)?;
        assert_eq!(loaded.model().weights(), t.model().weights());
        assert_eq!(loaded.step_count(), t.step_count());
        t = loaded;
        let seen = lessons[..=stage]
            .iter()
            .map(|lesson| hits(t.model(), &lesson.questions))
            .collect::<R<Vec<_>>>()?;
        eprintln!(
            "{arm} {seed} {} step {} train hits {seen:?} nll {:.5}",
            l.name,
            t.step_count(),
            blocks.last().unwrap()
        );
        trace.push(json!({"stage":l.name,"steps":t.step_count(),"previous_math_batches":reviews,"seen_correct":seen,"mean_ce_200":blocks}));
        blocks.clear();
    }
    if matches!(arm, "replay" | "fresh") {
        for branch in ["uniform", "focus"] {
            let mut child = Trainer::load_checkpoint(dir.join(format!("{arm}-{seed}-chain.ckpt")))?;
            let bank = lessons
                .iter()
                .flat_map(|l| l.questions.iter().cloned())
                .collect::<Vec<_>>();
            let mut history = Vec::new();
            let mut rng = SplitMix64::new(0x4600 + seed);
            for round in 0..16 {
                let (policy, misses) = learner::Review::measure(child.model(), &bank)?;
                let lr = 0.0015 * (1.0 - 0.8 * round as f64 / 15.);
                let mut loss = 0.;
                for step in 0..200 {
                    loss += policy
                        .update(&mut child, &mut rng, lr, branch == "focus")?
                        .loss;
                    if (step + 1) % 8 == 0 {
                        let (w, b, y) =
                            earlier::train(0x5410_0000 + round * 25 + step / 8, 40, true)?;
                        child.train_events(&w.support, &b, &y, WorkingMode::Learned, lr)?;
                    }
                }
                history.push(json!({"missed_before":misses,"mean_ce":loss/200.,"lr":lr}));
            }
            child.save_checkpoint(dir.join(format!("{arm}-{seed}-{branch}.ckpt")))?;
            let correct = hits(child.model(), &bank)?;
            eprintln!("{arm} {seed} {branch} train {correct}/{}", bank.len());
            trace.push(json!({"stage":branch,"from":"chain","steps":child.step_count(),"train_correct":correct,"history":history}));
        }
    }
    Ok(json!({"arm":arm,"seed":seed,"trace":trace}))
}
fn run(dir: &Path, arms: &[String]) -> R<()> {
    for (i, arm) in arms.iter().enumerate() {
        if !matches!(arm.as_str(), "fresh" | "replay" | "last") || arms[..i].contains(arm) {
            return Err("unknown or duplicate arm".into());
        }
    }
    fs::create_dir(dir)?;
    let mut rows = vec![];
    for arm in arms {
        std::thread::scope(|scope| -> R<()> {
            let jobs = SEEDS.map(|seed| scope.spawn(move || train(dir, seed, arm)));
            for job in jobs {
                rows.push(job.join().expect("training worker")?);
            }
            Ok(())
        })?;
    }
    fs::write(dir.join("trace.json"), serde_json::to_string_pretty(&rows)?)?;
    Ok(())
}

fn ask(path: &str, text: &str) -> R<()> {
    let t = Trainer::load_checkpoint(path)?;
    let q = feedback::prompt(text)?;
    let ans = generate(t.model(), &[&q], WorkingMode::Learned)?;
    println!("{q}{}", ans[0]);
    Ok(())
}
fn main() -> R<()> {
    let a: Vec<_> = env::args().collect();
    const USAGE: &str = "usage: continual_math train NEW_DIR ARMS... | score DIR ARMS... | dev DIR ARMS... | ask CHECKPOINT EXPR | teach|protect CHECKPOINT NEW_DIR LESSON [HISTORY] | follow DIR NEW_DIR replay|fresh | audit DIR FOLLOW_DIR replay|fresh";
    match a.get(1).map(String::as_str) {
        Some("train") if a.len() >= 4 => run(Path::new(&a[2]), &a[3..]),
        Some("dev" | "score") if a.len() >= 4 => {
            eval::score(Path::new(&a[2]), &a[3..], a[1] == "dev")
        }
        Some("teach" | "protect") if matches!(a.len(), 5 | 6) => feedback::teach(
            Path::new(&a[2]),
            Path::new(&a[3]),
            Path::new(&a[4]),
            a.get(5).map(Path::new),
            a[1] == "protect",
        ),
        Some("follow" | "audit") if a.len() == 5 && matches!(a[4].as_str(), "fresh" | "replay") => {
            let action = if a[1] == "follow" {
                feedback::two_lessons
            } else {
                eval::audit
            };
            action(Path::new(&a[2]), Path::new(&a[3]), &a[4])
        }
        Some("ask") if a.len() == 4 => ask(&a[2], &a[3]),
        _ => Err(USAGE.into()),
    }
}

#[cfg(test)]
#[path = "continual_math/tests.rs"]
mod tests;
