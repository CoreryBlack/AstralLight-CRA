//! Learn a closed-loop action policy from conflicting observations and actual consequences.

#[allow(dead_code)]
#[path = "relational_growth/association.rs"]
mod association;
#[allow(dead_code)]
#[path = "method_learning/context.rs"]
mod context;
#[allow(dead_code)]
#[path = "working_memory/task.rs"]
mod earlier;
#[allow(dead_code)]
#[path = "method_learning/edit.rs"]
mod edit;
#[allow(dead_code)]
#[path = "relational_growth/experience.rs"]
mod experience;
#[allow(dead_code)]
#[path = "continual_math/learner.rs"]
mod learner;
#[allow(dead_code)]
#[path = "method_learning/paper.rs"]
mod paper;
#[allow(dead_code)]
#[path = "method_learning/run.rs"]
mod raw;
#[allow(dead_code)]
#[path = "method_learning/retention.rs"]
mod retention;

#[allow(dead_code)]
#[path = "method_learning/train.rs"]
mod train;
use cra_general::{
    lm::{GeneralCraLm, working::WorkingMode},
    train::Trainer,
};
use learner::{Example, Pool, generate};
use serde_json::{Value, json};
use std::{
    env, fs,
    path::{Path, PathBuf},
};
type R<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;
const SEEDS: [u64; 3] = [101, 211, 307];
const OLD: &str = "experiments/verification/cra-relational-growth-v1";
const ROOT: &str = "experiments/verification";
fn parent(seed: u64) -> PathBuf {
    env::var_os("CRA_SKILL_PARENT")
        .map(PathBuf::from)
        .unwrap_or_else(|| "experiments/runs/cra-skill-growth-v1/confirm".into())
        .join(format!("grown-{seed}.ckpt"))
}
fn read(tag: &str) -> R<Vec<Example>> {
    fs::read_to_string(format!("{OLD}/{tag}.txt"))?
        .lines()
        .map(experience::unpack)
        .collect()
}
fn weights(t: &Trainer) -> usize {
    t.model().weights().iter().map(|(_, w)| w.numel()).sum()
}
fn save(path: &Path, v: &Value) -> R<()> {
    use std::io::Write;
    fs::File::create_new(path)?.write_all(&serde_json::to_vec(v)?)?;
    Ok(())
}
fn workers(f: impl Fn(u64) -> R<()> + Sync) -> R<()> {
    std::thread::scope(|s| {
        let f = &f;
        let handles = SEEDS.map(|seed| s.spawn(move || f(seed)));
        for h in handles {
            h.join().expect("worker")?;
        }
        Ok(())
    })
}
use raw as run;
#[allow(dead_code)]
#[path = "number_dynamics/engine.rs"]
mod engine;
#[allow(dead_code)]
#[path = "observational/exam.rs"]
mod exam;
#[allow(dead_code)]
#[path = "skill_growth/grow.rs"]
mod grow;
#[allow(dead_code)]
#[path = "observational/learn.rs"]
mod learn;
#[allow(dead_code)]
#[path = "skill_growth/live.rs"]
mod live;
#[allow(dead_code)]
#[path = "observational/world.rs"]
mod machine;
#[allow(dead_code)]
#[path = "skill_growth/practice.rs"]
mod practice;
#[allow(dead_code)]
#[path = "number_dynamics/protocol.rs"]
mod protocol;
#[allow(dead_code)]
#[path = "number_dynamics/runtime.rs"]
mod runtime;
// The inherited rehearsal source shares imports with these two modules.
#[allow(dead_code)]
#[path = "skill_growth/audit.rs"]
mod audit;
#[allow(dead_code)]
#[path = "skill_growth/world.rs"]
mod world;
use cra_general::rng::SplitMix64;
use earlier::pick;

#[path = "inquiry/arena.rs"]
mod arena;
#[path = "inquiry/course.rs"]
mod course;
#[path = "inquiry/grade.rs"]
mod grade;

fn inherited(seed: u64) -> PathBuf {
    env::var_os("CRA_OBSERVATION_PARENT")
        .map(PathBuf::from)
        .unwrap_or_else(|| "experiments/runs/cra-observation-v1/settle".into())
        .join(format!("grown-{seed}.ckpt"))
}
// Standalone forward. Neither a bench instance nor its seed is needed.
fn act(file: &str, left: &str, right: &str, peer: &str, visible: &str, trial: &[String]) -> R<()> {
    use arena::*;
    let parse = |s: &str| -> R<bool> {
        match s {
            "+" => Ok(true),
            "-" => Ok(false),
            _ => Err("feedback must be + or -".into()),
        }
    };
    let shown = if visible == "?" {
        None
    } else {
        Some(parse(visible)?)
    };
    let mut v = encode([left, right], peer.parse()?, shown)?;
    match trial {
        [] => (),
        [a, y] => {
            let key = a.parse()?;
            if !ACT.contains(&key) {
                return Err("motor outside alphabet".into());
            }
            v = append(&v, key, if parse(y)? { 28 } else { 29 });
        }
        _ => return Err("expected an action and its reading".into()),
    }
    let t = Trainer::load_checkpoint(file)?;
    let choice = t
        .model()
        .choose_events(std::slice::from_ref(&v), CUE, &ACT, None)?[0];
    println!("{}", json!({"input":v,"action":choice}));
    Ok(())
}
fn main() -> R<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    match args.as_slice() {
        [cmd, file, left, right, peer, shown, tail @ ..] if cmd == "act" => { act(file, left, right, peer, shown, tail) },
        [cmd, src, out, n] if matches!(cmd.as_str(), "train" | "refine" | "expand" | "retain" | "regret" | "uniform") => {
            let n: usize = n.parse()?;
            if n == 0 {
                return Err("positive schedule required".into());
            }
            fs::create_dir(out)?;
            workers(|s| course::run(cmd, Path::new(src), Path::new(out), s, n))
        }
        [cmd, src, out] if cmd == "transfer" => {
            fs::create_dir(out)?;
            workers(|s| grade::transfer(Path::new(src), Path::new(out), s))
        }
        [cmd, src, out] if cmd == "score" => {
            fs::create_dir(out)?;
            workers(|s| grade::run(Path::new(src), Path::new(out), s))
        }
        _ => {
            Err("inquiry (train|refine|expand|retain|regret|uniform) SRC OUT N | (score|transfer) SRC OUT | act CHECKPOINT TEXT1 TEXT2 PEER +/-/? [ACTION +/-]".into())
        }
    }
}
