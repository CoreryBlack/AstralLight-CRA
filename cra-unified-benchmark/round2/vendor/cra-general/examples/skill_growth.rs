//! Learn reusable programs and dependency decisions using a single fixed-size CRA.
#[path = "relational_growth/association.rs"]
#[allow(dead_code)]
mod association;
#[path = "method_learning/context.rs"]
#[allow(dead_code)]
mod context;
#[path = "working_memory/task.rs"]
mod earlier;
#[path = "method_learning/edit.rs"]
mod edit;
#[path = "relational_growth/experience.rs"]
#[allow(dead_code)]
mod experience;
#[path = "continual_math/learner.rs"]
#[allow(dead_code)]
mod learner;
#[path = "method_learning/paper.rs"]
#[allow(dead_code)]
mod paper;
#[path = "method_learning/run.rs"]
mod raw;
#[path = "method_learning/retention.rs"]
mod retention;

#[path = "method_learning/train.rs"]
#[allow(dead_code)]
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
    env::var_os("CRA_NUMBER_PARENT")
        .map(PathBuf::from)
        .unwrap_or_else(|| "experiments/runs/cra-number-dynamics-v1/compact".into())
        .join(format!("compact-{seed}.ckpt"))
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
#[path = "skill_growth/audit.rs"]
mod audit;
#[path = "number_dynamics/engine.rs"]
#[allow(dead_code)]
mod engine;
#[path = "skill_growth/grow.rs"]
mod grow;
#[path = "skill_growth/live.rs"]
mod live;
#[path = "skill_growth/practice.rs"]
mod practice;
#[path = "number_dynamics/protocol.rs"]
mod protocol;
#[path = "number_dynamics/runtime.rs"]
#[allow(dead_code)]
mod runtime;
#[path = "skill_growth/world.rs"]
mod world;
fn main() -> R<()> {
    let a = env::args().skip(1).collect::<Vec<_>>();
    match a.as_slice() {
        [cmd, out] if cmd == "grow" => {
            fs::create_dir(out)?;
            workers(|seed| grow::discover(Path::new(out), seed))
        }
        [cmd, src, out]
            if matches!(
                cmd.as_str(),
                "train" | "retain" | "stabilize" | "preserve" | "confirm"
            ) =>
        {
            fs::create_dir(out)?;
            let (src, out) = (Path::new(src), Path::new(out));
            workers(|seed| match cmd.as_str() {
                "train" => practice::fit(src, out, seed),
                "retain" => practice::retain(src, out, seed),
                "stabilize" => practice::stabilize(src, out, seed),
                _ => practice::preserve(src, out, seed, cmd == "confirm"),
            })
        }
        [cmd, path, mode, q] if cmd == "ask" => live::ask(Path::new(path), mode, q),
        [cmd, src, phase, out] if cmd == "score" => {
            fs::create_dir(out)?;
            workers(|seed| audit::check(Path::new(src), phase, Path::new(out), seed))
        }
        _ => Err(concat!(
            "usage: skill_growth grow OUT | train DISCOVERY OUT | ",
            "(retain|stabilize|preserve|confirm) RUN OUT | ",
            "score RUN PHASE OUT | ask CHECKPOINT MODE EXPR"
        )
        .into()),
    }
}
