//! Distill induced transitions into the existing weights and test a fixed scan protocol.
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
    env::var_os("CRA_METHOD_PARENT")
        .map(PathBuf::from)
        .unwrap_or_else(|| "experiments/runs/cra-method-learning-v1/final".into())
        .join(format!("lexical-{seed}.ckpt"))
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
#[path = "number_dynamics/audit.rs"]
mod audit;
#[path = "number_dynamics/engine.rs"]
mod engine;
#[path = "number_dynamics/feedback.rs"]
mod feedback;
#[path = "number_dynamics/induce.rs"]
mod induce;
#[path = "number_dynamics/protocol.rs"]
mod protocol;
#[path = "number_dynamics/runtime.rs"]
mod runtime;
#[path = "number_dynamics/study.rs"]
mod study;
fn output(path: &str) -> R<&Path> {
    let dir = Path::new(path);
    fs::create_dir(dir)?;
    Ok(dir)
}

fn main() -> R<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    match args.as_slice() {
        [cmd, ckpt, q] if cmd == "ask" => engine::ask(Path::new(ckpt), q),
        [cmd, dir] if cmd == "discover" => study::discover(output(dir)?),
        [cmd, src, dest, arm] if cmd == "train" => {
            let dir = output(dest)?;
            workers(|s| study::fit(Path::new(src), dir, arm, s))
        }
        [cmd, src, main, dest] if cmd == "refine" => {
            let dir = output(dest)?;
            workers(|s| study::refine(Path::new(src), Path::new(main), dir, s))
        }
        [cmd, src, dest]
            if matches!(
                cmd.as_str(),
                "balance" | "protect" | "finish" | "conserve" | "compact" | "score"
            ) =>
        {
            let dir = output(dest)?;
            let task = match cmd.as_str() {
                "balance" => study::balance,
                "finish" => study::finish,
                "conserve" => study::conserve,
                "compact" => study::compact,
                "protect" => study::protect,
                _ => audit::check,
            };
            workers(|s| task(Path::new(src), dir, s))
        }
        _ => Err(concat!(
            "usage: number_dynamics discover NEW_DIR | train COURSE NEW_DIR learn|shuffle | ",
            "refine COURSE MAIN NEW_DIR | protect RUN NEW_DIR | balance RUN NEW_DIR | ",
            "finish RUN NEW_DIR | conserve RUN NEW_DIR | compact RUN NEW_DIR | score RUN NEW_DIR | ask CKPT TEXT"
        )
        .into()),
    }
}
