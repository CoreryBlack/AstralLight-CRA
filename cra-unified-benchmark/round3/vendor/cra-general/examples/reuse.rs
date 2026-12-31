//! Online delayed influence experiment. Use duration for frozen exams.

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

#[allow(dead_code)]
#[path = "inquiry/arena.rs"]
mod arena;
#[allow(dead_code)]
mod trial {
    include!("reuse/world.rs");
}
fn inherited(seed: u64) -> PathBuf {
    PathBuf::from("experiments/runs/cra-unified-v1/linked").join(format!("grown-{seed}.ckpt"))
}
fn main() -> R<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    if let [command, src, out] = args.as_slice() {
        if command == "cold" {
            fs::create_dir(out)?;
            return workers(|seed| trial::cold(Path::new(src), Path::new(out), seed));
        }
    }
    let [out, arm, steps] = args.as_slice() else {
        return Err("reuse OUT ARM STEPS".into());
    };
    let n = steps.parse()?;
    fs::create_dir(out)?;
    workers(|seed| trial::fit(Path::new(out), seed, n, arm))
}
fn stream(m: &GeneralCraLm, rows: &[Vec<u32>]) -> R<cra_general::lm::working::EventBatch> {
    let n = m.config().vocab_size;
    let mut steps = (0..rows[0].len())
        .map(|j| rows.iter().map(|v| v[j]).collect())
        .collect::<Vec<Vec<u32>>>();
    steps.push(vec![arena::CUE; rows.len()]);
    Ok(cra_general::lm::working::EventBatch {
        events: cra_general::lm::TokenBatch::from_i64(vec![n, 1], (0..n as i64).collect(), None)?,
        steps,
    })
}
