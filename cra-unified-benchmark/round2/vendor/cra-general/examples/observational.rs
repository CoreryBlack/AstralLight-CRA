//! Ground partial observations in the causal language model through motor feedback.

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
#[path = "observational/exam.rs"]
mod exam;
#[allow(dead_code)]
#[path = "skill_growth/grow.rs"]
mod grow;
#[path = "observational/learn.rs"]
mod learn;
#[allow(dead_code)]
#[path = "skill_growth/live.rs"]
mod live;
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

fn main() -> R<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    match args.as_slice() {
        [cmd, out, steps] if cmd == "train" => {
            let n = steps.parse()?;
            fs::create_dir(out)?;
            workers(|s| learn::run(Path::new(out), s, n))
        }
        [cmd, dir, out, steps]
            if matches!(
                cmd.as_str(),
                "refine" | "conserve" | "bind" | "joint" | "protect" | "settle"
            ) =>
        {
            let n = steps.parse()?;
            fs::create_dir(out)?;
            let (src, dst) = (Path::new(dir), Path::new(out));
            workers(|s| match cmd.as_str() {
                "refine" => learn::refine(src, dst, s, n),
                "conserve" | "bind" => learn::conserve(src, dst, s, n, cmd == "bind"),
                "settle" => learn::settle(src, dst, s, n),
                _ => learn::joint(src, dst, s, n, cmd == "protect"),
            })
        }
        [cmd, dir, out] if cmd == "score" => {
            fs::create_dir(out)?;
            workers(|s| exam::run(Path::new(dir), Path::new(out), s))
        }
        [cmd, file, shop, x, y, k] if cmd == "act" => {
            let t = Trainer::load_checkpoint(file)?;
            let (panel, order, lights) = (x.parse()?, y.parse()?, k.parse()?);
            if !matches!(shop.as_str(), "a" | "b") || panel >= 6 || order >= 6 || lights >= 8 {
                return Err("invalid shop, badge or indicator".into());
            }
            let task = machine::Task {
                panel,
                order,
                lights,
                noise: 0,
                phrasing: 0,
            };
            let view = exam::imagined(t.model(), task, shop == "b", "recall")?;
            let z = t
                .model()
                .motor_logits(&[(&view, machine::YES)], &machine::ACT)?;
            let action = (0..z[0].len())
                .max_by(|&a, &b| z[0][a].total_cmp(&z[0][b]))
                .unwrap();
            println!(
                "{}",
                json!({"context":machine::Machine::label(task,shop=="b"),"lights":lights,"recalled":&view[1..12],"motor":machine::ACT[action]})
            );
            Ok(())
        }
        _ => Err(concat!(
            "observational train OUT N | (refine|conserve|bind|joint|protect|settle) SRC OUT N | ",
            "score RUN OUT | act CHECKPOINT a|b PANEL ORDER LIGHTS"
        )
        .into()),
    }
}
