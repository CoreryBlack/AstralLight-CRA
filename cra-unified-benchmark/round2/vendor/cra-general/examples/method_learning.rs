//! Learn control from the model's own replay, then execute with weights alone.
#[path = "relational_growth/association.rs"]
#[allow(dead_code)]
mod association;
#[path = "method_learning/context.rs"]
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
mod paper;
#[path = "method_learning/retention.rs"]
mod retention;
#[path = "method_learning/run.rs"]
mod run;
#[path = "method_learning/score.rs"]
mod score;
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
    env::var_os("CRA_RELATION_PARENT")
        .map(PathBuf::from)
        .unwrap_or_else(|| "experiments/runs/cra-relational-growth-v1/final-02".into())
        .join(format!("linked-{seed}-d.ckpt"))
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
fn main() -> R<()> {
    let a = env::args().collect::<Vec<_>>();
    let directory = |i: usize| -> R<&Path> {
        let dir = Path::new(&a[i]);
        fs::create_dir(dir)?;
        Ok(dir)
    };
    match a.get(1).map(String::as_str) {
        Some("train") if a.len() == 3 => {
            let dir = directory(2)?;
            for arm in ["induced", "scrambled", "replay"] {
                workers(|seed| train::fit(seed, arm, dir))?;
            }
            Ok(())
        }
        Some("grow") if a.len() == 4 => {
            let out = directory(3)?;
            for arm in context::ARMS {
                workers(|s| context::grow(Path::new(&a[2]), out, arm, s))?;
            }
            Ok(())
        }
        Some("consolidate") if a.len() == 4 => {
            let out = directory(3)?;
            for arm in context::FINAL {
                workers(|s| context::consolidate(Path::new(&a[2]), out, arm, s))?;
            }
            Ok(())
        }
        Some("score") if a.len() == 4 => {
            let out = directory(3)?;
            workers(|s| score::check(Path::new(&a[2]), out, s))
        }
        Some("ask") if matches!(a.len(), 4 | 5) => {
            let t = Trainer::load_checkpoint(&a[2])?;
            let text = a[3]
                .replace(char::is_whitespace, "")
                .replace('×', "*")
                .replace('÷', "/")
                .replace('−', "-");
            let text = text.strip_suffix('=').unwrap_or(&text);
            if text.is_empty() || text.contains('=') {
                return Err("expected an expression without a supplied answer".into());
            }
            let mut input = run::Input::plain(text);
            if let Some(world) = a.get(4) {
                input.mode = context::mode(world)?;
            }
            let mut buffer = input.words.clone();
            let trace = run::execute(t.model(), &[input])?.pop().unwrap();
            let mut steps = vec![];
            for (start, width, left, right, result) in trace.edits {
                let query = buffer[start..start + width].concat();
                buffer.splice(start - left..start + width + right, [result.clone()]);
                steps.push(json!({"query":query,"prediction":result,"state":buffer.concat()}));
            }
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({"steps":steps,"answer":trace.answer}))?
            );
            Ok(())
        }
        _ => Err(concat!(
            "usage: method_learning train NEW_DIR | grow TRIAL NEW_DIR | ",
            "consolidate GROW NEW_DIR | ",
            "score TRAIN_DIR OUT | ask CHECKPOINT TEXT [A|B|C]"
        )
        .into()),
    }
}
