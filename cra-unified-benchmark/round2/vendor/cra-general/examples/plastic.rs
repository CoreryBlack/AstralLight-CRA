//! Shared plasticity under a matched, non-adaptive task stream.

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
#[allow(dead_code)]
mod training {
    include!("plastic/fit.rs");
}
#[path = "unified/check.rs"]
mod check;
#[path = "plastic/scope.rs"]
mod scope;
fn inherited(seed: u64) -> PathBuf {
    PathBuf::from("experiments/runs/cra-unified-v1/linked").join(format!("grown-{seed}.ckpt"))
}
fn main() -> R<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    let (op, dir, extra, variant) = match args.as_slice() {
        [a, b, c, d] => (a, b, c, d),
        _ => return Err("fit OUT STEPS MODE | score/retain SRC OUT MODE".into()),
    };
    let mode = match variant.as_str() {
        "local" => WorkingMode::LocalPlastic,
        "hold-local" => WorkingMode::HoldLocal(1),
        "plastic" => WorkingMode::Plastic,
        "hold" => WorkingMode::HoldPlastic(1),
        "linked" => WorkingMode::Linked,
        "off" => WorkingMode::Learned,
        "freeze" => WorkingMode::FreezeLinks(1),
        _ => return Err("invalid mode".into()),
    };
    match op.as_str() {
        "scope" if matches!(mode, WorkingMode::Plastic | WorkingMode::LocalPlastic) => {
            fs::create_dir(extra)?;
            workers(|s| scope::audit(Path::new(dir), Path::new(extra), s, mode))
        }
        "fit" => {
            let n = extra.parse()?;
            fs::create_dir(dir)?;
            workers(|s| training::fit(Path::new(dir), s, n, mode))
        }
        "rewind" if mode == WorkingMode::LocalPlastic => {
            fs::create_dir(extra)?;
            workers(|seed| {
                let t =
                    Trainer::load_checkpoint(Path::new(dir).join(format!("grown-{seed}.ckpt")))?;
                let mut m = t.model().clone();
                let start = Trainer::load_checkpoint(inherited(seed))?;
                // Each panel event is one token, so normal embedding lookup only
                // touches row zero. Rewind just the recurrent coefficients in a copy.
                assert!(m.config().max_tokens > 4);
                let name = "position_embedding.weight";
                let offset = (m.config().max_tokens - 4) * m.config().width;
                let initial = &start.model().weights().tensor(name).unwrap().data()[offset..];
                let current = &mut m.weights_mut().tensor_mut(name).unwrap().data_mut()[offset..];
                let delta = current
                    .iter()
                    .zip(initial)
                    .map(|(x, y)| (x - y).powi(2))
                    .sum::<f64>()
                    .sqrt();
                current.copy_from_slice(initial);
                save(
                    &Path::new(extra).join(format!("delta-{seed}.json")),
                    &json!(delta),
                )?;
                check::score_model(&m, t.step_count(), Path::new(extra), seed, mode)
            })
        }
        "catalog" => {
            fs::create_dir(extra)?;
            workers(|seed| {
                let t =
                    Trainer::load_checkpoint(Path::new(dir).join(format!("grown-{seed}.ckpt")))?;
                let m = t.model();
                let parent = Trainer::load_checkpoint(inherited(seed))?;
                let g = learn::Guard::new(parent.model())?;
                let cells =
                    runtime::next(m, &g.cells.iter().map(|v| v.0.clone()).collect::<Vec<_>>())?;
                let keys = m.cognitive_tokens(&g.keys.iter().map(|v| v.cue).collect::<Vec<_>>())?;
                let mut result = json!({"cells":g.cells.len(),"changed_cells":g.cells.iter().zip(cells).filter(|(v,y)|v.1!=*y).count(),"keys":keys.len(),"changed_keys":g.keys.iter().zip(keys).filter(|(v,y)|v.token!=*y).count()});
                result["status"] = match live::Bridge::load(m) {
                    Err(e) => json!(format!("bridge: {e}")),
                    Ok(b) => match m.recall_catalog(b.marks.len()) {
                        Err(e) => json!(format!("catalog: {e:?}")),
                        Ok(_) => json!("loaded"),
                    },
                };
                save(
                    &Path::new(extra).join(format!("catalog-{seed}.json")),
                    &result,
                )
            })
        }
        "retain" => {
            fs::create_dir(extra)?;
            workers(|seed| {
                let t =
                    Trainer::load_checkpoint(Path::new(dir).join(format!("grown-{seed}.ckpt")))?;
                let mut scores = json!({});
                for tag in ["history", "chain"] {
                    let rows = read(tag)?;
                    let prompts = rows.iter().map(|r| r.prompt.as_str()).collect::<Vec<_>>();
                    let answers = generate(t.model(), &prompts, mode)?;
                    let hits = rows
                        .iter()
                        .zip(answers)
                        .map(|(q, p)| usize::from(q.answer == p))
                        .collect::<Vec<_>>();
                    scores[tag] = json!({"hits":hits,"correct":hits.iter().sum::<usize>()});
                }
                for gap in [8, 32] {
                    scores[format!("fresh{gap}")] =
                        exam::memory_with_mode(t.model(), gap, 0xe641_7900, mode)?;
                }
                save(
                    &Path::new(extra).join(format!("scores-{seed}.json")),
                    &scores,
                )
            })
        }
        "score" => {
            fs::create_dir(extra)?;
            workers(|s| check::score(Path::new(dir), Path::new(extra), s, mode))
        }
        _ => Err("bad command".into()),
    }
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
