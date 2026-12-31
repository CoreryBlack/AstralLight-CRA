//! Controlled continuation from native_training V1, no new trainable tensors.
#[path = "native_training/world.rs"]
mod original;
#[path = "working_memory/score.rs"]
pub(crate) mod score;
#[path = "working_memory/task.rs"]
mod task;
use cra_general::{
    core::evolution::ReadMode,
    lm::{GeneralCraLm, working::WorkingMode},
    train::{TrainConfig, Trainer},
};
use serde_json::{Value, json};
use std::{env, fs, path::Path};
type R<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;
const ROOT: &str = "experiments/runs/cra-native-training-v1/run-01";
const SEEDS: [u64; 3] = [101, 211, 307];
const TRAIN: u64 = 0x4100_0000;
const REVIEW: u64 = 0x4200_0000;
const UPDATES: u64 = 4800;
const LR: f64 = 0.003;

#[cfg(test)]
fn fresh(seed: u64) -> cra_general::Result<GeneralCraLm> {
    GeneralCraLm::fresh(30, 32, 8, seed)
}
fn base(seed: u64) -> R<GeneralCraLm> {
    let dir = env::var_os("CRA_V1_CHECKPOINTS")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| ROOT.into());
    let t = Trainer::load_checkpoint(dir.join(format!("episode-{seed}.ckpt")))?;
    assert_eq!(t.step_count(), 320);
    let m = t.model();
    assert_eq!(
        m.weights().iter().map(|(_, t)| t.numel()).sum::<usize>(),
        8478
    );
    Ok(m.clone())
}
fn run(dir: &Path, seed: u64, arm: &str, mode: WorkingMode, review: bool) -> R<Value> {
    let mut t = Trainer::new(
        base(seed)?,
        TrainConfig {
            lr: LR,
            beta1: 0.9,
            beta2: 0.95,
            epsilon: 1e-8,
            weight_decay: 0.,
            max_grad_norm: 1.,
        },
    )?;
    let mut losses = vec![];
    let mut avg = [0.; 3];
    for i in 0..UPDATES {
        let (w, b, y) = task::train(TRAIN + i, 40, arm == "paired")?;
        let st = t.train_events(&w.support, &b, &y, mode, LR)?;
        avg[0] += st.loss / 200.;
        avg[1] += st.grad_norm / 200.;
        if review && (i + 1) % 8 == 0 {
            let e = original::world(REVIEW + i / 8, true, false)?;
            let r = t.train_episode(&e.support, &e.queries, &e.labels, ReadMode::Full, LR)?;
            avg[2] += r.loss / 25.;
        }
        if (i + 1) % 200 == 0 {
            if (i + 1) % 1200 == 0 {
                eprintln!("{seed} {arm} {} {:.5} review {:.5}", i + 1, avg[0], avg[2]);
            }
            losses.push(avg);
            avg = [0.; 3];
        }
    }
    let path = dir.join(format!("{arm}-{seed}.ckpt"));
    t.save_checkpoint(&path)?;
    let mut loaded = Trainer::load_checkpoint(path)?;
    let steps = UPDATES + if review { UPDATES / 8 } else { 0 };
    assert_eq!(loaded.step_count(), steps);
    assert_eq!(loaded.model().weights(), t.model().weights());
    let (w, b, y) = task::train(TRAIN + UPDATES, 40, arm == "paired")?;
    let next = |x: &mut Trainer| x.train_events(&w.support, &b, &y, mode, LR);
    assert_eq!(next(&mut t)?, next(&mut loaded)?);
    assert_eq!(loaded.model().weights(), t.model().weights());
    Ok(json!({"seed":seed,"arm":arm,"updates":steps,"blocks":losses,"resume":true}))
}

fn train(dir: &Path) -> R<()> {
    fs::create_dir(dir)?;
    let mut rows = vec![];
    for (name, mode, review) in [
        ("retain", WorkingMode::Learned, true),
        ("paired", WorkingMode::Learned, true),
        ("overwrite", WorkingMode::Overwrite, true),
        ("no_review", WorkingMode::Learned, false),
        ("unfiltered", WorkingMode::UnfilteredProposal, true),
    ] {
        std::thread::scope(|scope| -> R<()> {
            let jobs = SEEDS.map(|s| scope.spawn(move || run(dir, s, name, mode, review)));
            for j in jobs {
                rows.push(j.join().expect("training worker")?);
            }
            Ok(())
        })?;
    }
    let results = json!({"blocks_of":200,"columns":["task_nll","task_grad_norm","review_nll_or_zero"],
        "task_key":TRAIN,"review_key":REVIEW,"lr":LR,"task_steps":UPDATES,"runs":rows});
    fs::write(
        dir.join("trace.json"),
        serde_json::to_string_pretty(&results)?,
    )?;
    Ok(())
}
fn main() -> R<()> {
    let args: Vec<_> = env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("train") if args.len() == 3 => train(Path::new(&args[2])),
        Some("score") if args.len() == 3 => score::score(Path::new(&args[2])),
        _ => Err("usage: working_memory train NEW_DIR | score DIR".into()),
    }
}
