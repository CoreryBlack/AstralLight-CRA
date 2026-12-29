//! Reproducible paired trial. The train and score commands never share
//! mutable model state, support data, or optimizer buffers.
#[path = "native_training/score.rs"]
mod score;
#[path = "native_training/world.rs"]
mod world;
use cra_general::{
    core::evolution::ReadMode,
    lm::GeneralCraLm,
    train::{TrainConfig, Trainer},
};
use serde_json::{Value, json};
use std::{fs, path::Path};
use world::{V, world};

type AnyResult<T> = Result<T, Box<dyn std::error::Error>>;
const SEEDS: [u64; 3] = [101, 211, 307];
const STEPS: u64 = 320;
const EXTENDED: u64 = 960;
const LR: f64 = 0.003;
const TRAIN_START: u64 = 0x1000_0000;
fn fresh(seed: u64) -> cra_general::Result<GeneralCraLm> {
    GeneralCraLm::fresh(V, 32, 8, seed)
}

#[derive(Clone, Copy)]
enum Arm {
    Episode,
    NoSupport,
    Address,
    Delay,
    Extended,
}

fn run(dir: &Path, seed: u64, experiment: Arm) -> AnyResult<Value> {
    use Arm::*;
    let (arm, warm, read, delay) = match experiment {
        Episode => ("episode", true, ReadMode::Full, 0),
        NoSupport => ("no_support", false, ReadMode::Full, 0),
        Address => ("address", true, ReadMode::AddressOnly, 0),
        Delay => ("delay", true, ReadMode::Full, 1),
        Extended => ("extended", true, ReadMode::Full, 1),
    };
    let episode = |i: u64| world(TRAIN_START + i, true, false)?.delayed(TRAIN_START + i, delay);
    let name = format!("{arm}-{seed}.ckpt");
    let (mut t, end) = if matches!(experiment, Extended) {
        let restored = Trainer::load_checkpoint(dir.join(format!("delay-{seed}.ckpt")))?;
        assert_eq!(restored.step_count(), STEPS);
        (restored, EXTENDED)
    } else {
        (
            Trainer::new(
                fresh(seed)?,
                TrainConfig {
                    lr: LR,
                    beta1: 0.9,
                    beta2: 0.95,
                    epsilon: 1e-8,
                    weight_decay: 0.,
                    max_grad_norm: 1.,
                },
            )?,
            STEPS,
        )
    };
    let start = t.step_count();
    let mut trace = Vec::new();
    for i in start..end {
        let w = episode(i)?;
        let support = if warm { w.support.as_slice() } else { &[] };
        let step = t.train_episode(support, &w.queries, &w.labels, read, LR)?;
        assert_eq!(step.supervised, 16);
        assert_eq!(step.step as u64, i + 1);
        assert_eq!(t.model().evolution().observations(), 0);
        trace.push(json!([step.loss, step.grad_norm, step.clipping_scale]));
        if (i + 1) % 80 == 0 {
            let mean = trace
                .iter()
                .rev()
                .take(80)
                .map(|row| row[0].as_f64().unwrap())
                .sum::<f64>()
                / 80.;
            eprintln!("{arm} seed {seed} step {} mean NLL {mean:.5}", i + 1);
        }
    }
    let file = dir.join(&name);
    t.save_checkpoint(&file)?;
    let mut loaded = Trainer::load_checkpoint(&file)?;
    assert_eq!(t.model().weights(), loaded.model().weights());
    assert_eq!(loaded.step_count(), end);
    // Discard this extra step on both copies, no model selection or evaluation.
    let w = episode(end)?;
    let support = if warm { w.support.as_slice() } else { &[] };
    let a = t.train_episode(support, &w.queries, &w.labels, read, LR)?;
    let b = loaded.train_episode(support, &w.queries, &w.labels, read, LR)?;
    assert_eq!(a, b);
    assert_eq!(t.model().weights(), loaded.model().weights());
    Ok(
        json!({"seed":seed,"arm":arm,"start":start,"end":end,"delay":delay,"observations_per_step":if warm {74} else {0},"checkpoint":name,"resume_match":true,"steps":trace}),
    )
}

fn train(dir: &Path) -> AnyResult<()> {
    fs::create_dir(dir)?;
    let mut results = vec![];
    for seed in SEEDS {
        use Arm::*;
        for arm in [Episode, NoSupport, Address, Delay, Extended] {
            results.push(run(dir, seed, arm)?);
        }
    }
    let trace = json!({"columns":["nll","gradient_l2","clipping_scale"],"runs":results,
        "matched_steps":STEPS,"extended_steps":EXTENDED,"lr":LR,"start_key":TRAIN_START,"queries":16});
    fs::write(
        dir.join("trace.json"),
        serde_json::to_string_pretty(&trace)?,
    )?;
    Ok(())
}

fn main() -> AnyResult<()> {
    let args: Vec<_> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("train") if args.len() == 3 => train(Path::new(&args[2])),
        Some("score") if args.len() == 3 => score::score(Path::new(&args[2])),
        _ => Err("usage: native_training train NEW_DIR | score DIR".into()),
    }
}
