#![forbid(unsafe_code)]
//! `cra-general` training CLI.
//!
//! Usage:
//!
//! ```text
//! cargo run --release -p cra-general --bin cra-general -- --steps 50 --seed 0
//! ```
//!
//! The binary trains the fixed-seed causal CRA-LM on the deterministic cyclic
//! bigram task used by the training smoke test, prints the per-step training
//! loss, and exits successfully only when the loss is finite and strictly lower
//! than the initial loss.

use std::env;
use std::process::ExitCode;

use cra_general::lm::{GeneralCraLm, TokenBatch};
use cra_general::train::{TrainConfig, Trainer};
use cra_general::{LmConfig, Mask, init_lm};

const VOCAB: usize = 16;
const WIDTH: usize = 8;
const SLOTS: usize = 1;
const PAIR_CAP: usize = 2;
const TOKENS: usize = 16;
const TRAIN_SEQUENCES: usize = 12;
const LEARNING_RATE: f64 = 0.05;

fn batch(offsets: impl IntoIterator<Item = usize>) -> TokenBatch {
    let offsets: Vec<usize> = offsets.into_iter().collect();
    let mut ids = Vec::with_capacity(offsets.len() * TOKENS);
    for offset in offsets {
        for position in 0..TOKENS {
            ids.push(((offset + 5 * position) % VOCAB) as i64);
        }
    }
    let shape = vec![ids.len() / TOKENS, TOKENS];
    let mask = Mask::new(shape.clone(), vec![true; ids.len()]).expect("all-true mask");
    TokenBatch::from_i64(shape, ids, Some(mask)).expect("token batch")
}

fn train_config() -> TrainConfig {
    TrainConfig {
        lr: LEARNING_RATE,
        beta1: 0.9,
        beta2: 0.95,
        epsilon: 1e-8,
        weight_decay: 0.0,
        max_grad_norm: 1.0,
    }
}

fn parse_args() -> Result<(usize, u64), String> {
    let mut steps = 50usize;
    let mut seed = 0u64;
    let mut args = env::args().skip(1);
    while let Some(argument) = args.next() {
        match argument.as_str() {
            "--steps" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--steps requires a value".to_owned())?;
                steps = value
                    .parse()
                    .map_err(|error| format!("invalid --steps {value:?}: {error}"))?;
            }
            "--seed" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--seed requires a value".to_owned())?;
                seed = value
                    .parse()
                    .map_err(|error| format!("invalid --seed {value:?}: {error}"))?;
            }
            "--help" | "-h" => {
                println!("usage: cra-general [--steps N] [--seed S]");
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    if steps == 0 {
        return Err("--steps must be positive".to_owned());
    }
    Ok((steps, seed))
}

fn run() -> Result<(), String> {
    let (steps, seed) = parse_args()?;
    let config = LmConfig::new(VOCAB, WIDTH, SLOTS, PAIR_CAP, TOKENS)
        .map_err(|error| format!("configuration: {error}"))?;
    let model = GeneralCraLm::new(config, init_lm(&config, seed))
        .map_err(|error| format!("model: {error}"))?;
    let train = batch(0..TRAIN_SEQUENCES);
    let (initial, supervised) = model
        .next_token_loss(&train)
        .map_err(|error| format!("initial loss: {error}"))?;
    if !initial.is_finite() || initial <= 0.0 {
        return Err(format!(
            "initial loss is not a positive finite value: {initial}"
        ));
    }
    println!("seed {seed} steps {steps} initial {initial:.12} supervised {supervised}");

    let mut trainer =
        Trainer::new(model, train_config()).map_err(|error| format!("trainer: {error}"))?;
    for step in 1..=steps {
        let report = trainer
            .train_step(&train, LEARNING_RATE)
            .map_err(|error| format!("step {step}: {error}"))?;
        if !report.loss.is_finite() || report.loss <= 0.0 {
            return Err(format!(
                "step {step} loss is not positive and finite: {:?}",
                report.loss
            ));
        }
        // Print the loss *after* the update so the printed step count matches
        // the design calibration (`step 50` == 50 committed updates).
        let (loss, _) = trainer
            .model()
            .next_token_loss(&train)
            .map_err(|error| format!("step {step} post-update loss: {error}"))?;
        if !loss.is_finite() || loss <= 0.0 {
            return Err(format!(
                "step {step} post-update loss is not positive and finite: {loss:?}"
            ));
        }
        println!("step {step} loss {loss:.12}");
    }

    let (final_loss, _) = trainer
        .model()
        .next_token_loss(&train)
        .map_err(|error| format!("final loss: {error}"))?;
    println!("final {final_loss:.12}");
    if !final_loss.is_finite() || final_loss >= initial {
        return Err(format!(
            "final loss {final_loss} did not improve on initial {initial}"
        ));
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}
