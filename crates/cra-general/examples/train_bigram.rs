//! Train the causal CRA-LM on a tiny deterministic bigram task.
//!
//! Run with:
//!
//! ```text
//! cargo run -p cra-general --example train_bigram
//! ```
//!
//! The example builds a fixed-seed model, trains for 200 full-batch AdamW
//! steps on a cyclic bigram stream, and prints the loss curve. It exits
//! successfully only when the final training loss is finite and lower than the
//! initial loss.

use cra_general::lm::{GeneralCraLm, TokenBatch};
use cra_general::train::{TrainConfig, Trainer};
use cra_general::{LmConfig, Mask, init_lm};

const VOCAB: usize = 8;
const WIDTH: usize = 8;
const SLOTS: usize = 1;
const PAIR_CAP: usize = 2;
const TOKENS: usize = 16;
const SEQUENCES: usize = 8;
const STEPS: usize = 200;
const LR: f64 = 0.05;

fn batch(offsets: impl IntoIterator<Item = usize>) -> TokenBatch {
    let offsets: Vec<usize> = offsets.into_iter().collect();
    let mut ids = Vec::with_capacity(offsets.len() * TOKENS);
    for offset in offsets {
        for position in 0..TOKENS {
            ids.push(((offset + position) % VOCAB) as i64);
        }
    }
    let shape = vec![ids.len() / TOKENS, TOKENS];
    let mask = Mask::new(shape.clone(), vec![true; ids.len()]).expect("all-true mask");
    TokenBatch::from_i64(shape, ids, Some(mask)).expect("token batch")
}

fn main() {
    let config = LmConfig::new(VOCAB, WIDTH, SLOTS, PAIR_CAP, TOKENS).expect("lm config");
    let model = GeneralCraLm::new(config, init_lm(&config, 0)).expect("model");
    let train = batch(0..SEQUENCES);

    let (initial, supervised) = model.next_token_loss(&train).expect("initial loss");
    println!("initial loss {initial:.8} ({supervised} supervised pairs)");

    let mut trainer = Trainer::new(
        model,
        TrainConfig {
            lr: LR,
            beta1: 0.9,
            beta2: 0.95,
            epsilon: 1e-8,
            weight_decay: 0.0,
            max_grad_norm: 1.0,
        },
    )
    .expect("trainer");

    let mut last = initial;
    for step in 1..=STEPS {
        let report = trainer
            .train_step(&train, LR)
            .unwrap_or_else(|error| panic!("training step {step} failed: {error}"));
        last = report.loss;
        if step % 20 == 0 || step == 1 {
            let (train_loss, _) = trainer
                .model()
                .next_token_loss(&train)
                .expect("post-step loss");
            println!(
                "step {step:3} report {:.8} train {train_loss:.8} clip {:.4}",
                report.loss, report.clipping_scale
            );
        }
    }

    let (final_loss, _) = trainer.model().next_token_loss(&train).expect("final loss");
    println!("final loss {final_loss:.8} (last report {last:.8})");
    assert!(
        final_loss.is_finite() && final_loss < initial,
        "training must reduce a finite loss: initial {initial}, final {final_loss}"
    );
}
