//! Focused numerical check for a paired, ID-only masked CE update.
//!
//! Each episode contributes one candidate-ID decision. The expected reduction
//! is the mean of the two episode losses, not a mean over all transcript
//! tokens. This test checks the actual CRA parameter gradient against finite
//! differences, then checks the first fresh-AdamW update direction.

use cra_general::lm::{GeneralCraLm, TokenBatch};
use cra_general::policy_gradient::{masked_log_probability, masked_probabilities};
use cra_general::train::{MaskedSupervisedEpisode, MaskedSupervisedTarget, TrainConfig, Trainer};
use cra_general::{LmConfig, Tensor, init_lm};

const VOCAB: usize = 4;
const WIDTH: usize = 4;
const ALLOWED: [i64; 2] = [1, 2];
const TARGETS: [i64; 2] = [2, 1];
const TRANSCRIPTS: [[i64; 3]; 2] = [[0, 3, 2], [0, 0, 1]];
const EPSILON: f64 = 1e-6;

fn config() -> LmConfig {
    LmConfig::new(VOCAB, WIDTH, 1, 1, 4).expect("valid tiny LM config")
}

fn model() -> GeneralCraLm {
    let config = config();
    GeneralCraLm::new(config, init_lm(&config, 0xB17D)).expect("valid tiny CRA model")
}

fn batch() -> TokenBatch {
    TokenBatch::from_i64(
        vec![2, 3],
        TRANSCRIPTS.iter().flatten().copied().collect(),
        None,
    )
    .expect("valid paired transcript batch")
}

fn paired_ce(model: &GeneralCraLm) -> f64 {
    let forward = model.forward_low_memory(&batch()).expect("LM forward");
    let logits = forward.logits().data();
    let row_width = VOCAB;
    let row_offsets = [row_width, 4 * row_width];
    let mut loss = 0.0;
    for sample in 0..2 {
        loss -= 0.5
            * masked_log_probability(
                &logits[row_offsets[sample]..row_offsets[sample] + row_width],
                &ALLOWED,
                TARGETS[sample],
                1.0,
            )
            .expect("valid masked candidate probability");
    }
    loss
}

fn demonstrations() -> [MaskedSupervisedEpisode; 2] {
    std::array::from_fn(|sample| MaskedSupervisedEpisode {
        token_ids: TRANSCRIPTS[sample].to_vec(),
        targets: vec![MaskedSupervisedTarget {
            token_position: 2,
            allowed_token_ids: ALLOWED.to_vec(),
            target_token_id: TARGETS[sample],
        }],
        candidate_memory: None,
        feedback_seen: None,
    })
}

#[test]
fn paired_id_only_parameter_gradient_matches_finite_difference_and_fresh_adamw() {
    let initial = model();
    let forward = initial.forward_low_memory(&batch()).expect("LM forward");
    let vocab = VOCAB;
    let mut cotangent = vec![0.0; 2 * 3 * vocab];
    for sample in 0..2 {
        let logits_row_offset = (sample * 3 + 1) * vocab;
        let probabilities = masked_probabilities(
            &forward.logits().data()[logits_row_offset..logits_row_offset + vocab],
            &ALLOWED,
            1.0,
        )
        .expect("valid masked softmax");
        for (&token, probability) in ALLOWED.iter().zip(probabilities) {
            cotangent[logits_row_offset + token as usize] =
                0.5 * (probability - f64::from(token == TARGETS[sample]));
        }
    }
    let analytic = forward
        .backward(&Tensor::from_vec(vec![2, 3, vocab], cotangent).expect("valid cotangent"))
        .expect("CRA parameter backward");

    // The bias gradient is the sum of the two selected output-row logit
    // cotangents. Its central finite difference therefore checks the true
    // CRA forward/backward path as well as the 1 / two-episodes factor.
    let analytic_bias = analytic
        .param("lm_head.bias")
        .expect("LM head bias gradient");
    let mut numeric_bias = vec![0.0; vocab];
    for coordinate in 0..vocab {
        let mut plus = initial.clone();
        plus.weights_mut()
            .tensor_mut("lm_head.bias")
            .expect("LM head bias")
            .data_mut()[coordinate] += EPSILON;
        let mut minus = initial.clone();
        minus
            .weights_mut()
            .tensor_mut("lm_head.bias")
            .expect("LM head bias")
            .data_mut()[coordinate] -= EPSILON;
        numeric_bias[coordinate] = (paired_ce(&plus) - paired_ce(&minus)) / (2.0 * EPSILON);
    }
    for coordinate in 0..vocab {
        assert!(
            (numeric_bias[coordinate] - analytic_bias[coordinate]).abs() < 1e-8,
            "bias {coordinate}: finite difference {}, autodiff {}",
            numeric_bias[coordinate],
            analytic_bias[coordinate]
        );
    }

    let mut trainer = Trainer::new(
        initial.clone(),
        TrainConfig {
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.95,
            epsilon: 1e-8,
            weight_decay: 0.0,
            max_grad_norm: 1e6,
        },
    )
    .expect("fresh trainer");
    assert_eq!(trainer.step_count(), 0, "new trainer has fresh AdamW step");
    let before_bias = initial
        .weights()
        .tensor("lm_head.bias")
        .expect("LM head bias")
        .data()
        .to_vec();
    let report = trainer
        .train_masked_supervised_batch(&demonstrations(), 1e-3)
        .expect("paired ID-only update");
    assert_eq!(report.episodes, 2);
    assert_eq!(report.target_tokens, 2);
    assert_eq!(report.step, 1);
    assert!(report.grad_norm.is_finite() && report.grad_norm > 0.0);
    let after_bias = trainer
        .model()
        .weights()
        .tensor("lm_head.bias")
        .expect("LM head bias")
        .data();
    for coordinate in 0..vocab {
        if analytic_bias[coordinate].abs() > 1e-10 {
            assert_eq!(
                (after_bias[coordinate] - before_bias[coordinate]).signum(),
                -analytic_bias[coordinate].signum(),
                "AdamW direction disagrees for bias {coordinate}"
            );
        }
    }
}
