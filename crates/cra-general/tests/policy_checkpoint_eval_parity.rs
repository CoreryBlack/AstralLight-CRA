//! Stage checkpoint round trips must preserve the policy actually evaluated.
//!
//! The cognitive-policy DSL has a 128-token vocabulary, which is smaller than
//! the native text tokenizer's minimum vocabulary. Use Trainer checkpoints
//! here; inference bundles are intentionally not a valid serializer for this
//! policy model.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use cra_general::lm::{GeneralCraLm, TokenBatch};
use cra_general::policy_gradient::{
    PolicyEpisode, PolicyGradientConfig, SampledToken, masked_log_probability,
    masked_probabilities, policy_fingerprint,
};
use cra_general::train::{MaskedSupervisedEpisode, MaskedSupervisedTarget, TrainConfig, Trainer};
use cra_general::{LmConfig, init_lm};

const VOCAB: usize = 128;
const WIDTH: usize = 2;
const SLOTS: usize = 2;
const PAIR_CAP: usize = 2;
const MAX_TOKENS: usize = 32;
const LR: f64 = 0.01;

static NEXT_PATH: AtomicU64 = AtomicU64::new(0);

fn checkpoint_path(stage: &str) -> PathBuf {
    let sequence = NEXT_PATH.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "cra-policy-eval-parity-{}-{sequence}-{stage}.bin",
        std::process::id()
    ))
}

fn train_config() -> TrainConfig {
    TrainConfig {
        lr: LR,
        beta1: 0.9,
        beta2: 0.95,
        epsilon: 1e-8,
        weight_decay: 0.0,
        max_grad_norm: 1.0,
    }
}

fn policy_prefix_distribution(model: &GeneralCraLm, prefix: &[i64], allowed: &[i64]) -> Vec<f64> {
    let batch = TokenBatch::from_i64(vec![1, prefix.len()], prefix.to_vec(), None).unwrap();
    let forward = model.forward_low_memory(&batch).unwrap();
    let values = forward.logits().data();
    let row_start = (prefix.len() - 1) * VOCAB;
    masked_probabilities(&values[row_start..row_start + VOCAB], allowed, 1.0).unwrap()
}

fn target_distributions(model: &GeneralCraLm, demo: &MaskedSupervisedEpisode) -> Vec<Vec<f64>> {
    demo.targets
        .iter()
        .map(|target| {
            policy_prefix_distribution(
                model,
                &demo.token_ids[..target.token_position],
                &target.allowed_token_ids,
            )
        })
        .collect()
}

fn checkpoint_reload_and_check(
    trainer: &Trainer,
    stage: &str,
    demo: &MaskedSupervisedEpisode,
) -> Trainer {
    let path = checkpoint_path(stage);
    trainer.save_checkpoint(&path).unwrap();
    let restored = Trainer::load_checkpoint(&path).unwrap();
    let _ = fs::remove_file(path);

    assert_eq!(
        policy_fingerprint(trainer.model()),
        policy_fingerprint(restored.model()),
        "{stage} checkpoint must restore the evaluated model weights"
    );
    assert_eq!(trainer.step_count(), restored.step_count());
    assert_eq!(trainer.model().config(), restored.model().config());
    assert_eq!(
        trainer.model().round_count(),
        restored.model().round_count()
    );
    assert_eq!(
        target_distributions(trainer.model(), demo),
        target_distributions(restored.model(), demo),
        "{stage} checkpoint must preserve complete masked distributions on fixed prefixes"
    );
    restored
}

#[test]
fn initialization_supervised_and_policy_gradient_stages_reload_exactly() {
    let model_config = LmConfig::new(VOCAB, WIDTH, SLOTS, PAIR_CAP, MAX_TOKENS).unwrap();
    let initial_weights = init_lm(&model_config, 101);
    let model = GeneralCraLm::new_with_rounds(model_config, initial_weights, 2).unwrap();
    let mut trainer = Trainer::new(model, train_config()).unwrap();

    // Fixed public token prefixes and supports stand in for identical states
    // from an environment trajectory. Every target is the token in its prefix.
    let demo = MaskedSupervisedEpisode {
        token_ids: vec![1, 8, 10, 12, 14, 2],
        targets: vec![
            MaskedSupervisedTarget {
                token_position: 1,
                allowed_token_ids: vec![8, 9],
                target_token_id: 8,
            },
            MaskedSupervisedTarget {
                token_position: 2,
                allowed_token_ids: vec![10, 11],
                target_token_id: 10,
            },
            MaskedSupervisedTarget {
                token_position: 3,
                allowed_token_ids: vec![12, 13],
                target_token_id: 12,
            },
            MaskedSupervisedTarget {
                token_position: 4,
                allowed_token_ids: vec![14, 15],
                target_token_id: 14,
            },
        ],
        candidate_memory: None,
        feedback_seen: None,
    };

    let cold_fingerprint = policy_fingerprint(trainer.model());
    let cold_distributions = target_distributions(trainer.model(), &demo);
    trainer = checkpoint_reload_and_check(&trainer, "initial", &demo);

    for _ in 0..8 {
        trainer
            .train_masked_supervised_batch(std::slice::from_ref(&demo), LR)
            .unwrap();
    }
    let supervised_fingerprint = policy_fingerprint(trainer.model());
    assert_ne!(cold_fingerprint, supervised_fingerprint);
    assert_ne!(
        cold_distributions,
        target_distributions(trainer.model(), &demo)
    );
    trainer = checkpoint_reload_and_check(&trainer, "supervised", &demo);

    // One exact on-policy update from the post-supervision model. Its stored
    // behavior log probability is replayed by the same 1e-8 guard as the real
    // runner before AdamW commits the update.
    let chosen = demo.targets[0].target_token_id;
    let allowed = demo.targets[0].allowed_token_ids.clone();
    let prefix = &demo.token_ids[..1];
    let batch = TokenBatch::from_i64(vec![1, prefix.len()], prefix.to_vec(), None).unwrap();
    let forward = trainer.model().forward_low_memory(&batch).unwrap();
    let logits = forward.logits().data();
    let row = &logits[..VOCAB];
    let behavior_log_probability = masked_log_probability(row, &allowed, chosen, 1.0).unwrap();
    let trajectory = PolicyEpisode {
        token_ids: vec![prefix[0], chosen],
        sampled_tokens: vec![SampledToken {
            token_position: 1,
            allowed_token_ids: allowed,
            chosen_token_id: chosen,
            temperature: 1.0,
            behavior_log_probability: Some(behavior_log_probability),
        }],
        advantage: 1.0,
        behavior_policy_fingerprint: policy_fingerprint(trainer.model()),
    };
    trainer
        .train_policy_gradient_batch(&[trajectory], LR, PolicyGradientConfig::default())
        .unwrap();
    assert_ne!(supervised_fingerprint, policy_fingerprint(trainer.model()));
    trainer = checkpoint_reload_and_check(&trainer, "policy-gradient", &demo);

    // A newly sampled distribution after reload must be exactly reproducible,
    // including for the legal support that was used during both training APIs.
    assert_eq!(
        target_distributions(trainer.model(), &demo).len(),
        demo.targets.len()
    );
}
