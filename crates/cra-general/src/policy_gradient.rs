//! On-policy score-function updates for sampled language-model actions.
//!
//! Each [`PolicyEpisode`] is the complete token transcript actually consumed
//! by the model, plus the sampled action-token positions and their exact
//! allowed-token sets. A sampled token at transcript position `p` is predicted
//! by logits row `p - 1`. The update differentiates the masked categorical
//! policy and applies one linked AdamW step after the entire batch has been
//! validated and differentiated.
//!
//! The Monte Carlo estimator uses an episode-mean reduction:
//!
//! `1 / N * sum_i advantage_i * sum_t grad(log pi(token_it | prefix_it))`.
//!
//! It is not divided by the number of action tokens. `advantage > 0` increases
//! the sampled sequence probability; `advantage < 0` decreases it. Callers
//! record the exact sampling support, which may include explicitly configured
//! public-state constraints. Such constraints reduce invalid exploration but
//! do not show the policy learned those rules and must not use hidden data.

use std::collections::BTreeSet;

use crate::error::{Error, Result};
use crate::lm::GeneralCraLm;

/// One token sampled from a masked autoregressive policy.
#[derive(Debug, Clone, PartialEq)]
pub struct SampledToken {
    /// Index of the chosen token in the complete transcript. The model logits
    /// that sampled it are at `token_position - 1`.
    pub token_position: usize,
    /// Exact allowed vocabulary IDs at sampling time.
    pub allowed_token_ids: Vec<i64>,
    /// Token actually appended at `token_position`.
    pub chosen_token_id: i64,
    /// Positive finite temperature used for sampling. Top-k filtering is not
    /// represented or supported by this score-function API.
    pub temperature: f64,
    /// Behavior-policy log probability recorded during sampling. Required
    /// when [`PolicyGradientConfig::replay_logprob_tolerance`] is `Some`.
    pub behavior_log_probability: Option<f64>,
}

/// A complete model-generated episode and its terminal-return advantage.
#[derive(Debug, Clone, PartialEq)]
pub struct PolicyEpisode {
    /// Exact complete transcript supplied to the model, including public
    /// feedback tokens and all generated action tokens.
    pub token_ids: Vec<i64>,
    /// Every sampled action token that receives policy gradient. Observation
    /// tokens and grammar-forced tokens may be omitted; singleton sets have
    /// exactly zero score-function gradient either way.
    pub sampled_tokens: Vec<SampledToken>,
    /// Episode return minus an action-independent baseline. Positive values
    /// mean the episode was better under the runner's declared reward.
    pub advantage: f64,
    /// Fingerprint of the policy snapshot that generated this episode.
    pub behavior_policy_fingerprint: u64,
}

/// Safety checks for replaying the behavior policy before an update.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PolicyGradientConfig {
    /// Maximum absolute difference between the sampled-time and replayed
    /// masked log probabilities. `None` disables this numeric check, but the
    /// model fingerprint is always checked.
    pub replay_logprob_tolerance: Option<f64>,
}

impl Default for PolicyGradientConfig {
    fn default() -> Self {
        Self {
            replay_logprob_tolerance: Some(1e-8),
        }
    }
}

/// Summary of one score-function batch update.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PolicyGradientReport {
    /// Number of on-policy episodes in the optimizer batch.
    pub episodes: usize,
    /// Number of sampled token decisions in the batch.
    pub sampled_tokens: usize,
    /// Mean episode advantage before the update.
    pub mean_advantage: f64,
    /// Global gradient norm before linked AdamW clipping.
    pub grad_norm: f64,
    /// Scale applied by linked AdamW's global gradient clipping.
    pub clipping_scale: f64,
    /// One-based linked optimizer update count after the update.
    pub step: usize,
}

/// Stable fingerprint for a behavior-policy snapshot.
///
/// This is an FNV-1a-64 accidental-change detector, not a cryptographic
/// integrity or collision-resistance guarantee. It includes model structure,
/// configuration, parameter names, shapes, and exact f64 parameter bits.
pub fn policy_fingerprint(model: &GeneralCraLm) -> u64 {
    let config = model.config();
    let mut hash = Fnv64::new();
    hash.push_usize(config.vocab_size);
    hash.push_usize(config.width);
    hash.push_usize(config.slots);
    hash.push_usize(config.pair_cap);
    hash.push_usize(config.max_tokens);
    hash.push_usize(model.layer_count());
    hash.push_usize(model.round_count());
    for (name, tensor) in model.weights().iter() {
        hash.push_bytes(name.as_bytes());
        hash.push_usize(tensor.shape().len());
        for dimension in tensor.shape() {
            hash.push_usize(*dimension);
        }
        for value in tensor.data() {
            hash.push_bytes(&value.to_bits().to_le_bytes());
        }
    }
    hash.finish()
}

/// Log probability for a chosen token under the supplied masked softmax.
///
/// This helper is intended for the rollout sampler so that it records the same
/// distribution that [`Trainer::train_policy_gradient_batch`] replays. The
/// logits are unscaled; `temperature` is applied to each allowed logit.
pub fn masked_log_probability(
    logits: &[f64],
    allowed_token_ids: &[i64],
    chosen_token_id: i64,
    temperature: f64,
) -> Result<f64> {
    let (log_probabilities, chosen_index) =
        masked_log_probabilities(logits, allowed_token_ids, chosen_token_id, temperature)?;
    Ok(log_probabilities[chosen_index])
}

/// Probabilities in the input order of the supplied allowed-token set.
///
/// Use this helper for rollout sampling, then record the chosen token's
/// behavior probability with [`masked_log_probability`]. Keeping both paths
/// on this max-shifted implementation makes replay use the same temperature
/// and normalization rule as sampling.
pub fn masked_probabilities(
    logits: &[f64],
    allowed_token_ids: &[i64],
    temperature: f64,
) -> Result<Vec<f64>> {
    let chosen = *allowed_token_ids.first().ok_or_else(|| {
        Error::Value("masked softmax requires at least one allowed token".to_owned())
    })?;
    let (log_probabilities, _) =
        masked_log_probabilities(logits, allowed_token_ids, chosen, temperature)?;
    Ok(log_probabilities
        .iter()
        .map(|log_probability| log_probability.exp())
        .collect())
}

pub(crate) fn validate_policy_episode(
    episode: &PolicyEpisode,
    model: &GeneralCraLm,
    expected_fingerprint: u64,
) -> Result<()> {
    if episode.behavior_policy_fingerprint != expected_fingerprint {
        return Err(Error::Value(
            "policy-gradient episode was generated by a different model snapshot".to_owned(),
        ));
    }
    if !episode.advantage.is_finite() {
        return Err(Error::NonFinite("policy-gradient advantage".to_owned()));
    }
    let vocab = model.config().vocab_size;
    if episode.token_ids.len() < 2 || episode.token_ids.len() > model.config().max_tokens {
        return Err(Error::Shape(format!(
            "policy-gradient transcript length {} must be in 2..={}",
            episode.token_ids.len(),
            model.config().max_tokens
        )));
    }
    if episode
        .token_ids
        .iter()
        .any(|&token| token < 0 || token as u64 >= vocab as u64)
    {
        return Err(Error::Index(
            "policy-gradient transcript contains a token outside the vocabulary".to_owned(),
        ));
    }
    if episode.sampled_tokens.is_empty() {
        return Err(Error::Value(
            "policy-gradient episode has no sampled action tokens".to_owned(),
        ));
    }

    let mut positions = BTreeSet::new();
    for sampled in &episode.sampled_tokens {
        if sampled.token_position == 0 || sampled.token_position >= episode.token_ids.len() {
            return Err(Error::Index(format!(
                "sampled token position {} has no preceding logits row or exceeds the transcript",
                sampled.token_position
            )));
        }
        if !positions.insert(sampled.token_position) {
            return Err(Error::Value(format!(
                "duplicate sampled-token position {}",
                sampled.token_position
            )));
        }
        if !sampled.temperature.is_finite() || sampled.temperature <= 0.0 {
            return Err(Error::Value(
                "policy-gradient temperature must be positive and finite".to_owned(),
            ));
        }
        if episode.token_ids[sampled.token_position] != sampled.chosen_token_id {
            return Err(Error::Value(format!(
                "sampled token {} disagrees with transcript token {} at position {}",
                sampled.chosen_token_id,
                episode.token_ids[sampled.token_position],
                sampled.token_position
            )));
        }
        if sampled.allowed_token_ids.is_empty() {
            return Err(Error::Value(
                "sampled token has an empty allowed-token set".to_owned(),
            ));
        }
        let mut allowed = BTreeSet::new();
        for &token in &sampled.allowed_token_ids {
            if token < 0 || token as u64 >= vocab as u64 {
                return Err(Error::Index(format!(
                    "allowed token {token} is outside vocabulary size {vocab}"
                )));
            }
            if !allowed.insert(token) {
                return Err(Error::Value(format!(
                    "allowed-token set contains duplicate ID {token}"
                )));
            }
        }
        if !allowed.contains(&sampled.chosen_token_id) {
            return Err(Error::Value(format!(
                "chosen token {} is not in its allowed-token set",
                sampled.chosen_token_id
            )));
        }
        if let Some(log_probability) = sampled.behavior_log_probability {
            if !log_probability.is_finite() {
                return Err(Error::NonFinite(
                    "behavior-policy log probability".to_owned(),
                ));
            }
            if log_probability > 0.0 {
                return Err(Error::Value(
                    "behavior-policy log probability must be non-positive".to_owned(),
                ));
            }
        }
    }
    Ok(())
}

/// Build the masked softmax distribution and the chosen token's stable log
/// probability. The returned probability vector has one entry per allowed ID.
pub(crate) fn masked_distribution(
    logits: &[f64],
    allowed_token_ids: &[i64],
    chosen_token_id: i64,
    temperature: f64,
) -> Result<(Vec<f64>, f64)> {
    let (log_probabilities, chosen_index) =
        masked_log_probabilities(logits, allowed_token_ids, chosen_token_id, temperature)?;
    let chosen_log_probability = log_probabilities[chosen_index];
    let probabilities = log_probabilities.iter().map(|value| value.exp()).collect();
    Ok((probabilities, chosen_log_probability))
}

fn masked_log_probabilities(
    logits: &[f64],
    allowed_token_ids: &[i64],
    chosen_token_id: i64,
    temperature: f64,
) -> Result<(Vec<f64>, usize)> {
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(Error::Value(
            "policy-gradient temperature must be positive and finite".to_owned(),
        ));
    }
    if allowed_token_ids.is_empty() {
        return Err(Error::Value(
            "masked softmax requires at least one allowed token".to_owned(),
        ));
    }
    let mut seen = BTreeSet::new();
    let mut scores = Vec::with_capacity(allowed_token_ids.len());
    let mut chosen_index = None;
    for (index, &token) in allowed_token_ids.iter().enumerate() {
        if token < 0 || token as u64 >= logits.len() as u64 {
            return Err(Error::Index(format!(
                "allowed token {token} is outside logits width {}",
                logits.len()
            )));
        }
        if !seen.insert(token) {
            return Err(Error::Value(format!(
                "allowed-token set contains duplicate ID {token}"
            )));
        }
        let logit = logits[token as usize];
        if !logit.is_finite() {
            return Err(Error::NonFinite("masked policy logit".to_owned()));
        }
        let score = logit / temperature;
        if !score.is_finite() {
            return Err(Error::NonFinite(
                "temperature-scaled policy logit".to_owned(),
            ));
        }
        scores.push(score);
        if token == chosen_token_id {
            chosen_index = Some(index);
        }
    }
    let chosen_index = chosen_index.ok_or_else(|| {
        Error::Value(format!(
            "chosen token {chosen_token_id} is not in its allowed-token set"
        ))
    })?;
    let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let partition: f64 = scores.iter().map(|score| (score - maximum).exp()).sum();
    if !partition.is_finite() || partition <= 0.0 {
        return Err(Error::NonFinite("masked softmax partition".to_owned()));
    }
    // Keep the subtraction in the shifted domain: adding ln(partition) to a
    // huge maximum can round the correction away and yield probabilities
    // that sum to more than one for equal large logits.
    let log_partition_shifted = partition.ln();
    let log_probabilities: Vec<f64> = scores
        .iter()
        .map(|score| (score - maximum) - log_partition_shifted)
        .collect();
    if log_probabilities.iter().any(|value| !value.is_finite()) {
        return Err(Error::NonFinite(
            "masked policy log probabilities".to_owned(),
        ));
    }
    Ok((log_probabilities, chosen_index))
}

struct Fnv64(u64);

impl Fnv64 {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn push_bytes(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn push_usize(&mut self, value: usize) {
        self.push_bytes(&(value as u64).to_le_bytes());
    }

    fn finish(self) -> u64 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::{
        PolicyEpisode, PolicyGradientConfig, SampledToken, masked_distribution,
        masked_log_probability, policy_fingerprint,
    };
    use crate::config::LmConfig;
    use crate::lm::{GeneralCraLm, TokenBatch};
    use crate::train::{TrainConfig, Trainer};
    use crate::weights::init_lm;

    fn new_trainer(seed: u64) -> Trainer {
        let config = LmConfig::new(8, 4, 1, 1, 8).unwrap();
        let model = GeneralCraLm::new(config, init_lm(&config, seed)).unwrap();
        Trainer::new(
            model,
            TrainConfig {
                lr: 1e-3,
                beta1: 0.0,
                beta2: 0.0,
                epsilon: 1e-8,
                weight_decay: 0.0,
                max_grad_norm: 10.0,
            },
        )
        .unwrap()
    }

    fn prefix_log_probability(trainer: &Trainer, chosen: i64) -> f64 {
        let batch = TokenBatch::from_i64(vec![1, 2], vec![0, 1], None).unwrap();
        let forward = trainer.model().forward_low_memory(&batch).unwrap();
        let logits = forward.logits();
        let row = &logits.data()[8..16]; // last input position predicts token 2
        masked_log_probability(row, &[2, 3], chosen, 1.0).unwrap()
    }

    fn sampled_episode(trainer: &Trainer, advantage: f64, chosen: i64) -> PolicyEpisode {
        let behavior_log_probability = prefix_log_probability(trainer, chosen);
        PolicyEpisode {
            token_ids: vec![0, 1, chosen],
            sampled_tokens: vec![SampledToken {
                token_position: 2,
                allowed_token_ids: vec![2, 3],
                chosen_token_id: chosen,
                temperature: 1.0,
                behavior_log_probability: Some(behavior_log_probability),
            }],
            advantage,
            behavior_policy_fingerprint: policy_fingerprint(trainer.model()),
        }
    }

    fn checkpoint_bytes(trainer: &Trainer) -> Vec<u8> {
        let mut bytes = Vec::new();
        crate::checkpoint::write_to(trainer, &mut bytes).unwrap();
        bytes
    }

    #[test]
    fn masked_softmax_gradient_matches_finite_difference() {
        let logits = [0.2, -0.4, 0.7, 1.1];
        let allowed = [0, 2, 3];
        let chosen = 2;
        let temperature = 0.8;
        let advantage = 1.7;
        let (probabilities, _) =
            masked_distribution(&logits, &allowed, chosen, temperature).unwrap();
        let mut analytic = vec![0.0; logits.len()];
        for (&token, probability) in allowed.iter().zip(probabilities) {
            analytic[token as usize] =
                advantage / temperature * (probability - if token == chosen { 1.0 } else { 0.0 });
        }
        // This is the derivative of the minimized REINFORCE loss
        // `-advantage * log pi(chosen)` with respect to raw logits.
        let epsilon = 1e-6;
        for token in 0..logits.len() {
            let mut plus = logits;
            plus[token] += epsilon;
            let mut minus = logits;
            minus[token] -= epsilon;
            let plus_loss =
                -advantage * masked_log_probability(&plus, &allowed, chosen, temperature).unwrap();
            let minus_loss =
                -advantage * masked_log_probability(&minus, &allowed, chosen, temperature).unwrap();
            let numeric = (plus_loss - minus_loss) / (2.0 * epsilon);
            assert!(
                (numeric - analytic[token]).abs() < 1e-8,
                "token {token}: numeric={numeric}, analytic={}",
                analytic[token]
            );
        }
        assert_eq!(analytic[1], 0.0, "masked logits must have no gradient");
    }

    #[test]
    fn masked_equal_huge_logits_remain_normalized() {
        for value in [1e20, -1e20, 1e300, -1e300] {
            let (probabilities, log_probability) =
                masked_distribution(&[value, value], &[0, 1], 0, 1.0).unwrap();
            assert_eq!(probabilities, vec![0.5, 0.5]);
            assert!((log_probability + std::f64::consts::LN_2).abs() < 1e-15);
        }
    }

    #[test]
    fn singleton_policy_has_exact_zero_gradient_for_either_reward_sign() {
        for advantage in [-2.0, 0.0, 3.0] {
            let (probabilities, log_probability) =
                masked_distribution(&[0.3, -0.1], &[1], 1, 1.0).unwrap();
            let gradient = advantage * (probabilities[0] - 1.0);
            assert_eq!(probabilities, vec![1.0]);
            assert_eq!(log_probability, 0.0);
            assert_eq!(gradient, 0.0);
        }
    }

    #[test]
    fn negative_advantage_reverses_the_chosen_token_gradient() {
        let logits = [0.0, 0.0];
        let (probabilities, _) = masked_distribution(&logits, &[0, 1], 1, 1.0).unwrap();
        let positive = probabilities[0] - 1.0;
        let negative = -1.0 * positive;
        assert!(positive < 0.0);
        assert!(negative > 0.0);
    }

    #[test]
    fn positive_and_negative_terminal_advantages_move_policy_in_opposite_directions() {
        let mut positive = new_trainer(17);
        let mut negative = new_trainer(17);
        let positive_before = prefix_log_probability(&positive, 2);
        let negative_before = prefix_log_probability(&negative, 2);

        let positive_episode = sampled_episode(&positive, 1.0, 2);
        positive
            .train_policy_gradient_batch(&[positive_episode], 1e-3, PolicyGradientConfig::default())
            .unwrap();
        let negative_episode = sampled_episode(&negative, -1.0, 2);
        negative
            .train_policy_gradient_batch(&[negative_episode], 1e-3, PolicyGradientConfig::default())
            .unwrap();

        let positive_after = prefix_log_probability(&positive, 2);
        let negative_after = prefix_log_probability(&negative, 2);
        assert!(positive_after > positive_before);
        assert!(negative_after < negative_before);
    }

    #[test]
    fn invalid_and_off_policy_batches_leave_weights_moments_and_step_unchanged() {
        let mut trainer = new_trainer(23);
        let before = checkpoint_bytes(&trainer);

        let mut invalid = sampled_episode(&trainer, 1.0, 2);
        invalid.sampled_tokens[0].allowed_token_ids = vec![2, 2];
        assert!(
            trainer
                .train_policy_gradient_batch(&[invalid], 1e-3, PolicyGradientConfig::default(),)
                .is_err()
        );
        assert_eq!(trainer.step_count(), 0);
        assert_eq!(checkpoint_bytes(&trainer), before);

        let mut stale = sampled_episode(&trainer, 1.0, 2);
        stale.behavior_policy_fingerprint ^= 1;
        assert!(
            trainer
                .train_policy_gradient_batch(&[stale], 1e-3, PolicyGradientConfig::default(),)
                .is_err()
        );
        assert_eq!(trainer.step_count(), 0);
        assert_eq!(checkpoint_bytes(&trainer), before);
    }
}
