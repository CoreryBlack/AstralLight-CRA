//! Full-vocabulary baselines for discrete artificial mathematics.
//!
//! The caller serializes the question and, for context and retrieval baselines,
//! any public demonstrations. There is no parser, answer mask or verifier in
//! the neural path. All three conditions can start from the same checkpoint.
//! Inference borrows the model immutably. A training permit is local to the
//! caller and is never loaded from a checkpoint.

use std::path::Path;

use anyhow::{Result, ensure};
use cra_general::lm::{GeneralCraLm, TokenBatch, generation::greedy_generate_low_memory};
use cra_general::policy_gradient::{masked_log_probability, policy_fingerprint};
use cra_general::train::{MaskedSupervisedEpisode, MaskedSupervisedTarget, TrainConfig, Trainer};
use cra_general::{LmConfig, init_lm};
use serde::Serialize;

const OPTIMIZER: TrainConfig = TrainConfig {
    lr: 3e-4,
    beta1: 0.9,
    beta2: 0.999,
    epsilon: 1e-8,
    weight_decay: 0.01,
    max_grad_norm: 1.0,
};

fn profile(vocab: usize, context: usize) -> Result<LmConfig> {
    ensure!((2..=4096).contains(&vocab), "vocabulary outside 2..=4096");
    ensure!((2..=256).contains(&context), "context outside 2..=256");
    Ok(LmConfig::new(vocab, 32, 4, 4, context)?)
}

/// An explicit, consumable budget. Default construction disables all updates.
/// Keep the same permit across episodes to enforce a cumulative exposure cap.
#[derive(Debug, Default)]
pub struct TrainingPermit {
    steps: u64,
    targets: usize,
}

impl TrainingPermit {
    pub fn new(enabled: bool, max_steps: u64, max_target_tokens: usize) -> Result<Self> {
        if !enabled {
            return Ok(Self::default());
        }
        ensure!(
            max_steps > 0 && max_target_tokens > 0,
            "training requires positive step and target-token budgets"
        );
        Ok(Self {
            steps: max_steps,
            targets: max_target_tokens,
        })
    }

    pub fn remaining(&self) -> (u64, usize) {
        (self.steps, self.targets)
    }
}

/// Answer-only teacher-forced metrics. Exact free generation is measured separately.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Score {
    pub target_tokens: usize,
    pub nll_sum: f64,
    pub correct_tokens: usize,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Update {
    pub step: u64,
    pub target_tokens: usize,
    pub grad_norm: f64,
    pub clipping_scale: f64,
}

/// One CPU f64 GeneralCRA layer with four slots and four ordered pairs per slot.
pub struct CraBaseline {
    trainer: Trainer,
}

impl CraBaseline {
    /// Deterministic initialization. No learning takes place in this constructor.
    pub fn new(vocab: usize, context: usize, seed: u64) -> Result<Self> {
        let config = profile(vocab, context)?;
        let model = GeneralCraLm::new(config, init_lm(&config, seed))?;
        Ok(Self {
            trainer: Trainer::new(model, OPTIMIZER)?,
        })
    }

    pub fn vocab(&self) -> usize {
        self.trainer.model().config().vocab_size
    }

    pub fn context(&self) -> usize {
        self.trainer.model().config().max_tokens
    }

    pub fn steps(&self) -> u64 {
        self.trainer.step_count()
    }

    /// Count scalar model parameters for capacity comparisons.
    pub fn parameter_count(&self) -> usize {
        self.trainer
            .model()
            .weights()
            .iter()
            .map(|(_, t)| t.numel())
            .sum()
    }

    /// The native CRA parameter fingerprint excludes optimizer state.
    pub fn fingerprint(&self) -> String {
        format!("{:016x}", policy_fingerprint(self.trainer.model()))
    }

    /// Atomically replaces the destination with the model and both AdamW moments.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        Ok(self.trainer.save_checkpoint(path)?)
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let trainer = Trainer::load_checkpoint(path)?;
        let model = trainer.model();
        let config = *model.config();
        ensure!(
            config == profile(config.vocab_size, config.max_tokens)?
                && model.layer_count() == 1
                && model.round_count() == 1
                && *trainer.config() == OPTIMIZER,
            "wrong CRA baseline profile"
        );
        Ok(Self { trainer })
    }

    pub fn load_checked(
        path: impl AsRef<Path>,
        vocab: usize,
        context: usize,
        steps: u64,
    ) -> Result<Self> {
        let model = Self::load(path)?;
        ensure!(model.vocab() == vocab, "checkpoint vocabulary mismatch");
        ensure!(model.context() == context, "checkpoint context mismatch");
        ensure!(model.steps() == steps, "checkpoint step mismatch");
        Ok(model)
    }

    fn validate(&self, prompt: &[u32], answer: &[u32]) -> Result<()> {
        ensure!(!prompt.is_empty(), "empty CRA prompt");
        ensure!(
            prompt.len() <= self.context() && answer.len() <= self.context() - prompt.len(),
            "CRA context exceeded"
        );
        ensure!(
            prompt
                .iter()
                .chain(answer)
                .all(|&i| (i as usize) < self.vocab()),
            "token outside CRA vocabulary"
        );
        Ok(())
    }

    fn forward(&self, tokens: &[u32]) -> Result<cra_general::lm::LmForward> {
        let ids = tokens.iter().copied().map(i64::from).collect();
        let batch = TokenBatch::from_i64(vec![1, tokens.len()], ids, None)?;
        let pass = self.trainer.model().forward_low_memory(&batch)?;
        ensure!(
            pass.logits().shape() == [1, tokens.len(), self.vocab()]
                && pass.logits().data().iter().all(|x| x.is_finite()),
            "invalid CRA causal logits"
        );
        Ok(pass)
    }

    pub fn next_logits(&self, prompt: &[u32]) -> Result<Vec<f64>> {
        self.validate(prompt, &[])?;
        let pass = self.forward(prompt)?;
        Ok(pass.logits().data()[(prompt.len() - 1) * self.vocab()..].to_vec())
    }

    /// Full-vocabulary greedy prediction, including non-answer IDs.
    pub fn predict(&self, prompt: &[u32]) -> Result<u32> {
        ensure!(prompt.len() < self.context(), "no room for a prediction");
        Ok(argmax(&self.next_logits(prompt)?))
    }

    /// Returns only newly generated tokens. An emitted EOS is included.
    /// No token is appended when the generation budget is exhausted.
    pub fn generate(&self, prompt: &[u32], limit: usize, eos: u32) -> Result<Vec<u32>> {
        self.validate(prompt, &[])?;
        let ids = prompt.iter().copied().map(i64::from).collect::<Vec<_>>();
        let all =
            greedy_generate_low_memory(self.trainer.model(), &ids, limit, Some(i64::from(eos)))?;
        Ok(all[prompt.len()..].iter().map(|&id| id as u32).collect())
    }

    /// Sum answer-token NLLs with the true preceding tokens. The last prompt
    /// position predicts the first answer token. Prompt tokens incur no loss.
    pub fn score(&self, prompt: &[u32], answer: &[u32]) -> Result<Score> {
        self.validate(prompt, answer)?;
        ensure!(!answer.is_empty(), "empty CRA answer");
        let mut history = prompt.to_vec();
        history.extend_from_slice(&answer[..answer.len() - 1]);
        let pass = self.forward(&history)?;
        let support = self.support();
        let rows = pass
            .logits()
            .data()
            .chunks_exact(self.vocab())
            .skip(prompt.len() - 1);
        let mut score = Score {
            target_tokens: answer.len(),
            nll_sum: 0.0,
            correct_tokens: 0,
        };
        for (row, &target) in rows.zip(answer) {
            score.nll_sum -= masked_log_probability(row, &support, i64::from(target), 1.0)?;
            score.correct_tokens += usize::from(argmax(row) == target);
        }
        ensure!(score.nll_sum.is_finite(), "non-finite CRA score");
        Ok(score)
    }

    fn support(&self) -> Vec<i64> {
        (0..self.vocab() as i64).collect()
    }

    fn episode(&self, prompt: &[u32], answer: &[u32]) -> Result<MaskedSupervisedEpisode> {
        self.validate(prompt, answer)?;
        ensure!(!answer.is_empty(), "empty CRA answer");
        let token_ids = prompt
            .iter()
            .chain(answer)
            .copied()
            .map(i64::from)
            .collect();
        let targets = answer
            .iter()
            .enumerate()
            .map(|(index, &target)| MaskedSupervisedTarget {
                // The native trainer takes transcript positions and shifts internally.
                token_position: prompt.len() + index,
                target_token_id: i64::from(target),
                allowed_token_ids: self.support(),
            })
            .collect();
        Ok(MaskedSupervisedEpisode {
            token_ids,
            targets,
            candidate_memory: None,
            feedback_seen: None,
        })
    }

    /// An opt-in continual fine-tuning baseline. One demonstration per update,
    /// with summed answer-token cross-entropy over the entire vocabulary.
    pub fn train_step(
        &mut self,
        permit: &mut TrainingPermit,
        prompt: &[u32],
        answer: &[u32],
        lr: f64,
    ) -> Result<Update> {
        ensure!(permit.steps > 0, "training disabled or no steps remaining");
        ensure!(
            answer.len() <= permit.targets,
            "target-token budget exhausted"
        );
        ensure!(lr.is_finite() && lr > 0.0, "invalid learning rate");
        let episode = self.episode(prompt, answer)?;
        let report = self.trainer.train_masked_supervised_batch(&[episode], lr)?;
        permit.steps -= 1;
        permit.targets -= answer.len();
        Ok(Update {
            step: self.steps(),
            target_tokens: report.target_tokens,
            grad_norm: report.grad_norm,
            clipping_scale: report.clipping_scale,
        })
    }
}

fn argmax(row: &[f64]) -> u32 {
    let mut best = 0;
    for i in 1..row.len() {
        if row[i] > row[best] {
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    // These checks never enter the optimizer. All numeric fixtures use the
    // unmodified initializer, with arbitrary token IDs and no experiment items.
    #[test]
    fn inference_is_stateless_and_stops_after_generating_eos() -> Result<()> {
        let model = CraBaseline::new(96, 192, 11)?;
        let prompt = [1, 21, 2, 45, 3];
        let before = model.fingerprint();
        let logits = model.next_logits(&prompt)?;
        assert_eq!(logits.len(), 96);
        assert!(logits.windows(2).any(|w| w[0] != w[1]));
        let top = model.predict(&prompt)?;
        assert_eq!(top, argmax(&logits));
        assert_eq!(model.generate(&prompt, 4, top)?, [top]);
        let other = (top + 1) % 96;
        assert_eq!(model.generate(&prompt, 1, other)?, [top]);
        assert_eq!(model.next_logits(&prompt)?, logits);
        assert_eq!(model.fingerprint(), before);
        assert_eq!(model.steps(), 0);
        assert_eq!(argmax(&[1.5, 1.5, -1.0]), 0);
        Ok(())
    }

    #[test]
    fn matched_initialization_and_longest_valid_single_prediction() -> Result<()> {
        let model = CraBaseline::new(96, 192, 11)?;
        let repeat = CraBaseline::new(96, 192, 11)?;
        let other = CraBaseline::new(96, 192, 12)?;
        assert_eq!(model.fingerprint(), repeat.fingerprint());
        assert_ne!(model.fingerprint(), other.fingerprint());
        assert_eq!(model.parameter_count(), other.parameter_count());
        let history: Vec<u32> = (0..192).map(|i| (i * 7) % 96).collect();
        let answer = model.predict(&history[..191])?;
        assert!(answer < 96);
        assert!(model.predict(&history).is_err());
        assert_eq!(model.steps(), 0);
        Ok(())
    }

    #[test]
    fn teacher_scoring_matches_causal_prefixes_and_answer_mask() -> Result<()> {
        let model = CraBaseline::new(11, 12, 9)?;
        let prompt = [1, 4, 7];
        let answer = [2, 5, 6];
        let score = model.score(&prompt, &answer)?;
        let mut history = prompt.to_vec();
        let mut nll = 0.0;
        let mut correct = 0;
        for token in answer {
            let logits = model.next_logits(&history)?;
            nll += logits.iter().map(|x| x.exp()).sum::<f64>().ln() - logits[token as usize];
            correct += usize::from(argmax(&logits) == token);
            history.push(token);
        }
        assert!((score.nll_sum - nll).abs() < 1e-11);
        assert_eq!(score.correct_tokens, correct);
        assert_eq!(score.target_tokens, answer.len());
        let demo = model.episode(&prompt, &answer)?;
        assert_eq!(demo.targets.len(), answer.len());
        for (idx, t) in demo.targets.iter().enumerate() {
            assert_eq!(t.token_position, prompt.len() + idx);
            assert_eq!(t.target_token_id, i64::from(answer[idx]));
            assert_eq!(t.target_token_id, demo.token_ids[t.token_position]);
            assert_eq!(t.allowed_token_ids, (0..11).collect::<Vec<_>>());
        }
        assert_eq!(model.steps(), 0);
        Ok(())
    }

    #[test]
    fn rejected_calls_never_enter_training_or_consume_budget() -> Result<()> {
        let mut model = CraBaseline::new(8, 6, 9)?;
        let before = model.fingerprint();
        assert!(TrainingPermit::new(true, 0, 8).is_err());
        assert!(TrainingPermit::new(true, 1, 0).is_err());
        let mut disabled = TrainingPermit::new(false, 5, 5)?;
        assert_eq!(disabled.remaining(), (0, 0));
        assert!(model.train_step(&mut disabled, &[1], &[2], 3e-4).is_err());
        let mut small = TrainingPermit::new(true, 1, 1)?;
        assert!(model.train_step(&mut small, &[1], &[2, 3], 3e-4).is_err());
        assert!(model.train_step(&mut small, &[1], &[2], f64::NAN).is_err());
        assert_eq!(small.remaining(), (1, 1));
        assert!(model.episode(&[1], &[8]).is_err());
        assert!(model.episode(&[1], &[]).is_err());
        assert!(model.next_logits(&[]).is_err());
        assert!(model.next_logits(&[u32::MAX]).is_err());
        assert!(model.generate(&[1, 2], 5, 0).is_err());
        assert!(model.generate(&[1, 2], 1, 8).is_err());
        assert!(model.score(&[0; 5], &[1, 2]).is_err());
        assert!(model.score(&[1], &[]).is_err());
        assert_eq!(model.fingerprint(), before);
        assert_eq!(model.steps(), 0);
        Ok(())
    }

    #[test]
    fn zero_step_checkpoint_restores_logits_and_checks_profile() -> Result<()> {
        let model = CraBaseline::new(17, 10, 19)?;
        let dir = std::env::temp_dir().join(format!("cra-baseline-test-{}", std::process::id()));
        fs::create_dir(&dir)?;
        let path = dir.join("initial.cra");
        model.save(&path)?;
        let other = CraBaseline::load_checked(&path, 17, 10, 0)?;
        assert_eq!(other.fingerprint(), model.fingerprint());
        assert_eq!(
            other.next_logits(&[4, 3, 2])?,
            model.next_logits(&[4, 3, 2])?
        );
        assert!(CraBaseline::load_checked(&path, 15, 10, 0).is_err());
        assert!(CraBaseline::load_checked(&path, 17, 11, 0).is_err());
        assert!(CraBaseline::load_checked(&path, 17, 10, 1).is_err());
        let mut bytes = fs::read(&path)?;
        bytes.pop();
        fs::write(&path, bytes)?;
        assert!(CraBaseline::load(&path).is_err());
        fs::remove_file(path)?;
        fs::remove_dir(dir)?;
        Ok(())
    }
}
