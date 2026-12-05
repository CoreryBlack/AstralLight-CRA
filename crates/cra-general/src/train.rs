//! Deterministic single-round training loop for the causal language model.
//!
//! [`Trainer`] owns a [`GeneralCraLm`] together with the AdamW state that
//! optimizes it. [`Trainer::new`] snapshots the model's 31 `state_dict`
//! tensors into optimizer parameters. A matrix (`shape.len() == 2`) receives
//! decoupled weight decay; biases, `slot_ids`, and the pair-role vectors do
//! not.
//!
//! [`Trainer::train_step`] performs exactly one training step:
//!
//! 1. [`GeneralCraLm::forward`] records the full tensor tape for the batch;
//! 2. `LmForward::loss_and_backward` returns the mean next-token NLL and the
//!    31 parameter gradients produced by the tape's reverse sweep;
//! 3. [`AdamW::step`] computes the global gradient norm, clips it, applies
//!    decoupled weight decay, and commits its new values and moments
//!    atomically;
//! 4. the committed values are validated against the shapes recorded at
//!    construction and copied back into the model's [`Weights`].
//!
//! Gradients only ever come from the tape's reverse sweep; this module never
//! estimates a gradient numerically. The reported [`StepReport::loss`] is the
//! loss of the forward pass that produced the gradients, i.e. the value
//! *before* the update.
//!
//! # Errors
//!
//! * [`Error::Config`] — the learning rate is not a positive finite number.
//!   Both [`TrainConfig::lr`] and the per-step `lr` argument are checked before
//!   any work happens, so a bad rate cannot corrupt weights or optimizer state.
//! * [`Error::Shape`] — the model does not hold exactly 31 tensors when the
//!   optimizer is built, or a weight's shape no longer matches the shape the
//!   optimizer was built with. All shapes are validated before any value is
//!   copied, so a rejected write leaves the model untouched.
//! * Errors raised by [`GeneralCraLm::forward`], `loss_and_backward`, or
//!   [`AdamW::step`] (validation, non-finite values, non-finite gradients,
//!   moment-buffer limits) propagate unchanged. When `AdamW::step` fails it
//!   has not committed, and the model keeps its previous weights.
//!
//! # Scope
//!
//! One core round, untied embeddings, and `f64`/CPU only. Checkpoints are
//! self-contained binary files written by [`Trainer::save_checkpoint`] and
//! restored by [`Trainer::load_checkpoint`]. There is no learning-rate
//! schedule and no gradient accumulation: every call advances the optimizer by
//! exactly one step.
//!
//! [`Weights`]: crate::weights::Weights

use std::collections::BTreeMap;
use std::path::Path;

use crate::error::{Error, Result};
use crate::lm::{GeneralCraLm, TokenBatch};
use crate::optim::{AdamW, AdamWConfig, Parameter};
use crate::tensor::numel;

/// Number of tensors a `GeneralCraLm` exposes (`core.*` plus embeddings and
/// head); it is the exact torch `state_dict` key count.
const LM_PARAMETER_COUNT: usize = 31;

/// Hyperparameters of a [`Trainer`].
///
/// The fields are public so callers can build a configuration directly.
/// [`Trainer::new`] rejects a non-positive or non-finite [`lr`](Self::lr);
/// AdamW validates `beta1`, `beta2`, `epsilon`, `weight_decay`, and
/// `max_grad_norm` with its own messages.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrainConfig {
    /// Default learning rate. [`Trainer::train_step`] still takes the rate to
    /// use for that step explicitly.
    pub lr: f64,
    /// First AdamW moment decay.
    pub beta1: f64,
    /// Second AdamW moment decay.
    pub beta2: f64,
    /// AdamW denominator epsilon.
    pub epsilon: f64,
    /// Decoupled weight decay applied to matrix parameters only.
    pub weight_decay: f64,
    /// Maximum global gradient norm; larger norms are rescaled to this value.
    pub max_grad_norm: f64,
}

/// Summary of one [`Trainer::train_step`] call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepReport {
    /// Mean next-token NLL of the forward pass, computed before the update.
    pub loss: f64,
    /// Number of adjacent valid token pairs the loss averaged over.
    pub supervised: usize,
    /// Global gradient norm before clipping.
    pub grad_norm: f64,
    /// Scale factor applied to every gradient (`min(1, max_grad_norm / grad_norm)`,
    /// or exactly `1.0` for a zero norm).
    pub clipping_scale: f64,
    /// One-based optimizer step count after the update.
    pub step: usize,
}

/// Model plus AdamW state for deterministic next-token training.
pub struct Trainer {
    model: GeneralCraLm,
    optimizer: AdamW,
    config: TrainConfig,
    shapes: BTreeMap<String, Vec<usize>>,
}

impl Trainer {
    /// Build a trainer for `model`, snapshotting every weight into the
    /// optimizer.
    ///
    /// The model must expose exactly 31 tensors ([`GeneralCraLm::weights`]
    /// guarantees this for any model built through [`GeneralCraLm::new`]).
    /// Parameters are captured in sorted name order; `decay` is `true` exactly
    /// for rank-2 tensors.
    pub fn new(model: GeneralCraLm, config: TrainConfig) -> Result<Self> {
        validate_lr(config.lr)?;

        let weights = model.weights();
        if weights.len() != LM_PARAMETER_COUNT {
            return Err(Error::Shape(format!(
                "language-model weights must contain exactly {LM_PARAMETER_COUNT} tensors, found {}",
                weights.len()
            )));
        }

        let mut parameters = BTreeMap::new();
        let mut shapes = BTreeMap::new();
        for (name, tensor) in weights.iter() {
            let shape = tensor.shape().to_vec();
            parameters.insert(
                name.clone(),
                Parameter::new(shape.clone(), tensor.data().to_vec(), shape.len() == 2)?,
            );
            shapes.insert(name.clone(), shape);
        }

        let optimizer = AdamW::new(
            AdamWConfig {
                beta1: config.beta1,
                beta2: config.beta2,
                epsilon: config.epsilon,
                weight_decay: config.weight_decay,
                max_grad_norm: config.max_grad_norm,
            },
            parameters,
        )?;

        Ok(Self {
            model,
            optimizer,
            config,
            shapes,
        })
    }

    /// The trained model.
    pub fn model(&self) -> &GeneralCraLm {
        &self.model
    }

    /// The configuration this trainer was built with.
    pub fn config(&self) -> &TrainConfig {
        &self.config
    }

    /// Save the model, optimizer moments, step counter, and configurations to
    /// a self-contained binary checkpoint.
    ///
    /// The file is assembled in memory and checksummed before `fs::write`. A
    /// crash during the write can leave a partial file; the trailing checksum
    /// rejects it on load.
    pub fn save_checkpoint(&self, path: impl AsRef<Path>) -> Result<()> {
        crate::checkpoint::save(self, path.as_ref())
    }

    /// Load a checkpoint written by [`Trainer::save_checkpoint`] and rebuild a
    /// trainer ready to continue from the saved step.
    pub fn load_checkpoint(path: impl AsRef<Path>) -> Result<Self> {
        crate::checkpoint::load(path.as_ref())
    }

    pub(crate) fn optimizer(&self) -> &AdamW {
        &self.optimizer
    }

    pub(crate) fn optimizer_mut(&mut self) -> &mut AdamW {
        &mut self.optimizer
    }

    /// Run one forward pass, one reverse sweep, and one AdamW update.
    ///
    /// `lr` is the learning rate for this step; it must be finite and greater
    /// than zero. The returned report describes the forward pass that produced
    /// the gradients, so callers can log the training curve without an extra
    /// evaluation forward.
    pub fn train_step(&mut self, batch: &TokenBatch, lr: f64) -> Result<StepReport> {
        validate_lr(lr)?;

        let forward = self.model.forward(batch)?;
        let (loss, gradients) = forward.loss_and_backward()?;
        let stats = self.optimizer.step(lr, gradients.params())?;
        self.write_back()?;

        Ok(StepReport {
            loss: loss.mean,
            supervised: loss.supervised,
            grad_norm: stats.grad_norm,
            clipping_scale: stats.clipping_scale,
            step: stats.step as usize,
        })
    }

    /// Copy the optimizer's committed values back into the model.
    ///
    /// Shape and length checks run to completion before the first write, so a
    /// detected mismatch returns [`Error::Shape`] with the model unchanged.
    fn write_back(&mut self) -> Result<()> {
        // Phase 1: validate the optimizer's values and the model's shapes
        // without mutating anything.
        {
            let values = self.optimizer.values();
            if values.len() != self.shapes.len() {
                return Err(Error::Shape(format!(
                    "optimizer holds {} tensors but the model has {}",
                    values.len(),
                    self.shapes.len()
                )));
            }
            for (name, expected_shape) in &self.shapes {
                let parameter_values = values.get(name).ok_or_else(|| {
                    Error::Shape(format!("optimizer is missing parameter {name}"))
                })?;
                let expected_len = numel(expected_shape)?;
                if parameter_values.len() != expected_len {
                    return Err(Error::Shape(format!(
                        "optimizer value for parameter {name} has {} values, expected {expected_len}",
                        parameter_values.len()
                    )));
                }
                let tensor = self.model.weights().tensor(name).ok_or_else(|| {
                    Error::Shape(format!(
                        "language-model weights are missing parameter {name}"
                    ))
                })?;
                if tensor.shape() != expected_shape.as_slice() {
                    return Err(Error::Shape(format!(
                        "parameter {name} has shape {:?}, expected {expected_shape:?}",
                        tensor.shape()
                    )));
                }
            }
        }

        // Phase 2: shapes are proven consistent; copy the committed values.
        let values = self.optimizer.values();
        for (name, expected_shape) in &self.shapes {
            let parameter_values = values
                .get(name)
                .ok_or_else(|| Error::Shape(format!("optimizer is missing parameter {name}")))?;
            let tensor = self.model.weights_mut().tensor_mut(name).ok_or_else(|| {
                Error::Shape(format!(
                    "language-model weights are missing parameter {name}"
                ))
            })?;
            if tensor.shape() != expected_shape.as_slice() {
                return Err(Error::Shape(format!(
                    "parameter {name} has shape {:?}, expected {expected_shape:?}",
                    tensor.shape()
                )));
            }
            tensor.data_mut().copy_from_slice(parameter_values);
        }
        Ok(())
    }
}

fn validate_lr(lr: f64) -> Result<()> {
    if !lr.is_finite() || lr <= 0.0 {
        return Err(Error::Config(
            "lr must be a positive finite number".to_owned(),
        ));
    }
    Ok(())
}

impl std::fmt::Debug for Trainer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Trainer")
            .field("config", &self.config)
            .field("parameters", &self.shapes.len())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::{TrainConfig, Trainer};
    use crate::config::LmConfig;
    use crate::error::Error;
    use crate::lm::{GeneralCraLm, TokenBatch};
    use crate::tensor::{Mask, Tensor};
    use crate::weights::init_lm;

    fn train_config(lr: f64) -> TrainConfig {
        TrainConfig {
            lr,
            beta1: 0.9,
            beta2: 0.95,
            epsilon: 1e-8,
            weight_decay: 0.0,
            max_grad_norm: 1.0,
        }
    }

    fn tiny_config() -> LmConfig {
        LmConfig::new(4, 2, 1, 1, 4).expect("valid tiny configuration")
    }

    fn tiny_model(seed: u64) -> GeneralCraLm {
        let config = tiny_config();
        GeneralCraLm::new(config, init_lm(&config, seed)).expect("valid model")
    }

    fn tiny_batch() -> TokenBatch {
        let valid = Mask::new(vec![1, 4], vec![true; 4]).expect("valid mask");
        TokenBatch::from_i64(vec![1, 4], vec![0, 1, 2, 3], Some(valid)).expect("valid token batch")
    }

    #[test]
    fn trainer_rejects_invalid_learning_rates() {
        for lr in [0.0, -0.05, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let error = match Trainer::new(tiny_model(0), train_config(lr)) {
                Err(error) => error,
                Ok(_) => panic!("invalid learning rate must be rejected"),
            };
            assert_eq!(
                error,
                Error::Config("lr must be a positive finite number".into()),
                "learning rate {lr:?}"
            );
        }
    }

    #[test]
    fn trainer_parameters_mirror_the_31_state_dict_tensors() {
        let config = tiny_config();
        let weights = init_lm(&config, 3);
        let model = GeneralCraLm::new(config, weights.clone()).expect("valid model");
        let trainer_config = TrainConfig {
            weight_decay: 0.5,
            ..train_config(0.05)
        };
        let mut trainer = Trainer::new(model, trainer_config).expect("valid trainer");

        assert_eq!(trainer.config().lr, 0.05);
        assert_eq!(trainer.optimizer.values().len(), 31);
        for (name, tensor) in trainer.model().weights().iter() {
            assert_eq!(
                trainer
                    .optimizer
                    .values()
                    .get(name)
                    .expect("every weight is optimized")
                    .as_slice(),
                tensor.data(),
                "parameter {name} initial values"
            );
        }

        // `AdamW::values` exposes the committed values, not the internal decay
        // flags, so prove the flag assignment behaviorally: a zero-gradient
        // step applies decoupled decay only to the parameters registered with
        // `decay = true` (exactly the rank-2 tensors) and leaves every other
        // tensor bit-for-bit unchanged.
        let gradients: BTreeMap<String, Vec<f64>> = trainer
            .model()
            .weights()
            .iter()
            .map(|(name, tensor)| (name.clone(), vec![0.0; tensor.data().len()]))
            .collect();
        trainer
            .optimizer
            .step(0.05, &gradients)
            .expect("decay-only step");
        trainer.write_back().expect("write back");

        let decay = 1.0 - 0.05 * 0.5;
        for (name, tensor) in trainer.model().weights().iter() {
            let before = weights.tensor(name).expect("present").data();
            for (actual, old) in tensor.data().iter().zip(before) {
                if tensor.shape().len() == 2 {
                    assert_eq!(
                        actual.to_bits(),
                        (decay * old).to_bits(),
                        "parameter {name} must receive decoupled weight decay"
                    );
                } else {
                    assert_eq!(
                        actual.to_bits(),
                        old.to_bits(),
                        "parameter {name} must not receive weight decay"
                    );
                }
            }
        }
    }

    #[test]
    fn write_back_rejects_shape_drift_without_touching_the_model() {
        let mut trainer = Trainer::new(tiny_model(5), train_config(0.05)).expect("valid trainer");
        let before = trainer
            .model()
            .weights()
            .tensor("core.init_target.weight")
            .expect("present")
            .data()
            .to_vec();

        let tensor = trainer
            .model
            .weights_mut()
            .tensor_mut("lm_head.bias")
            .expect("present");
        *tensor = Tensor::zeros(vec![1]).expect("valid replacement shape");

        let error = match trainer.write_back() {
            Err(error) => error,
            Ok(()) => panic!("shape drift must be rejected"),
        };
        assert!(matches!(error, Error::Shape(message) if message.contains("lm_head.bias")));
        assert_eq!(
            trainer
                .model()
                .weights()
                .tensor("core.init_target.weight")
                .expect("present")
                .data(),
            before.as_slice(),
            "validation must run before any value is written"
        );
    }

    #[test]
    fn train_step_reports_the_forward_loss_and_writes_back_optimizer_values() {
        let config = tiny_config();
        let initial = init_lm(&config, 7);
        let model = GeneralCraLm::new(config, initial.clone()).expect("valid model");
        let mut trainer = Trainer::new(model, train_config(0.05)).expect("valid trainer");
        let batch = tiny_batch();

        // A per-step learning rate is validated before the forward pass, and a
        // rejected rate must not advance the optimizer.
        let error = match trainer.train_step(&batch, f64::NAN) {
            Err(error) => error,
            Ok(_) => panic!("invalid step learning rate must be rejected"),
        };
        assert_eq!(
            error,
            Error::Config("lr must be a positive finite number".into())
        );

        let first = trainer.train_step(&batch, 0.05).expect("training step");
        assert_eq!(first.step, 1);
        assert_eq!(first.supervised, 3);
        assert!(first.loss.is_finite() && first.loss > 0.0);
        assert!(first.grad_norm.is_finite() && first.grad_norm > 0.0);
        assert_eq!(
            first.clipping_scale,
            1.0f64.min(1.0 / first.grad_norm),
            "clipping scale must follow the global-norm rule"
        );
        assert!(
            trainer
                .model()
                .weights()
                .iter()
                .all(|(_, tensor)| tensor.is_finite()),
            "updated weights must be finite"
        );
        assert_ne!(
            trainer
                .model()
                .weights()
                .tensor("lm_head.bias")
                .expect("present")
                .data(),
            initial.tensor("lm_head.bias").expect("present").data(),
            "the optimizer must write its committed values back"
        );

        let second = trainer.train_step(&batch, 0.05).expect("training step");
        assert_eq!(second.step, 2);
    }
}
