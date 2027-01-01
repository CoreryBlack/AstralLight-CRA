//! Deterministic training loop for the causal language model.
//!
//! [`Trainer`] owns a [`GeneralCraLm`] together with the AdamW state that
//! optimizes it. The model's [`Weights`] are the canonical parameter store;
//! Trainer's optimizer keeps parameter metadata and moments without holding a
//! second full copy of the model's `state_dict` tensors. A matrix
//! (`shape.len() == 2`) receives decoupled weight decay; biases, `slot_ids`,
//! and the pair-role vectors do not.
//!
//! [`Trainer::train_step`] performs exactly one training step:
//!
//! 1. [`GeneralCraLm::forward`] records the full tensor tape for the batch;
//! 2. the training backward path returns mean next-token NLL and every
//!    parameter gradient while releasing intermediate adjoints;
//! 3. the linked AdamW update computes the global gradient norm, clips it,
//!    preflights every prospective update, and commits parameter values and
//!    moments directly into the model for reported errors.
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
//! * [`Error::Shape`] — the model's parameter count or a weight's shape no
//!   longer matches the optimizer layout. All shapes are validated before the
//!   update, so a rejected step leaves the model and optimizer untouched.
//! * Errors raised by [`GeneralCraLm::forward`], `loss_and_backward`, or the
//!   linked AdamW update (validation, non-finite values, non-finite gradients,
//!   moment-buffer limits) propagate unchanged. A failed update leaves both
//!   the model weights and optimizer moments unchanged.
//!
//! # Scope
//!
//! Untied CRA core layers and untied embeddings. CPU `f64` is the default; an optional
//! CUDA feature provides a hybrid compute path and an explicit FP32 device
//! optimizer. Checkpoints are self-contained binary files; device optimizer
//! state requires an explicit CUDA/PTX restore. The trainer accepts a rate per
//! update; the text CLI can persist a warmup/cosine schedule separately.
//! Gradient accumulation permits several microbatches per update;
//! it does not remove the pair-selection complexity.
//!
//! [`Weights`]: crate::weights::Weights

use std::collections::BTreeMap;
use std::path::Path;

pub mod native;
use crate::error::{Error, Result};
use crate::lm::{CandidateMemoryPlan, GeneralCraLm, TokenBatch};
#[cfg(all(feature = "cuda", unix))]
use crate::optim::ParameterLayout;
use crate::optim::{AdamW, AdamWConfig, Moments};
use crate::policy_gradient::{
    PolicyEpisode, PolicyGradientConfig, PolicyGradientReport, masked_distribution,
    policy_fingerprint, validate_policy_episode,
};
use crate::tensor::{Mask, Tensor};
#[cfg(all(feature = "cuda", unix))]
use crate::weights::Weights;
use crate::weights::lm_parameter_count;
use std::borrow::Borrow;

/// A sampled episode paired with the exact candidate-memory transition plan
/// used to produce its behavior probabilities. Plans used for training must
/// replay the complete trajectory from an empty bank.
#[derive(Debug, Clone)]
pub struct CandidateMemoryPolicyEpisode {
    pub policy: PolicyEpisode,
    pub memory: CandidateMemoryPlan,
}

/// A supervised action target and its declared, public decoding support.
#[derive(Debug, Clone)]
pub struct MaskedSupervisedTarget {
    pub token_position: usize,
    pub allowed_token_ids: Vec<i64>,
    pub target_token_id: i64,
}

/// A demonstration used only for masked behavioral cross-entropy. These are
/// not on-policy samples and do not claim a behavior-policy probability.
#[derive(Debug, Clone)]
pub struct MaskedSupervisedEpisode {
    pub token_ids: Vec<i64>,
    pub targets: Vec<MaskedSupervisedTarget>,
    pub candidate_memory: Option<CandidateMemoryPlan>,
    /// Optional legacy global feedback mask; mutually exclusive with candidate memory.
    pub feedback_seen: Option<Vec<bool>>,
}

/// Summary of a distinct supervised cross-entropy update.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaskedSupervisedReport {
    pub episodes: usize,
    pub target_tokens: usize,
    pub grad_norm: f64,
    pub clipping_scale: f64,
    pub step: usize,
}

/// Additional diagnostics for the opt-in auxiliary candidate-score objective.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CandidateScoreAuxiliaryReport {
    pub supervised: MaskedSupervisedReport,
    pub candidate_score_cross_entropy: f64,
    pub candidate_score_loss_weight: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EpisodeWeightReduction {
    SumNormalized,
    BatchMean,
}

/// Fixed, pre-registered scale for the optional existing-lane-score objective.
/// Its episode normalization matches the ordinary masked token CE.
pub const CANDIDATE_SCORE_AUXILIARY_CE_WEIGHT: f64 = 1.0;

#[cfg(all(feature = "cuda", unix))]
use crate::gpu::{CudaBackend, TrustedGeneralAdamwPtx};
#[cfg(all(feature = "cuda", unix))]
use cra_gpu::{DeviceAdamW, DeviceAdamWConfig, DeviceBuffer};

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
    /// Supervised predictions (adjacent valid pairs or one answer per query).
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
    #[cfg(all(feature = "cuda", unix))]
    parameter_layout: ParameterLayout,
    #[cfg(all(feature = "cuda", unix))]
    device_optimizer: Option<DeviceAdamW>,
    #[cfg(all(feature = "cuda", unix))]
    device_backend: Option<CudaBackend>,
    #[cfg(all(feature = "cuda", unix))]
    // CUDA parameter values are synchronized back into model Weights after
    // each device update. Moments remain authoritative on the device and are
    // read only for checkpoints.
    device_parameters_synced: bool,
}

/// Read-only checkpoint source for AdamW moments. CUDA moments stay on the
/// device and are exposed as bounded host chunks during serialization.
pub(crate) enum CheckpointMoments<'a> {
    Host(&'a BTreeMap<String, Moments>),
    #[cfg(all(feature = "cuda", unix))]
    Device {
        layout: &'a ParameterLayout,
        first: &'a DeviceBuffer<f32>,
        second: &'a DeviceBuffer<f32>,
    },
}

impl CheckpointMoments<'_> {
    pub(crate) fn component_len(&self, name: &str, second: bool) -> Result<usize> {
        match self {
            Self::Host(moments) => {
                let state = moments.get(name).ok_or_else(|| {
                    Error::Shape(format!("optimizer is missing moments for {name}"))
                })?;
                Ok(if second { state.v.len() } else { state.m.len() })
            }
            #[cfg(all(feature = "cuda", unix))]
            Self::Device { layout, .. } => Ok(checkpoint_layout_entry(layout, name)?.len),
        }
    }

    pub(crate) fn for_each_component_chunk(
        &self,
        name: &str,
        second: bool,
        chunk_elements: usize,
        mut visit: impl FnMut(&[f64]) -> Result<()>,
    ) -> Result<()> {
        if chunk_elements == 0 {
            return Err(Error::Value(
                "checkpoint moment chunk size must be positive".to_owned(),
            ));
        }
        match self {
            Self::Host(moments) => {
                let state = moments.get(name).ok_or_else(|| {
                    Error::Shape(format!("optimizer is missing moments for {name}"))
                })?;
                let values = if second { &state.v } else { &state.m };
                for chunk in values.chunks(chunk_elements) {
                    visit(chunk)?;
                }
                Ok(())
            }
            #[cfg(all(feature = "cuda", unix))]
            Self::Device {
                layout,
                first,
                second: second_moment,
            } => {
                let entry = checkpoint_layout_entry(layout, name)?;
                let buffer = if second { second_moment } else { first };
                if buffer.len() != layout.total_len() {
                    return Err(Error::Shape(format!(
                        "device moment buffer has {} values, expected {}",
                        buffer.len(),
                        layout.total_len()
                    )));
                }
                let capacity = entry.len.min(chunk_elements);
                let mut device_values = vec![0.0f32; capacity];
                let mut host_values = vec![0.0f64; capacity];
                let mut offset = 0usize;
                while offset < entry.len {
                    let count = (entry.len - offset).min(chunk_elements);
                    let packed_offset = entry.offset.checked_add(offset).ok_or_else(|| {
                        Error::Overflow("device moment range offset overflows usize".to_owned())
                    })?;
                    buffer
                        .download_range(packed_offset, &mut device_values[..count])
                        .map_err(|error| Error::Value(error.to_string()))?;
                    for index in 0..count {
                        let value = device_values[index];
                        if !value.is_finite() || (second && value < 0.0) {
                            return Err(Error::Value(format!(
                                "device {} moment for {name} contains invalid value at {}",
                                if second { "second" } else { "first" },
                                offset + index
                            )));
                        }
                        host_values[index] = f64::from(value);
                    }
                    visit(&host_values[..count])?;
                    offset += count;
                }
                Ok(())
            }
        }
    }
}

#[cfg(all(feature = "cuda", unix))]
fn checkpoint_layout_entry<'a>(
    layout: &'a ParameterLayout,
    name: &str,
) -> Result<&'a crate::optim::ParameterLayoutEntry> {
    layout
        .entries()
        .binary_search_by(|entry| entry.name.as_str().cmp(name))
        .map(|index| &layout.entries()[index])
        .map_err(|_| Error::Shape(format!("parameter layout is missing {name}")))
}

impl Trainer {
    /// Build a trainer for `model`, linking AdamW to its existing weights.
    ///
    /// The model must expose exactly its layer-specific parameter set
    /// ([`GeneralCraLm::new`] and `new_with_layers` validate this).
    /// Optimizer metadata is recorded in sorted name order; `decay` is `true`
    /// exactly for rank-2 tensors. Parameter values stay in the model.
    pub fn new(model: GeneralCraLm, config: TrainConfig) -> Result<Self> {
        Self::new_internal(model, config, None)
    }

    /// Rebuild a trainer using already-decoded moments without first creating
    /// another pair of parameter-sized zero moment buffers.
    pub(crate) fn new_restored(
        model: GeneralCraLm,
        config: TrainConfig,
        moments: BTreeMap<String, Moments>,
        step_count: u64,
    ) -> Result<Self> {
        Self::new_internal(model, config, Some((moments, step_count)))
    }

    fn new_internal(
        model: GeneralCraLm,
        config: TrainConfig,
        restored: Option<(BTreeMap<String, Moments>, u64)>,
    ) -> Result<Self> {
        // A train checkpoint stores only weights and optimizer state. The
        // first weight revision would also invalidate this address geometry.
        if model.evolution().active() {
            return Err(Error::Config("live experience belongs to frozen weights; save an inference bundle before starting a separate trainer".into()));
        }
        let optimizer_config = validate_train_config(config)?;

        let expected_parameters = lm_parameter_count(model.config(), model.layer_count())?;
        let weights = model.weights();
        if weights.len() != expected_parameters {
            return Err(Error::Shape(format!(
                "language-model weights must contain exactly {expected_parameters} tensors, found {}",
                weights.len()
            )));
        }

        let mut shapes = BTreeMap::new();
        for (name, tensor) in weights.iter() {
            let shape = tensor.shape().to_vec();
            shapes.insert(name.clone(), shape);
        }

        #[cfg(all(feature = "cuda", unix))]
        let parameter_layout = ParameterLayout::from_weights(weights)?;
        let optimizer = match restored {
            Some((moments, step_count)) => {
                AdamW::new_linked_with_state(optimizer_config, weights, moments, step_count)?
            }
            None => AdamW::new_linked(optimizer_config, weights)?,
        };

        Ok(Self {
            model,
            optimizer,
            config,
            shapes,
            #[cfg(all(feature = "cuda", unix))]
            parameter_layout,
            #[cfg(all(feature = "cuda", unix))]
            device_optimizer: None,
            #[cfg(all(feature = "cuda", unix))]
            device_backend: None,
            #[cfg(all(feature = "cuda", unix))]
            device_parameters_synced: true,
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

    /// Number of committed optimizer updates, including restored steps.
    pub fn step_count(&self) -> u64 {
        self.optimizer.step_count()
    }

    /// Whether updates use the explicit FP32 device AdamW path.
    #[cfg(all(feature = "cuda", unix))]
    pub fn is_cuda_adamw(&self) -> bool {
        self.device_optimizer.is_some()
    }

    pub(crate) fn checkpoint_backend_cuda(&self) -> bool {
        #[cfg(all(feature = "cuda", unix))]
        {
            self.device_optimizer.is_some()
        }
        #[cfg(not(all(feature = "cuda", unix)))]
        {
            false
        }
    }

    /// Attach a device-resident FP32 AdamW optimizer to this trainer.
    ///
    /// Existing model parameters and host AdamW moments are packed in stable
    /// name order and narrowed to FP32. The CUDA backend and optimizer share a
    /// context and stream; the host model is then updated from the widened
    /// uploaded FP32 parameters before the next forward pass. Calling
    /// this on a CPU trainer is an explicit precision migration and does not
    /// promise bitwise-equivalent CPU continuation. Subsequent training must
    /// use a CUDA train method; CPU methods reject this backend to prevent a
    /// silent precision change.
    #[cfg(all(feature = "cuda", unix))]
    pub fn enable_cuda_adamw(
        &mut self,
        cuda: &CudaBackend,
        ptx: &TrustedGeneralAdamwPtx,
    ) -> Result<()> {
        if self.device_optimizer.is_some() {
            return Err(Error::Config(
                "CUDA AdamW is already enabled for this trainer".to_owned(),
            ));
        }
        let packed_parameters = self.parameter_layout.pack_weights(self.model.weights())?;
        let first_moment =
            pack_moment_component(&self.parameter_layout, self.optimizer.moments(), true)?;
        let second_moment =
            pack_moment_component(&self.parameter_layout, self.optimizer.moments(), false)?;
        let decay: Vec<bool> = self
            .parameter_layout
            .entries()
            .iter()
            .flat_map(|entry| std::iter::repeat_n(entry.decay, entry.len))
            .collect();
        let device_config = DeviceAdamWConfig::new(
            narrow_hyperparameter("beta1", self.config.beta1)?,
            narrow_hyperparameter("beta2", self.config.beta2)?,
            narrow_hyperparameter("epsilon", self.config.epsilon)?,
            narrow_hyperparameter("weight_decay", self.config.weight_decay)?,
        )
        .map_err(|error| Error::Config(error.to_string()))?;
        let step = self.optimizer.step_count();
        let device_optimizer = load_and_publish_cuda_adamw_migration(
            &self.parameter_layout,
            &mut self.optimizer,
            self.model.weights_mut(),
            &packed_parameters,
            &first_moment,
            &second_moment,
            || {
                cuda.load_device_adamw_state(
                    ptx,
                    &packed_parameters,
                    &first_moment,
                    &second_moment,
                    step,
                    &decay,
                    device_config,
                )
                .map_err(|error| Error::Value(error.to_string()))
            },
        )?;
        self.device_optimizer = Some(device_optimizer);
        self.device_backend = Some(cuda.clone());
        self.device_parameters_synced = true;
        Ok(())
    }

    /// Save the model, optimizer moments, step counter, and configurations to
    /// a self-contained binary checkpoint. The checkpoint is streamed to a
    /// temporary file beside the destination, synced, and atomically renamed
    /// into place. A failed write leaves any existing destination untouched.
    pub fn save_checkpoint(&self, path: impl AsRef<Path>) -> Result<()> {
        self.ensure_checkpointable()?;
        crate::checkpoint::save(self, path.as_ref())
    }

    /// Load a checkpoint written by [`Trainer::save_checkpoint`] and rebuild a
    /// trainer ready to continue from the saved step.
    pub fn load_checkpoint(path: impl AsRef<Path>) -> Result<Self> {
        crate::checkpoint::load(path.as_ref())
    }

    /// Load a checkpoint, requiring explicitly supplied CUDA resources and
    /// trusted AdamW PTX if the saved optimizer backend is device FP32.
    #[cfg(all(feature = "cuda", unix))]
    pub fn load_checkpoint_cuda(
        path: impl AsRef<Path>,
        cuda: &CudaBackend,
        ptx: &TrustedGeneralAdamwPtx,
    ) -> Result<Self> {
        crate::checkpoint::load_cuda(path.as_ref(), cuda, ptx)
    }

    pub(crate) fn optimizer(&self) -> &AdamW {
        &self.optimizer
    }

    /// Run one forward pass, one reverse sweep, and one AdamW update.
    ///
    /// `lr` is the learning rate for this step; it must be finite and greater
    /// than zero. The returned report describes the forward pass that produced
    /// the gradients, so callers can log the training curve without an extra
    /// evaluation forward.
    pub fn train_step(&mut self, batch: &TokenBatch, lr: f64) -> Result<StepReport> {
        self.reject_cpu_update_with_device_optimizer()?;
        validate_lr(lr)?;

        let forward = self.model.training_forward(batch, false)?;
        let (loss, supervised, gradients) = forward.training_loss_and_backward()?;
        let stats = self
            .optimizer
            .step_linked(lr, &gradients, self.model.weights_mut())?;

        Ok(StepReport {
            loss,
            supervised,
            grad_norm: stats.grad_norm,
            clipping_scale: stats.clipping_scale,
            step: stats.step as usize,
        })
    }

    /// Compute an objective on the current continuous-input forward pass.
    /// The callback returns the logits cotangent and one named internal
    /// cotangent. Both are accumulated before clipping and the one AdamW
    /// update. The callback is responsible for masking the internal seed.
    pub fn train_continuous_with_auxiliary(
        &mut self,
        batch: &TokenBatch,
        features: &Tensor,
        lr: f64,
        node: &str,
        objective: impl FnOnce(&crate::lm::LmForward) -> Result<(Tensor, Tensor)>,
    ) -> Result<crate::optim::StepStats> {
        self.reject_cpu_update_with_device_optimizer()?;
        validate_lr(lr)?;
        let forward = self.model.forward_continuous_low_memory(batch, features)?;
        let (logits, internal) = objective(&forward)?;
        if !logits.is_finite() {
            return Err(Error::NonFinite("logits cotangent".into()));
        }
        let grads = forward.backward_with_named_cotangents(&logits, &[(node, &internal)])?;
        self.optimizer
            .step_linked(lr, grads.params(), self.model.weights_mut())
    }

    /// Rebuild native experience using the current weights, then predict
    /// one token per query from the same read-only state. An empty support
    /// slice provides the paired no-experience training control.
    /// `read` affects only the query, never the support observations.
    /// Use `ReadMode::Full` normally and `ReadMode::AddressOnly` to withhold
    /// direct writes from persistent units to the residual stream.
    ///
    /// Support is chronological and stop-gradient. Only the query tape is
    /// differentiated. Drop the temporary population before committing AdamW:
    /// its addresses and motor vectors belong to the old parameter geometry.
    pub fn train_episode(
        &mut self,
        support: &[(TokenBatch, i64)],
        queries: &TokenBatch,
        answers: &[i64],
        read: crate::core::evolution::ReadMode,
        lr: f64,
    ) -> Result<StepReport> {
        self.reject_cpu_update_with_device_optimizer()?;
        validate_lr(lr)?;
        if !self.model.config().is_dynamic() {
            return Err(Error::Config(
                "episode training requires a dynamic core".into(),
            ));
        }
        let learner = self.reobserve(support)?;
        let forward = learner.forward_controlled(queries, read)?;
        drop(learner);
        let loss = crate::lm::loss::terminal_loss(forward.logits(), &queries.valid, answers)?;
        let grads = forward.backward(&loss.cotangent)?;
        let stats = self
            .optimizer
            .step_linked(lr, grads.params(), self.model.weights_mut())?;
        Ok(StepReport {
            loss: loss.mean,
            supervised: loss.supervised,
            grad_norm: stats.grad_norm,
            clipping_scale: stats.clipping_scale,
            step: stats.step as usize,
        })
    }

    fn reobserve(&self, support: &[(TokenBatch, i64)]) -> Result<GeneralCraLm> {
        let mut learner = self.model.clone();
        for (input, observed) in support {
            learner.observe(learner.forward_low_memory(input)?, *observed)?;
        }
        Ok(learner)
    }

    /// Binary action policy gradient from a sampled action and its scalar
    /// consequence. No correct answer, memory label or alternative reward.
    pub fn act_and_learn<F: FnOnce(&[u32]) -> Vec<f64>>(
        &mut self,
        batch: &crate::lm::working::EventBatch,
        mode: crate::lm::working::WorkingMode,
        actions: [u32; 2],
        draws: &[f64],
        lr: f64,
        feedback: F,
    ) -> Result<Vec<u32>> {
        self.reject_cpu_update_with_device_optimizer()?;
        validate_lr(lr)?;
        let n = self.model.config().vocab_size;
        if actions[0] == actions[1]
            || actions.iter().any(|&a| a as usize >= n)
            || draws.iter().any(|x| !(0.0..1.0).contains(x))
            || batch.steps.first().map(Vec::len) != Some(draws.len())
        {
            return Err(Error::Value("invalid action batch".into()));
        }
        let f = self
            .model
            .forward_events(batch, crate::core::evolution::ReadMode::Full, mode)?;
        let [a, b] = actions.map(|i| i as usize);
        let ps = f
            .logits()
            .data()
            .chunks_exact(n)
            .map(|r| 1. / (1. + (r[b] - r[a]).exp()))
            .collect::<Vec<_>>();
        let chosen = ps
            .iter()
            .zip(draws)
            .map(|(p, d)| actions[usize::from(d >= p)])
            .collect::<Vec<_>>();
        let rewards = feedback(&chosen);
        if rewards.len() != chosen.len() {
            return Err(Error::Shape("feedback count".into()));
        }
        let mut grad = vec![0.; n * draws.len()];
        for (i, r) in rewards.into_iter().enumerate() {
            let g = r * (ps[i] - f64::from(chosen[i] == actions[0])) / draws.len() as f64;
            grad[i * n + a] = g;
            grad[i * n + b] = -g;
        }
        let gradients = f.action_gradient(grad)?;
        self.optimizer
            .step_linked(lr, &gradients, self.model.weights_mut())?;
        Ok(chosen)
    }

    /// One terminal label per stream. Backpropagate across every event and
    /// its token encoding, never across the construction of the support state.
    pub fn train_events(
        &mut self,
        support: &[(TokenBatch, i64)],
        streams: &crate::lm::working::EventBatch,
        answers: &[i64],
        mode: crate::lm::working::WorkingMode,
        lr: f64,
    ) -> Result<StepReport> {
        self.reject_cpu_update_with_device_optimizer()?;
        validate_lr(lr)?;
        let f = self.reobserve(support)?.forward_events(
            streams,
            crate::core::evolution::ReadMode::Full,
            mode,
        )?;
        let (loss, gradients) = f.backward(answers)?;
        let stats = self
            .optimizer
            .step_linked(lr, &gradients, self.model.weights_mut())?;
        Ok(StepReport {
            loss,
            supervised: answers.len(),
            grad_norm: stats.grad_norm,
            clipping_scale: stats.clipping_scale,
            step: stats.step as usize,
        })
    }

    /// Train one step without materializing the cubic ordered-pair grid.
    pub fn train_step_low_memory(&mut self, batch: &TokenBatch, lr: f64) -> Result<StepReport> {
        self.reject_cpu_update_with_device_optimizer()?;
        validate_lr(lr)?;
        let forward = self.model.training_forward(batch, true)?;
        let (loss, supervised, gradients) = forward.training_loss_and_backward()?;
        let stats = self
            .optimizer
            .step_linked(lr, &gradients, self.model.weights_mut())?;
        Ok(StepReport {
            loss,
            supervised,
            grad_norm: stats.grad_norm,
            clipping_scale: stats.clipping_scale,
            step: stats.step as usize,
        })
    }

    /// Apply one on-policy score-function update from complete sampled
    /// transcripts and terminal-return advantages.
    ///
    /// All episodes are validated against one behavior-policy fingerprint,
    /// packed into a padded batch, and differentiated with one CPU
    /// `LmForward::backward` call. A token at transcript position `p` receives
    /// its masked-softmax log-probability gradient at logits row `p - 1`.
    /// The objective is averaged over episodes, not sampled tokens:
    /// `mean_i(advantage_i * sum_t(log pi(token_it)))`. Existing linked
    /// AdamW applies its usual global norm clipping and keeps its moments and
    /// checkpoint state intact.
    ///
    /// Each transcript must be an exact rollout from the current model. The
    /// snapshot fingerprint is always checked; the optional recorded masked
    /// behavior log probability is also replayed using the supplied absolute
    /// tolerance. Sampling and replay must use the same full-prefix logits,
    /// allowed IDs, temperature, and no top-k truncation.
    ///
    /// This is intentionally a CPU path. If a CUDA AdamW optimizer is attached,
    /// the method errors instead of silently updating host weights or moments.
    pub fn train_policy_gradient_batch(
        &mut self,
        episodes: &[PolicyEpisode],
        lr: f64,
        policy_config: PolicyGradientConfig,
    ) -> Result<PolicyGradientReport> {
        self.train_policy_gradient_batch_inner(episodes, None, None, lr, policy_config)
    }

    /// Train policy episodes with per-token receipt-visibility masks.
    ///
    /// A true mask entry means a complete public verifier receipt has already
    /// appeared in that token's causal prefix and stays true for later valid
    /// tokens. It opens the recurrent slot-delta path globally for each token;
    /// it does not bind the receipt to a particular candidate or score its
    /// quality. Receipt values arrive only through the token transcript. The
    /// exact same mask must be supplied during rollout and replay so behavior
    /// log probabilities match.
    pub fn train_policy_gradient_batch_with_feedback_masks(
        &mut self,
        episodes: &[PolicyEpisode],
        feedback_seen: &[Vec<bool>],
        lr: f64,
        policy_config: PolicyGradientConfig,
    ) -> Result<PolicyGradientReport> {
        self.train_policy_gradient_batch_inner(
            episodes,
            Some(feedback_seen),
            None,
            lr,
            policy_config,
        )
    }

    /// Replay and update candidate-keyed recurrent memory through the entire
    /// sampled trajectory. The plan is carried alongside its policy episode,
    /// checked against its transcript and must start from an empty bank.
    pub fn train_policy_gradient_batch_with_candidate_memory(
        &mut self,
        trajectories: &[CandidateMemoryPolicyEpisode],
        lr: f64,
        policy_config: PolicyGradientConfig,
    ) -> Result<PolicyGradientReport> {
        let mut episodes = Vec::with_capacity(trajectories.len());
        let mut plans = Vec::with_capacity(trajectories.len());
        for trajectory in trajectories {
            if trajectory.memory.processed_prefix_len() != 0 {
                return Err(Error::Value(
                    "candidate-memory training must replay from an empty bank".into(),
                ));
            }
            trajectory
                .memory
                .validate_transcript(&trajectory.policy.token_ids)?;
            episodes.push(trajectory.policy.clone());
            plans.push(trajectory.memory.clone());
        }
        self.train_policy_gradient_batch_inner(&episodes, None, Some(&plans), lr, policy_config)
    }

    /// Perform one masked behavioral cross-entropy update on demonstrations.
    ///
    /// These targets are supervised data, not trajectories sampled by the
    /// current policy. No behavior log probability is supplied or replayed.
    /// Every target is validated against its transcript and declared support;
    /// any candidate-memory plan is replayed from an empty bank. The reduction
    /// is the mean over episodes of each episode's summed target-token losses,
    /// matching the policy-gradient batch's episode normalization.
    pub fn train_masked_supervised_batch(
        &mut self,
        demonstrations: &[MaskedSupervisedEpisode],
        lr: f64,
    ) -> Result<MaskedSupervisedReport> {
        self.train_masked_supervised_batch_impl(demonstrations, lr, false, None, None, None)
            .map(|(report, _)| report)
    }

    /// Perform the same masked behavioral cross-entropy update while using a
    /// caller-supplied continuous feature tensor as the input representation.
    /// `features` must have shape `[episodes, padded_tokens, vocab_size]` and
    /// align with the padded token batch built from `demonstrations`. The
    /// existing token embedding matrix projects each feature vector, so this
    /// path uses the same model parameters, output head, optimizer, and
    /// checkpoint format as ordinary token training.
    ///
    /// Candidate-memory plans and legacy global feedback masks are rejected
    /// until continuous inputs are supported by those replay lanes.
    pub fn train_continuous_masked_supervised_batch(
        &mut self,
        demonstrations: &[MaskedSupervisedEpisode],
        features: &Tensor,
        lr: f64,
    ) -> Result<MaskedSupervisedReport> {
        self.train_masked_supervised_batch_impl(
            demonstrations,
            lr,
            false,
            Some(features),
            None,
            None,
        )
        .map(|(report, _)| report)
    }

    /// Perform masked cross-entropy training on continuous inputs with one
    /// non-negative weight per episode. The objective is
    /// `sum_i(weight_i * episode_loss_i) / sum_i(weight_i)`, where each
    /// `episode_loss_i` is the sum of that episode's masked token losses.
    /// The weight denominator is computed after rescaling by the largest
    /// weight, preserving this objective without overflowing when finite
    /// weights have a non-finite raw sum.
    pub fn train_continuous_masked_supervised_batch_with_episode_weights(
        &mut self,
        demonstrations: &[MaskedSupervisedEpisode],
        features: &Tensor,
        episode_weights: &[f64],
        lr: f64,
    ) -> Result<MaskedSupervisedReport> {
        self.train_masked_supervised_batch_impl(
            demonstrations,
            lr,
            false,
            Some(features),
            Some(episode_weights),
            Some(EpisodeWeightReduction::SumNormalized),
        )
        .map(|(report, _)| report)
    }

    /// Perform continuous masked cross-entropy training with an episode
    /// weight and the batch-mean reduction `sum_i(weight_i * episode_loss_i) /
    /// batch_size`. This matches the earlier CAIP class-weighted objective.
    /// Unlike [`Self::train_continuous_masked_supervised_batch_with_episode_weights`],
    /// the weights are not normalized to sum to one. Their raw sum must be
    /// finite and positive.
    pub fn train_continuous_masked_supervised_batch_with_batch_mean_episode_weights(
        &mut self,
        demonstrations: &[MaskedSupervisedEpisode],
        features: &Tensor,
        episode_weights: &[f64],
        lr: f64,
    ) -> Result<MaskedSupervisedReport> {
        self.train_masked_supervised_batch_impl(
            demonstrations,
            lr,
            false,
            Some(features),
            Some(episode_weights),
            Some(EpisodeWeightReduction::BatchMean),
        )
        .map(|(report, _)| report)
    }

    /// Opt in to an auxiliary CE on the existing candidate-memory lane scores
    /// at the same masked candidate-ID targets. The ordinary final-token CE is
    /// retained at full weight; both objectives use the same legal candidate
    /// ID support and the same mean-over-episodes normalization. The auxiliary
    /// coefficient is fixed at [`CANDIDATE_SCORE_AUXILIARY_CE_WEIGHT`].
    pub fn train_masked_supervised_batch_with_candidate_score_auxiliary_ce(
        &mut self,
        demonstrations: &[MaskedSupervisedEpisode],
        lr: f64,
    ) -> Result<CandidateScoreAuxiliaryReport> {
        let (supervised, candidate_score_cross_entropy) =
            self.train_masked_supervised_batch_impl(demonstrations, lr, true, None, None, None)?;
        Ok(CandidateScoreAuxiliaryReport {
            supervised,
            candidate_score_cross_entropy,
            candidate_score_loss_weight: CANDIDATE_SCORE_AUXILIARY_CE_WEIGHT,
        })
    }

    fn train_masked_supervised_batch_impl(
        &mut self,
        demonstrations: &[MaskedSupervisedEpisode],
        lr: f64,
        with_candidate_score_auxiliary_ce: bool,
        continuous_features: Option<&Tensor>,
        episode_weights: Option<&[f64]>,
        episode_weight_reduction: Option<EpisodeWeightReduction>,
    ) -> Result<(MaskedSupervisedReport, f64)> {
        if demonstrations.is_empty() {
            return Err(Error::Value("supervised batch must not be empty".into()));
        }
        let with_memory = demonstrations[0].candidate_memory.is_some();
        let with_global_feedback = demonstrations[0].feedback_seen.is_some();
        if with_memory && with_global_feedback {
            return Err(Error::Value(
                "supervised replay cannot combine memory modes".into(),
            ));
        }
        if continuous_features.is_some() && (with_memory || with_global_feedback) {
            return Err(Error::Value(
                "continuous supervised inputs do not support candidate memory or feedback masks"
                    .into(),
            ));
        }
        if episode_weights.is_some() && continuous_features.is_none() {
            return Err(Error::Value(
                "episode weights are only supported by continuous supervised inputs".into(),
            ));
        }
        if episode_weights.is_some() != episode_weight_reduction.is_some() {
            return Err(Error::Value(
                "episode weight reduction requires episode weights".into(),
            ));
        }
        if with_candidate_score_auxiliary_ce && !with_memory {
            return Err(Error::Value(
                "candidate-score auxiliary CE requires candidate-memory plans".into(),
            ));
        }
        let episode_advantages = match episode_weights {
            Some(weights) => episode_weight_advantages(
                weights,
                demonstrations.len(),
                episode_weight_reduction.expect("validated above"),
            )?,
            None => vec![1.0; demonstrations.len()],
        };
        let mut episodes = Vec::with_capacity(demonstrations.len());
        let mut plans = Vec::with_capacity(demonstrations.len());
        let mut feedback_masks = Vec::with_capacity(demonstrations.len());
        let mut candidate_score_targets = Vec::with_capacity(demonstrations.len());
        let structural_fingerprint = policy_fingerprint(&self.model);
        for (demonstration, advantage) in demonstrations.iter().zip(episode_advantages) {
            if demonstration.candidate_memory.is_some() != with_memory
                || demonstration.feedback_seen.is_some() != with_global_feedback
            {
                return Err(Error::Value(
                    "supervised batches cannot mix memory modes".into(),
                ));
            }
            if let Some(plan) = &demonstration.candidate_memory {
                if plan.processed_prefix_len() != 0 {
                    return Err(Error::Value(
                        "supervised memory replay must start with an empty bank".into(),
                    ));
                }
                plan.validate_transcript(&demonstration.token_ids)?;
                if with_candidate_score_auxiliary_ce {
                    let mut candidate_support = plan.candidate_token_ids().to_vec();
                    candidate_support.sort_unstable();
                    for target in &demonstration.targets {
                        let row_position =
                            target.token_position.checked_sub(1).ok_or_else(|| {
                                Error::Value("candidate target has no preceding logits row".into())
                            })?;
                        if target.token_position >= demonstration.token_ids.len()
                            || target.allowed_token_ids.len() < 2
                        {
                            return Err(Error::Value(
                                "candidate-score auxiliary target has an empty support or invalid transcript position".into(),
                            ));
                        }
                        let mut declared_support = target.allowed_token_ids.clone();
                        declared_support.sort_unstable();
                        if declared_support.windows(2).any(|pair| pair[0] == pair[1])
                            || declared_support
                                .iter()
                                .any(|token| !candidate_support.contains(token))
                        {
                            return Err(Error::Value(
                                "candidate-score auxiliary support must be a unique subset of declared candidate IDs".into(),
                            ));
                        }
                        if !target.allowed_token_ids.contains(&target.target_token_id)
                            || !plan.score_candidate_ids(row_position)
                        {
                            return Err(Error::Value(
                                "candidate-score auxiliary target is not scored at its declared decision row".into(),
                            ));
                        }
                    }
                    candidate_score_targets.push(demonstration.targets.clone());
                }
                plans.push(plan.clone());
            }
            if let Some(mask) = &demonstration.feedback_seen {
                feedback_masks.push(mask.clone());
            }
            let sampled_tokens = demonstration
                .targets
                .iter()
                .map(|target| crate::policy_gradient::SampledToken {
                    token_position: target.token_position,
                    allowed_token_ids: target.allowed_token_ids.clone(),
                    chosen_token_id: target.target_token_id,
                    temperature: 1.0,
                    behavior_log_probability: None,
                })
                .collect();
            // This fingerprint is an internal shape/snapshot guard, not a
            // claim that the current model generated the demonstration.
            episodes.push(PolicyEpisode {
                token_ids: demonstration.token_ids.clone(),
                sampled_tokens,
                advantage,
                behavior_policy_fingerprint: structural_fingerprint,
            });
        }
        let (report, candidate_score_cross_entropy) = self
            .train_policy_gradient_batch_inner_with_candidate_score_auxiliary(
                &episodes,
                with_global_feedback.then_some(feedback_masks.as_slice()),
                with_memory.then_some(plans.as_slice()),
                with_candidate_score_auxiliary_ce.then_some(candidate_score_targets.as_slice()),
                if with_candidate_score_auxiliary_ce {
                    CANDIDATE_SCORE_AUXILIARY_CE_WEIGHT
                } else {
                    0.0
                },
                continuous_features,
                lr,
                PolicyGradientConfig {
                    replay_logprob_tolerance: None,
                },
            )?;
        Ok((
            MaskedSupervisedReport {
                episodes: report.episodes,
                target_tokens: report.sampled_tokens,
                grad_norm: report.grad_norm,
                clipping_scale: report.clipping_scale,
                step: report.step,
            },
            candidate_score_cross_entropy,
        ))
    }

    fn train_policy_gradient_batch_inner(
        &mut self,
        episodes: &[PolicyEpisode],
        feedback_masks: Option<&[Vec<bool>]>,
        candidate_plans: Option<&[CandidateMemoryPlan]>,
        lr: f64,
        policy_config: PolicyGradientConfig,
    ) -> Result<PolicyGradientReport> {
        self.train_policy_gradient_batch_inner_with_candidate_score_auxiliary(
            episodes,
            feedback_masks,
            candidate_plans,
            None,
            0.0,
            None,
            lr,
            policy_config,
        )
        .map(|(report, _)| report)
    }

    fn train_policy_gradient_batch_inner_with_candidate_score_auxiliary(
        &mut self,
        episodes: &[PolicyEpisode],
        feedback_masks: Option<&[Vec<bool>]>,
        candidate_plans: Option<&[CandidateMemoryPlan]>,
        candidate_score_targets: Option<&[Vec<MaskedSupervisedTarget>]>,
        candidate_score_loss_weight: f64,
        continuous_features: Option<&Tensor>,
        lr: f64,
        policy_config: PolicyGradientConfig,
    ) -> Result<(PolicyGradientReport, f64)> {
        self.reject_cpu_update_with_device_optimizer()?;
        validate_lr(lr)?;
        if let Some(tolerance) = policy_config.replay_logprob_tolerance {
            if !tolerance.is_finite() || tolerance < 0.0 {
                return Err(Error::Config(
                    "replay log-probability tolerance must be finite and non-negative".to_owned(),
                ));
            }
        }
        if episodes.is_empty() {
            return Err(Error::Value(
                "policy-gradient batch must contain at least one episode".to_owned(),
            ));
        }
        if candidate_score_targets.is_some() && candidate_plans.is_none() {
            return Err(Error::Value(
                "candidate-score auxiliary CE requires candidate-memory plans".into(),
            ));
        }
        if continuous_features.is_some()
            && (feedback_masks.is_some()
                || candidate_plans.is_some()
                || candidate_score_targets.is_some())
        {
            return Err(Error::Value(
                "continuous supervised inputs do not support candidate memory or feedback masks"
                    .into(),
            ));
        }
        if let Some(targets) = candidate_score_targets {
            if targets.len() != episodes.len() {
                return Err(Error::Shape(format!(
                    "candidate-score targets have {} rows for {} episodes",
                    targets.len(),
                    episodes.len()
                )));
            }
            if !candidate_score_loss_weight.is_finite() || candidate_score_loss_weight <= 0.0 {
                return Err(Error::Config(
                    "candidate-score auxiliary CE weight must be positive and finite".into(),
                ));
            }
        } else if candidate_score_loss_weight != 0.0 {
            return Err(Error::Value(
                "candidate-score auxiliary CE weight requires auxiliary targets".into(),
            ));
        }
        if let Some(feedback_masks) = feedback_masks {
            if feedback_masks.len() != episodes.len() {
                return Err(Error::Shape(format!(
                    "feedback mask batch has {} rows for {} policy episodes",
                    feedback_masks.len(),
                    episodes.len()
                )));
            }
            for (index, (episode, mask)) in episodes.iter().zip(feedback_masks).enumerate() {
                if mask.len() != episode.token_ids.len() {
                    return Err(Error::Shape(format!(
                        "feedback mask for episode {index} has {} entries for {} tokens",
                        mask.len(),
                        episode.token_ids.len()
                    )));
                }
                let mut seen = false;
                for &visible in mask {
                    if visible {
                        seen = true;
                    } else if seen {
                        return Err(Error::Value(format!(
                            "feedback mask for episode {index} must remain true after a visible receipt"
                        )));
                    }
                }
            }
        }

        let behavior_fingerprint = policy_fingerprint(&self.model);
        for episode in episodes {
            validate_policy_episode(episode, &self.model, behavior_fingerprint)?;
        }

        let batch_size = episodes.len();
        let max_tokens = episodes
            .iter()
            .map(|episode| episode.token_ids.len())
            .max()
            .expect("non-empty policy-gradient batch");
        let vocab = self.model.config().vocab_size;
        let token_count = batch_size
            .checked_mul(max_tokens)
            .ok_or_else(|| Error::Overflow("policy-gradient token batch overflows usize".into()))?;
        let logits_count = token_count.checked_mul(vocab).ok_or_else(|| {
            Error::Overflow("policy-gradient logits buffer overflows usize".into())
        })?;
        let mut token_ids = vec![0i64; token_count];
        let mut valid = vec![false; token_count];
        let mut feedback_data = feedback_masks.map(|_| vec![false; token_count]);
        for (row, episode) in episodes.iter().enumerate() {
            let start = row * max_tokens;
            let end = start + episode.token_ids.len();
            token_ids[start..end].copy_from_slice(&episode.token_ids);
            valid[start..end].fill(true);
            if let (Some(feedback_data), Some(feedback_masks)) =
                (feedback_data.as_mut(), feedback_masks)
            {
                feedback_data[start..end].copy_from_slice(&feedback_masks[row]);
            }
        }
        let batch_shape = vec![batch_size, max_tokens];
        let batch = TokenBatch::from_i64(
            batch_shape.clone(),
            token_ids,
            Some(Mask::new(batch_shape.clone(), valid)?),
        )?;
        let forward = if let Some(features) = continuous_features {
            self.model.forward_continuous_low_memory(&batch, features)?
        } else if let Some(plans) = candidate_plans {
            self.model
                .forward_low_memory_with_candidate_memory(&batch, plans, None)?
        } else if let Some(feedback_data) = feedback_data {
            let feedback_seen = Mask::new(batch_shape, feedback_data)?;
            self.model
                .forward_low_memory_with_feedback_mask(&batch, &feedback_seen)?
        } else {
            self.model.forward_low_memory(&batch)?
        };
        let logits = forward.logits();
        if logits.shape() != [batch_size, max_tokens, vocab] {
            return Err(Error::Shape(format!(
                "policy-gradient forward returned logits shape {:?}, expected [{batch_size}, {max_tokens}, {vocab}]",
                logits.shape()
            )));
        }

        let mut candidate_score_auxiliary_ce = 0.0;
        let candidate_score_auxiliary_cotangent = if let Some(targets_by_episode) =
            candidate_score_targets
        {
            let plans = candidate_plans.expect("validated above");
            let candidate_scores = forward
                .value("candidate_memory.candidate_scores")
                .ok_or_else(|| {
                    Error::Value(
                        "candidate-score auxiliary CE requires existing candidate lane scores"
                            .into(),
                    )
                })?;
            let candidate_tokens = plans[0].candidate_token_ids();
            let candidate_count = candidate_tokens.len();
            if plans
                .iter()
                .any(|plan| plan.candidate_token_ids() != candidate_tokens)
                || candidate_scores.shape() != [token_count, candidate_count]
            {
                return Err(Error::Shape(format!(
                    "candidate lane score shape {:?} does not match [{token_count}, {candidate_count}]",
                    candidate_scores.shape()
                )));
            }
            let mut auxiliary_cotangent = vec![0.0; candidate_scores.numel()];
            let mut auxiliary_loss = 0.0;
            let episode_scale = 1.0 / batch_size as f64;
            for (episode_index, targets) in targets_by_episode.iter().enumerate() {
                let support = candidate_tokens;
                for target in targets {
                    let score_position = target.token_position.checked_sub(1).ok_or_else(|| {
                        Error::Value("candidate target has no preceding score row".into())
                    })?;
                    if target.token_position >= episodes[episode_index].token_ids.len()
                        || score_position >= max_tokens
                        || !plans[episode_index].score_candidate_ids(score_position)
                    {
                        return Err(Error::Value(
                            "candidate-score auxiliary target has no scored decision row".into(),
                        ));
                    }
                    if target.allowed_token_ids.len() < 2 {
                        return Err(Error::Value(
                            "candidate-score auxiliary support must contain at least two candidates".into(),
                        ));
                    }
                    let mut seen_support = std::collections::BTreeSet::new();
                    let support_columns: Vec<usize> = target
                        .allowed_token_ids
                        .iter()
                        .map(|token| {
                            if !seen_support.insert(*token) {
                                return Err(Error::Value(
                                    "candidate-score auxiliary support contains duplicate IDs"
                                        .into(),
                                ));
                            }
                            support
                                .iter()
                                .position(|candidate_token| candidate_token == token)
                                .ok_or_else(|| {
                                    Error::Value(format!(
                                        "allowed token {token} is not a declared candidate lane"
                                    ))
                                })
                        })
                        .collect::<Result<_, _>>()?;
                    let chosen_support_index = target
                        .allowed_token_ids
                        .iter()
                        .position(|token| *token == target.target_token_id)
                        .ok_or_else(|| {
                            Error::Value(
                                "candidate-score gold ID is outside its legal support".into(),
                            )
                        })?;
                    let row = episode_index * max_tokens + score_position;
                    let row_start = row * candidate_count;
                    let support_scores: Vec<f64> = support_columns
                        .iter()
                        .map(|column| candidate_scores.data()[row_start + column])
                        .collect();
                    let local_support: Vec<i64> = (0..support_scores.len())
                        .map(|index| index as i64)
                        .collect();
                    let (probabilities, chosen_log_probability) =
                        crate::policy_gradient::masked_distribution(
                            &support_scores,
                            &local_support,
                            chosen_support_index as i64,
                            1.0,
                        )?;
                    auxiliary_loss += -chosen_log_probability * episode_scale;
                    let seed_scale = episode_scale * candidate_score_loss_weight;
                    for ((column, probability), support_index) in support_columns
                        .iter()
                        .zip(probabilities)
                        .zip(0..support_columns.len())
                    {
                        auxiliary_cotangent[row_start + column] += seed_scale
                            * (probability
                                - if support_index == chosen_support_index {
                                    1.0
                                } else {
                                    0.0
                                });
                    }
                }
            }
            candidate_score_auxiliary_ce = auxiliary_loss;
            Some(Tensor::from_vec(
                candidate_scores.shape().to_vec(),
                auxiliary_cotangent,
            )?)
        } else {
            None
        };

        let mut cotangent = vec![0.0f64; logits_count];
        let batch_scale = 1.0 / batch_size as f64;
        let mut sampled_tokens = 0usize;
        let mut advantage_sum = 0.0f64;
        for (episode_index, episode) in episodes.iter().enumerate() {
            advantage_sum += episode.advantage;
            for sampled in &episode.sampled_tokens {
                let logits_row = episode_index * max_tokens + sampled.token_position - 1;
                let logits_start = logits_row * vocab;
                let logits_end = logits_start + vocab;
                let (probabilities, replayed_log_probability) = masked_distribution(
                    &logits.data()[logits_start..logits_end],
                    &sampled.allowed_token_ids,
                    sampled.chosen_token_id,
                    sampled.temperature,
                )?;
                if let Some(tolerance) = policy_config.replay_logprob_tolerance {
                    let behavior = sampled.behavior_log_probability.ok_or_else(|| {
                        Error::Value(
                            "behavior log probability is required when replay validation is enabled"
                                .to_owned(),
                        )
                    })?;
                    if (behavior - replayed_log_probability).abs() > tolerance {
                        return Err(Error::Value(format!(
                            "off-policy token at transcript position {}: behavior log probability {behavior} differs from replay {replayed_log_probability} by more than {tolerance}",
                            sampled.token_position
                        )));
                    }
                }

                // For loss `-A log pi`, d(loss)/d(raw_logits) is
                // `A / temperature * (p - one_hot)`. The episode-mean factor
                // is applied here; token decisions are deliberately summed.
                let scale = batch_scale * episode.advantage / sampled.temperature;
                for (&token, probability) in sampled.allowed_token_ids.iter().zip(probabilities) {
                    cotangent[logits_start + token as usize] = scale
                        * (probability
                            - if token == sampled.chosen_token_id {
                                1.0
                            } else {
                                0.0
                            });
                }
                sampled_tokens += 1;
            }
        }
        if !advantage_sum.is_finite() || cotangent.iter().any(|value| !value.is_finite()) {
            return Err(Error::NonFinite(
                "policy-gradient batch cotangent".to_owned(),
            ));
        }
        let cotangent = Tensor::from_vec(vec![batch_size, max_tokens, vocab], cotangent)?;
        let gradients =
            if let Some(candidate_score_cotangent) = candidate_score_auxiliary_cotangent.as_ref() {
                forward.backward_with_named_cotangents(
                    &cotangent,
                    &[(
                        "candidate_memory.candidate_scores",
                        candidate_score_cotangent,
                    )],
                )?
            } else {
                forward.backward(&cotangent)?
            };
        if gradients
            .params()
            .values()
            .any(|values| values.iter().any(|value| !value.is_finite()))
        {
            return Err(Error::NonFinite(
                "policy-gradient parameter gradients".to_owned(),
            ));
        }
        let stats = self
            .optimizer
            .step_linked(lr, gradients.params(), self.model.weights_mut())?;

        Ok((
            PolicyGradientReport {
                episodes: batch_size,
                sampled_tokens,
                mean_advantage: advantage_sum / batch_size as f64,
                grad_norm: stats.grad_norm,
                clipping_scale: stats.clipping_scale,
                step: stats.step as usize,
            },
            candidate_score_auxiliary_ce,
        ))
    }

    /// Train one low-memory step with strict CUDA linear projections.
    #[cfg(all(feature = "cuda", unix))]
    pub fn train_step_cuda_low_memory(
        &mut self,
        batch: &TokenBatch,
        lr: f64,
        cuda: &crate::gpu::CudaBackend,
    ) -> Result<StepReport> {
        validate_lr(lr)?;
        self.validate_cuda_backend(cuda)?;
        self.train_accumulated_with(std::iter::once(Ok(batch)), lr, true, |model, batch| {
            model.training_forward_cuda(batch, cuda, true)
        })
    }

    /// Accumulate token-weighted gradients across microbatches and apply one
    /// AdamW update. Each microbatch's forward tape is released before the next.
    /// This matches the mean loss over all supervised adjacent token pairs,
    /// including when the microbatches contain different amounts of padding.
    /// An invalid microbatch aborts without advancing the optimizer.
    pub fn train_accumulated<'a>(
        &mut self,
        batches: impl IntoIterator<Item = &'a TokenBatch>,
        lr: f64,
    ) -> Result<StepReport> {
        self.train_accumulated_with(batches.into_iter().map(Ok), lr, false, |model, batch| {
            model.training_forward(batch, false)
        })
    }

    /// Accumulate microbatches on the low-memory CPU path.
    pub fn train_accumulated_low_memory<'a>(
        &mut self,
        batches: impl IntoIterator<Item = &'a TokenBatch>,
        lr: f64,
    ) -> Result<StepReport> {
        self.train_accumulated_with(batches.into_iter().map(Ok), lr, false, |model, batch| {
            model.training_forward(batch, true)
        })
    }

    /// Train using CUDA FP32 linear projections and host f64 remaining ops.
    /// By default parameters and optimizer state remain on the host; after
    /// [`Self::enable_cuda_adamw`], the optimizer state uses device FP32 while
    /// gradients and the model mirror remain on the host. The CUDA context
    /// must be opened explicitly; failures abort without CPU fallback.
    #[cfg(all(feature = "cuda", unix))]
    pub fn train_accumulated_cuda<'a>(
        &mut self,
        batches: impl IntoIterator<Item = &'a TokenBatch>,
        lr: f64,
        cuda: &crate::gpu::CudaBackend,
    ) -> Result<StepReport> {
        self.validate_cuda_backend(cuda)?;
        self.train_accumulated_with(batches.into_iter().map(Ok), lr, true, |model, batch| {
            model.training_forward_cuda(batch, cuda, false)
        })
    }

    /// Accumulate microbatches using CUDA linear projections and the
    /// low-memory pair-selection path.
    #[cfg(all(feature = "cuda", unix))]
    pub fn train_accumulated_cuda_low_memory<'a>(
        &mut self,
        batches: impl IntoIterator<Item = &'a TokenBatch>,
        lr: f64,
        cuda: &crate::gpu::CudaBackend,
    ) -> Result<StepReport> {
        self.validate_cuda_backend(cuda)?;
        self.train_accumulated_with(batches.into_iter().map(Ok), lr, true, |model, batch| {
            model.training_forward_cuda(batch, cuda, true)
        })
    }

    /// Consume fallible owned microbatches one at a time. A source error
    /// aborts the accumulated step before any optimizer update is committed.
    pub fn train_accumulated_stream(
        &mut self,
        batches: impl IntoIterator<Item = Result<TokenBatch>>,
        lr: f64,
        low_memory: bool,
    ) -> Result<StepReport> {
        self.train_accumulated_with(batches, lr, false, |model, batch| {
            model.training_forward(batch, low_memory)
        })
    }

    /// Consume fallible owned microbatches using the hybrid CUDA forward path.
    #[cfg(all(feature = "cuda", unix))]
    pub fn train_accumulated_stream_cuda(
        &mut self,
        batches: impl IntoIterator<Item = Result<TokenBatch>>,
        lr: f64,
        cuda: &crate::gpu::CudaBackend,
        low_memory: bool,
    ) -> Result<StepReport> {
        self.validate_cuda_backend(cuda)?;
        self.train_accumulated_with(batches, lr, true, |model, batch| {
            model.training_forward_cuda(batch, cuda, low_memory)
        })
    }

    fn train_accumulated_with<B: Borrow<TokenBatch>>(
        &mut self,
        batches: impl IntoIterator<Item = Result<B>>,
        lr: f64,
        cuda_forward: bool,
        mut forward: impl FnMut(&GeneralCraLm, &TokenBatch) -> Result<crate::lm::LmForward>,
    ) -> Result<StepReport> {
        validate_lr(lr)?;
        #[cfg(all(feature = "cuda", unix))]
        if self.device_optimizer.is_some() && !cuda_forward {
            return Err(Error::Config(
                "CUDA AdamW requires a CUDA training method".to_owned(),
            ));
        }
        #[cfg(all(feature = "cuda", unix))]
        if cuda_forward {
            self.ensure_device_parameters_synced()?;
        }
        #[cfg(not(all(feature = "cuda", unix)))]
        let _ = cuda_forward;
        let mut sums: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        let mut total = 0usize;
        let mut loss_sum = 0.0;
        let mut has_gradient_buffer = false;
        for batch in batches {
            let batch = batch?;
            let (loss, supervised, mut gradients) =
                forward(&self.model, batch.borrow())?.training_loss_and_backward()?;
            total = total.checked_add(supervised).ok_or_else(|| {
                Error::Overflow("supervised token count overflows usize".to_owned())
            })?;
            let count = supervised as f64;
            loss_sum += loss * count;
            if !has_gradient_buffer {
                // Move the first microbatch's owned gradient buffers into the
                // accumulation map. This preserves the former zero-filled
                // sum's `+0.0 + value * count` arithmetic without allocating
                // another full parameter-sized buffer.
                initialize_gradient_sums(&mut gradients, count);
                sums = gradients;
                has_gradient_buffer = true;
            } else {
                for (name, values) in &gradients {
                    let sum = sums
                        .entry(name.clone())
                        .or_insert_with(|| vec![0.0; values.len()]);
                    for (dst, value) in sum.iter_mut().zip(values) {
                        *dst += value * count;
                    }
                }
            }
        }
        if total == 0 {
            return Err(Error::Value(
                "at least one microbatch is required".to_owned(),
            ));
        }
        let mean_loss = loss_sum / total as f64;
        if !mean_loss.is_finite() {
            return Err(Error::NonFinite("accumulated loss".to_owned()));
        }
        for values in sums.values_mut() {
            for value in values {
                *value /= total as f64;
            }
        }
        #[cfg(all(feature = "cuda", unix))]
        if self.device_optimizer.is_some() {
            return self.apply_device_update(&sums, mean_loss, total, lr);
        }
        let stats = self
            .optimizer
            .step_linked(lr, &sums, self.model.weights_mut())?;
        Ok(StepReport {
            loss: mean_loss,
            supervised: total,
            grad_norm: stats.grad_norm,
            clipping_scale: stats.clipping_scale,
            step: stats.step as usize,
        })
    }

    #[cfg(all(feature = "cuda", unix))]
    fn apply_device_update(
        &mut self,
        gradients: &BTreeMap<String, Vec<f64>>,
        loss: f64,
        supervised: usize,
        lr: f64,
    ) -> Result<StepReport> {
        self.ensure_device_parameters_synced()?;
        let packed_gradients = self.parameter_layout.pack_f64(gradients)?;
        let learning_rate = narrow_hyperparameter("learning rate", lr)?;
        let max_grad_norm = self.config.max_grad_norm;
        let optimizer = self
            .device_optimizer
            .as_mut()
            .ok_or_else(|| Error::Config("CUDA AdamW is not enabled".to_owned()))?;
        optimizer
            .gradients_mut()
            .copy_from(&packed_gradients)
            .map_err(|error| Error::Value(error.to_string()))?;
        let norm = optimizer
            .gradient_norm_and_clip(max_grad_norm)
            .map_err(|error| Error::Value(error.to_string()))?;
        self.device_parameters_synced = false;
        // A CUDA call can fail during context cleanup after its commit kernel
        // was submitted but before DeviceAdamW increments its host step. The
        // step counter therefore cannot prove that an error left state intact.
        // Keep this trainer poisoned on any error from step; a verified
        // checkpoint is required to restart safely.
        let stats = optimizer
            .step(learning_rate, norm.clipping_scale)
            .map_err(|error| Error::Value(error.to_string()))?;
        let step = usize::try_from(stats.step)
            .map_err(|_| Error::Overflow("optimizer step exceeds usize".to_owned()))?;

        let mut packed_parameters = vec![0.0f32; self.parameter_layout.total_len()];
        optimizer
            .parameters()
            .download(&mut packed_parameters)
            .map_err(|error| Error::Value(error.to_string()))?;
        self.parameter_layout
            .unpack_f32_into_weights(&packed_parameters, self.model.weights_mut())?;
        self.optimizer.synchronize_linked_step_count(stats.step)?;
        self.device_parameters_synced = true;
        Ok(StepReport {
            loss,
            supervised,
            grad_norm: norm.l2_norm,
            clipping_scale: f64::from(norm.clipping_scale),
            step,
        })
    }

    fn reject_cpu_update_with_device_optimizer(&self) -> Result<()> {
        #[cfg(all(feature = "cuda", unix))]
        if self.device_optimizer.is_some() {
            return Err(Error::Config(
                "CUDA AdamW requires a CUDA training method".to_owned(),
            ));
        }
        Ok(())
    }

    pub(crate) fn ensure_checkpointable(&self) -> Result<()> {
        #[cfg(all(feature = "cuda", unix))]
        self.ensure_device_parameters_synced()?;
        Ok(())
    }

    /// Return checkpoint moments from the active optimizer backend.
    ///
    /// CUDA steps leave the host AdamW moments stale to avoid copying two full
    /// parameter-sized arrays back after every update. Checkpoint creation is
    /// the synchronization boundary that reads the device's authoritative
    /// moments; the serialized checkpoint format remains unchanged.
    pub(crate) fn checkpoint_moments(&self) -> Result<CheckpointMoments<'_>> {
        self.ensure_checkpointable()?;
        #[cfg(all(feature = "cuda", unix))]
        if let Some(optimizer) = &self.device_optimizer {
            return Ok(CheckpointMoments::Device {
                layout: &self.parameter_layout,
                first: optimizer.first_moment(),
                second: optimizer.second_moment(),
            });
        }
        Ok(CheckpointMoments::Host(self.optimizer.moments()))
    }

    #[cfg(all(feature = "cuda", unix))]
    fn ensure_device_parameters_synced(&self) -> Result<()> {
        if !self.device_parameters_synced {
            return Err(Error::Value(
                "CUDA optimizer parameters are not synchronized with the host model".to_owned(),
            ));
        }
        Ok(())
    }

    #[cfg(all(feature = "cuda", unix))]
    fn validate_cuda_backend(&self, cuda: &CudaBackend) -> Result<()> {
        self.ensure_device_parameters_synced()?;
        if self
            .device_backend
            .as_ref()
            .is_some_and(|backend| !backend.shares_context(cuda))
        {
            return Err(Error::Config(
                "CUDA AdamW and forward pass must share the same CUDA backend".to_owned(),
            ));
        }
        Ok(())
    }
}

#[cfg(all(feature = "cuda", unix))]
fn pack_moment_component(
    layout: &ParameterLayout,
    moments: &BTreeMap<String, Moments>,
    first: bool,
) -> Result<Vec<f32>> {
    for entry in layout.entries() {
        let state = moments.get(&entry.name).ok_or_else(|| {
            Error::Shape(format!(
                "packed values are missing parameter {}",
                entry.name
            ))
        })?;
        let component = if first { &state.m } else { &state.v };
        if component.len() != entry.len {
            return Err(Error::Shape(format!(
                "parameter {} has {} values, expected {}",
                entry.name,
                component.len(),
                entry.len
            )));
        }
    }
    if let Some(name) = moments.keys().find(|name| {
        layout
            .entries()
            .binary_search_by(|entry| entry.name.cmp(name))
            .is_err()
    }) {
        return Err(Error::Shape(format!(
            "packed values contain unexpected parameter {name}"
        )));
    }

    let mut packed = vec![0.0f32; layout.total_len()];
    for entry in layout.entries() {
        let state = &moments[&entry.name];
        let component = if first { &state.m } else { &state.v };
        for (index, &value) in component.iter().enumerate() {
            if !value.is_finite() {
                return Err(Error::NonFiniteParam(entry.name.clone()));
            }
            // Check in FP64 before narrowing: a tiny negative second moment
            // could otherwise underflow to -0.0f32 and evade the check.
            if !first && value < 0.0 {
                return Err(Error::Value(format!(
                    "second moment for {} at index {index} is negative",
                    entry.name
                )));
            }
            let narrowed = value as f32;
            if !narrowed.is_finite() {
                return Err(Error::Value(format!(
                    "parameter {} value at index {index} is not representable as finite f32",
                    entry.name
                )));
            }
            packed[entry.offset + index] = narrowed;
        }
    }
    Ok(packed)
}

#[cfg(all(feature = "cuda", unix))]
fn load_and_publish_cuda_adamw_migration<T>(
    layout: &ParameterLayout,
    optimizer: &mut AdamW,
    weights: &mut Weights,
    parameters: &[f32],
    first: &[f32],
    second: &[f32],
    load_device: impl FnOnce() -> Result<T>,
) -> Result<T> {
    // This is one joint preflight for both host destinations. No COW write or
    // optimizer update occurs before the device state has loaded successfully.
    layout.validate_packed_f32_for_weights(parameters, weights)?;
    optimizer.validate_packed_moment_components(layout, first, second)?;
    let device = load_device()?;

    // Both publish operations are infallible after the joint preflight. The
    // model write follows its ordinary tensor-level Arc COW semantics.
    optimizer.publish_packed_moment_components(layout, first, second);
    layout.publish_packed_f32_into_weights(parameters, weights);
    Ok(device)
}

#[cfg(all(feature = "cuda", unix))]
fn narrow_hyperparameter(name: &str, value: f64) -> Result<f32> {
    if !value.is_finite() {
        return Err(Error::Config(format!("CUDA AdamW {name} must be finite")));
    }
    let narrowed = value as f32;
    if !narrowed.is_finite() {
        return Err(Error::Config(format!(
            "CUDA AdamW {name} is outside FP32 range"
        )));
    }
    if value != 0.0 && narrowed == 0.0 {
        return Err(Error::Config(format!(
            "CUDA AdamW {name} underflows to zero in FP32"
        )));
    }
    Ok(narrowed)
}

pub(crate) fn validate_train_config(config: TrainConfig) -> Result<AdamWConfig> {
    validate_lr(config.lr)?;
    AdamWConfig::new(
        config.beta1,
        config.beta2,
        config.epsilon,
        config.weight_decay,
        config.max_grad_norm,
    )
}

fn validate_lr(lr: f64) -> Result<()> {
    if !lr.is_finite() || lr <= 0.0 {
        return Err(Error::Config(
            "lr must be a positive finite number".to_owned(),
        ));
    }
    Ok(())
}

/// Convert episode weights into the advantages consumed by the policy batch's
/// existing `1 / batch_size` reduction. `SumNormalized` rescales weights to
/// sum to `batch_size`; `BatchMean` keeps the original weights so the resulting
/// objective is `sum(weight_i * episode_loss_i) / batch_size`.
fn episode_weight_advantages(
    weights: &[f64],
    batch_size: usize,
    reduction: EpisodeWeightReduction,
) -> Result<Vec<f64>> {
    if weights.len() != batch_size {
        return Err(Error::Shape(format!(
            "episode weight count {} does not match batch size {batch_size}",
            weights.len()
        )));
    }
    let mut max_weight = 0.0f64;
    for (index, &weight) in weights.iter().enumerate() {
        if !weight.is_finite() || weight < 0.0 {
            return Err(Error::Value(format!(
                "episode weight at index {index} must be finite and non-negative"
            )));
        }
        max_weight = max_weight.max(weight);
    }
    if max_weight == 0.0 {
        return Err(Error::Value(
            "episode weights must contain at least one positive value".into(),
        ));
    }

    if reduction == EpisodeWeightReduction::BatchMean {
        // This mode intentionally preserves the CAIP batch-mean scaling.
        // Kahan summation improves the finite/positive raw-sum check while
        // still rejecting an unrepresentable sum before any forward/update.
        let mut sum = 0.0;
        let mut compensation = 0.0;
        for &weight in weights {
            let corrected = weight - compensation;
            let next = sum + corrected;
            if !next.is_finite() {
                return Err(Error::NonFinite("batch-mean episode weight sum".into()));
            }
            compensation = (next - sum) - corrected;
            sum = next;
        }
        if sum <= 0.0 {
            return Err(Error::Value(
                "episode weights must have a positive finite sum".into(),
            ));
        }
        return Ok(weights.to_vec());
    }

    // Kahan summation over values in [0, 1] avoids overflow and reduces loss
    // of precision when the class-weight scale varies substantially.
    let mut scaled_sum = 0.0;
    let mut compensation = 0.0;
    for &weight in weights {
        let term = weight / max_weight;
        let corrected = term - compensation;
        let next = scaled_sum + corrected;
        compensation = (next - scaled_sum) - corrected;
        scaled_sum = next;
    }
    if !scaled_sum.is_finite() || scaled_sum <= 0.0 {
        return Err(Error::NonFinite("normalized episode weight sum".into()));
    }

    let batch_scale = batch_size as f64;
    let advantages: Vec<f64> = weights
        .iter()
        .map(|weight| (weight / max_weight) / scaled_sum * batch_scale)
        .collect();
    if advantages.iter().any(|advantage| !advantage.is_finite()) {
        return Err(Error::NonFinite(
            "normalized episode weight advantages".into(),
        ));
    }
    Ok(advantages)
}

fn initialize_gradient_sums(gradients: &mut BTreeMap<String, Vec<f64>>, weight: f64) {
    for values in gradients.values_mut() {
        for value in values {
            // Match adding the weighted gradient into a +0.0 initialized sum,
            // including the sign of zero and every rounding step.
            *value = 0.0 + *value * weight;
        }
    }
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
    use std::sync::Arc;

    use super::{
        CANDIDATE_SCORE_AUXILIARY_CE_WEIGHT, MaskedSupervisedEpisode, MaskedSupervisedTarget,
        StepReport, TrainConfig, Trainer, initialize_gradient_sums,
    };
    #[cfg(all(feature = "cuda", unix))]
    use super::{CheckpointMoments, load_and_publish_cuda_adamw_migration, pack_moment_component};
    use crate::config::LmConfig;
    use crate::error::Error;
    use crate::lm::{GeneralCraLm, TokenBatch};
    use crate::optim::{AdamW, Parameter};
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

    #[test]
    fn terminal_action_feedback_is_signed_and_validated() -> crate::Result<()> {
        use crate::{
            core::evolution::ReadMode,
            lm::working::{EventBatch, WorkingMode},
        };
        let m = GeneralCraLm::fresh(10, 6, 5, 31)?;
        let batch = EventBatch {
            events: TokenBatch::from_i64(vec![3, 1], vec![2, 3, 4], None)?,
            steps: vec![vec![0], vec![1], vec![2]],
        };
        let mode = WorkingMode::Adaptive;
        let margin = |m: &GeneralCraLm| -> crate::Result<f64> {
            let f = m.forward_events(&batch, ReadMode::Full, mode)?;
            Ok(f.logits().data()[1] - f.logits().data()[2])
        };
        for reward in [-1., 1.] {
            let mut t = Trainer::new(m.clone(), train_config(1e-5))?;
            for bad in [vec![], vec![f64::NAN]] {
                assert!(
                    t.act_and_learn(&batch, mode, [1, 2], &[0.], 1e-5, |_| bad)
                        .is_err()
                );
                assert_eq!(t.step_count(), 0);
            }
            let chosen = t.act_and_learn(&batch, mode, [1, 2], &[0.], 1e-5, |_| vec![reward])?;
            assert_eq!(chosen, [1]);
            assert!((margin(t.model())? - margin(&m)?) * reward > 0.);
        }
        Ok(())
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

    fn candidate_score_plan(final_token: i64) -> (Vec<i64>, crate::lm::CandidateMemoryPlan) {
        use crate::lm::{CandidateMemoryEvent, CandidateMemoryPlan};
        let token_ids = vec![1, 4, 16, 28, 6, 7, final_token];
        let mut reads = vec![Vec::new(); token_ids.len()];
        reads[5] = vec![0, 1];
        let mut score_ids = vec![false; token_ids.len()];
        score_ids[5] = true;
        let mut events = vec![None; token_ids.len()];
        events[2] = Some(CandidateMemoryEvent::Proposed {
            candidate_id: 0,
            parent_ids: vec![],
        });
        events[3] = Some(CandidateMemoryEvent::Proposed {
            candidate_id: 1,
            parent_ids: vec![],
        });
        events[4] = Some(CandidateMemoryEvent::ProbeObserved { candidate_id: 0 });
        let plan = CandidateMemoryPlan::new(
            token_ids.clone(),
            vec![50, 51, 52],
            0,
            reads,
            score_ids,
            events,
        )
        .unwrap();
        (token_ids, plan)
    }

    fn candidate_score_demo(target: i64) -> MaskedSupervisedEpisode {
        let (token_ids, candidate_memory) = candidate_score_plan(target);
        MaskedSupervisedEpisode {
            token_ids,
            targets: vec![MaskedSupervisedTarget {
                token_position: 6,
                allowed_token_ids: vec![50, 51],
                target_token_id: target,
            }],
            candidate_memory: Some(candidate_memory),
            feedback_seen: None,
        }
    }

    #[test]
    fn candidate_score_auxiliary_ce_uses_allowed_subset_and_equal_episode_mean() {
        use crate::config::LmConfig;
        use crate::lm::GeneralCraLm;
        use crate::policy_gradient::masked_log_probability;
        use crate::weights::init_lm;

        let config = LmConfig::new(128, 4, 2, 2, 16).unwrap();
        let mut trainer = Trainer::new(
            GeneralCraLm::new(config, init_lm(&config, 91)).unwrap(),
            train_config(0.001),
        )
        .unwrap();
        let demonstrations = vec![candidate_score_demo(51), candidate_score_demo(50)];
        let expected_auxiliary_ce = demonstrations
            .iter()
            .map(|demonstration| {
                let batch = TokenBatch::from_i64(
                    vec![1, demonstration.token_ids.len()],
                    demonstration.token_ids.clone(),
                    None,
                )
                .unwrap();
                let forward = trainer
                    .model()
                    .forward_low_memory_with_candidate_memory(
                        &batch,
                        std::slice::from_ref(demonstration.candidate_memory.as_ref().unwrap()),
                        None,
                    )
                    .unwrap();
                let scores = forward.value("candidate_memory.candidate_scores").unwrap();
                let score_row = &scores.data()[5 * 3..5 * 3 + 3];
                let chosen_column = if demonstration.targets[0].target_token_id == 50 {
                    0
                } else {
                    1
                };
                -masked_log_probability(score_row, &[0, 1], chosen_column, 1.0).unwrap()
            })
            .sum::<f64>()
            / demonstrations.len() as f64;
        let report = trainer
            .train_masked_supervised_batch_with_candidate_score_auxiliary_ce(&demonstrations, 0.001)
            .unwrap();
        assert_eq!(report.supervised.episodes, 2);
        assert_eq!(report.supervised.target_tokens, 2);
        assert_eq!(report.supervised.step, 1);
        assert_eq!(
            report.candidate_score_loss_weight,
            CANDIDATE_SCORE_AUXILIARY_CE_WEIGHT
        );
        assert!((report.candidate_score_cross_entropy - expected_auxiliary_ce).abs() < 1e-12);

        let fingerprint_before_rejection =
            crate::policy_gradient::policy_fingerprint(trainer.model());
        let mut singleton_support = candidate_score_demo(51);
        singleton_support.targets[0].allowed_token_ids = vec![51];
        assert!(
            trainer
                .train_masked_supervised_batch_with_candidate_score_auxiliary_ce(
                    &[singleton_support],
                    0.001,
                )
                .is_err()
        );
        assert_eq!(
            crate::policy_gradient::policy_fingerprint(trainer.model()),
            fingerprint_before_rejection
        );
    }

    #[test]
    fn masked_supervised_update_increases_target_probability_and_rejects_mismatch() {
        use crate::policy_gradient::{masked_log_probability, policy_fingerprint};

        let mut trainer = Trainer::new(tiny_model(7), train_config(0.001)).unwrap();
        let demonstration = MaskedSupervisedEpisode {
            token_ids: vec![0, 1],
            targets: vec![MaskedSupervisedTarget {
                token_position: 1,
                allowed_token_ids: vec![1, 2],
                target_token_id: 1,
            }],
            candidate_memory: None,
            feedback_seen: None,
        };
        let target_log_probability = |trainer: &Trainer| {
            let batch = TokenBatch::from_i64(vec![1, 2], vec![0, 1], None).unwrap();
            let forward = trainer.model().forward_low_memory(&batch).unwrap();
            masked_log_probability(&forward.logits().data()[..4], &[1, 2], 1, 1.0).unwrap()
        };
        let before = target_log_probability(&trainer);
        let report = trainer
            .train_masked_supervised_batch(&[demonstration.clone()], 0.001)
            .unwrap();
        assert_eq!(report.episodes, 1);
        assert_eq!(report.target_tokens, 1);
        assert!(report.grad_norm.is_finite() && report.grad_norm > 0.0);
        assert!(target_log_probability(&trainer) > before);

        let snapshot = policy_fingerprint(trainer.model());
        let mut invalid = demonstration;
        invalid.targets[0].target_token_id = 2;
        assert!(
            trainer
                .train_masked_supervised_batch(&[invalid], 0.001)
                .is_err()
        );
        assert_eq!(policy_fingerprint(trainer.model()), snapshot);
    }

    fn continuous_supervised_demos() -> Vec<MaskedSupervisedEpisode> {
        vec![
            MaskedSupervisedEpisode {
                token_ids: vec![0, 1, 3],
                targets: vec![MaskedSupervisedTarget {
                    token_position: 2,
                    allowed_token_ids: vec![0, 1, 2, 3],
                    target_token_id: 3,
                }],
                candidate_memory: None,
                feedback_seen: None,
            },
            MaskedSupervisedEpisode {
                token_ids: vec![3, 0],
                targets: vec![MaskedSupervisedTarget {
                    token_position: 1,
                    allowed_token_ids: vec![0, 1, 2, 3],
                    target_token_id: 0,
                }],
                candidate_memory: None,
                feedback_seen: None,
            },
        ]
    }

    fn one_hot_features(demonstrations: &[MaskedSupervisedEpisode], vocab: usize) -> Tensor {
        let max_tokens = demonstrations
            .iter()
            .map(|episode| episode.token_ids.len())
            .max()
            .unwrap();
        let mut data = vec![0.0; demonstrations.len() * max_tokens * vocab];
        for (row, episode) in demonstrations.iter().enumerate() {
            for (position, &token_id) in episode.token_ids.iter().enumerate() {
                let offset = (row * max_tokens + position) * vocab + token_id as usize;
                data[offset] = 1.0;
            }
        }
        Tensor::from_vec(vec![demonstrations.len(), max_tokens, vocab], data).unwrap()
    }

    #[test]
    fn continuous_one_hot_supervision_matches_discrete_update_and_adamw_state() {
        let demonstrations = continuous_supervised_demos();
        let features = one_hot_features(&demonstrations, 4);
        let mut discrete = Trainer::new(tiny_model(151), train_config(0.001)).unwrap();
        let mut continuous = Trainer::new(tiny_model(151), train_config(0.001)).unwrap();

        let discrete_report = discrete
            .train_masked_supervised_batch(&demonstrations, 0.001)
            .unwrap();
        let continuous_report = continuous
            .train_continuous_masked_supervised_batch(&demonstrations, &features, 0.001)
            .unwrap();

        assert_eq!(continuous_report.episodes, discrete_report.episodes);
        assert_eq!(
            continuous_report.target_tokens,
            discrete_report.target_tokens
        );
        assert_eq!(continuous_report.step, discrete_report.step);
        assert!((continuous_report.grad_norm - discrete_report.grad_norm).abs() < 1e-12);
        assert!((continuous_report.clipping_scale - discrete_report.clipping_scale).abs() < 1e-12);
        assert_eq!(continuous.optimizer.moments(), discrete.optimizer.moments());
        assert_eq!(continuous.model.weights(), discrete.model.weights());
    }

    #[test]
    fn continuous_episode_weights_of_one_match_unweighted_update() {
        let demonstrations = continuous_supervised_demos();
        let features = one_hot_features(&demonstrations, 4);
        let mut unweighted = Trainer::new(tiny_model(155), train_config(0.001)).unwrap();
        let mut weighted = Trainer::new(tiny_model(155), train_config(0.001)).unwrap();

        let unweighted_report = unweighted
            .train_continuous_masked_supervised_batch(&demonstrations, &features, 0.001)
            .unwrap();
        let weighted_report = weighted
            .train_continuous_masked_supervised_batch_with_episode_weights(
                &demonstrations,
                &features,
                &[1.0, 1.0],
                0.001,
            )
            .unwrap();
        assert_eq!(weighted_report, unweighted_report);
        assert_eq!(weighted.optimizer.moments(), unweighted.optimizer.moments());
        assert_eq!(weighted.model.weights(), unweighted.model.weights());

        // Max-rescaling should also preserve the normalized objective when the
        // raw sum of otherwise valid weights would overflow f64.
        let mut huge_weights = Trainer::new(tiny_model(155), train_config(0.001)).unwrap();
        huge_weights
            .train_continuous_masked_supervised_batch_with_episode_weights(
                &demonstrations,
                &features,
                &[f64::MAX, f64::MAX],
                0.001,
            )
            .unwrap();
        assert_eq!(
            huge_weights.optimizer.moments(),
            unweighted.optimizer.moments()
        );
        assert_eq!(huge_weights.model.weights(), unweighted.model.weights());
    }

    #[test]
    fn batch_mean_episode_weights_of_one_match_unweighted_update() {
        let demonstrations = continuous_supervised_demos();
        let features = one_hot_features(&demonstrations, 4);
        let mut unweighted = Trainer::new(tiny_model(159), train_config(0.001)).unwrap();
        let mut weighted = Trainer::new(tiny_model(159), train_config(0.001)).unwrap();

        let unweighted_report = unweighted
            .train_continuous_masked_supervised_batch(&demonstrations, &features, 0.001)
            .unwrap();
        let weighted_report = weighted
            .train_continuous_masked_supervised_batch_with_batch_mean_episode_weights(
                &demonstrations,
                &features,
                &[1.0, 1.0],
                0.001,
            )
            .unwrap();
        assert_eq!(weighted_report, unweighted_report);
        assert_eq!(weighted.optimizer.moments(), unweighted.optimizer.moments());
        assert_eq!(weighted.model.weights(), unweighted.model.weights());
    }

    #[test]
    fn batch_mean_episode_weights_match_direct_gradient_scale_not_weight_mean() {
        let demonstrations = continuous_supervised_demos();
        let weighted_features = one_hot_features(&demonstrations, 4);
        let repeated = vec![
            demonstrations[0].clone(),
            demonstrations[1].clone(),
            demonstrations[1].clone(),
            demonstrations[1].clone(),
        ];
        let repeated_features = one_hot_features(&repeated, 4);
        let config = TrainConfig {
            max_grad_norm: 1e9,
            ..train_config(0.001)
        };
        let mut batch_mean = Trainer::new(tiny_model(160), config).unwrap();
        let mut repeated_mean = Trainer::new(tiny_model(160), config).unwrap();
        let mut sum_normalized = Trainer::new(tiny_model(160), config).unwrap();

        let batch_mean_report = batch_mean
            .train_continuous_masked_supervised_batch_with_batch_mean_episode_weights(
                &demonstrations,
                &weighted_features,
                &[1.0, 3.0],
                0.001,
            )
            .unwrap();
        let repeated_report = repeated_mean
            .train_continuous_masked_supervised_batch(&repeated, &repeated_features, 0.001)
            .unwrap();
        sum_normalized
            .train_continuous_masked_supervised_batch_with_episode_weights(
                &demonstrations,
                &weighted_features,
                &[1.0, 3.0],
                0.001,
            )
            .unwrap();

        assert_eq!(batch_mean_report.clipping_scale, 1.0);
        assert_eq!(repeated_report.clipping_scale, 1.0);
        assert!((batch_mean_report.grad_norm - 2.0 * repeated_report.grad_norm).abs() < 1e-12);
        for (name, state) in batch_mean.optimizer.moments() {
            let repeated_state = &repeated_mean.optimizer.moments()[name];
            let normalized_state = &sum_normalized.optimizer.moments()[name];
            for (index, ((actual_m, repeated_m), normalized_m)) in state
                .m
                .iter()
                .zip(&repeated_state.m)
                .zip(&normalized_state.m)
                .enumerate()
            {
                assert!(
                    (actual_m - 2.0 * repeated_m).abs() < 1e-12,
                    "batch-mean first moment {name}[{index}] must be twice the mean reduction"
                );
                assert!(
                    (actual_m - 2.0 * normalized_m).abs() < 1e-12,
                    "batch-mean and sum-normalized first moments differ by batch size"
                );
            }
            for (index, ((actual_v, repeated_v), normalized_v)) in state
                .v
                .iter()
                .zip(&repeated_state.v)
                .zip(&normalized_state.v)
                .enumerate()
            {
                assert!(
                    (actual_v - 4.0 * repeated_v).abs() < 1e-12,
                    "batch-mean second moment {name}[{index}] must be four times the mean reduction"
                );
                assert!(
                    (actual_v - 4.0 * normalized_v).abs() < 1e-12,
                    "batch-mean and sum-normalized second moments differ by squared batch size"
                );
            }
        }
    }

    #[test]
    fn batch_mean_episode_weights_reject_bad_sums_without_advancing() {
        let demonstrations = continuous_supervised_demos();
        let features = one_hot_features(&demonstrations, 4);
        let invalid_weights: [&[f64]; 6] = [
            &[],
            &[1.0],
            &[1.0, 1.0, 1.0],
            &[0.0, 0.0],
            &[f64::NAN, 1.0],
            &[f64::MAX, f64::MAX],
        ];
        let mut trainer = Trainer::new(tiny_model(161), train_config(0.001)).unwrap();
        let initial_weights = trainer.model.weights().clone();
        let initial_moments = trainer.optimizer.moments().clone();
        for weights in invalid_weights {
            assert!(
                trainer
                    .train_continuous_masked_supervised_batch_with_batch_mean_episode_weights(
                        &demonstrations,
                        &features,
                        weights,
                        0.001,
                    )
                    .is_err()
            );
            assert_eq!(trainer.model.weights(), &initial_weights);
            assert_eq!(trainer.optimizer.moments(), &initial_moments);
            assert_eq!(trainer.step_count(), 0);
        }
        for weights in [&[1.0, -1.0][..], &[1.0, f64::INFINITY][..]] {
            assert!(
                trainer
                    .train_continuous_masked_supervised_batch_with_batch_mean_episode_weights(
                        &demonstrations,
                        &features,
                        weights,
                        0.001,
                    )
                    .is_err()
            );
            assert_eq!(trainer.step_count(), 0);
        }
    }

    #[test]
    fn continuous_episode_weights_match_a_one_to_three_repeated_batch() {
        let demonstrations = continuous_supervised_demos();
        let weighted_features = one_hot_features(&demonstrations, 4);
        let repeated = vec![
            demonstrations[0].clone(),
            demonstrations[1].clone(),
            demonstrations[1].clone(),
            demonstrations[1].clone(),
        ];
        let repeated_features = one_hot_features(&repeated, 4);
        let mut weighted = Trainer::new(tiny_model(156), train_config(0.001)).unwrap();
        let mut repeated_reference = Trainer::new(tiny_model(156), train_config(0.001)).unwrap();

        let weighted_report = weighted
            .train_continuous_masked_supervised_batch_with_episode_weights(
                &demonstrations,
                &weighted_features,
                &[1.0, 3.0],
                0.001,
            )
            .unwrap();
        let repeated_report = repeated_reference
            .train_continuous_masked_supervised_batch(&repeated, &repeated_features, 0.001)
            .unwrap();

        assert_eq!(weighted_report.episodes, 2);
        assert_eq!(repeated_report.episodes, 4);
        assert_eq!(weighted_report.target_tokens, 2);
        assert_eq!(repeated_report.target_tokens, 4);
        assert!((weighted_report.grad_norm - repeated_report.grad_norm).abs() < 1e-12);
        assert!((weighted_report.clipping_scale - repeated_report.clipping_scale).abs() < 1e-12);
        for (name, tensor) in weighted.model.weights().iter() {
            let expected = repeated_reference.model.weights().tensor(name).unwrap();
            assert_eq!(tensor.shape(), expected.shape(), "weight shape for {name}");
            for (index, (actual, expected)) in tensor.data().iter().zip(expected.data()).enumerate()
            {
                assert!(
                    (actual - expected).abs() <= 1e-12,
                    "weighted/repeated parameter {name}[{index}] differs: {actual} vs {expected}"
                );
            }
        }
        for (name, state) in weighted.optimizer.moments() {
            let expected = &repeated_reference.optimizer.moments()[name];
            for (component, actual, expected) in [
                ("first", state.m.as_slice(), expected.m.as_slice()),
                ("second", state.v.as_slice(), expected.v.as_slice()),
            ] {
                for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                    assert!(
                        (actual - expected).abs() <= 1e-12,
                        "weighted/repeated {component} moment {name}[{index}] differs: {actual} vs {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn continuous_episode_weights_reject_bad_vectors_without_advancing() {
        let demonstrations = continuous_supervised_demos();
        let features = one_hot_features(&demonstrations, 4);
        let invalid_weights: [&[f64]; 6] = [
            &[],
            &[1.0],
            &[1.0, 1.0, 1.0],
            &[0.0, 0.0],
            &[f64::NAN, 1.0],
            &[1.0, f64::INFINITY],
        ];
        let mut trainer = Trainer::new(tiny_model(157), train_config(0.001)).unwrap();
        let initial_weights = trainer.model.weights().clone();
        let initial_moments = trainer.optimizer.moments().clone();
        for weights in invalid_weights {
            assert!(
                trainer
                    .train_continuous_masked_supervised_batch_with_episode_weights(
                        &demonstrations,
                        &features,
                        weights,
                        0.001,
                    )
                    .is_err()
            );
            assert_eq!(trainer.model.weights(), &initial_weights);
            assert_eq!(trainer.optimizer.moments(), &initial_moments);
            assert_eq!(trainer.step_count(), 0);
        }
        assert!(
            trainer
                .train_continuous_masked_supervised_batch_with_episode_weights(
                    &demonstrations,
                    &features,
                    &[1.0, -1.0],
                    0.001,
                )
                .is_err()
        );
        assert_eq!(trainer.step_count(), 0);
    }

    #[test]
    fn weighted_continuous_checkpoint_resumes_with_identical_update() {
        let demonstrations = continuous_supervised_demos();
        let features = one_hot_features(&demonstrations, 4);
        let weights = [1.0, 3.0];
        let mut source = Trainer::new(tiny_model(158), train_config(0.001)).unwrap();
        source
            .train_continuous_masked_supervised_batch_with_episode_weights(
                &demonstrations,
                &features,
                &weights,
                0.001,
            )
            .unwrap();

        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "cra-weighted-continuous-supervised-{}-{nonce}.bin",
            std::process::id()
        ));
        source.save_checkpoint(&path).unwrap();
        let mut restored = Trainer::load_checkpoint(&path).unwrap();
        std::fs::remove_file(path).unwrap();

        let expected = source
            .train_continuous_masked_supervised_batch_with_episode_weights(
                &demonstrations,
                &features,
                &weights,
                0.001,
            )
            .unwrap();
        let actual = restored
            .train_continuous_masked_supervised_batch_with_episode_weights(
                &demonstrations,
                &features,
                &weights,
                0.001,
            )
            .unwrap();
        assert_eq!(actual, expected);
        assert_eq!(restored.optimizer.moments(), source.optimizer.moments());
        assert_eq!(restored.model.weights(), source.model.weights());
    }

    #[test]
    fn batch_mean_weighted_continuous_checkpoint_resumes_identically() {
        let demonstrations = continuous_supervised_demos();
        let features = one_hot_features(&demonstrations, 4);
        let weights = [1.0, 3.0];
        let mut source = Trainer::new(tiny_model(162), train_config(0.001)).unwrap();
        source
            .train_continuous_masked_supervised_batch_with_batch_mean_episode_weights(
                &demonstrations,
                &features,
                &weights,
                0.001,
            )
            .unwrap();

        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "cra-batch-mean-weighted-continuous-{}-{nonce}.bin",
            std::process::id()
        ));
        source.save_checkpoint(&path).unwrap();
        let mut restored = Trainer::load_checkpoint(&path).unwrap();
        std::fs::remove_file(path).unwrap();

        let expected = source
            .train_continuous_masked_supervised_batch_with_batch_mean_episode_weights(
                &demonstrations,
                &features,
                &weights,
                0.001,
            )
            .unwrap();
        let actual = restored
            .train_continuous_masked_supervised_batch_with_batch_mean_episode_weights(
                &demonstrations,
                &features,
                &weights,
                0.001,
            )
            .unwrap();
        assert_eq!(actual, expected);
        assert_eq!(restored.optimizer.moments(), source.optimizer.moments());
        assert_eq!(restored.model.weights(), source.model.weights());
    }

    #[test]
    fn continuous_non_one_hot_features_drive_a_finite_parameter_update() {
        let demonstrations = continuous_supervised_demos();
        let one_hot = one_hot_features(&demonstrations, 4);
        let mut mixed_values = one_hot.data().to_vec();
        for row in 0..demonstrations.len() {
            for position in 0..demonstrations[row].token_ids.len() {
                let base = (row * 3 + position) * 4;
                let token_id = demonstrations[row].token_ids[position] as usize;
                let adjacent = (token_id + 1) % 4;
                mixed_values[base + token_id] = 0.65;
                mixed_values[base + adjacent] = 0.35;
            }
        }
        let mixed = Tensor::from_vec(vec![2, 3, 4], mixed_values).unwrap();
        let mut continuous = Trainer::new(tiny_model(152), train_config(0.001)).unwrap();
        let mut discrete = Trainer::new(tiny_model(152), train_config(0.001)).unwrap();

        let report = continuous
            .train_continuous_masked_supervised_batch(&demonstrations, &mixed, 0.001)
            .unwrap();
        discrete
            .train_masked_supervised_batch(&demonstrations, 0.001)
            .unwrap();

        assert_eq!(report.step, 1);
        assert!(report.grad_norm.is_finite() && report.grad_norm > 0.0);
        assert_ne!(continuous.model.weights(), discrete.model.weights());
        assert!(continuous.optimizer.moments().values().any(|moments| {
            moments.m.iter().any(|value| *value != 0.0)
                && moments.v.iter().any(|value| *value != 0.0)
        }));
    }

    #[test]
    fn continuous_supervised_checkpoint_resumes_with_identical_update() {
        let demonstrations = continuous_supervised_demos();
        let features = one_hot_features(&demonstrations, 4);
        let mut source = Trainer::new(tiny_model(153), train_config(0.001)).unwrap();
        source
            .train_continuous_masked_supervised_batch(&demonstrations, &features, 0.001)
            .unwrap();

        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "cra-continuous-supervised-{}-{nonce}.bin",
            std::process::id()
        ));
        source.save_checkpoint(&path).unwrap();
        let mut restored = Trainer::load_checkpoint(&path).unwrap();
        std::fs::remove_file(path).unwrap();

        let expected = source
            .train_continuous_masked_supervised_batch(&demonstrations, &features, 0.001)
            .unwrap();
        let actual = restored
            .train_continuous_masked_supervised_batch(&demonstrations, &features, 0.001)
            .unwrap();
        assert_eq!(actual, expected);
        assert_eq!(restored.optimizer.moments(), source.optimizer.moments());
        assert_eq!(restored.model.weights(), source.model.weights());
    }

    #[test]
    fn continuous_supervised_inputs_reject_memory_and_feedback_replay_modes() {
        let plan = crate::lm::CandidateMemoryPlan::new(
            vec![0, 1],
            vec![1, 2],
            0,
            vec![vec![], vec![]],
            vec![true, false],
            vec![None; 2],
        )
        .unwrap();
        let memory_demo = MaskedSupervisedEpisode {
            token_ids: vec![0, 1],
            targets: vec![MaskedSupervisedTarget {
                token_position: 1,
                allowed_token_ids: vec![0, 1, 2, 3],
                target_token_id: 1,
            }],
            candidate_memory: Some(plan),
            feedback_seen: None,
        };
        let features = Tensor::from_vec(vec![1, 2, 4], vec![0.0; 8]).unwrap();
        let mut trainer = Trainer::new(tiny_model(154), train_config(0.001)).unwrap();
        let initial_weights = trainer.model.weights().clone();
        let initial_moments = trainer.optimizer.moments().clone();
        assert!(
            trainer
                .train_continuous_masked_supervised_batch(&[memory_demo.clone()], &features, 0.001)
                .is_err()
        );
        let mut feedback_demo = memory_demo;
        feedback_demo.candidate_memory = None;
        feedback_demo.feedback_seen = Some(vec![false; 2]);
        assert!(
            trainer
                .train_continuous_masked_supervised_batch(&[feedback_demo], &features, 0.001)
                .is_err()
        );
        assert_eq!(trainer.model.weights(), &initial_weights);
        assert_eq!(trainer.optimizer.moments(), &initial_moments);
        assert_eq!(trainer.step_count(), 0);
    }

    #[test]
    fn masked_supervised_replays_each_declared_memory_mode_and_rejects_mixing() {
        use crate::lm::CandidateMemoryPlan;
        use crate::policy_gradient::policy_fingerprint;

        let plan = CandidateMemoryPlan::new(
            vec![0, 1],
            vec![1, 2],
            0,
            vec![vec![], vec![]],
            vec![true, false],
            vec![None; 2],
        )
        .unwrap();
        let memory_demo = MaskedSupervisedEpisode {
            token_ids: vec![0, 1],
            targets: vec![MaskedSupervisedTarget {
                token_position: 1,
                allowed_token_ids: vec![1, 2],
                target_token_id: 1,
            }],
            candidate_memory: Some(plan),
            feedback_seen: None,
        };
        let mut global_demo = memory_demo.clone();
        global_demo.candidate_memory = None;
        global_demo.feedback_seen = Some(vec![false, false]);
        let mut trainer = Trainer::new(tiny_model(7), train_config(0.001)).unwrap();
        let before = policy_fingerprint(trainer.model());
        assert!(
            trainer
                .train_masked_supervised_batch(&[memory_demo.clone(), global_demo.clone()], 0.001,)
                .is_err()
        );
        assert_eq!(policy_fingerprint(trainer.model()), before);
        assert!(
            trainer
                .train_masked_supervised_batch(&[memory_demo], 0.001)
                .is_ok()
        );
        assert!(
            trainer
                .train_masked_supervised_batch(&[global_demo], 0.001)
                .is_ok()
        );
    }

    fn legacy_accumulated_step(
        trainer: &mut Trainer,
        batches: &[&TokenBatch],
        lr: f64,
    ) -> StepReport {
        let mut sums = BTreeMap::<String, Vec<f64>>::new();
        let mut total = 0usize;
        let mut loss_sum = 0.0;
        for batch in batches {
            let forward = trainer.model.training_forward(batch, false).unwrap();
            let (loss, supervised, gradients) = forward.training_loss_and_backward().unwrap();
            total += supervised;
            let count = supervised as f64;
            loss_sum += loss * count;
            for (name, values) in &gradients {
                let sum = sums
                    .entry(name.clone())
                    .or_insert_with(|| vec![0.0; values.len()]);
                for (destination, value) in sum.iter_mut().zip(values) {
                    *destination += value * count;
                }
            }
        }
        assert_ne!(total, 0);
        let mean_loss = loss_sum / total as f64;
        for values in sums.values_mut() {
            for value in values {
                *value /= total as f64;
            }
        }
        let stats = trainer
            .optimizer
            .step_linked(lr, &sums, trainer.model.weights_mut())
            .unwrap();
        StepReport {
            loss: mean_loss,
            supervised: total,
            grad_norm: stats.grad_norm,
            clipping_scale: stats.clipping_scale,
            step: stats.step as usize,
        }
    }

    #[test]
    fn first_microbatch_gradient_buffers_are_reused_without_bit_changes() {
        let mut gradients = BTreeMap::from([
            ("a".to_owned(), vec![-0.0, 0.25, -3.5]),
            ("b".to_owned(), vec![f64::from_bits(1), 8.0]),
        ]);
        let addresses: BTreeMap<String, usize> = gradients
            .iter()
            .map(|(name, values)| (name.clone(), values.as_ptr() as usize))
            .collect();
        let weight = 3.0;
        let mut expected = gradients.clone();
        for values in expected.values_mut() {
            let mut legacy_sum = vec![0.0; values.len()];
            for (sum, value) in legacy_sum.iter_mut().zip(values.iter()) {
                *sum += value * weight;
            }
            *values = legacy_sum;
        }

        initialize_gradient_sums(&mut gradients, weight);

        for (name, values) in &gradients {
            assert_eq!(
                values
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected[name]
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                "weighted sums for {name} must retain legacy floating-point bits"
            );
            assert_eq!(values.as_ptr() as usize, addresses[name]);
        }
    }

    #[test]
    fn accumulated_training_matches_legacy_gradient_buffers_bit_for_bit() {
        let full = tiny_batch();
        let partial = TokenBatch::from_i64(
            vec![1, 4],
            vec![3, 2, 0, 0],
            Some(Mask::new(vec![1, 4], vec![true, true, false, false]).unwrap()),
        )
        .unwrap();
        for batches in [&[&full][..], &[&full, &partial][..]] {
            let mut actual = Trainer::new(tiny_model(73), train_config(0.01)).unwrap();
            let mut reference = Trainer::new(tiny_model(73), train_config(0.01)).unwrap();
            let expected = legacy_accumulated_step(&mut reference, batches, 0.01);
            let observed = actual
                .train_accumulated(batches.iter().copied(), 0.01)
                .unwrap();
            assert_eq!(observed.loss.to_bits(), expected.loss.to_bits());
            assert_eq!(observed.supervised, expected.supervised);
            assert_eq!(observed.grad_norm.to_bits(), expected.grad_norm.to_bits());
            assert_eq!(
                observed.clipping_scale.to_bits(),
                expected.clipping_scale.to_bits()
            );
            assert_eq!(observed.step, expected.step);
            assert_eq!(actual.optimizer.moments(), reference.optimizer.moments());
            for (name, tensor) in actual.model.weights().iter() {
                assert_eq!(
                    tensor.data(),
                    reference.model.weights().tensor(name).unwrap().data(),
                    "post-update weights for {name}"
                );
            }
        }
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
    fn restore_reuses_decoded_moment_buffers_and_continues_identically() {
        let config = train_config(0.01);
        let mut source = Trainer::new(tiny_model(61), config).unwrap();
        let batch = tiny_batch();
        source.train_step_low_memory(&batch, config.lr).unwrap();
        let moments = source.optimizer.moments().clone();
        let pointers: BTreeMap<String, (usize, usize)> = moments
            .iter()
            .map(|(name, state)| {
                (
                    name.clone(),
                    (state.m.as_ptr() as usize, state.v.as_ptr() as usize),
                )
            })
            .collect();
        let mut restored =
            Trainer::new_restored(source.model.clone(), config, moments, source.step_count())
                .unwrap();
        for (name, state) in restored.optimizer.moments() {
            assert_eq!(
                (state.m.as_ptr() as usize, state.v.as_ptr() as usize),
                pointers[name]
            );
        }
        let expected = source.train_step_low_memory(&batch, config.lr).unwrap();
        let actual = restored.train_step_low_memory(&batch, config.lr).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(restored.optimizer.moments(), source.optimizer.moments());
        assert_eq!(restored.model.weights(), source.model.weights());

        let mut invalid = source.optimizer.moments().clone();
        invalid.values_mut().next().unwrap().v[0] = -1.0;
        assert!(Trainer::new_restored(source.model.clone(), config, invalid, 2).is_err());
        let mut missing = source.optimizer.moments().clone();
        missing.pop_first();
        assert!(Trainer::new_restored(source.model.clone(), config, missing, 2).is_err());
        let mut wrong_length = source.optimizer.moments().clone();
        wrong_length.values_mut().next().unwrap().m.pop();
        assert!(Trainer::new_restored(source.model.clone(), config, wrong_length, 2).is_err());
        let mut nonfinite = source.optimizer.moments().clone();
        nonfinite.values_mut().next().unwrap().m[0] = f64::NAN;
        assert!(Trainer::new_restored(source.model.clone(), config, nonfinite, 2).is_err());
        let mut unknown = source.optimizer.moments().clone();
        let (_, state) = unknown.pop_first().unwrap();
        unknown.insert("unknown.parameter".to_owned(), state);
        assert!(Trainer::new_restored(source.model.clone(), config, unknown, 2).is_err());
    }

    #[test]
    fn linked_device_step_sync_updates_trainer_and_schedule_counts_once() {
        let mut trainer = Trainer::new(tiny_model(47), train_config(0.1)).unwrap();
        let schedule = crate::run_checkpoint::CosineSchedule {
            total_steps: 4,
            warmup_steps: 1,
            min_lr: 0.01,
        };

        assert_eq!(trainer.step_count(), 0);
        let first_rate = schedule.next_rate(0.1, trainer.step_count()).unwrap();
        trainer.optimizer.synchronize_linked_step_count(1).unwrap();
        assert_eq!(trainer.step_count(), 1);
        let second_rate = schedule.next_rate(0.1, trainer.step_count()).unwrap();
        assert_ne!(first_rate.to_bits(), second_rate.to_bits());

        let moments_before = trainer.optimizer.moments().clone();
        assert!(trainer.optimizer.synchronize_linked_step_count(1).is_err());
        assert!(trainer.optimizer.synchronize_linked_step_count(3).is_err());
        assert_eq!(trainer.step_count(), 1);
        assert_eq!(trainer.optimizer.moments(), &moments_before);

        trainer.optimizer.synchronize_linked_step_count(2).unwrap();
        assert_eq!(trainer.step_count(), 2);
        let third_rate = schedule.next_rate(0.1, trainer.step_count()).unwrap();
        assert_ne!(second_rate.to_bits(), third_rate.to_bits());

        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "cra-linked-step-{}-{nonce}.bin",
            std::process::id()
        ));
        trainer.save_checkpoint(&path).unwrap();
        let restored = Trainer::load_checkpoint(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        assert_eq!(restored.step_count(), 2);
        assert_eq!(
            schedule
                .next_rate(0.1, restored.step_count())
                .unwrap()
                .to_bits(),
            third_rate.to_bits()
        );
    }

    #[test]
    fn linked_adamw_matches_standalone_fp64_bits_across_steps() {
        let mut config = train_config(0.01);
        config.weight_decay = 0.1;
        let model = tiny_model(53);
        let parameters = model
            .weights()
            .iter()
            .map(|(name, tensor)| {
                (
                    name.clone(),
                    Parameter {
                        shape: tensor.shape().to_vec(),
                        values: tensor.data().to_vec(),
                        decay: tensor.shape().len() == 2,
                    },
                )
            })
            .collect();
        let mut trainer = Trainer::new(model, config).unwrap();
        let mut standalone =
            AdamW::new(super::validate_train_config(config).unwrap(), parameters).unwrap();
        let batch = tiny_batch();

        for expected_step in 1..=3 {
            let forward = trainer.model.training_forward(&batch, false).unwrap();
            let (_, _, gradients) = forward.training_loss_and_backward().unwrap();
            let expected = standalone.step(config.lr, &gradients).unwrap();
            let actual = trainer
                .optimizer
                .step_linked(config.lr, &gradients, trainer.model.weights_mut())
                .unwrap();

            assert_eq!(actual.step, expected.step);
            assert_eq!(actual.grad_norm.to_bits(), expected.grad_norm.to_bits());
            assert_eq!(
                actual.clipping_scale.to_bits(),
                expected.clipping_scale.to_bits()
            );
            assert_eq!(trainer.optimizer.moments(), standalone.moments());
            assert_eq!(trainer.step_count(), expected_step);
            for (name, tensor) in trainer.model.weights().iter() {
                let actual_bits: Vec<u64> =
                    tensor.data().iter().map(|value| value.to_bits()).collect();
                let expected_bits: Vec<u64> = standalone.values()[name]
                    .iter()
                    .map(|value| value.to_bits())
                    .collect();
                assert_eq!(actual_bits, expected_bits, "FP64 values for {name}");
            }
        }
    }

    #[test]
    fn failed_linked_update_preserves_shared_model_storage_and_optimizer_state() {
        let model = tiny_model(59);
        let untouched_clone = model.clone();
        let mut trainer = Trainer::new(model, train_config(0.01)).unwrap();
        let before: BTreeMap<String, Vec<u64>> = trainer
            .model
            .weights()
            .iter()
            .map(|(name, tensor)| {
                (
                    name.clone(),
                    tensor.data().iter().map(|value| value.to_bits()).collect(),
                )
            })
            .collect();
        let moments_before = trainer.optimizer.moments().clone();
        let mut gradients: BTreeMap<String, Vec<f64>> = trainer
            .model
            .weights()
            .iter()
            .map(|(name, tensor)| (name.clone(), vec![0.0; tensor.data().len()]))
            .collect();
        gradients.values_mut().next().unwrap()[0] = f64::NAN;

        assert!(
            trainer
                .optimizer
                .step_linked(0.01, &gradients, trainer.model.weights_mut())
                .is_err()
        );
        assert_eq!(trainer.optimizer.step_count(), 0);
        assert_eq!(trainer.optimizer.moments(), &moments_before);
        for (name, tensor) in trainer.model.weights().iter() {
            let bits: Vec<u64> = tensor.data().iter().map(|value| value.to_bits()).collect();
            assert_eq!(bits, before[name], "failed step changed {name}");
            assert!(
                Arc::ptr_eq(
                    &trainer.model.weights().shared_tensor(name).unwrap(),
                    &untouched_clone.weights().shared_tensor(name).unwrap()
                ),
                "failed preflight must not detach {name}"
            );
        }
    }

    #[test]
    #[cfg(all(feature = "cuda", unix))]
    fn poisoned_device_sync_rejects_checkpoint_and_stops_before_forward() {
        let mut trainer = Trainer::new(tiny_model(61), train_config(0.01)).unwrap();
        trainer.device_parameters_synced = false;
        let batch = tiny_batch();
        let error = trainer
            .train_accumulated_with(
                std::iter::once(Ok::<&TokenBatch, Error>(&batch)),
                0.01,
                true,
                |_, _| panic!("poisoned device state must fail before forward"),
            )
            .unwrap_err();
        assert!(matches!(error, Error::Value(message) if message.contains("not synchronized")));
        assert!(trainer.ensure_checkpointable().is_err());
        assert_eq!(trainer.step_count(), 0);
    }

    #[test]
    fn optimizer_copy_on_write_detaches_once_and_then_updates_in_place() {
        let model = tiny_model(29);
        let untouched_clone = model.clone();
        let original: BTreeMap<String, Vec<u64>> = untouched_clone
            .weights()
            .iter()
            .map(|(name, tensor)| {
                (
                    name.clone(),
                    tensor.data().iter().map(|value| value.to_bits()).collect(),
                )
            })
            .collect();
        let mut trainer = Trainer::new(model, train_config(0.01)).unwrap();
        let names: Vec<String> = original.keys().cloned().collect();

        for name in &names {
            assert!(Arc::ptr_eq(
                &trainer.model().weights().shared_tensor(name).unwrap(),
                &untouched_clone.weights().shared_tensor(name).unwrap(),
            ));
        }

        trainer.train_step(&tiny_batch(), 0.01).unwrap();
        let mut any_parameter_changed = false;
        for name in &names {
            let before = &original[name];
            let after = trainer
                .model()
                .weights()
                .tensor(name)
                .unwrap()
                .data()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>();
            assert_eq!(
                untouched_clone.weights().tensor(name).unwrap().data(),
                before
                    .iter()
                    .map(|bits| f64::from_bits(*bits))
                    .collect::<Vec<_>>(),
                "optimizer update mutated the source clone's {name}"
            );
            any_parameter_changed |= after != *before;
            assert!(!Arc::ptr_eq(
                &trainer.model().weights().shared_tensor(name).unwrap(),
                &untouched_clone.weights().shared_tensor(name).unwrap(),
            ));
        }
        assert!(
            any_parameter_changed,
            "the optimizer step must update weights"
        );

        let addresses_after_first: BTreeMap<String, usize> = names
            .iter()
            .map(|name| {
                let tensor = trainer.model().weights().shared_tensor(name).unwrap();
                (name.clone(), Arc::as_ptr(&tensor) as usize)
            })
            .collect();
        trainer.train_step(&tiny_batch(), 0.01).unwrap();
        for name in &names {
            let tensor = trainer.model().weights().shared_tensor(name).unwrap();
            assert_eq!(
                Arc::as_ptr(&tensor) as usize,
                addresses_after_first[name],
                "unique training storage for {name} should not detach again"
            );
        }
    }

    #[test]
    #[cfg(all(feature = "cuda", unix))]
    fn cpu_checkpoint_moment_snapshot_borrows_host_state() {
        let mut trainer = Trainer::new(tiny_model(17), train_config(0.01)).unwrap();
        trainer.train_step(&tiny_batch(), 0.01).unwrap();
        let snapshot = trainer.checkpoint_moments().unwrap();
        let name = trainer.optimizer.moments().keys().next().unwrap().clone();
        assert!(matches!(
            &snapshot,
            CheckpointMoments::Host(moments)
                if std::ptr::eq(*moments, trainer.optimizer.moments())
        ));
        assert_eq!(
            snapshot.component_len(&name, false).unwrap(),
            trainer.optimizer.moments()[&name].m.len()
        );
        let mut streamed = Vec::new();
        snapshot
            .for_each_component_chunk(&name, false, 1, |chunk| {
                streamed.extend_from_slice(chunk);
                Ok(())
            })
            .unwrap();
        assert_eq!(streamed, trainer.optimizer.moments()[&name].m);
    }

    #[test]
    #[cfg(all(feature = "cuda", unix))]
    fn cuda_migration_rejects_bad_shapes_and_moments_before_device_load() {
        use std::cell::Cell;

        let mut trainer = Trainer::new(tiny_model(23), train_config(0.01)).unwrap();
        let parameters = trainer
            .parameter_layout
            .pack_weights(trainer.model.weights())
            .unwrap();
        let mut first =
            pack_moment_component(&trainer.parameter_layout, trainer.optimizer.moments(), true)
                .unwrap();
        let mut second = pack_moment_component(
            &trainer.parameter_layout,
            trainer.optimizer.moments(),
            false,
        )
        .unwrap();

        let before_moments = moment_bits(&trainer.optimizer);
        let before_weights = weight_bits(trainer.model.weights());
        let called = Cell::new(false);
        let mut short_parameters = parameters.clone();
        short_parameters.pop();
        let result: crate::error::Result<()> = load_and_publish_cuda_adamw_migration(
            &trainer.parameter_layout,
            &mut trainer.optimizer,
            trainer.model.weights_mut(),
            &short_parameters,
            &first,
            &second,
            || {
                called.set(true);
                Ok(())
            },
        );
        assert!(result.is_err());
        assert!(
            !called.get(),
            "shape errors must be caught before device load"
        );
        assert_eq!(moment_bits(&trainer.optimizer), before_moments);
        assert_eq!(weight_bits(trainer.model.weights()), before_weights);

        called.set(false);
        first[0] = f32::NAN;
        let result: crate::error::Result<()> = load_and_publish_cuda_adamw_migration(
            &trainer.parameter_layout,
            &mut trainer.optimizer,
            trainer.model.weights_mut(),
            &parameters,
            &first,
            &second,
            || {
                called.set(true);
                Ok(())
            },
        );
        assert!(result.is_err());
        assert!(
            !called.get(),
            "NaN moments must be caught before device load"
        );
        assert_eq!(moment_bits(&trainer.optimizer), before_moments);
        assert_eq!(weight_bits(trainer.model.weights()), before_weights);

        first[0] = 0.0;
        second[0] = -0.1;
        let result: crate::error::Result<()> = load_and_publish_cuda_adamw_migration(
            &trainer.parameter_layout,
            &mut trainer.optimizer,
            trainer.model.weights_mut(),
            &parameters,
            &first,
            &second,
            || {
                called.set(true);
                Ok(())
            },
        );
        assert!(result.is_err());
        assert!(
            !called.get(),
            "negative variance must be caught before device load"
        );
        assert_eq!(moment_bits(&trainer.optimizer), before_moments);
        assert_eq!(weight_bits(trainer.model.weights()), before_weights);
    }

    #[test]
    #[cfg(all(feature = "cuda", unix))]
    fn cuda_migration_upload_failure_keeps_host_state_and_cow_handles_unchanged() {
        use std::cell::Cell;

        let mut trainer = Trainer::new(tiny_model(29), train_config(0.01)).unwrap();
        let parameters = trainer
            .parameter_layout
            .pack_weights(trainer.model.weights())
            .unwrap();
        let first =
            pack_moment_component(&trainer.parameter_layout, trainer.optimizer.moments(), true)
                .unwrap();
        let second = pack_moment_component(
            &trainer.parameter_layout,
            trainer.optimizer.moments(),
            false,
        )
        .unwrap();
        let snapshot = trainer.model.weights().clone();
        let before_moments = moment_bits(&trainer.optimizer);
        let before_weights = weight_bits(trainer.model.weights());
        let name = trainer.parameter_layout.entries()[0].name.clone();
        let before_handle = snapshot.shared_tensor(&name).unwrap();
        let called = Cell::new(false);

        let result: crate::error::Result<()> = load_and_publish_cuda_adamw_migration(
            &trainer.parameter_layout,
            &mut trainer.optimizer,
            trainer.model.weights_mut(),
            &parameters,
            &first,
            &second,
            || {
                called.set(true);
                Err(crate::error::Error::Value(
                    "synthetic upload failure".into(),
                ))
            },
        );

        assert!(called.get());
        assert!(result.is_err());
        assert_eq!(moment_bits(&trainer.optimizer), before_moments);
        assert_eq!(weight_bits(trainer.model.weights()), before_weights);
        assert!(Arc::ptr_eq(
            &before_handle,
            &trainer.model.weights().shared_tensor(&name).unwrap(),
        ));
    }

    #[test]
    #[cfg(all(feature = "cuda", unix))]
    fn cuda_migration_widens_fp32_in_place_and_preserves_cow_snapshot() {
        let mut trainer = Trainer::new(tiny_model(31), train_config(0.01)).unwrap();
        let name = trainer.parameter_layout.entries()[0].name.clone();
        trainer
            .model
            .weights_mut()
            .tensor_mut(&name)
            .unwrap()
            .data_mut()[0] = 0.123_456_789_123;

        let mut moments = trainer.optimizer.moments().clone();
        let f32_subnormal = f32::from_bits(1);
        moments.get_mut(&name).unwrap().m[0] = f64::from(f32_subnormal);
        moments.get_mut(&name).unwrap().m[1] = -0.0;
        moments.get_mut(&name).unwrap().v[0] = f64::from(f32::from_bits(0x3f00_0001));
        moments.get_mut(&name).unwrap().v[1] = -0.0;
        trainer.optimizer.restore_state(moments, 17).unwrap();

        let snapshot = trainer.model.weights().clone();
        let old_snapshot_bits = weight_bits(&snapshot);
        let parameters = trainer
            .parameter_layout
            .pack_weights(trainer.model.weights())
            .unwrap();
        let first =
            pack_moment_component(&trainer.parameter_layout, trainer.optimizer.moments(), true)
                .unwrap();
        let second = pack_moment_component(
            &trainer.parameter_layout,
            trainer.optimizer.moments(),
            false,
        )
        .unwrap();
        let expected_m = first[..2]
            .iter()
            .map(|value| f64::from(*value).to_bits())
            .collect::<Vec<_>>();
        let expected_v = second[..2]
            .iter()
            .map(|value| f64::from(*value).to_bits())
            .collect::<Vec<_>>();
        let expected_parameter_bits = parameters
            .iter()
            .map(|value| f64::from(*value).to_bits())
            .collect::<Vec<_>>();
        let step_before = trainer.optimizer.step_count();
        let result = load_and_publish_cuda_adamw_migration(
            &trainer.parameter_layout,
            &mut trainer.optimizer,
            trainer.model.weights_mut(),
            &parameters,
            &first,
            &second,
            || Ok("device-state"),
        )
        .unwrap();

        assert_eq!(result, "device-state");
        assert_eq!(trainer.optimizer.step_count(), step_before);
        assert_eq!(moment_bits(&trainer.optimizer)[&name].0[..2], expected_m);
        assert_eq!(moment_bits(&trainer.optimizer)[&name].1[..2], expected_v);
        assert_eq!(
            trainer.optimizer.moments()[&name].m[0].to_bits(),
            f64::from(f32::from_bits(1)).to_bits(),
            "FP32 subnormals must widen to the exact f64 representation"
        );
        assert!(trainer.optimizer.moments()[&name].m[1].is_sign_negative());
        assert!(trainer.optimizer.moments()[&name].v[1].is_sign_negative());
        assert_eq!(
            weight_bits(trainer.model.weights()),
            weight_bits_from_flat(&trainer.parameter_layout, &expected_parameter_bits,)
        );
        assert_eq!(weight_bits(&snapshot), old_snapshot_bits);
        assert!(
            !Arc::ptr_eq(
                &snapshot.shared_tensor(&name).unwrap(),
                &trainer.model.weights().shared_tensor(&name).unwrap(),
            ),
            "publishing into shared weights must take the normal COW path"
        );
    }

    #[cfg(all(feature = "cuda", unix))]
    #[test]
    fn moment_pack_rejects_tiny_negative_second_moments_before_narrowing() {
        let trainer = Trainer::new(tiny_model(73), train_config(0.01)).unwrap();
        let mut moments = trainer.optimizer.moments().clone();
        moments.values_mut().next().unwrap().v[0] = -f64::MIN_POSITIVE;
        assert!(super::pack_moment_component(&trainer.parameter_layout, &moments, false).is_err());
        moments.values_mut().next().unwrap().v[0] = -0.0;
        let packed =
            super::pack_moment_component(&trainer.parameter_layout, &moments, false).unwrap();
        assert!(packed[0].is_sign_negative());
    }

    #[cfg(all(feature = "cuda", unix))]
    fn moment_bits(optimizer: &AdamW) -> BTreeMap<String, (Vec<u64>, Vec<u64>)> {
        optimizer
            .moments()
            .iter()
            .map(|(name, state)| {
                (
                    name.clone(),
                    (
                        state.m.iter().map(|value| value.to_bits()).collect(),
                        state.v.iter().map(|value| value.to_bits()).collect(),
                    ),
                )
            })
            .collect()
    }

    #[cfg(all(feature = "cuda", unix))]
    fn weight_bits(weights: &crate::weights::Weights) -> BTreeMap<String, Vec<u64>> {
        weights
            .iter()
            .map(|(name, tensor)| {
                (
                    name.clone(),
                    tensor.data().iter().map(|value| value.to_bits()).collect(),
                )
            })
            .collect()
    }

    #[cfg(all(feature = "cuda", unix))]
    fn weight_bits_from_flat(
        layout: &crate::optim::ParameterLayout,
        packed_bits: &[u64],
    ) -> BTreeMap<String, Vec<u64>> {
        layout
            .entries()
            .iter()
            .map(|entry| {
                (
                    entry.name.clone(),
                    packed_bits[entry.offset..entry.offset + entry.len].to_vec(),
                )
            })
            .collect()
    }

    #[test]
    fn trainer_optimizer_uses_model_parameter_storage_without_a_second_value_map() {
        let config = tiny_config();
        let weights = init_lm(&config, 3);
        let model = GeneralCraLm::new(config, weights.clone()).expect("valid model");
        let trainer_config = TrainConfig {
            weight_decay: 0.5,
            ..train_config(0.05)
        };
        let mut trainer = Trainer::new(model, trainer_config).expect("valid trainer");

        assert_eq!(trainer.config().lr, 0.05);
        assert!(!trainer.optimizer.owns_values());
        for (name, tensor) in trainer.model().weights().iter() {
            assert!(trainer.optimizer.moments().contains_key(name));
            assert_eq!(trainer.optimizer.value_lengths()[name], tensor.data().len());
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
            .step_linked(0.05, &gradients, trainer.model.weights_mut())
            .expect("decay-only step");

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
    fn train_step_reports_the_forward_loss_and_updates_model_weights() {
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

// Byte-identical in-memory checkpoint, shared by the resource audit and resume.
impl Trainer {
    pub fn write_buffer(&self, bytes: &mut Vec<u8>) -> crate::Result<()> {
        crate::checkpoint::write_to(self, bytes)?;
        Ok(())
    }
}

impl Trainer {
    pub fn read_buffer(bytes:&[u8])->crate::Result<Self>{
        crate::checkpoint::decode_reader(&mut std::io::Cursor::new(bytes),bytes.len() as u64)
    }
}

pub mod ports;
pub mod roles;
