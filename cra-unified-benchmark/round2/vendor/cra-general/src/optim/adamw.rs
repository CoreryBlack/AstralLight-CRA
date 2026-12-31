//! AdamW with global gradient clipping, decoupled weight decay, and an atomic
//! two-pass parameter update.
//!
//! The update matches `torch.optim.AdamW` (`fused=False`, `foreach=False`) for
//! the externally clipped gradients produced by the reference training script:
//!
//! 1. `norm = hypot` of every gradient element, accumulated in parameter-name
//!    (`BTreeMap`) order. A zero norm selects a unit clipping scale, otherwise
//!    `scale = min(1, max_grad_norm / norm)`.
//! 2. `m = beta1 * m + (1 - beta1) * (g * scale)` and
//!    `v = beta2 * v + (1 - beta2) * (g * scale)^2`.
//! 3. Bias corrections are computed as `-expm1(step * ln(beta))`, which stays
//!    accurate when `1 - beta` is tiny (a direct `1 - beta^step` cancels).
//! 4. `p_new = (1 - lr * wd) * p_old - lr * (m / bc1) / (sqrt(v / bc2) + eps)`,
//!    with the decoupled decay applied to the old parameter before the adaptive
//!    term is subtracted.
//!
//! # Atomicity
//!
//! A non-finite gradient, an invalid `lr`, a missing/shape-mismatched
//! gradient, or a non-finite prospective moment/parameter value aborts before
//! any state is changed. The update arithmetic is first checked without
//! allocating parameter-sized staging buffers, then replayed in place after
//! every element passes. Thus a failed step leaves the optimizer exactly as it
//! was (bit-for-bit), while peak temporary memory stays constant in parameter
//! count.
//!
//! # Scope
//!
//! `f64` only, no serde, no external dependencies. Parameter values and
//! gradients are flat row-major buffers; the explicit shape is validated
//! against the buffer length and otherwise carried only for the caller.

use std::collections::BTreeMap;
mod rows;

#[cfg(all(feature = "cuda", unix))]
use super::layout::ParameterLayout;
use crate::error::{Error, Result};
use crate::tensor::numel;
use crate::weights::Weights;

/// Hyperparameters for [`AdamW`].
///
/// All fields are public so callers can build a configuration literally; every
/// entry point that consumes a configuration revalidates it, so an invalid
/// literal cannot reach the update arithmetic.
#[derive(Debug, Clone, Copy, PartialEq)]
#[derive(serde::Serialize,serde::Deserialize)]
pub struct AdamWConfig {
    /// First-moment exponential decay rate, required to be in `[0, 1)`.
    pub beta1: f64,
    /// Second-moment exponential decay rate, required to be in `[0, 1)`.
    pub beta2: f64,
    /// Denominator offset added after the bias-corrected square root,
    /// required to be finite and strictly positive.
    pub epsilon: f64,
    /// Decoupled weight decay coefficient, required to be finite and
    /// non-negative.
    pub weight_decay: f64,
    /// Global gradient-norm limit, required to be finite and strictly
    /// positive.
    pub max_grad_norm: f64,
}

impl AdamWConfig {
    /// Build and validate a configuration.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] when a field is outside its documented range.
    pub fn new(
        beta1: f64,
        beta2: f64,
        epsilon: f64,
        weight_decay: f64,
        max_grad_norm: f64,
    ) -> Result<Self> {
        let config = Self {
            beta1,
            beta2,
            epsilon,
            weight_decay,
            max_grad_norm,
        };
        config.validate()?;
        Ok(config)
    }

    /// Revalidate the fields of an existing configuration.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] for the first invalid field in declaration
    /// order.
    pub fn validate(&self) -> Result<()> {
        // `contains` also rejects `NaN`; the explicit finite check documents
        // that infinities are not accepted either.
        if !self.beta1.is_finite() || !(0.0..1.0).contains(&self.beta1) {
            return Err(Error::Config(
                "beta1 must be a finite number in [0, 1)".to_owned(),
            ));
        }
        if !self.beta2.is_finite() || !(0.0..1.0).contains(&self.beta2) {
            return Err(Error::Config(
                "beta2 must be a finite number in [0, 1)".to_owned(),
            ));
        }
        if !self.epsilon.is_finite() || self.epsilon <= 0.0 {
            return Err(Error::Config(
                "epsilon must be a finite positive number".to_owned(),
            ));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(Error::Config(
                "weight_decay must be a finite non-negative number".to_owned(),
            ));
        }
        if !self.max_grad_norm.is_finite() || self.max_grad_norm <= 0.0 {
            return Err(Error::Config(
                "max_grad_norm must be a finite positive number".to_owned(),
            ));
        }
        Ok(())
    }
}

/// A named parameter: row-major values plus the shape used to validate them and
/// the per-tensor decoupled-decay flag.
///
/// `decay` mirrors the reference optimizer, which puts tensors into separate
/// parameter groups so that biases and embeddings can opt out of weight decay.
#[derive(Debug, Clone, PartialEq)]
pub struct Parameter {
    /// Row-major shape whose checked element count must equal `values.len()`.
    pub shape: Vec<usize>,
    /// Flat row-major parameter values.
    pub values: Vec<f64>,
    /// Whether decoupled weight decay applies to this tensor.
    pub decay: bool,
}

impl Parameter {
    /// Build a parameter after checking `shape` against `values`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Overflow`] when the shape's element count overflows
    /// `usize`, and [`Error::Shape`] when the length does not match.
    pub fn new(shape: Vec<usize>, values: Vec<f64>, decay: bool) -> Result<Self> {
        let expected = numel(&shape)?;
        if values.len() != expected {
            return Err(Error::Shape(format!(
                "parameter has {} values for shape {shape:?} (expected {expected})",
                values.len()
            )));
        }
        Ok(Self {
            shape,
            values,
            decay,
        })
    }
}

/// Per-parameter AdamW moments, aligned element-wise with the parameter values.
#[derive(Debug, Clone, PartialEq)]
#[derive(serde::Serialize,serde::Deserialize)]
pub struct Moments {
    /// First moment (exponential moving average of the clipped gradient).
    pub m: Vec<f64>,
    /// Second moment (exponential moving average of the squared clipped
    /// gradient).
    pub v: Vec<f64>,
}

/// Result of one [`AdamW::step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepStats {
    /// One-based global step counter after the update.
    pub step: u64,
    /// Global `hypot` norm of the gradients supplied to this step.
    pub grad_norm: f64,
    /// Clipping scale actually applied to every gradient element
    /// (`1.0` when the norm is zero or already within the limit).
    pub clipping_scale: f64,
}

/// AdamW optimizer over a fixed set of named parameters.
///
/// The parameter set is fixed at construction; a step requires gradients for
/// exactly those names.
#[derive(Debug, Clone)]
#[derive(serde::Serialize,serde::Deserialize)]
pub struct AdamW {
    config: AdamWConfig,
    decay: BTreeMap<String, bool>,
    // Standalone public AdamW instances own their values. Trainer-linked
    // instances keep only metadata here and update the model's Weights directly.
    values: Option<BTreeMap<String, Vec<f64>>>,
    value_lengths: BTreeMap<String, usize>,
    moments: BTreeMap<String, Moments>,
    step_count: u64,
}

trait ParameterStore {
    fn len(&self) -> usize;
    fn names(&self) -> Box<dyn Iterator<Item = &str> + '_>;
    fn get(&self, name: &str) -> Option<&[f64]>;
    fn get_mut(&mut self, name: &str) -> Option<&mut [f64]>;
}

impl ParameterStore for BTreeMap<String, Vec<f64>> {
    fn len(&self) -> usize {
        BTreeMap::len(self)
    }

    fn names(&self) -> Box<dyn Iterator<Item = &str> + '_> {
        Box::new(self.keys().map(String::as_str))
    }

    fn get(&self, name: &str) -> Option<&[f64]> {
        BTreeMap::get(self, name).map(Vec::as_slice)
    }

    fn get_mut(&mut self, name: &str) -> Option<&mut [f64]> {
        BTreeMap::get_mut(self, name).map(Vec::as_mut_slice)
    }
}

impl ParameterStore for Weights {
    fn len(&self) -> usize {
        Weights::len(self)
    }

    fn names(&self) -> Box<dyn Iterator<Item = &str> + '_> {
        Box::new(Weights::names(self).map(String::as_str))
    }

    fn get(&self, name: &str) -> Option<&[f64]> {
        Weights::tensor(self, name).map(|tensor| tensor.data())
    }

    fn get_mut(&mut self, name: &str) -> Option<&mut [f64]> {
        Weights::tensor_mut(self, name).map(|tensor| tensor.data_mut())
    }
}

impl AdamW {
    /// Build an optimizer from a validated configuration and parameter set.
    ///
    /// # Errors
    ///
    /// * [`Error::Config`] when the configuration is invalid.
    /// * [`Error::Overflow`] when a parameter shape's element count overflows
    ///   `usize`.
    /// * [`Error::Shape`] when a parameter's shape does not match its values.
    /// * [`Error::NonFiniteParam`] when a parameter value is `NaN` or infinite;
    ///   the reported name is the parameter name as supplied by the caller.
    pub fn new(config: AdamWConfig, parameters: BTreeMap<String, Parameter>) -> Result<Self> {
        config.validate()?;
        let mut decay = BTreeMap::new();
        let mut values = BTreeMap::new();
        let mut value_lengths = BTreeMap::new();
        let mut moments = BTreeMap::new();
        for (name, parameter) in parameters {
            // Revalidate because `Parameter` fields are public and a literal
            // can bypass `Parameter::new`.
            let expected = numel(&parameter.shape)?;
            if parameter.values.len() != expected {
                return Err(Error::Shape(format!(
                    "parameter {name} has {} values for shape {:?} (expected {expected})",
                    parameter.values.len(),
                    parameter.shape
                )));
            }
            if !all_finite(&parameter.values) {
                return Err(Error::NonFiniteParam(name));
            }
            let length = parameter.values.len();
            decay.insert(name.clone(), parameter.decay);
            value_lengths.insert(name.clone(), length);
            values.insert(name.clone(), parameter.values);
            moments.insert(
                name,
                Moments {
                    m: vec![0.0; length],
                    v: vec![0.0; length],
                },
            );
        }
        Ok(Self {
            config,
            decay,
            values: Some(values),
            value_lengths,
            moments,
            step_count: 0,
        })
    }

    /// Build the Trainer's optimizer metadata and moments while leaving model
    /// values in their existing tensors. This path is crate-private so public
    /// AdamW instances always retain the historical `values()` contract.
    pub(crate) fn new_linked(config: AdamWConfig, weights: &Weights) -> Result<Self> {
        Self::new_linked_inner(config, weights, true)
    }

    /// Restore directly into the linked optimizer without first allocating
    /// another two parameter-sized zero-filled moment maps.
    pub(crate) fn new_linked_with_state(
        config: AdamWConfig,
        weights: &Weights,
        moments: BTreeMap<String, Moments>,
        step_count: u64,
    ) -> Result<Self> {
        let mut optimizer = Self::new_linked_inner(config, weights, false)?;
        optimizer.restore_state(moments, step_count)?;
        Ok(optimizer)
    }

    fn new_linked_inner(
        config: AdamWConfig,
        weights: &Weights,
        initialize_moments: bool,
    ) -> Result<Self> {
        config.validate()?;
        let mut decay = BTreeMap::new();
        let mut value_lengths = BTreeMap::new();
        let mut moments = BTreeMap::new();
        for (name, tensor) in weights.iter() {
            let expected = numel(tensor.shape())?;
            if tensor.data().len() != expected {
                return Err(Error::Shape(format!(
                    "parameter {name} has {} values for shape {:?} (expected {expected})",
                    tensor.data().len(),
                    tensor.shape()
                )));
            }
            if !all_finite(tensor.data()) {
                return Err(Error::NonFiniteParam(name.clone()));
            }
            let length = tensor.data().len();
            decay.insert(name.clone(), tensor.shape().len() == 2);
            value_lengths.insert(name.clone(), length);
            if initialize_moments {
                moments.insert(
                    name.clone(),
                    Moments {
                        m: vec![0.0; length],
                        v: vec![0.0; length],
                    },
                );
            }
        }
        if value_lengths.is_empty() {
            return Err(Error::Shape(
                "optimizer requires at least one parameter".into(),
            ));
        }
        Ok(Self {
            config,
            decay,
            values: None,
            value_lengths,
            moments,
            step_count: 0,
        })
    }

    /// Current parameter values, keyed by parameter name (`BTreeMap` order).
    pub fn values(&self) -> &BTreeMap<String, Vec<f64>> {
        self.values
            .as_ref()
            .expect("Trainer-linked AdamW values are stored in the model")
    }

    /// Current AdamW moments, keyed by parameter name (`BTreeMap` order).
    pub fn moments(&self) -> &BTreeMap<String, Moments> {
        &self.moments
    }

    /// Number of successfully published steps.
    pub fn step_count(&self) -> u64 {
        self.step_count
    }

    /// Synchronize a committed device step into this model-linked optimizer.
    ///
    /// Device AdamW owns the authoritative update arithmetic and moments, but
    /// Trainer reads this count for schedules and checkpoint metadata. Accept
    /// only the next one-based step so a stale or skipped device result cannot
    /// silently corrupt either consumer.
    #[cfg(any(all(feature = "cuda", unix), test))]
    pub(crate) fn synchronize_linked_step_count(&mut self, device_step: u64) -> Result<()> {
        if self.values.is_some() {
            return Err(Error::Config(
                "device step synchronization requires model-backed values".into(),
            ));
        }
        let expected = self
            .step_count
            .checked_add(1)
            .ok_or_else(|| Error::Overflow("adamw step counter overflows u64".to_owned()))?;
        if device_step != expected {
            return Err(Error::Value(format!(
                "device AdamW reported step {device_step}, expected {expected}"
            )));
        }
        self.step_count = device_step;
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn owns_values(&self) -> bool {
        self.values.is_some()
    }

    #[cfg(test)]
    pub(crate) fn value_lengths(&self) -> &BTreeMap<String, usize> {
        &self.value_lengths
    }

    /// Restore moment tensors and the step counter from a checkpoint.
    ///
    /// The parameter values are restored through the model, not through this
    /// method; this method only replaces the optimizer state that is not part
    /// of the model. Names and element counts must exactly match the parameter
    /// set fixed at construction, and every moment must be finite with a
    /// non-negative second moment.
    pub fn restore_state(
        &mut self,
        moments: BTreeMap<String, Moments>,
        step_count: u64,
    ) -> Result<()> {
        if moments.len() != self.value_lengths.len() {
            return Err(Error::Shape(format!(
                "optimizer checkpoint has {} moments but the optimizer holds {}",
                moments.len(),
                self.value_lengths.len()
            )));
        }
        for (name, state) in &moments {
            let &length = self
                .value_lengths
                .get(name)
                .ok_or_else(|| Error::Shape(format!("unknown optimizer parameter {name}")))?;
            if state.m.len() != length || state.v.len() != length {
                return Err(Error::Shape(format!(
                    "optimizer checkpoint moments for {name} have lengths ({}, {}), expected ({}, {})",
                    state.m.len(),
                    state.v.len(),
                    length,
                    length
                )));
            }
            if !all_finite(&state.m)
                || !all_finite(&state.v)
                || state.v.iter().any(|value| *value < 0.0)
            {
                return Err(Error::NonFiniteParam(name.clone()));
            }
        }
        for name in self.value_lengths.keys() {
            if !moments.contains_key(name) {
                return Err(Error::Shape(format!(
                    "optimizer checkpoint is missing moments for {name}"
                )));
            }
        }
        self.moments = moments;
        self.step_count = step_count;
        Ok(())
    }

    /// Validate device-FP32 moment buffers against this linked optimizer and
    /// the stable parameter layout without allocating widened host maps.
    #[cfg(all(feature = "cuda", unix))]
    pub(crate) fn validate_packed_moment_components(
        &self,
        layout: &ParameterLayout,
        first: &[f32],
        second: &[f32],
    ) -> Result<()> {
        if first.len() != layout.total_len() || second.len() != layout.total_len() {
            return Err(Error::Shape(format!(
                "packed moment vectors have lengths ({}, {}), expected {}",
                first.len(),
                second.len(),
                layout.total_len()
            )));
        }
        if self.value_lengths.len() != layout.entries().len()
            || self.moments.len() != layout.entries().len()
        {
            return Err(Error::Shape(
                "linked optimizer parameter set does not match device layout".to_owned(),
            ));
        }

        for entry in layout.entries() {
            let expected = self.value_lengths.get(&entry.name).ok_or_else(|| {
                Error::Shape(format!(
                    "linked optimizer is missing parameter {}",
                    entry.name
                ))
            })?;
            let state = self.moments.get(&entry.name).ok_or_else(|| {
                Error::Shape(format!(
                    "linked optimizer is missing moments for {}",
                    entry.name
                ))
            })?;
            if *expected != entry.len || state.m.len() != entry.len || state.v.len() != entry.len {
                return Err(Error::Shape(format!(
                    "linked optimizer extents for {} do not match device layout",
                    entry.name
                )));
            }
            let range = entry.offset..entry.offset + entry.len;
            let moment1 = &first[range.clone()];
            let moment2 = &second[range];
            if !moment1.iter().all(|value| value.is_finite())
                || !moment2
                    .iter()
                    .all(|value| value.is_finite() && *value >= 0.0)
            {
                return Err(Error::Value(format!(
                    "device moments for {} contain invalid values",
                    entry.name
                )));
            }
        }
        if let Some(name) = self.value_lengths.keys().find(|name| {
            layout
                .entries()
                .binary_search_by(|entry| entry.name.cmp(name))
                .is_err()
        }) {
            return Err(Error::Shape(format!(
                "linked optimizer contains unexpected parameter {name}"
            )));
        }
        if let Some(name) = self.moments.keys().find(|name| {
            layout
                .entries()
                .binary_search_by(|entry| entry.name.cmp(name))
                .is_err()
        }) {
            return Err(Error::Shape(format!(
                "linked optimizer contains unexpected moments for {name}"
            )));
        }
        Ok(())
    }

    /// Widen prevalidated packed device moments directly into the existing
    /// host buffers. No parameter-sized maps or vectors are allocated.
    ///
    /// The caller must run [`Self::validate_packed_moment_components`] first
    /// and must not mutate this optimizer or the buffers between validation
    /// and publication.
    #[cfg(all(feature = "cuda", unix))]
    pub(crate) fn publish_packed_moment_components(
        &mut self,
        layout: &ParameterLayout,
        first: &[f32],
        second: &[f32],
    ) {
        for entry in layout.entries() {
            let state = self
                .moments
                .get_mut(&entry.name)
                .expect("optimizer moments were validated against the layout");
            let moment1 = &first[entry.offset..entry.offset + entry.len];
            let moment2 = &second[entry.offset..entry.offset + entry.len];
            for (destination, &value) in state.m.iter_mut().zip(moment1) {
                *destination = f64::from(value);
            }
            for (destination, &value) in state.v.iter_mut().zip(moment2) {
                *destination = f64::from(value);
            }
        }
    }

    /// Restore the complete optimizer mirror after a device-side update.
    ///
    /// Parameters and both moments are validated against the fixed named
    /// parameter set before any state is changed. This is intended for
    /// explicit mixed/device optimizer integrations which keep a host mirror
    /// for model execution and checkpoints; it does not perform an update.
    pub fn restore_full_state(
        &mut self,
        values: BTreeMap<String, Vec<f64>>,
        moments: BTreeMap<String, Moments>,
        step_count: u64,
    ) -> Result<()> {
        if values.len() != self.value_lengths.len() || moments.len() != self.moments.len() {
            return Err(Error::Shape(format!(
                "optimizer state has {} values and {} moment entries, expected {} each",
                values.len(),
                moments.len(),
                self.value_lengths.len()
            )));
        }
        for (name, current_len) in &self.value_lengths {
            let value = values.get(name).ok_or_else(|| {
                Error::Shape(format!("optimizer state is missing parameter {name}"))
            })?;
            if value.len() != *current_len {
                return Err(Error::Shape(format!(
                    "optimizer state for {name} has {} values, expected {}",
                    value.len(),
                    current_len
                )));
            }
            if !all_finite(value) {
                return Err(Error::NonFiniteParam(name.clone()));
            }
            let state = moments.get(name).ok_or_else(|| {
                Error::Shape(format!("optimizer state is missing moments for {name}"))
            })?;
            let current_moments = &self.moments[name];
            if state.m.len() != current_moments.m.len() || state.v.len() != current_moments.v.len()
            {
                return Err(Error::Shape(format!(
                    "optimizer state moments for {name} have lengths ({}, {}), expected ({}, {})",
                    state.m.len(),
                    state.v.len(),
                    current_moments.m.len(),
                    current_moments.v.len()
                )));
            }
            if !all_finite(&state.m)
                || !all_finite(&state.v)
                || state.v.iter().any(|value| *value < 0.0)
            {
                return Err(Error::NonFiniteParam(name.clone()));
            }
        }
        if values
            .keys()
            .any(|name| !self.value_lengths.contains_key(name))
            || moments.keys().any(|name| !self.moments.contains_key(name))
        {
            return Err(Error::Shape(
                "optimizer state contains unknown parameters".to_owned(),
            ));
        }
        self.values = Some(values);
        self.moments = moments;
        self.step_count = step_count;
        Ok(())
    }

    /// Apply one AdamW update using the supplied gradients.
    ///
    /// `gradients` must contain exactly the parameter names and element counts
    /// that were registered at construction; every gradient element must be
    /// finite. `lr` must be finite and non-negative.
    ///
    /// # Errors
    ///
    /// * [`Error::Config`] for an invalid `lr`.
    /// * [`Error::Overflow`] when the step counter would overflow `u64`.
    /// * [`Error::Shape`] for missing, unexpected, or wrongly sized gradients.
    /// * [`Error::Value`] for a non-finite gradient or a prospective
    ///   moment/parameter value that is not finite.
    ///
    /// On any error the optimizer state is left bit-for-bit unchanged.
    pub fn step(&mut self, lr: f64, gradients: &BTreeMap<String, Vec<f64>>) -> Result<StepStats> {
        let mut values = self
            .values
            .take()
            .expect("standalone AdamW owns its parameter values");
        let result = self.step_store::<_, false>(lr, gradients, &mut values);
        self.values = Some(values);
        result
    }

    /// Update the model's existing parameter tensors without keeping a second
    /// full set of values in the optimizer.
    pub(crate) fn step_linked(
        &mut self,
        lr: f64,
        gradients: &BTreeMap<String, Vec<f64>>,
        weights: &mut Weights,
    ) -> Result<StepStats> {
        if self.values.is_some() {
            return Err(Error::Config(
                "linked optimizer update requires model-backed values".into(),
            ));
        }
        self.step_store::<_, false>(lr, gradients, weights)
    }

    /// The accelerated decoder already permits f64 reduction reordering.
    /// Keep the scalar fold used by every reference caller unchanged.
    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    pub(crate) fn step_linked_vectorized(
        &mut self,
        lr: f64,
        gradients: &BTreeMap<String, Vec<f64>>,
        weights: &mut Weights,
    ) -> Result<StepStats> {
        if self.values.is_some() {
            return Err(Error::Config(
                "linked optimizer update requires model-backed values".into(),
            ));
        }
        self.step_store::<_, true>(lr, gradients, weights)
    }

    fn step_store<S: ParameterStore, const BLOCK_NORM: bool>(
        &mut self,
        lr: f64,
        gradients: &BTreeMap<String, Vec<f64>>,
        values: &mut S,
    ) -> Result<StepStats> {
        if !lr.is_finite() || lr < 0.0 {
            return Err(Error::Config(
                "lr must be a finite non-negative number".to_owned(),
            ));
        }
        let step = self
            .step_count
            .checked_add(1)
            .ok_or_else(|| Error::Overflow("adamw step counter overflows u64".to_owned()))?;

        // Phase one: validate the gradient key set, lengths, and finiteness,
        // and accumulate the global norm while the immutable state is borrowed.
        let mut grad_norm = 0.0f64;
        for (name, expected_len) in &self.value_lengths {
            let gradient = gradients
                .get(name)
                .ok_or_else(|| Error::Shape(format!("missing gradient for parameter {name}")))?;
            if gradient.len() != *expected_len {
                return Err(Error::Shape(format!(
                    "gradient for parameter {name} has {} values but the parameter has {}",
                    gradient.len(),
                    expected_len
                )));
            }
            if !all_finite(gradient) {
                return Err(Error::Value(format!(
                    "gradient for parameter {name} contains non-finite values"
                )));
            }
            if BLOCK_NORM {
                grad_norm = grad_norm.hypot(block_norm(gradient));
            } else {
                for &component in gradient {
                    grad_norm = grad_norm.hypot(component);
                }
            }
        }
        if let Some(name) = gradients
            .keys()
            .find(|name| !self.value_lengths.contains_key(name.as_str()))
        {
            return Err(Error::Shape(format!(
                "unexpected gradient for parameter {name}"
            )));
        }

        let clipping_scale = if grad_norm == 0.0 {
            1.0
        } else {
            (self.config.max_grad_norm / grad_norm).min(1.0)
        };
        let bias_correction1 = bias_correction(step, self.config.beta1);
        let bias_correction2 = bias_correction(step, self.config.beta2);
        let decay_factor = 1.0 - lr * self.config.weight_decay;
        let bounded = BLOCK_NORM
            && lr <= LIMIT
            && decay_factor.abs() <= LIMIT
            && (0.0..=1.0).contains(&clipping_scale)
            && (1.0 / LIMIT..=LIMIT).contains(&self.config.epsilon)
            && (1.0 / LIMIT..=1.0).contains(&bias_correction1)
            && (1.0 / LIMIT..=1.0).contains(&bias_correction2);

        // Phase two: validate optimizer-state alignment and preflight every
        // scalar update. This preserves atomic failure semantics without
        // staging a second copy of all parameter and moment buffers.
        if values.len() != self.value_lengths.len() {
            return Err(Error::Shape(format!(
                "parameter store has {} tensors but optimizer metadata has {}",
                values.len(),
                self.value_lengths.len()
            )));
        }
        for name in values.names() {
            if !self.value_lengths.contains_key(name) {
                return Err(Error::Shape(format!(
                    "parameter store contains unexpected parameter {name}"
                )));
            }
        }
        for (name, expected_len) in &self.value_lengths {
            let parameter_values = values.get(name).ok_or_else(|| {
                Error::Shape(format!("parameter store is missing parameter {name}"))
            })?;
            if parameter_values.len() != *expected_len {
                return Err(Error::Shape(format!(
                    "parameter store for {name} has {} values, expected {expected_len}",
                    parameter_values.len()
                )));
            }
            let gradient = gradients
                .get(name)
                .ok_or_else(|| Error::Shape(format!("missing gradient for parameter {name}")))?;
            let moments = self.moments.get(name).ok_or_else(|| {
                Error::Shape(format!(
                    "optimizer state is missing moments for parameter {name}"
                ))
            })?;
            if moments.m.len() != parameter_values.len()
                || moments.v.len() != parameter_values.len()
            {
                return Err(Error::Shape(format!(
                    "optimizer state for parameter {name} is not aligned with its values"
                )));
            }
            let apply_decay = *self.decay.get(name).ok_or_else(|| {
                Error::Shape(format!(
                    "optimizer state is missing the decay flag for parameter {name}"
                ))
            })?;

            // Avoid doing the divisions and square root twice for bounded
            // inputs. This is a sufficient finite-update test only. Any
            // exceptional value falls back to the exact scalar preflight.
            if bounded && bounded_update(parameter_values, gradient, moments) {
                continue;
            }
            for (((&value, &component), &previous_m), &previous_v) in parameter_values
                .iter()
                .zip(gradient.iter())
                .zip(moments.m.iter())
                .zip(moments.v.iter())
            {
                let (m, v, updated) = update_element(
                    value,
                    component,
                    previous_m,
                    previous_v,
                    clipping_scale,
                    lr,
                    self.config,
                    bias_correction1,
                    bias_correction2,
                    decay_factor,
                    apply_decay,
                );
                if !m.is_finite() || !v.is_finite() || !updated.is_finite() {
                    return Err(Error::Value(format!(
                        "non-finite optimizer update for parameter {name}"
                    )));
                }
            }
        }

        // Phase three: replay the already-validated arithmetic in place. This
        // pass cannot return a validation error and allocates no parameter-
        // sized staging buffers. If a model clone still shares a tensor, its
        // first mutation intentionally detaches that tensor for COW isolation.
        for name in self.value_lengths.keys() {
            let parameter_values = values
                .get_mut(name)
                .expect("parameter store was validated before the update");
            let gradient = gradients
                .get(name)
                .expect("gradients were validated before the update");
            let moments = self
                .moments
                .get_mut(name)
                .expect("moments were validated before the update");
            let apply_decay = *self
                .decay
                .get(name)
                .expect("decay flags were validated before the update");
            for (((value, &component), previous_m), previous_v) in parameter_values
                .iter_mut()
                .zip(gradient.iter())
                .zip(moments.m.iter_mut())
                .zip(moments.v.iter_mut())
            {
                let (m, v, updated) = update_element(
                    *value,
                    component,
                    *previous_m,
                    *previous_v,
                    clipping_scale,
                    lr,
                    self.config,
                    bias_correction1,
                    bias_correction2,
                    decay_factor,
                    apply_decay,
                );
                *value = updated;
                *previous_m = m;
                *previous_v = v;
            }
        }
        self.step_count = step;

        Ok(StepStats {
            step,
            grad_norm,
            clipping_scale,
        })
    }
}

// Let L=1e30. With validated betas in [0,1), |g|, |m0| and
// 0<=v0 bounded by L and 0<=clip<=1, |m|<=2L and 0<=v<=2L^2.
// Each bias correction and epsilon is at least 1/L. Thus v/b2<=2L^3,
// the denominator is positive, and the magnitude of the update is
// bounded by 2L^4 + L^2. Even with rounding, every intermediate
// stays far from f64 overflow. Nonnegative v also rules out sqrt(NaN).
const LIMIT: f64 = 1e30;
fn bounded_update(values: &[f64], grad: &[f64], moments: &Moments) -> bool {
    // A non-short-circuit reduction allows vectorization. Compare in the
    // positive sense so that NaNs fail, too.
    values
        .iter()
        .zip(grad)
        .zip(&moments.m)
        .zip(&moments.v)
        .fold(true, |ok, (((&x, &g), &m), &v)| {
            ok & (x.abs() <= LIMIT)
                & (g.abs() <= LIMIT)
                & (m.abs() <= LIMIT)
                & (v >= 0.)
                & (v <= LIMIT)
        })
}

#[allow(clippy::too_many_arguments)]
fn update_element(
    value: f64,
    component: f64,
    previous_m: f64,
    previous_v: f64,
    clipping_scale: f64,
    lr: f64,
    config: AdamWConfig,
    bias_correction1: f64,
    bias_correction2: f64,
    decay_factor: f64,
    apply_decay: bool,
) -> (f64, f64, f64) {
    let scaled = component * clipping_scale;
    let m = config.beta1 * previous_m + (1.0 - config.beta1) * scaled;
    let v = config.beta2 * previous_v + (1.0 - config.beta2) * scaled * scaled;
    let denominator = (v / bias_correction2).sqrt() + config.epsilon;
    let adaptive = lr * (m / bias_correction1) / denominator;
    let updated = if apply_decay {
        decay_factor * value - adaptive
    } else {
        value - adaptive
    };
    (m, v, updated)
}

/// `-expm1(step * ln(beta))`, the bias correction `1 - beta^step` evaluated
/// without cancellation for `beta` close to one.
fn bias_correction(step: u64, beta: f64) -> f64 {
    -((step as f64) * beta.ln()).exp_m1()
}

/// Parallel accumulators for ordinary finite gradients. A sum of squares
/// can underflow or overflow even when the Euclidean norm is representable.
/// In those regimes use the reference hypot fold.
fn block_norm(values: &[f64]) -> f64 {
    let mut sums = [0.; 8];
    let mut groups = values.chunks_exact(8);
    for chunk in &mut groups {
        for (acc, &x) in sums.iter_mut().zip(chunk) {
            *acc += x * x;
        }
    }
    let mut total = sums.iter().sum::<f64>();
    for &v in groups.remainder() {
        total += v * v;
    }
    if total.is_normal() {
        total.sqrt()
    } else if total == 0. && values.iter().all(|&x| x == 0.) {
        0.
    } else {
        values.iter().copied().fold(0., f64::hypot)
    }
}

/// Whether every element is finite.
fn all_finite(values: &[f64]) -> bool {
    values.iter().all(|value| value.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_norm_handles_tails_clipping_and_extremes() {
        for scale in [0., 1e-230, 1e-25, 1., 1e58, 1e201] {
            for len in [0, 1, 7, 8, 9, 17, 256, 10003] {
                let xs: Vec<_> = (0..len).map(|i| (i as f64 - 3.) * scale).collect();
                let expected = xs.iter().copied().fold(0., f64::hypot);
                let actual = block_norm(&xs);
                assert!((expected - actual).abs() <= expected * 1e-12);
            }
        }
    }

    #[test]
    fn bounded_preflight_matches_exact_updates_and_rejects_outliers_atomically() {
        for len in [1, 7, 8, 19, 1007] {
            let mut m = Moments {
                m: vec![-LIMIT; len],
                v: vec![LIMIT; len],
            };
            let x = vec![LIMIT; len];
            assert!(bounded_update(&x, &x, &m));
            for bad in [f64::NAN, f64::INFINITY, -0.1, LIMIT * 2.] {
                m.v[len - 1] = bad;
                assert!(!bounded_update(&x, &x, &m));
            }
            m.v[len - 1] = 0.;
            m.m[0] = f64::NEG_INFINITY;
            assert!(!bounded_update(&x, &x, &m));
        }
        let params = parameter_map(&[
            ("a", vec![0.2, -0.8, 0.9], false),
            ("b", vec![1., -0.1], true),
        ]);
        let mut fast = AdamW::new(base_config(), params.clone()).unwrap();
        let mut exact = AdamW::new(base_config(), params).unwrap();
        let mut values = fast.values.take().unwrap();
        // A single nonzero gradient keeps both norm reductions identical.
        for i in 0..16 {
            let grads = gradient_map(&[("a", vec![0.; 3]), ("b", vec![0., i as f64])]);
            exact.step(0.001, &grads).unwrap();
            fast.step_store::<_, true>(0.001, &grads, &mut values)
                .unwrap();
            assert_eq!(exact.values(), &values);
            for (name, state) in exact.moments() {
                assert_eq!(fast.moments()[name].m, state.m);
                assert_eq!(fast.moments()[name].v, state.v);
            }
        }
        let grads = gradient_map(&[("a", vec![1.; 3]), ("b", vec![1., 0.])]);
        // Force a late overflow in a decayed tensor. Earlier parameters
        // must not change even though all their inputs passed the bound.
        values.get_mut("b").unwrap()[1] = f64::MAX;
        let prior = values.clone();
        assert!(
            fast.step_store::<_, true>(1e100, &grads, &mut values)
                .is_err()
        );
        assert_eq!(values, prior);
        assert_eq!(fast.step_count(), 16);
        for (name, state) in exact.moments() {
            assert_eq!(fast.moments()[name].m, state.m);
            assert_eq!(fast.moments()[name].v, state.v);
        }
    }

    fn base_config() -> AdamWConfig {
        AdamWConfig::new(0.9, 0.999, 1e-8, 0.1, 0.5).expect("valid configuration")
    }

    fn parameter_map(entries: &[(&str, Vec<f64>, bool)]) -> BTreeMap<String, Parameter> {
        entries
            .iter()
            .map(|(name, values, decay)| {
                let shape = vec![values.len()];
                (
                    (*name).to_owned(),
                    Parameter::new(shape, values.clone(), *decay).expect("valid parameter"),
                )
            })
            .collect()
    }

    fn gradient_map(entries: &[(&str, Vec<f64>)]) -> BTreeMap<String, Vec<f64>> {
        entries
            .iter()
            .map(|(name, values)| ((*name).to_owned(), values.clone()))
            .collect()
    }

    fn assert_close(actual: &[f64], expected: &[f64], tolerance: f64, context: &str) {
        assert_eq!(actual.len(), expected.len(), "{context}: length");
        for (index, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (actual - expected).abs() <= tolerance,
                "{context}[{index}]: {actual} vs {expected}"
            );
        }
    }

    fn optimizer_state(optimizer: &AdamW) -> Vec<u64> {
        let mut bits = Vec::new();
        for values in optimizer.values().values() {
            bits.extend(values.iter().map(|value| value.to_bits()));
        }
        for moments in optimizer.moments().values() {
            bits.extend(moments.m.iter().map(|value| value.to_bits()));
            bits.extend(moments.v.iter().map(|value| value.to_bits()));
        }
        bits
    }

    #[test]
    fn config_validation_accepts_boundaries() {
        let config = AdamWConfig::new(0.0, 0.0, f64::MIN_POSITIVE, 0.0, 1e-300)
            .expect("boundary configuration");
        assert_eq!(config.beta1, 0.0);
        assert_eq!(config.beta2, 0.0);
        assert_eq!(config.weight_decay, 0.0);
    }

    #[test]
    fn config_validation_rejects_out_of_range_fields() {
        let valid = base_config();
        let cases: [(AdamWConfig, &str); 12] = [
            (
                AdamWConfig {
                    beta1: -0.1,
                    ..valid
                },
                "beta1 must be a finite number in [0, 1)",
            ),
            (
                AdamWConfig {
                    beta1: 1.0,
                    ..valid
                },
                "beta1 must be a finite number in [0, 1)",
            ),
            (
                AdamWConfig {
                    beta1: f64::NAN,
                    ..valid
                },
                "beta1 must be a finite number in [0, 1)",
            ),
            (
                AdamWConfig {
                    beta2: 1.0,
                    ..valid
                },
                "beta2 must be a finite number in [0, 1)",
            ),
            (
                AdamWConfig {
                    beta2: f64::INFINITY,
                    ..valid
                },
                "beta2 must be a finite number in [0, 1)",
            ),
            (
                AdamWConfig {
                    epsilon: 0.0,
                    ..valid
                },
                "epsilon must be a finite positive number",
            ),
            (
                AdamWConfig {
                    epsilon: -1e-8,
                    ..valid
                },
                "epsilon must be a finite positive number",
            ),
            (
                AdamWConfig {
                    epsilon: f64::INFINITY,
                    ..valid
                },
                "epsilon must be a finite positive number",
            ),
            (
                AdamWConfig {
                    weight_decay: -0.1,
                    ..valid
                },
                "weight_decay must be a finite non-negative number",
            ),
            (
                AdamWConfig {
                    weight_decay: f64::INFINITY,
                    ..valid
                },
                "weight_decay must be a finite non-negative number",
            ),
            (
                AdamWConfig {
                    max_grad_norm: 0.0,
                    ..valid
                },
                "max_grad_norm must be a finite positive number",
            ),
            (
                AdamWConfig {
                    max_grad_norm: f64::NAN,
                    ..valid
                },
                "max_grad_norm must be a finite positive number",
            ),
        ];
        for (config, message) in cases {
            assert_eq!(config.validate(), Err(Error::Config(message.to_owned())));
        }
        assert_eq!(
            AdamWConfig::new(0.9, 0.999, 1e-8, 0.1, f64::INFINITY),
            Err(Error::Config(
                "max_grad_norm must be a finite positive number".to_owned()
            ))
        );
    }

    #[test]
    fn parameter_validation_checks_shape_against_values() {
        assert!(Parameter::new(vec![2, 2], vec![0.0; 4], false).is_ok());
        assert!(Parameter::new(vec![0, 3], Vec::new(), true).is_ok());
        assert!(Parameter::new(vec![], vec![1.0], false).is_ok());
        assert_eq!(
            Parameter::new(vec![2, 2], vec![0.0; 3], false),
            Err(Error::Shape(
                "parameter has 3 values for shape [2, 2] (expected 4)".to_owned()
            ))
        );
        assert!(matches!(
            Parameter::new(vec![usize::MAX, 2], Vec::new(), false),
            Err(Error::Overflow(_))
        ));
    }

    #[test]
    fn new_rejects_non_finite_and_mismatched_parameters() {
        let mut parameters = parameter_map(&[("w", vec![0.5], true)]);
        parameters.get_mut("w").expect("parameter").values.push(1.0);
        let error = AdamW::new(base_config(), parameters).expect_err("shape mismatch");
        assert!(matches!(error, Error::Shape(_)), "{error:?}");

        let parameters = parameter_map(&[("init_target.weight", vec![f64::NAN], true)]);
        let error = AdamW::new(base_config(), parameters).expect_err("non-finite parameter");
        assert_eq!(
            error,
            Error::NonFiniteParam("init_target.weight".to_owned())
        );
        assert_eq!(
            error.to_string(),
            "non-finite values in parameter init_target.weight"
        );

        // A literal with a shape that bypasses `Parameter::new` is revalidated.
        let mut literal = BTreeMap::new();
        literal.insert(
            "w".to_owned(),
            Parameter {
                shape: vec![2],
                values: vec![0.5],
                decay: false,
            },
        );
        assert!(matches!(
            AdamW::new(base_config(), literal),
            Err(Error::Shape(_))
        ));
    }

    #[test]
    fn step_requires_exact_finite_gradients() {
        let mut optimizer = AdamW::new(
            base_config(),
            parameter_map(&[("a", vec![0.1], false), ("b", vec![0.2], false)]),
        )
        .expect("optimizer");

        let missing = gradient_map(&[("a", vec![1.0])]);
        assert_eq!(
            optimizer.step(0.01, &missing),
            Err(Error::Shape("missing gradient for parameter b".to_owned()))
        );

        let extra = gradient_map(&[("a", vec![1.0]), ("b", vec![1.0]), ("z", vec![1.0])]);
        assert_eq!(
            optimizer.step(0.01, &extra),
            Err(Error::Shape(
                "unexpected gradient for parameter z".to_owned()
            ))
        );

        let wrong_length = gradient_map(&[("a", vec![1.0, 2.0]), ("b", vec![1.0])]);
        assert_eq!(
            optimizer.step(0.01, &wrong_length),
            Err(Error::Shape(
                "gradient for parameter a has 2 values but the parameter has 1".to_owned()
            ))
        );

        let non_finite = gradient_map(&[("a", vec![f64::NAN]), ("b", vec![1.0])]);
        assert_eq!(
            optimizer.step(0.01, &non_finite),
            Err(Error::Value(
                "gradient for parameter a contains non-finite values".to_owned()
            ))
        );

        assert_eq!(optimizer.step_count(), 0);
        assert_eq!(optimizer.values()["a"], vec![0.1]);
        assert_eq!(optimizer.moments()["a"].m, vec![0.0]);
    }

    #[test]
    fn zero_betas_reduce_to_a_normalized_gradient_step() {
        // `ln(0.0)` is `-infinity` and `expm1(-infinity)` is `-1`, so both
        // bias corrections are exactly one: m = g, v = g^2.
        let mut optimizer = AdamW::new(
            AdamWConfig::new(0.0, 0.0, 1e-8, 0.0, 10.0).expect("config"),
            parameter_map(&[("a", vec![0.0], false)]),
        )
        .expect("optimizer");
        let stats = optimizer
            .step(1.0, &gradient_map(&[("a", vec![2.0])]))
            .expect("step");
        assert_eq!(stats.grad_norm, 2.0);
        assert_eq!(stats.clipping_scale, 1.0);
        assert_eq!(optimizer.moments()["a"].m, vec![2.0]);
        assert_eq!(optimizer.moments()["a"].v, vec![4.0]);
        let expected = -(2.0 / (4.0_f64.sqrt() + 1e-8));
        assert!((optimizer.values()["a"][0] - expected).abs() <= 1e-15);
    }

    #[test]
    fn zero_gradients_use_unit_scale_and_keep_moments_zero() {
        let mut optimizer = AdamW::new(
            base_config(),
            parameter_map(&[
                ("a", vec![0.25, -0.4], true),
                ("b", vec![-0.35, 0.4], false),
            ]),
        )
        .expect("optimizer");
        let zeros = gradient_map(&[("a", vec![0.0, 0.0]), ("b", vec![0.0, 0.0])]);

        let stats = optimizer.step(0.01, &zeros).expect("first step");
        assert_eq!(stats.step, 1);
        assert_eq!(stats.grad_norm, 0.0);
        assert_eq!(stats.clipping_scale, 1.0);
        assert_eq!(optimizer.moments()["a"].m, vec![0.0, 0.0]);
        assert_eq!(optimizer.moments()["a"].v, vec![0.0, 0.0]);
        assert_eq!(optimizer.moments()["b"].m, vec![0.0, 0.0]);
        assert_eq!(optimizer.moments()["b"].v, vec![0.0, 0.0]);
        let decay = 1.0 - 0.01 * 0.1;
        assert_eq!(optimizer.values()["a"], vec![decay * 0.25, decay * -0.4]);
        assert_eq!(optimizer.values()["b"], vec![-0.35, 0.4]);

        let stats = optimizer.step(0.01, &zeros).expect("second step");
        assert_eq!(stats.step, 2);
        assert_eq!(stats.grad_norm, 0.0);
        assert_eq!(stats.clipping_scale, 1.0);
        // Bias correction at step two must stay finite and positive.
        assert_eq!(optimizer.moments()["a"].m, vec![0.0, 0.0]);
        assert_eq!(optimizer.values()["b"], vec![-0.35, 0.4]);
        assert_eq!(optimizer.step_count(), 2);
    }

    #[test]
    fn clips_global_norm_across_tensors() {
        let config = AdamWConfig::new(0.9, 0.999, 1e-8, 0.0, 0.5).expect("config");
        let mut optimizer = AdamW::new(
            config,
            parameter_map(&[("a", vec![0.0], false), ("b", vec![0.0], false)]),
        )
        .expect("optimizer");
        let gradients = gradient_map(&[("a", vec![3.0]), ("b", vec![4.0])]);

        let stats = optimizer.step(0.01, &gradients).expect("clipped step");
        assert_eq!(stats.step, 1);
        assert_eq!(stats.grad_norm, 5.0);
        assert!((stats.clipping_scale - 0.1).abs() <= f64::EPSILON);

        // Independent reference arrangement (torch's step_size form).
        let beta1 = 0.9;
        let beta2 = 0.999;
        let bias1 = 1.0 - beta1;
        let bias2 = 1.0 - beta2;
        let scaled_a = 3.0 * 0.1;
        let scaled_b = 4.0 * 0.1;
        let m_a = 0.0 + (1.0 - beta1) * (scaled_a - 0.0);
        let m_b = 0.0 + (1.0 - beta1) * (scaled_b - 0.0);
        let v_a = beta2 * 0.0 + (1.0 - beta2) * scaled_a * scaled_a;
        let v_b = beta2 * 0.0 + (1.0 - beta2) * scaled_b * scaled_b;
        assert_close(&optimizer.moments()["a"].m, &[m_a], 1e-15, "m a");
        assert_close(&optimizer.moments()["b"].m, &[m_b], 1e-15, "m b");
        assert_close(&optimizer.moments()["a"].v, &[v_a], 1e-15, "v a");
        assert_close(&optimizer.moments()["b"].v, &[v_b], 1e-15, "v b");
        let step_size_a = 0.01 / bias1;
        let denominator_a = v_a.sqrt() / bias2.sqrt() + 1e-8;
        let expected_a = 0.0 - step_size_a * (m_a / denominator_a);
        let step_size_b = 0.01 / bias1;
        let denominator_b = v_b.sqrt() / bias2.sqrt() + 1e-8;
        let expected_b = 0.0 - step_size_b * (m_b / denominator_b);
        assert_close(&optimizer.values()["a"], &[expected_a], 1e-15, "value a");
        assert_close(&optimizer.values()["b"], &[expected_b], 1e-15, "value b");
    }

    #[test]
    fn matches_committed_pytorch_oracle_excerpt() {
        // First two steps of the committed `tests/fixtures/adamw.json`
        // (torch 2.8.0, f64, reference `optimizer.py`). The wave-2 fixture test
        // reads the full four-step file; this excerpt keeps the unit tests
        // anchored to the oracle. If the fixture is regenerated, refresh the
        // excerpt with it.
        let mut optimizer = AdamW::new(
            AdamWConfig::new(0.9, 0.999, 1e-8, 0.1, 0.5).expect("config"),
            parameter_map(&[
                ("a", vec![0.25, -0.4, 0.15, 0.3], true),
                ("b", vec![-0.35, 0.4], false),
                ("c", vec![0.05, -0.2, 0.35], true),
            ]),
        )
        .expect("optimizer");

        let update1 = gradient_map(&[
            ("a", vec![0.5, -1.0, 0.75, 2.0]),
            ("b", vec![-0.25, 1.5]),
            ("c", vec![1.0, -2.5, 0.5]),
        ]);
        let stats = optimizer.step(0.01, &update1).expect("step one");
        assert_eq!(stats.step, 1);
        assert!((stats.grad_norm - 3.952_847_075_210_474).abs() <= 1e-15 * 3.952_847_075_210_474);
        assert!(
            (stats.clipping_scale - 0.126_491_106_406_735_17).abs()
                <= 1e-15 * 0.126_491_106_406_735_17
        );
        assert_close(
            &optimizer.values()["a"],
            &[
                0.239_750_001_581_138_57,
                -0.389_600_000_790_569_4,
                0.139_850_001_054_092_43,
                0.289_700_000_395_284_65,
            ],
            2e-15,
            "step1 a values",
        );
        assert_close(
            &optimizer.moments()["a"].m,
            &[
                0.006_324_555_320_336_757,
                -0.012_649_110_640_673_514,
                0.009_486_832_980_505_136,
                0.025_298_221_281_347_028,
            ],
            2e-15,
            "step1 a m",
        );
        assert_close(
            &optimizer.moments()["a"].v,
            &[
                4.000_000_000_000_003e-6,
                1.600_000_000_000_001_3e-5,
                9.000_000_000_000_007e-6,
                6.400_000_000_000_005e-5,
            ],
            2e-15,
            "step1 a v",
        );
        assert_close(
            &optimizer.values()["b"],
            &[-0.340_000_003_162_276_63, 0.390_000_000_527_046_25],
            2e-15,
            "step1 b values",
        );
        assert_close(
            &optimizer.moments()["b"].m,
            &[-0.003_162_277_660_168_378_5, 0.018_973_665_961_010_272],
            2e-15,
            "step1 b m",
        );
        assert_close(
            &optimizer.moments()["b"].v,
            &[1.000_000_000_000_000_8e-6, 3.600_000_000_000_003e-5],
            2e-15,
            "step1 b v",
        );
        assert_close(
            &optimizer.values()["c"],
            &[
                0.039_950_000_790_569_35,
                -0.189_800_000_316_227_76,
                0.339_650_001_581_138_56,
            ],
            2e-15,
            "step1 c values",
        );
        assert_close(
            &optimizer.moments()["c"].m,
            &[
                0.012_649_110_640_673_514,
                -0.031_622_776_601_683_784,
                0.006_324_555_320_336_757,
            ],
            2e-15,
            "step1 c m",
        );
        assert_close(
            &optimizer.moments()["c"].v,
            &[
                1.600_000_000_000_001_3e-5,
                1.000_000_000_000_000_6e-4,
                4.000_000_000_000_003e-6,
            ],
            2e-15,
            "step1 c v",
        );

        let update2 = gradient_map(&[
            ("a", vec![-0.75, 0.5, 1.25, -1.5]),
            ("b", vec![0.5, -0.75]),
            ("c", vec![-1.0, 0.25, 2.0]),
        ]);
        let stats = optimizer.step(0.01, &update2).expect("step two");
        assert_eq!(stats.step, 2);
        assert!((stats.grad_norm - 3.240_370_349_203_93).abs() <= 1e-15 * 3.240_370_349_203_93);
        assert!(
            (stats.clipping_scale - 0.154_303_349_962_091_9).abs()
                <= 1e-15 * 0.154_303_349_962_091_9
        );
        assert_close(
            &optimizer.values()["a"],
            &[
                0.242_828_758_056_813_7,
                -0.387_366_991_491_838_4,
                0.130_075_971_382_654_56,
                0.289_492_162_045_469_8,
            ],
            2e-15,
            "step2 a values",
        );
        assert_close(
            &optimizer.moments()["a"].m,
            &[
                -0.005_880_651_458_853_809,
                -0.003_669_032_078_501_569,
                0.027_826_068_427_716_108,
                -0.000_377_103_341_101_452_8,
            ],
            2e-15,
            "step2 a m",
        );
        assert_close(
            &optimizer.moments()["a"].v,
            &[
                1.738_885_714_285_715_6e-5,
                2.193_638_095_238_097e-5,
                4.619_338_095_238_1e-5,
                1.175_074_285_714_286_6e-4,
            ],
            2e-15,
            "step2 a v",
        );
        assert_close(
            &optimizer.values()["b"],
            &[-0.344_345_780_210_301_7, 0.388_156_591_170_448_2],
            2e-15,
            "step2 b values",
        );
        assert_close(
            &optimizer.moments()["b"].m,
            &[0.004_869_117_603_953_053, 0.005_503_548_117_752_355],
            2e-15,
            "step2 b m",
        );
        assert_close(
            &optimizer.moments()["b"].v,
            &[6.951_380_952_380_959e-6, 4.935_685_714_285_719e-5],
            2e-15,
            "step2 b v",
        );
        assert_close(
            &optimizer.values()["c"],
            &[
                0.041_419_390_436_376_48,
                -0.183_860_491_325_265_47,
                0.330_675_743_885_431_86,
            ],
            2e-15,
            "step2 c values",
        );
        assert_close(
            &optimizer.moments()["c"].m,
            &[
                -0.004_046_135_419_603_024,
                -0.024_602_915_192_463_11,
                0.036_552_769_780_721_46,
            ],
            2e-15,
            "step2 c m",
        );
        assert_close(
            &optimizer.moments()["c"].v,
            &[
                3.979_352_380_952_384e-5,
                1.013_880_952_380_953e-4,
                9.923_409_523_809_533e-5,
            ],
            2e-15,
            "step2 c v",
        );
    }

    #[test]
    fn late_failures_leave_state_bit_for_bit_unchanged() {
        let mut optimizer = AdamW::new(
            AdamWConfig::new(0.9, 0.999, 1e-8, 0.0, 0.5).expect("config"),
            parameter_map(&[("a", vec![0.1], false), ("b", vec![0.2], false)]),
        )
        .expect("optimizer");
        optimizer
            .step(0.01, &gradient_map(&[("a", vec![1.0]), ("b", vec![1.0])]))
            .expect("first step");
        let state = optimizer_state(&optimizer);
        assert_eq!(optimizer.step_count(), 1);

        // A non-finite gradient in the second tensor aborts after the first
        // tensor has already been staged.
        let error = optimizer
            .step(
                0.01,
                &gradient_map(&[("a", vec![1.0]), ("b", vec![f64::NAN])]),
            )
            .expect_err("non-finite gradient");
        assert_eq!(
            error,
            Error::Value("gradient for parameter b contains non-finite values".to_owned())
        );
        assert_eq!(optimizer_state(&optimizer), state);
        assert_eq!(optimizer.step_count(), 1);

        // A finite gradient whose clipped square overflows the second moment
        // aborts during staging and is not published.
        let mut overflow = AdamW::new(
            AdamWConfig::new(0.9, 0.999, 1e-8, 0.0, 1e308).expect("config"),
            parameter_map(&[("a", vec![0.1], false), ("b", vec![0.2], false)]),
        )
        .expect("optimizer");
        let error = overflow
            .step(0.01, &gradient_map(&[("a", vec![1.0]), ("b", vec![1e308])]))
            .expect_err("overflowing moment");
        assert_eq!(
            error,
            Error::Value("non-finite optimizer update for parameter b".to_owned())
        );
        assert!(overflow.values()["a"] == vec![0.1]);
        assert_eq!(overflow.moments()["b"].m, vec![0.0]);
        assert_eq!(overflow.moments()["b"].v, vec![0.0]);
        assert_eq!(overflow.step_count(), 0);

        // An overflowing decay factor is caught during staging as well.
        let mut decay_overflow = AdamW::new(
            AdamWConfig::new(0.9, 0.999, 1e-8, 1e308, 1.0).expect("config"),
            parameter_map(&[("a", vec![1.0], true)]),
        )
        .expect("optimizer");
        let error = decay_overflow
            .step(1e308, &gradient_map(&[("a", vec![0.0])]))
            .expect_err("overflowing decay");
        assert_eq!(
            error,
            Error::Value("non-finite optimizer update for parameter a".to_owned())
        );
        assert_eq!(decay_overflow.values()["a"], vec![1.0]);
        assert_eq!(decay_overflow.step_count(), 0);

        // An invalid learning rate is rejected before any work is staged.
        assert_eq!(
            optimizer.step(
                f64::NAN,
                &gradient_map(&[("a", vec![1.0]), ("b", vec![1.0])])
            ),
            Err(Error::Config(
                "lr must be a finite non-negative number".to_owned()
            ))
        );
        assert_eq!(optimizer_state(&optimizer), state);
        assert_eq!(optimizer.step_count(), 1);
    }

    #[test]
    fn moments_start_zero_and_align_with_values() {
        let optimizer = AdamW::new(
            base_config(),
            parameter_map(&[
                ("a", vec![0.1, 0.2, 0.3], true),
                ("b", vec![0.4, 0.5], false),
            ]),
        )
        .expect("optimizer");
        assert_eq!(optimizer.values().len(), 2);
        assert_eq!(optimizer.moments().len(), 2);
        assert_eq!(optimizer.moments()["a"].m, vec![0.0; 3]);
        assert_eq!(optimizer.moments()["a"].v, vec![0.0; 3]);
        assert_eq!(optimizer.moments()["b"].m, vec![0.0; 2]);
        assert_eq!(optimizer.moments()["b"].v, vec![0.0; 2]);
        assert_eq!(optimizer.step_count(), 0);
    }

    #[test]
    fn step_counter_is_monotonic() {
        let mut optimizer =
            AdamW::new(base_config(), parameter_map(&[("a", vec![0.1], true)])).expect("optimizer");
        for expected in 1..=3 {
            let stats = optimizer
                .step(0.01, &gradient_map(&[("a", vec![0.5])]))
                .expect("step");
            assert_eq!(stats.step, expected);
            assert_eq!(optimizer.step_count(), expected);
            assert!(stats.grad_norm > 0.0);
            assert!(stats.grad_norm.is_finite());
            assert!(stats.clipping_scale > 0.0 && stats.clipping_scale <= 1.0);
        }
    }
}
