//! AdamW with global gradient clipping, decoupled weight decay, and an atomic
//! two-phase parameter update.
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
//! Every tensor update is staged into fresh buffers. A non-finite gradient, an
//! invalid `lr`, a missing/shape-mismatched gradient, or a non-finite staged
//! moment/parameter value aborts before any state is published. Only after all
//! staged values pass the finite check are `values` and `moments` swapped with
//! [`std::mem::swap`] and the step counter advanced, so a failed step leaves
//! the optimizer exactly as it was (bit-for-bit).
//!
//! # Scope
//!
//! `f64` only, no serde, no external dependencies. Parameter values and
//! gradients are flat row-major buffers; the explicit shape is validated
//! against the buffer length and otherwise carried only for the caller.

use std::collections::BTreeMap;

use crate::error::{Error, Result};
use crate::tensor::numel;

/// Hyperparameters for [`AdamW`].
///
/// All fields are public so callers can build a configuration literally; every
/// entry point that consumes a configuration revalidates it, so an invalid
/// literal cannot reach the update arithmetic.
#[derive(Debug, Clone, Copy, PartialEq)]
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
pub struct AdamW {
    config: AdamWConfig,
    decay: BTreeMap<String, bool>,
    values: BTreeMap<String, Vec<f64>>,
    moments: BTreeMap<String, Moments>,
    step_count: u64,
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
            values,
            moments,
            step_count: 0,
        })
    }

    /// Current parameter values, keyed by parameter name (`BTreeMap` order).
    pub fn values(&self) -> &BTreeMap<String, Vec<f64>> {
        &self.values
    }

    /// Current AdamW moments, keyed by parameter name (`BTreeMap` order).
    pub fn moments(&self) -> &BTreeMap<String, Moments> {
        &self.moments
    }

    /// Number of successfully published steps.
    pub fn step_count(&self) -> u64 {
        self.step_count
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
        if moments.len() != self.moments.len() {
            return Err(Error::Shape(format!(
                "optimizer checkpoint has {} moments but the optimizer holds {}",
                moments.len(),
                self.moments.len()
            )));
        }
        for (name, state) in &moments {
            let current = self
                .moments
                .get(name)
                .ok_or_else(|| Error::Shape(format!("unknown optimizer parameter {name}")))?;
            if state.m.len() != current.m.len() || state.v.len() != current.v.len() {
                return Err(Error::Shape(format!(
                    "optimizer checkpoint moments for {name} have lengths ({}, {}), expected ({}, {})",
                    state.m.len(),
                    state.v.len(),
                    current.m.len(),
                    current.v.len()
                )));
            }
            if !all_finite(&state.m)
                || !all_finite(&state.v)
                || state.v.iter().any(|value| *value < 0.0)
            {
                return Err(Error::NonFiniteParam(name.clone()));
            }
        }
        for name in self.moments.keys() {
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
    /// * [`Error::Value`] for a non-finite gradient or a staged moment/parameter
    ///   value that is not finite.
    ///
    /// On any error the optimizer state is left bit-for-bit unchanged.
    pub fn step(&mut self, lr: f64, gradients: &BTreeMap<String, Vec<f64>>) -> Result<StepStats> {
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
        for (name, values) in &self.values {
            let gradient = gradients
                .get(name)
                .ok_or_else(|| Error::Shape(format!("missing gradient for parameter {name}")))?;
            if gradient.len() != values.len() {
                return Err(Error::Shape(format!(
                    "gradient for parameter {name} has {} values but the parameter has {}",
                    gradient.len(),
                    values.len()
                )));
            }
            if !all_finite(gradient) {
                return Err(Error::Value(format!(
                    "gradient for parameter {name} contains non-finite values"
                )));
            }
            for &component in gradient {
                grad_norm = grad_norm.hypot(component);
            }
        }
        if let Some(name) = gradients
            .keys()
            .find(|name| !self.values.contains_key(name.as_str()))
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

        // Phase two: stage every updated tensor. Nothing in `self` is mutated
        // until all staged values have passed the finite check.
        let mut staged_values = BTreeMap::new();
        let mut staged_moments = BTreeMap::new();
        for (name, values) in &self.values {
            let gradient = gradients
                .get(name)
                .ok_or_else(|| Error::Shape(format!("missing gradient for parameter {name}")))?;
            let moments = self.moments.get(name).ok_or_else(|| {
                Error::Shape(format!(
                    "optimizer state is missing moments for parameter {name}"
                ))
            })?;
            if moments.m.len() != values.len() || moments.v.len() != values.len() {
                return Err(Error::Shape(format!(
                    "optimizer state for parameter {name} is not aligned with its values"
                )));
            }
            let apply_decay = *self.decay.get(name).ok_or_else(|| {
                Error::Shape(format!(
                    "optimizer state is missing the decay flag for parameter {name}"
                ))
            })?;

            let mut updated_values = Vec::with_capacity(values.len());
            let mut updated_m = Vec::with_capacity(values.len());
            let mut updated_v = Vec::with_capacity(values.len());
            for (((&value, &component), &previous_m), &previous_v) in values
                .iter()
                .zip(gradient.iter())
                .zip(moments.m.iter())
                .zip(moments.v.iter())
            {
                let scaled = component * clipping_scale;
                let m = self.config.beta1 * previous_m + (1.0 - self.config.beta1) * scaled;
                let v =
                    self.config.beta2 * previous_v + (1.0 - self.config.beta2) * scaled * scaled;
                let denominator = (v / bias_correction2).sqrt() + self.config.epsilon;
                let adaptive = lr * (m / bias_correction1) / denominator;
                let updated = if apply_decay {
                    decay_factor * value - adaptive
                } else {
                    value - adaptive
                };
                if !m.is_finite() || !v.is_finite() || !updated.is_finite() {
                    return Err(Error::Value(format!(
                        "non-finite optimizer update for parameter {name}"
                    )));
                }
                updated_values.push(updated);
                updated_m.push(m);
                updated_v.push(v);
            }
            staged_values.insert(name.clone(), updated_values);
            staged_moments.insert(
                name.clone(),
                Moments {
                    m: updated_m,
                    v: updated_v,
                },
            );
        }

        // Phase three: publish atomically. Both swaps are infallible, so no
        // error can occur between them.
        std::mem::swap(&mut self.values, &mut staged_values);
        std::mem::swap(&mut self.moments, &mut staged_moments);
        self.step_count = step;

        Ok(StepStats {
            step,
            grad_norm,
            clipping_scale,
        })
    }
}

/// `-expm1(step * ln(beta))`, the bias correction `1 - beta^step` evaluated
/// without cancellation for `beta` close to one.
fn bias_correction(step: u64, beta: f64) -> f64 {
    -((step as f64) * beta.ln()).exp_m1()
}

/// Whether every element is finite.
fn all_finite(values: &[f64]) -> bool {
    values.iter().all(|value| value.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;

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
