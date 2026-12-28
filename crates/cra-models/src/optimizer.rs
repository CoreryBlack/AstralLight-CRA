use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const MAGIC: &[u8] = b"cra-cpu-adamw-v1\0";

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdamWConfig {
    pub beta1: f64,
    pub beta2: f64,
    pub epsilon: f64,
    pub weight_decay: f64,
    pub max_grad_norm: f64,
}

pub struct Parameter {
    pub shape: Vec<usize>,
    pub values: Vec<f64>,
    pub decay: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OptimizerStep {
    pub step: u64,
    pub grad_norm: f64,
    pub clipping_scale: f64,
}

#[derive(Debug)]
pub enum AdamWError {
    Invalid(&'static str),
    Json(serde_json::Error),
}

impl fmt::Display for AdamWError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(what) => write!(f, "invalid AdamW {what}"),
            Self::Json(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for AdamWError {}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Tensor {
    shape: Vec<usize>,
    values: Vec<f64>,
    decay: bool,
    m: Vec<f64>,
    v: Vec<f64>,
}

/// Serial CPU reference. Each name owns exactly one tensor; shared decoder
/// weights must supply an already-accumulated gradient under that name.
#[derive(Debug)]
pub struct AdamW(AdamWState, Vec<UpdateBuffer>);

#[derive(Debug, Default)]
struct UpdateBuffer {
    values: Vec<f64>,
    m: Vec<f64>,
    v: Vec<f64>,
}

impl UpdateBuffer {
    fn prepare(&mut self, elements: usize) {
        for buffer in [&mut self.values, &mut self.m, &mut self.v] {
            buffer.clear();
            buffer.reserve(elements);
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct AdamWState {
    config: AdamWConfig,
    // Caller-supplied identity binding e.g. model, seed, corpus and schedule.
    run_sha256: [u8; 32],
    step: u64,
    tensors: BTreeMap<String, Tensor>,
}

impl AdamW {
    pub fn new(
        config: AdamWConfig,
        run_sha256: [u8; 32],
        parameters: BTreeMap<String, Parameter>,
    ) -> Result<Self, AdamWError> {
        if !(0.0..1.0).contains(&config.beta1)
            || !(0.0..1.0).contains(&config.beta2)
            || !positive(config.epsilon)
            || !config.weight_decay.is_finite()
            || config.weight_decay < 0.0
            || !positive(config.max_grad_norm)
            || parameters.is_empty()
        {
            return Err(AdamWError::Invalid("configuration"));
        }
        let mut tensors = BTreeMap::new();
        for (name, parameter) in parameters {
            let elements = parameter.values.len();
            if name.is_empty()
                || elements == 0
                || size(&parameter.shape) != Some(elements)
                || !all_finite(&parameter.values)
            {
                return Err(AdamWError::Invalid("parameter layout or value"));
            }
            tensors.insert(
                name,
                Tensor {
                    shape: parameter.shape,
                    values: parameter.values,
                    decay: parameter.decay,
                    m: vec![0.0; elements],
                    v: vec![0.0; elements],
                },
            );
        }
        Ok(Self(
            AdamWState {
                config,
                run_sha256,
                step: 0,
                tensors,
            },
            Vec::new(),
        ))
    }

    pub fn steps(&self) -> u64 {
        self.0.step
    }

    pub fn values(&self, tensor: &str) -> Option<&[f64]> {
        self.0
            .tensors
            .get(tensor)
            .map(|tensor| tensor.values.as_slice())
    }

    pub fn moments(&self, tensor: &str) -> Option<(&[f64], &[f64])> {
        self.0
            .tensors
            .get(tensor)
            .map(|tensor| (tensor.m.as_slice(), tensor.v.as_slice()))
    }

    /// LR is supplied explicitly so changing the scheduler is not implicit on
    /// resume. Clip once over all unique weights before moment accumulation.
    pub fn update(
        &mut self,
        lr: f64,
        gradients: &BTreeMap<String, Vec<f64>>,
    ) -> Result<OptimizerStep, AdamWError> {
        let config = self.0.config;
        let decay = 1.0 - lr * config.weight_decay;
        if !lr.is_finite() || lr < 0.0 || !decay.is_finite() || decay < 0.0 {
            return Err(AdamWError::Invalid("learning rate or decay multiplier"));
        }
        let step = self
            .0
            .step
            .checked_add(1)
            .ok_or(AdamWError::Invalid("step overflow"))?;
        if gradients.len() != self.0.tensors.len() {
            return Err(AdamWError::Invalid("gradient names"));
        }
        let mut norm = 0.0_f64;
        for (name, tensor) in &self.0.tensors {
            let candidate = gradients
                .get(name)
                .ok_or(AdamWError::Invalid("gradient names"))?;
            if candidate.len() != tensor.values.len() || !all_finite(candidate) {
                return Err(AdamWError::Invalid("gradient shape or value"));
            }
            norm = candidate.iter().fold(norm, |n, &g| n.hypot(g));
        }
        if !norm.is_finite() {
            return Err(AdamWError::Invalid("nonfinite gradient norm"));
        }
        let clip = if norm > config.max_grad_norm {
            config.max_grad_norm / norm
        } else {
            1.0
        };
        let bias_m = correction(config.beta1, step);
        let bias_v = correction(config.beta2, step);
        // Prepare all state before publishing any step so an overflow in a
        // later tensor cannot leave a partially updated checkpoint.
        self.1
            .resize_with(self.0.tensors.len(), UpdateBuffer::default);
        for ((name, t), pending) in self.0.tensors.iter().zip(&mut self.1) {
            let g = &gradients[name];
            pending.prepare(g.len());
            let multiplier = if t.decay { decay } else { 1.0 };
            for (index, &g) in g.iter().enumerate() {
                let g = g * clip;
                let m = config.beta1 * t.m[index] + (1.0 - config.beta1) * g;
                let v = config.beta2 * t.v[index] + ((1.0 - config.beta2) * g) * g;
                let corrected_m = m / bias_m;
                let corrected_v = v / bias_v;
                let value = multiplier * t.values[index]
                    - lr * (corrected_m / (corrected_v.sqrt() + config.epsilon));
                if !value.is_finite()
                    || !corrected_m.is_finite()
                    || !corrected_v.is_finite()
                    || v < 0.0
                {
                    return Err(AdamWError::Invalid("nonfinite update"));
                }
                pending.values.push(value);
                pending.m.push(m);
                pending.v.push(v);
            }
        }
        // Reuse the old committed arrays as the next update's scratch. No
        // tensor or step changes until every prepared value has been checked.
        for (tensor, pending) in self.0.tensors.values_mut().zip(&mut self.1) {
            std::mem::swap(&mut tensor.values, &mut pending.values);
            std::mem::swap(&mut tensor.m, &mut pending.m);
            std::mem::swap(&mut tensor.v, &mut pending.v);
        }
        self.0.step = step;
        Ok(OptimizerStep {
            step,
            grad_norm: norm,
            clipping_scale: clip,
        })
    }

    /// CPU optimizer snapshot, not a full model/trainer checkpoint. The
    /// checksum detects accidental corruption, not malicious replacement.
    pub fn checkpoint(&self) -> Result<Vec<u8>, AdamWError> {
        let mut bytes = MAGIC.to_vec();
        serde_json::to_writer(&mut bytes, &self.0).map_err(AdamWError::Json)?;
        bytes.extend_from_slice(&Sha256::digest(&bytes));
        Ok(bytes)
    }

    /// Restore only into a matching run, configuration and tensor layout.
    /// The caller is responsible for checking the paired sampler/schedule/RNG.
    pub fn restore(&mut self, bytes: &[u8]) -> Result<(), AdamWError> {
        if bytes.len() <= MAGIC.len() + 32 || !bytes.starts_with(MAGIC) {
            return Err(AdamWError::Invalid("checkpoint format"));
        }
        let (payload, checksum) = bytes.split_at(bytes.len() - 32);
        if &Sha256::digest(payload)[..] != checksum {
            return Err(AdamWError::Invalid("checkpoint checksum"));
        }
        let restored: AdamWState =
            serde_json::from_slice(&payload[MAGIC.len()..]).map_err(AdamWError::Json)?;
        if restored.config != self.0.config
            || restored.run_sha256 != self.0.run_sha256
            || restored.tensors.len() != self.0.tensors.len()
        {
            return Err(AdamWError::Invalid("checkpoint binding"));
        }
        for (name, original) in &self.0.tensors {
            let candidate = restored
                .tensors
                .get(name)
                .ok_or(AdamWError::Invalid("checkpoint layout"))?;
            let elements = original.values.len();
            if candidate.shape != original.shape
                || candidate.decay != original.decay
                || [&candidate.values, &candidate.m, &candidate.v]
                    .into_iter()
                    .any(|xs| xs.len() != elements || !all_finite(xs))
                || candidate.v.iter().any(|&v| v < 0.0)
                || (restored.step == 0 && candidate.m.iter().chain(&candidate.v).any(|&m| m != 0.0))
            {
                return Err(AdamWError::Invalid("checkpoint tensor state"));
            }
        }
        self.0 = restored;
        Ok(())
    }
}

fn correction(beta: f64, step: u64) -> f64 {
    -(step as f64 * beta.ln()).exp_m1()
}

fn size(shape: &[usize]) -> Option<usize> {
    shape
        .iter()
        .try_fold(1usize, |n, &axis| n.checked_mul(axis))
}

fn all_finite(values: &[f64]) -> bool {
    values.iter().all(|x| x.is_finite())
}

fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn update_reuses_buffers_and_can_retry_after_late_failure() {
        let config = AdamWConfig {
            beta1: 0.9,
            beta2: 0.95,
            epsilon: 1e-8,
            weight_decay: 0.1,
            max_grad_norm: f64::MAX,
        };
        let start = || {
            AdamW::new(
                config,
                [1; 32],
                ["a", "z"]
                    .map(|name| {
                        (
                            name.to_owned(),
                            Parameter {
                                shape: vec![2],
                                values: vec![0.4, -0.25],
                                decay: true,
                            },
                        )
                    })
                    .into(),
            )
            .unwrap()
        };
        let clean = BTreeMap::from([("a".into(), vec![0.2, 0.1]), ("z".into(), vec![0.0, -0.2])]);
        let mut invalid = clean.clone();
        invalid.get_mut("z").unwrap()[1] = 1e300;
        let mut model = start();
        let mut control = start();
        let pointers = |optimizer: &AdamW| {
            optimizer
                .0
                .tensors
                .values()
                .map(|tensor| [tensor.values.as_ptr(), tensor.m.as_ptr(), tensor.v.as_ptr()])
                .collect::<Vec<_>>()
        };
        let initial = pointers(&model);
        model.update(0.01, &clean).unwrap();
        control.update(0.01, &clean).unwrap();
        let first = pointers(&model);
        assert_ne!(first, initial);
        let before = model.checkpoint().unwrap();
        assert!(model.update(0.01, &invalid).is_err());
        assert_eq!(model.checkpoint().unwrap(), before);
        assert_eq!(pointers(&model), first);
        model.update(0.01, &clean).unwrap();
        control.update(0.01, &clean).unwrap();
        assert_eq!(model.checkpoint().unwrap(), control.checkpoint().unwrap());
        assert_eq!(pointers(&model), initial);
        model.update(0.01, &clean).unwrap();
        assert_eq!(pointers(&model), first);
    }
}
