//! Greedy causal generation using the Rust LM and full-prefix recomputation.
//!
//! This implementation recomputes the prefix and does not implement a KV cache.
use super::{GeneralCraLm, TokenBatch};
use crate::rng::SplitMix64;
use crate::{Error, Result};

/// Token selection for autoregressive generation. Sampling is deterministic
/// for a given seed, logits and platform floating-point implementation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GenerationSampling {
    /// Choose the lowest token ID among equal maximum logits.
    Greedy,
    /// Sample from the temperature-scaled logits, optionally restricted to
    /// the `top_k` highest logits. Ties at the cutoff favor lower token IDs.
    Sample {
        temperature: f64,
        top_k: Option<usize>,
        seed: u64,
    },
}

pub(crate) struct Sampler {
    options: GenerationSampling,
    rng: SplitMix64,
}

impl Sampler {
    pub(crate) fn new(options: GenerationSampling) -> Result<Self> {
        let seed = match options {
            GenerationSampling::Greedy => 0,
            GenerationSampling::Sample {
                temperature,
                top_k,
                seed,
            } => {
                if !temperature.is_finite() || temperature <= 0.0 || top_k == Some(0) {
                    return Err(Error::Value(
                        "sampling requires a positive finite temperature and positive top_k".into(),
                    ));
                }
                seed
            }
        };
        Ok(Self {
            options,
            rng: SplitMix64::new(seed),
        })
    }

    pub(crate) fn select(&mut self, logits: &[f64]) -> Result<i64> {
        if logits.is_empty() {
            return Err(Error::Value("language-model logits are empty".into()));
        }
        if !logits.iter().all(|value| value.is_finite()) {
            return Err(Error::NonFinite("language-model logits".into()));
        }
        let mut best = 0;
        for index in 1..logits.len() {
            if logits[index] > logits[best] {
                best = index;
            }
        }
        let (temperature, top_k) = match self.options {
            GenerationSampling::Greedy => {
                return i64::try_from(best)
                    .map_err(|_| Error::Overflow("generated token id exceeds i64".into()));
            }
            GenerationSampling::Sample {
                temperature, top_k, ..
            } => (temperature, top_k),
        };
        let mut candidates: Vec<usize> = (0..logits.len()).collect();
        let k = top_k.unwrap_or(logits.len()).min(logits.len());
        if k < candidates.len() {
            candidates.select_nth_unstable_by(k, |&left, &right| {
                logits[right]
                    .partial_cmp(&logits[left])
                    .expect("finite logits")
                    .then_with(|| left.cmp(&right))
            });
            candidates.truncate(k);
            // Traverse token IDs in the same order regardless of top-k size.
            candidates.sort_unstable();
        }
        let max = logits[best];
        let mut weights = Vec::with_capacity(candidates.len());
        let mut total = 0.0;
        for &index in &candidates {
            // Finite logits can subtract to -inf; exp(-inf) is exactly zero.
            let difference = logits[index] - max;
            let shifted = if difference == f64::NEG_INFINITY && temperature >= 1.0 {
                logits[index] / temperature - max / temperature
            } else {
                difference / temperature
            };
            let weight = shifted.exp();
            weights.push(weight);
            total += weight;
        }
        let target = self.rng.unit() * total;
        let mut cumulative = 0.0;
        let mut chosen = best;
        for (&index, &weight) in candidates.iter().zip(&weights) {
            cumulative += weight;
            if target < cumulative {
                chosen = index;
                break;
            }
        }
        i64::try_from(chosen).map_err(|_| Error::Overflow("generated token id exceeds i64".into()))
    }
}

/// Generate on CPU using the chosen token selection and pair-memory mode.
pub fn generate_with_sampling(
    model: &GeneralCraLm,
    prompt: &[i64],
    max_new_tokens: usize,
    eos: Option<i64>,
    low_memory: bool,
    options: GenerationSampling,
) -> Result<Vec<i64>> {
    let mut sampler = Sampler::new(options)?;
    generate_with(model, prompt, max_new_tokens, eos, &mut sampler, |batch| {
        model
            .training_forward(batch, low_memory)?
            .last_valid_logits()
    })
}

/// Generate using CUDA FP32 projections and the same host token sampler.
#[cfg(all(feature = "cuda", unix))]
pub fn generate_cuda_with_sampling(
    model: &GeneralCraLm,
    prompt: &[i64],
    max_new_tokens: usize,
    eos: Option<i64>,
    cuda: &crate::gpu::CudaBackend,
    low_memory: bool,
    options: GenerationSampling,
) -> Result<Vec<i64>> {
    let mut sampler = Sampler::new(options)?;
    generate_with(model, prompt, max_new_tokens, eos, &mut sampler, |batch| {
        model
            .training_forward_cuda(batch, cuda, low_memory)?
            .last_valid_logits()
    })
}

/// Generate up to `max_new_tokens` greedily, returning prompt plus continuation.
/// Equal logits select the lowest token ID. `eos`, if present, is included in
/// the output and stops generation. The full prefix is recomputed at every step.
pub fn greedy_generate(
    model: &GeneralCraLm,
    prompt: &[i64],
    max_new_tokens: usize,
    eos: Option<i64>,
) -> Result<Vec<i64>> {
    greedy_generate_with(model, prompt, max_new_tokens, eos, |batch| {
        model.training_forward(batch, false)?.last_valid_logits()
    })
}

/// Greedy generation with CUDA FP32 linear projections and host f64 other ops.
#[cfg(all(feature = "cuda", unix))]
pub fn greedy_generate_cuda(
    model: &GeneralCraLm,
    prompt: &[i64],
    max_new_tokens: usize,
    eos: Option<i64>,
    cuda: &crate::gpu::CudaBackend,
) -> Result<Vec<i64>> {
    greedy_generate_with(model, prompt, max_new_tokens, eos, |batch| {
        model
            .training_forward_cuda(batch, cuda, false)?
            .last_valid_logits()
    })
}

/// Greedy generation without allocating the cubic pair-score grid.
pub fn greedy_generate_low_memory(
    model: &GeneralCraLm,
    prompt: &[i64],
    max_new_tokens: usize,
    eos: Option<i64>,
) -> Result<Vec<i64>> {
    greedy_generate_with(model, prompt, max_new_tokens, eos, |batch| {
        model.training_forward(batch, true)?.last_valid_logits()
    })
}

/// Low-memory generation with CUDA linear projections and host f64 other ops.
#[cfg(all(feature = "cuda", unix))]
pub fn greedy_generate_cuda_low_memory(
    model: &GeneralCraLm,
    prompt: &[i64],
    max_new_tokens: usize,
    eos: Option<i64>,
    cuda: &crate::gpu::CudaBackend,
) -> Result<Vec<i64>> {
    greedy_generate_with(model, prompt, max_new_tokens, eos, |batch| {
        model
            .training_forward_cuda(batch, cuda, true)?
            .last_valid_logits()
    })
}

fn greedy_generate_with(
    model: &GeneralCraLm,
    prompt: &[i64],
    max_new_tokens: usize,
    eos: Option<i64>,
    last_logits: impl FnMut(&TokenBatch) -> Result<Vec<f64>>,
) -> Result<Vec<i64>> {
    let mut sampler = Sampler::new(GenerationSampling::Greedy)?;
    generate_with(
        model,
        prompt,
        max_new_tokens,
        eos,
        &mut sampler,
        last_logits,
    )
}

fn generate_with(
    model: &GeneralCraLm,
    prompt: &[i64],
    max_new_tokens: usize,
    eos: Option<i64>,
    sampler: &mut Sampler,
    mut last_logits: impl FnMut(&TokenBatch) -> Result<Vec<f64>>,
) -> Result<Vec<i64>> {
    let config = model.config();
    if prompt.is_empty() || prompt.len() > config.max_tokens {
        return Err(Error::Value(
            "prompt must be nonempty and within max_tokens".into(),
        ));
    }
    if prompt
        .iter()
        .any(|&id| id < 0 || id as u64 >= config.vocab_size as u64)
        || eos.is_some_and(|id| id < 0 || id as u64 >= config.vocab_size as u64)
    {
        return Err(Error::Value(
            "token IDs must be within the vocabulary".into(),
        ));
    }
    let limit = prompt
        .len()
        .checked_add(max_new_tokens)
        .ok_or_else(|| Error::Overflow("generation length overflows usize".into()))?;
    if limit > config.max_tokens {
        return Err(Error::Value("generation length exceeds max_tokens".into()));
    }
    let mut ids = prompt.to_vec();
    for _ in 0..max_new_tokens {
        let batch = TokenBatch::from_i64(vec![1, ids.len()], ids.clone(), None)?;
        let scores = last_logits(&batch)?;
        let token = sampler.select(&scores)?;
        ids.push(token);
        if Some(token) == eos {
            break;
        }
    }
    Ok(ids)
}

#[cfg(test)]
mod sampling_tests {
    use super::{GenerationSampling, Sampler};

    #[test]
    fn seeded_top_k_is_repeatable_and_ties_favor_lower_ids() {
        let options = GenerationSampling::Sample {
            temperature: 1.0,
            top_k: Some(2),
            seed: 42,
        };
        let mut first = Sampler::new(options).unwrap();
        let mut second = Sampler::new(options).unwrap();
        let logits = [-0.0, 0.0, 0.0, -1.0];
        let a: Vec<i64> = (0..128).map(|_| first.select(&logits).unwrap()).collect();
        let b: Vec<i64> = (0..128).map(|_| second.select(&logits).unwrap()).collect();
        assert_eq!(a, b);
        assert!(a.iter().all(|id| *id == 0 || *id == 1));
        assert!(a.contains(&0) && a.contains(&1));
    }

    #[test]
    fn sampling_handles_extreme_logits_and_validates_configuration() {
        let options = GenerationSampling::Sample {
            temperature: 1e308,
            top_k: None,
            seed: 7,
        };
        let mut sampler = Sampler::new(options).unwrap();
        let draws: Vec<i64> = (0..512)
            .map(|_| sampler.select(&[-1e308, 1e308]).unwrap())
            .collect();
        assert!(draws.contains(&0) && draws.contains(&1));
        assert!(sampler.select(&[f64::NAN, 0.0]).is_err());
        for temperature in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            assert!(
                Sampler::new(GenerationSampling::Sample {
                    temperature,
                    top_k: None,
                    seed: 0,
                })
                .is_err()
            );
        }
        assert!(
            Sampler::new(GenerationSampling::Sample {
                temperature: 1.0,
                top_k: Some(0),
                seed: 0,
            })
            .is_err()
        );
    }
}
