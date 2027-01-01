//! Shared, learned local measurements before the ordinary patch projection.
//! A cell contains S samples, each with four adjacent pixel values. Averaging
//! over samples permits one token to cover many locations. The signed first
//! response and the magnitudes of three others share 16 scalar weights across
//! all cells, channels and modalities. The decoder receives no class IDs.
use super::*;
use crate::tape::{Vjp, accumulate};

const KERNEL: &str = "patch.kernel";

impl Config {
    pub(super) fn input_schema(
        mut self,
        router: bool,
        compact: bool,
        samples: usize,
    ) -> Result<BTreeMap<String, Vec<usize>>> {
        if samples == 0 {
            return self.route_schema(router, compact);
        }
        if samples > 64 || self.patch_width % (4 * samples) != 0 {
            return Err(Error::Config("invalid patch pooling dimensions".into()));
        }
        self.patch_width /= samples;
        let mut schema = self.route_schema(router, compact)?;
        schema.insert(KERNEL.into(), vec![4, 4]);
        Ok(schema)
    }
}
impl Decoder {
    /// Enable a shared 2 by 2 pixel filter bank before training. Start with
    /// either a seeded random projection or one mean and three differences.
    /// The input patch width increases by the number of samples per cell.
    /// Each raw input patch flattens [cells, samples, 4] in that order.
    pub fn with_patch_pool(mut self, samples: usize, random_seed: Option<u64>) -> Result<Self> {
        if self.patch_samples > 0
            || !(1..=64).contains(&samples)
            || self.config.patch_width % 4 != 0
        {
            return Err(Error::Config(
                "pool requires a fresh multiple-of-four patch width and 1..=64 samples".into(),
            ));
        }
        self.config.patch_width = self
            .config
            .patch_width
            .checked_mul(samples)
            .ok_or_else(|| Error::Overflow("raw patch width".into()))?;
        self.config
            .input_schema(self.context_router, self.compact, samples)?;
        let kernel = if let Some(seed) = random_seed {
            let mut rng = SplitMix64::new(seed ^ fnv1a64(KERNEL));
            (0..16).map(|_| rng.uniform(0.86)).collect()
        } else {
            vec![
                0.25, 0.25, 0.25, 0.25, 0.75, -0.75, 0.75, -0.75, 0.75, 0.75, -0.75, -0.75, 0.75,
                -0.75, -0.75, 0.75,
            ]
        };
        let mut tensors: BTreeMap<_, _> = self
            .weights
            .iter()
            .map(|(n, v)| (n.clone(), v.clone()))
            .collect();
        tensors.insert(KERNEL.into(), Tensor::from_vec(vec![4, 4], kernel)?);
        self.weights = Weights::from_tensors(tensors);
        self.patch_samples = samples;
        Ok(self)
    }
    pub fn patch_samples(&self) -> usize {
        self.patch_samples
    }
    pub(super) fn patch_kernel(&self) -> Option<&[f64]> {
        self.weights.tensor(KERNEL).map(Tensor::data)
    }
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

pub(super) fn forward(input: &[f64], kernel: &[f64], samples: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(input.len() / samples);
    let scale = 1. / samples as f64;
    for cell in input.chunks_exact(samples * 4) {
        let mut summary = [0.; 4];
        for x in cell.chunks_exact(4) {
            for (i, k) in kernel.chunks_exact(4).enumerate() {
                let z = dot(k, x);
                summary[i] += if i == 0 { z } else { z.abs() };
            }
        }
        out.extend(summary.map(|v| v * scale));
    }
    out
}

pub(super) fn pool(
    tape: &mut Tape,
    input: NodeId,
    kernel: NodeId,
    samples: usize,
) -> Result<NodeId> {
    let mut shape = tape.node_shape(input).to_vec();
    if shape.len() != 2
        || samples == 0
        || samples > 64
        || shape[1] % (samples * 4) != 0
        || tape.node_shape(kernel) != [4, 4]
    {
        return Err(Error::Shape("invalid patch filter inputs".into()));
    }
    shape[1] /= samples;
    let out = forward(
        tape.node_value(input).data(),
        tape.node_value(kernel).data(),
        samples,
    );
    tape.push(
        "pool local pixels",
        &Full,
        shape,
        out,
        Vjp::PatchPool(Saved {
            input,
            kernel,
            samples,
        }),
    )
}

#[derive(Debug)]
pub(crate) struct Saved {
    input: NodeId,
    kernel: NodeId,
    samples: usize,
}
impl Saved {
    pub(crate) fn backward(
        &self,
        tape: &Tape,
        delta: &[f64],
        grads: &mut [Option<Vec<f64>>],
    ) -> Result<()> {
        let src = tape.node_value(self.input).data();
        let w = tape.node_value(self.kernel).data();
        let mut dx = vec![0.; src.len()];
        let mut dw = [0.; 16];
        let n = self.samples * 4;
        for ((cell, grad), dy) in src
            .chunks_exact(n)
            .zip(dx.chunks_exact_mut(n))
            .zip(delta.chunks_exact(4))
        {
            for (x, g) in cell.chunks_exact(4).zip(grad.chunks_exact_mut(4)) {
                for (i, k) in w.chunks_exact(4).enumerate() {
                    let z = dot(k, x);
                    let sign = if i == 0 || z > 0. {
                        1.
                    } else if z < 0. {
                        -1.
                    } else {
                        0.
                    };
                    let a = dy[i] * sign / self.samples as f64;
                    for j in 0..4 {
                        dw[4 * i + j] += a * x[j];
                        g[j] += a * k[j];
                    }
                }
            }
        }
        accumulate(grads, self.input, &dx);
        accumulate(grads, self.kernel, &dw);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tape::test_util::check_grad;
    #[test]
    fn patch_pool_matches_input_and_shared_filter_central_differences() {
        let mut rng = SplitMix64::new(11);
        for n in [1, 4, 16] {
            let input = (0..2 * 8 * n).map(|_| rng.uniform(0.7)).collect();
            let kernel = (0..16).map(|_| rng.uniform(0.4)).collect();
            let error = check_grad(&[(vec![2, 8 * n], input), (vec![4, 4], kernel)], |t, id| {
                pool(t, id[0], id[1], n).unwrap()
            });
            assert!(error < 1e-8, "{n} {error}");
        }
    }

    #[test]
    fn raw_pixels_train_with_the_same_shared_head_and_stream() -> Result<()> {
        for mixer in [
            Mixer::Relative(2),
            Mixer::Selective {
                groups: 2,
                read_groups: 8,
                window: 4,
                slots: 6,
            },
        ] {
            let plain = Decoder::new(
                Config {
                    mixer,
                    width: 16,
                    ff: 32,
                    patch_width: 8,
                    layers: 2,
                    context: 32,
                },
                5,
            )?;
            for seed in [None, Some(5)] {
                let mut m = plain.clone().with_patch_pool(4, seed)?;
                assert_eq!(m.parameters(), plain.parameters() + 16);
                if mixer.workspace().is_some() {
                    m = m
                        .with_write_rule(WriteRule::Linked)?
                        .compact_readout()?
                        .with_route_cost(0.3)?;
                }
                let raw: Vec<_> = (0..64).map(|i| (i as f64).sin()).collect();
                let text = b"a long prefix";
                let b = Batch {
                    size: 1,
                    patches: Some(Tensor::from_vec(vec![1, 2, 32], raw.clone())?),
                    text: text.to_vec(),
                    positions: vec![text.len() + 1],
                };
                let mut t = m
                    .clone()
                    .trainer(AdamWConfig::new(0.9, 0.98, 1e-8, 0., 1.)?)?;
                t.train_with_probe(&b, b"X", 0.001, None)?;
                let model = Decoder::from_json(&t.decoder().to_json()?)?;
                assert_eq!(model.patch_samples(), 4);
                assert_ne!(m.patch_kernel(), model.patch_kernel());
                let g = model.training_graph(&b, false)?;
                let expected = g.tape.node_value(g.logits).data();
                let mut state = if model.config.mixer.workspace().is_some() {
                    model.routed_session(Policy::Off)?
                } else {
                    model.session()
                };
                state.prefill(&raw, &text[..text.len() - 1])?;
                let scores = state.byte(*text.last().unwrap())?;
                for (&a, y) in expected.iter().zip(scores) {
                    assert!((a - y).abs() < 1e-10, "{a} {y}");
                }
                assert!(model.clone().with_patch_pool(1, None).is_err());
                assert!(model.session().prefill_patch(&[0.; 8]).is_err());
                let mut snapshot: serde_json::Value =
                    serde_json::from_str(&model.to_json()?).unwrap();
                assert_eq!(snapshot["version"], 15);
                snapshot["patch_samples"] = serde_json::json!(5);
                assert!(Decoder::from_json(&snapshot.to_string()).is_err());
            }
        }
        Ok(())
    }
}
