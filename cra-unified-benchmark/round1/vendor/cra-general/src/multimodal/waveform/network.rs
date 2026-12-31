//! Both neural controls see all four observed views. CRA uses the same
//! two-speed carry and normalized slot implementation as the byte/image
//! decoder. The comparison path uses two-head, unmasked attention on the
//! same already observed tokens (four streams, then forty coordinates).
pub(super) mod multistream;
use super::*;
use crate::multimodal::{Mixer, mix, workspace};
use crate::rng::{SplitMix64, fnv1a64};
use crate::tape::{
    Check::Full, ops_elementwise as element, ops_index, ops_layernorm::layer_norm,
    ops_linear::linear, ops_pair::matmul,
};
use crate::{NodeId, Tape, Tensor, Weights};
use frequency::{PHASE, STREAMS};
use std::collections::BTreeMap;

type Shapes = BTreeMap<String, Vec<usize>>;
type Params = BTreeMap<String, NodeId>;
pub(super) type Values = BTreeMap<String, Vec<f64>>;
#[cfg(test)]
const Z: usize = COORDINATES;
const H: usize = HORIZON;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Interaction {
    /// Two-speed carry across streams, a shared bank over the coordinates.
    Cra { slots: usize },
    /// Matched encoder, decoder and training objective, dense interaction.
    Transformer,
    /// Remove evidence exchange, retaining a per-coordinate MLP.
    Local,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct NetworkConfig {
    #[serde(default, skip_serializing_if = "Encoder::compact")]
    pub encoder: Encoder,
    pub interaction: Interaction,
    pub width: usize,
    pub phase: bool,
    #[serde(default, skip_serializing_if = "Space::projected")]
    pub space: Space,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Encoder {
    /// Low-cost residual trained on top of a source-fitted temporal map.
    #[default]
    Compact,
    /// Shared circular convolution, bidirectional temporal MLPs and
    /// separate affine heads. No closed-form temporal prior.
    MultiStream,
}
impl Encoder {
    pub fn compact(&self) -> bool {
        *self == Self::Compact
    }
}

impl NetworkConfig {
    fn schema(self) -> Result<Shapes> {
        let d = self.width;
        if !(4..=64).contains(&d) || d % 4 != 0 {
            return Err(Error::Config(
                "wave width must be a multiple of four in 4..=64".into(),
            ));
        }
        let mut s = Shapes::new();
        let mut layer = |name: &str, ni: usize, no: usize| {
            s.insert(format!("{name}.weight"), vec![no, ni]);
            s.insert(format!("{name}.bias"), vec![no]);
        };
        if self.encoder.compact() {
            layer("trend", HISTORY, d);
            layer("seasonal", HISTORY, d);
            layer("temporal", 4 * d, H);
        } else {
            for name in ["trend", "seasonal"] {
                for i in 1..STREAMS {
                    layer(&format!("{name}.{i}.in"), HISTORY, HISTORY);
                    layer(&format!("{name}.{i}.out"), HISTORY, HISTORY);
                }
            }
            layer("shared_in", d, 2 * d);
            layer("shared_out", 2 * d, d);
            layer("readout", d, 1);
            for i in 0..STREAMS {
                layer(&format!("time.{i}"), HISTORY, H);
                layer(&format!("pool.{i}"), HISTORY, 1);
            }
        }
        layer("feed_in", d, 2 * d);
        layer("feed_out", 2 * d, d);
        layer("interaction", d, H);
        if self.phase {
            layer("phase_in", 6, 16);
            layer("phase_out", 16, 2);
        }
        match self.interaction {
            Interaction::Cra { slots } => {
                if !(2..=32).contains(&slots) {
                    return Err(Error::Config("need 2..=32 wave slots".into()));
                }
                layer("stream.q", d, 4);
                layer("stream.k", d, 8);
                layer("stream.out", d, d);
                layer("space.q", d, slots);
                layer("space.k", d, slots);
                layer("space.out", d, d);
            }
            Interaction::Transformer => {
                for name in ["stream", "space"] {
                    for projection in ["q", "k", "v", "out"] {
                        layer(&format!("{name}.{projection}"), d, d);
                    }
                }
            }
            Interaction::Local => {}
        }
        for name in ["space", "stream"] {
            if self.interaction != Interaction::Local || name == "space" {
                s.insert(format!("{name}.norm.weight"), vec![d]);
                s.insert(format!("{name}.norm.bias"), vec![d]);
            }
        }
        if !self.encoder.compact() {
            s.insert("conv.weight".into(), vec![d, 3]);
        }
        s.insert("interaction.gate".into(), vec![1]);
        if self.phase {
            s.insert("phase.gate".into(), vec![1]);
        }
        Ok(s)
    }
}

#[derive(Clone)]
pub(super) struct Network {
    pub config: NetworkConfig,
    pub weights: Weights,
    /// Derived, never serialized. Dropped when the linked weights change.
    pub encoding: std::sync::OnceLock<Vec<f64>>,
}
impl Network {
    pub fn new(config: NetworkConfig, seed: u64) -> Result<Self> {
        let mut ts = BTreeMap::new();
        for (name, shape) in config.schema()? {
            let mut rng = SplitMix64::new(seed ^ fnv1a64(&name));
            let mut t = Tensor::zeros(shape.clone())?;
            if name.ends_with(".gate") {
                t.data_mut()[0] = (0.05f64 / 0.95).ln();
            } else if name.ends_with(".norm.weight") {
                t.data_mut().fill(1.);
            } else if name.ends_with(".weight") {
                let scale = match name.as_str() {
                    "temporal.weight" => 0.002,
                    "interaction.weight" | "phase_out.weight" => 0.05,
                    _ => 1.,
                };
                let bound = scale * (3. / shape[1] as f64).sqrt();
                for v in t.data_mut() {
                    *v = rng.uniform(bound);
                }
            } else if name == "stream.k.bias"
                && matches!(config.interaction, Interaction::Cra { .. })
            {
                for pair in t.data_mut().chunks_exact_mut(2) {
                    pair[0] = 1.;
                    pair[1] = -2.;
                }
            }
            ts.insert(name, t);
        }
        Ok(Self {
            config,
            weights: Weights::from_tensors(ts),
            encoding: Default::default(),
        })
    }
    pub fn export(&self) -> Values {
        self.weights
            .iter()
            .map(|(k, t)| (k.clone(), t.data().to_vec()))
            .collect()
    }
    pub fn restore(config: NetworkConfig, mut values: Values) -> Result<Self> {
        let schema = config.schema()?;
        if schema.keys().ne(values.keys()) {
            return Err(Error::Config("wave network keys".into()));
        }
        let mut tensors = BTreeMap::new();
        for (key, shape) in schema {
            let data = values.remove(&key).unwrap();
            check(&data, shape.iter().product(), &key)?;
            tensors.insert(key, Tensor::from_vec(shape, data)?);
        }
        Ok(Self {
            config,
            weights: Weights::from_tensors(tensors),
            encoding: Default::default(),
        })
    }
    pub fn graph(&self, x: &[f64], main: Vec<f64>) -> Result<Graph> {
        let config = self.config;
        let n = config.space.rows();
        if x.is_empty() || x.len() % (n * HISTORY) != 0 || x.len() / (n * HISTORY) > 512 {
            return Err(Error::Shape(
                "wave batch needs 1..=512 complete examples".into(),
            ));
        }
        let rows = x.len() / HISTORY;
        let mut g = Builder::new(&self.weights, config, rows)?;
        let main = g.tape.constant(vec![rows, H], main)?;
        let (time, interaction, features) = if config.encoder.compact() {
            let mut f = frequency::features(x, config.phase);
            let (a, i) = g.streams(
                std::mem::take(&mut f.seasonal),
                std::mem::take(&mut f.trend),
            )?;
            (a, i, f)
        } else {
            let (a, tokens) = g.multistream(x)?;
            let f = g.exchange("stream", tokens, STREAMS)?;
            let i = g.spatial(f)?;
            let features = if config.phase {
                frequency::phase_only(x)
            } else {
                Default::default()
            };
            (a, i, features)
        };
        let a = g.add(main, time)?;
        let mut result = g.add(a, interaction)?;
        if config.phase {
            let phase = g.phase(features.descriptors, features.coeff)?;
            result = g.add(result, phase)?;
        }
        Ok(Graph {
            tape: g.tape,
            params: g.params,
            result,
        })
    }
}
pub(super) struct Graph {
    tape: Tape,
    params: Params,
    result: NodeId,
}
impl Graph {
    pub fn outputs(&self) -> &[f64] {
        self.tape.node_value(self.result).data()
    }
    pub fn gradients(self, delta: Vec<f64>) -> Result<Values> {
        let mut grads =
            self.tape
                .backward_retaining(self.result, delta, self.params.values().copied())?;
        let mut values = Values::new();
        for (n, id) in self.params {
            let dx = grads[id.index()]
                .take()
                .unwrap_or_else(|| vec![0.; self.tape.node_value(id).numel()]);
            if !math::all_finite(&dx) {
                return Err(Error::NonFinite(n));
            }
            values.insert(n, dx);
        }
        Ok(values)
    }
}

struct Builder {
    tape: Tape,
    params: Params,
    config: NetworkConfig,
    rows: usize,
}
impl Builder {
    fn new(w: &Weights, config: NetworkConfig, rows: usize) -> Result<Self> {
        let mut tape = Tape::new();
        #[cfg(all(feature = "accelerate", target_os = "macos"))]
        {
            tape.accelerate = true;
        }
        let mut params = Params::new();
        for name in w.names() {
            params.insert(
                name.clone(),
                tape.leaf_shared(name, &Full, w.shared_tensor(name).unwrap())?,
            );
        }
        Ok(Self {
            tape,
            params,
            rows,
            config,
        })
    }
    fn view(&mut self, x: NodeId, shape: Vec<usize>) -> Result<NodeId> {
        ops_index::reshape(&mut self.tape, "wave view", &Full, x, shape)
    }
    fn affine(&mut self, name: &str, x: NodeId) -> Result<NodeId> {
        linear(
            &mut self.tape,
            name,
            &Full,
            x,
            self.params[&format!("{name}.weight")],
            Some(self.params[&format!("{name}.bias")]),
        )
    }
    fn norm(&mut self, name: &str, x: NodeId) -> Result<NodeId> {
        layer_norm(
            &mut self.tape,
            name,
            &Full,
            x,
            self.params[&format!("{name}.norm.weight")],
            self.params[&format!("{name}.norm.bias")],
            1e-5,
        )
    }
    fn add(&mut self, x: NodeId, y: NodeId) -> Result<NodeId> {
        element::add(&mut self.tape, "wave residual", &Full, x, y)
    }
    fn gated(&mut self, name: &str, value: NodeId) -> Result<NodeId> {
        let gate = element::sigmoid(&mut self.tape, name, &Full, self.params[name])?;
        element::broadcast_mul(&mut self.tape, "gated correction", &Full, value, gate)
    }
    fn streams(&mut self, seasonal: Vec<f64>, trend: Vec<f64>) -> Result<(NodeId, NodeId)> {
        let d = self.config.width;
        let shape = vec![self.rows * STREAMS, HISTORY];
        let s = self.tape.constant(shape.clone(), seasonal)?;
        let t = self.tape.constant(shape, trend)?;
        let s = self.affine("seasonal", s)?;
        let t = self.affine("trend", t)?;
        let e = self.add(s, t)?;
        let f = self.exchange("stream", e, STREAMS)?;
        let flat = self.view(f, vec![self.rows, 4 * d])?;
        let time = self.affine("temporal", flat)?;
        Ok((time, self.spatial(f)?))
    }
    fn spatial(&mut self, f: NodeId) -> Result<NodeId> {
        let d = self.config.width;
        let streams = self.view(f, vec![self.rows, STREAMS, d])?;
        let pooled = ops_index::sum_axis(&mut self.tape, "stream sum", &Full, streams, 1)?;
        let z0 = element::scale(&mut self.tape, "stream mean", &Full, pooled, 0.25)?;
        let z1 = self.exchange("space", z0, self.config.space.rows())?;
        let z = self.norm("space", z1)?;
        let h = self.affine("feed_in", z)?;
        let h = element::gelu(&mut self.tape, "channel FFN", &Full, h)?;
        let h = self.affine("feed_out", h)?;
        let z = self.add(z1, h)?;
        let update = self.affine("interaction", z)?;
        self.gated("interaction.gate", update)
    }
    fn exchange(&mut self, name: &str, x: NodeId, n: usize) -> Result<NodeId> {
        if self.config.interaction == Interaction::Local {
            return Ok(x);
        }
        let h = self.norm(name, x)?;
        let q = self.affine(&format!("{name}.q"), h)?;
        let k = self.affine(&format!("{name}.k"), h)?;
        let y = match self.config.interaction {
            Interaction::Cra { .. } if n == STREAMS => {
                let q = element::sigmoid(&mut self.tape, "carry read", &Full, q)?;
                let k = element::sigmoid(&mut self.tape, "carry write", &Full, k)?;
                mix::mix(
                    &mut self.tape,
                    Mixer::Carry {
                        groups: 4,
                        slots: 0,
                    },
                    n,
                    [q, k, h],
                    None,
                    &[],
                    None,
                )?
            }
            Interaction::Cra { slots } => self.read_slots(q, k, h, slots)?,
            Interaction::Transformer => {
                let v = self.affine(&format!("{name}.v"), h)?;
                self.attention(q, k, v, n)?
            }
            Interaction::Local => unreachable!(),
        };
        let update = self.affine(&format!("{name}.out"), y)?;
        self.add(x, update)
    }
    fn read_slots(&mut self, q: NodeId, k: NodeId, x: NodeId, slots: usize) -> Result<NodeId> {
        let n = self.config.space.rows();
        let batch = self.rows / n;
        let d = self.config.width;
        let q = element::softmax(&mut self.tape, "spatial query", &Full, q)?;
        let q = self.view(q, vec![batch, n, slots])?;
        let bank = workspace::observed(&mut self.tape, k, x, n)?;
        let bank = self.view(bank, vec![batch, slots, d])?;
        let read = matmul(&mut self.tape, "shared slot reads", &Full, q, bank)?;
        self.view(read, vec![self.rows, d])
    }
    fn heads(&mut self, x: NodeId, n: usize, transpose: bool) -> Result<NodeId> {
        let batch = self.tape.node_shape(x)[0] / n;
        let x = self.view(x, vec![batch, n, 2, self.config.width / 2])?;
        let perm = if transpose {
            vec![0, 2, 3, 1]
        } else {
            vec![0, 2, 1, 3]
        };
        ops_index::permute(&mut self.tape, "split heads", &Full, x, perm)
    }
    fn attention(&mut self, q: NodeId, k: NodeId, v: NodeId, n: usize) -> Result<NodeId> {
        let d = self.config.width;
        let rows = self.tape.node_shape(q)[0];
        let q = self.heads(q, n, false)?;
        let k = self.heads(k, n, true)?;
        let v = self.heads(v, n, false)?;
        let scores = matmul(&mut self.tape, "attention", &Full, q, k)?;
        let scores = element::scale(
            &mut self.tape,
            "scaled attention",
            &Full,
            scores,
            math::inv_sqrt(d / 2),
        )?;
        let scores = self.view(scores, vec![rows * 2, n])?;
        let probs = element::softmax(&mut self.tape, "attention probabilities", &Full, scores)?;
        let probs = self.view(probs, vec![rows / n, 2, n, n])?;
        let y = matmul(&mut self.tape, "dense attention read", &Full, probs, v)?;
        let y = ops_index::permute(&mut self.tape, "combine heads", &Full, y, vec![0, 2, 1, 3])?;
        self.view(y, vec![rows, d])
    }

    fn phase(&mut self, descriptors: Vec<f64>, coeff: Vec<f64>) -> Result<NodeId> {
        let count = self.rows * PHASE;
        let x = self.tape.constant(vec![count, 6], descriptors)?;
        let z = self.affine("phase_in", x)?;
        let z = element::gelu(&mut self.tape, "phase feature", &Full, z)?;
        let z = self.affine("phase_out", z)?;
        let z = element::tanh(&mut self.tape, "bounded gain", &Full, z)?;
        let delta = element::scale(&mut self.tape, "gain radius", &Full, z, 0.1)?;
        let mut block = Vec::with_capacity(count * 4);
        for c in coeff.chunks_exact(2) {
            block.extend([c[0], -c[1], c[1], c[0]]);
        }
        let op = self.tape.constant(vec![count, 2, 2], block)?;
        let dz = self.view(delta, vec![count, 2, 1])?;
        let dc = matmul(&mut self.tape, "complex gain", &Full, op, dz)?;
        let dc = self.view(dc, vec![self.rows, 2 * PHASE])?;
        let c = self.tape.constant(vec![self.rows, 2 * PHASE], coeff)?;
        let adjusted = self.add(c, dc)?;
        let basis = self
            .tape
            .constant(vec![H, 2 * PHASE], frequency::future().to_vec())?;
        let raw = linear(
            &mut self.tape,
            "phase continuation",
            &Full,
            adjusted,
            basis,
            None,
        )?;
        if !self.config.encoder.compact() {
            return self.gated("phase.gate", raw);
        }
        // Initialize the temporal residual with the negative unmodulated
        // continuation. This leaves the strong fitted forecast intact at zero gain update.
        let initial = linear(&mut self.tape, "phase anchor", &Full, c, basis, None)?;
        let initial = element::scale(&mut self.tape, "fixed initial phase", &Full, initial, -0.05)?;
        let phase = self.gated("phase.gate", raw)?;
        self.add(initial, phase)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn data() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut rng = SplitMix64::new(23);
        let mut sample = |n| (0..n).map(|_| rng.uniform(0.9)).collect::<Vec<_>>();
        (sample(Z * HISTORY), sample(Z * H), sample(Z * H))
    }
    #[test]
    fn full_network_derivatives_across_arms() {
        let (x, base, grad) = data();
        for interaction in [
            Interaction::Cra { slots: 4 },
            Interaction::Transformer,
            Interaction::Local,
        ] {
            let cfg = NetworkConfig {
                encoder: Encoder::Compact,
                interaction,
                width: 8,
                phase: true,
                space: Space::Projection,
            };
            let mut m = Network::new(cfg, 1).unwrap();
            let derivatives = m
                .graph(&x, base.clone())
                .unwrap()
                .gradients(grad.clone())
                .unwrap();
            let value =
                |m: &Network| linalg::dot(&grad, m.graph(&x, base.clone()).unwrap().outputs());
            for (name, dx) in derivatives {
                let i = (0..dx.len())
                    .max_by(|&i, &j| dx[i].abs().total_cmp(&dx[j].abs()))
                    .unwrap();
                let saved = m.weights.tensor(&name).unwrap().data()[i];
                let eps = 1e-5;
                m.weights.tensor_mut(&name).unwrap().data_mut()[i] = saved + eps;
                let high = value(&m);
                m.weights.tensor_mut(&name).unwrap().data_mut()[i] = saved - eps;
                let low = value(&m);
                m.weights.tensor_mut(&name).unwrap().data_mut()[i] = saved;
                let fd = (high - low) / (2. * eps);
                assert!(
                    (fd - dx[i]).abs() < 2e-7 * (1. + dx[i].abs()),
                    "{interaction:?} {name} {i}: {} != {fd}",
                    dx[i]
                );
            }
        }
    }

    #[test]
    fn spatial_exchange_is_permutation_equivariant_and_examples_are_isolated() {
        let (x, base, _) = data();
        for interaction in [Interaction::Cra { slots: 4 }, Interaction::Transformer] {
            let m = Network::new(
                NetworkConfig {
                    encoder: Encoder::Compact,
                    interaction,
                    width: 8,
                    phase: true,
                    space: Space::Projection,
                },
                42,
            )
            .unwrap();
            let expected = m.graph(&x, base.clone()).unwrap().outputs().to_vec();
            let mut x2 = x
                .chunks_exact(HISTORY)
                .rev()
                .flatten()
                .copied()
                .collect::<Vec<_>>();
            x2.resize(x.len() * 2, 5.);
            let mut base2 = base
                .chunks_exact(H)
                .rev()
                .flatten()
                .copied()
                .collect::<Vec<_>>();
            base2.resize(base.len() * 2, 0.);
            let g = m.graph(&x2, base2).unwrap();
            let actual = g.outputs()[..Z * H].chunks_exact(H).rev().flatten();
            for (y, r) in actual.zip(expected) {
                assert!((y - r).abs() < 1e-12);
            }
        }
    }
}
