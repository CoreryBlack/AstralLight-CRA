//! All three encoders receive exactly the same gradient from the selected neural circuit.
use super::network::Residual;
use super::*;
use crate::lm::attention::{Attention, Routing};
use crate::{
    optim::AdamWConfig,
    rng::SplitMix64,
    transformer::{TrainableTransformer, TransformerConfig},
};
type Weights = BTreeMap<String, Vec<f64>>;
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Family {
    Cra,
    Transformer,
    Gru,
    Single,
    Heads,
    Residual,
    Fusion,
    Fixed,
    Random,
    Mean,
    Mlp,
    Context,
    Block,
    MeanBlock,
    Keyed,
    Prior,
}
impl Family {
    pub fn mode(self, seed: u64) -> WorkingMode {
        let spec = match self {
            Self::Keyed => return WorkingMode::Keyed(Attention::content(4)),
            Self::Prior => return WorkingMode::Prior(Attention::content(4)),
            Self::Mlp => return WorkingMode::FeedForward,
            Self::Context => return WorkingMode::Contextual(Attention::content(4)),
            Self::Block => return WorkingMode::Block(Attention::content(4)),
            Self::MeanBlock => {
                return WorkingMode::Block(Attention {
                    heads: 4,
                    routing: Routing::Uniform,
                });
            }
            Self::Single => Attention::content(1),
            Self::Heads | Self::Fusion => Attention::content(4),
            Self::Fixed | Self::Mean => Attention {
                heads: 4,
                routing: Routing::Uniform,
            },
            Self::Random => Attention {
                heads: 4,
                routing: Routing::Random(seed),
            },
            _ => return WorkingMode::Adaptive,
        };
        WorkingMode::Attentive(spec)
    }
    pub fn residual(self, seed: u64) -> Residual {
        match self {
            Self::Residual | Self::Fusion => Residual::Content,
            Self::Fixed => Residual::Fixed,
            Self::Random => Residual::Random(seed ^ 0x73dae),
            _ => Residual::Off,
        }
    }
    pub fn heads(self) -> usize {
        match self.mode(0) {
            WorkingMode::Attentive(a)
            | WorkingMode::Contextual(a)
            | WorkingMode::Block(a)
            | WorkingMode::Keyed(a)
            | WorkingMode::Prior(a) => a.heads,
            _ => 0,
        }
    }
}

pub enum Encoder {
    Cra(Box<Trainer>, Family, u64),
    Transformer(Box<TrainableTransformer>),
    Gru(Box<Gru>),
}
impl Encoder {
    pub fn new(f: Family, seed: u64) -> Self {
        let e = match f {
            Family::Transformer => Self::Transformer(Box::new(
                TrainableTransformer::new(
                    TransformerConfig {
                        vocab_size: V,
                        max_seq_len: 3,
                        width: 12,
                        heads: 3,
                        ffn_width: 43,
                        layers: 1,
                    },
                    seed,
                    AdamWConfig::new(0.9, 0.95, 1e-8, 0., 1.).unwrap(),
                )
                .unwrap(),
            )),
            Family::Gru => Self::Gru(Box::new(Gru::new(seed))),
            kind => Self::Cra(
                Box::new(fresh(seed)),
                kind,
                if kind == Family::Random { seed } else { 0 },
            ),
        };
        assert!(e.weights().values().map(Vec::len).sum::<usize>() <= 2175);
        e
    }
    pub fn routing_key(&self) -> u64 {
        if let Self::Cra(_, _, k) = self { *k } else { 0 }
    }
    pub fn family(&self) -> Family {
        match self {
            Self::Cra(_, f, _) => *f,
            Self::Transformer(_) => Family::Transformer,
            Self::Gru(_) => Family::Gru,
        }
    }
    pub fn weights(&self) -> Weights {
        match self {
            Self::Cra(t, ..) => t
                .model()
                .weights()
                .iter()
                .map(|(k, x)| (k.to_string(), x.data().to_vec()))
                .collect(),
            Self::Transformer(t) => t.parameters().clone(),
            Self::Gru(t) => BTreeMap::from([("gru".into(), t.p.clone())]),
        }
    }
    pub fn import(&mut self, w: &Weights) {
        match self {
            Self::Cra(t, ..) => t.import_ports(w).unwrap(),
            Self::Transformer(t) => t.import_ports(w.clone()).unwrap(),
            Self::Gru(t) => t.p.copy_from_slice(&w["gru"]),
        }
    }
    pub fn state(&self) -> Vec<u8> {
        match self {
            Self::Cra(t, ..) => {
                let mut buf = vec![];
                t.write_buffer(&mut buf).unwrap();
                buf
            }
            Self::Transformer(t) => bincode::serialize(t).unwrap(),
            Self::Gru(t) => bincode::serialize(t).unwrap(),
        }
    }
    pub fn signals(&self) -> Vec<f64> {
        match self {
            Self::Cra(t, f, k) => t.model().port_signals(f.mode(*k)).unwrap(),
            Self::Transformer(t) => signal::atoms()
                .iter()
                .flat_map(|r| t.predict(r, r.len() - 1).unwrap())
                .collect(),
            Self::Gru(t) => t.forward().0,
        }
    }
    pub fn update<F: FnOnce(&[f64]) -> (f64, Vec<f64>)>(
        &mut self,
        lr: f64,
        f: F,
    ) -> crate::Result<f64> {
        match self {
            Self::Cra(t, kind, k) => {
                t.update_events_with(&signal::events(&signal::atoms())?, kind.mode(*k), lr, f)
            }
            Self::Transformer(t) => t.update_with(&signal::atoms(), lr, f),
            Self::Gru(t) => {
                let (out, tapes) = t.forward();
                let (loss, d) = f(&out);
                let g = t.backward(&tapes, &d);
                t.adam(lr, g);
                Ok(loss)
            }
        }
    }
}
const D: usize = 12;
const H: usize = 18;
const L: usize = 1 + D + H;
const A: usize = V * D;
const O: usize = A + 3 * H * L;
const P: usize = O + V * (H + 1);
type VecH = [f64; H];
#[derive(Serialize, Deserialize)]
pub struct Gru {
    p: Vec<f64>,
    m: Vec<f64>,
    v: Vec<f64>,
    age: i32,
}
#[derive(Default)]
struct Step {
    x: usize,
    last: VecH,
    r: VecH,
    z: VecH,
    n: VecH,
    h: VecH,
}
fn sigmoid(v: f64) -> f64 {
    1. / (1. + (-v).exp())
}
impl Gru {
    fn new(seed: u64) -> Self {
        let mut r = SplitMix64::new(seed);
        let p = (0..P)
            .map(|i| {
                if i < A {
                    r.uniform(0.35)
                } else if i < O && (i - A) % L == 0 || i >= O && (i - O) % (H + 1) == 0 {
                    0.
                } else {
                    r.uniform(0.32)
                }
            })
            .collect();
        Self {
            p,
            m: vec![0.; P],
            v: vec![0.; P],
            age: 0,
        }
    }
    fn forward(&self) -> (Vec<f64>, Vec<Vec<Step>>) {
        let mut out = vec![];
        let mut tapes = vec![];
        for ids in signal::atoms() {
            let mut h = [0.; H];
            let mut tape = vec![];
            for x in ids {
                let mut s = Step {
                    x,
                    last: h,
                    ..Default::default()
                };
                for k in 0..3 {
                    for i in 0..H {
                        let b = A + (k * H + i) * L;
                        let mut a = self.p[b];
                        for j in 0..D {
                            a += self.p[b + 1 + j] * self.p[x * D + j];
                        }
                        for j in 0..H {
                            a += self.p[b + 1 + D + j] * h[j] * if k == 2 { s.r[j] } else { 1. };
                        }
                        match k {
                            0 => s.r[i] = sigmoid(a),
                            1 => s.z[i] = sigmoid(a),
                            _ => {
                                s.n[i] = a.tanh();
                                s.h[i] = h[i] * s.z[i] + s.n[i] * (1. - s.z[i]);
                            }
                        }
                    }
                }
                h = s.h;
                tape.push(s);
            }
            for i in 0..V {
                let b = O + i * (H + 1);
                let mut a = self.p[b];
                for j in 0..H {
                    a += self.p[b + 1 + j] * h[j];
                }
                out.push(a);
            }
            tapes.push(tape);
        }
        (out, tapes)
    }
    fn backward(&self, tapes: &[Vec<Step>], d: &[f64]) -> Vec<f64> {
        assert_eq!(d.len(), tapes.len() * V);
        let mut g = vec![0.; P];
        for (steps, dy) in tapes.iter().zip(d.chunks_exact(V)) {
            let mut dh = [0.; H];
            for i in 0..V {
                let b = O + i * (H + 1);
                g[b] += dy[i];
                for j in 0..H {
                    g[b + 1 + j] += dy[i] * steps.last().unwrap().h[j];
                    dh[j] += dy[i] * self.p[b + 1 + j];
                }
            }
            for s in steps.iter().rev() {
                let mut prev: VecH = std::array::from_fn(|j| dh[j] * s.z[j]);
                let mut dr = [0.; H];
                for k in (0..3).rev() {
                    for i in 0..H {
                        let v = match k {
                            2 => dh[i] * (1. - s.z[i]) * (1. - s.n[i] * s.n[i]),
                            1 => dh[i] * (s.last[i] - s.n[i]) * s.z[i] * (1. - s.z[i]),
                            _ => dr[i] * s.r[i] * (1. - s.r[i]),
                        };
                        let b = A + (k * H + i) * L;
                        g[b] += v;
                        for j in 0..D {
                            g[b + 1 + j] += v * self.p[s.x * D + j];
                            g[s.x * D + j] += v * self.p[b + 1 + j];
                        }
                        for j in 0..H {
                            let w = b + 1 + D + j;
                            let q = if k == 2 { s.r[j] } else { 1. };
                            g[w] += v * q * s.last[j];
                            prev[j] += v * q * self.p[w];
                            if k == 2 {
                                dr[j] += v * s.last[j] * self.p[w];
                            }
                        }
                    }
                }
                dh = prev;
            }
        }
        g
    }
    fn adam(&mut self, lr: f64, g: Vec<f64>) {
        self.age += 1;
        let norm = g.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.);
        let a = 1. - 0.9f64.powi(self.age);
        let b = 1. - 0.95f64.powi(self.age);
        for (i, x) in g.into_iter().enumerate() {
            let v = x / norm;
            self.m[i] = 0.9 * self.m[i] + 0.1 * v;
            self.v[i] = 0.95 * self.v[i] + 0.05 * v * v;
            self.p[i] -= lr * (self.m[i] / a) / ((self.v[i] / b).sqrt() + 1e-8);
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gru_difference() {
        let mut g = Gru::new(7);
        let (z, t) = g.forward();
        let d: Vec<_> = (0..z.len()).map(|i| (i as f64).sin()).collect();
        let grad = g.backward(&t, &d);
        let f = |g: &Gru| {
            g.forward()
                .0
                .iter()
                .zip(&d)
                .map(|(x, y)| x * y)
                .sum::<f64>()
        };
        for i in 0..P {
            let v = g.p[i];
            g.p[i] = v + 1e-5;
            let a = f(&g);
            g.p[i] = v - 1e-5;
            let b = f(&g);
            g.p[i] = v;
            assert!(((a - b) / 2e-5 - grad[i]).abs() < 1e-7, "index {}", i);
        }
    }
    #[test]
    fn gradients_and_snapshots() {
        for family in [
            Family::Cra,
            Family::Transformer,
            Family::Gru,
            Family::Single,
            Family::Heads,
            Family::Fusion,
            Family::Residual,
            Family::Random,
            Family::Fixed,
            Family::Mean,
            Family::Mlp,
            Family::Context,
            Family::Block,
            Family::MeanBlock,
            Family::Keyed,
            Family::Prior,
        ] {
            let mut m = Encoder::new(family, 71);
            let first = m.signals();
            m.update(0.003, |v| {
                assert_eq!(first, v);
                (1., v.to_vec())
            })
            .unwrap();
            let mut restored =
                Encoder::new(family, if family == Family::Random { 71 } else { 911 });
            restored.import(&m.weights());
            assert_ne!(m.signals(), first);
            assert_eq!(m.signals(), restored.signals());
        }
    }
}

impl Encoder {
    pub(super) fn restored_prior(bytes: &[u8]) -> crate::Result<Self> {
        Ok(Self::Cra(Box::new(Trainer::read_buffer(bytes)?), Family::Prior, 0))
    }
    pub fn clock(&self) -> u64 {
        let Self::Cra(t,..) = self else {unreachable!()};
        t.step_count()
    }
}

impl Encoder{
    pub(super) fn trainer(&mut self)->&mut Trainer{
        let Self::Cra(t,Family::Prior,0)=self else {unreachable!()};
        t
    }
}
