use crate::R;
use cra_general::{
    NativeCra,
    optim::AdamWConfig,
    train::{Trainer, native::ucb::Stream},
    transformer::{TrainableTransformer, TransformerConfig},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs;

#[derive(Serialize, Deserialize)]
struct Net {
    t: TrainableTransformer,
    c: usize,
    mem: Vec<[f64; 2]>,
}
impl Net {
    fn input(&self, x: f64) -> [f64; 7] {
        let mut a = [0.; 7];
        for (i, r) in self.mem.iter().rev().take(3).enumerate() {
            a[2 * i] = r[0] / 12.;
            a[2 * i + 1] = r[1] / 1024.;
        }
        a[6] = x / 12.;
        a
    }
    fn pred(&mut self, x: f64) -> f64 {
        self.t
            .continuous_step(self.c, &self.input(x), None)
            .unwrap()
            * 8.
    }
    fn fit(&mut self, a: &[f64], y: f64) {
        self.t
            .continuous_step(self.c, a, Some((y / 8., 0.001)))
            .unwrap();
    }
    fn remember(&mut self, x: f64, y: f64) {
        if self.mem.len() == 3 {
            self.mem.remove(0);
        }
        self.mem.push([x, y]);
    }
}
#[derive(Serialize, Deserialize)]
struct Standard(Net);
#[derive(Serialize, Deserialize)]
struct Icl(Net);
#[derive(Serialize, Deserialize)]
struct Ttt(Net);
#[derive(Serialize, Deserialize)]
struct Agent(Net, Vec<[f64; 3]>);
impl Agent {
    // Residual memory; the network still supplies the base prediction.
    fn pred(&mut self, x: f64) -> f64 {
        let y = self.0.pred(x);
        let mut z = 0.;
        let mut bias = 0.;
        for &[a, b, p] in &self.1 {
            let w = 1. / (1. + (a - x).powi(2));
            bias += w * (b - p);
            z += w;
        }
        y + bias / (0.01 + z)
    }
    fn choose(&mut self, q: &[f64]) -> (usize, Value) {
        let scores: Vec<_> = q
            .iter()
            .map(|&x| {
                let distance = self
                    .1
                    .iter()
                    .map(|r| (r[0] - x).abs())
                    .fold(f64::INFINITY, f64::min);
                distance + (self.pred(x) - self.0.pred(x)).abs().ln_1p()
            })
            .collect();
        let i = (0..q.len())
            .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
            .unwrap();
        (i, json!({"priority":scores}))
    }
}
#[derive(Serialize, Deserialize)]
struct Poly {
    b: [f64; 4],
    p: [[f64; 4]; 4],
    n: usize,
}
impl Poly {
    fn new(n: usize) -> Self {
        let mut a = Self {
            b: [0.; 4],
            p: [[0.; 4]; 4],
            n,
        };
        for i in 0..n {
            a.p[i][i] = 1e10;
        }
        a
    }
    fn feature(&self, x: f64) -> [f64; 4] {
        let z = x / 12.;
        [1., z, z * z, z * z * z]
    }
    fn pred(&self, x: f64) -> f64 {
        self.feature(x).iter().zip(self.b).map(|(x, y)| x * y).sum()
    }
    fn learn(&mut self, x: f64, y: f64) {
        let f = self.feature(x);
        let err = y - self.pred(x);
        let mut u = [0.; 4];
        for i in 0..self.n {
            for j in 0..self.n {
                u[i] += self.p[i][j] * f[j];
            }
        }
        let d = 1. + u.iter().zip(f).map(|(a, b)| a * b).sum::<f64>();
        assert!(d > 0.);
        for i in 0..self.n {
            self.b[i] += err * u[i] / d;
            for j in 0..self.n {
                self.p[i][j] -= u[i] * u[j] / d;
            }
        }
    }
}
struct Core(NativeCra, Stream);
struct Full(NativeCra, Stream);
enum Kind {
    A(Standard),
    B(Icl),
    C(Ttt),
    D(Agent),
    E(Core),
    F(Full),
    G([Poly; 3]),
}
use Kind::*;
pub struct Model(Kind);
#[derive(Serialize, Deserialize)]
enum Save {
    A(Standard),
    B(Icl),
    C(Ttt),
    D(Agent),
    E(Vec<u8>, Vec<u8>, Stream),
    F(Vec<u8>, Vec<u8>, Stream),
    G([Poly; 3]),
}
impl Model {
    pub fn init(a: char, seed: u64, c: usize) -> R<Self> {
        let g = match a {
            'A' | 'B' | 'C' | 'D' => {
                let t = TrainableTransformer::new(
                    TransformerConfig {
                        width: 32,
                        ffn_width: 29,
                        heads: 4,
                        layers: 1,
                        vocab_size: 30,
                        max_seq_len: 8,
                    },
                    seed,
                    AdamWConfig::new(0.9, 0.95, 1e-8, 0., 1.)?,
                )?;
                assert_eq!(t.parameter_count(), 8475);
                let n = Net { t, c, mem: vec![] };
                match a {
                    'A' => A(Standard(n)),
                    'B' => B(Icl(n)),
                    'C' => C(Ttt(n)),
                    _ => D(Agent(n, vec![])),
                }
            }
            'E' | 'F' => {
                let root = "../current/experiments/runs";
                let n = format!("{root}/cra-novelty-v1/final/N");
                let core =
                    Trainer::load_checkpoint(format!("{root}/cra-paired-v4/main/{seed}.ckpt"))?;
                let source = Trainer::load_checkpoint(format!("{n}/state-{seed}.ckpt"))?;
                let fold = serde_json::from_slice(&fs::read(format!("{n}/fold-{seed}.json"))?)?;
                let mut m = NativeCra::new(
                    core.model().clone(),
                    *core.config(),
                    &fold,
                    source.model(),
                    seed,
                )?;
                assert_eq!(
                    m.model()
                        .weights()
                        .iter()
                        .map(|(_, w)| w.numel())
                        .sum::<usize>(),
                    8478
                );
                let s = Stream::new(a == 'F', c)?;
                if a == 'F' {
                    m.ucb_archive(serde_json::from_slice(&fs::read(format!(
                        "{n}/archive-{seed}.json"
                    ))?)?);
                    F(Full(m, s))
                } else {
                    E(Core(m, s))
                }
            }
            'G' => G([Poly::new(2), Poly::new(3), Poly::new(4)]),
            _ => panic!("invalid arm"),
        };
        Ok(Self(g))
    }
    pub fn reset(&mut self) {
        match &mut self.0 {
            A(Standard(n)) | B(Icl(n)) | C(Ttt(n)) => n.mem.clear(),
            D(Agent(n, m)) => {
                n.mem.clear();
                m.clear()
            }
            E(Core(m, s)) | F(Full(m, s)) => m.ucb_reset(s).unwrap(),
            G(g) => *g = [Poly::new(2), Poly::new(3), Poly::new(4)],
        }
    }
    pub fn counts(&self) -> [usize; 5] {
        match &self.0 {
            E(Core(m, s)) | F(Full(m, s)) => m.ucb_counts(s),
            _ => [0; 5],
        }
    }
    pub fn external_bytes(&self) -> usize {
        match &self.0 {
            D(Agent(n, a)) => 16 * n.mem.len() + 24 * a.len(),
            A(Standard(n)) | B(Icl(n)) | C(Ttt(n)) => 16 * n.mem.len(),
            _ => 0,
        }
    }
    pub fn save(&self) -> Vec<u8> {
        let mut data = vec![];
        macro_rules! pack {
            ($id:expr,$obj:expr) => {{
                data.push($id);
                bincode::serialize_into(&mut data, $obj).unwrap()
            }};
        }
        match &self.0 {
            A(n) => pack!(0, n),
            B(n) => pack!(1, n),
            C(n) => pack!(2, n),
            D(n) => pack!(3, n),
            E(Core(m, s)) | F(Full(m, s)) => pack!(
                if matches!(self.0, E(_)) { 4 } else { 5 },
                &(m.snapshot().unwrap(), m.ucb_history().unwrap(), s)
            ),
            G(g) => pack!(6, g),
        }
        data
    }
    pub fn restore(data: &[u8]) -> R<Self> {
        let mut bytes = vec![data[0], 0, 0, 0];
        bytes.extend_from_slice(&data[1..]);
        Ok(Self(match bincode::deserialize(&bytes)? {
            Save::A(n) => A(n),
            Save::B(n) => B(n),
            Save::C(n) => C(n),
            Save::D(n) => D(n),
            Save::G(g) => G(g),
            Save::E(b, e, s) | Save::F(b, e, s) => {
                let mut m = NativeCra::restore(&b)?;
                m.ucb_restore(&e)?;
                if data[0] == 4 {
                    E(Core(m, s))
                } else {
                    F(Full(m, s))
                }
            }
        }))
    }
    pub fn choose(&mut self, q: &[f64]) -> (usize, Value) {
        match &mut self.0 {
            D(a) => a.choose(q),
            F(Full(m, s)) => m.ucb_choose(s, q).unwrap(),
            _ => (0, Value::Null),
        }
    }
    pub fn predict(&mut self, x: f64) -> (f64, Value) {
        match &mut self.0 {
            A(Standard(n)) | B(Icl(n)) | C(Ttt(n)) => (n.pred(x), Value::Null),
            D(a) => (a.pred(x), Value::Null),
            E(Core(m, s)) | F(Full(m, s)) => {
                let (p, g) = m.ucb_predict(s, x).unwrap();
                (p, json!({"graph":g}))
            }
            G(g) => (g[2].pred(x), json!([g[0].pred(x), g[1].pred(x)])),
        }
    }
    pub fn learn(&mut self, x: f64, y: f64, warm: bool) -> (usize, usize, Value) {
        if warm && let A(Standard(n)) | B(Icl(n)) | C(Ttt(n)) | D(Agent(n, _)) = &mut self.0 {
            n.fit(&n.input(x), y);
            n.remember(x, y);
            return (1, 0, Value::Null);
        }
        match &mut self.0 {
            A(Standard(n)) => {
                n.fit(&n.input(x), y);
                n.remember(x, y);
                (1, 0, Value::Null)
            }
            B(Icl(n)) => {
                n.remember(x, y);
                (0, 0, Value::Null)
            }
            C(Ttt(n)) => {
                let v = n.input(x);
                for _ in 0..3 {
                    n.fit(&v, y)
                }
                n.remember(x, y);
                (3, 0, Value::Null)
            }
            D(Agent(n, a)) => {
                let p = n.pred(x);
                a.push([x, y, p]);
                n.remember(x, y);
                (0, 0, Value::Null)
            }
            E(Core(m, s)) | F(Full(m, s)) => (0, 1, m.ucb_learn(s, x, y).unwrap()),
            G(g) => {
                for b in g {
                    b.learn(x, y)
                }
                (0, 3, Value::Null)
            }
        }
    }
}

impl Model {
    pub fn from_standard(m: Model, arm: char) -> Self {
        let A(Standard(t)) = m.0 else { panic!() };
        Self(match arm {
            'B' => B(Icl(t)),
            'C' => C(Ttt(t)),
            'D' => D(Agent(t, vec![])),
            _ => panic!(),
        })
    }
}
impl Model {
    pub fn parameters(&self) -> String {
        use crate::hash;
        match &self.0 {
            A(Standard(n)) | B(Icl(n)) | C(Ttt(n)) | D(Agent(n, _)) => {
                hash(&bincode::serialize(n.t.parameters()).unwrap())
            }
            E(Core(m, _)) | F(Full(m, _)) => {
                let v = m
                    .model()
                    .weights()
                    .iter()
                    .flat_map(|(_, t)| t.data().iter().flat_map(|z| z.to_le_bytes()))
                    .collect::<Vec<_>>();
                hash(&v)
            }
            G(g) => hash(&bincode::serialize(&g.iter().map(|b| b.b).collect::<Vec<_>>()).unwrap()),
        }
    }
}
