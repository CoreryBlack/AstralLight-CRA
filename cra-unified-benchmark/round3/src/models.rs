use crate::R;
use cra_general::{
    NativeCra,
    train::native::ucb::{Life, Stream},
    transformer::TrainableTransformer,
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
#[derive(Serialize, Deserialize)]
struct Standard(Net);
#[derive(Serialize, Deserialize)]
struct Icl(Net);
#[derive(Serialize, Deserialize)]
struct Ttt(Net);
#[derive(Serialize, Deserialize)]
struct Agent(Net, Vec<[f64; 3]>);
#[derive(Serialize, Deserialize)]
struct Poly {
    b: [f64; 10],
    p: [[f64; 10]; 10],
    n: usize,
}
impl Poly {
    fn new(n: usize) -> Self {
        let mut a = Self {
            b: [0.; 10],
            p: [[0.; 10]; 10],
            n,
        };
        for i in 0..n {
            a.p[i][i] = 1e10;
        }
        a
    }
    fn feature(&self, x: &[f64]) -> [f64; 10] {
        let z = x[0] / 12.;
        let w = x.get(1).copied().unwrap_or(0.) / 12.;
        [
            1.,
            z,
            w,
            z * z,
            z * w,
            w * w,
            z * z * z,
            z * z * w,
            z * w * w,
            w * w * w,
        ]
    }
    fn pred(&self, x: &[f64]) -> f64 {
        self.feature(x).iter().zip(self.b).map(|(x, y)| x * y).sum()
    }
    fn learn(&mut self, x: &[f64], y: f64) {
        let f = self.feature(x);
        let err = y - self.pred(x);
        let mut u = [0.; 10];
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
use crate::*;
#[derive(Serialize, Deserialize)]
struct OldPoly {
    b: [f64; 4],
    p: [[f64; 4]; 4],
    n: usize,
}
#[derive(Serialize, Deserialize)]
enum Save {
    A(Standard),
    B(Icl),
    C(Ttt),
    D(Agent),
    E(Vec<u8>, Vec<u8>, Stream),
    F(Vec<u8>, Vec<u8>, Stream),
    G([OldPoly; 3]),
}
#[derive(Serialize, Deserialize)]
enum Store {
    Neural(TrainableTransformer, Vec<Vec<[f64; 4]>>),
    Cra(Vec<u8>, Vec<u8>, Life),
    Explicit(Vec<[Poly; 3]>),
}
pub struct Model(pub char, Option<NativeCra>, Store);
fn input(mem: &[[f64; 4]], x: &[f64]) -> Vec<f64> {
    let w = x.len() + 1;
    let mut a = vec![0.; (7 - x.len()) / w * w + x.len()];
    for (i, r) in mem.iter().rev().take(a.len() / w).enumerate() {
        for j in 0..x.len() {
            a[i * w + j] = r[j] / 12.;
        }
        a[i * w + x.len()] = r[2] / 1024.;
    }
    let k = a.len() - x.len();
    for j in 0..x.len() {
        a[k + j] = x[j] / 12.;
    }
    a
}
fn d(r: &[f64; 4], x: &[f64]) -> f64 {
    x.iter().zip(r).map(|(a, b)| (a - b).powi(2)).sum()
}
impl Model {
    pub fn new(seed: u64, a: char, mode: &str) -> R<Self> {
        let dir = format!("../round1/run01/{seed}-1-{a}");
        let data = fs::read(format!("{dir}/prepared.bin"))?;
        let meta: Value = serde_json::from_slice(&fs::read(format!("{dir}/train.json"))?)?;
        assert_eq!(hash(&data), meta["prepared"]["sha"]);
        assert!(meta["total"].as_u64().unwrap() <= config().warm);
        let mut bytes = vec![data[0], 0, 0, 0];
        bytes.extend_from_slice(&data[1..]);
        let store = match bincode::deserialize(&bytes)? {
            Save::A(Standard(n)) | Save::B(Icl(n)) | Save::C(Ttt(n)) | Save::D(Agent(n, _)) => {
                assert!(n.mem.is_empty());
                Store::Neural(n.t, vec![vec![]; 5])
            }
            Save::E(b, h, s) | Save::F(b, h, s) => Store::Cra(
                b,
                h,
                Life::new(
                    s,
                    mode != "no_reuse",
                    mode != "no_history",
                    mode != "static",
                )?,
            ),
            Save::G(_) => Store::Explicit(
                (0..5)
                    .map(|_| [Poly::new(3), Poly::new(6), Poly::new(10)])
                    .collect(),
            ),
        };
        Self::open(a, store)
    }
    fn open(a: char, mut st: Store) -> R<Self> {
        let mut n = None;
        if let Store::Cra(b, h, _) = &mut st {
            let mut m = NativeCra::restore(b)?;
            m.ucb_restore(h)?;
            b.clear();
            h.clear();
            n = Some(m)
        }
        Ok(Self(a, n, st))
    }
    pub fn restore(b: &[u8]) -> R<Self> {
        let (a, s) = bincode::deserialize(b)?;
        Self::open(a, s)
    }
    pub fn save(&mut self) -> Vec<u8> {
        if let Store::Cra(b, h, _) = &mut self.2 {
            let m = self.1.as_ref().unwrap();
            *b = m.snapshot().unwrap();
            *h = m.ucb_history().unwrap();
        }
        let v = bincode::serialize(&(self.0, &self.2)).unwrap();
        if let Store::Cra(b, h, _) = &mut self.2 {
            b.clear();
            h.clear();
        }
        v
    }
    pub fn info(&self) -> ([usize; 5], usize) {
        match &self.2 {
            Store::Cra(_, _, l) => (self.1.as_ref().unwrap().life_counts(l), 0),
            Store::Neural(_, m) => ([0; 5], 32 * m.iter().map(Vec::len).sum::<usize>()),
            _ => ([0; 5], 0),
        }
    }
    pub fn predict(&mut self, c: usize, x: &[f64], off: bool) -> (f64, bool) {
        match &mut self.2 {
            Store::Cra(_, _, l) => self.1.as_ref().unwrap().life_predict(l, c, x, off).unwrap(),
            Store::Explicit(p) => (p[c][2].pred(x), false),
            Store::Neural(t, m) => {
                let mut p = t.continuous_step(c, &input(&m[c], x), None).unwrap() * 8.;
                if self.0 == 'D' {
                    let (mut b, mut z) = (0., 0.01);
                    for r in &m[c] {
                        let w = 1. / (1. + d(r, x));
                        b += w * (r[2] - r[3]);
                        z += w;
                    }
                    p += b / z;
                }
                (p, false)
            }
        }
    }
    pub fn choose(&mut self, c: usize, dim: usize, q: &[[f64; 2]]) -> (usize, Value) {
        match &mut self.2 {
            Store::Cra(_, _, l) => self.1.as_ref().unwrap().life_choose(l, c, q).unwrap(),
            Store::Neural(t, m) if self.0 == 'D' => {
                let scores: Vec<_> = q
                    .iter()
                    .map(|v| {
                        let x = &v[..dim];
                        let mut dist = f64::INFINITY;
                        let (mut b, mut z) = (0., 0.01);
                        let _ = t.continuous_step(c, &input(&m[c], x), None).unwrap();
                        for r in &m[c] {
                            let delta = d(r, x);
                            dist = dist.min(delta.sqrt());
                            let w = 1. / (1. + delta);
                            b += w * (r[2] - r[3]);
                            z += w;
                        }
                        dist + (b / z).abs().ln_1p()
                    })
                    .collect();
                (
                    (0..q.len())
                        .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
                        .unwrap(),
                    json!(scores),
                )
            }
            _ => (0, Value::Null),
        }
    }
    pub fn recall(&self, c: usize, i: usize) -> [f64; 3] {
        let Store::Cra(_, _, l) = &self.2 else {
            panic!()
        };
        l.recall(c, i)
    }
    pub fn learn(&mut self, c: usize, x: &[f64], y: f64) -> Value {
        match &mut self.2 {
            Store::Cra(_, _, l) => self.1.as_mut().unwrap().life_learn(l, c, x, y).unwrap(),
            Store::Explicit(p) => {
                for b in &mut p[c] {
                    b.learn(x, y)
                }
                json!([p[c][0].pred(x), p[c][1].pred(x)])
            }
            Store::Neural(t, m) => {
                let v = input(&m[c], x);
                let p = if self.0 == 'D' {
                    t.continuous_step(c, &v, None).unwrap() * 8.
                } else {
                    0.
                };
                for _ in 0..match self.0 {
                    'A' => 1,
                    'C' => 3,
                    _ => 0,
                } {
                    t.continuous_step(c, &v, Some((y / 8., 0.001))).unwrap();
                }
                if self.0 != 'D' && m[c].len() == (7 - x.len()) / (1 + x.len()) {
                    m[c].remove(0);
                }
                m[c].push([x[0], x.get(1).copied().unwrap_or(0.), y, p]);
                Value::Null
            }
        }
    }
}

impl Model {
    pub fn start(data: &[u8], mode: &str) -> R<Self> {
        let mut m = Self::restore(data)?;
        assert_eq!(data, m.save());
        match &mut m.2 {
            Store::Cra(_, _, l) => {
                m.1.as_ref()
                    .unwrap()
                    .extend_ports(l, mode == "static", mode != "isolated")
            }
            Store::Neural(_, v) => v.resize(7, vec![]),
            Store::Explicit(v) => {
                for _ in 5..7 {
                    v.push([Poly::new(3), Poly::new(6), Poly::new(10)])
                }
            }
        }
        Ok(m)
    }
}
impl Model {
    pub fn observe3(
        &mut self,
        c: usize,
        x: &[f64],
        y: f64,
        mode: &str,
        plan: &[[usize; 3]],
    ) -> Value {
        if let Store::Cra(_, _, l) = &mut self.2 {
            return self
                .1
                .as_mut()
                .unwrap()
                .trial(l, c, x, y, mode, plan)
                .unwrap();
        }
        self.learn(c, x, y)
    }
    pub fn ask(&mut self, q: &[[f64; 2]], ch: &[usize], mode: &str) -> (usize, Value) {
        if mode == "probe"
            && let Store::Cra(_, _, l) = &self.2
        {
            let v: Vec<_> = q
                .iter()
                .zip(ch)
                .map(|(x, &k)| {
                    let a = self.1.as_ref().unwrap().witnesses(l, k, x).unwrap();
                    let n = a.len();
                    let mut d = 0;
                    for i in 0..n {
                        for j in 0..i {
                            d += usize::from(a[i].1.round() != a[j].1.round())
                        }
                    }
                    d as f64 / (n * n).max(1) as f64
                })
                .collect();
            return (
                (0..q.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap(),
                json!(v),
            );
        }
        self.choose(5, 2, q)
    }
    pub fn answer(&mut self, c: usize, x: &[f64], mode: &str) -> (f64, bool, bool) {
        if mode == "tree" && c >= 5 {
            return (self.tree(c, x).0, false, false);
        }
        let (p, g) = self.predict(c, x, false);
        let unknown = if matches!(mode, "probe" | "witness")
            && let Store::Cra(_, _, l) = &self.2
        {
            self.1.as_ref().unwrap().contested(l, c, x).unwrap()
        } else {
            false
        };
        (p, g, unknown)
    }
}
// Agent-only tree expansion: split residuals along a coordinate if SSE falls.
// Reconstructed on demand from its persisted experience.
fn leaf(v: Vec<&[f64; 4]>, x: &[f64]) -> (f64, Value) {
    let stats = |v: &Vec<&[f64; 4]>| {
        let p = v.iter().map(|r| r[2] - r[3]).sum::<f64>() / v.len() as f64;
        (p, v.iter().map(|r| (r[2] - r[3] - p).powi(2)).sum::<f64>())
    };
    let (p, mut score) = stats(&v);
    let mut best = None;
    for j in 0..2 {
        for r in &v {
            let cut = r[j];
            let (l, h): (Vec<_>, Vec<_>) = v.iter().copied().partition(|a| a[j] < cut);
            if l.is_empty() || h.is_empty() {
                continue;
            }
            let e = stats(&l).1 + stats(&h).1;
            if e < score {
                score = e;
                best = Some((j, cut, l, h));
            }
        }
    }
    if let Some((j, cut, l, h)) = best {
        let (a, b) = leaf(l, x);
        let (c, d) = leaf(h, x);
        (if x[j] < cut { a } else { c }, json!([j, cut, b, d]))
    } else {
        (p, json!(p))
    }
}
impl Model {
    pub fn tree(&mut self, c: usize, x: &[f64]) -> (f64, Value) {
        let Store::Neural(t, m) = &mut self.2 else {
            panic!()
        };
        let p = t.continuous_step(c, &input(&m[c], x), None).unwrap() * 8.;
        if m[c].is_empty() {
            return (p, Value::Null);
        }
        let (delta, tree) = leaf(m[c].iter().collect(), x);
        (p + delta, tree)
    }
}
