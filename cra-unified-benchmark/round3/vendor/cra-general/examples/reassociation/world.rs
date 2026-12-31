//! The world alone knows these coordinates. Every seed uses an orthogonal
//! change of basis. Each prior event demonstrates just one transformation.
use cra_general::{
    Result, Tensor,
    core::{Batch, GeneralCra, evolution::Discovery},
    rng::SplitMix64,
};
pub const D: usize = 24;
pub type X = [f64; D];
pub const OBS: [(f64, f64); 4] = [(0.6, 0.9), (0.6, 0.1), (-0.7, -0.82), (0.85, -0.31)];

fn input(x: f64, v: f64) -> X {
    let mut t = [0.; D];
    t[0] = 1.;
    t[1] = x;
    t[2] = v;
    t
}
fn s(i: usize, t: f64) -> X {
    let mut v = [0.; D];
    v[i] = 1.;
    v[i + 1] = t;
    v
}
fn cues(t: X, start: usize, len: usize) -> Vec<X> {
    let mut xs = vec![t];
    for j in start..start + len {
        xs.push(s(j, 0.))
    }
    xs
}
pub fn batch(xs: &[X]) -> Batch {
    Batch::new(
        Tensor::from_vec(vec![1, xs.len(), D], xs.concat()).unwrap(),
        None,
    )
}
fn left(x: f64, v: f64) -> f64 {
    0.7 * x + 0.68 * v
}
fn right(x: f64, v: f64) -> f64 {
    0.68 * x - 0.7 * v
}

pub struct World {
    pub seed: u64,
    basis: [X; D],
}
impl World {
    pub fn new(seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed ^ 0x234e_e9a4);
        let mut basis = [[0.; D]; D];
        for i in 0..D {
            let mut row: X = std::array::from_fn(|_| rng.uniform(1.));
            for prev in &basis[..i] {
                let p: f64 = prev.iter().zip(row).map(|(x, y)| x * y).sum();
                for (x, y) in row.iter_mut().zip(prev) {
                    *x -= p * y;
                }
            }
            let n = row.iter().map(|x| x * x).sum::<f64>().sqrt();
            basis[i] = row.map(|x| x / n);
        }
        Self { seed, basis }
    }
    fn encode(&self, x: X) -> X {
        std::array::from_fn(|j| {
            x.iter()
                .enumerate()
                .map(|(i, v)| v * self.basis[i][j])
                .sum()
        })
    }
    pub fn query(&self, x: f64, v: f64) -> Vec<X> {
        cues(input(x, v), 8, 5)
            .into_iter()
            .map(|a| self.encode(a))
            .collect()
    }
    pub fn continuation(&self, x: f64, v: f64, scale: f64) -> (Vec<X>, X) {
        let mut xs = self.query(x, v);
        let (tail, y) = self.old(scale * left(x, v) * right(x, v), 0.)[2].clone();
        xs.extend_from_slice(&tail[1..]);
        (xs, y)
    }
    pub fn original(&self, x: f64) -> X {
        self.encode(input(-0.63 * x, 0.))
    }
    pub fn goal(&self, x: f64, v: f64, scale: f64) -> X {
        self.encode(input(scale * left(x, v) * right(x, v), 0.))
    }
    pub fn old(&self, x: f64, v: f64) -> [(Vec<X>, X); 5] {
        [
            (cues(input(x, v), 8, 2), input(-0.9 * x, 0.)),
            (cues(input(x, v), 10, 3), input(0.7 * x, 0.)),
            (cues(input(x, v), 13, 4), s(3, left(x, v))),
            (cues(input(x, v), 17, 6), s(5, right(x, v))),
            (vec![s(3, x), s(5, v)], input(x * v, 0.)),
        ]
        .map(|(xs, y)| {
            (
                xs.into_iter().map(|a| self.encode(a)).collect(),
                self.encode(y),
            )
        })
    }
    pub fn empty(&self) -> Result<GeneralCra> {
        GeneralCra::fresh(D, 28, 12, self.seed)
    }
    pub fn individual(&self, policy: Discovery, omit: Option<usize>) -> Result<GeneralCra> {
        let mut m = self.empty()?;
        m.set_discovery(policy)?;
        for j in 0..25 {
            let i = j * 7 % 25;
            let (x, v) = ((i % 5) as f64 * 0.55 - 1.1, (i / 5) as f64 * 0.55 - 1.1);
            for (k, (xs, y)) in self.old(x, v).into_iter().enumerate() {
                if omit == Some(k) {
                    continue;
                }
                let f = m.forward(&batch(&xs), true)?;
                m.observe(f, &y)?;
            }
        }
        Ok(m)
    }
}
pub fn correct(y: &[f64], expected: &X) -> bool {
    y.iter()
        .zip(expected)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt()
        < 0.04
}
