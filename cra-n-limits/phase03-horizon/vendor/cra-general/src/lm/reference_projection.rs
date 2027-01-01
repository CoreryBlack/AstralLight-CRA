//! Only built for reference group A. Original 02A shared readout.
use super::port_cell::{N, V, Z};
use crate::train::roles::Transition;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
fn ix(c: u8, id: u8, role: usize) -> usize {
    (c as usize * N + id as usize) * V + role
}
fn loc([c, a, b, s, _, t]: Transition) -> [usize; 4] {
    [ix(c, a, 0), ix(c, b, 1), ix(c, s, 2), ix(c, t, 3)]
}
fn value(w: &[f64], r: Transition) -> (f64, f64) {
    let [i, j, k, m] = loc(r);
    let z = w[i] + w[j] + w[k];
    (z, z + w[m])
}
#[derive(Default, Clone, Copy)]
struct Moments {
    n: usize,
    sum: f64,
    min: f64,
    max: f64,
}
impl Moments {
    fn push(&mut self, v: f64) {
        if self.n == 0 {
            self.min = v;
            self.max = v
        }
        self.n += 1;
        self.sum += v;
        self.min = self.min.min(v);
        self.max = self.max.max(v);
    }
    fn mean(self) -> f64 {
        self.sum / self.n.max(1) as f64
    }
}
/// Ratio of within-response variation to input variation, separately by
/// public context. The next-state message participates as a learned port.
pub fn scatter(w: &[f64], edges: &[Transition]) -> (f64, Vec<f64>) {
    let mut grad = vec![0.; w.len()];
    let mut zall = [Moments::default(); Z];
    let mut cls = [[Moments::default(); N]; Z];
    for &r in edges {
        let (z, v) = value(w, r);
        let c = r[0] as usize;
        zall[c].push(z);
        cls[c][r[4] as usize].push(v);
    }
    let mut within = [0.; Z];
    let mut total = [1e-14; Z];
    for &r in edges {
        let (z, v) = value(w, r);
        let c = r[0] as usize;
        within[c] += (v - cls[c][r[4] as usize].mean()).powi(2);
        total[c] += (z - zall[c].mean()).powi(2);
    }
    for &r in edges {
        let (z, v) = value(w, r);
        let c = r[0] as usize;
        let dv = 2. * (v - cls[c][r[4] as usize].mean()) / total[c] / Z as f64;
        let dz = 2. * (z - zall[c].mean()) * within[c] / total[c].powi(2) / Z as f64;
        let [i, j, k, n] = loc(r);
        for index in [i, j, k] {
            grad[index] += dv - dz;
        }
        grad[n] += dv;
    }
    (
        (0..Z).map(|c| within[c] / total[c]).sum::<f64>() / Z as f64,
        grad,
    )
}
/// Both heads are ordinary affine logits. Class identities are unordered.
/// The margin fit uses only observed classes and one-dimensional samples.
#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct LinearRead(pub BTreeMap<u8, [f64; 2]>);
impl LinearRead {
    fn fit(x: &BTreeMap<u8, Moments>, support: bool) -> Self {
        let mut sorted: Vec<_> = x.iter().collect();
        sorted.sort_by(|a, b| a.1.mean().total_cmp(&b.1.mean()));
        let mut map = BTreeMap::new();
        let mut b = 0.;
        for (i, (&id, m)) in sorted.iter().copied().enumerate() {
            let a = m.mean();
            if i > 0 {
                let p = sorted[i - 1].1;
                let middle = if support {
                    (p.max + m.min) * 0.5
                } else {
                    (p.mean() + a) * 0.5
                };
                b += (p.mean() - a) * middle;
            }
            map.insert(id, [a, b]);
        }
        Self(map)
    }
    fn class(&self, z: f64) -> u8 {
        let mut best = f64::NEG_INFINITY;
        let mut out = 0;
        for (&id, &[a, b]) in &self.0 {
            let v = a * z + b;
            if v > best {
                best = v;
                out = id;
            }
        }
        out
    }
}
#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct Readout {
    pub next: LinearRead,
    pub emit: LinearRead,
}
impl Readout {
    pub fn fit(w: &[f64], rows: &[Transition], ctx: u8) -> Self {
        let mut states = BTreeMap::<u8, Moments>::new();
        let mut outputs = BTreeMap::<u8, Moments>::new();
        for &r in rows.iter().filter(|r| r[0] == ctx) {
            let (z, v) = value(w, r);
            states.entry(r[5]).or_default().push(z);
            outputs.entry(r[4]).or_default().push(v);
        }
        Self {
            next: LinearRead::fit(&states, true),
            emit: LinearRead::fit(&outputs, false),
        }
    }
    pub fn tick(&self, w: &[f64], [c, l, r, s]: [u8; 4]) -> [u8; 2] {
        let (z, _) = value(w, [c, l, r, s, 0, 0]);
        let q = self.next.class(z);
        [self.emit.class(z + w[ix(c, q, 3)]), q]
    }
    pub fn params(&self) -> usize {
        2 * (self.next.0.len() + self.emit.0.len())
    }
}
