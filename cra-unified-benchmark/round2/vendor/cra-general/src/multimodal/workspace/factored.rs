//! Short sequences with many supervised rows. Compute the coefficient of
//! each visible value directly, without copying a [slots, width] bank
//! for every query. If B' = (1-g)B + g v, then
//!      q B' = ((1-g)q) B + dot(g, q) v.
//! Walk back from the query only to its own sequence boundary. The reverse
//! pass recomputes at most [time, slots] scalars for one query at a time.
use super::{Check, NodeId, Result, Saved, Tape, Vjp, accumulate};

#[derive(Debug)]
pub(crate) struct Factors {
    pub(super) gates: NodeId,
    pub(super) value: NodeId,
    pub(super) time: usize,
    pub(super) selected: Vec<u32>,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut sum = [0.; 4];
    let mut x = a.chunks_exact(4);
    let mut y = b.chunks_exact(4);
    for (x, y) in x.by_ref().zip(y.by_ref()) {
        for j in 0..4 {
            sum[j] += x[j] * y[j];
        }
    }
    sum.iter().sum::<f64>()
        + x.remainder()
            .iter()
            .zip(y.remainder())
            .map(|(a, b)| a * b)
            .sum::<f64>()
}

fn peel(q: &mut [f64], g: &[f64], v: &[f64], y: &mut [f64]) {
    let weight = dot(q, g);
    for (a, &w) in q.iter_mut().zip(g) {
        *a *= 1. - w;
    }
    for (z, &x) in y.iter_mut().zip(v) {
        *z += weight * x;
    }
}

impl Factors {
    pub(super) fn read(&self, tape: &mut Tape, query: NodeId) -> Result<NodeId> {
        let s = tape.node_shape(self.gates)[1];
        let d = tape.node_shape(self.value)[1];
        let g = tape.node_value(self.gates).data();
        let v = tape.node_value(self.value).data();
        let q = tape.node_value(query).data();
        let n = self.selected.len();
        debug_assert_eq!(q.len(), n * s);
        let shape = vec![n, d];
        let mut out = vec![0.; crate::tensor::numel(&shape)?];
        let mut r = vec![0.; s];
        for (a, &at) in self.selected.iter().enumerate() {
            let at = at as usize;
            r.copy_from_slice(&q[a * s..(a + 1) * s]);
            let y = &mut out[a * d..(a + 1) * d];
            for i in (at - at % self.time..at).rev() {
                peel(&mut r, &g[i * s..(i + 1) * s], &v[i * d..(i + 1) * d], y);
            }
        }
        tape.push(
            "factored causal read",
            &Check::Full,
            shape,
            out,
            Vjp::Workspace(Saved::Factored {
                bank: Self {
                    selected: self.selected.clone(),
                    ..*self
                },
                query,
            }),
        )
    }

    pub(super) fn backward(
        &self,
        tape: &Tape,
        query: NodeId,
        delta: &[f64],
        grads: &mut [Option<Vec<f64>>],
    ) {
        let s = tape.node_shape(self.gates)[1];
        let d = tape.node_shape(self.value)[1];
        let g = tape.node_value(self.gates).data();
        let v = tape.node_value(self.value).data();
        let q = tape.node_value(query).data();
        let mut dg = vec![0.; g.len()];
        let mut dv = vec![0.; v.len()];
        let mut dq = vec![0.; q.len()];
        let mut r = vec![0.; s];
        let mut trace = vec![0.; self.time * s];
        for (a, &at) in self.selected.iter().enumerate() {
            let at = at as usize;
            let start = at - at % self.time;
            r.copy_from_slice(&q[a * s..(a + 1) * s]);
            let dy = &delta[a * d..(a + 1) * d];
            for i in (start..at).rev() {
                let j = (i - start) * s;
                trace[j..j + s].copy_from_slice(&r);
                peel(
                    &mut r,
                    &g[i * s..(i + 1) * s],
                    dy,
                    &mut dv[i * d..(i + 1) * d],
                );
            }
            let dr = &mut dq[a * s..(a + 1) * s];
            for i in start..at {
                let u = dot(dy, &v[i * d..(i + 1) * d]);
                let j = (i - start) * s;
                let row = &g[i * s..(i + 1) * s];
                let grad = &mut dg[i * s..(i + 1) * s];
                for (((z, &x), &p), grad) in dr.iter_mut().zip(&trace[j..j + s]).zip(row).zip(grad)
                {
                    *grad += x * (u - *z);
                    *z += p * (u - *z);
                }
            }
        }
        accumulate(grads, self.gates, &dg);
        accumulate(grads, self.value, &dv);
        accumulate(grads, query, &dq);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::multimodal::workspace::{read, snapshot};

    #[test]
    fn matches_explicit_bank_and_every_adjoint() -> Result<()> {
        for (time, s, d) in [(1, 1, 1), (6, 3, 7), (9, 16, 33), (32, 48, 64)] {
            let mut tape = Tape::default();
            let n = 2 * time;
            let mut selected = (0..n as u32).rev().collect::<Vec<_>>();
            selected.extend([0, (n - 1) as u32, time as u32]);
            let xs = |n: usize| (0..n).map(|i| (i as f64).sin()).collect::<Vec<_>>();
            let gates = tape.constant(
                vec![n, s],
                (0..n * s)
                    .map(|i| match i % 7 {
                        0 => 0.,
                        1 => 1.,
                        _ => 0.5 + 0.45 * (i as f64).cos(),
                    })
                    .collect(),
            )?;
            let value = tape.constant(vec![n, d], xs(n * d))?;
            let q = tape.constant(vec![selected.len(), s], xs(selected.len() * s))?;
            let bank = snapshot(&mut tape, gates, value, time, &selected)?;
            let a = read(&mut tape, bank, q)?;
            let b = Factors {
                gates,
                value,
                time,
                selected,
            }
            .read(&mut tape, q)?;
            let check = |x: &[f64], y: &[f64]| {
                assert_eq!(x.len(), y.len());
                for (x, y) in x.iter().zip(y) {
                    assert!((x - y).abs() < 1e-10, "{x} {y}");
                }
            };
            check(tape.node_value(a).data(), tape.node_value(b).data());
            let backward = |id| tape.backward(&[(id, xs(tape.node_value(a).numel()))]);
            let (left, right) = (backward(a)?, backward(b)?);
            for id in [gates, value, q] {
                let grad = |v: &[Option<Vec<f64>>]| {
                    v[id.index()]
                        .clone()
                        .unwrap_or_else(|| vec![0.; tape.node_value(id).numel()])
                };
                check(&grad(&left), &grad(&right));
            }
        }
        Ok(())
    }
}
