//! For short evidence, compute q(PV) as (qP)V. P is the matrix of
//! per-slot source probabilities. No [slots, width] intermediate is needed,
//! even for feedback reads. Order, visible sources and key shifts are
//! identical to the online bank. Gated unnormalized writes use other paths.
use super::{Check, Error, NodeId, Result, Saved, Tape, Vjp, accumulate};
use crate::multimodal::WriteRule;
use std::sync::Arc;

// One row per slot, one column per source. log_mass also supports
// subsequent online writes after a bulk first read.
pub(in crate::multimodal) fn weights(
    keys: &[f64],
    s: usize,
    rule: WriteRule,
    probs: &mut [f64],
    mut log_mass: Option<&mut [f64]>,
) -> Result<()> {
    let n = keys.len() / s;
    for (slot, row) in probs.chunks_exact_mut(n).enumerate() {
        let mut peak = f64::NEG_INFINITY;
        for (i, p) in row.iter_mut().enumerate() {
            *p = keys[i * s + slot] + rule.bias(i, slot);
            peak = peak.max(*p);
        }
        let mut sum = 0.;
        for p in row.iter_mut() {
            *p = (*p - peak).exp();
            sum += *p;
        }
        if !sum.is_finite() {
            return Err(Error::NonFinite("slot probabilities".into()));
        }
        if let Some(z) = log_mass.as_deref_mut() {
            z[slot] = peak + sum.ln();
        }
        for p in row {
            *p /= sum;
        }
    }
    Ok(())
}

/// Choose the representation whose retained values and weights are smaller.
/// Bound the source loop as well so long inputs still use the recurrence.
pub(in crate::multimodal) fn prefer(n: usize, slots: usize, d: usize) -> bool {
    (1..=128).contains(&n) && n.saturating_mul(slots.saturating_add(d)) < slots.saturating_mul(d)
}

/// Row vector times row-major matrix. Reuse the output across read passes.
pub(in crate::multimodal) fn combine(a: &[f64], matrix: &[f64], y: &mut [f64]) {
    debug_assert_eq!(a.len() * y.len(), matrix.len());
    y.fill(0.);
    for (&weight, row) in a.iter().zip(matrix.chunks_exact(y.len())) {
        for (x, v) in y.iter_mut().zip(row) {
            *x += weight * v;
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Prefix {
    keys: NodeId,
    value: NodeId,
    time: usize,
    shift: usize,
    probs: Arc<[f64]>,
}

impl Prefix {
    pub(super) fn new(
        tape: &Tape,
        keys: NodeId,
        value: NodeId,
        time: usize,
        rule: WriteRule,
    ) -> Result<Self> {
        let shift = usize::from(rule.binds_next());
        let n = time - 1 - shift;
        let s = tape.node_shape(keys)[1];
        let batch = tape.node_shape(keys)[0] / time;
        let k = tape.node_value(keys).data();
        let mut probs = vec![0.; crate::tensor::numel(&[batch, s, n])?];
        for (p, x) in probs.chunks_exact_mut(s * n).zip(k.chunks_exact(s * time)) {
            weights(&x[..n * s], s, rule, p, None)?;
        }
        Ok(Self {
            keys,
            value,
            time,
            shift,
            probs: probs.into(),
        })
    }

    pub(super) fn read(&self, tape: &mut Tape, query: NodeId) -> Result<NodeId> {
        let s = tape.node_shape(self.keys)[1];
        let d = tape.node_shape(self.value)[1];
        let n = self.time - 1 - self.shift;
        let b = self.probs.len() / (s * n);
        if tape.node_shape(query) != [b, s] {
            return Err(Error::Shape("link queries".into()));
        }
        let q = tape.node_value(query).data();
        let v = tape.node_value(self.value).data();
        let mut y = vec![0.; crate::tensor::numel(&[b, d])?];
        let mut links = vec![0.; n];
        for (i, p) in self.probs.chunks_exact(s * n).enumerate() {
            let base = (i * self.time + self.shift) * d;
            combine(&q[i * s..(i + 1) * s], p, &mut links);
            combine(&links, &v[base..base + n * d], &mut y[i * d..(i + 1) * d]);
        }
        tape.push(
            "read source links",
            &Check::Full,
            vec![b, d],
            y,
            Vjp::Workspace(Saved::Links {
                bank: self.clone(),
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
        let s = tape.node_shape(self.keys)[1];
        let d = tape.node_shape(self.value)[1];
        let n = self.time - 1 - self.shift;
        let q = tape.node_value(query).data();
        let v = tape.node_value(self.value).data();
        let mut dk = vec![0.; tape.node_value(self.keys).numel()];
        let mut dv = vec![0.; v.len()];
        let mut dq = vec![0.; q.len()];
        let mut mix = vec![0.; n];
        let mut dm = vec![0.; n];
        for (i, p) in self.probs.chunks_exact(s * n).enumerate() {
            let base = (i * self.time + self.shift) * d;
            let dy = &delta[i * d..(i + 1) * d];
            combine(&q[i * s..(i + 1) * s], p, &mut mix);
            for j in 0..n {
                let lo = base + j * d;
                let mut dot = 0.;
                for (c, &g) in dy.iter().enumerate() {
                    dv[lo + c] = mix[j] * g;
                    dot += v[lo + c] * g;
                }
                dm[j] = dot;
            }
            // The gradient of the query coefficient equals the probability-
            // weighted mean needed by that slot's softmax adjoint.
            for (slot, row) in p.chunks_exact(n).enumerate() {
                let mean: f64 = row.iter().zip(&dm).map(|(x, g)| x * g).sum();
                dq[i * s + slot] = mean;
                for j in 0..n {
                    dk[(i * self.time + j) * s + slot] = q[i * s + slot] * row[j] * (dm[j] - mean);
                }
            }
        }
        accumulate(grads, self.keys, &dk);
        accumulate(grads, self.value, &dv);
        accumulate(grads, query, &dq);
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Bank, bank, read, recurrent};
    use super::*;

    #[test]
    fn source_first_matches_explicit_bank_and_vjp_for_multiple_reads() -> Result<()> {
        for rule in [
            WriteRule::Salient,
            WriteRule::Anchored,
            WriteRule::Transition,
            WriteRule::Linked,
        ] {
            for t in [3, 7, 11] {
                let mut tape = Tape::default();
                let (s, d, b) = (24, 21, 3);
                let x = |n: usize, k: f64| (0..n).map(|i| ((i + 31) as f64 * k).sin()).collect();
                let k = tape.constant(vec![b * t, s], x(b * t * s, 3.2))?;
                let v = tape.constant(vec![b * t, d], x(b * t * d, 0.17))?;
                let sel: Vec<_> = (1..=b).map(|i| (i * t - 1) as u32).collect();
                let plain = recurrent(&mut tape, k, v, t, &sel, rule)?;
                let compact = bank(&mut tape, k, v, t, &sel, rule)?;
                assert!(matches!(compact, Bank::Links(_)));
                let mut before = vec![];
                let mut after = vec![];
                let mut inputs = vec![k, v];
                let compare = |a: &[f64], z: &[f64]| {
                    assert_eq!(a.len(), z.len());
                    for (&p, &q) in a.iter().zip(z) {
                        assert!((p - q).abs() < 1e-11, "{rule:?} {t}: {p} {q}");
                    }
                };
                for scale in [0.68, 1.5] {
                    let q = tape.constant(vec![b, s], x(b * s, scale))?;
                    inputs.push(q);
                    let a = read(&mut tape, plain, q)?;
                    let z = compact.read(&mut tape, q)?;
                    compare(tape.node_value(a).data(), tape.node_value(z).data());
                    before.push((a, x(b * d, 2. * scale)));
                    after.push((z, x(b * d, 2. * scale)));
                }
                let left = tape.backward(&before)?;
                let right = tape.backward(&after)?;
                for id in inputs {
                    // A single visible link has probability one independent
                    // of its key. Zero gradients are sparse on the tape.
                    if t == 3 && rule.binds_next() && id == k {
                        assert!(left[id.index()].is_none() && right[id.index()].is_none());
                        continue;
                    }
                    compare(
                        left[id.index()].as_ref().unwrap(),
                        right[id.index()].as_ref().unwrap(),
                    );
                }
            }
        }
        Ok(())
    }
    #[test]
    fn retained_bank_determines_dispatch() {
        assert!(prefer(10, 48, 64));
        assert!(!prefer(0, 48, 64));
        assert!(!prefer(32, 48, 64));
        assert!(!prefer(3, 4, 12));
    }
}
