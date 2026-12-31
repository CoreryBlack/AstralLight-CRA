//! If only the last position reads, a normalized bank is P^T V with P
//! normalized over the visible sources of each slot. Use the same prefix
//! boundary as streaming and save only the weights needed by the adjoint.
use super::{Check, Error, NodeId, Result, Saved, Tape, Vjp, accumulate};
use crate::multimodal::WriteRule;
use cra_accelerate::{Op::*, product};

#[derive(Debug)]
pub(crate) struct Prefix {
    keys: NodeId,
    value: NodeId,
    time: usize,
    shift: usize,
    probs: Vec<f64>,
}

pub(in crate::multimodal) fn supported(t: usize, s: usize, d: usize) -> bool {
    t.saturating_mul(s)
        .max(t.saturating_mul(d))
        .max(s.saturating_mul(d))
        <= i32::MAX as usize
}

fn shape() -> Error {
    Error::Shape("normalized bank product".into())
}

use super::links::weights;

pub(super) fn forward(
    tape: &mut Tape,
    keys: NodeId,
    value: NodeId,
    time: usize,
    rule: WriteRule,
) -> Result<NodeId> {
    let k = tape.node_value(keys).data();
    let v = tape.node_value(value).data();
    let s = tape.node_shape(keys)[1];
    let d = tape.node_shape(value)[1];
    let batch = tape.node_shape(keys)[0] / time;
    let shift = usize::from(rule.binds_next());
    let n = time - 1 - shift;
    let mut probs = vec![0.; batch * n * s];
    let mut out = Vec::with_capacity(batch.checked_mul(s * d).ok_or_else(shape)?);
    for (i, p) in probs.chunks_exact_mut(n * s).enumerate() {
        let start = i * time;
        weights(&k[start * s..(start + n) * s], s, rule, p, None)?;
        let base = (start + shift) * d;
        let y = product(p, Plain, &v[base..base + n * d], Plain, s, d, n).ok_or_else(shape)?;
        out.extend_from_slice(&y);
    }
    tape.push(
        "final scratch states",
        &Check::Full,
        vec![batch, s * d],
        out,
        Vjp::Workspace(Saved::Pooled(Prefix {
            keys,
            value,
            time,
            shift,
            probs,
        })),
    )
}

impl Prefix {
    pub(super) fn backward(
        &self,
        tape: &Tape,
        delta: &[f64],
        grads: &mut [Option<Vec<f64>>],
    ) -> Result<()> {
        let s = tape.node_shape(self.keys)[1];
        let d = tape.node_shape(self.value)[1];
        let v = tape.node_value(self.value).data();
        let n = self.time - 1 - self.shift;
        let mut dk = vec![0.; tape.node_value(self.keys).numel()];
        let mut dv = vec![0.; v.len()];
        for (i, p) in self.probs.chunks_exact(s * n).enumerate() {
            let start = i * self.time;
            let base = (start + self.shift) * d;
            let g = &delta[i * s * d..(i + 1) * s * d];
            let dp =
                product(g, Plain, &v[base..base + n * d], Transpose, s, n, d).ok_or_else(shape)?;
            let values = product(p, Transpose, g, Plain, n, d, s).ok_or_else(shape)?;
            dv[base..base + n * d].copy_from_slice(&values);
            for (slot, (row, grad)) in p.chunks_exact(n).zip(dp.chunks_exact(n)).enumerate() {
                let avg = row.iter().zip(grad).map(|(a, b)| a * b).sum::<f64>();
                for (j, (&a, &b)) in row.iter().zip(grad).enumerate() {
                    dk[(start + j) * s + slot] = a * (b - avg);
                }
            }
        }
        accumulate(grads, self.keys, &dk);
        accumulate(grads, self.value, &dv);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn final_only_matches_online_bank_and_all_vjps() -> Result<()> {
        for rule in [
            WriteRule::Linked,
            WriteRule::Transition,
            WriteRule::Salient,
            WriteRule::Anchored,
        ] {
            let mut tape = Tape::default();
            let keys = tape.constant(
                vec![50, 13],
                (0..650).map(|i| (i as f64).sin() * 5.).collect(),
            )?;
            let values =
                tape.constant(vec![50, 24], (0..1200).map(|i| (i as f64).cos()).collect())?;
            let a = forward(&mut tape, keys, values, 25, rule)?;
            let b = super::super::recurrent(&mut tape, keys, values, 25, &[24, 49], rule)?;
            let check = |a: &[f64], b: &[f64]| {
                assert_eq!(a.len(), b.len());
                for (x, y) in a.iter().zip(b) {
                    assert!((x - y).abs() < 1e-11, "{rule:?} {x} {y}");
                }
            };
            check(tape.node_value(a).data(), tape.node_value(b).data());
            let grad = |u| tape.backward(&[(u, (0..624).map(|i| (i as f64).sin()).collect())]);
            let (left, right) = (grad(a)?, grad(b)?);
            for id in [keys, values] {
                check(
                    left[id.index()].as_ref().unwrap(),
                    right[id.index()].as_ref().unwrap(),
                );
            }
        }
        Ok(())
    }
}
