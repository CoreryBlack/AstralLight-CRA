//! Snapshot the scratch bank only at supervised positions. All feedback
//! reads share the same causal writes. A hypothesis never writes evidence.
use crate::tape::{Check, Vjp, accumulate};
use crate::{Error, NodeId, Result, Tape};

#[cfg(all(feature = "accelerate", target_os = "macos"))]
mod factored;
pub(super) mod links;
#[cfg(all(feature = "accelerate", target_os = "macos"))]
pub(super) mod pool;

pub(super) enum Bank {
    Explicit(NodeId),
    Links(links::Prefix),
    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    Factored(factored::Factors),
}
impl Bank {
    pub(super) fn read(&self, tape: &mut Tape, query: NodeId) -> Result<NodeId> {
        match self {
            Self::Explicit(id) => read(tape, *id, query),
            Self::Links(bank) => bank.read(tape, query),
            #[cfg(all(feature = "accelerate", target_os = "macos"))]
            Self::Factored(bank) => bank.read(tape, query),
        }
    }
}

#[derive(Debug)]
pub(crate) enum Saved {
    Links {
        bank: links::Prefix,
        query: NodeId,
    },
    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    Pooled(pool::Prefix),
    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    Factored {
        bank: factored::Factors,
        query: NodeId,
    },
    Normalized {
        bias: Option<NodeId>,
        slow_groups: usize,
        key: NodeId,
        time: usize,
        gates: Vec<f64>,
    },
    Write {
        key: NodeId,
        value: NodeId,
        time: usize,
        order: Vec<(usize, usize)>,
    },
    Read {
        bank: NodeId,
        query: NodeId,
    },
}
/// Return exp(x)/sum(exp(score)) over the prefix ending at this score.
/// Log-space accumulation keeps large logits stable; the first row
/// initializes the summary without using an artificial null item.
pub(super) fn normalized_gate(log_mass: &mut f64, x: f64) -> f64 {
    let gate = crate::math::sigmoid(x - *log_mass);
    let high = x.max(*log_mass);
    let low = x.min(*log_mass);
    *log_mass = high + (low - high).exp().ln_1p();
    gate
}
pub(super) fn normalize(
    tape: &mut Tape,
    key: NodeId,
    time: usize,
    rule: super::WriteRule,
) -> Result<NodeId> {
    let shape = tape.node_shape(key).to_vec();
    let s = shape[1];
    let mut gates = tape.node_value(key).data().to_vec();
    let mut log_mass = vec![f64::NEG_INFINITY; s];
    for (i, row) in gates.chunks_exact_mut(s).enumerate() {
        if i % time == 0 {
            log_mass.fill(f64::NEG_INFINITY);
            if rule.binds_next() {
                // There is no predecessor at the start of a sequence.
                row.fill(0.);
                continue;
            }
        }
        for (j, (x, z)) in row.iter_mut().zip(&mut log_mass).enumerate() {
            *x = normalized_gate(z, *x + rule.bias(i % time, j));
        }
    }
    tape.push(
        "prefix-normalized write",
        &Check::Full,
        shape,
        gates.clone(),
        Vjp::Workspace(Saved::Normalized {
            key,
            time,
            gates,
            slow_groups: 0,
            bias: None,
        }),
    )
}
// The fast channels and remaining slow channels are ordinary sigmoid
// gates. Only selected slow channels carry log-mass across positions.
pub(super) fn mixed_gates(
    tape: &mut Tape,
    key: NodeId,
    time: usize,
    slow_groups: usize,
    bias: Option<NodeId>,
) -> Result<NodeId> {
    let shape = tape.node_shape(key).to_vec();
    let s = shape[1];
    let mut gates = tape.node_value(key).data().to_vec();
    let mut mass = vec![f64::NEG_INFINITY; slow_groups];
    let shifts = bias.map(|id| tape.node_value(id).data());
    for rows in gates.chunks_exact_mut(s * time) {
        mass.fill(f64::NEG_INFINITY);
        super::dual::gates(rows, s, &mut mass, shifts, 0);
    }
    tape.push(
        "mixed slow gates",
        &Check::Full,
        shape,
        gates.clone(),
        Vjp::Workspace(Saved::Normalized {
            key,
            time,
            gates,
            slow_groups,
            bias,
        }),
    )
}

fn update(bank: &mut [f64], gates: &[f64], value: &[f64]) {
    for (state, &write) in bank.chunks_exact_mut(value.len()).zip(gates) {
        for (x, &v) in state.iter_mut().zip(value) {
            *x += write * (v - *x);
        }
    }
}

/// Drop the visual rows only for linked writes. For a query in the image
/// or on the first byte, the empty text prefix yields exactly zero. No
/// visual position can read a later byte, including in the reverse pass.
pub(super) fn text_bank(
    tape: &mut Tape,
    keys: NodeId,
    value: NodeId,
    time: usize,
    patches: usize,
    selected: &[u32],
) -> Result<Bank> {
    let len = time - patches;
    let rows = tape.node_shape(keys)[0];
    if len == 0 {
        let d = tape.node_shape(value)[1];
        let s = tape.node_shape(keys)[1];
        let width = d
            .checked_mul(s)
            .ok_or_else(|| Error::Overflow("empty bank".into()))?;
        let shape = vec![selected.len(), width];
        let zeros = vec![0.; crate::tensor::numel(&shape)?];
        return tape.constant(shape, zeros).map(Bank::Explicit);
    }
    let idx = (0..rows)
        .filter(|i| i % time >= patches)
        .map(|i| i as u32)
        .collect::<Vec<_>>();
    let remapped = selected
        .iter()
        .map(|&x| {
            let i = x as usize;
            (i / time * len + (i % time).saturating_sub(patches)) as u32
        })
        .collect::<Vec<_>>();
    let gather = crate::tape::ops_index::gather_rows;
    let k = gather(tape, "text evidence keys", &Check::Full, keys, &idx)?;
    let v = gather(tape, "text evidence values", &Check::Full, value, &idx)?;
    bank(tape, k, v, len, &remapped, super::WriteRule::Linked)
}

pub(super) fn bank(
    tape: &mut Tape,
    keys: NodeId,
    value: NodeId,
    time: usize,
    selected: &[u32],
    rule: super::WriteRule,
) -> Result<Bank> {
    if rule != super::WriteRule::Gated
        && time >= 3
        && selected.len() == tape.node_shape(keys)[0] / time
        && selected
            .iter()
            .enumerate()
            .all(|(i, &pos)| pos as usize == (i + 1) * time - 1)
    {
        let n = time - 1 - usize::from(rule.binds_next());
        let s = tape.node_shape(keys)[1];
        let d = tape.node_shape(value)[1];
        if links::prefer(n, s, d) {
            return links::Prefix::new(tape, keys, value, time, rule).map(Bank::Links);
        }
        #[cfg(all(feature = "accelerate", target_os = "macos"))]
        if time >= 4 && tape.accelerate && pool::supported(time, s, d) {
            return pool::forward(tape, keys, value, time, rule).map(Bank::Explicit);
        }
    }
    // Restrict the query x prefix work to short contexts. Long sequences
    // retain the linear recurrence and one snapshot per selected output.
    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    if tape.accelerate && time <= tape.node_shape(value)[1] && time <= 128 {
        let gates = prepare(tape, keys, time, rule)?;
        return Ok(Bank::Factored(factored::Factors {
            gates,
            value,
            time,
            selected: selected.to_vec(),
        }));
    }
    recurrent(tape, keys, value, time, selected, rule).map(Bank::Explicit)
}

/// A complete observed set can answer several queries using one bank.
/// Append an unobserved read position so the strict-before-write rule
/// includes exactly the n observed rows. Its own value is never written.
pub(super) fn observed(tape: &mut Tape, key: NodeId, value: NodeId, n: usize) -> Result<NodeId> {
    let rows = tape.node_shape(key)[0];
    if n == 0
        || rows % n != 0
        || rows != tape.node_shape(value)[0]
        || rows + rows / n > u32::MAX as usize
    {
        return Err(Error::Shape("observed slot layout".into()));
    }
    let len = n + 1;
    let take = (0..rows / n)
        .flat_map(|i| (0..len).map(move |j| (i * n + j.min(n - 1)) as u32))
        .collect::<Vec<_>>();
    let gather = crate::tape::ops_index::gather_rows;
    let k = gather(tape, "observed addresses", &Check::Full, key, &take)?;
    let v = gather(tape, "observed values", &Check::Full, value, &take)?;
    let rule = super::WriteRule::Salient;
    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    if tape.accelerate && pool::supported(len, tape.node_shape(k)[1], tape.node_shape(v)[1]) {
        return pool::forward(tape, k, v, len, rule);
    }
    let last = (1..=rows / n)
        .map(|i| (i * len - 1) as u32)
        .collect::<Vec<_>>();
    recurrent(tape, k, v, len, &last, rule)
}

fn recurrent(
    tape: &mut Tape,
    keys: NodeId,
    value: NodeId,
    time: usize,
    selected: &[u32],
    rule: super::WriteRule,
) -> Result<NodeId> {
    let k = prepare(tape, keys, time, rule)?;
    snapshot(tape, k, value, time, selected)
}

fn prepare(tape: &mut Tape, keys: NodeId, time: usize, rule: super::WriteRule) -> Result<NodeId> {
    let k = if rule.binds_next() {
        let previous: Vec<_> = (0..tape.node_shape(keys)[0])
            .map(|i| {
                if i % time == 0 {
                    i as u32
                } else {
                    (i - 1) as u32
                }
            })
            .collect();
        crate::tape::ops_index::gather_rows(tape, "previous key", &Check::Full, keys, &previous)?
    } else {
        keys
    };
    if rule == super::WriteRule::Gated {
        crate::tape::ops_elementwise::sigmoid(tape, "slot write", &Check::Full, k)
    } else {
        normalize(tape, k, time, rule)
    }
}

fn snapshot(
    tape: &mut Tape,
    key: NodeId,
    value: NodeId,
    time: usize,
    selected: &[u32],
) -> Result<NodeId> {
    let k = tape.node_value(key).data();
    let v = tape.node_value(value).data();
    let rows = tape.node_shape(value)[0];
    let d = tape.node_shape(value)[1];
    let s = tape.node_shape(key)[1];
    let width = d
        .checked_mul(s)
        .ok_or_else(|| Error::Overflow("workspace".into()))?;
    let size = selected
        .len()
        .checked_mul(width)
        .ok_or_else(|| Error::Overflow("selected states".into()))?;
    let mut order: Vec<_> = selected
        .iter()
        .enumerate()
        .map(|(r, &i)| (i as usize, r))
        .collect();
    order.sort_unstable();
    let mut states = vec![0.; size];
    let mut bank = vec![0.; width];
    let mut next = 0;
    for i in 0..rows {
        if i % time == 0 {
            bank.fill(0.);
        }
        while next < order.len() && order[next].0 == i {
            let a = order[next].1 * width;
            states[a..a + width].copy_from_slice(&bank);
            next += 1;
        }
        if (i + 1) % time != 0 {
            update(&mut bank, &k[i * s..(i + 1) * s], &v[i * d..(i + 1) * d]);
        }
    }
    if next != order.len() {
        return Err(Error::Shape("workspace selection".into()));
    }
    tape.push(
        "selected scratch states",
        &Check::Full,
        vec![selected.len(), width],
        states,
        Vjp::Workspace(Saved::Write {
            key,
            value,
            time,
            order,
        }),
    )
}

pub(super) fn read(tape: &mut Tape, bank: NodeId, query: NodeId) -> Result<NodeId> {
    let q = tape.node_value(query).data();
    let states = tape.node_value(bank).data();
    let s = tape.node_shape(query)[1];
    let rows = tape.node_shape(query)[0];
    let d = tape.node_shape(bank)[1] / s;
    let mut out = vec![0.; rows * d];
    for (i, (&p, row)) in q.iter().zip(states.chunks_exact(d)).enumerate() {
        let a = i / s * d;
        for (y, &v) in out[a..a + d].iter_mut().zip(row) {
            *y += p * v;
        }
    }
    tape.push(
        "read scratch states",
        &Check::Full,
        vec![rows, d],
        out,
        Vjp::Workspace(Saved::Read { bank, query }),
    )
}

impl Saved {
    pub(crate) fn backward(
        &self,
        tape: &Tape,
        delta: &[f64],
        grads: &mut [Option<Vec<f64>>],
    ) -> Result<()> {
        match *self {
            Self::Links { ref bank, query } => bank.backward(tape, query, delta, grads),
            #[cfg(all(feature = "accelerate", target_os = "macos"))]
            Self::Pooled(ref p) => p.backward(tape, delta, grads)?,
            #[cfg(all(feature = "accelerate", target_os = "macos"))]
            Self::Factored { ref bank, query } => bank.backward(tape, query, delta, grads),
            Self::Normalized {
                key,
                slow_groups,
                bias,
                time,
                ref gates,
            } => {
                let s = tape.node_shape(key)[1];
                let mut carry = vec![0.; s];
                let mut dk = vec![0.; gates.len()];
                for i in (0..gates.len() / s).rev() {
                    if (i + 1) % time == 0 {
                        carry.fill(0.);
                    }
                    for (j, c) in carry.iter_mut().enumerate() {
                        let a = i * s + j;
                        let g = gates[a];
                        let local = delta[a] * g * (1. - g);
                        if slow_groups > 0 && (j % 2 == 0 || j / 2 >= slow_groups) {
                            dk[a] = local;
                            continue;
                        }
                        dk[a] = local + *c * g;
                        *c = *c * (1. - g) - local;
                    }
                }
                if let Some(id) = bias {
                    // The address projection already accumulates the
                    // constant-shift contribution. Only the position
                    // coefficient requires an additional gradient here.
                    let mut db = vec![0.; s];
                    for (i, row) in dk.chunks_exact(s).enumerate() {
                        let scale = ((i % time) as f64).ln_1p();
                        for j in (1..2 * slow_groups).step_by(2) {
                            db[j] += scale * row[j];
                        }
                    }
                    accumulate(grads, id, &db);
                }
                accumulate(grads, key, &dk);
            }
            Self::Read { bank, query } => {
                let q = tape.node_value(query).data();
                let states = tape.node_value(bank).data();
                let s = tape.node_shape(query)[1];
                let d = tape.node_shape(bank)[1] / s;
                let mut dq = vec![0.; q.len()];
                let mut ds = vec![0.; states.len()];
                for (i, &p) in q.iter().enumerate() {
                    let a = i / s * d;
                    for c in 0..d {
                        dq[i] += delta[a + c] * states[i * d + c];
                        ds[i * d + c] = p * delta[a + c];
                    }
                }
                accumulate(grads, query, &dq);
                accumulate(grads, bank, &ds);
            }
            Self::Write {
                key,
                value,
                time,
                ref order,
            } => {
                let k = tape.node_value(key).data();
                let v = tape.node_value(value).data();
                let rows = tape.node_shape(value)[0];
                let d = tape.node_shape(value)[1];
                let s = tape.node_shape(key)[1];
                let width = s * d;
                let mut dk = vec![0.; k.len()];
                let mut dv = vec![0.; v.len()];
                let mut carry = vec![0.; width];
                // Recompute one sequence at a time. Saturated gates need no
                // special case since no division is used in the recurrence.
                let mut trace = vec![
                    0.;
                    time.checked_mul(width)
                        .ok_or_else(|| Error::Overflow("scratch trace".into()))?
                ];
                let mut next = order.len();
                for start in (0..rows).step_by(time).rev() {
                    carry.fill(0.);
                    for t in 1..time {
                        let i = start + t - 1;
                        let a = (t - 1) * width;
                        trace.copy_within(a..a + width, a + width);
                        update(
                            &mut trace[a + width..a + 2 * width],
                            &k[i * s..(i + 1) * s],
                            &v[i * d..(i + 1) * d],
                        );
                    }
                    for t in (0..time).rev() {
                        let i = start + t;
                        for (j, row) in carry.chunks_exact_mut(d).enumerate() {
                            let g = i * s + j;
                            for (c, z) in row.iter_mut().enumerate() {
                                let a = i * d + c;
                                dk[g] += *z * (v[a] - trace[(t * s + j) * d + c]);
                                dv[a] += *z * k[g];
                                *z *= 1. - k[g];
                            }
                        }
                        while next > 0 && order[next - 1].0 == i {
                            next -= 1;
                            let a = order[next].1 * width;
                            for (z, &gradient) in carry.iter_mut().zip(&delta[a..a + width]) {
                                *z += gradient;
                            }
                        }
                    }
                }
                accumulate(grads, key, &dk);
                accumulate(grads, value, &dv);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tape::test_util::check_grad;
    #[test]
    fn mixed_slow_gates_match_finite_differences() {
        let inputs = [(
            vec![14, 8],
            (0..112).map(|i| (i as f64).sin()).collect::<Vec<_>>(),
        )];
        for groups in [1, 2, 4] {
            let err = check_grad(&inputs, |t, x| {
                mixed_gates(t, x[0], 7, groups, None).unwrap()
            });
            assert!(err < 1e-8, "{groups}: {err}");
        }
    }

    #[test]
    fn learned_order_has_exact_gradient_and_does_not_leak_across_batches() {
        let inputs = [
            (
                vec![14, 8],
                (0..112).map(|i| (i as f64).sin()).collect::<Vec<_>>(),
            ),
            (
                vec![8],
                (0..8).map(|i| -3. + (i as f64).cos()).collect::<Vec<_>>(),
            ),
        ];
        for groups in [1, 2, 4] {
            let err = check_grad(&inputs, |t, x| {
                mixed_gates(t, x[0], 7, groups, Some(x[1])).unwrap()
            });
            assert!(err < 1e-8, "{groups} {err}");
        }
    }
    #[test]
    fn normalized_prefix_is_stable_and_has_exact_adjoint() {
        let inputs = [(
            vec![10, 3],
            (0..30).map(|i| (i as f64).sin()).collect::<Vec<_>>(),
        )];
        let error = check_grad(&inputs, |t, x| {
            normalize(t, x[0], 5, crate::multimodal::WriteRule::Anchored).unwrap()
        });
        assert!(error < 1e-8, "{error}");
        let mut z = f64::NEG_INFINITY;
        for i in 1..32 {
            let g = normalized_gate(&mut z, 1000.);
            assert!((g - 1. / i as f64).abs() < 1e-12);
        }
        assert_eq!(normalized_gate(&mut z, -1e9), 0.);
        assert_eq!(normalized_gate(&mut z, 1e9), 1.);
    }

    #[test]
    fn repeated_unsorted_causal_queries_share_one_write_trace() {
        let args = [(8, 3), (8, 5), (6, 3), (6, 3)].map(|(n, w)| {
            (
                vec![n, w],
                (0..n * w)
                    .map(|i| 0.5 + 0.5 * (i as f64).cos())
                    .collect::<Vec<f64>>(),
            )
        });
        let error = check_grad(&args, |t, x| {
            let s = snapshot(t, x[0], x[1], 4, &[7, 2, 2, 0, 5, 6]).unwrap();
            let a = read(t, s, x[2]).unwrap();
            let b = read(t, s, x[3]).unwrap();
            crate::tape::ops_elementwise::add(t, "sum", &Check::Full, a, b).unwrap()
        });
        assert!(error < 1e-8, "{error}");
    }
}
