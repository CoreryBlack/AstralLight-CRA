//! Batched CPU mixers. Inputs are checked projected rows, batch-major.
//! The slot arm reads before writing. The Transformer includes its diagonal.
use super::{Mixer, lag, trace};
use crate::tape::{Check, Vjp, accumulate};
use crate::{NodeId, Result, Tape, math};

#[derive(Debug)]
pub(crate) struct Saved {
    q: NodeId,
    k: NodeId,
    v: NodeId,
    time: usize,
    filter: Option<NodeId>,
    lags: Vec<usize>,
    mode: Mixer,
    selected: Option<Vec<u32>>,
    trace: Vec<f64>,
    products: Option<super::bilinear::Operands>,
}

pub(super) fn mix(
    tape: &mut Tape,
    mode: Mixer,
    time: usize,
    [q, k, v]: [NodeId; 3],
    filter: Option<NodeId>,
    lags: &[usize],
    selected: Option<&[u32]>,
) -> Result<NodeId> {
    let query = tape.node_value(q).data();
    let key = tape.node_value(k).data();
    let value = tape.node_value(v).data();
    let mut shape = tape.node_shape(v).to_vec();
    let (rows, d) = (shape[0], shape[1]);
    if let Some(indices) = selected {
        debug_assert!(matches!(
            mode,
            Mixer::Transformer(_) | Mixer::Relative(_) | Mixer::RelativeSlots { .. }
        ));
        debug_assert_eq!(query.len(), indices.len() * d);
        shape[0] = indices.len();
    }
    let mut out = vec![0.; crate::tensor::numel(&shape)?];
    let mut trace = Vec::new();
    match mode {
        Mixer::Dual { groups, .. }
        | Mixer::Carry { groups, .. }
        | Mixer::Filtered { groups, .. }
        | Mixer::Selective { groups, .. }
        | Mixer::Bilinear { groups, .. } => {
            trace = super::dual::forward(time, groups, query, key, value, &mut out);
        }
        Mixer::Trace { heads, .. } => {
            trace = trace::forward(time, heads, query, key, value, &mut out);
        }
        Mixer::Slots(s) => {
            let mut bank = vec![0.; s * d];
            for i in 0..rows {
                if i % time == 0 {
                    bank.fill(0.);
                }
                let base = i * d;
                for j in 0..s {
                    let read = query[i * s + j];
                    let write = key[i * s + j];
                    for c in 0..d {
                        let x = &mut bank[j * d + c];
                        out[base + c] += read * *x;
                        *x += write * (value[base + c] - *x);
                    }
                }
            }
        }
        Mixer::Lag { window, heads, .. } => {
            let stride = heads * window;
            trace.resize(query.len(), 0.);
            for i in 0..rows {
                let n = (i % time).min(window);
                let past = lag::Past {
                    keys: key,
                    values: value,
                    next: i,
                    available: n,
                };
                past.read(
                    &query[i * stride..(i + 1) * stride],
                    &mut out[i * d..(i + 1) * d],
                    heads,
                    &mut trace[i * stride..(i + 1) * stride],
                )?;
            }
        }
        Mixer::Adaptive(_) => unreachable!("local path uses gather/scatter"),
        #[cfg(all(feature = "accelerate", target_os = "macos"))]
        Mixer::Transformer(heads) | Mixer::Relative(heads) | Mixer::RelativeSlots { heads, .. }
            if selected.is_none()
                && tape.accelerate
                && super::attention::enabled(time, d / heads) =>
        {
            trace = super::attention::forward(
                time,
                &mode.distance_slopes(heads),
                d / heads,
                (query, key, value),
                &mut out,
            )?;
        }
        Mixer::Transformer(heads) | Mixer::Relative(heads) | Mixer::RelativeSlots { heads, .. } => {
            let width = d / heads;
            let scale = math::inv_sqrt(width);
            let slopes = mode.distance_slopes(heads);
            let mut scores = vec![0.; time];
            for row in 0..shape[0] {
                let i = selected.map_or(row, |indices| indices[row] as usize);
                let start = i - i % time;
                for (h, &slope) in slopes.iter().enumerate() {
                    let a = row * d + h * width;
                    for j in start..=i {
                        let b = j * d + h * width;
                        scores[j - start] = dot(&query[a..a + width], &key[b..b + width]) * scale
                            - slope * (i - j) as f64;
                    }
                    let probs = math::softmax_forward(&scores[..=i - start])?;
                    for (j, &p) in probs.iter().enumerate() {
                        let b = (start + j) * d + h * width;
                        for c in 0..width {
                            out[a + c] += p * value[b + c];
                        }
                    }
                    trace.extend(probs);
                }
            }
        }
    }
    let mut products = None;
    if let Some(id) = filter {
        let weights = tape.node_value(id).data();
        if let Mixer::Bilinear { window, .. } = mode {
            let (kernel, coeff) = weights.split_at(window * d);
            let mut local = vec![0.; value.len()];
            super::filter::forward(time, d, lags, kernel, value, &mut local);
            products = Some(super::bilinear::Operands::new(
                &mut out, local, value, coeff,
            ));
        } else {
            super::filter::forward(time, d, lags, weights, value, &mut out);
        }
    }
    tape.push(
        "causal mixer",
        &Check::Full,
        shape,
        out,
        Vjp::Mix(Saved {
            q,
            k,
            v,
            time,
            mode,
            filter,
            lags: lags.to_vec(),
            products,
            selected: selected.map(<[u32]>::to_vec),
            trace,
        }),
    )
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

impl Saved {
    pub(crate) fn backward(
        &self,
        tape: &Tape,
        delta: &[f64],
        grads: &mut [Option<Vec<f64>>],
    ) -> Result<()> {
        let query = tape.node_value(self.q).data();
        let key = tape.node_value(self.k).data();
        let value = tape.node_value(self.v).data();
        let d = tape.node_shape(self.v)[1];
        let rows = value.len() / d;
        let time = self.time;
        let mut dq = vec![0.; query.len()];
        let mut dk = vec![0.; key.len()];
        let mut dv = vec![0.; value.len()];
        match self.mode {
            Mixer::Dual { groups, .. }
            | Mixer::Carry { groups, .. }
            | Mixer::Filtered { groups, .. }
            | Mixer::Selective { groups, .. } => super::dual::backward(
                time,
                groups,
                &self.trace,
                (query, key, value),
                delta,
                (&mut dq, &mut dk, &mut dv),
            ),
            Mixer::Bilinear { groups, window, .. } => {
                let id = self.filter.unwrap();
                let (kernel, coeff) = tape.node_value(id).data().split_at(window * d);
                let p = self.products.as_ref().unwrap();
                let (ds, df, dc) = p.backward(value, coeff, delta);
                super::dual::backward(
                    time,
                    groups,
                    &self.trace,
                    (query, key, value),
                    &ds,
                    (&mut dq, &mut dk, &mut dv),
                );
                p.accumulate_input(coeff, delta, &mut dv);
                let mut dw =
                    super::filter::backward(time, d, &self.lags, kernel, value, &df, &mut dv);
                dw.extend(dc);
                accumulate(grads, id, &dw);
            }
            Mixer::Trace { heads, .. } => trace::backward(
                time,
                heads,
                &self.trace,
                (query, key, value),
                delta,
                (&mut dq, &mut dk, &mut dv),
            ),
            Mixer::Slots(s) => {
                // Recompute one sequence's states at a time. No division by
                // 1-write (which may be zero for saturated gates).
                let mut states = vec![0.; time * s * d];
                let mut carry = vec![0.; s * d];
                for start in (0..rows).step_by(time) {
                    carry.fill(0.);
                    for t in 1..time {
                        let i = start + t - 1;
                        for j in 0..s {
                            let gate = key[i * s + j];
                            for c in 0..d {
                                let a = (t * s + j) * d + c;
                                let old = states[a - s * d];
                                states[a] = old + gate * (value[i * d + c] - old);
                            }
                        }
                    }
                    for t in (0..time).rev() {
                        let i = start + t;
                        for j in 0..s {
                            let g = i * s + j;
                            for c in 0..d {
                                let a = i * d + c;
                                let old = states[(t * s + j) * d + c];
                                let adj = &mut carry[j * d + c];
                                dq[g] += delta[a] * old;
                                dk[g] += *adj * (value[a] - old);
                                dv[a] += *adj * key[g];
                                *adj = *adj * (1. - key[g]) + delta[a] * query[g];
                            }
                        }
                    }
                }
            }
            Mixer::Lag { window, heads, .. } => {
                let width = d / heads;
                for i in 0..rows {
                    let n = (i % time).min(window);
                    for h in 0..heads {
                        let base = (i * heads + h) * window;
                        let target = i * d + h * width;
                        let mut mean = 0.;
                        for j in 0..n {
                            let source = (i - 1 - j) * d + h * width;
                            let prob = self.trace[base + j];
                            let dp = dot(
                                &delta[target..target + width],
                                &value[source..source + width],
                            );
                            dq[base + j] = dp;
                            mean += prob * dp;
                            for c in 0..width {
                                dv[source + c] += prob * delta[target + c];
                            }
                        }
                        for j in 0..n {
                            let ds = self.trace[base + j] * (dq[base + j] - mean);
                            dq[base + j] = ds;
                            dk[(i - 1 - j) * heads + h] += ds;
                        }
                    }
                }
            }
            Mixer::Adaptive(_) => unreachable!("local path uses gather/scatter"),
            #[cfg(all(feature = "accelerate", target_os = "macos"))]
            Mixer::Transformer(heads)
            | Mixer::Relative(heads)
            | Mixer::RelativeSlots { heads, .. }
                if self.selected.is_none()
                    && tape.accelerate
                    && super::attention::enabled(time, d / heads) =>
            {
                super::attention::backward(
                    time,
                    heads,
                    d / heads,
                    &self.trace,
                    (query, key, value),
                    delta,
                    (&mut dq, &mut dk, &mut dv),
                )?;
            }
            Mixer::Transformer(heads)
            | Mixer::Relative(heads)
            | Mixer::RelativeSlots { heads, .. } => {
                let width = d / heads;
                let scale = math::inv_sqrt(width);
                let mut offset = 0;
                let mut dp = vec![0.; time];
                for row in 0..delta.len() / d {
                    let i = self
                        .selected
                        .as_ref()
                        .map_or(row, |indices| indices[row] as usize);
                    let start = i - i % time;
                    let n = i - start + 1;
                    for h in 0..heads {
                        let a = row * d + h * width;
                        let prob = &self.trace[offset..offset + n];
                        offset += n;
                        for (j, &p) in prob.iter().enumerate() {
                            let b = (start + j) * d + h * width;
                            dp[j] = dot(&delta[a..a + width], &value[b..b + width]);
                            for c in 0..width {
                                dv[b + c] += p * delta[a + c];
                            }
                        }
                        let mean = dot(prob, &dp[..n]);
                        for (j, &p) in prob.iter().enumerate() {
                            let b = (start + j) * d + h * width;
                            let ds = p * (dp[j] - mean) * scale;
                            for c in 0..width {
                                dq[a + c] += ds * key[b + c];
                                dk[b + c] += ds * query[a + c];
                            }
                        }
                    }
                }
            }
        }
        if let Some(id) = self.filter.filter(|_| self.products.is_none()) {
            let dw = super::filter::backward(
                time,
                d,
                &self.lags,
                tape.node_value(id).data(),
                value,
                delta,
                &mut dv,
            );
            accumulate(grads, id, &dw);
        }
        accumulate(grads, self.q, &dq);
        accumulate(grads, self.k, &dk);
        accumulate(grads, self.v, &dv);
        Ok(())
    }
}
