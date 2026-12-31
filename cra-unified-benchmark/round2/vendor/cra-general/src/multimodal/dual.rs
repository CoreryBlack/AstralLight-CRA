//! Two gated running states per channel. Channel groups independently
//! select a mixture of fast and slow context, then update both states.
//! A single group is the two-state softmax recurrence with one redundant
//! read logit removed. Optional scratch slots are outside this recurrence.

impl super::Decoder {
    /// In this many leading groups use a normalized, learned importance
    /// weight for the slow state. Its summary competes over the entire
    /// observed prefix, while the fast state retains its local gate.
    pub fn with_salient_groups(mut self, groups: usize) -> crate::Result<Self> {
        use super::Mixer::*;
        let max = match self.config.mixer {
            Dual { groups, .. }
            | Carry { groups, .. }
            | Filtered { groups, .. }
            | Selective { groups, .. }
            | Bilinear { groups, .. } => groups,
            _ => 0,
        };
        if groups > max || (groups == 0 && self.ordered_writes) {
            return Err(crate::Error::Config(
                "invalid salient slow group count".into(),
            ));
        }
        self.salient_groups = groups;
        Ok(self)
    }
    /// Allow groups with normalized writes to learn different preferences
    /// for the start or end of a sequence. An ordinary additive bias
    /// cancels under normalization, so this reuses that parameter rather
    /// than allocating an extra channel, state, or projection.
    pub fn with_ordered_writes(mut self, enabled: bool) -> crate::Result<Self> {
        if enabled && self.salient_groups == 0 {
            return Err(crate::Error::Config(
                "ordered writes need normalized slow groups".into(),
            ));
        }
        self.ordered_writes = enabled;
        Ok(self)
    }
    pub fn ordered_writes(&self) -> bool {
        self.ordered_writes
    }

    pub fn salient_groups(&self) -> usize {
        self.salient_groups
    }
}

// Use a learned power of (1+position) within each normalized prefix.
// All slow write biases start at -3. At initialization the exponent
// cycles over -2, -1, 0, +1. Both prompt and recent context have paths.
pub(super) fn power(group: usize, bias: f64) -> f64 {
    (bias + 3.) + ((group % 4) as f64 - 2.)
}

pub(super) fn gates(
    rows: &mut [f64],
    width: usize,
    mass: &mut [f64],
    bias: Option<&[f64]>,
    start: usize,
) {
    if mass.is_empty() {
        for x in rows {
            *x = crate::math::sigmoid(*x);
        }
        return;
    }
    for (t, row) in rows.chunks_exact_mut(width).enumerate() {
        let log_time = if bias.is_some() {
            ((t + start) as f64).ln_1p()
        } else {
            0.
        };
        for (i, pair) in row.chunks_exact_mut(2).enumerate() {
            pair[0] = crate::math::sigmoid(pair[0]);
            pair[1] = if let Some(z) = mass.get_mut(i) {
                let score = if let Some(b) = bias {
                    pair[1] + power(i, b[2 * i + 1]) * log_time
                } else {
                    pair[1]
                };
                super::workspace::normalized_gate(z, score)
            } else {
                crate::math::sigmoid(pair[1])
            };
        }
    }
}

/// No query projection or output is needed for the last prefill layer.
pub(super) fn append(gates: &[f64], values: &[f64], state: &mut [f64]) {
    let d = values.len();
    let width = d / (gates.len() / 2);
    let (fast, slow) = state.split_at_mut(d);
    for (j, gates) in gates.chunks_exact(2).enumerate() {
        for c in j * width..(j + 1) * width {
            fast[c] += gates[0] * (values[c] - fast[c]);
            slow[c] += gates[1] * (values[c] - slow[c]);
        }
    }
}

pub(super) fn step(q: &[f64], k: &[f64], v: &[f64], state: &mut [f64], out: &mut [f64]) {
    let d = v.len();
    let width = d / q.len();
    let (fast, slow) = state.split_at_mut(d);
    let share = q.len() / (k.len() / 2);
    for (g, gate) in k.chunks_exact(2).enumerate() {
        let (a, b) = (gate[0], gate[1]);
        for (j, &read) in q[g * share..(g + 1) * share].iter().enumerate() {
            let start = (g * share + j) * width;
            for c in start..start + width {
                out[c] = slow[c] + read * (fast[c] - slow[c]);
                fast[c] += a * (v[c] - fast[c]);
                slow[c] += b * (v[c] - slow[c]);
            }
        }
    }
}

pub(super) fn forward(
    time: usize,
    groups: usize,
    q: &[f64],
    k: &[f64],
    v: &[f64],
    out: &mut [f64],
) -> Vec<f64> {
    let rows = k.len() / (2 * groups);
    let reads = q.len() / rows;
    let d = v.len() / rows;
    let mut state = vec![0.; 2 * d];
    let mut saved = vec![0.; 2 * v.len()];
    for i in 0..rows {
        if i % time == 0 {
            state.fill(0.);
        }
        let a = i * d;
        let g = i * groups;
        saved[2 * a..2 * (a + d)].copy_from_slice(&state);
        step(
            &q[i * reads..(i + 1) * reads],
            &k[2 * g..2 * (g + groups)],
            &v[a..a + d],
            &mut state,
            &mut out[a..a + d],
        );
    }
    saved
}

pub(super) fn backward(
    time: usize,
    groups: usize,
    saved: &[f64],
    inputs: (&[f64], &[f64], &[f64]),
    delta: &[f64],
    grads: (&mut [f64], &mut [f64], &mut [f64]),
) {
    let (q, k, v) = inputs;
    let (dq, dk, dv) = grads;
    let rows = k.len() / (2 * groups);
    let reads = q.len() / rows;
    let share = reads / groups;
    let d = v.len() / rows;
    let width = d / reads;
    let mut carry = vec![0.; 2 * d];
    for i in (0..rows).rev() {
        if (i + 1) % time == 0 {
            carry.fill(0.);
        }
        let state = &saved[2 * i * d..2 * (i + 1) * d];
        for h in 0..reads {
            let g = i * groups + h / share;
            let r = i * reads + h;
            let a = k[2 * g];
            let b = k[2 * g + 1];
            for c in h * width..(h + 1) * width {
                let x = i * d + c;
                dq[r] += delta[x] * (state[c] - state[d + c]);
                dk[2 * g] += carry[c] * (v[x] - state[c]);
                dk[2 * g + 1] += carry[d + c] * (v[x] - state[d + c]);
                dv[x] = a * carry[c] + b * carry[d + c];
                carry[c] = (1. - a) * carry[c] + q[r] * delta[x];
                carry[d + c] = (1. - b) * carry[d + c] + (1. - q[r]) * delta[x];
            }
        }
    }
}
