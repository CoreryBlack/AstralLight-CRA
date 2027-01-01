//! Channel-group recurrence. The previous value is kept separate from
//! earlier evidence until the next read. One recurrent state per channel,
//! no content bank or pairwise score matrix on the main path.
use crate::math;

/// Read an interpolation of the most recent value and the older state,
/// then fold the recent value into that state using its own write gate.
fn update(q: &[f64], k: &[f64], v: &[f64], state: &mut [f64], out: &mut [f64]) {
    let width = out.len() / q.len();
    for (h, (&read, &write)) in q.iter().zip(k).enumerate() {
        for c in h * width..(h + 1) * width {
            let gap = v[c] - state[c];
            out[c] = state[c] + read * gap;
            state[c] += write * gap;
        }
    }
}

pub(super) fn forward(
    time: usize,
    heads: usize,
    q: &[f64],
    k: &[f64],
    v: &[f64],
    out: &mut [f64],
) -> Vec<f64> {
    let rows = q.len() / heads;
    let d = v.len() / rows;
    let mut state = vec![0.; d];
    let mut saved = vec![0.; v.len()];
    for i in 0..rows {
        if i % time == 0 {
            state.fill(0.);
            continue;
        }
        let a = i * d;
        let g = i * heads;
        saved[a..a + d].copy_from_slice(&state);
        update(
            &q[g..g + heads],
            &k[g - heads..g],
            &v[a - d..a],
            &mut state,
            &mut out[a..a + d],
        );
    }
    saved
}

pub(super) fn backward(
    time: usize,
    heads: usize,
    saved: &[f64],
    input: (&[f64], &[f64], &[f64]),
    delta: &[f64],
    grads: (&mut [f64], &mut [f64], &mut [f64]),
) {
    let (q, k, v) = input;
    let (dq, dk, dv) = grads;
    let rows = q.len() / heads;
    let d = v.len() / rows;
    let width = d / heads;
    let mut carry = vec![0.; d];
    for i in (0..rows).rev() {
        if i % time == 0 {
            carry.fill(0.);
            continue;
        }
        for h in 0..heads {
            let g = i * heads + h;
            let read = q[g];
            let write = k[g - heads];
            for (c, dc) in carry[h * width..(h + 1) * width].iter_mut().enumerate() {
                let a = i * d + h * width + c;
                let gap = v[a - d] - saved[a];
                dq[g] += gap * delta[a];
                dk[g - heads] += gap * *dc;
                dv[a - d] += read * delta[a] + write * *dc;
                *dc = (1. - read) * delta[a] + (1. - write) * *dc;
            }
        }
    }
}

pub(super) struct Cache {
    state: Vec<f64>,
    previous: Vec<f64>,
    write: Vec<f64>,
}
impl Cache {
    pub(super) fn new(width: usize, heads: usize) -> Self {
        Self {
            state: vec![0.; width],
            previous: vec![0.; width],
            write: vec![0.; heads],
        }
    }
    pub(super) fn reset(&mut self) {
        self.previous.fill(0.);
        self.write.fill(0.);
        self.state.fill(0.);
    }
    pub(super) fn scalars(&self) -> usize {
        self.state.len() + self.previous.len() + self.write.len()
    }
    pub(super) fn step(&mut self, q: &mut [f64], k: &[f64], v: &[f64], out: &mut [f64]) {
        for x in q.iter_mut() {
            *x = math::sigmoid(*x);
        }
        update(q, &self.write, &self.previous, &mut self.state, out);
        self.previous.copy_from_slice(v);
        for (x, &k) in self.write.iter_mut().zip(k) {
            *x = math::sigmoid(k);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_delay_and_saturated_gates() {
        let mut y = [0.; 8];
        let q = [0., 1., 1., 0., 0., 0., 1., 0.];
        let k = [1., 1., 0., 1., 0., 0., 0., 0.];
        let v = [2., 3., 5., 7., 11., 13., 17., 19.];
        forward(4, 2, &q, &k, &v, &mut y);
        assert_eq!(y, [0., 0., 2., 0., 2., 3., 11., 7.]);
    }
}
