//! Dense matrix products for the long-sequence Transformer controls.
//! Causal triangles stay packed on the tape. Only one head of one example
//! needs square scratch buffers. Short inputs use the scalar implementation.
use crate::{Error, Result, math};
use cra_accelerate::{Op::*, product};

pub(super) fn enabled(time: usize, width: usize) -> bool {
    (32..=4096).contains(&time) && width >= 8 && time.saturating_mul(width) <= i32::MAX as usize
}

struct Slice {
    base: usize,
    time: usize,
    width: usize,
    stride: usize,
}
impl Slice {
    fn get(&self, x: &[f64]) -> Vec<f64> {
        let mut data = Vec::with_capacity(self.time * self.width);
        for i in 0..self.time {
            let p = self.base + i * self.stride;
            data.extend_from_slice(&x[p..p + self.width]);
        }
        data
    }
    fn set(&self, y: &mut [f64], x: &[f64]) {
        for (i, row) in x.chunks_exact(self.width).enumerate() {
            let p = self.base + i * self.stride;
            y[p..p + self.width].copy_from_slice(row);
        }
    }
}

fn shape() -> Error {
    Error::Shape("accelerated attention shape".into())
}

pub(super) fn forward(
    time: usize,
    slopes: &[f64],
    width: usize,
    inputs: (&[f64], &[f64], &[f64]),
    out: &mut [f64],
) -> Result<Vec<f64>> {
    apply::<true>(time, slopes, width, inputs, out)
}

pub(super) fn apply<const RECORD: bool>(
    time: usize,
    slopes: &[f64],
    width: usize,
    inputs: (&[f64], &[f64], &[f64]),
    out: &mut [f64],
) -> Result<Vec<f64>> {
    let (q, k, v) = inputs;
    let stride = width * slopes.len();
    let scale = math::inv_sqrt(width);
    let mut saved = if RECORD {
        Vec::with_capacity(out.len() / width * (time + 1) / 2)
    } else {
        Vec::new()
    };
    for start in (0..out.len()).step_by(time * stride) {
        for (h, &slope) in slopes.iter().enumerate() {
            let head = Slice {
                base: start + h * width,
                time,
                width,
                stride,
            };
            let mut p = product(
                &head.get(q),
                Plain,
                &head.get(k),
                Transpose,
                time,
                time,
                width,
            )
            .ok_or_else(shape)?;
            for (i, row) in p.chunks_exact_mut(time).enumerate() {
                let (valid, masked) = row.split_at_mut(i + 1);
                masked.fill(0.);
                let mut max = f64::NEG_INFINITY;
                for (j, x) in valid.iter_mut().enumerate() {
                    *x = *x * scale - slope * (i - j) as f64;
                    max = max.max(*x);
                }
                let mut sum = 0.;
                for x in valid.iter_mut() {
                    *x = (*x - max).exp();
                    sum += *x;
                }
                if !sum.is_finite() {
                    return Err(Error::NonFinite("attention softmax".into()));
                }
                for x in valid.iter_mut() {
                    *x /= sum;
                }
                if RECORD {
                    saved.extend_from_slice(valid);
                }
            }
            let y = product(&p, Plain, &head.get(v), Plain, time, width, time).ok_or_else(shape)?;
            head.set(out, &y);
        }
    }
    Ok(saved)
}

pub(super) fn backward(
    time: usize,
    heads: usize,
    width: usize,
    saved: &[f64],
    inputs: (&[f64], &[f64], &[f64]),
    delta: &[f64],
    grads: (&mut [f64], &mut [f64], &mut [f64]),
) -> Result<()> {
    let (q, k, v) = inputs;
    let (dq, dk, dv) = grads;
    let stride = width * heads;
    let scale = math::inv_sqrt(width);
    let mut p = vec![0.; time * time];
    let mut pos = 0;
    for start in (0..delta.len()).step_by(time * stride) {
        for h in 0..heads {
            let head = Slice {
                base: start + h * width,
                time,
                width,
                stride,
            };
            for (i, row) in p.chunks_exact_mut(time).enumerate() {
                row[..=i].copy_from_slice(&saved[pos..pos + i + 1]);
                pos += i + 1;
            }
            let dy = head.get(delta);
            let values = product(&p, Transpose, &dy, Plain, time, width, time).ok_or_else(shape)?;
            head.set(dv, &values);
            let mut ds = product(&dy, Plain, &head.get(v), Transpose, time, time, width)
                .ok_or_else(shape)?;
            for (i, (row, prob)) in ds
                .chunks_exact_mut(time)
                .zip(p.chunks_exact(time))
                .enumerate()
            {
                let (valid, masked) = row.split_at_mut(i + 1);
                masked.fill(0.);
                let mean = valid.iter().zip(prob).map(|(a, b)| a * b).sum::<f64>();
                for (x, &pr) in valid.iter_mut().zip(prob) {
                    *x = pr * (*x - mean) * scale;
                }
            }
            let queries =
                product(&ds, Plain, &head.get(k), Plain, time, width, time).ok_or_else(shape)?;
            let keys = product(&ds, Transpose, &head.get(q), Plain, time, width, time)
                .ok_or_else(shape)?;
            head.set(dq, &queries);
            head.set(dk, &keys);
        }
    }
    debug_assert_eq!(pos, saved.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::{
        Tape,
        multimodal::{Mixer, mix},
    };
    #[test]
    fn causal_products_match_scalar_forward_and_all_three_vjps() {
        for mode in [Mixer::Relative(3), Mixer::Transformer(3)] {
            for time in [32, 65] {
                let run = |fast| {
                    let rows = 2 * time;
                    let mut tape = Tape::new();
                    tape.accelerate = fast;
                    let values = |seed: f64| {
                        (0..rows * 24)
                            .map(|i| (i as f64 * seed).sin())
                            .collect::<Vec<f64>>()
                    };
                    let args = [0.11, 0.12, 0.17]
                        .map(|a| tape.constant(vec![rows, 24], values(a)).unwrap());
                    let y = mix::mix(&mut tape, mode, time, args, None, &[], None).unwrap();
                    let mut result = tape.node_value(y).data().to_vec();
                    let mut grads = tape.backward_retaining(y, values(0.35), args).unwrap();
                    for id in args {
                        result.extend(grads[id.index()].take().unwrap());
                    }
                    result
                };
                for (a, b) in run(true).iter().zip(run(false)) {
                    assert!((a - b).abs() < 1e-12, "{mode:?} {a} {b}");
                }
            }
        }
    }
}
