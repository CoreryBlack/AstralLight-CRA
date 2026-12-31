//! The 50-sample grid is never decimated. Fixed real bases are shared
//! across every batch, band, coordinate and subject. All offsets are
//! relative to the last observed point (0), not the first prediction (1).
use super::*;
use std::{f64::consts::TAU, sync::OnceLock};
const N: usize = HISTORY;
const BINS: usize = N / 2 + 1;
pub(super) const PHASE: usize = 19;
pub(super) const STREAMS: usize = 4;
const FIRST: usize = 2;

struct Bases {
    analysis: Vec<f64>,
    views: Vec<f64>,
    future: Vec<f64>,
}
fn synth(bin: usize, offset: f64) -> [f64; 2] {
    let (s, c) = (TAU * bin as f64 * offset / N as f64).sin_cos();
    let m = if bin == 0 || bin * 2 == N { 1. } else { 2. };
    [m * c, -m * s]
}
fn bases() -> &'static Bases {
    static BASIS: OnceLock<Bases> = OnceLock::new();
    BASIS.get_or_init(|| {
        let mut analysis = Vec::new();
        let mut views = vec![0.; 2 * BINS * 3 * N];
        let mut future = vec![0.; HORIZON * 2 * PHASE];
        for n in 0..N {
            let delta = n as f64 - (N - 1) as f64;
            for r in 0..BINS {
                let (s, c) = (-TAU * r as f64 * delta / N as f64).sin_cos();
                analysis.extend([c / N as f64, s / N as f64]);
                let which = match r {
                    0..=3 => 2,
                    4..=6 => 1,
                    _ => 0,
                };
                for (i, v) in synth(r, delta).into_iter().enumerate() {
                    views[(2 * r + i) * 3 * N + which * N + n] = v;
                }
            }
        }
        for r in 0..PHASE {
            for t in 0..HORIZON {
                for (i, v) in synth(FIRST + r, (t + 1) as f64).into_iter().enumerate() {
                    future[t * 2 * PHASE + 2 * r + i] = v;
                }
            }
        }
        Bases {
            analysis,
            views,
            future,
        }
    })
}
pub(super) fn analysis(x: &[f64]) -> Vec<f64> {
    linalg::mm(x, &bases().analysis, N)
}
pub(super) fn components(x: &[f64]) -> Vec<f64> {
    linalg::mm(&analysis(x), &bases().views, 2 * BINS)
}
pub(super) fn future() -> &'static [f64] {
    &bases().future
}

/// One-sided boundary-anchored coefficients. The returned rows use
/// full/high/mid/low order. Frequencies are 0,5,...,125 Hz.
pub(super) fn features(x: &[f64], phase: bool) -> Features {
    let c = linalg::mm(x, &bases().analysis, N);
    let parts = linalg::mm(&c, &bases().views, 2 * BINS);
    let mut f = Features::default();
    f.seasonal.reserve(STREAMS * x.len());
    f.trend.reserve(STREAMS * x.len());
    for (original, filtered) in x.chunks_exact(N).zip(parts.chunks_exact(3 * N)) {
        for row in std::iter::once(original).chain(filtered.chunks_exact(N)) {
            let mut sum = 12. * row[0] + row[..=12].iter().sum::<f64>();
            for (t, &v) in row.iter().enumerate() {
                let trend = sum / 25.;
                f.trend.push(trend);
                f.seasonal.push(v - trend);
                sum += row[(t + 13).min(N - 1)] - row[t.saturating_sub(12)];
            }
        }
    }
    if phase {
        describe(&mut f, &c);
    }
    f
}

/// Only the boundary descriptors are needed once the linear encoder is folded.
pub(super) fn phase_only(x: &[f64]) -> Features {
    let c = linalg::mm(x, &bases().analysis, N);
    let mut f = Features::default();
    describe(&mut f, &c);
    f
}
fn describe(f: &mut Features, c: &[f64]) {
    let n = c.len() / (2 * BINS) * PHASE;
    f.descriptors.reserve(6 * n);
    f.coeff.reserve(2 * n);
    for row in c.chunks_exact(2 * BINS) {
        for r in FIRST..FIRST + PHASE {
            let (a, b) = (row[2 * r], row[2 * r + 1]);
            let amp = (a * a + b * b + 1e-12).sqrt();
            f.descriptors
                .extend([a, b, amp.ln_1p(), a / amp, b / amp, r as f64 / N as f64]);
            f.coeff.extend([a, b]);
        }
    }
}

#[derive(Default)]
pub(super) struct Features {
    pub seasonal: Vec<f64>,
    pub trend: Vec<f64>,
    pub descriptors: Vec<f64>,
    pub coeff: Vec<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_masks_sum_back_and_boundary_has_correct_sign() {
        let phase = 0.43;
        for r in 0..BINS {
            let signal = |n: usize| (TAU * r as f64 * n as f64 / N as f64 + phase).cos();
            let x = (0..N).map(signal).collect::<Vec<_>>();
            let f = features(&x, true);
            let mask = match r {
                0..=3 => 3,
                4..=6 => 2,
                _ => 1,
            };
            for i in 0..N {
                let full = |j: usize| f.seasonal[j * N + i] + f.trend[j * N + i];
                assert!((full(0) - x[i]).abs() < 1e-12);
                assert!((full(1) + full(2) + full(3) - x[i]).abs() < 1e-12);
                assert!((full(mask) - x[i]).abs() < 1e-12);
                let expected = (i..i + 25)
                    .map(|t| x[t.saturating_sub(12).min(N - 1)])
                    .sum::<f64>()
                    / 25.;
                assert!((expected - f.trend[i]).abs() < 1e-12);
            }
            let out = linalg::mm(future(), &f.coeff, PHASE * 2);
            for (j, v) in out.into_iter().enumerate() {
                let desired = if (2..=20).contains(&r) {
                    signal(N + j)
                } else {
                    0.
                };
                assert!((v - desired).abs() < 1e-12);
            }
        }
    }
}
