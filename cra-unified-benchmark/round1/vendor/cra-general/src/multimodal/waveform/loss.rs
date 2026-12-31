//! Multiresolution waveform loss in standardized coordinates and in
//! standardized electrode space. This operator has an analytic pullback.
use super::*;
use std::sync::OnceLock;
const H: usize = HORIZON;
const TAU: f64 = 0.05;

#[derive(Clone, Copy, Default, Debug, Serialize)]
pub struct Loss {
    pub mse: f64,
    pub amplitude: f64,
    pub structure: f64,
    pub total: f64,
}

struct Bin {
    re: [f64; H],
    im: [f64; H],
    mult: f64,
}
struct Frame {
    start: usize,
    n: usize,
    mass: f64,
    q: [f64; H],
    bins: Vec<Bin>,
}

fn frames() -> &'static [Frame] {
    static FRAMES: OnceLock<Vec<Frame>> = OnceLock::new();
    FRAMES.get_or_init(|| {
        let mut denom = [0.; H];
        let mut windows = Vec::new();
        for (n, offsets) in [(25, &[0][..]), (15, &[0, 5, 10]), (10, &[0, 5, 10, 15])] {
            for &start in offsets {
                let g: [f64; H] = std::array::from_fn(|i| {
                    if !(start..start + n).contains(&i) {
                        return 0.;
                    }
                    let v = if n == H {
                        1.
                    } else {
                        let t = (i - start) as f64 / (n - 1) as f64;
                        (0.5 - 0.5 * (std::f64::consts::TAU * t).cos())
                            / (offsets.len() as f64).sqrt()
                    };
                    denom[i] += v * v;
                    v
                });
                windows.push((start, n, g));
            }
        }
        windows
            .into_iter()
            .map(|(start, n, mut g)| {
                for (x, z) in g.iter_mut().zip(denom) {
                    *x /= z.sqrt();
                }
                let mass = linalg::dot(&g, &g);
                let q = g.map(|x| x * x / mass);
                let bins = (0..=n / 2)
                    .map(|r| {
                        let mut re = [0.; H];
                        let mut im = [0.; H];
                        for i in start..start + n {
                            let (s, c) = (-std::f64::consts::TAU * (r * (i - start)) as f64
                                / n as f64)
                                .sin_cos();
                            re[i] = c * g[i] / (n as f64).sqrt();
                            im[i] = s * g[i] / (n as f64).sqrt();
                        }
                        let mult = if r == 0 || 2 * r == n { 1. } else { 2. };
                        Bin { re, im, mult }
                    })
                    .collect();
                Frame {
                    start,
                    n,
                    mass,
                    q,
                    bins,
                }
            })
            .collect()
    })
}

fn frequency(x: &[f64], y: &[f64], dx: &mut [f64], w: f64, alpha: f64, loss: &mut Loss) {
    for f in frames() {
        let range = f.start..f.start + f.n;
        let mut u = 0.;
        let mut v = 0.;
        for i in range.clone() {
            u += f.q[i] * x[i];
            v += f.q[i] * y[i];
        }
        let mut xx = TAU * TAU;
        let mut yy = xx;
        let mut xy = xx;
        for i in range.clone() {
            let (a, b) = (x[i] - u, y[i] - v);
            xx += f.q[i] * a * a;
            yy += f.q[i] * b * b;
            xy += f.q[i] * a * b;
        }
        let (ix, iy) = (1. / xx.sqrt(), 1. / yy.sqrt());
        let corr = xy * ix * iy;
        // Half the squared distance of the two unit augmented vectors
        // avoids cancellation in 1 - correlation near a perfect forecast.
        let mut dist = (TAU * (ix - iy)).powi(2);
        for i in range.clone() {
            let (a, b) = (x[i] - u, y[i] - v);
            dist += f.q[i] * (a * ix - b * iy).powi(2);
            dx[i] += w * 0.05 * alpha * f.mass * f.q[i] * (corr * a / xx - b * ix * iy);
        }
        loss.structure += 0.5 * w * f.mass * dist;
    }
}

#[cfg(any(test, not(all(feature = "accelerate", target_os = "macos"))))]
fn scalar_amplitude(x: &[f64], y: &[f64], dx: &mut [f64], w: f64, alpha: f64, loss: &mut Loss) {
    for f in frames() {
        let range = f.start..f.start + f.n;
        for r in &f.bins {
            let (mut a, mut b, mut c, mut d) = (0., 0., 0., 0.);
            for i in range.clone() {
                a += r.re[i] * x[i];
                b += r.im[i] * x[i];
                c += r.re[i] * y[i];
                d += r.im[i] * y[i];
            }
            let amp = (a * a + b * b + 1e-8).sqrt();
            let delta = amp - (c * c + d * d + 1e-8).sqrt();
            loss.amplitude += w * r.mult * delta * delta;
            let scale = w * r.mult * 0.5 * alpha * delta / amp;
            for i in range.clone() {
                dx[i] += scale * (a * r.re[i] + b * r.im[i]);
            }
        }
    }
}

/// One real analysis matrix for every overlapping frame. Its transpose
/// is also the exact adjoint. Do not approximate the real/imaginary norms.
#[cfg(any(test, all(feature = "accelerate", target_os = "macos")))]
fn packed_amplitude(x: &[f64], y: &[f64], dx: &mut [f64], w: f64, alpha: f64, loss: &mut Loss) {
    use linalg::{mm, mm_t};
    static BASIS: OnceLock<(Vec<f64>, Vec<f64>)> = OnceLock::new();
    let (basis, multiplicity) = BASIS.get_or_init(|| {
        let mut rows = Vec::new();
        let mut mult = Vec::new();
        for f in frames() {
            for r in &f.bins {
                rows.extend(r.re);
                rows.extend(r.im);
                mult.push(r.mult);
            }
        }
        (rows, mult)
    });
    let mut a = mm_t(x, basis, H);
    let b = mm_t(y, basis, H);
    for ((u, v), m) in a
        .chunks_exact_mut(2)
        .zip(b.chunks_exact(2))
        .zip(multiplicity.iter().cycle())
    {
        let amp = (u[0] * u[0] + u[1] * u[1] + 1e-8).sqrt();
        let delta = amp - (v[0] * v[0] + v[1] * v[1] + 1e-8).sqrt();
        loss.amplitude += w * m * delta * delta;
        let factor = w * m * 0.5 * alpha * delta / amp;
        u[0] *= factor;
        u[1] *= factor;
    }
    for (g, d) in dx.iter_mut().zip(mm(&a, basis, multiplicity.len() * 2)) {
        *g += d;
    }
}

fn terms(x: &[f64], y: &[f64], w: f64, alpha: f64, loss: &mut Loss) -> Vec<f64> {
    let w = w / x.len() as f64;
    let mut grad = vec![0.; x.len()];
    for ((a, b), dx) in x
        .chunks_exact(H)
        .zip(y.chunks_exact(H))
        .zip(grad.chunks_exact_mut(H))
    {
        for i in 0..H {
            let delta = a[i] - b[i];
            loss.mse += w * delta * delta;
            dx[i] = 2. * w * delta;
        }
        if alpha > 0. {
            frequency(a, b, dx, w, alpha, loss);
            #[cfg(not(all(feature = "accelerate", target_os = "macos")))]
            scalar_amplitude(a, b, dx, w, alpha, loss);
        }
    }
    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    if alpha > 0. {
        packed_amplitude(x, y, &mut grad, w, alpha, loss);
    }
    grad
}

impl Projection {
    fn standardized(&self, z: &[f64]) -> Vec<f64> {
        let mut x = self.decode(z);
        for (i, row) in x.chunks_exact_mut(H).enumerate() {
            for v in row {
                *v = (*v - self.sensor_mean[i]) / self.sensor_scale[i];
            }
        }
        x
    }
    /// One [40,25] example. Returns the scalar objective and its derivative
    /// with respect to the standardized projection-space prediction. Spectral
    /// terms are skipped when inactive. Continuous progress is in epochs.
    pub fn objective(
        &self,
        prediction: &[f64],
        target: &[f64],
        epoch: f64,
    ) -> Result<(Loss, Vec<f64>)> {
        self.validate()?;
        check(prediction, COORDINATES * H, "waveform prediction")?;
        check(target, COORDINATES * H, "waveform target")?;
        if !epoch.is_finite() || epoch < 0. {
            return Err(Error::Config("invalid epoch".into()));
        }
        self.loss(prediction, target, epoch)
    }
    pub(super) fn loss(&self, x: &[f64], y: &[f64], epoch: f64) -> Result<(Loss, Vec<f64>)> {
        let alpha = ((epoch - 5.) / 15.).clamp(0., 1.);
        let mut loss = Loss::default();
        let mut grad = terms(x, y, 0.8, alpha, &mut loss);
        let dx = terms(
            &self.standardized(x),
            &self.standardized(y),
            0.2,
            alpha,
            &mut loss,
        );
        for (a, b) in grad.iter_mut().zip(self.standardized_gradient(&dx)) {
            *a += b;
        }
        loss.total = loss.mse + alpha * (0.25 * loss.amplitude + 0.05 * loss.structure);
        if !loss.total.is_finite() || !math::all_finite(&grad) {
            return Err(Error::NonFinite("dual-space objective".into()));
        }
        Ok((loss, grad))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packed_amplitude_and_pullback_match_direct_frame_loops() {
        let x = (0..H * COORDINATES)
            .map(|i| (i as f64 * 0.3).cos())
            .collect::<Vec<_>>();
        let y = (0..H * COORDINATES)
            .map(|i| (i as f64).sin())
            .collect::<Vec<_>>();
        let mut a = Loss::default();
        let mut b = Loss::default();
        let mut ga = vec![0.; x.len()];
        let mut gb = ga.clone();
        for ((u, v), dx) in x
            .chunks_exact(H)
            .zip(y.chunks_exact(H))
            .zip(ga.chunks_exact_mut(H))
        {
            scalar_amplitude(u, v, dx, 0.002, 0.6, &mut a);
        }
        packed_amplitude(&x, &y, &mut gb, 0.002, 0.6, &mut b);
        assert!((a.amplitude - b.amplitude).abs() < 1e-12);
        for (u, v) in ga.iter().zip(gb) {
            assert!((u - v).abs() < 1e-12);
        }
    }
    #[test]
    fn partition_of_unity_and_parseval() {
        let frames = frames();
        assert_eq!(frames.len(), 8);
        let x: Vec<_> = (0..H).map(|i| (i as f64).sin()).collect();
        let mut energy = 0.;
        for i in 0..H {
            let norm: f64 = frames.iter().map(|f| f.mass * f.q[i]).sum();
            assert!((norm - 1.).abs() < 1e-14);
        }
        for f in frames {
            for r in &f.bins {
                energy +=
                    r.mult * (linalg::dot(&r.re, &x).powi(2) + linalg::dot(&r.im, &x).powi(2));
            }
        }
        assert!((energy - linalg::dot(&x, &x)).abs() < 1e-12);
    }
    #[test]
    fn projected_and_physical_gradient_matches_centered_differences() {
        let (s, _, r) = super::super::tests::calibration();
        let p = Projection::fit(&[&s]).unwrap();
        let y = p.target(&r).unwrap();
        for epoch in [0., 5., 12., 20., 100.] {
            let (zero, d) = p.objective(&y, &y, epoch).unwrap();
            assert!(zero.total < 1e-28 && d.iter().all(|x| x.abs() < 1e-14));
            let mut x = y
                .iter()
                .enumerate()
                .map(|(i, v)| v * 0.7 + 0.1 * (i as f64).sin())
                .collect::<Vec<_>>();
            let (loss, grad) = p.objective(&x, &y, epoch).unwrap();
            if epoch <= 5. {
                assert_eq!(loss.total, loss.mse);
            } else {
                assert!(loss.total > loss.mse);
            }
            for i in [0, 8, 22, 25, 177, 539, 842, 999] {
                let eps = 1e-5;
                x[i] += eps;
                let plus = p.objective(&x, &y, epoch).unwrap().0.total;
                x[i] -= 2. * eps;
                let minus = p.objective(&x, &y, epoch).unwrap().0.total;
                x[i] += eps;
                assert!((grad[i] - (plus - minus) / (2. * eps)).abs() < 1e-9);
            }
        }
    }
}
