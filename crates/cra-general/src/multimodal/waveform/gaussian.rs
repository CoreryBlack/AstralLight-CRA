//! Vector-sized hidden layers of the full four-stream model. Evaluate
//! x Phi(x) and its derivative from the same local degree-seven series.
//! The largest distance to a node is 1/128. Only the accelerated path
//! uses the approximation, with the direct erf implementation as oracle.
use crate::math;
use std::sync::OnceLock;
const R: usize = 64;
const LIMIT: usize = 9;
type Series = [f64; 8];

fn coefficients() -> &'static [Series] {
    static TABLE: OnceLock<Vec<Series>> = OnceLock::new();
    TABLE.get_or_init(|| {
        (0..=2 * LIMIT * R)
            .map(|i| {
                let x = i as f64 / R as f64 - LIMIT as f64;
                let mut coeff = [0.; 8];
                let mut derivatives = [0.; 8];
                derivatives[0] = 0.5 * (1. + math::erf::erf(x / std::f64::consts::SQRT_2));
                derivatives[1] = (-x * x * 0.5).exp() / (2. * std::f64::consts::PI).sqrt();
                // Phi^(k+1) = -x Phi^k - (k-1) Phi^(k-1) for k >= 1.
                for k in 1..7 {
                    derivatives[k + 1] = -x * derivatives[k] - (k - 1) as f64 * derivatives[k - 1];
                }
                coeff[0] = x * derivatives[0];
                let mut factorial = 1.;
                for k in 1..=7 {
                    factorial *= k as f64;
                    coeff[k] = (x * derivatives[k] + k as f64 * derivatives[k - 1]) / factorial;
                }
                coeff
            })
            .collect()
    })
}

#[inline]
fn at(table: &[Series], x: f64) -> (f64, f64) {
    if !x.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    if x.abs() >= LIMIT as f64 {
        return if x > 0. { (x, 1.) } else { (-0., 0.) };
    }
    let i = (x * R as f64 + (LIMIT * R) as f64 + 0.5) as usize;
    let t = x - (i as f64 / R as f64 - LIMIT as f64);
    let a = &table[i];
    let mut y = a[7];
    let mut g = 0.;
    for j in (0..7).rev() {
        g = g * t + y;
        y = y * t + a[j];
    }
    (y, g)
}
pub(super) fn forward(x: &mut [f64]) {
    let table = coefficients();
    for v in x {
        *v = at(table, *v).0;
    }
}
pub(super) fn apply(t: &mut crate::Tape, x: crate::NodeId) -> crate::Result<crate::NodeId> {
    let table = coefficients();
    crate::tape::ops_elementwise::pointwise(t, "native GELU", &crate::tape::Check::Full, x, |v| {
        at(table, v)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn comparison_includes_tails_boundaries_and_midpoints() {
        let table = coefficients();
        for j in -11 * 8192..=11 * 8192 {
            let x = j as f64 / 8192.;
            let (f, g) = at(table, x);
            assert!((f - math::erf::gelu(x)).abs() < 5e-15, "GELU {x}");
            assert!((g - math::erf::gelu_deriv(x)).abs() < 5e-15, "gradient {x}");
        }
    }
}
