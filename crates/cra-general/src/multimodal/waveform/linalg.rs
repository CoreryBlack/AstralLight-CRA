//! Linear algebra for the small, source-only calibration problem. The
//! largest eigenproblem has dimension nine. No fit runs inside inference.
use super::*;

pub(super) fn transpose(a: &[f64], n: usize) -> Vec<f64> {
    let m = a.len() / n;
    let mut b = vec![0.; a.len()];
    for (i, row) in a.chunks_exact(n).enumerate() {
        for (j, &x) in row.iter().enumerate() {
            b[j * m + i] = x;
        }
    }
    b
}
pub(super) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
// Multiply [m,k] by [k,n]. Called only after validating public shapes.
pub(super) fn mm(a: &[f64], b: &[f64], k: usize) -> Vec<f64> {
    let (m, n) = (a.len() / k, b.len() / k);
    debug_assert_eq!((a.len(), b.len()), (m * k, n * k));
    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    if m * n * k >= 4000 {
        use cra_accelerate::{Op::Plain, product};
        if let Some(c) = product(a, Plain, b, Plain, m, n, k) {
            return c;
        }
    }
    let mut c = vec![0.; m * n];
    for (row, out) in a.chunks_exact(k).zip(c.chunks_exact_mut(n)) {
        for (&coef, base) in row.iter().zip(b.chunks_exact(n)) {
            for (v, x) in out.iter_mut().zip(base) {
                *v += coef * x;
            }
        }
    }
    c
}

/// [m,k] times [n,k]^T. Keep weights in their serialized orientation.
pub(super) fn mm_t(a: &[f64], b: &[f64], k: usize) -> Vec<f64> {
    let (m, n) = (a.len() / k, b.len() / k);
    debug_assert_eq!((a.len(), b.len()), (m * k, n * k));
    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    if m * n * k >= 1500 {
        use cra_accelerate::{Op::*, product};
        if let Some(c) = product(a, Plain, b, Transpose, m, n, k) {
            return c;
        }
    }
    let mut y = Vec::with_capacity(m * n);
    for row in a.chunks_exact(k) {
        for w in b.chunks_exact(k) {
            y.push(dot(row, w));
        }
    }
    y
}

fn eye(n: usize) -> Vec<f64> {
    let mut a = vec![0.; n * n];
    for i in 0..n {
        a[i * n + i] = 1.;
    }
    a
}

/// Inverse of the lower Cholesky factor, for whitening.
pub(super) fn whitening(a: &[f64], n: usize) -> Result<Vec<f64>> {
    let mut l = vec![0.; n * n];
    let mut inv = eye(n);
    for i in 0..n {
        for j in 0..=i {
            let x = a[i * n + j] - dot(&l[i * n..i * n + j], &l[j * n..j * n + j]);
            if i == j {
                if !(x > 0. && x.is_finite()) {
                    return Err(Error::Config("non-positive source covariance".into()));
                }
                l[i * n + j] = x.sqrt();
            } else {
                l[i * n + j] = x / l[j * n + j];
            }
        }
        for j in 0..=i {
            let mut y = inv[i * n + j];
            for h in j..i {
                y -= l[i * n + h] * inv[h * n + j];
            }
            inv[i * n + j] = y / l[i * n + i];
        }
    }
    Ok(inv)
}

fn rotation(aa: f64, bb: f64, ab: f64) -> (f64, f64) {
    let z = 0.5 * (bb - aa) / ab;
    let t = z.signum() / (z.abs() + z.hypot(1.));
    let c = 1. / t.hypot(1.);
    (c, c * t)
}
fn columns(a: &mut [f64], n: usize, i: usize, j: usize, c: f64, s: f64) {
    for x in a.chunks_exact_mut(n) {
        (x[i], x[j]) = (c * x[i] - s * x[j], s * x[i] + c * x[j]);
    }
}

pub(super) fn principal(between: &[f64], within: &[f64], n: usize) -> Result<Vec<f64>> {
    let w = whitening(within, n)?;
    let mut x = mm(&mm(&w, between, n), &transpose(&w, n), n);
    let mut v = eye(n);
    let norm = dot(&x, &x).sqrt();
    if !norm.is_finite() || norm <= 0. {
        return Err(Error::Config("empty source contrast".into()));
    }
    for _ in 0..80 {
        let mut done = true;
        for i in 0..n {
            for j in i + 1..n {
                let q = x[i * n + j];
                if q.abs() <= norm * 2e-15 {
                    continue;
                }
                done = false;
                let (c, s) = rotation(x[i * n + i], x[j * n + j], q);
                columns(&mut x, n, i, j, c, s);
                columns(&mut v, n, i, j, c, s);
                for h in 0..n {
                    let (a, b) = (x[i * n + h], x[j * n + h]);
                    (x[i * n + h], x[j * n + h]) = (c * a - s * b, s * a + c * b);
                }
                x[i * n + j] = 0.;
                x[j * n + i] = 0.;
            }
        }
        if done {
            let h = (0..n)
                .max_by(|&i, &j| x[i * n + i].total_cmp(&x[j * n + j]))
                .unwrap();
            // v = L^T w, so w^T = v^T L^-1.
            let mut result = mm(&transpose(&v, n)[h * n..(h + 1) * n], &w, n);
            let peak = result
                .iter()
                .max_by(|a, b| a.abs().total_cmp(&b.abs()))
                .unwrap();
            let scale = peak.signum() / dot(&result, &result).sqrt();
            for x in &mut result {
                *x *= scale;
            }
            check(&result, n, "source spatial eigenvector")?;
            return Ok(result);
        }
    }
    Err(Error::Value("source eigensolver did not converge".into()))
}

/// One-sided Jacobi SVD. Reject loss of column rank instead of returning
/// an electrode reconstruction that silently discards a spatial direction.
pub(super) fn left_inverse(a: &[f64], n: usize) -> Result<Vec<f64>> {
    let mut b = a.to_vec();
    let mut v = eye(n);
    for _ in 0..80 {
        let mut done = true;
        for i in 0..n {
            for j in i + 1..n {
                let (mut aa, mut bb, mut ab) = (0., 0., 0.);
                for row in b.chunks_exact(n) {
                    aa += row[i] * row[i];
                    bb += row[j] * row[j];
                    ab += row[i] * row[j];
                }
                if ab.abs() <= 2e-15 * (aa * bb).sqrt() {
                    continue;
                }
                done = false;
                let (c, s) = rotation(aa, bb, ab);
                columns(&mut b, n, i, j, c, s);
                columns(&mut v, n, i, j, c, s);
            }
        }
        if done {
            let mut t = transpose(&b, n);
            for col in t.chunks_exact_mut(a.len() / n) {
                let lambda = dot(col, col);
                if !lambda.is_finite() || lambda <= 1e-24 {
                    return Err(Error::Config("rank-deficient source subspace".into()));
                }
                for x in col {
                    *x /= lambda;
                }
            }
            return Ok(mm(&v, &t, n));
        }
    }
    Err(Error::Value("source SVD did not converge".into()))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dominant_generalized_eigenvector_has_small_residual() {
        let a = [3., -2., 0., -2., 5., 1., 0., 1., 1.];
        let b = [2., 1., 0., 1., 3., 1., 0., 1., 4.];
        let w = principal(&a, &b, 3).unwrap();
        let x = mm(&a, &w, 3);
        let y = mm(&b, &w, 3);
        let lambda = dot(&x, &w) / dot(&y, &w);
        assert!(lambda > 3. && (dot(&w, &w) - 1.).abs() < 1e-12);
        for (a, b) in x.iter().zip(y) {
            assert!((a - lambda * b).abs() < 1e-12);
        }
        assert!(whitening(&[1., 1., 1., 1.], 2).is_err());
    }
    #[test]
    fn tall_pseudoinverse_and_rank_failure() {
        let x: Vec<_> = (0..360)
            .map(|i| (((i * i + 23) % 157) as f64).sin())
            .collect();
        let a = left_inverse(&x, 9).unwrap();
        for (v, w) in mm(&a, &x, 40).iter().zip(eye(9)) {
            assert!((v - w).abs() < 1e-12);
        }
        assert!(left_inverse(&[1.; 360], 9).is_err());
    }
}
