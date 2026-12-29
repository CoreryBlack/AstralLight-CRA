//! Optional checked, row-major f64 kernels for experiments on macOS.
//! Keep the C ABI outside the safe model and autodiff crates.
#![cfg(target_os = "macos")]

use std::ffi::c_int;

// Accelerate's LP64 CBLAS interface (32-bit dimensions and leading dimensions).
const ROW: c_int = 101;
const NO: c_int = 111;
const TRANS: c_int = 112;

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_dgemm(
        order: c_int,
        trans_a: c_int,
        trans_b: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: f64,
        a: *const f64,
        lda: c_int,
        b: *const f64,
        ldb: c_int,
        beta: f64,
        c: *mut f64,
        ldc: c_int,
    );
    fn cblas_dgemv(
        order: c_int,
        trans_a: c_int,
        m: c_int,
        n: c_int,
        alpha: f64,
        a: *const f64,
        lda: c_int,
        x: *const f64,
        inc_x: c_int,
        beta: f64,
        y: *mut f64,
        inc_y: c_int,
    );
}

#[derive(Clone, Copy)]
pub enum Op {
    Plain,
    Transpose,
}

impl Op {
    fn code(self) -> c_int {
        match self {
            Self::Plain => NO,
            Self::Transpose => TRANS,
        }
    }
}

/// Compute a row-major matrix times one vector, overwriting an existing
/// result buffer. No pointer is passed to BLAS for a rejected shape.
pub fn matvec(matrix: &[f64], x: &[f64], y: &mut [f64]) -> Option<()> {
    let (n, k) = (y.len(), x.len());
    if n == 0 || k == 0 || n.checked_mul(k)? != matrix.len() || matrix.len() > c_int::MAX as usize {
        return None;
    }
    // SAFETY: dimensions and stride fit the LP64 ABI and match the slices.
    // The exclusive output does not alias either of the immutable inputs.
    unsafe {
        cblas_dgemv(
            ROW,
            NO,
            n as c_int,
            k as c_int,
            1.,
            matrix.as_ptr(),
            k as c_int,
            x.as_ptr(),
            1,
            0.,
            y.as_mut_ptr(),
            1,
        );
    }
    Some(())
}

/// `op(A)[m,k] × op(B)[k,n]`. Refuse incompatible shapes and sizes
/// before any pointer can cross the FFI. No overlapping output buffers.
pub fn product(
    a: &[f64],
    op_a: Op,
    b: &[f64],
    op_b: Op,
    m: usize,
    n: usize,
    k: usize,
) -> Option<Vec<f64>> {
    let output = m.checked_mul(n)?;
    if m == 0
        || n == 0
        || k == 0
        || m.checked_mul(k)? != a.len()
        || k.checked_mul(n)? != b.len()
        || a.len().max(b.len()).max(output) > c_int::MAX as usize
    {
        return None;
    }
    let (m, n, k) = (m as c_int, n as c_int, k as c_int);
    let lda = if matches!(op_a, Op::Transpose) { m } else { k };
    let ldb = if matches!(op_b, Op::Transpose) { k } else { n };
    let mut y = vec![0.; output];
    // SAFETY: both immutable inputs have exactly the required matrix sizes.
    // lda and ldb are the actual untransposed row strides. y is fresh, has
    // m*n elements, and no pointers are retained after the synchronous call.
    unsafe {
        if m == 1 && matches!(op_b, Op::Transpose) {
            // A is a contiguous vector even for a transposed column.
            matvec(b, a, &mut y)?;
        } else if m == 1 {
            cblas_dgemv(
                ROW,
                TRANS,
                k,
                n,
                1.,
                b.as_ptr(),
                n,
                a.as_ptr(),
                1,
                0.,
                y.as_mut_ptr(),
                1,
            );
        } else {
            cblas_dgemm(
                ROW,
                op_a.code(),
                op_b.code(),
                m,
                n,
                k,
                1.,
                a.as_ptr(),
                lda,
                b.as_ptr(),
                ldb,
                0.,
                y.as_mut_ptr(),
                n,
            );
        }
    }
    Some(y)
}

#[cfg(test)]
mod tests {
    use super::{Op::*, product};
    #[test]
    fn transposed_and_single_row_rectangular_products() {
        for (m, n, k) in [
            (3, 5, 2),
            (1, 257, 7),
            (8, 1, 33),
            (13, 12, 1),
            (32, 24, 48),
        ] {
            for (ta, tb) in [
                (Plain, Plain),
                (Transpose, Plain),
                (Plain, Transpose),
                (Transpose, Transpose),
            ] {
                let a: Vec<_> = (0..m * k).map(|x| (x % 17) as f64 - 8.).collect();
                let b: Vec<_> = (0..k * n).map(|x| (x % 11) as f64 - 5.).collect();
                let prod = product(&a, ta, &b, tb, m, n, k).unwrap();
                for i in 0..m {
                    for j in 0..n {
                        let mut z = 0.;
                        for h in 0..k {
                            let x = match ta {
                                Plain => i * k + h,
                                Transpose => h * m + i,
                            };
                            let y = match tb {
                                Plain => h * n + j,
                                Transpose => j * k + h,
                            };
                            z += a[x] * b[y];
                        }
                        assert_eq!(prod[i * n + j], z);
                    }
                }
            }
        }
    }
    #[test]
    fn matvec_reuses_output_and_validates_both_dimensions() {
        let mut out = [1., 2.];
        let a = [-1., 2., 3., 1., -4., 3.];
        assert!(super::matvec(&a, &[0.; 2], &mut out).is_none());
        assert!(super::matvec(&a, &[0.; 3], &mut out[..1]).is_none());
        assert!(super::matvec(&[], &[], &mut out).is_none());
        assert_eq!(out, [1., 2.]);
        for i in [1., 2., -1.] {
            super::matvec(&a, &[i, 2., -1.], &mut out).unwrap();
            assert_eq!(out, [1. - i, i - 11.]);
        }
    }
    #[test]
    fn rejects_empty_overflow_and_mismatched_shapes() {
        for &(m, n, k) in &[(0, 0, 0), (1, usize::MAX, 1), (usize::MAX, 2, 2), (2, 3, 4)] {
            assert!(product(&[1.], Plain, &[2.], Transpose, m, n, k).is_none());
        }
    }
}
