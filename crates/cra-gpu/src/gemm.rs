use std::ffi::c_void;
use std::ptr::{NonNull, null_mut};
use std::rc::Rc;

use crate::ffi::Blas;
use crate::{Error, Result, check};

use super::{DeviceBuffer, Stream, StreamState, nonnull};

// CUDA 12 cuBLAS ABI: 32-bit float storage, FP32 pedantic compute, default algorithm.
const F32: i32 = 0;
const COMPUTE_F32_PEDANTIC: i32 = 69;
const DEFAULT_ALGORITHM: i32 = -1;

/// Row-major matrices, with contiguous batches. A batch of one may be shared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub batch: usize,
    pub transpose: bool,
}

impl Matrix {
    fn extent(self) -> Result<usize> {
        if self.rows == 0 || self.cols == 0 || self.batch == 0 {
            return Err(Error::Invalid("empty GEMM dimension"));
        }
        self.rows
            .checked_mul(self.cols)
            .and_then(|n| n.checked_mul(self.batch))
            .ok_or(Error::Overflow)
    }
    fn effective(self) -> (usize, usize) {
        if self.transpose {
            (self.cols, self.rows)
        } else {
            (self.rows, self.cols)
        }
    }
    fn stride(self) -> Result<i64> {
        if self.batch == 1 {
            return Ok(0);
        }
        dim64(self.rows.checked_mul(self.cols).ok_or(Error::Overflow)?)
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Plan {
    m: i32,
    n: i32,
    k: i32,
    op: [i32; 2],
    ld: [i32; 3],
    strides: [i64; 3],
    batch: i32,
}

impl Plan {
    fn new(a: Matrix, b: Matrix, c: Matrix, elements: [usize; 3]) -> Result<Self> {
        if [a.extent()?, b.extent()?, c.extent()?] != elements {
            return Err(Error::Invalid("GEMM buffer extents"));
        }
        let (m, k) = a.effective();
        let (other_k, n) = b.effective();
        if k != other_k
            || c.transpose
            || (c.rows, c.cols) != (m, n)
            || (a.batch != 1 && a.batch != c.batch)
            || (b.batch != 1 && b.batch != c.batch)
        {
            return Err(Error::Invalid("GEMM shape or batch"));
        }
        // Flatten the common shared-right projection without materializing copies
        // or depending on zero-stride support in the strided cuBLAS interface.
        let flattened = c.batch > 1 && a.batch == c.batch && b.batch == 1 && !a.transpose;
        if c.batch > 1 && !flattened && (a.batch != c.batch || b.batch != c.batch) {
            return Err(Error::Invalid("unsupported broadcast GEMM layout"));
        }
        let (m, batch) = if flattened {
            (m.checked_mul(c.batch).ok_or(Error::Overflow)?, 1)
        } else {
            (m, c.batch)
        };
        // In column-major storage the identical bytes represent C^T = B^T A^T.
        Ok(Self {
            m: dim(n)?,
            n: dim(m)?,
            k: dim(k)?,
            op: [b.transpose.into(), a.transpose.into()],
            ld: [dim(b.cols)?, dim(a.cols)?, dim(c.cols)?],
            strides: if batch == 1 {
                [0; 3]
            } else {
                [b.stride()?, a.stride()?, c.stride()?]
            },
            batch: dim(batch)?,
        })
    }
}

fn dim(n: usize) -> Result<i32> {
    i32::try_from(n).map_err(|_| Error::Overflow)
}
fn dim64(n: usize) -> Result<i64> {
    i64::try_from(n).map_err(|_| Error::Overflow)
}

/// Reusable cuBLAS handle bound to one stream. No TF32/BF16 fallback. Exact
/// restart determinism on a pinned driver/toolkit/device is a separate gate.
pub struct Gemm {
    blas: Blas,
    handle: NonNull<c_void>,
    stream: Rc<StreamState>,
}

impl Gemm {
    pub(super) fn is_bound_to(&self, stream: &Stream) -> bool {
        Rc::ptr_eq(&self.stream, &stream.0)
    }

    pub fn new(stream: &Stream) -> Result<Self> {
        let blas = Blas::load()?;
        let handle = stream.0.ctx.with(|_| {
            let mut handle = null_mut();
            check("cublasCreate", unsafe { (blas.create)(&mut handle) })?;
            nonnull(handle)
        })?;
        let gemm = Self {
            blas,
            handle,
            stream: stream.0.clone(),
        };
        gemm.stream.ctx.with(|_| {
            check("cublasSetStream", unsafe {
                (gemm.blas.stream)(handle.as_ptr(), gemm.stream.handle.as_ptr())
            })?;
            check("cublasSetPointerMode HOST", unsafe {
                (gemm.blas.pointer_mode)(handle.as_ptr(), 0)
            })
        })?;
        Ok(gemm)
    }

    /// Launch `C = alpha * op(A) @ op(B) + beta * C`. The transpose flags also
    /// express the two analytic matmul gradient products. C cannot alias A/B.
    pub fn multiply(
        &mut self,
        a: (&DeviceBuffer<f32>, Matrix),
        b: (&DeviceBuffer<f32>, Matrix),
        c: (&mut DeviceBuffer<f32>, Matrix),
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        let (a, da) = a;
        let (b, db) = b;
        let (c, dc) = c;
        if ![a, b, &*c]
            .iter()
            .all(|p| Rc::ptr_eq(&self.stream.ctx, &p.ctx))
            || !alpha.is_finite()
            || !beta.is_finite()
            || !a.initialized.get()
            || !b.initialized.get()
            || (beta != 0.0 && !c.initialized.get())
        {
            return Err(Error::Invalid("GEMM context, scalar or unwritten operand"));
        }
        let p = Plan::new(da, db, dc, [a.len, b.len, c.len])?;
        let alpha = (&raw const alpha).cast();
        let beta = (&raw const beta).cast();
        let [l0, l1, lc] = p.ld;
        let [op0, op1] = p.op;
        // cuBLAS accepts C device pointers, unlike Driver API CUdeviceptr integers.
        let a_ptr = std::ptr::without_provenance::<c_void>(a.ptr as usize);
        let b_ptr = std::ptr::without_provenance::<c_void>(b.ptr as usize);
        let c_ptr = std::ptr::without_provenance_mut::<c_void>(c.ptr as usize);
        c.initialized.set(false);
        self.stream.ctx.with_pending(|_| {
            let handle = self.handle.as_ptr();
            let status = if p.batch == 1 {
                unsafe {
                    (self.blas.gemm)(
                        handle,
                        op0,
                        op1,
                        p.m,
                        p.n,
                        p.k,
                        alpha,
                        b_ptr,
                        F32,
                        l0,
                        a_ptr,
                        F32,
                        l1,
                        beta,
                        c_ptr,
                        F32,
                        lc,
                        COMPUTE_F32_PEDANTIC,
                        DEFAULT_ALGORITHM,
                    )
                }
            } else {
                let [s0, s1, sc] = p.strides;
                unsafe {
                    (self.blas.batched)(
                        handle,
                        op0,
                        op1,
                        p.m,
                        p.n,
                        p.k,
                        alpha,
                        b_ptr,
                        F32,
                        l0,
                        s0,
                        a_ptr,
                        F32,
                        l1,
                        s1,
                        beta,
                        c_ptr,
                        F32,
                        lc,
                        sc,
                        p.batch,
                        COMPUTE_F32_PEDANTIC,
                        DEFAULT_ALGORITHM,
                    )
                }
            };
            check("cublasGemmEx/StridedBatchedEx FP32 pedantic", status)
        })?;
        c.initialized.set(true);
        Ok(())
    }
}

impl Drop for Gemm {
    fn drop(&mut self) {
        self.stream.ctx.release("cublasDestroy", |_| unsafe {
            (self.blas.destroy)(self.handle.as_ptr())
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const fn mat(rows: usize, cols: usize, batch: usize, transpose: bool) -> Matrix {
        Matrix {
            rows,
            cols,
            batch,
            transpose,
        }
    }

    #[test]
    fn row_major_forward_and_both_vjp_plans() {
        let x = mat(2, 3, 4, false);
        let w = mat(5, 3, 1, false);
        let y = mat(2, 5, 4, false);
        let t = |m| Matrix {
            transpose: true,
            ..m
        };
        let p = Plan::new(x, t(w), y, [24, 15, 40]).unwrap();
        assert_eq!(
            p,
            Plan {
                m: 5,
                n: 8,
                k: 3,
                op: [1, 0],
                ld: [3, 3, 5],
                strides: [0; 3],
                batch: 1
            }
        );
        let batched = Plan::new(x, t(mat(5, 3, 4, false)), y, [24, 60, 40]).unwrap();
        assert_eq!(
            batched,
            Plan {
                m: 5,
                n: 2,
                k: 3,
                op: [1, 0],
                ld: [3, 3, 5],
                strides: [15, 6, 10],
                batch: 4
            }
        );
        let dx = Plan::new(y, w, x, [40, 15, 24]).unwrap();
        assert_eq!((dx.m, dx.n, dx.k, dx.op), (3, 8, 5, [0, 0]));
        let dw = Plan::new(t(mat(8, 5, 1, false)), mat(8, 3, 1, false), w, [40, 24, 15]).unwrap();
        assert_eq!((dw.m, dw.n, dw.k, dw.op), (3, 5, 8, [0, 1]));
    }

    #[test]
    fn rejects_shape_and_extent_before_device_access() {
        let x = mat(2, 3, 4, false);
        let y = mat(3, 5, 1, false);
        assert!(matches!(
            Plan::new(x, y, mat(2, 5, 4, false), [24, 15, 39]),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            Plan::new(x, y, mat(2, 5, 2, false), [24, 15, 20]),
            Err(Error::Invalid(_))
        ));
        assert_eq!(mat(2, usize::MAX, 2, false).extent(), Err(Error::Overflow));
    }
}
