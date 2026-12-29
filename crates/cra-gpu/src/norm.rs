use std::ffi::{CStr, c_void};
use std::ptr::{NonNull, null_mut};
use std::rc::Rc;

use super::{Device, DeviceBuffer, Element, Module, Stream};
use crate::ffi::{Driver, Handle};
use crate::{Error, Result, check};

const THREADS: u32 = 128;
pub const RMS_NORM_EPSILON: f32 = 1.0e-5;

/// Dimensions of a contiguous row-major FP32 tensor. No masking or bias.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RmsNormShape {
    pub rows: usize,
    pub width: usize,
}

impl RmsNormShape {
    pub const MAX_ROWS: usize = 65_536;
    pub const MAX_WIDTH: usize = 4_096;

    fn elements(self) -> Result<usize> {
        if !(1..=Self::MAX_ROWS).contains(&self.rows)
            || !(1..=Self::MAX_WIDTH).contains(&self.width)
        {
            return Err(Error::Invalid("RMSNorm shape"));
        }
        let elements = self.rows.checked_mul(self.width).ok_or(Error::Overflow)?;
        // Kernels use signed 32-bit linear indices, including the row base.
        i32::try_from(elements).map_err(|_| Error::Overflow)?;
        Ok(elements)
    }
}

/// Dedicated gradient and diagnostic buffers, with private temporary storage.
/// Both gradients overwrite their entire buffers; they do not accumulate.
pub struct RmsNormBackward {
    pub d_x: DeviceBuffer<f32>,
    pub d_weight: DeviceBuffer<f32>,
    /// One status per row: 0 = valid, 1 = nonfinite row input or dX arithmetic.
    pub row_status: DeviceBuffer<i32>,
    /// One status per weight: 0 = valid, 1 = any bad row or nonfinite column reduction.
    pub weight_status: DeviceBuffer<i32>,
    inverse: DeviceBuffer<f32>,
}

impl RmsNormBackward {
    pub fn allocate(device: &Device, shape: RmsNormShape) -> Result<Self> {
        let elements = shape.elements()?;
        Ok(Self {
            d_x: device.allocate(elements)?,
            d_weight: device.allocate(shape.width)?,
            row_status: device.allocate(shape.rows)?,
            weight_status: device.allocate(shape.width)?,
            inverse: device.allocate(shape.rows)?,
        })
    }
}

/// Bounded strict-FP32 candidate, not a validated production training primitive.
pub struct RmsNorm {
    module: Module,
    forward: NonNull<c_void>,
    dx: NonNull<c_void>,
    dweight: NonNull<c_void>,
}

macro_rules! params {
    ($($value:ident),* $(,)?) => { [$((&raw const $value).cast_mut().cast()),*] };
}

fn fits<T: Element>(stream: &Stream, buffer: &DeviceBuffer<T>, len: usize) -> bool {
    stream.owns(buffer) && buffer.len == len
}

fn ready(stream: &Stream, buffer: &DeviceBuffer<f32>, len: usize) -> bool {
    fits(stream, buffer, len) && buffer.initialized.get()
}

fn queue(
    api: &Driver,
    stream: &Stream,
    name: &'static str,
    function: NonNull<c_void>,
    grid: u32,
    args: &mut [Handle],
) -> Result<()> {
    // The audited PTX and its argument storage, bounds and ownership are
    // checked by the concrete launch methods. CUDA copies argument values.
    check(name, unsafe {
        (api.launch)(
            function.as_ptr(),
            grid,
            1,
            1,
            THREADS,
            1,
            1,
            0,
            stream.0.handle.as_ptr(),
            args.as_mut_ptr(),
            null_mut(),
        )
    })
}

impl RmsNorm {
    pub const CUDA_SOURCE: &'static str = include_str!("../kernels/rms_norm.cu");

    /// # Safety
    /// `ptx` must be the trusted PTX built from [`Self::CUDA_SOURCE`], preserving
    /// all three symbols, signatures, memory bounds and numeric semantics.
    /// Compile with `--fmad=false --ftz=false --prec-div=true --prec-sqrt=true`,
    /// without fast math. Never load untrusted PTX.
    pub unsafe fn load(device: &Device, ptx: &CStr) -> Result<Self> {
        let module = unsafe { Module::load(device, ptx) }?;
        Ok(Self {
            forward: module.function(c"cra_rms_norm_forward_fp32")?,
            dx: module.function(c"cra_rms_norm_dx_fp32")?,
            dweight: module.function(c"cra_rms_norm_dweight_fp32")?,
            module,
        })
    }

    /// Queue one kernel. `x` and `y` have `rows * width` elements, `weight`
    /// has `width`, and `row_status` has `rows`. A row status of 1 indicates
    /// nonfinite input or arithmetic, with the entire corresponding row of `y`
    /// set to NaN; 0 means valid. Queue success isn't a numerical status check.
    pub fn forward(
        &self,
        stream: &mut Stream,
        shape: RmsNormShape,
        x: &DeviceBuffer<f32>,
        weight: &DeviceBuffer<f32>,
        y: &mut DeviceBuffer<f32>,
        row_status: &mut DeviceBuffer<i32>,
    ) -> Result<()> {
        let elements = shape.elements()?;
        if !Rc::ptr_eq(&self.module.ctx, &stream.0.ctx)
            || !ready(stream, x, elements)
            || !ready(stream, weight, shape.width)
            || !fits(stream, y, elements)
            || !fits(stream, row_status, shape.rows)
        {
            return Err(Error::Invalid(
                "RMSNorm forward extent, context or unwritten input",
            ));
        }
        y.initialized.set(false);
        row_status.initialized.set(false);
        let (x_ptr, weight_ptr, y_ptr, status_ptr) = (x.ptr, weight.ptr, y.ptr, row_status.ptr);
        let width = shape.width as i32;
        self.module.ctx.with_pending(|api| {
            queue(
                api,
                stream,
                "cuLaunchKernel cra_rms_norm_forward_fp32",
                self.forward,
                shape.rows as u32,
                &mut params![x_ptr, weight_ptr, width, y_ptr, status_ptr],
            )
        })?;
        y.initialized.set(true);
        row_status.initialized.set(true);
        Ok(())
    }

    /// Queue exactly two kernels on success: recompute row scales and write
    /// dX, then reduce each column to dWeight. Neither kernel allocates or
    /// transfers buffers on the host. Inspect both status buffers before using
    /// the gradients; bad rows/columns are NaN, and a bad row invalidates all
    /// dWeight columns. No forward result or arbitrary inverse is accepted.
    pub fn backward(
        &self,
        stream: &mut Stream,
        shape: RmsNormShape,
        x: &DeviceBuffer<f32>,
        weight: &DeviceBuffer<f32>,
        dy: &DeviceBuffer<f32>,
        output: &mut RmsNormBackward,
    ) -> Result<()> {
        let elements = shape.elements()?;
        if !Rc::ptr_eq(&self.module.ctx, &stream.0.ctx)
            || !ready(stream, x, elements)
            || !ready(stream, weight, shape.width)
            || !ready(stream, dy, elements)
            || !fits(stream, &output.d_x, elements)
            || !fits(stream, &output.d_weight, shape.width)
            || !fits(stream, &output.row_status, shape.rows)
            || !fits(stream, &output.weight_status, shape.width)
            || !fits(stream, &output.inverse, shape.rows)
        {
            return Err(Error::Invalid(
                "RMSNorm backward extent, context or unwritten input",
            ));
        }
        let initialized = [
            &output.d_x.initialized,
            &output.d_weight.initialized,
            &output.row_status.initialized,
            &output.weight_status.initialized,
            &output.inverse.initialized,
        ];
        for flag in initialized {
            flag.set(false);
        }
        let (x, weight, dy) = (x.ptr, weight.ptr, dy.ptr);
        let (rows, width) = (shape.rows as i32, shape.width as i32);
        let (dx, dw, inv) = (output.d_x.ptr, output.d_weight.ptr, output.inverse.ptr);
        let (row_status, weight_status) = (output.row_status.ptr, output.weight_status.ptr);
        self.module.ctx.with_pending(|api| {
            queue(
                api,
                stream,
                "cuLaunchKernel cra_rms_norm_dx_fp32",
                self.dx,
                shape.rows as u32,
                &mut params![x, weight, dy, width, dx, inv, row_status],
            )?;
            queue(
                api,
                stream,
                "cuLaunchKernel cra_rms_norm_dweight_fp32",
                self.dweight,
                shape.width as u32,
                &mut params![x, dy, inv, rows, width, dw, weight_status],
            )
        })?;
        // Even if dX queued successfully, do not publish anything when the
        // dWeight submission fails. Reused output may already be overwritten.
        for flag in initialized {
            flag.set(true);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_dimensions_and_signed_device_indices() {
        let maximum = RmsNormShape {
            rows: RmsNormShape::MAX_ROWS,
            width: RmsNormShape::MAX_WIDTH,
        };
        assert_eq!(maximum.elements(), Ok(268_435_456));
        assert_eq!((RmsNormShape { rows: 1, width: 1 }).elements(), Ok(1));
        for shape in [
            RmsNormShape { rows: 0, ..maximum },
            RmsNormShape {
                width: 0,
                ..maximum
            },
            RmsNormShape {
                rows: maximum.rows + 1,
                ..maximum
            },
            RmsNormShape {
                width: maximum.width + 1,
                ..maximum
            },
            RmsNormShape {
                rows: usize::MAX,
                width: usize::MAX,
            },
        ] {
            assert!(matches!(shape.elements(), Err(Error::Invalid(_))));
        }
    }
}
