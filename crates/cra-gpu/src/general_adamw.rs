//! Device-resident FP32 AdamW for a packed general CRA parameter set.
//!
//! Parameters, gradients, moments and decay flags live in CUDA buffers between
//! steps. The caller can fill the gradient buffer with CRA/device kernels. Each
//! step performs a read-only device preflight and checks one shared status
//! word before submitting a single commit kernel. Invalid gradients or
//! non-finite prospective values therefore leave the optimizer arrays intact.
//!
//! The CUDA module computes the global gradient norm and clipping scale with a
//! two-stage FP64 scaled-sum-of-squares reduction. The caller still supplies
//! the CRA forward/backward graph; this is not yet an end-to-end trainer.

use std::ffi::{CStr, CString, c_void};
use std::ptr::{NonNull, null_mut};
use std::rc::Rc;

use super::{Device, DeviceBuffer, Module, Result, Stream, check};
use crate::Error;
use crate::ffi::Handle;

const THREADS: usize = 256;

/// Explicit trust token for PTX implementing the packed AdamW ABI.
#[derive(Clone, Debug)]
pub struct TrustedGeneralAdamwPtx(CString);

impl TrustedGeneralAdamwPtx {
    /// Mark compiled PTX as trusted for this optimizer ABI.
    ///
    /// # Safety
    /// `ptx` must be built from [`DeviceAdamW::CUDA_SOURCE`] with the documented
    /// ABI and strict FP32 flags. It must not use fast math or fusion.
    pub unsafe fn new(ptx: CString) -> Self {
        Self(ptx)
    }

    fn as_c_str(&self) -> &CStr {
        &self.0
    }
}

/// Validated FP32 AdamW hyperparameters. Learning rate and clipping scale are
/// supplied per step; bias correction is computed for the one-based step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeviceAdamWConfig {
    pub beta1: f32,
    pub beta2: f32,
    pub epsilon: f32,
    pub weight_decay: f32,
}

impl DeviceAdamWConfig {
    pub fn new(beta1: f32, beta2: f32, epsilon: f32, weight_decay: f32) -> Result<Self> {
        let config = Self {
            beta1,
            beta2,
            epsilon,
            weight_decay,
        };
        config.validate()?;
        Ok(config)
    }

    fn validate(self) -> Result<()> {
        if !self.beta1.is_finite() || !(0.0..1.0).contains(&self.beta1) {
            return Err(Error::Invalid("AdamW beta1 must be finite in [0, 1)"));
        }
        if !self.beta2.is_finite() || !(0.0..1.0).contains(&self.beta2) {
            return Err(Error::Invalid("AdamW beta2 must be finite in [0, 1)"));
        }
        if !self.epsilon.is_finite() || self.epsilon <= 0.0 {
            return Err(Error::Invalid("AdamW epsilon must be finite and positive"));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(Error::Invalid(
                "AdamW weight decay must be finite and non-negative",
            ));
        }
        Ok(())
    }
}

/// Result of submitting one device AdamW step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeviceAdamWStats {
    pub step: u64,
    pub elements: usize,
    pub learning_rate: f32,
    pub clipping_scale: f32,
}

/// Stable global L2 norm and the FP32 scale computed for a clipping limit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeviceGradientNorm {
    pub l2_norm: f64,
    pub clipping_scale: f32,
}

/// Packed, device-resident FP32 AdamW state.
///
/// `decay` is a per-element mask, so parameters with different decay policy can
/// share a single packed launch. Use 0 for no decay and 1 for decoupled decay.
/// A step requires gradients already written to [`Self::gradients_mut`]. The
/// status preflight synchronizes one status word to the host before commit; parameter and
/// moment arrays remain resident. A subsequent asynchronous CUDA execution
/// error can still surface at stream synchronization after a commit was
/// submitted, so this is not a rollback guarantee for device faults.
pub struct DeviceAdamW {
    module: Module,
    norm_partials_fn: NonNull<c_void>,
    norm_finish_fn: NonNull<c_void>,
    preflight: NonNull<c_void>,
    commit: NonNull<c_void>,
    device: Device,
    stream: Stream,
    parameters: DeviceBuffer<f32>,
    gradients: DeviceBuffer<f32>,
    moment1: DeviceBuffer<f32>,
    moment2: DeviceBuffer<f32>,
    decay_mask: DeviceBuffer<i32>,
    status: DeviceBuffer<i32>,
    norm_partials: DeviceBuffer<f64>,
    norm_result: DeviceBuffer<f64>,
    config: DeviceAdamWConfig,
    step: u64,
}

impl DeviceAdamW {
    pub const CUDA_SOURCE: &'static str = include_str!("../kernels/general_adamw.cu");

    /// Load the trusted optimizer and create its own stream.
    pub fn load_trusted(
        device: &Device,
        ptx: &TrustedGeneralAdamwPtx,
        parameters: &[f32],
        decay: &[bool],
        config: DeviceAdamWConfig,
    ) -> Result<Self> {
        let stream = device.stream()?;
        Self::load_trusted_on_stream(device, &stream, ptx, parameters, decay, config)
    }

    /// Load the optimizer onto an existing stream, for sharing with CRA kernels
    /// and cuBLAS operations on the same device.
    pub fn load_trusted_on_stream(
        device: &Device,
        stream: &Stream,
        ptx: &TrustedGeneralAdamwPtx,
        parameters: &[f32],
        decay: &[bool],
        config: DeviceAdamWConfig,
    ) -> Result<Self> {
        Self::load_inner(device, stream, ptx, parameters, decay, config, None)
    }

    /// Load an optimizer directly from a validated flat checkpoint state.
    ///
    /// This avoids allocating a second full set of parameters and moments
    /// while restoring a large model.
    pub fn load_trusted_state_on_stream(
        device: &Device,
        stream: &Stream,
        ptx: &TrustedGeneralAdamwPtx,
        parameters: &[f32],
        moment1: &[f32],
        moment2: &[f32],
        step: u64,
        decay: &[bool],
        config: DeviceAdamWConfig,
    ) -> Result<Self> {
        validate_checkpoint(step, parameters.len(), parameters, moment1, moment2)?;
        Self::load_inner(
            device,
            stream,
            ptx,
            parameters,
            decay,
            config,
            Some((step, moment1, moment2)),
        )
    }

    fn load_inner(
        device: &Device,
        stream: &Stream,
        ptx: &TrustedGeneralAdamwPtx,
        parameters: &[f32],
        decay: &[bool],
        config: DeviceAdamWConfig,
        state: Option<(u64, &[f32], &[f32])>,
    ) -> Result<Self> {
        config.validate()?;
        if !Rc::ptr_eq(&device.0, &stream.0.ctx) {
            return Err(Error::Invalid("AdamW stream context"));
        }
        if parameters.is_empty()
            || parameters.len() != decay.len()
            || parameters.len() > i32::MAX as usize
        {
            return Err(Error::Invalid("AdamW parameter extent"));
        }
        if !parameters.iter().all(|value| value.is_finite()) {
            return Err(Error::Invalid("AdamW parameters must be finite"));
        }

        // SAFETY: creation of the token records trust in this exact source and ABI.
        let module = unsafe { Module::load(device, ptx.as_c_str()) }?;
        let norm_partials_fn = module.function(c"cra_general_adamw_norm_partials_fp32")?;
        let norm_finish_fn = module.function(c"cra_general_adamw_norm_finish_fp32")?;
        let preflight = module.function(c"cra_general_adamw_preflight_fp32")?;
        let commit = module.function(c"cra_general_adamw_commit_fp32")?;
        let words = parameters.len().checked_add(31).ok_or(Error::Overflow)? / 32;
        let mut packed_decay = vec![0i32; words];
        for (index, enabled) in decay.iter().copied().enumerate() {
            if enabled {
                packed_decay[index >> 5] |= (1u32 << (index & 31)) as i32;
            }
        }
        let parameters = device.upload(parameters)?;
        let gradients = device.allocate(parameters.len())?;
        let (moment1, moment2, step) = if let Some((step, moment1, moment2)) = state {
            (device.upload(moment1)?, device.upload(moment2)?, step)
        } else {
            let mut moment1 = device.allocate(parameters.len())?;
            zero_f32_on_stream(stream, &mut moment1)?;
            let mut moment2 = device.allocate(parameters.len())?;
            zero_f32_on_stream(stream, &mut moment2)?;
            (moment1, moment2, 0)
        };
        let decay_mask = device.upload(&packed_decay)?;
        let blocks = parameters
            .len()
            .checked_add(THREADS - 1)
            .ok_or(Error::Overflow)?
            / THREADS;
        let status = device.allocate(1)?;
        let partial_len = blocks.checked_mul(2).ok_or(Error::Overflow)?;
        let norm_partials = device.allocate(partial_len)?;
        let norm_result = device.allocate(3)?;

        Ok(Self {
            module,
            norm_partials_fn,
            norm_finish_fn,
            preflight,
            commit,
            device: device.clone(),
            stream: Stream(stream.0.clone()),
            parameters,
            gradients,
            moment1,
            moment2,
            decay_mask,
            status,
            norm_partials,
            norm_result,
            config,
            step,
        })
    }

    pub fn len(&self) -> usize {
        self.parameters.len()
    }

    pub fn is_empty(&self) -> bool {
        self.parameters.is_empty()
    }

    pub fn step_count(&self) -> u64 {
        self.step
    }

    pub fn stream(&self) -> &Stream {
        &self.stream
    }

    pub fn stream_mut(&mut self) -> &mut Stream {
        &mut self.stream
    }

    pub fn parameters(&self) -> &DeviceBuffer<f32> {
        &self.parameters
    }

    pub fn gradients(&self) -> &DeviceBuffer<f32> {
        &self.gradients
    }

    /// Mutable output buffer for device gradient kernels, or host-side upload.
    pub fn gradients_mut(&mut self) -> &mut DeviceBuffer<f32> {
        &mut self.gradients
    }

    /// Clear gradients on the optimizer's stream before accumulating multiple
    /// device-side gradient contributions.
    pub fn zero_gradients(&mut self) -> Result<()> {
        zero_f32_on_stream(&self.stream, &mut self.gradients)
    }

    pub fn first_moment(&self) -> &DeviceBuffer<f32> {
        &self.moment1
    }

    pub fn second_moment(&self) -> &DeviceBuffer<f32> {
        &self.moment2
    }

    /// Restore a checkpoint after validating the packed FP32 state.
    ///
    /// All replacement buffers are prepared before any current buffer is
    /// exchanged. A validation, allocation or upload error leaves the old
    /// parameters, moments and step count intact. Gradients are not checkpoint
    /// state: restore replaces them with an unwritten buffer, which must be
    /// filled or cleared before the next step. A CUDA asynchronous device fault
    /// cannot be rolled back transactionally.
    pub fn restore_checkpoint(
        &mut self,
        step: u64,
        parameters: &[f32],
        moment1: &[f32],
        moment2: &[f32],
    ) -> Result<()> {
        validate_checkpoint(step, self.len(), parameters, moment1, moment2)?;

        let mut next_parameters = self.device.upload(parameters)?;
        let mut next_moment1 = self.device.upload(moment1)?;
        let mut next_moment2 = self.device.upload(moment2)?;
        let mut next_gradients = self.device.allocate(self.len())?;

        std::mem::swap(&mut self.parameters, &mut next_parameters);
        std::mem::swap(&mut self.moment1, &mut next_moment1);
        std::mem::swap(&mut self.moment2, &mut next_moment2);
        std::mem::swap(&mut self.gradients, &mut next_gradients);
        self.step = step;
        Ok(())
    }

    /// Compute the packed gradients' global L2 norm and clipping scale on the
    /// device. Only three scalar result slots are copied back; the gradient
    /// array stays resident. The reduction widens each FP32 gradient to FP64
    /// and uses scaled sum-of-squares, so squaring does not overflow or
    /// underflow in FP32. The resulting scale is rounded to FP32 for AdamW.
    pub fn gradient_norm_and_clip(&mut self, max_grad_norm: f64) -> Result<DeviceGradientNorm> {
        validate_max_grad_norm(max_grad_norm)?;
        if !self.gradients.initialized.get() {
            return Err(Error::Invalid("AdamW gradient buffer is not initialized"));
        }
        let blocks = self.norm_partials.len() / 2;
        let count = self.gradients.len() as u64;
        self.norm_partials.initialized.set(false);
        self.launch_norm_partials(blocks, count)?;
        self.norm_partials.initialized.set(true);
        self.norm_result.initialized.set(false);
        self.launch_norm_finish(blocks as u64, max_grad_norm)?;
        self.norm_result.initialized.set(true);

        let mut result = [0.0f64; 3];
        self.norm_result.download(&mut result)?;
        if result[2] != 0.0 {
            return Err(Error::Invalid(
                "non-finite gradient or unrepresentable clipping scale",
            ));
        }
        let clipping_scale = result[1] as f32;
        if !result[0].is_finite()
            || result[0] < 0.0
            || !clipping_scale.is_finite()
            || !(0.0..=1.0).contains(&clipping_scale)
            || clipping_scale == 0.0
        {
            return Err(Error::Invalid("invalid device gradient norm result"));
        }
        Ok(DeviceGradientNorm {
            l2_norm: result[0],
            clipping_scale,
        })
    }

    /// Compute a device-side global norm/clip scale, then submit this AdamW
    /// step. Only norm/status scalars cross to the host; gradient values stay
    /// on device. The caller still owns forward/backward graph execution.
    pub fn step_with_global_clip(
        &mut self,
        learning_rate: f32,
        max_grad_norm: f64,
    ) -> Result<(DeviceAdamWStats, DeviceGradientNorm)> {
        validate_learning_rate(learning_rate)?;
        let norm = self.gradient_norm_and_clip(max_grad_norm)?;
        let stats = self.step(learning_rate, norm.clipping_scale)?;
        Ok((stats, norm))
    }

    /// Validate and submit an AdamW update using a caller-computed clipping scale.
    ///
    /// The clipping scale must be finite and in `[0, 1]`. For a scale computed
    /// from device-resident gradients, use [`Self::step_with_global_clip`].
    /// Preflight rejects unwritten operands, non-finite gradients or
    /// prospective state without modifying parameters or moments.
    pub fn step(&mut self, learning_rate: f32, clipping_scale: f32) -> Result<DeviceAdamWStats> {
        validate_learning_rate(learning_rate)?;
        if !clipping_scale.is_finite() || !(0.0..=1.0).contains(&clipping_scale) {
            return Err(Error::Invalid(
                "AdamW clipping scale must be finite in [0, 1]",
            ));
        }
        validate_initialized(
            self.parameters.initialized.get(),
            self.gradients.initialized.get(),
            self.moment1.initialized.get(),
            self.moment2.initialized.get(),
            self.decay_mask.initialized.get(),
        )?;
        let step = self.step.checked_add(1).ok_or(Error::Overflow)?;
        let bias1 = bias_correction(self.config.beta1, step);
        let bias2 = bias_correction(self.config.beta2, step);
        if !bias1.is_finite() || !bias2.is_finite() || bias1 <= 0.0 || bias2 <= 0.0 {
            return Err(Error::Invalid(
                "AdamW bias correction is outside FP32 range",
            ));
        }
        let blocks = self.parameters.len().div_ceil(THREADS);
        let count = self.parameters.len() as u64;
        self.status.initialized.set(false);
        zero_i32_on_stream(&self.stream, &mut self.status)?;
        self.launch_preflight(
            blocks,
            count,
            learning_rate,
            bias1 as f32,
            bias2 as f32,
            clipping_scale,
        )?;
        self.status.initialized.set(true);

        let mut status = [0i32; 1];
        self.status.download(&mut status)?;
        if status[0] != 0 {
            return Err(Error::Invalid(
                "AdamW non-finite gradient or prospective state",
            ));
        }

        self.launch_commit(
            blocks,
            count,
            learning_rate,
            bias1 as f32,
            bias2 as f32,
            clipping_scale,
        )?;
        self.gradients.initialized.set(false);
        self.step = step;
        Ok(DeviceAdamWStats {
            step,
            elements: self.len(),
            learning_rate,
            clipping_scale,
        })
    }

    fn launch_norm_partials(&self, blocks: usize, count: u64) -> Result<()> {
        let (gradients, partials) = (self.gradients.ptr, self.norm_partials.ptr);
        macro_rules! params {
            ($($value:ident),* $(,)?) => { [$((&raw const $value).cast_mut().cast()),*] };
        }
        let mut args: [Handle; 3] = params![gradients, count, partials];
        self.module.ctx.with_pending(|api| {
            check(
                "cuLaunchKernel cra_general_adamw_norm_partials_fp32",
                unsafe {
                    (api.launch)(
                        self.norm_partials_fn.as_ptr(),
                        blocks as u32,
                        1,
                        1,
                        THREADS as u32,
                        1,
                        1,
                        0,
                        self.stream.0.handle.as_ptr(),
                        args.as_mut_ptr(),
                        null_mut(),
                    )
                },
            )
        })
    }

    fn launch_norm_finish(&self, blocks: u64, max_grad_norm: f64) -> Result<()> {
        let partials = self.norm_partials.ptr;
        let result = self.norm_result.ptr;
        macro_rules! params {
            ($($value:ident),* $(,)?) => { [$((&raw const $value).cast_mut().cast()),*] };
        }
        let mut args: [Handle; 4] = params![partials, blocks, max_grad_norm, result];
        self.module.ctx.with_pending(|api| {
            check(
                "cuLaunchKernel cra_general_adamw_norm_finish_fp32",
                unsafe {
                    (api.launch)(
                        self.norm_finish_fn.as_ptr(),
                        1,
                        1,
                        1,
                        THREADS as u32,
                        1,
                        1,
                        0,
                        self.stream.0.handle.as_ptr(),
                        args.as_mut_ptr(),
                        null_mut(),
                    )
                },
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_preflight(
        &self,
        blocks: usize,
        count: u64,
        learning_rate: f32,
        bias1: f32,
        bias2: f32,
        clipping_scale: f32,
    ) -> Result<()> {
        let (parameters, gradients, moment1, moment2, decay, status) = (
            self.parameters.ptr,
            self.gradients.ptr,
            self.moment1.ptr,
            self.moment2.ptr,
            self.decay_mask.ptr,
            self.status.ptr,
        );
        let (beta1, beta2, epsilon, weight_decay) = (
            self.config.beta1,
            self.config.beta2,
            self.config.epsilon,
            self.config.weight_decay,
        );
        macro_rules! params {
            ($($value:ident),* $(,)?) => { [$((&raw const $value).cast_mut().cast()),*] };
        }
        let mut args: [Handle; 15] = params![
            parameters,
            gradients,
            moment1,
            moment2,
            decay,
            count,
            learning_rate,
            beta1,
            beta2,
            epsilon,
            weight_decay,
            bias1,
            bias2,
            clipping_scale,
            status
        ];
        self.module.ctx.with_pending(|api| {
            check("cuLaunchKernel cra_general_adamw_preflight_fp32", unsafe {
                (api.launch)(
                    self.preflight.as_ptr(),
                    blocks as u32,
                    1,
                    1,
                    THREADS as u32,
                    1,
                    1,
                    0,
                    self.stream.0.handle.as_ptr(),
                    args.as_mut_ptr(),
                    null_mut(),
                )
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_commit(
        &self,
        blocks: usize,
        count: u64,
        learning_rate: f32,
        bias1: f32,
        bias2: f32,
        clipping_scale: f32,
    ) -> Result<()> {
        let (parameters, gradients, moment1, moment2, decay) = (
            self.parameters.ptr,
            self.gradients.ptr,
            self.moment1.ptr,
            self.moment2.ptr,
            self.decay_mask.ptr,
        );
        let (beta1, beta2, epsilon, weight_decay) = (
            self.config.beta1,
            self.config.beta2,
            self.config.epsilon,
            self.config.weight_decay,
        );
        macro_rules! params {
            ($($value:ident),* $(,)?) => { [$((&raw const $value).cast_mut().cast()),*] };
        }
        let mut args: [Handle; 14] = params![
            parameters,
            gradients,
            moment1,
            moment2,
            decay,
            count,
            learning_rate,
            beta1,
            beta2,
            epsilon,
            weight_decay,
            bias1,
            bias2,
            clipping_scale
        ];
        self.module.ctx.with_pending(|api| {
            check("cuLaunchKernel cra_general_adamw_commit_fp32", unsafe {
                (api.launch)(
                    self.commit.as_ptr(),
                    blocks as u32,
                    1,
                    1,
                    THREADS as u32,
                    1,
                    1,
                    0,
                    self.stream.0.handle.as_ptr(),
                    args.as_mut_ptr(),
                    null_mut(),
                )
            })
        })
    }
}

fn bias_correction(beta: f32, step: u64) -> f64 {
    if beta == 0.0 {
        1.0
    } else {
        -((step as f64) * f64::from(beta).ln()).exp_m1()
    }
}

fn validate_learning_rate(learning_rate: f32) -> Result<()> {
    if !learning_rate.is_finite() || learning_rate < 0.0 {
        Err(Error::Invalid(
            "AdamW learning rate must be finite and non-negative",
        ))
    } else {
        Ok(())
    }
}

fn validate_max_grad_norm(max_grad_norm: f64) -> Result<()> {
    if !max_grad_norm.is_finite() || max_grad_norm <= 0.0 {
        Err(Error::Invalid(
            "maximum gradient norm must be finite and positive",
        ))
    } else {
        Ok(())
    }
}

fn validate_initialized(
    parameters: bool,
    gradients: bool,
    moment1: bool,
    moment2: bool,
    decay_mask: bool,
) -> Result<()> {
    if parameters && gradients && moment1 && moment2 && decay_mask {
        Ok(())
    } else {
        Err(Error::Invalid("AdamW input buffer is not initialized"))
    }
}

fn validate_checkpoint(
    step: u64,
    expected_len: usize,
    parameters: &[f32],
    moment1: &[f32],
    moment2: &[f32],
) -> Result<()> {
    if step.checked_add(1).is_none() {
        return Err(Error::Invalid("AdamW checkpoint step cannot continue"));
    }
    if expected_len == 0
        || parameters.len() != expected_len
        || moment1.len() != expected_len
        || moment2.len() != expected_len
    {
        return Err(Error::Invalid("AdamW checkpoint extent"));
    }
    if !parameters.iter().all(|value| value.is_finite())
        || !moment1.iter().all(|value| value.is_finite())
        || !moment2
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0)
    {
        return Err(Error::Invalid("AdamW checkpoint contains invalid state"));
    }
    Ok(())
}

fn zero_f32_on_stream(stream: &Stream, buffer: &mut DeviceBuffer<f32>) -> Result<()> {
    if !stream.owns(buffer) {
        return Err(Error::Invalid("AdamW zero-fill stream context"));
    }
    buffer.initialized.set(false);
    stream.0.ctx.with_pending(|api| {
        check("cuMemsetD32Async AdamW initialization", unsafe {
            (api.memset_d32)(buffer.ptr, 0, buffer.len, stream.0.handle.as_ptr())
        })
    })?;
    buffer.initialized.set(true);
    Ok(())
}

fn zero_i32_on_stream(stream: &Stream, buffer: &mut DeviceBuffer<i32>) -> Result<()> {
    if !stream.owns(buffer) {
        return Err(Error::Invalid("AdamW zero-fill stream context"));
    }
    buffer.initialized.set(false);
    stream.0.ctx.with_pending(|api| {
        check("cuMemsetD32Async AdamW status initialization", unsafe {
            (api.memset_d32)(buffer.ptr, 0, buffer.len, stream.0.handle.as_ptr())
        })
    })?;
    buffer.initialized.set(true);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_fp32_adamw_scalars() {
        assert!(DeviceAdamWConfig::new(0.9, 0.999, 1.0e-8, 0.01).is_ok());
        assert!(DeviceAdamWConfig::new(1.0, 0.9, 1.0e-8, 0.01).is_err());
        assert!(DeviceAdamWConfig::new(0.9, f32::NAN, 1.0e-8, 0.01).is_err());
        assert!(DeviceAdamWConfig::new(0.9, 0.99, 0.0, 0.01).is_err());
        assert!(DeviceAdamWConfig::new(0.9, 0.99, 1.0e-8, -0.01).is_err());
    }

    #[test]
    fn validates_global_clip_limit() {
        assert!(validate_max_grad_norm(1.0).is_ok());
        assert!(validate_max_grad_norm(f64::MIN_POSITIVE).is_ok());
        assert!(validate_max_grad_norm(0.0).is_err());
        assert!(validate_max_grad_norm(-1.0).is_err());
        assert!(validate_max_grad_norm(f64::INFINITY).is_err());
        assert!(validate_max_grad_norm(f64::NAN).is_err());
    }

    #[test]
    fn f64_scaled_norm_reference_handles_fp32_square_extremes() {
        fn reference(values: &[f32]) -> f64 {
            let mut scale = 0.0f64;
            let mut sumsq = 1.0f64;
            for value in values {
                let magnitude = f64::from(value.abs());
                if magnitude == 0.0 {
                    continue;
                }
                if scale < magnitude {
                    let ratio = scale / magnitude;
                    sumsq = 1.0 + sumsq * ratio * ratio;
                    scale = magnitude;
                } else {
                    let ratio = magnitude / scale;
                    sumsq += ratio * ratio;
                }
            }
            scale * sumsq.sqrt()
        }
        let large = [1.0e20f32, -1.0e20, 0.0];
        let tiny = [1.0e-23f32; 4];
        let large_expected = 2.0f64.sqrt() * f64::from(large[0]);
        let tiny_expected = 2.0 * f64::from(tiny[0]);
        assert!((reference(&large) / large_expected - 1.0).abs() < 1.0e-15);
        assert!((reference(&tiny) / tiny_expected - 1.0).abs() < 1.0e-15);
        assert!(large[0] * large[0] == f32::INFINITY);
        assert!(tiny[0] * tiny[0] == 0.0);
    }

    #[test]
    fn bias_correction_is_stable_for_supported_fp32_betas() {
        assert_eq!(bias_correction(0.0, 1), 1.0);
        assert!((bias_correction(0.9, 1) - (1.0 - f64::from(0.9f32))).abs() < 1.0e-15);
        assert!(bias_correction(f32::from_bits(1.0f32.to_bits() - 1), u64::MAX).is_finite());
    }

    #[test]
    fn rejects_each_uninitialized_optimizer_input() {
        assert!(validate_initialized(true, true, true, true, true).is_ok());
        for missing in 0..5 {
            let mut flags = [true; 5];
            flags[missing] = false;
            assert_eq!(
                validate_initialized(flags[0], flags[1], flags[2], flags[3], flags[4]),
                Err(Error::Invalid("AdamW input buffer is not initialized"))
            );
        }
    }

    #[test]
    fn validates_checkpoint_shape_values_and_continuable_step() {
        let parameters = [0.1, -0.2];
        let moment1 = [0.0, 0.5];
        let moment2 = [0.0, 0.25];
        assert!(validate_checkpoint(3, 2, &parameters, &moment1, &moment2).is_ok());
        assert_eq!(
            validate_checkpoint(3, 2, &parameters[..1], &moment1, &moment2),
            Err(Error::Invalid("AdamW checkpoint extent"))
        );
        assert_eq!(
            validate_checkpoint(3, 2, &parameters, &moment1, &[0.0, -0.1]),
            Err(Error::Invalid("AdamW checkpoint contains invalid state"))
        );
        assert_eq!(
            validate_checkpoint(3, 2, &parameters, &moment1, &[0.0, f32::INFINITY]),
            Err(Error::Invalid("AdamW checkpoint contains invalid state"))
        );
        assert_eq!(
            validate_checkpoint(u64::MAX, 2, &parameters, &moment1, &moment2),
            Err(Error::Invalid("AdamW checkpoint step cannot continue"))
        );
    }
}
