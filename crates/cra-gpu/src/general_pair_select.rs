use std::ffi::{CStr, c_void};
use std::ptr::{NonNull, null_mut};

use crate::ffi::Handle;
use crate::{Error, Result, check};

use super::{Device, Module, Stream};

const THREADS: u32 = 256;

/// Stable device result for factorized ordered-pair selection.
#[derive(Clone, Debug, PartialEq)]
pub struct GlobalPairSelection {
    /// Flat `(left * sources + right)` indices, row-major `[rows, cap]`.
    /// Empty top-k ranks are `None`.
    pub indices: Vec<Option<usize>>,
    /// Validity flags, row-major `[rows, cap]`.
    pub valid: Vec<bool>,
    /// Selected pair score (invalid ranks are zero), row-major `[rows, cap]`.
    pub scores: Vec<f32>,
    /// Softmax over selected valid scores independently for each row.
    pub weights: Vec<f32>,
    pub rows: usize,
    pub sources: usize,
    pub cap: usize,
}

/// CUDA kernel wrapper for global stable top-cap over `left[l] + right[r]`.
///
/// The device processes each target/slot row without materializing a dense
/// `[sources, sources]` score grid. A single block per row repeatedly reduces
/// the best remaining candidate, so scratch/output storage is O(rows*cap).
/// Time remains O(rows*cap*sources^2); the kernel is a correctness-oriented
/// building block, not a throughput-optimized selection primitive.
pub struct GlobalPairSelect {
    module: Module,
    function: NonNull<c_void>,
    device: Device,
    stream: Stream,
}

impl GlobalPairSelect {
    pub const CUDA_SOURCE: &'static str = include_str!("../kernels/general_pair_select.cu");

    /// # Safety
    /// `ptx` must be trusted output built from [`Self::CUDA_SOURCE`] with the
    /// same ABI and bounds. Compile without fast math or contraction.
    pub unsafe fn load(device: &Device, ptx: &CStr) -> Result<Self> {
        let module = unsafe { Module::load(device, ptx) }?;
        let function = module.function(c"cra_general_global_pair_select_fp32")?;
        let stream = device.stream()?;
        Ok(Self {
            module,
            function,
            device: device.clone(),
            stream,
        })
    }

    /// Select stable global top-cap ordered pairs for each row.
    ///
    /// `left_scores`, `right_scores`, and `source_valid` are row-major `[rows,
    /// sources]`. A pair is eligible when both endpoints are valid and distinct.
    /// Pairs are ranked by descending FP32 `left[l] + right[r]`; exact score
    /// ties use ascending flat pair index. The selected softmax is calculated
    /// after downloading only the O(rows*cap) results.
    pub fn select(
        &mut self,
        left_scores: &[f32],
        right_scores: &[f32],
        source_valid: &[bool],
        rows: usize,
        sources: usize,
        cap: usize,
    ) -> Result<GlobalPairSelection> {
        if rows == 0 || sources == 0 || cap == 0 {
            return Err(Error::Invalid("empty global pair selection dimension"));
        }
        let candidate_count = sources.checked_mul(sources).ok_or(Error::Overflow)?;
        if cap > candidate_count {
            return Err(Error::Invalid("pair cap exceeds candidate count"));
        }
        let input_count = rows.checked_mul(sources).ok_or(Error::Overflow)?;
        let output_count = rows.checked_mul(cap).ok_or(Error::Overflow)?;
        i32::try_from(candidate_count).map_err(|_| Error::Overflow)?;
        i32::try_from(input_count).map_err(|_| Error::Overflow)?;
        i32::try_from(output_count).map_err(|_| Error::Overflow)?;
        let rows_i32 = i32::try_from(rows).map_err(|_| Error::Overflow)?;
        let sources_i32 = i32::try_from(sources).map_err(|_| Error::Overflow)?;
        let cap_i32 = i32::try_from(cap).map_err(|_| Error::Overflow)?;
        if left_scores.len() != input_count
            || right_scores.len() != input_count
            || source_valid.len() != input_count
        {
            return Err(Error::Invalid("global pair selection input extent"));
        }
        if !left_scores.iter().all(|value| value.is_finite())
            || !right_scores.iter().all(|value| value.is_finite())
        {
            return Err(Error::Invalid("endpoint scores must be finite"));
        }
        let left = self.device.upload(left_scores)?;
        let right = self.device.upload(right_scores)?;
        let valid_host: Vec<i32> = source_valid.iter().map(|valid| i32::from(*valid)).collect();
        let valid = self.device.upload(&valid_host)?;
        let selected = self.device.allocate::<i32>(output_count)?;
        let scores = self.device.allocate::<f32>(output_count)?;
        let counts = self.device.allocate::<i32>(rows)?;
        let status = self.device.upload(&vec![0i32; rows])?;

        let (left_ptr, right_ptr, valid_ptr) = (left.ptr, right.ptr, valid.ptr);
        let (selected_ptr, scores_ptr, counts_ptr, status_ptr) =
            (selected.ptr, scores.ptr, counts.ptr, status.ptr);
        let (rows_arg, sources_arg, cap_arg) = (rows_i32, sources_i32, cap_i32);
        let mut args: [Handle; 10] = [
            (&raw const left_ptr).cast_mut().cast(),
            (&raw const right_ptr).cast_mut().cast(),
            (&raw const valid_ptr).cast_mut().cast(),
            (&raw const rows_arg).cast_mut().cast(),
            (&raw const sources_arg).cast_mut().cast(),
            (&raw const cap_arg).cast_mut().cast(),
            (&raw const selected_ptr).cast_mut().cast(),
            (&raw const scores_ptr).cast_mut().cast(),
            (&raw const counts_ptr).cast_mut().cast(),
            (&raw const status_ptr).cast_mut().cast(),
        ];
        if !std::rc::Rc::ptr_eq(&self.module.ctx, &self.stream.0.ctx) {
            return Err(Error::Invalid("global pair selection context"));
        }
        selected.initialized.set(false);
        scores.initialized.set(false);
        counts.initialized.set(false);
        status.initialized.set(false);
        self.module.ctx.with_pending(|api| {
            check(
                "cuLaunchKernel cra_general_global_pair_select_fp32",
                unsafe {
                    (api.launch)(
                        self.function.as_ptr(),
                        rows as u32,
                        1,
                        1,
                        THREADS,
                        1,
                        1,
                        0,
                        self.stream.0.handle.as_ptr(),
                        args.as_mut_ptr(),
                        null_mut(),
                    )
                },
            )
        })?;
        selected.initialized.set(true);
        scores.initialized.set(true);
        counts.initialized.set(true);
        status.initialized.set(true);

        let mut flat_indices = vec![-1i32; output_count];
        let mut flat_scores = vec![0.0f32; output_count];
        let mut row_counts = vec![0i32; rows];
        let mut row_status = vec![0i32; rows];
        selected.download(&mut flat_indices)?;
        scores.download(&mut flat_scores)?;
        counts.download(&mut row_counts)?;
        status.download(&mut row_status)?;
        if row_status.iter().any(|value| *value != 0) {
            return Err(Error::Invalid("non-finite legal pair score"));
        }

        let mut indices = vec![None; output_count];
        let mut valid_out = vec![false; output_count];
        let mut weights = vec![0.0f32; output_count];
        for row in 0..rows {
            let count = usize::try_from(row_counts[row])
                .map_err(|_| Error::Invalid("invalid pair count"))?;
            if count > cap {
                return Err(Error::Invalid("device pair count exceeds cap"));
            }
            let start = row * cap;
            let end = start + count;
            for rank in 0..count {
                let index = flat_indices[start + rank];
                if index < 0 || index as usize >= candidate_count {
                    return Err(Error::Invalid("device pair index out of range"));
                }
                indices[start + rank] = Some(index as usize);
                valid_out[start + rank] = true;
            }
            if count == 0 {
                continue;
            }
            let max = flat_scores[start..end]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let mut denominator = 0.0f32;
            for rank in 0..count {
                let shifted = flat_scores[start + rank] - max;
                if !shifted.is_finite() {
                    return Err(Error::Invalid("non-finite selected softmax shift"));
                }
                let weight = shifted.exp();
                weights[start + rank] = weight;
                denominator += weight;
            }
            if !denominator.is_finite() || denominator == 0.0 {
                return Err(Error::Invalid("non-finite selected softmax partition"));
            }
            for weight in &mut weights[start..end] {
                *weight /= denominator;
            }
        }
        Ok(GlobalPairSelection {
            indices,
            valid: valid_out,
            scores: flat_scores,
            weights,
            rows,
            sources,
            cap,
        })
    }

    /// Synchronize pending work on this operator's stream.
    pub fn synchronize(&self) -> Result<()> {
        self.stream.synchronize()
    }
}
