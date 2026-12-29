use std::ffi::{CStr, CString, c_void};
use std::ptr::{NonNull, null_mut};
use std::rc::Rc;

use crate::ffi::Handle;
use crate::{Error, Result, check};

use super::{Device, Module, Stream};

const THREADS: u32 = 256;

/// Explicit trust token for a compiled general-pair-selection PTX module.
///
/// Constructing this token is unsafe because arbitrary PTX can violate the
/// selector's device-buffer ABI. Once constructed, safe load methods accept
/// only this token, making GPU pair selection an explicit opt-in.
#[derive(Clone, Debug)]
pub struct TrustedGeneralPairPtx(CString);

impl TrustedGeneralPairPtx {
    /// Mark PTX as trusted for the selector ABI.
    ///
    /// # Safety
    /// `ptx` must be trusted output built from
    /// [`GlobalPairSelectF64::CUDA_SOURCE`] with the documented ABI and strict
    /// FP64 flags, without fast math or contraction.
    pub unsafe fn new(ptx: CString) -> Self {
        Self(ptx)
    }

    fn as_c_str(&self) -> &CStr {
        &self.0
    }
}

/// Explicit trust token for the experimental partitioned FP64 selector PTX.
///
/// This selector is opt-in and its kernel has a separate entrypoint from the
/// default selector. Constructing the token is unsafe because arbitrary PTX
/// can violate the selector's device-buffer ABI.
#[derive(Clone, Debug)]
pub struct TrustedGeneralPairPartitionedPtx(CString);

impl TrustedGeneralPairPartitionedPtx {
    /// Mark PTX as trusted for the experimental partitioned selector ABI.
    ///
    /// # Safety
    /// `ptx` must be trusted output built from
    /// [`GlobalPairSelectF64::EXPERIMENTAL_PARTITIONED_CUDA_SOURCE`] with the
    /// documented symbols, ABI, bounds, and strict FP64 flags, without fast
    /// math or contraction. The build must retain the default selector symbol
    /// because larger caps fall back to it.
    pub unsafe fn new(ptx: CString) -> Self {
        Self(ptx)
    }

    fn as_c_str(&self) -> &CStr {
        &self.0
    }
}

/// Stable FP64 device result for factorized ordered-pair selection.
#[derive(Clone, Debug, PartialEq)]
pub struct GlobalPairSelectionF64 {
    /// Flat `(left * sources + right)` indices, row-major `[rows, cap]`.
    /// Empty top-k ranks are `None`.
    pub indices: Vec<Option<usize>>,
    /// Validity flags, row-major `[rows, cap]`.
    pub valid: Vec<bool>,
    /// Selected pair score (invalid ranks are zero), row-major `[rows, cap]`.
    pub scores: Vec<f64>,
    /// Softmax over selected valid scores independently for each row.
    pub weights: Vec<f64>,
    pub rows: usize,
    pub mask_groups: usize,
    pub sources: usize,
    pub cap: usize,
}

/// CUDA FP64 global top-cap over `left[l] + right[r]`.
///
/// Rows reuse masks by `row / group_size`, avoiding expansion of a target mask
/// across CRA slots. The selector uses exact FP64 comparisons and flat-index
/// tie breaking to match `cra-general`'s stable f64 selection contract.
/// The repeated reduction costs O(rows * cap * sources²) time while retaining
/// only O(rows * cap + rows * sources) device storage.
pub struct GlobalPairSelectF64 {
    module: Module,
    function: NonNull<c_void>,
    partitioned_function: Option<NonNull<c_void>>,
    device: Device,
    stream: Stream,
}

impl GlobalPairSelectF64 {
    pub const CUDA_SOURCE: &'static str = include_str!("../kernels/general_pair_select_f64.cu");
    /// Opt-in experimental kernel source. This file includes [`Self::CUDA_SOURCE`]
    /// and exports an additional entrypoint; the default loader remains bound
    /// to the original selector symbol.
    pub const EXPERIMENTAL_PARTITIONED_CUDA_SOURCE: &'static str =
        include_str!("../kernels/general_pair_select_f64_partitioned.cu");

    /// Maximum cap handled by the experimental local top-cap path.
    pub const EXPERIMENTAL_PARTITIONED_MAX_CAP: usize = 4;

    /// Open a standalone selector on a device's sole submission stream.
    ///
    /// # Safety
    /// `ptx` must be trusted output built from [`Self::CUDA_SOURCE`] with the
    /// same ABI, FP64 semantics, and bounds, without fast math or contraction.
    pub unsafe fn load(device: &Device, ptx: &CStr) -> Result<Self> {
        let stream = device.stream()?;
        // SAFETY: forwarded caller contract; the stream was created for device.
        unsafe { Self::load_on_stream(device, &stream, ptx) }
    }

    /// Load trusted selection PTX onto an existing device stream.
    ///
    /// This permits the CRA backend to share one stream with its persistent
    /// cuBLAS handle. The selector retains a reference to that same stream.
    ///
    /// # Safety
    /// `ptx` must be trusted output built from [`Self::CUDA_SOURCE`] with the
    /// same ABI, FP64 semantics, and bounds, without fast math or contraction.
    pub unsafe fn load_on_stream(device: &Device, stream: &Stream, ptx: &CStr) -> Result<Self> {
        if !Rc::ptr_eq(&device.0, &stream.0.ctx) {
            return Err(Error::Invalid("global pair selection stream context"));
        }
        let module = unsafe { Module::load(device, ptx) }?;
        let function = module.function(c"cra_general_global_pair_select_fp64_grouped")?;
        Ok(Self {
            module,
            function,
            partitioned_function: None,
            device: device.clone(),
            stream: Stream(stream.0.clone()),
        })
    }

    /// Load a module backed by an explicit trusted-PTX token onto a stream.
    pub fn load_trusted_on_stream(
        device: &Device,
        stream: &Stream,
        ptx: &TrustedGeneralPairPtx,
    ) -> Result<Self> {
        // SAFETY: constructing the token is unsafe and records the caller's
        // trust in the exact selector PTX ABI and device-buffer bounds.
        unsafe { Self::load_on_stream(device, stream, ptx.as_c_str()) }
    }

    /// Open a standalone selector from an explicit trusted-PTX token.
    pub fn load_trusted(device: &Device, ptx: &TrustedGeneralPairPtx) -> Result<Self> {
        let stream = device.stream()?;
        Self::load_trusted_on_stream(device, &stream, ptx)
    }

    /// Load the explicit experimental PTX onto an existing CUDA stream.
    ///
    /// The default selector remains available as the fallback for caps above
    /// [`Self::EXPERIMENTAL_PARTITIONED_MAX_CAP`].
    pub fn load_partitioned_trusted_on_stream(
        device: &Device,
        stream: &Stream,
        ptx: &TrustedGeneralPairPartitionedPtx,
    ) -> Result<Self> {
        if !Rc::ptr_eq(&device.0, &stream.0.ctx) {
            return Err(Error::Invalid("global pair selection stream context"));
        }
        let module = unsafe { Module::load(device, ptx.as_c_str()) }?;
        let function = module.function(c"cra_general_global_pair_select_fp64_grouped")?;
        let partitioned_function =
            Some(module.function(c"cra_general_global_pair_select_fp64_grouped_partitioned")?);
        Ok(Self {
            module,
            function,
            partitioned_function,
            device: device.clone(),
            stream: Stream(stream.0.clone()),
        })
    }

    /// Open the experimental selector on a device's submission stream.
    pub fn load_partitioned_trusted(
        device: &Device,
        ptx: &TrustedGeneralPairPartitionedPtx,
    ) -> Result<Self> {
        let stream = device.stream()?;
        Self::load_partitioned_trusted_on_stream(device, &stream, ptx)
    }

    /// Select stable FP64 top-cap pairs from endpoint score rows.
    ///
    /// `left_scores` and `right_scores` have shape `[rows, sources]`;
    /// `source_valid` has shape `[mask_groups, sources]`, with `rows` evenly
    /// divided across mask groups. Pairs require two distinct valid endpoints.
    /// A pair is scored with an FP64 sum; exact ties, including signed zero,
    /// use ascending flat pair index. `cap` must be positive and is clamped to
    /// `sources²`, matching the host selector.
    pub fn select_grouped(
        &mut self,
        left_scores: &[f64],
        right_scores: &[f64],
        source_valid: &[bool],
        rows: usize,
        mask_groups: usize,
        sources: usize,
        cap: usize,
    ) -> Result<GlobalPairSelectionF64> {
        if rows == 0 || mask_groups == 0 || sources == 0 || cap == 0 {
            return Err(Error::Invalid("empty global pair selection dimension"));
        }
        if rows % mask_groups != 0 {
            return Err(Error::Invalid(
                "pair rows must divide evenly by mask groups",
            ));
        }
        let group_size = rows / mask_groups;
        let candidates = sources.checked_mul(sources).ok_or(Error::Overflow)?;
        let k = cap.min(candidates);
        let input_count = rows.checked_mul(sources).ok_or(Error::Overflow)?;
        let mask_count = mask_groups.checked_mul(sources).ok_or(Error::Overflow)?;
        let output_count = rows.checked_mul(k).ok_or(Error::Overflow)?;
        let candidates_i32 = i32::try_from(candidates).map_err(|_| Error::Overflow)?;
        let rows_i32 = i32::try_from(rows).map_err(|_| Error::Overflow)?;
        let groups_i32 = i32::try_from(mask_groups).map_err(|_| Error::Overflow)?;
        let group_size_i32 = i32::try_from(group_size).map_err(|_| Error::Overflow)?;
        let sources_i32 = i32::try_from(sources).map_err(|_| Error::Overflow)?;
        let cap_i32 = i32::try_from(k).map_err(|_| Error::Overflow)?;
        i32::try_from(input_count).map_err(|_| Error::Overflow)?;
        i32::try_from(mask_count).map_err(|_| Error::Overflow)?;
        i32::try_from(output_count).map_err(|_| Error::Overflow)?;
        if left_scores.len() != input_count
            || right_scores.len() != input_count
            || source_valid.len() != mask_count
        {
            return Err(Error::Invalid("global pair selection input extent"));
        }
        if !left_scores.iter().all(|value| value.is_finite())
            || !right_scores.iter().all(|value| value.is_finite())
        {
            return Err(Error::Invalid("endpoint scores must be finite"));
        }
        let output_len = output_count;
        let left = self.device.upload(left_scores)?;
        let right = self.device.upload(right_scores)?;
        let valid_host: Vec<i32> = source_valid.iter().map(|valid| i32::from(*valid)).collect();
        let valid = self.device.upload(&valid_host)?;
        let selected = self.device.allocate::<i32>(output_len)?;
        let scores = self.device.allocate::<f64>(output_len)?;
        let counts = self.device.allocate::<i32>(rows)?;
        let status = self.device.upload(&vec![0i32; rows])?;

        let (left_ptr, right_ptr, valid_ptr) = (left.ptr, right.ptr, valid.ptr);
        let (selected_ptr, scores_ptr, counts_ptr, status_ptr) =
            (selected.ptr, scores.ptr, counts.ptr, status.ptr);
        let (rows_arg, groups_arg, group_size_arg, sources_arg, cap_arg) =
            (rows_i32, groups_i32, group_size_i32, sources_i32, cap_i32);
        let function = if k <= Self::EXPERIMENTAL_PARTITIONED_MAX_CAP {
            self.partitioned_function.unwrap_or(self.function)
        } else {
            self.function
        };
        let mut args: [Handle; 12] = [
            (&raw const left_ptr).cast_mut().cast(),
            (&raw const right_ptr).cast_mut().cast(),
            (&raw const valid_ptr).cast_mut().cast(),
            (&raw const rows_arg).cast_mut().cast(),
            (&raw const groups_arg).cast_mut().cast(),
            (&raw const group_size_arg).cast_mut().cast(),
            (&raw const sources_arg).cast_mut().cast(),
            (&raw const cap_arg).cast_mut().cast(),
            (&raw const selected_ptr).cast_mut().cast(),
            (&raw const scores_ptr).cast_mut().cast(),
            (&raw const counts_ptr).cast_mut().cast(),
            (&raw const status_ptr).cast_mut().cast(),
        ];
        if !Rc::ptr_eq(&self.module.ctx, &self.stream.0.ctx) {
            return Err(Error::Invalid("global pair selection context"));
        }
        selected.initialized.set(false);
        scores.initialized.set(false);
        counts.initialized.set(false);
        self.module.ctx.with_pending(|api| {
            check(
                "cuLaunchKernel cra_general_global_pair_select_fp64_grouped",
                unsafe {
                    (api.launch)(
                        function.as_ptr(),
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

        let mut flat_indices = vec![-1i32; output_len];
        let mut flat_scores = vec![0.0f64; output_len];
        let mut row_counts = vec![0i32; rows];
        let mut row_status = vec![0i32; rows];
        selected.download(&mut flat_indices)?;
        scores.download(&mut flat_scores)?;
        counts.download(&mut row_counts)?;
        status.download(&mut row_status)?;
        if row_status.iter().any(|value| *value != 0) {
            return Err(Error::Invalid("non-finite legal pair score"));
        }

        let mut indices = vec![None; output_len];
        let mut valid_out = vec![false; output_len];
        let mut weights = vec![0.0f64; output_len];
        for row in 0..rows {
            let count = usize::try_from(row_counts[row])
                .map_err(|_| Error::Invalid("invalid pair count"))?;
            if count > k {
                return Err(Error::Invalid("device pair count exceeds cap"));
            }
            let start = row * k;
            let group_start = (row / group_size) * sources;
            let mut previous: Option<(f64, usize)> = None;
            for rank in 0..count {
                let raw_index = flat_indices[start + rank];
                if raw_index < 0 || raw_index >= candidates_i32 {
                    return Err(Error::Invalid("device pair index out of range"));
                }
                let index = raw_index as usize;
                let left_index = index / sources;
                let right_index = index % sources;
                if left_index == right_index
                    || !source_valid[group_start + left_index]
                    || !source_valid[group_start + right_index]
                {
                    return Err(Error::Invalid("device selected an invalid pair"));
                }
                let score = flat_scores[start + rank];
                if !score.is_finite() {
                    return Err(Error::Invalid("non-finite selected pair score"));
                }
                let expected = left_scores[row * sources + left_index]
                    + right_scores[row * sources + right_index];
                if score.to_bits() != expected.to_bits() {
                    return Err(Error::Invalid("FP64 device pair score mismatch"));
                }
                if let Some((previous_score, previous_index)) = previous {
                    if score > previous_score
                        || (score == previous_score && index <= previous_index)
                    {
                        return Err(Error::Invalid("device pair order is not stable"));
                    }
                }
                previous = Some((score, index));
                indices[start + rank] = Some(index);
                valid_out[start + rank] = true;
            }

            let mut maximum = f64::NEG_INFINITY;
            for rank in 0..k {
                if valid_out[start + rank] {
                    maximum = maximum.max(flat_scores[start + rank]);
                }
            }
            if maximum == f64::NEG_INFINITY {
                continue;
            }
            let mut denominator = 0.0f64;
            for rank in 0..k {
                if !valid_out[start + rank] {
                    continue;
                }
                let shifted = flat_scores[start + rank] - maximum;
                if !shifted.is_finite() {
                    return Err(Error::Invalid("non-finite selected softmax shift"));
                }
                let exponential = shifted.exp();
                weights[start + rank] = exponential;
                denominator += exponential;
            }
            if !denominator.is_finite() || denominator == 0.0 {
                return Err(Error::Invalid("non-finite selected softmax partition"));
            }
            for rank in 0..k {
                if valid_out[start + rank] {
                    weights[start + rank] /= denominator;
                }
            }
        }

        Ok(GlobalPairSelectionF64 {
            indices,
            valid: valid_out,
            scores: flat_scores,
            weights,
            rows,
            mask_groups,
            sources,
            cap: k,
        })
    }

    /// Synchronize pending work on this operator's stream.
    pub fn synchronize(&self) -> Result<()> {
        self.stream.synchronize()
    }
}
