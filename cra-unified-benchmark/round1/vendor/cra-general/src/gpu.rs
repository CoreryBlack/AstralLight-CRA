//! Hybrid CUDA execution for general CRA training and inference.
//!
//! Linear projections and position-read matrix products use `cra-gpu`'s
//! pedantic FP32 cuBLAS path; an explicitly opted-in selector uses FP64 CUDA,
//! and an explicitly opted-in optimizer keeps AdamW state on the device. Other
//! model operations and persistent model storage remain host-side f64. A
//! bounded exact-content cache reuses repeated linear input rows without
//! retaining activations across unrelated CUDA workspaces. There is no silent
//! CPU fallback: CUDA initialization and launch errors are returned to callers.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::fmt;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

use cra_gpu::{
    Device, DeviceAdamW, DeviceAdamWConfig, DeviceBuffer, Error as CudaError, Gemm,
    GlobalPairSelectF64, Matrix, Stream,
};

pub use cra_gpu::{
    GlobalPairSelect, GlobalPairSelectF64 as CudaGlobalPairSelectF64, GlobalPairSelection,
    GlobalPairSelectionF64 as CudaGlobalPairSelectionF64, TrustedGeneralAdamwPtx,
    TrustedGeneralPairPartitionedPtx, TrustedGeneralPairPtx,
};

/// Error returned by the strict CUDA projection.
#[derive(Debug)]
pub enum Error {
    /// A shape, scalar, or non-finite input violates the operator contract.
    Invalid(&'static str),
    /// Host-side element-count arithmetic overflowed.
    Overflow,
    /// The CUDA driver or cuBLAS is unavailable or returned an error.
    Cuda(CudaError),
}

impl fmt::Display for Error {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(what) => write!(out, "invalid strict CUDA linear argument: {what}"),
            Self::Overflow => write!(out, "strict CUDA linear size overflow"),
            Self::Cuda(error) => write!(out, "strict CUDA linear: {error}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<CudaError> for Error {
    fn from(value: CudaError) -> Self {
        Self::Cuda(value)
    }
}

/// Result type for this CUDA operator.
pub type Result<T> = std::result::Result<T, Error>;

const DEFAULT_MAX_WEIGHT_CACHE_DEVICE_BYTES: usize = 64 << 20;
const DEFAULT_MAX_WEIGHT_CACHE_HOST_BYTES: usize = 8 << 20;

/// Bounds the exact-content linear-weight and linear-input caches used by
/// [`CudaBackend`]. Each cache is individually bounded by these limits; all
/// resident buffers still count against the backend's explicit CUDA budget.
///
/// Cached host snapshots and device buffers each have their own limit. The
/// default keeps at most 8 MiB of host snapshots and 64 MiB of device weights,
/// further bounded by the backend's explicit device allocation budget. Set
/// either limit to zero to disable that part of caching.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaWeightCacheConfig {
    /// Maximum bytes held by one cache's FP32 device buffers.
    pub max_device_bytes: usize,
    /// Maximum bytes held by one cache's exact FP32 host snapshots.
    pub max_host_bytes: usize,
}

impl CudaWeightCacheConfig {
    /// Conservative cache limits derived from an explicit device budget.
    pub fn for_device_budget(budget_bytes: usize) -> Self {
        Self {
            max_device_bytes: (budget_bytes / 8).min(DEFAULT_MAX_WEIGHT_CACHE_DEVICE_BYTES),
            max_host_bytes: (budget_bytes / 64).min(DEFAULT_MAX_WEIGHT_CACHE_HOST_BYTES),
        }
    }
}

/// Observable counters for the bounded CUDA linear-weight cache.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CudaWeightCacheStats {
    /// Linear forward/VJP calls that reused an exact cached device weight.
    pub hits: u64,
    /// Linear forward/VJP calls without a reusable exact cache entry.
    pub misses: u64,
    /// Cached entries removed by LRU pressure or selector workspace needs.
    pub evictions: u64,
    /// Calls that bypassed insertion or reuse because limits/headroom disallowed it.
    pub bypasses: u64,
    /// Number of times the cache was cleared before GPU pair selection.
    pub selector_clears: u64,
    /// Current bytes held by exact host-side FP32 snapshots.
    pub cached_host_bytes: usize,
    /// Current bytes held by cached CUDA weight buffers.
    pub cached_device_bytes: usize,
}

/// Counters for the one-entry exact-content linear-input cache.
///
/// The cache lets adjacent projections over the same rows share one device
/// upload (for example, the CRA address/content projections). It is bounded by
/// the configured cache limits and is cleared before CUDA workspaces that do
/// not consume a linear input.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CudaLinearInputCacheStats {
    /// Linear forward calls that reused an exact cached input buffer.
    pub hits: u64,
    /// Linear forward calls that did not match the cached input.
    pub misses: u64,
    /// Cached input buffers released on input changes or workspace boundaries.
    pub evictions: u64,
    /// Input buffers not retained because configured host/device limits were too small.
    pub bypasses: u64,
    /// Current bytes held by the cached CUDA input buffer.
    pub cached_device_bytes: usize,
    /// Current bytes held by the exact FP32 host snapshot.
    pub cached_host_bytes: usize,
}

struct CachedLinearWeight {
    shape: [usize; 2],
    values: Vec<f32>,
    buffer: DeviceBuffer<f32>,
    bytes: usize,
}

struct LinearWeightCache {
    entries: VecDeque<CachedLinearWeight>,
    config: CudaWeightCacheConfig,
    stats: CudaWeightCacheStats,
}

struct CachedLinearInput {
    shape: [usize; 2],
    values: Vec<f32>,
    buffer: DeviceBuffer<f32>,
    bytes: usize,
}

struct LinearInputCache {
    entry: Option<CachedLinearInput>,
    max_device_bytes: usize,
    max_host_bytes: usize,
    stats: CudaLinearInputCacheStats,
}

impl LinearInputCache {
    fn new(config: CudaWeightCacheConfig) -> Self {
        Self {
            entry: None,
            max_device_bytes: config.max_device_bytes,
            max_host_bytes: config.max_host_bytes,
            stats: CudaLinearInputCacheStats::default(),
        }
    }

    fn prepare(&mut self, shape: [usize; 2], values: &[f32]) -> bool {
        if self.entry.as_ref().is_some_and(|entry| {
            exact_linear_input_match(shape, values, entry.shape, &entry.values)
        }) {
            self.stats.hits = self.stats.hits.saturating_add(1);
            return true;
        }
        self.stats.misses = self.stats.misses.saturating_add(1);
        self.clear();
        false
    }

    fn can_retain(&self, bytes: usize) -> bool {
        linear_input_cache_can_retain(bytes, self.max_device_bytes, self.max_host_bytes)
    }

    fn insert(
        &mut self,
        shape: [usize; 2],
        values: Vec<f32>,
        buffer: DeviceBuffer<f32>,
        bytes: usize,
    ) {
        if !self.can_retain(bytes) {
            self.stats.bypasses = self.stats.bypasses.saturating_add(1);
            return;
        }
        self.stats.cached_device_bytes = bytes;
        self.stats.cached_host_bytes = bytes;
        self.entry = Some(CachedLinearInput {
            shape,
            values,
            buffer,
            bytes,
        });
    }

    fn clear(&mut self) {
        if let Some(entry) = self.entry.take() {
            self.stats.cached_device_bytes =
                self.stats.cached_device_bytes.saturating_sub(entry.bytes);
            self.stats.cached_host_bytes = self.stats.cached_host_bytes.saturating_sub(entry.bytes);
            self.stats.evictions = self.stats.evictions.saturating_add(1);
            drop(entry);
        }
    }

    fn stats(&self) -> CudaLinearInputCacheStats {
        self.stats
    }
}

impl LinearWeightCache {
    fn new(config: CudaWeightCacheConfig, budget_bytes: usize) -> Self {
        // Leave most of a caller's device budget for the live forward/backward
        // workspace. User-provided limits can reduce, but not enlarge, these
        // conservative ceilings.
        let config = CudaWeightCacheConfig {
            max_device_bytes: config
                .max_device_bytes
                .min(budget_bytes / 8)
                .min(DEFAULT_MAX_WEIGHT_CACHE_DEVICE_BYTES),
            max_host_bytes: config
                .max_host_bytes
                .min(budget_bytes / 64)
                .min(DEFAULT_MAX_WEIGHT_CACHE_HOST_BYTES),
        };
        Self {
            entries: VecDeque::new(),
            config,
            stats: CudaWeightCacheStats::default(),
        }
    }

    fn device_bytes(&self) -> usize {
        self.stats.cached_device_bytes
    }

    fn host_bytes(&self) -> usize {
        self.stats.cached_host_bytes
    }

    fn entry_bytes(&self) -> Vec<usize> {
        self.entries.iter().map(|entry| entry.bytes).collect()
    }

    fn exact_match(shape: [usize; 2], values: &[f32], entry: &CachedLinearWeight) -> bool {
        exact_linear_weight_match(shape, values, entry.shape, &entry.values)
    }

    /// Prepare the cache for one linear op without increasing its transient
    /// device peak beyond the same op's uncached workspace plus available
    /// budget slack. A cache hit is kept MRU; unrelated entries are evicted
    /// first. `additional_on_hit` excludes the already-resident weight while
    /// `workspace_on_miss` includes it.
    fn prepare(
        &mut self,
        shape: [usize; 2],
        values: &[f32],
        device: &Device,
        budget_bytes: usize,
        additional_on_hit: usize,
        workspace_on_miss: usize,
    ) -> bool {
        let found = self
            .entries
            .iter()
            .position(|entry| Self::exact_match(shape, values, entry));
        let mut free = match device.memory_info() {
            Ok((free, _)) => free,
            Err(_) => {
                self.stats.misses = self.stats.misses.saturating_add(1);
                self.stats.bypasses = self.stats.bypasses.saturating_add(1);
                self.clear_entries();
                return false;
            }
        };

        if let Some(index) = found {
            let entry = self.entries.remove(index).expect("located cache entry");
            let weight_bytes = entry.bytes;
            self.entries.push_back(entry);
            let entry_bytes = self.entry_bytes();
            let non_cache_current = device.explicit_bytes().saturating_sub(self.device_bytes());
            let evictions = cache_evictions_to_fit(
                &entry_bytes,
                non_cache_current,
                additional_on_hit,
                budget_bytes,
                free,
                additional_on_hit,
                true,
            );
            for _ in 0..evictions {
                free = free.saturating_add(self.evict_front());
            }
            if !explicit_headroom_fits(device.explicit_bytes(), additional_on_hit, budget_bytes)
                || free < additional_on_hit
            {
                self.evict_back();
                self.stats.misses = self.stats.misses.saturating_add(1);
                self.stats.bypasses = self.stats.bypasses.saturating_add(1);
                return false;
            }
            debug_assert!(self.device_bytes() >= weight_bytes);
            self.stats.hits = self.stats.hits.saturating_add(1);
            return true;
        }

        self.stats.misses = self.stats.misses.saturating_add(1);
        let entry_bytes = self.entry_bytes();
        let non_cache_current = device.explicit_bytes().saturating_sub(self.device_bytes());
        let evictions = cache_evictions_to_fit(
            &entry_bytes,
            non_cache_current,
            workspace_on_miss,
            budget_bytes,
            free,
            workspace_on_miss,
            false,
        );
        for _ in 0..evictions {
            free = free.saturating_add(self.evict_front());
        }
        false
    }

    /// Evict only as much cached weight state as needed before an unrelated
    /// CUDA operation, so its original transient workspace remains available.
    fn prepare_uncached_workspace(
        &mut self,
        device: &Device,
        budget_bytes: usize,
        workspace_bytes: usize,
    ) {
        let free = match device.memory_info() {
            Ok((free, _)) => free,
            Err(_) => {
                self.stats.bypasses = self.stats.bypasses.saturating_add(1);
                self.clear_entries();
                return;
            }
        };
        let entry_bytes = self.entry_bytes();
        let non_cache_current = device.explicit_bytes().saturating_sub(self.device_bytes());
        let evictions = cache_evictions_to_fit(
            &entry_bytes,
            non_cache_current,
            workspace_bytes,
            budget_bytes,
            free,
            workspace_bytes,
            false,
        );
        for _ in 0..evictions {
            self.evict_front();
        }
    }

    fn can_insert(&self, bytes: usize) -> bool {
        bytes > 0 && bytes <= self.config.max_device_bytes && bytes <= self.config.max_host_bytes
    }

    fn insert(
        &mut self,
        shape: [usize; 2],
        values: Vec<f32>,
        buffer: DeviceBuffer<f32>,
        bytes: usize,
    ) {
        if !self.can_insert(bytes) {
            self.stats.bypasses = self.stats.bypasses.saturating_add(1);
            return;
        }
        while self
            .device_bytes()
            .checked_add(bytes)
            .map_or(true, |total| total > self.config.max_device_bytes)
            || self
                .host_bytes()
                .checked_add(bytes)
                .map_or(true, |total| total > self.config.max_host_bytes)
        {
            if self.entries.is_empty() {
                self.stats.bypasses = self.stats.bypasses.saturating_add(1);
                return;
            }
            self.evict_front();
        }
        self.stats.cached_device_bytes += bytes;
        self.stats.cached_host_bytes += bytes;
        self.entries.push_back(CachedLinearWeight {
            shape,
            values,
            buffer,
            bytes,
        });
    }

    fn clear_for_selector(&mut self) {
        if !self.entries.is_empty() {
            self.stats.selector_clears = self.stats.selector_clears.saturating_add(1);
        }
        self.clear_entries();
    }

    fn clear_for_linear_head(&mut self) {
        self.clear_entries();
    }

    fn clear_entries(&mut self) {
        while !self.entries.is_empty() {
            self.evict_front();
        }
    }

    fn evict_front(&mut self) -> usize {
        let Some(entry) = self.entries.pop_front() else {
            return 0;
        };
        self.stats.cached_device_bytes = self.stats.cached_device_bytes.saturating_sub(entry.bytes);
        self.stats.cached_host_bytes = self.stats.cached_host_bytes.saturating_sub(entry.bytes);
        self.stats.evictions = self.stats.evictions.saturating_add(1);
        let bytes = entry.bytes;
        drop(entry);
        bytes
    }

    fn evict_back(&mut self) -> usize {
        let Some(entry) = self.entries.pop_back() else {
            return 0;
        };
        self.stats.cached_device_bytes = self.stats.cached_device_bytes.saturating_sub(entry.bytes);
        self.stats.cached_host_bytes = self.stats.cached_host_bytes.saturating_sub(entry.bytes);
        self.stats.evictions = self.stats.evictions.saturating_add(1);
        let bytes = entry.bytes;
        drop(entry);
        bytes
    }

    fn stats(&self) -> CudaWeightCacheStats {
        self.stats
    }

    fn config(&self) -> CudaWeightCacheConfig {
        self.config
    }
}

fn explicit_headroom_fits(current: usize, additional: usize, budget: usize) -> bool {
    current
        .checked_add(additional)
        .is_some_and(|total| total <= budget)
}

fn explicit_headroom_after_reclaimable_cache(
    budget_bytes: usize,
    explicit_current_bytes: usize,
    reclaimable_cache_bytes: usize,
) -> usize {
    let non_cache_current = explicit_current_bytes.saturating_sub(reclaimable_cache_bytes);
    budget_bytes.saturating_sub(non_cache_current)
}

fn exact_linear_weight_match(
    shape: [usize; 2],
    values: &[f32],
    cached_shape: [usize; 2],
    cached_values: &[f32],
) -> bool {
    shape == cached_shape
        && values.len() == cached_values.len()
        && values
            .iter()
            .zip(cached_values)
            .all(|(current, cached)| current.to_bits() == cached.to_bits())
}

fn exact_linear_input_match(
    shape: [usize; 2],
    values: &[f32],
    cached_shape: [usize; 2],
    cached_values: &[f32],
) -> bool {
    shape == cached_shape
        && values.len() == cached_values.len()
        && values
            .iter()
            .zip(cached_values)
            .all(|(current, cached)| current.to_bits() == cached.to_bits())
}

fn linear_input_cache_can_retain(
    bytes: usize,
    max_device_bytes: usize,
    max_host_bytes: usize,
) -> bool {
    bytes > 0 && bytes <= max_device_bytes && bytes <= max_host_bytes
}

fn linear_workspace_bytes(
    input_bytes: usize,
    weight_bytes: usize,
    output_bytes: usize,
    input_is_resident: bool,
) -> Result<(usize, usize)> {
    let input_bytes = if input_is_resident { 0 } else { input_bytes };
    let additional_on_weight_hit = sum_bytes(&[input_bytes, output_bytes])?;
    let workspace_on_weight_miss = sum_bytes(&[input_bytes, weight_bytes, output_bytes])?;
    Ok((additional_on_weight_hit, workspace_on_weight_miss))
}

fn linear_vjp_workspace_bytes(
    input_bytes: usize,
    weight_bytes: usize,
    grad_output_bytes: usize,
    input_is_resident: bool,
) -> Result<(usize, usize)> {
    let input_upload_bytes = if input_is_resident { 0 } else { input_bytes };
    let additional_on_weight_hit = sum_bytes(&[
        grad_output_bytes,
        input_upload_bytes,
        input_bytes,
        weight_bytes,
    ])?;
    let workspace_on_weight_miss = sum_bytes(&[additional_on_weight_hit, weight_bytes])?;
    Ok((additional_on_weight_hit, workspace_on_weight_miss))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CudaLinearHeadSessionCapability {
    /// The session is used only for chunked forward projection.
    ForwardOnly,
    /// The session will also be used by the chunked linear VJP.
    ForwardAndVjp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HeadGradientState {
    Empty,
    Accumulating,
    Poisoned,
}

fn head_gradient_beta(state: HeadGradientState) -> Result<f32> {
    match state {
        HeadGradientState::Empty => Ok(0.0),
        HeadGradientState::Accumulating => Ok(1.0),
        HeadGradientState::Poisoned => Err(Error::Invalid(
            "linear-head session gradient accumulator is poisoned",
        )),
    }
}

fn validate_head_gradient_finish(state: HeadGradientState) -> Result<()> {
    match state {
        HeadGradientState::Accumulating => Ok(()),
        HeadGradientState::Empty => {
            Err(Error::Invalid("linear-head session has no accumulated VJP"))
        }
        HeadGradientState::Poisoned => Err(Error::Invalid(
            "linear-head session gradient accumulator is poisoned",
        )),
    }
}

fn linear_head_session_workspace_bytes(
    rows: usize,
    input_width: usize,
    output_width: usize,
    capability: CudaLinearHeadSessionCapability,
) -> Result<(usize, usize)> {
    if rows == 0 || input_width == 0 || output_width == 0 {
        return Err(Error::Invalid("empty linear-head session dimension"));
    }
    let input_bytes = buffer_bytes::<f32>(rows.checked_mul(input_width).ok_or(Error::Overflow)?)?;
    let output_bytes = buffer_bytes::<f32>(rows.checked_mul(output_width).ok_or(Error::Overflow)?)?;
    let weight_bytes = buffer_bytes::<f32>(
        input_width
            .checked_mul(output_width)
            .ok_or(Error::Overflow)?,
    )?;
    let forward_workspace = sum_bytes(&[input_bytes, output_bytes])?;
    let workspace = match capability {
        CudaLinearHeadSessionCapability::ForwardOnly => forward_workspace,
        CudaLinearHeadSessionCapability::ForwardAndVjp => {
            // The head weight and cross-chunk dW accumulator stay resident for
            // the whole session. Reserve their combined footprint plus the
            // largest chunk-local forward (x/logits) or VJP (dY/x/dX) scratch.
            let vjp_scratch = sum_bytes(&[output_bytes, input_bytes, input_bytes])?;
            sum_bytes(&[weight_bytes, forward_workspace.max(vjp_scratch)])?
        }
    };
    Ok((weight_bytes, workspace))
}

fn validate_session_capability(
    actual: CudaLinearHeadSessionCapability,
    requested: Option<CudaLinearHeadSessionCapability>,
) -> Result<()> {
    if requested == Some(actual) {
        Ok(())
    } else {
        Err(Error::Invalid("linear-head session capability changed"))
    }
}

fn validate_session_vjp_capability(capability: CudaLinearHeadSessionCapability) -> Result<()> {
    match capability {
        CudaLinearHeadSessionCapability::ForwardOnly => Err(Error::Invalid(
            "forward-only linear-head session does not support VJP",
        )),
        CudaLinearHeadSessionCapability::ForwardAndVjp => Ok(()),
    }
}

fn linear_head_session_fits(
    explicit_current: usize,
    explicit_budget: usize,
    physical_free: usize,
    weight_bytes: usize,
    workspace_bytes: usize,
) -> bool {
    weight_bytes
        .checked_add(workspace_bytes)
        .is_some_and(|additional| {
            additional <= physical_free
                && explicit_headroom_fits(explicit_current, additional, explicit_budget)
        })
}

fn cache_evictions_to_fit(
    entry_bytes_oldest_first: &[usize],
    non_cache_current: usize,
    additional_explicit: usize,
    explicit_budget: usize,
    device_free: usize,
    additional_device: usize,
    preserve_newest: bool,
) -> usize {
    let mut retained = entry_bytes_oldest_first
        .iter()
        .try_fold(0usize, |sum, bytes| sum.checked_add(*bytes))
        .unwrap_or(usize::MAX);
    let mut released = 0usize;
    let max_evict = entry_bytes_oldest_first
        .len()
        .saturating_sub(if preserve_newest { 1 } else { 0 });
    for index in 0..=max_evict {
        let explicit_fits = non_cache_current
            .checked_add(retained)
            .and_then(|value| value.checked_add(additional_explicit))
            .is_some_and(|total| total <= explicit_budget);
        let device_fits = device_free
            .checked_add(released)
            .is_some_and(|available| available >= additional_device);
        if explicit_fits && device_fits {
            return index;
        }
        if index == max_evict {
            break;
        }
        let bytes = entry_bytes_oldest_first[index];
        retained = retained.saturating_sub(bytes);
        released = released.saturating_add(bytes);
    }
    max_evict
}

fn buffer_bytes<T>(len: usize) -> Result<usize> {
    len.checked_mul(std::mem::size_of::<T>())
        .ok_or(Error::Overflow)
}

/// Explicit CUDA context for the hybrid general-CRA execution path.
///
/// Linear matrix products use FP32 CUDA; model storage and other tape
/// operations remain on the host as f64. Clones share one CUDA stream and
/// cuBLAS handle. A bounded exact-content cache reuses one resident input
/// across repeated projections, but other operands and results still cross
/// the host/device boundary per operation.
#[derive(Clone)]
pub struct CudaBackend {
    resources: Rc<CudaResources>,
}

/// Owns the device RHS for exactly one position-attention forward or VJP.
/// Keeping the buffer in this scope makes its device allocation release
/// automatically when the operation finishes.
struct ResidentPositionRhs<B> {
    buffer: B,
    batch: usize,
    rows: usize,
    columns: usize,
}

impl<B> ResidentPositionRhs<B> {
    fn new(buffer: B, batch: usize, rows: usize, columns: usize) -> Self {
        Self {
            buffer,
            batch,
            rows,
            columns,
        }
    }
}

/// Short-lived CUDA session for chunked position-attention reads and VJPs.
pub(crate) struct CudaPositionRhsSession<'a> {
    backend: &'a CudaBackend,
    rhs: ResidentPositionRhs<DeviceBuffer<f32>>,
}

struct CudaResources {
    device: Device,
    budget_bytes: usize,
    // Gemm retains the stream state too; keeping the Stream makes ownership
    // explicit and lets all cloned backends share one submission stream.
    _stream: Stream,
    gemm: RefCell<Gemm>,
    pair_select_f64: RefCell<Option<GlobalPairSelectF64>>,
    linear_weights: RefCell<LinearWeightCache>,
    linear_input: RefCell<LinearInputCache>,
}

impl fmt::Debug for CudaBackend {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.debug_struct("CudaBackend").finish_non_exhaustive()
    }
}

impl CudaBackend {
    /// Whether two backend handles share the same CUDA context, stream and
    /// cuBLAS state.
    pub fn shares_context(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.resources, &other.resources)
    }

    /// Open a device once. Failure is returned; there is no CPU fallback.
    pub fn open(ordinal: i32, budget_bytes: usize) -> Result<Self> {
        Self::open_with_cache_config(
            ordinal,
            budget_bytes,
            CudaWeightCacheConfig::for_device_budget(budget_bytes),
        )
    }

    /// Open CUDA with explicit bounds for exact-content linear weight and
    /// repeated linear input reuse.
    ///
    /// The effective limits are clamped to one eighth of `budget_bytes` for
    /// device buffers, one sixty-fourth for host snapshots, and fixed safety
    /// ceilings. A zero limit disables that side of caching.
    pub fn open_with_cache_config(
        ordinal: i32,
        budget_bytes: usize,
        cache_config: CudaWeightCacheConfig,
    ) -> Result<Self> {
        Self::open_inner(ordinal, budget_bytes, None, None, cache_config)
    }

    /// Open CUDA and explicitly opt in to FP64 GPU pair selection for the
    /// low-memory core path. The existing [`Self::open`] keeps pair selection
    /// on the host; it does not attempt to load or infer PTX. Once this method
    /// succeeds, any selection load or launch error propagates without CPU
    /// fallback.
    ///
    /// `ptx` must be trusted output built from
    /// [`GlobalPairSelectF64::CUDA_SOURCE`] with the matching ABI, without fast
    /// math or contraction. No other pair-selection implementation is loaded.
    pub fn open_with_pair_select_ptx(
        ordinal: i32,
        budget_bytes: usize,
        ptx: &TrustedGeneralPairPtx,
    ) -> Result<Self> {
        Self::open_with_pair_select_ptx_and_cache_config(
            ordinal,
            budget_bytes,
            ptx,
            CudaWeightCacheConfig::for_device_budget(budget_bytes),
        )
    }

    /// Open CUDA with trusted pair-selection PTX and explicit cache limits.
    pub fn open_with_pair_select_ptx_and_cache_config(
        ordinal: i32,
        budget_bytes: usize,
        ptx: &TrustedGeneralPairPtx,
        cache_config: CudaWeightCacheConfig,
    ) -> Result<Self> {
        Self::open_inner(ordinal, budget_bytes, Some(ptx), None, cache_config)
    }

    /// Open CUDA with the explicitly experimental exact partitioned FP64 pair
    /// selector. Caps up to four use its one-pass local top-cap kernel; larger
    /// caps use the original selector included in the same trusted PTX module.
    ///
    /// Use the model's low-memory CUDA training/evaluation path to invoke pair
    /// selection. The default [`Self::open`] and
    /// [`Self::open_with_pair_select_ptx`] never load or select this entrypoint.
    pub fn open_with_experimental_pair_select_ptx(
        ordinal: i32,
        budget_bytes: usize,
        ptx: &TrustedGeneralPairPartitionedPtx,
    ) -> Result<Self> {
        Self::open_with_experimental_pair_select_ptx_and_cache_config(
            ordinal,
            budget_bytes,
            ptx,
            CudaWeightCacheConfig::for_device_budget(budget_bytes),
        )
    }

    /// Open CUDA with the experimental selector and explicit cache limits.
    pub fn open_with_experimental_pair_select_ptx_and_cache_config(
        ordinal: i32,
        budget_bytes: usize,
        ptx: &TrustedGeneralPairPartitionedPtx,
        cache_config: CudaWeightCacheConfig,
    ) -> Result<Self> {
        Self::open_inner(ordinal, budget_bytes, None, Some(ptx), cache_config)
    }

    fn open_inner(
        ordinal: i32,
        budget_bytes: usize,
        ptx: Option<&TrustedGeneralPairPtx>,
        partitioned_ptx: Option<&TrustedGeneralPairPartitionedPtx>,
        cache_config: CudaWeightCacheConfig,
    ) -> Result<Self> {
        let device = Device::open_with_budget(ordinal, budget_bytes)?;
        let stream = device.stream()?;
        let gemm = Gemm::new(&stream)?;
        let pair_select_f64 = if let Some(ptx) = partitioned_ptx {
            Some(GlobalPairSelectF64::load_partitioned_trusted_on_stream(
                &device, &stream, ptx,
            )?)
        } else {
            ptx.map(|ptx| GlobalPairSelectF64::load_trusted_on_stream(&device, &stream, ptx))
                .transpose()?
        };
        let linear_weights = LinearWeightCache::new(cache_config, budget_bytes);
        let linear_input = LinearInputCache::new(linear_weights.config());
        Ok(Self {
            resources: Rc::new(CudaResources {
                device,
                budget_bytes,
                _stream: stream,
                gemm: RefCell::new(gemm),
                pair_select_f64: RefCell::new(pair_select_f64),
                linear_weights: RefCell::new(linear_weights),
                linear_input: RefCell::new(linear_input),
            }),
        })
    }

    /// Current effective cache limits after clamping to the device budget.
    pub fn weight_cache_config(&self) -> CudaWeightCacheConfig {
        self.resources.linear_weights.borrow().config()
    }

    /// Cache hits, misses, evictions, and currently retained host/device bytes.
    pub fn weight_cache_stats(&self) -> CudaWeightCacheStats {
        self.resources.linear_weights.borrow().stats()
    }

    /// Cache counters for repeated identical FP32 linear inputs.
    pub fn linear_input_cache_stats(&self) -> CudaLinearInputCacheStats {
        self.resources.linear_input.borrow().stats()
    }

    fn clear_linear_input_cache(&self) -> Result<()> {
        self.resources
            .linear_input
            .try_borrow_mut()
            .map_err(|_| Error::Invalid("CUDA linear input cache is already in use"))?
            .clear();
        Ok(())
    }

    /// Run the first chunk of a language-model output head and,
    /// when the regular exact-content cache cannot retain its full weight,
    /// optionally pin that weight for the rest of the chunked head operation.
    /// The head session is created only when the caller expects more than one
    /// chunk, the requested session capability is present, and the complete
    /// workspace for that capability fits both explicit and currently
    /// available device-memory limits. A rejected session stays on the
    /// ordinary CUDA linear path.
    pub(crate) fn linear_head_forward(
        &self,
        input: &[f64],
        weight: &[f64],
        bias: &[f64],
        rows: usize,
        max_rows: usize,
        input_width: usize,
        output_width: usize,
        session_capability: Option<CudaLinearHeadSessionCapability>,
    ) -> Result<(Vec<f64>, Option<CudaLinearHeadSession>)> {
        let weight_bytes = buffer_bytes::<f32>(weight.len())?;
        let session_candidate = if session_capability.is_some() {
            let cache = self
                .resources
                .linear_weights
                .try_borrow()
                .map_err(|_| Error::Invalid("CUDA weight cache is already in use"))?;
            !cache.can_insert(weight_bytes)
        } else {
            false
        };
        if !session_candidate {
            return self
                .linear(input, weight, Some(bias), rows, input_width, output_width)
                .map(|output| (output, None));
        }

        // Preserve the linear operator's conversion order on the first chunk.
        let x = finite_f32(input)?;
        let w = finite_f32(weight)?;
        let b = finite_f32(bias)?;
        let (_, output_len, _) =
            validate_linear_operands(&x, &w, Some(&b), rows, input_width, output_width)?;
        if rows > max_rows {
            return Err(Error::Invalid("linear-head session row limit"));
        }
        let session = self.try_linear_head_session(
            &w,
            &b,
            max_rows,
            input_width,
            output_width,
            session_capability.expect("a candidate session has a capability"),
        )?;
        if let Some(session) = session {
            let output = session.linear_forward_f32(&x, rows, output_len)?;
            return Ok((output, Some(session)));
        }

        // The head is still executed by CUDA. The established path retains its
        // existing cache eviction, workspace and error behavior.
        self.linear_prepared(x, w, Some(b), rows, input_width, output_width)
            .map(|output| (output, None))
    }

    fn try_linear_head_session(
        &self,
        weight: &[f32],
        bias: &[f32],
        max_rows: usize,
        input_width: usize,
        output_width: usize,
        capability: CudaLinearHeadSessionCapability,
    ) -> Result<Option<CudaLinearHeadSession>> {
        let weight_len = output_width
            .checked_mul(input_width)
            .ok_or(Error::Overflow)?;
        if weight.len() != weight_len || bias.len() != output_width || max_rows == 0 {
            return Err(Error::Invalid("linear-head session operand extent"));
        }
        let weight_bytes = buffer_bytes::<f32>(weight_len)?;
        let (reserved_weight_bytes, workspace_bytes) =
            linear_head_session_workspace_bytes(max_rows, input_width, output_width, capability)?;
        debug_assert_eq!(weight_bytes, reserved_weight_bytes);

        let cache = self
            .resources
            .linear_weights
            .try_borrow()
            .map_err(|_| Error::Invalid("CUDA weight cache is already in use"))?;
        let weight_cache_bytes = cache.device_bytes();
        drop(cache);
        let input_cache = self
            .resources
            .linear_input
            .try_borrow()
            .map_err(|_| Error::Invalid("CUDA linear input cache is already in use"))?;
        let input_cache_bytes = input_cache.stats().cached_device_bytes;
        drop(input_cache);
        let releasable_cache_bytes = weight_cache_bytes.saturating_add(input_cache_bytes);
        let explicit_current = self
            .resources
            .device
            .explicit_bytes()
            .saturating_sub(releasable_cache_bytes);
        let Ok((physical_free, _)) = self.resources.device.memory_info() else {
            return Ok(None);
        };
        let physical_free = physical_free.saturating_add(releasable_cache_bytes);
        if !linear_head_session_fits(
            explicit_current,
            self.resources.budget_bytes,
            physical_free,
            reserved_weight_bytes,
            workspace_bytes,
        ) {
            return Ok(None);
        }

        self.clear_linear_input_cache()?;
        self.resources
            .linear_weights
            .try_borrow_mut()
            .map_err(|_| Error::Invalid("CUDA weight cache is already in use"))?
            .clear_for_linear_head();
        let device_weight = self.resources.device.upload(weight)?;
        Ok(Some(CudaLinearHeadSession {
            backend: self.clone(),
            weight: device_weight,
            bias: bias.to_vec(),
            rows_limit: max_rows,
            input_width,
            output_width,
            weight_len,
            capability,
            weight_gradient: RefCell::new(None),
            weight_gradient_state: Cell::new(HeadGradientState::Empty),
        }))
    }

    /// Create a device AdamW optimizer that shares this backend's CUDA context
    /// and stream. Existing cached linear weights are evicted first so the
    /// optimizer's persistent state is included in the backend's explicit
    /// allocation budget.
    ///
    /// The caller must explicitly provide trusted PTX built from
    /// `DeviceAdamW::CUDA_SOURCE`. Parameters and `decay` must have identical
    /// packed order and length; the higher-level trainer supplies its validated
    /// [`crate::optim::ParameterLayout`].
    pub fn load_device_adamw(
        &self,
        ptx: &TrustedGeneralAdamwPtx,
        parameters: &[f32],
        decay: &[bool],
        config: DeviceAdamWConfig,
    ) -> Result<DeviceAdamW> {
        self.clear_linear_input_cache()?;
        self.resources
            .linear_weights
            .try_borrow_mut()
            .map_err(|_| Error::Invalid("CUDA weight cache is already in use"))?
            .clear_entries();
        DeviceAdamW::load_trusted_on_stream(
            &self.resources.device,
            &self.resources._stream,
            ptx,
            parameters,
            decay,
            config,
        )
        .map_err(Error::from)
    }

    /// Restore a device AdamW optimizer directly from a packed checkpoint
    /// state on this backend's context and stream.
    pub fn load_device_adamw_state(
        &self,
        ptx: &TrustedGeneralAdamwPtx,
        parameters: &[f32],
        moment1: &[f32],
        moment2: &[f32],
        step: u64,
        decay: &[bool],
        config: DeviceAdamWConfig,
    ) -> Result<DeviceAdamW> {
        self.clear_linear_input_cache()?;
        self.resources
            .linear_weights
            .try_borrow_mut()
            .map_err(|_| Error::Invalid("CUDA weight cache is already in use"))?
            .clear_entries();
        DeviceAdamW::load_trusted_state_on_stream(
            &self.resources.device,
            &self.resources._stream,
            ptx,
            parameters,
            moment1,
            moment2,
            step,
            decay,
            config,
        )
        .map_err(Error::from)
    }

    pub(crate) fn has_pair_selector(&self) -> bool {
        self.resources.pair_select_f64.borrow().is_some()
    }

    /// Run the opted-in FP64 CUDA pair selector while reusing this backend's
    /// device and submission stream. Invalid top-k ranks use the same
    /// lexicographic legal-mask complement indices as the CPU selector.
    pub(crate) fn select_pair_sums_from_sources(
        &self,
        left: &[f64],
        right: &[f64],
        source_mask: &[bool],
        targets: usize,
        slots: usize,
        side: usize,
        cap: usize,
    ) -> Result<crate::select::Selection> {
        self.clear_linear_input_cache()?;
        let rows = targets.checked_mul(slots).ok_or(Error::Overflow)?;
        let candidates = side.checked_mul(side).ok_or(Error::Overflow)?;
        let k = cap.min(candidates);
        let expected = rows.checked_mul(k).ok_or(Error::Overflow)?;
        let mut selector = self
            .resources
            .pair_select_f64
            .try_borrow_mut()
            .map_err(|_| Error::Invalid("CUDA pair selector is already in use"))?;
        let selector = selector
            .as_mut()
            .ok_or(Error::Invalid("CUDA pair selector PTX was not opted in"))?;
        // Selector scratch shares the same explicit Device allocation budget.
        // Release cached linear weights before allocating that workspace.
        self.resources
            .linear_weights
            .try_borrow_mut()
            .map_err(|_| Error::Invalid("CUDA weight cache is already in use"))?
            .clear_for_selector();
        let selected =
            selector.select_grouped(left, right, source_mask, rows, targets, side, cap)?;
        if selected.indices.len() != expected
            || selected.valid.len() != expected
            || selected.scores.len() != expected
            || selected.weights.len() != expected
        {
            return Err(Error::Invalid("CUDA pair selector output extent"));
        }

        let mut indices = Vec::with_capacity(expected);
        for row in 0..rows {
            let group_start = (row / slots) * side;
            let row_start = row * k;
            let mut next_invalid = 0usize;
            for rank in 0..k {
                let slot = row_start + rank;
                if selected.valid[slot] {
                    let index = selected.indices[slot]
                        .ok_or(Error::Invalid("valid CUDA pair has no index"))?;
                    indices.push(u32::try_from(index).map_err(|_| Error::Overflow)?);
                    continue;
                }
                while next_invalid < candidates {
                    let left_index = next_invalid / side;
                    let right_index = next_invalid % side;
                    let is_valid = left_index != right_index
                        && source_mask[group_start + left_index]
                        && source_mask[group_start + right_index];
                    if !is_valid {
                        break;
                    }
                    next_invalid += 1;
                }
                if next_invalid == candidates {
                    return Err(Error::Invalid("not enough invalid pair indices"));
                }
                indices.push(u32::try_from(next_invalid).map_err(|_| Error::Overflow)?);
                next_invalid += 1;
            }
        }
        Ok(crate::select::Selection {
            k,
            n: candidates,
            indices,
            valid: selected.valid,
            scores: selected.scores,
            weights: selected.weights,
        })
    }

    /// Batched row-major FP32 GEMM used by the hybrid tape's position read.
    /// All buffers are transferred per call; the cuBLAS stream is reused.
    pub(crate) fn matmul(
        &self,
        a: &[f64],
        b: &[f64],
        batch: usize,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<f64>> {
        let [a_len, b_len, out_len] = matmul_extents(batch, m, k, n)?;
        if a.len() != a_len || b.len() != b_len {
            return Err(Error::Invalid("batched matmul operand extent"));
        }
        self.clear_linear_input_cache()?;
        let a = finite_f32(a)?;
        let b = finite_f32(b)?;
        let workspace = sum_bytes(&[
            buffer_bytes::<f32>(a_len)?,
            buffer_bytes::<f32>(b_len)?,
            buffer_bytes::<f32>(out_len)?,
        ])?;
        self.resources
            .linear_weights
            .try_borrow_mut()
            .map_err(|_| Error::Invalid("CUDA weight cache is already in use"))?
            .prepare_uncached_workspace(
                &self.resources.device,
                self.resources.budget_bytes,
                workspace,
            );
        let a = self.resources.device.upload(&a)?;
        let b = self.resources.device.upload(&b)?;
        let mut output = self.resources.device.allocate::<f32>(out_len)?;
        self.resources
            .gemm
            .try_borrow_mut()
            .map_err(|_| Error::Invalid("CUDA backend GEMM handle is already in use"))?
            .multiply(
                (
                    &a,
                    Matrix {
                        rows: m,
                        cols: k,
                        batch,
                        transpose: false,
                    },
                ),
                (
                    &b,
                    Matrix {
                        rows: k,
                        cols: n,
                        batch,
                        transpose: false,
                    },
                ),
                (
                    &mut output,
                    Matrix {
                        rows: m,
                        cols: n,
                        batch,
                        transpose: false,
                    },
                ),
                1.0,
                0.0,
            )?;
        let mut values = vec![0.0f32; out_len];
        output.download(&mut values)?;
        if !values.iter().all(|value| value.is_finite()) {
            return Err(Error::Invalid("non-finite batched matmul output"));
        }
        Ok(values.into_iter().map(f64::from).collect())
    }

    /// Start a short-lived position-attention operation with its content RHS
    /// resident on device. The returned session owns that one buffer and drops
    /// it when the forward or VJP ends; it never enters the reusable weight or
    /// input caches.
    pub(crate) fn begin_position_rhs_session(
        &self,
        rhs: &[f64],
        batch: usize,
        rows: usize,
        columns: usize,
    ) -> Result<CudaPositionRhsSession<'_>> {
        let rhs_len = matmul_extents(batch, 1, rows, columns)?[1];
        if rhs.len() != rhs_len {
            return Err(Error::Invalid("position-attention RHS extent"));
        }
        // Preserve matmul's cache/validation order. This input is intentionally
        // outside both reusable caches for the session's short lifetime.
        self.clear_linear_input_cache()?;
        let rhs_values = finite_f32(rhs)?;
        let rhs_bytes = buffer_bytes::<f32>(rhs_len)?;
        self.resources
            .linear_weights
            .try_borrow_mut()
            .map_err(|_| Error::Invalid("CUDA weight cache is already in use"))?
            .prepare_uncached_workspace(
                &self.resources.device,
                self.resources.budget_bytes,
                rhs_bytes,
            );
        let rhs_buffer = self.resources.device.upload(&rhs_values)?;
        Ok(CudaPositionRhsSession {
            backend: self,
            rhs: ResidentPositionRhs::new(rhs_buffer, batch, rows, columns),
        })
    }

    /// Choose target rows for chunked position attention from explicit CUDA
    /// budget headroom after reclaimable linear caches and an 8 MiB host f64
    /// weight-block target. The VJP workspace is the limiting case, so one
    /// chunk size covers both forward and backward. Physical free memory does
    /// not change this choice: if another process leaves too little available,
    /// the selected fixed-size GEMM returns the allocation error.
    ///
    /// If the current headroom cannot fit even one target row, return one and
    /// let the actual GEMM report the budget error after the caller's global
    /// score/softmax preflight. This preserves the dense path's validation
    /// order.
    pub(crate) fn position_attention_target_chunk_rows(
        &self,
        batch: usize,
        tokens: usize,
        slots: usize,
        width: usize,
    ) -> Result<usize> {
        let cache_bytes = self
            .resources
            .linear_weights
            .try_borrow()
            .ok()
            .map(|cache| cache.device_bytes())
            .unwrap_or(0)
            .saturating_add(
                self.resources
                    .linear_input
                    .try_borrow()
                    .ok()
                    .map(|cache| cache.stats.cached_device_bytes)
                    .unwrap_or(0),
            );
        let explicit_headroom = explicit_headroom_after_reclaimable_cache(
            self.resources.budget_bytes,
            self.resources.device.explicit_bytes(),
            cache_bytes,
        );
        position_attention_chunk_rows_for_headroom(
            batch,
            tokens,
            slots,
            width,
            explicit_headroom,
            8 << 20,
        )
    }

    /// Preflight the full RHS content operand before a chunked read launches
    /// any GEMM. This scans without retaining a full FP32 conversion buffer.
    pub(crate) fn preflight_matmul_rhs(&self, rhs: &[f64]) -> Result<()> {
        validate_finite_f32(rhs)
    }

    /// Preflight the full RHS and output cotangent in the same conversion
    /// order as [`Self::matmul_vjp`], without allocating temporary FP32 copies.
    pub(crate) fn preflight_matmul_vjp_rhs_delta(&self, rhs: &[f64], delta: &[f64]) -> Result<()> {
        validate_finite_f32(rhs)?;
        validate_finite_f32(delta)
    }

    /// Match the CUDA matmul VJP's post-GEMM FP32 finiteness check for a host
    /// accumulation of chunk-local `dB` partials.
    pub(crate) fn validate_matmul_vjp_accumulated_result(&self, values: &[f64]) -> Result<()> {
        validate_finite_f32(values)
            .map_err(|_| Error::Invalid("non-finite batched matmul gradient"))
    }

    /// Analytic batched GEMM VJP: dA = dC Bᵀ, dB = Aᵀ dC.
    pub(crate) fn matmul_vjp(
        &self,
        a: &[f64],
        b: &[f64],
        delta: &[f64],
        batch: usize,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        let [a_len, b_len, out_len] = matmul_extents(batch, m, k, n)?;
        if a.len() != a_len || b.len() != b_len || delta.len() != out_len {
            return Err(Error::Invalid("batched matmul gradient extent"));
        }
        self.clear_linear_input_cache()?;
        let a_values = finite_f32(a)?;
        let b_values = finite_f32(b)?;
        let delta_values = finite_f32(delta)?;
        let workspace = sum_bytes(&[
            buffer_bytes::<f32>(a_len)?,
            buffer_bytes::<f32>(b_len)?,
            buffer_bytes::<f32>(out_len)?,
            buffer_bytes::<f32>(a_len)?,
            buffer_bytes::<f32>(b_len)?,
        ])?;
        self.resources
            .linear_weights
            .try_borrow_mut()
            .map_err(|_| Error::Invalid("CUDA weight cache is already in use"))?
            .prepare_uncached_workspace(
                &self.resources.device,
                self.resources.budget_bytes,
                workspace,
            );
        let a = self.resources.device.upload(&a_values)?;
        let b = self.resources.device.upload(&b_values)?;
        let delta = self.resources.device.upload(&delta_values)?;
        let mut da = self.resources.device.allocate::<f32>(a_len)?;
        let mut db = self.resources.device.allocate::<f32>(b_len)?;
        {
            let mut gemm = self
                .resources
                .gemm
                .try_borrow_mut()
                .map_err(|_| Error::Invalid("CUDA backend GEMM handle is already in use"))?;
            gemm.multiply(
                (
                    &delta,
                    Matrix {
                        rows: m,
                        cols: n,
                        batch,
                        transpose: false,
                    },
                ),
                (
                    &b,
                    Matrix {
                        rows: k,
                        cols: n,
                        batch,
                        transpose: true,
                    },
                ),
                (
                    &mut da,
                    Matrix {
                        rows: m,
                        cols: k,
                        batch,
                        transpose: false,
                    },
                ),
                1.0,
                0.0,
            )?;
            gemm.multiply(
                (
                    &a,
                    Matrix {
                        rows: m,
                        cols: k,
                        batch,
                        transpose: true,
                    },
                ),
                (
                    &delta,
                    Matrix {
                        rows: m,
                        cols: n,
                        batch,
                        transpose: false,
                    },
                ),
                (
                    &mut db,
                    Matrix {
                        rows: k,
                        cols: n,
                        batch,
                        transpose: false,
                    },
                ),
                1.0,
                0.0,
            )?;
        }
        let mut da_values = vec![0.0f32; a_len];
        let mut db_values = vec![0.0f32; b_len];
        da.download(&mut da_values)?;
        db.download(&mut db_values)?;
        if !da_values
            .iter()
            .chain(&db_values)
            .all(|value| value.is_finite())
        {
            return Err(Error::Invalid("non-finite batched matmul gradient"));
        }
        Ok((
            da_values.into_iter().map(f64::from).collect(),
            db_values.into_iter().map(f64::from).collect(),
        ))
    }

    pub(crate) fn linear(
        &self,
        input: &[f64],
        weight: &[f64],
        bias: Option<&[f64]>,
        rows: usize,
        input_width: usize,
        output_width: usize,
    ) -> Result<Vec<f64>> {
        let x = finite_f32(input)?;
        let w = finite_f32(weight)?;
        let b = bias.map(finite_f32).transpose()?;
        self.linear_prepared(x, w, b, rows, input_width, output_width)
    }

    fn linear_prepared(
        &self,
        x: Vec<f32>,
        w: Vec<f32>,
        b: Option<Vec<f32>>,
        rows: usize,
        input_width: usize,
        output_width: usize,
    ) -> Result<Vec<f64>> {
        let (_, output_len, _) =
            validate_linear_operands(&x, &w, b.as_deref(), rows, input_width, output_width)?;

        let shape = [output_width, input_width];
        let input_bytes = buffer_bytes::<f32>(x.len())?;
        let weight_bytes = buffer_bytes::<f32>(w.len())?;
        let output_bytes = buffer_bytes::<f32>(output_len)?;
        let mut input_cache = self
            .resources
            .linear_input
            .try_borrow_mut()
            .map_err(|_| Error::Invalid("CUDA linear input cache is already in use"))?;
        let input_cache_hit = input_cache.prepare([rows, input_width], &x);
        let (additional_on_hit, workspace_on_miss) =
            linear_workspace_bytes(input_bytes, weight_bytes, output_bytes, input_cache_hit)?;
        let mut cache = self
            .resources
            .linear_weights
            .try_borrow_mut()
            .map_err(|_| Error::Invalid("CUDA weight cache is already in use"))?;
        let cache_hit = cache.prepare(
            shape,
            &w,
            &self.resources.device,
            self.resources.budget_bytes,
            additional_on_hit,
            workspace_on_miss,
        );
        let mut pending_input = if input_cache_hit {
            None
        } else {
            Some(self.resources.device.upload(&x)?)
        };
        let input_device = if let Some(input_device) = pending_input.as_ref() {
            input_device
        } else {
            &input_cache
                .entry
                .as_ref()
                .expect("an exact input-cache hit retains its buffer")
                .buffer
        };
        let mut pending_weight = None;
        let mut output = if cache_hit {
            let weight_device = &cache
                .entries
                .back()
                .expect("cache hit retains its most-recent entry")
                .buffer;
            linear_forward_gemm(
                &self.resources.device,
                &self.resources.gemm,
                input_device,
                weight_device,
                rows,
                input_width,
                output_width,
                output_len,
            )?
        } else {
            let weight_device = self.resources.device.upload(&w)?;
            let output = linear_forward_gemm(
                &self.resources.device,
                &self.resources.gemm,
                input_device,
                &weight_device,
                rows,
                input_width,
                output_width,
                output_len,
            )?;
            pending_weight = Some(weight_device);
            output
        };
        if let Some(bias) = b.as_deref() {
            for row in output.chunks_exact_mut(output_width) {
                for (value, offset) in row.iter_mut().zip(bias) {
                    *value += offset;
                }
            }
        }
        if !output.iter().all(|value| value.is_finite()) {
            return Err(Error::Invalid("non-finite projection output"));
        }
        if let Some(weight_device) = pending_weight {
            cache.insert(shape, w, weight_device, weight_bytes);
        }
        if let Some(input_device) = pending_input.take() {
            input_cache.insert([rows, input_width], x, input_device, input_bytes);
        }
        Ok(output.into_iter().map(f64::from).collect())
    }

    pub(crate) fn linear_vjp(
        &self,
        input: &[f64],
        weight: &[f64],
        grad_output: &[f64],
        rows: usize,
        input_width: usize,
        output_width: usize,
        has_bias: bool,
    ) -> Result<LinearGradients> {
        let x = finite_f32(input)?;
        let w = finite_f32(weight)?;
        let dy = finite_f32(grad_output)?;
        let (input_len, output_len, weight_len) =
            validate_linear_operands(&x, &w, None, rows, input_width, output_width)?;
        if dy.len() != output_len {
            return Err(Error::Invalid("tape or output-gradient extent"));
        }
        if !dy.iter().all(|value| value.is_finite()) {
            return Err(Error::Invalid("output gradient must be finite"));
        }

        let shape = [output_width, input_width];
        let input_bytes = buffer_bytes::<f32>(input_len)?;
        let weight_bytes = buffer_bytes::<f32>(weight_len)?;
        let dy_bytes = buffer_bytes::<f32>(dy.len())?;
        let mut input_cache = self
            .resources
            .linear_input
            .try_borrow_mut()
            .map_err(|_| Error::Invalid("CUDA linear input cache is already in use"))?;
        let input_cache_hit = input_cache.prepare([rows, input_width], &x);
        let (additional_on_hit, workspace_on_miss) =
            linear_vjp_workspace_bytes(input_bytes, weight_bytes, dy_bytes, input_cache_hit)?;
        let mut cache = self
            .resources
            .linear_weights
            .try_borrow_mut()
            .map_err(|_| Error::Invalid("CUDA weight cache is already in use"))?;
        let cache_hit = cache.prepare(
            shape,
            &w,
            &self.resources.device,
            self.resources.budget_bytes,
            additional_on_hit,
            workspace_on_miss,
        );
        let dy_device = self.resources.device.upload(&dy)?;
        let mut pending_input = if input_cache_hit {
            None
        } else {
            Some(self.resources.device.upload(&x)?)
        };
        let input_device = if let Some(input_device) = pending_input.as_ref() {
            input_device
        } else {
            &input_cache
                .entry
                .as_ref()
                .expect("an exact input-cache hit retains its buffer")
                .buffer
        };
        let mut pending_weight = None;
        let (grad_input, grad_weight) = if cache_hit {
            let weight_device = &cache
                .entries
                .back()
                .expect("cache hit retains its most-recent entry")
                .buffer;
            linear_vjp_gemm(
                &self.resources.device,
                &self.resources.gemm,
                &dy_device,
                &input_device,
                weight_device,
                rows,
                input_width,
                output_width,
                input_len,
                weight_len,
            )?
        } else {
            let weight_device = self.resources.device.upload(&w)?;
            let gradients = linear_vjp_gemm(
                &self.resources.device,
                &self.resources.gemm,
                &dy_device,
                &input_device,
                &weight_device,
                rows,
                input_width,
                output_width,
                input_len,
                weight_len,
            )?;
            pending_weight = Some(weight_device);
            gradients
        };
        let grad_bias = has_bias.then(|| {
            let mut values = vec![0.0f32; output_width];
            for row in dy.chunks_exact(output_width) {
                for (sum, value) in values.iter_mut().zip(row) {
                    *sum += value;
                }
            }
            values
        });
        if !grad_input.iter().all(|value| value.is_finite())
            || !grad_weight.iter().all(|value| value.is_finite())
            || grad_bias
                .as_ref()
                .is_some_and(|values| !values.iter().all(|value| value.is_finite()))
        {
            return Err(Error::Invalid("non-finite projection gradient"));
        }
        if let Some(weight_device) = pending_weight {
            cache.insert(shape, w, weight_device, weight_bytes);
        }
        if let Some(input_device) = pending_input.take() {
            input_cache.insert([rows, input_width], x, input_device, input_bytes);
        }
        Ok(LinearGradients {
            input: grad_input,
            weight: grad_weight,
            bias: grad_bias,
        })
    }
}

impl CudaPositionRhsSession<'_> {
    /// Read one chunk using the session's already-resident RHS.
    pub(crate) fn matmul(&mut self, a: &[f64], batch: usize, rows: usize) -> Result<Vec<f64>> {
        let (rhs_batch, k, n) = (self.rhs.batch, self.rhs.rows, self.rhs.columns);
        if batch != rhs_batch {
            return Err(Error::Invalid("position-attention RHS batch"));
        }
        let [a_len, rhs_len, output_len] = matmul_extents(batch, rows, k, n)?;
        if a.len() != a_len || self.rhs.buffer.len() != rhs_len {
            return Err(Error::Invalid("position-attention matmul extent"));
        }
        let a_values = finite_f32(a)?;
        let workspace = sum_bytes(&[
            buffer_bytes::<f32>(a_len)?,
            buffer_bytes::<f32>(output_len)?,
        ])?;
        self.backend
            .resources
            .linear_weights
            .try_borrow_mut()
            .map_err(|_| Error::Invalid("CUDA weight cache is already in use"))?
            .prepare_uncached_workspace(
                &self.backend.resources.device,
                self.backend.resources.budget_bytes,
                workspace,
            );
        let a_buffer = self.backend.resources.device.upload(&a_values)?;
        let mut output = self.backend.resources.device.allocate::<f32>(output_len)?;
        self.backend
            .resources
            .gemm
            .try_borrow_mut()
            .map_err(|_| Error::Invalid("CUDA backend GEMM handle is already in use"))?
            .multiply(
                (
                    &a_buffer,
                    Matrix {
                        rows,
                        cols: k,
                        batch,
                        transpose: false,
                    },
                ),
                (
                    &self.rhs.buffer,
                    Matrix {
                        rows: k,
                        cols: n,
                        batch,
                        transpose: false,
                    },
                ),
                (
                    &mut output,
                    Matrix {
                        rows,
                        cols: n,
                        batch,
                        transpose: false,
                    },
                ),
                1.0,
                0.0,
            )?;
        let mut values = vec![0.0f32; output_len];
        output.download(&mut values)?;
        if !values.iter().all(|value| value.is_finite()) {
            return Err(Error::Invalid("non-finite batched matmul output"));
        }
        Ok(values.into_iter().map(f64::from).collect())
    }

    /// Compute one chunk's dWeights and dRHS using the resident operand.
    /// dRHS is downloaded per chunk; callers keep the existing host f64
    /// accumulation behavior across chunks.
    pub(crate) fn matmul_vjp(
        &mut self,
        a: &[f64],
        delta: &[f64],
        batch: usize,
        rows: usize,
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        let (rhs_batch, k, n) = (self.rhs.batch, self.rhs.rows, self.rhs.columns);
        if batch != rhs_batch {
            return Err(Error::Invalid("position-attention RHS batch"));
        }
        let [a_len, rhs_len, output_len] = matmul_extents(batch, rows, k, n)?;
        if a.len() != a_len || delta.len() != output_len || self.rhs.buffer.len() != rhs_len {
            return Err(Error::Invalid("position-attention matmul gradient extent"));
        }
        let a_values = finite_f32(a)?;
        let delta_values = finite_f32(delta)?;
        let a_bytes = buffer_bytes::<f32>(a_len)?;
        let rhs_bytes = buffer_bytes::<f32>(rhs_len)?;
        let output_bytes = buffer_bytes::<f32>(output_len)?;
        // The RHS buffer remains resident in the session. Temporary device
        // storage is A, delta, dA, and dRHS; the latter is the chunk's partial
        // content gradient returned to the host.
        let workspace = sum_bytes(&[a_bytes, output_bytes, a_bytes, rhs_bytes])?;
        self.backend
            .resources
            .linear_weights
            .try_borrow_mut()
            .map_err(|_| Error::Invalid("CUDA weight cache is already in use"))?
            .prepare_uncached_workspace(
                &self.backend.resources.device,
                self.backend.resources.budget_bytes,
                workspace,
            );
        let a_buffer = self.backend.resources.device.upload(&a_values)?;
        let delta_buffer = self.backend.resources.device.upload(&delta_values)?;
        let mut da = self.backend.resources.device.allocate::<f32>(a_len)?;
        let mut drhs = self.backend.resources.device.allocate::<f32>(rhs_len)?;
        {
            let mut gemm = self
                .backend
                .resources
                .gemm
                .try_borrow_mut()
                .map_err(|_| Error::Invalid("CUDA backend GEMM handle is already in use"))?;
            gemm.multiply(
                (
                    &delta_buffer,
                    Matrix {
                        rows,
                        cols: n,
                        batch,
                        transpose: false,
                    },
                ),
                (
                    &self.rhs.buffer,
                    Matrix {
                        rows: k,
                        cols: n,
                        batch,
                        transpose: true,
                    },
                ),
                (
                    &mut da,
                    Matrix {
                        rows,
                        cols: k,
                        batch,
                        transpose: false,
                    },
                ),
                1.0,
                0.0,
            )?;
            gemm.multiply(
                (
                    &a_buffer,
                    Matrix {
                        rows,
                        cols: k,
                        batch,
                        transpose: true,
                    },
                ),
                (
                    &delta_buffer,
                    Matrix {
                        rows,
                        cols: n,
                        batch,
                        transpose: false,
                    },
                ),
                (
                    &mut drhs,
                    Matrix {
                        rows: k,
                        cols: n,
                        batch,
                        transpose: false,
                    },
                ),
                1.0,
                0.0,
            )?;
        }
        let mut da_values = vec![0.0f32; a_len];
        let mut drhs_values = vec![0.0f32; rhs_len];
        da.download(&mut da_values)?;
        drhs.download(&mut drhs_values)?;
        if !da_values
            .iter()
            .chain(&drhs_values)
            .all(|value| value.is_finite())
        {
            return Err(Error::Invalid("non-finite batched matmul gradient"));
        }
        Ok((
            da_values.into_iter().map(f64::from).collect(),
            drhs_values.into_iter().map(f64::from).collect(),
        ))
    }
}

/// A temporary resident FP32 copy for a multi-chunk LM vocabulary head.
/// Forward-only sessions retain just the head weight. Training sessions also
/// reserve one full parameter-sized FP32 gradient accumulator; chunk dX/db
/// return to the host, and dW is downloaded once during finalization.
pub(crate) struct CudaLinearHeadSession {
    backend: CudaBackend,
    weight: DeviceBuffer<f32>,
    bias: Vec<f32>,
    rows_limit: usize,
    input_width: usize,
    output_width: usize,
    weight_len: usize,
    capability: CudaLinearHeadSessionCapability,
    weight_gradient: RefCell<Option<DeviceBuffer<f32>>>,
    weight_gradient_state: Cell<HeadGradientState>,
}

/// Chunk-local CUDA head VJP results when dW is accumulated in the session.
/// The parameter-sized weight gradient remains device-resident until the LM
/// head has processed every chunk.
pub(crate) struct CudaLinearHeadChunkGradients {
    pub(crate) input: Vec<f32>,
    pub(crate) bias: Option<Vec<f32>>,
}

impl CudaLinearHeadSession {
    pub(crate) fn validate_capability(
        &self,
        requested: Option<CudaLinearHeadSessionCapability>,
    ) -> Result<()> {
        validate_session_capability(self.capability, requested)
    }

    pub(crate) fn linear_forward(&self, input: &[f64], rows: usize) -> Result<Vec<f64>> {
        let x = finite_f32(input)?;
        let output_len = self.validate_input(&x, rows)?;
        self.linear_forward_f32(&x, rows, output_len)
    }

    fn linear_forward_f32(&self, x: &[f32], rows: usize, output_len: usize) -> Result<Vec<f64>> {
        let input = self.backend.resources.device.upload(x)?;
        let mut output = linear_forward_gemm(
            &self.backend.resources.device,
            &self.backend.resources.gemm,
            &input,
            &self.weight,
            rows,
            self.input_width,
            self.output_width,
            output_len,
        )?;
        for row in output.chunks_exact_mut(self.output_width) {
            for (value, offset) in row.iter_mut().zip(&self.bias) {
                *value += offset;
            }
        }
        if !output.iter().all(|value| value.is_finite()) {
            return Err(Error::Invalid("non-finite projection output"));
        }
        Ok(output.into_iter().map(f64::from).collect())
    }

    /// Compute one chunk's dX/db while accumulating dW into one resident
    /// FP32 buffer. The first GEMM initializes dW with beta=0; later chunks
    /// accumulate with beta=1. This intentionally rounds between chunks in
    /// FP32, unlike the ordinary path which downloads each FP32 chunk result
    /// and accumulates those values in host f64.
    pub(crate) fn linear_vjp_accumulate_weight(
        &self,
        input: &[f64],
        grad_output: &[f64],
        rows: usize,
        has_bias: bool,
    ) -> Result<CudaLinearHeadChunkGradients> {
        validate_session_vjp_capability(self.capability)?;
        let x = finite_f32(input)?;
        let dy = finite_f32(grad_output)?;
        let output_len = self.validate_input(&x, rows)?;
        if dy.len() != output_len {
            return Err(Error::Invalid("tape or output-gradient extent"));
        }
        if !dy.iter().all(|value| value.is_finite()) {
            return Err(Error::Invalid("output gradient must be finite"));
        }

        let state = self.weight_gradient_state.get();
        let beta = head_gradient_beta(state)?;
        // Once a CUDA operation could mutate the accumulator starts, an error
        // must not leave partial state that a caller could accidentally reuse.
        self.weight_gradient_state.set(HeadGradientState::Poisoned);
        match self.linear_vjp_accumulate_weight_f32(&x, &dy, rows, has_bias, beta) {
            Ok(gradients) => {
                self.weight_gradient_state
                    .set(HeadGradientState::Accumulating);
                Ok(gradients)
            }
            Err(error) => {
                if let Ok(mut accumulator) = self.weight_gradient.try_borrow_mut() {
                    accumulator.take();
                }
                Err(error)
            }
        }
    }

    fn linear_vjp_accumulate_weight_f32(
        &self,
        x: &[f32],
        dy: &[f32],
        rows: usize,
        has_bias: bool,
        beta: f32,
    ) -> Result<CudaLinearHeadChunkGradients> {
        self.backend.clear_linear_input_cache()?;
        let input_len = x.len();
        let mut weight_gradient = self
            .weight_gradient
            .try_borrow_mut()
            .map_err(|_| Error::Invalid("CUDA head-gradient buffer is already in use"))?;
        if weight_gradient.is_none() {
            *weight_gradient = Some(
                self.backend
                    .resources
                    .device
                    .allocate::<f32>(self.weight_len)?,
            );
        }
        let mut grad_input = self.backend.resources.device.allocate::<f32>(input_len)?;
        let dy_device = self.backend.resources.device.upload(dy)?;
        let input_device = self.backend.resources.device.upload(x)?;
        {
            let mut gemm = self
                .backend
                .resources
                .gemm
                .try_borrow_mut()
                .map_err(|_| Error::Invalid("CUDA backend GEMM handle is already in use"))?;
            gemm.multiply(
                (
                    &dy_device,
                    Matrix {
                        rows,
                        cols: self.output_width,
                        batch: 1,
                        transpose: false,
                    },
                ),
                (
                    &self.weight,
                    Matrix {
                        rows: self.output_width,
                        cols: self.input_width,
                        batch: 1,
                        transpose: false,
                    },
                ),
                (
                    &mut grad_input,
                    Matrix {
                        rows,
                        cols: self.input_width,
                        batch: 1,
                        transpose: false,
                    },
                ),
                1.0,
                0.0,
            )?;
            gemm.multiply(
                (
                    &dy_device,
                    Matrix {
                        rows,
                        cols: self.output_width,
                        batch: 1,
                        transpose: true,
                    },
                ),
                (
                    &input_device,
                    Matrix {
                        rows,
                        cols: self.input_width,
                        batch: 1,
                        transpose: false,
                    },
                ),
                (
                    weight_gradient
                        .as_mut()
                        .expect("the head-gradient buffer was allocated"),
                    Matrix {
                        rows: self.output_width,
                        cols: self.input_width,
                        batch: 1,
                        transpose: false,
                    },
                ),
                1.0,
                beta,
            )?;
        }

        let mut input_values = vec![0.0f32; input_len];
        grad_input.download(&mut input_values)?;
        let bias = has_bias.then(|| {
            let mut values = vec![0.0f32; self.output_width];
            for row in dy.chunks_exact(self.output_width) {
                for (sum, value) in values.iter_mut().zip(row) {
                    *sum += value;
                }
            }
            values
        });
        if !input_values.iter().all(|value| value.is_finite())
            || bias
                .as_ref()
                .is_some_and(|values| !values.iter().all(|value| value.is_finite()))
        {
            return Err(Error::Invalid("non-finite projection gradient"));
        }
        Ok(CudaLinearHeadChunkGradients {
            input: input_values,
            bias,
        })
    }

    /// Download and release the parameter-sized accumulated dW once, after
    /// the last language-model head chunk. Errors also release the buffer.
    pub(crate) fn finish_weight_gradient(&self) -> Result<Vec<f32>> {
        validate_session_vjp_capability(self.capability)?;
        validate_head_gradient_finish(self.weight_gradient_state.get())?;
        let mut weight_gradient = self
            .weight_gradient
            .try_borrow_mut()
            .map_err(|_| Error::Invalid("CUDA head-gradient buffer is already in use"))?;
        let Some(buffer) = weight_gradient.take() else {
            self.weight_gradient_state.set(HeadGradientState::Poisoned);
            return Err(Error::Invalid(
                "linear-head session gradient accumulator is missing",
            ));
        };
        self.weight_gradient_state.set(HeadGradientState::Poisoned);
        drop(weight_gradient);
        let mut values = vec![0.0f32; self.weight_len];
        buffer.download(&mut values)?;
        if !values.iter().all(|value| value.is_finite()) {
            return Err(Error::Invalid("non-finite projection gradient"));
        }
        self.weight_gradient_state.set(HeadGradientState::Empty);
        Ok(values)
    }

    fn validate_input(&self, input: &[f32], rows: usize) -> Result<usize> {
        if rows == 0 {
            return Err(Error::Invalid("rows must be positive"));
        }
        if rows > self.rows_limit {
            return Err(Error::Invalid("linear-head session row limit"));
        }
        let input_len = rows.checked_mul(self.input_width).ok_or(Error::Overflow)?;
        let output_len = rows.checked_mul(self.output_width).ok_or(Error::Overflow)?;
        if input.len() != input_len {
            return Err(Error::Invalid("input extent"));
        }
        if !input.iter().all(|value| value.is_finite()) {
            return Err(Error::Invalid("input must be finite"));
        }
        Ok(output_len)
    }
}

fn linear_forward_gemm(
    device: &Device,
    gemm: &RefCell<Gemm>,
    input: &DeviceBuffer<f32>,
    weight: &DeviceBuffer<f32>,
    rows: usize,
    input_width: usize,
    output_width: usize,
    output_len: usize,
) -> Result<Vec<f32>> {
    let mut output = device.allocate::<f32>(output_len)?;
    gemm.try_borrow_mut()
        .map_err(|_| Error::Invalid("CUDA backend GEMM handle is already in use"))?
        .multiply(
            (
                input,
                Matrix {
                    rows,
                    cols: input_width,
                    batch: 1,
                    transpose: false,
                },
            ),
            (
                weight,
                Matrix {
                    rows: output_width,
                    cols: input_width,
                    batch: 1,
                    transpose: true,
                },
            ),
            (
                &mut output,
                Matrix {
                    rows,
                    cols: output_width,
                    batch: 1,
                    transpose: false,
                },
            ),
            1.0,
            0.0,
        )?;
    let mut values = vec![0.0; output_len];
    output.download(&mut values)?;
    Ok(values)
}

fn linear_vjp_gemm(
    device: &Device,
    gemm: &RefCell<Gemm>,
    grad_output: &DeviceBuffer<f32>,
    input: &DeviceBuffer<f32>,
    weight: &DeviceBuffer<f32>,
    rows: usize,
    input_width: usize,
    output_width: usize,
    input_len: usize,
    weight_len: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let mut grad_input = device.allocate::<f32>(input_len)?;
    let mut grad_weight = device.allocate::<f32>(weight_len)?;
    {
        let mut gemm = gemm
            .try_borrow_mut()
            .map_err(|_| Error::Invalid("CUDA backend GEMM handle is already in use"))?;
        gemm.multiply(
            (
                grad_output,
                Matrix {
                    rows,
                    cols: output_width,
                    batch: 1,
                    transpose: false,
                },
            ),
            (
                weight,
                Matrix {
                    rows: output_width,
                    cols: input_width,
                    batch: 1,
                    transpose: false,
                },
            ),
            (
                &mut grad_input,
                Matrix {
                    rows,
                    cols: input_width,
                    batch: 1,
                    transpose: false,
                },
            ),
            1.0,
            0.0,
        )?;
        gemm.multiply(
            (
                grad_output,
                Matrix {
                    rows,
                    cols: output_width,
                    batch: 1,
                    transpose: true,
                },
            ),
            (
                input,
                Matrix {
                    rows,
                    cols: input_width,
                    batch: 1,
                    transpose: false,
                },
            ),
            (
                &mut grad_weight,
                Matrix {
                    rows: output_width,
                    cols: input_width,
                    batch: 1,
                    transpose: false,
                },
            ),
            1.0,
            0.0,
        )?;
    }
    let mut input_values = vec![0.0; input_len];
    let mut weight_values = vec![0.0; weight_len];
    grad_input.download(&mut input_values)?;
    grad_weight.download(&mut weight_values)?;
    Ok((input_values, weight_values))
}

fn sum_bytes(values: &[usize]) -> Result<usize> {
    values.iter().try_fold(0usize, |sum, value| {
        sum.checked_add(*value).ok_or(Error::Overflow)
    })
}

fn matmul_extents(batch: usize, m: usize, k: usize, n: usize) -> Result<[usize; 3]> {
    if batch == 0 || m == 0 || k == 0 || n == 0 {
        return Err(Error::Invalid("empty batched matmul dimension"));
    }
    let extent = |rows: usize, cols: usize| {
        batch
            .checked_mul(rows)
            .and_then(|value| value.checked_mul(cols))
            .ok_or(Error::Overflow)
    };
    Ok([extent(m, k)?, extent(k, n)?, extent(m, n)?])
}

fn position_attention_workspace_bytes(
    batch: usize,
    target_rows: usize,
    tokens: usize,
    slots: usize,
    width: usize,
) -> Result<(usize, usize)> {
    let matrix_rows = target_rows.checked_mul(slots).ok_or(Error::Overflow)?;
    let (rhs, forward_temp, backward_temp) =
        position_rhs_session_workspace_bytes(batch, matrix_rows, tokens, width)?;
    Ok((
        sum_bytes(&[rhs, forward_temp])?,
        sum_bytes(&[rhs, backward_temp])?,
    ))
}

fn position_rhs_session_workspace_bytes(
    batch: usize,
    rows: usize,
    k: usize,
    n: usize,
) -> Result<(usize, usize, usize)> {
    let [weight_len, rhs_len, output_len] = matmul_extents(batch, rows, k, n)?;
    let weights = buffer_bytes::<f32>(weight_len)?;
    let rhs = buffer_bytes::<f32>(rhs_len)?;
    let output = buffer_bytes::<f32>(output_len)?;
    let forward_temp = sum_bytes(&[weights, output])?;
    // The resident RHS is counted once in the session total. VJP temporaries
    // are A, delta, dA, and dRHS; the last buffer is returned to the host as
    // this chunk's content-gradient partial.
    let backward_temp = sum_bytes(&[weights, output, weights, rhs])?;
    Ok((rhs, forward_temp, backward_temp))
}

fn position_attention_chunk_rows_for_headroom(
    batch: usize,
    tokens: usize,
    slots: usize,
    width: usize,
    available_device_bytes: usize,
    max_host_weight_bytes: usize,
) -> Result<usize> {
    if batch == 0 || tokens == 0 || slots == 0 || width == 0 {
        return Err(Error::Invalid("position-attention chunk dimensions"));
    }
    let weights_per_target = batch
        .checked_mul(slots)
        .and_then(|value| value.checked_mul(tokens))
        .ok_or(Error::Overflow)?;
    let host_bytes_per_target = buffer_bytes::<f64>(weights_per_target)?;
    let host_target_limit = if host_bytes_per_target == 0 {
        tokens
    } else {
        (max_host_weight_bytes / host_bytes_per_target)
            .max(1)
            .min(tokens)
    };

    let mut low = 1usize;
    let mut high = host_target_limit;
    let mut best = 1usize;
    while low <= high {
        let middle = low + (high - low) / 2;
        let (_, backward_bytes) =
            position_attention_workspace_bytes(batch, middle, tokens, slots, width)?;
        if backward_bytes <= available_device_bytes {
            best = middle;
            low = middle.saturating_add(1);
        } else {
            if middle == 0 {
                break;
            }
            high = middle - 1;
        }
    }
    Ok(best.min(tokens))
}

#[cfg(test)]
mod position_attention_workspace_tests {
    use super::{
        ResidentPositionRhs, explicit_headroom_after_reclaimable_cache,
        position_attention_chunk_rows_for_headroom, position_attention_workspace_bytes,
        position_rhs_session_workspace_bytes,
    };
    use std::cell::Cell;
    use std::rc::Rc;

    #[test]
    fn vjp_workspace_counts_all_five_fp32_buffers() {
        let (forward, backward) = position_attention_workspace_bytes(2, 2, 4, 3, 5).unwrap();
        assert_eq!(forward, 192 + 160 + 240);
        assert_eq!(backward, 192 + 160 + 240 + 192 + 160);

        let (rhs, forward_temp, backward_temp) =
            position_rhs_session_workspace_bytes(2, 6, 4, 5).unwrap();
        assert_eq!(rhs, 160);
        assert_eq!(rhs + forward_temp, forward);
        assert_eq!(rhs + backward_temp, backward);
    }

    #[test]
    fn chunk_rows_are_limited_by_host_weight_target_and_cuda_headroom() {
        let rows = position_attention_chunk_rows_for_headroom(1, 8, 1, 1, 268, 256).unwrap();
        // Per target the device VJP workspace is 68 bytes plus the shared
        // 64-byte content operand, so 268 bytes permit three rows.
        assert_eq!(rows, 3);
    }

    #[test]
    fn one_target_larger_than_host_target_still_uses_a_single_row() {
        let rows =
            position_attention_chunk_rows_for_headroom(1_100, 1_000, 1, 1, usize::MAX, 8 << 20)
                .unwrap();
        assert_eq!(rows, 1);
    }

    #[test]
    fn no_fit_and_overflow_are_handled_without_oversizing_a_chunk() {
        assert_eq!(
            position_attention_chunk_rows_for_headroom(1, 8, 1, 1, 0, 256).unwrap(),
            1
        );
        assert!(
            position_attention_chunk_rows_for_headroom(usize::MAX, 2, 2, 1, usize::MAX, 8 << 20,)
                .is_err()
        );
    }

    #[test]
    fn reclaimable_cache_does_not_change_deterministic_budget_headroom() {
        assert_eq!(
            explicit_headroom_after_reclaimable_cache(1_024, 600, 100),
            explicit_headroom_after_reclaimable_cache(1_024, 700, 200),
        );
        assert_eq!(
            explicit_headroom_after_reclaimable_cache(1_024, 700, 200),
            524,
        );
    }

    struct MockDeviceBuffer {
        resident_bytes: Rc<Cell<usize>>,
        bytes: usize,
    }

    impl MockDeviceBuffer {
        fn new(resident_bytes: Rc<Cell<usize>>, bytes: usize) -> Self {
            resident_bytes.set(resident_bytes.get() + bytes);
            Self {
                resident_bytes,
                bytes,
            }
        }
    }

    impl Drop for MockDeviceBuffer {
        fn drop(&mut self) {
            self.resident_bytes
                .set(self.resident_bytes.get().saturating_sub(self.bytes));
        }
    }

    #[test]
    fn resident_rhs_owner_releases_its_buffer_at_operation_scope_end() {
        let resident_bytes = Rc::new(Cell::new(0));
        {
            let rhs = ResidentPositionRhs::new(
                MockDeviceBuffer::new(resident_bytes.clone(), 128),
                2,
                4,
                8,
            );
            assert_eq!(rhs.batch, 2);
            assert_eq!(rhs.rows, 4);
            assert_eq!(rhs.columns, 8);
            assert_eq!(resident_bytes.get(), 128);
        }
        assert_eq!(resident_bytes.get(), 0);
    }
}

fn validate_linear_operands(
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    rows: usize,
    input_width: usize,
    output_width: usize,
) -> Result<(usize, usize, usize)> {
    if input_width == 0 || output_width == 0 {
        return Err(Error::Invalid("weight dimensions must be positive"));
    }
    let weight_len = output_width
        .checked_mul(input_width)
        .ok_or(Error::Overflow)?;
    if weight.len() != weight_len {
        return Err(Error::Invalid("weight extent"));
    }
    if !weight.iter().all(|value| value.is_finite()) {
        return Err(Error::Invalid("weight must be finite"));
    }
    if let Some(values) = bias {
        if values.len() != output_width {
            return Err(Error::Invalid("bias extent"));
        }
        if !values.iter().all(|value| value.is_finite()) {
            return Err(Error::Invalid("bias must be finite"));
        }
    }
    if rows == 0 {
        return Err(Error::Invalid("rows must be positive"));
    }
    let input_len = rows.checked_mul(input_width).ok_or(Error::Overflow)?;
    let output_len = rows.checked_mul(output_width).ok_or(Error::Overflow)?;
    if input.len() != input_len {
        return Err(Error::Invalid("input extent"));
    }
    if !input.iter().all(|value| value.is_finite()) {
        return Err(Error::Invalid("input must be finite"));
    }
    Ok((input_len, output_len, weight_len))
}

fn finite_f32(values: &[f64]) -> Result<Vec<f32>> {
    values
        .iter()
        .map(|&value| {
            let converted = value as f32;
            if !value.is_finite() || !converted.is_finite() {
                Err(Error::Invalid("value cannot be represented as finite FP32"))
            } else {
                Ok(converted)
            }
        })
        .collect()
}

fn validate_finite_f32(values: &[f64]) -> Result<()> {
    for &value in values {
        let converted = value as f32;
        if !value.is_finite() || !converted.is_finite() {
            return Err(Error::Invalid("value cannot be represented as finite FP32"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod conversion_tests {
    use super::finite_f32;

    #[test]
    fn float_cast_rejects_nonfinite_and_fp32_overflow() {
        assert_eq!(finite_f32(&[1.5, -2.0]).unwrap(), vec![1.5, -2.0]);
        for value in [f64::NAN, f64::INFINITY, f64::MAX] {
            assert!(finite_f32(&[value]).is_err());
        }
    }
}

#[cfg(test)]
mod weight_cache_tests {
    use super::{
        CudaLinearHeadSessionCapability, CudaWeightCacheConfig, CudaWeightCacheStats,
        HeadGradientState, LinearWeightCache, cache_evictions_to_fit, exact_linear_input_match,
        exact_linear_weight_match, explicit_headroom_fits, head_gradient_beta,
        linear_head_session_fits, linear_head_session_workspace_bytes,
        linear_input_cache_can_retain, linear_vjp_workspace_bytes, linear_workspace_bytes,
        sum_bytes, validate_head_gradient_finish, validate_session_capability,
        validate_session_vjp_capability,
    };

    #[test]
    fn cache_keys_check_shape_and_exact_fp32_bits() {
        let weights = [1.0f32, -0.0, 3.25, -4.5];
        assert!(exact_linear_weight_match(
            [2, 2],
            &weights,
            [2, 2],
            &weights
        ));
        assert!(!exact_linear_weight_match(
            [1, 4],
            &weights,
            [2, 2],
            &weights
        ));
        assert!(!exact_linear_weight_match(
            [2, 2],
            &[1.0, 0.0, 3.25, -4.5],
            [2, 2],
            &weights
        ));
        assert!(!exact_linear_weight_match(
            [2, 2],
            &weights[..3],
            [2, 2],
            &weights
        ));
    }

    #[test]
    fn input_cache_key_checks_shape_length_and_exact_fp32_bits() {
        let input = [1.0f32, -0.0, 3.25, -4.5];
        assert!(exact_linear_input_match([2, 2], &input, [2, 2], &input));
        assert!(!exact_linear_input_match([1, 4], &input, [2, 2], &input));
        assert!(!exact_linear_input_match(
            [2, 2],
            &[1.0, 0.0, 3.25, -4.5],
            [2, 2],
            &input
        ));
        assert!(!exact_linear_input_match(
            [2, 2],
            &input[..3],
            [2, 2],
            &input
        ));
    }

    #[test]
    fn input_cache_respects_both_host_and_device_limits() {
        assert!(linear_input_cache_can_retain(32, 64, 64));
        assert!(!linear_input_cache_can_retain(0, 64, 64));
        assert!(!linear_input_cache_can_retain(65, 64, 128));
        assert!(!linear_input_cache_can_retain(65, 128, 64));
        assert!(!linear_input_cache_can_retain(1, 0, 64));
        assert!(!linear_input_cache_can_retain(1, 64, 0));
    }

    #[test]
    fn resident_input_is_removed_from_the_next_linear_workspace_budget() {
        let (regular_additional, regular_miss) = linear_workspace_bytes(16, 64, 8, false).unwrap();
        let (resident_additional, resident_miss) = linear_workspace_bytes(16, 64, 8, true).unwrap();
        assert_eq!((regular_additional, regular_miss), (24, 88));
        assert_eq!((resident_additional, resident_miss), (8, 72));
        // The resident activation is already present in explicit CUDA bytes,
        // so reserving only the remaining workspace has the same peak as the
        // uncached upload path.
        assert_eq!(16 + resident_additional, regular_additional);
        assert_eq!(16 + resident_miss, regular_miss);
    }

    #[test]
    fn resident_input_is_removed_from_linear_vjp_workspace_budget() {
        let (regular_additional, regular_miss) =
            linear_vjp_workspace_bytes(16, 64, 8, false).unwrap();
        let (resident_additional, resident_miss) =
            linear_vjp_workspace_bytes(16, 64, 8, true).unwrap();
        assert_eq!((regular_additional, regular_miss), (104, 168));
        assert_eq!((resident_additional, resident_miss), (88, 152));
        // A resident x remains part of current device usage, so the total peak
        // matches the uncached path without counting its allocation twice.
        assert_eq!(16 + resident_additional, regular_additional);
        assert_eq!(16 + resident_miss, regular_miss);
    }

    #[test]
    fn head_session_capabilities_reserve_their_complete_workspace_peaks() {
        // Forward retains x and logits. VJP keeps dW resident across chunks,
        // with dY, x and dX as chunk-local scratch.
        let (weight, forward_workspace) = linear_head_session_workspace_bytes(
            2,
            3,
            4,
            CudaLinearHeadSessionCapability::ForwardOnly,
        )
        .unwrap();
        let (vjp_weight, vjp_workspace) = linear_head_session_workspace_bytes(
            2,
            3,
            4,
            CudaLinearHeadSessionCapability::ForwardAndVjp,
        )
        .unwrap();
        assert_eq!(weight, 3 * 4 * std::mem::size_of::<f32>());
        assert_eq!(vjp_weight, weight);
        assert_eq!(forward_workspace, 56);
        assert_eq!(vjp_workspace, 128);

        // This explicit/physical headroom admits only the forward workspace.
        assert!(linear_head_session_fits(
            100,
            204,
            104,
            weight,
            forward_workspace
        ));
        assert!(!linear_head_session_fits(
            100,
            204,
            104,
            weight,
            vjp_workspace
        ));
        assert!(linear_head_session_fits(
            100,
            300,
            176,
            weight,
            vjp_workspace
        ));
        assert!(!linear_head_session_fits(
            100,
            300,
            175,
            weight,
            vjp_workspace
        ));
        let weight_bytes = 3 * 4 * std::mem::size_of::<f32>();
        let forward_scratch = (2 * 3 + 2 * 4) * std::mem::size_of::<f32>();
        let vjp_scratch = (2 * 4 + 2 * 3 + 2 * 3) * std::mem::size_of::<f32>();
        assert_eq!(weight, weight_bytes);
        assert_eq!(
            vjp_workspace,
            weight_bytes + forward_scratch.max(vjp_scratch)
        );
    }

    #[test]
    fn head_session_capability_rejects_vjp_or_capability_changes() {
        use super::Error;

        assert!(
            validate_session_capability(
                CudaLinearHeadSessionCapability::ForwardOnly,
                Some(CudaLinearHeadSessionCapability::ForwardOnly),
            )
            .is_ok()
        );
        assert!(matches!(
            validate_session_capability(
                CudaLinearHeadSessionCapability::ForwardOnly,
                Some(CudaLinearHeadSessionCapability::ForwardAndVjp),
            ),
            Err(Error::Invalid("linear-head session capability changed"))
        ));
        assert!(matches!(
            validate_session_capability(CudaLinearHeadSessionCapability::ForwardAndVjp, None,),
            Err(Error::Invalid("linear-head session capability changed"))
        ));
        assert!(matches!(
            validate_session_vjp_capability(CudaLinearHeadSessionCapability::ForwardOnly),
            Err(Error::Invalid(
                "forward-only linear-head session does not support VJP"
            ))
        ));
        assert!(
            validate_session_vjp_capability(CudaLinearHeadSessionCapability::ForwardAndVjp).is_ok()
        );
    }

    #[test]
    fn head_gradient_accumulator_contract_rejects_partial_or_reused_state() {
        use super::Error;

        assert_eq!(head_gradient_beta(HeadGradientState::Empty).unwrap(), 0.0);
        assert_eq!(
            head_gradient_beta(HeadGradientState::Accumulating).unwrap(),
            1.0
        );
        assert!(validate_head_gradient_finish(HeadGradientState::Accumulating).is_ok());
        assert!(matches!(
            validate_head_gradient_finish(HeadGradientState::Empty),
            Err(Error::Invalid("linear-head session has no accumulated VJP"))
        ));
        assert!(matches!(
            head_gradient_beta(HeadGradientState::Poisoned),
            Err(Error::Invalid(
                "linear-head session gradient accumulator is poisoned"
            ))
        ));
        assert!(matches!(
            validate_head_gradient_finish(HeadGradientState::Poisoned),
            Err(Error::Invalid(
                "linear-head session gradient accumulator is poisoned"
            ))
        ));
    }

    #[test]
    fn cache_configuration_bounds_device_and_host_snapshots() {
        let default = CudaWeightCacheConfig::for_device_budget(1 << 30);
        assert_eq!(default.max_device_bytes, 64 << 20);
        assert_eq!(default.max_host_bytes, 8 << 20);

        let custom = LinearWeightCache::new(
            CudaWeightCacheConfig {
                max_device_bytes: usize::MAX,
                max_host_bytes: usize::MAX,
            },
            64 << 20,
        );
        assert_eq!(custom.config().max_device_bytes, 8 << 20);
        assert_eq!(custom.config().max_host_bytes, 1 << 20);
        assert_eq!(custom.stats(), CudaWeightCacheStats::default());

        let small = LinearWeightCache::new(default, 640);
        assert_eq!(small.config().max_device_bytes, 80);
        assert_eq!(small.config().max_host_bytes, 10);
    }

    #[test]
    fn lru_eviction_keeps_the_hit_weight_and_fits_each_workspace_buffer() {
        // Three cached entries, with the 16-byte hit at MRU. The explicit
        // budget has room for that weight plus a 20-byte linear workspace only
        // after both older entries are released.
        let entries = [4, 8, 16];
        let evict = cache_evictions_to_fit(&entries, 0, 20, 40, 8, 20, true);
        assert_eq!(evict, 2);
        let retained = sum_bytes(&entries[evict..]).unwrap();
        let mut allocated = 0;
        for bytes in [4, 8, 8] {
            allocated += bytes;
            assert!(explicit_headroom_fits(retained, allocated, 40));
        }

        // On a cache miss, the whole five-buffer VJP workspace is reserved.
        // The cache is fully evicted before those allocations begin.
        let vjp_buffers = [4, 8, 8, 4, 8];
        let vjp_workspace = sum_bytes(&vjp_buffers).unwrap();
        let evict = cache_evictions_to_fit(&entries, 0, vjp_workspace, 40, 0, vjp_workspace, false);
        assert_eq!(evict, entries.len());
        let mut allocated = 0;
        for bytes in vjp_buffers {
            allocated += bytes;
            assert!(explicit_headroom_fits(0, allocated, 40));
        }
    }

    #[test]
    fn forward_matmul_and_vjp_allocation_steps_respect_exact_budget() {
        let operations: [(&str, &[usize]); 4] = [
            ("linear forward", &[4, 16, 8]),
            ("batched matmul", &[4, 8, 12]),
            ("linear vjp", &[8, 4, 16, 4, 16]),
            ("batched matmul vjp", &[4, 8, 12, 4, 8]),
        ];
        for (name, buffers) in operations {
            let budget = sum_bytes(buffers).unwrap();
            let mut allocated = 0;
            for bytes in buffers {
                allocated += bytes;
                assert!(
                    explicit_headroom_fits(0, allocated, budget),
                    "{name} exceeded its exact workspace budget at {allocated}/{budget} bytes"
                );
            }
            assert!(!explicit_headroom_fits(0, budget, budget - 1), "{name}");
        }
    }

    #[cfg(all(feature = "cuda", unix))]
    #[test]
    #[ignore = "requires CUDA-capable 64-bit Linux with libcuda and cuBLAS"]
    fn oversized_chunked_head_session_matches_per_chunk_cuda_ops() {
        use super::CudaBackend;

        let cuda = CudaBackend::open(0, 512 << 20).unwrap();
        let (vocab, width) = (4096, 513);
        let weight = (0..vocab * width)
            .map(|i| (i % 97) as f64 / 4096.0 - 0.01)
            .collect::<Vec<_>>();
        let bias = (0..vocab)
            .map(|i| (i % 31) as f64 / 2048.0)
            .collect::<Vec<_>>();
        let first_input = (0..2 * width)
            .map(|i| (i % 23) as f64 / 32.0 - 0.25)
            .collect::<Vec<_>>();
        let second_input = (0..2 * width)
            .map(|i| (i % 19) as f64 / 16.0 - 0.5)
            .collect::<Vec<_>>();

        let (first, session) = cuda
            .linear_head_forward(
                &first_input,
                &weight,
                &bias,
                2,
                2,
                width,
                vocab,
                Some(CudaLinearHeadSessionCapability::ForwardAndVjp),
            )
            .unwrap();
        let session = session.expect("the oversized two-chunk head should pin its weight");
        assert_eq!(
            first,
            cuda.linear(&first_input, &weight, Some(&bias), 2, width, vocab)
                .unwrap()
        );

        let second = session.linear_forward(&second_input, 2).unwrap();
        assert_eq!(
            second,
            cuda.linear(&second_input, &weight, Some(&bias), 2, width, vocab)
                .unwrap()
        );

        let first_delta = vec![0.0005f64; 2 * vocab];
        let second_delta = vec![0.00025f64; 2 * vocab];
        let first_reference = cuda
            .linear_vjp(&first_input, &weight, &first_delta, 2, width, vocab, true)
            .unwrap();
        let second_reference = cuda
            .linear_vjp(&second_input, &weight, &second_delta, 2, width, vocab, true)
            .unwrap();
        cuda.clear_linear_input_cache().unwrap();
        let explicit_before = cuda.resources.device.explicit_bytes();
        let d_weight_bytes = weight.len() * std::mem::size_of::<f32>();
        let first_chunk = session
            .linear_vjp_accumulate_weight(&first_input, &first_delta, 2, true)
            .unwrap();
        assert_eq!(first_chunk.input, first_reference.input);
        assert_eq!(first_chunk.bias, first_reference.bias);
        assert_eq!(
            cuda.resources.device.explicit_bytes(),
            explicit_before + d_weight_bytes
        );
        let second_chunk = session
            .linear_vjp_accumulate_weight(&second_input, &second_delta, 2, true)
            .unwrap();
        assert_eq!(second_chunk.input, second_reference.input);
        assert_eq!(second_chunk.bias, second_reference.bias);
        assert_eq!(
            cuda.resources.device.explicit_bytes(),
            explicit_before + d_weight_bytes,
            "later chunks reuse the one resident dW allocation"
        );
        let accumulated = session.finish_weight_gradient().unwrap();
        assert_eq!(cuda.resources.device.explicit_bytes(), explicit_before);
        for (index, actual) in accumulated.iter().enumerate() {
            let expected = f64::from(first_reference.weight[index])
                + f64::from(second_reference.weight[index]);
            assert!(
                (f64::from(*actual) - expected).abs() <= 5e-5 * (1.0 + expected.abs()),
                "accumulated dW[{index}]: {actual} vs {expected}"
            );
        }

        // A tiny later contribution is rounded away by FP32 accumulation,
        // whereas the legacy host f64 sum retains it. This demonstrates the
        // numerical tradeoff while staying inside the declared tolerance.
        let mut sparse_input = vec![0.0f64; width];
        sparse_input[0] = 1.0;
        let mut large_delta = vec![0.0f64; vocab];
        large_delta[0] = 0.5;
        let mut tiny_delta = vec![0.0f64; vocab];
        tiny_delta[0] = 1e-8;
        let large_reference = cuda
            .linear_vjp(&sparse_input, &weight, &large_delta, 1, width, vocab, false)
            .unwrap();
        let tiny_reference = cuda
            .linear_vjp(&sparse_input, &weight, &tiny_delta, 1, width, vocab, false)
            .unwrap();
        cuda.clear_linear_input_cache().unwrap();
        session
            .linear_vjp_accumulate_weight(&sparse_input, &large_delta, 1, false)
            .unwrap();
        session
            .linear_vjp_accumulate_weight(&sparse_input, &tiny_delta, 1, false)
            .unwrap();
        let rounded = session.finish_weight_gradient().unwrap()[0];
        let f64_sum = f64::from(large_reference.weight[0]) + f64::from(tiny_reference.weight[0]);
        assert_ne!(f64::from(rounded).to_bits(), f64_sum.to_bits());
        assert!((f64::from(rounded) - f64_sum).abs() <= 2e-8);

        // If a finite FP32 input pair produces a non-finite dW accumulator,
        // finalization must release it and poison the session against reuse.
        let before_failure = cuda.resources.device.explicit_bytes();
        let mut huge_input = vec![0.0f64; width];
        huge_input[0] = 3e38;
        let mut huge_delta = vec![0.0f64; vocab];
        huge_delta[0] = 3e38;
        assert!(
            session
                .linear_vjp_accumulate_weight(&huge_input, &huge_delta, 1, false)
                .is_ok()
        );
        assert_eq!(
            cuda.resources.device.explicit_bytes(),
            before_failure + d_weight_bytes
        );
        assert!(session.finish_weight_gradient().is_err());
        assert_eq!(cuda.resources.device.explicit_bytes(), before_failure);
        assert!(
            session
                .linear_vjp_accumulate_weight(&sparse_input, &large_delta, 1, false)
                .is_err()
        );
        assert_eq!(cuda.resources.device.explicit_bytes(), before_failure);
    }

    #[cfg(all(feature = "cuda", unix))]
    #[test]
    #[ignore = "requires CUDA-capable 64-bit Linux with libcuda and cuBLAS"]
    fn forward_only_head_session_fits_tighter_budget_and_matches_cuda() {
        use super::{CudaBackend, Error};

        let (vocab, width, rows) = (4096, 513, 2);
        let (weight_bytes, forward_workspace) = linear_head_session_workspace_bytes(
            rows,
            width,
            vocab,
            CudaLinearHeadSessionCapability::ForwardOnly,
        )
        .unwrap();
        let (_, vjp_workspace) = linear_head_session_workspace_bytes(
            rows,
            width,
            vocab,
            CudaLinearHeadSessionCapability::ForwardAndVjp,
        )
        .unwrap();
        let forward_budget = weight_bytes.checked_add(forward_workspace).unwrap();
        assert!(forward_budget < weight_bytes.checked_add(vjp_workspace).unwrap());

        let tight = CudaBackend::open(0, forward_budget).unwrap();
        let reference = CudaBackend::open(0, 512 << 20).unwrap();
        let weight = (0..vocab * width)
            .map(|i| (i % 97) as f64 / 4096.0 - 0.01)
            .collect::<Vec<_>>();
        let bias = (0..vocab)
            .map(|i| (i % 31) as f64 / 2048.0)
            .collect::<Vec<_>>();
        let first_input = (0..rows * width)
            .map(|i| (i % 23) as f64 / 32.0 - 0.25)
            .collect::<Vec<_>>();
        let second_input = (0..rows * width)
            .map(|i| (i % 19) as f64 / 16.0 - 0.5)
            .collect::<Vec<_>>();

        let expected_first = reference
            .linear(&first_input, &weight, Some(&bias), rows, width, vocab)
            .unwrap();
        let (first, session) = tight
            .linear_head_forward(
                &first_input,
                &weight,
                &bias,
                rows,
                rows,
                width,
                vocab,
                Some(CudaLinearHeadSessionCapability::ForwardOnly),
            )
            .unwrap();
        assert_eq!(first, expected_first);
        let session = session.expect("the forward-only workspace fits the tight budget");

        let expected_second = reference
            .linear(&second_input, &weight, Some(&bias), rows, width, vocab)
            .unwrap();
        assert_eq!(
            session.linear_forward(&second_input, rows).unwrap(),
            expected_second
        );

        let delta = vec![0.0005f64; rows * vocab];
        assert!(matches!(
            session.linear_vjp_accumulate_weight(&first_input, &delta, rows, true),
            Err(Error::Invalid(
                "forward-only linear-head session does not support VJP"
            ))
        ));
    }

    #[cfg(all(feature = "cuda", unix))]
    #[test]
    #[ignore = "requires CUDA-capable 64-bit Linux with libcuda and cuBLAS"]
    fn repeated_linear_vjp_input_reuses_exact_buffer_and_matches_uncached() {
        use super::{CudaBackend, CudaWeightCacheConfig};

        let cached = CudaBackend::open_with_cache_config(
            0,
            512 << 20,
            CudaWeightCacheConfig {
                max_device_bytes: 1 << 20,
                max_host_bytes: 1 << 20,
            },
        )
        .unwrap();
        let uncached = CudaBackend::open_with_cache_config(
            0,
            512 << 20,
            CudaWeightCacheConfig {
                max_device_bytes: 0,
                max_host_bytes: 0,
            },
        )
        .unwrap();
        let input = [0.25, -0.5, 1.0, 1.5, 0.125, -0.75];
        let weight_a = [
            0.5, -0.25, 0.75, -1.0, 0.125, 0.25, 0.75, 0.5, -0.5, 0.25, -0.75, 0.125,
        ];
        let weight_b = [
            -0.125, 0.5, 0.25, 0.375, -0.75, 0.125, 0.25, 0.5, -0.5, 0.75, 0.125, -0.25, 0.5, 0.25,
            0.375,
        ];
        let delta_a = [0.5, -0.25, 0.125, 0.75, -0.5, 0.25, 0.125, -0.375];
        let delta_b = [
            0.25, -0.75, 0.5, 0.125, -0.5, 0.375, 0.25, -0.125, 0.75, 0.5,
        ];

        let first = cached
            .linear_vjp(&input, &weight_a, &delta_a, 2, 3, 4, true)
            .unwrap();
        assert_eq!(
            first,
            uncached
                .linear_vjp(&input, &weight_a, &delta_a, 2, 3, 4, true)
                .unwrap()
        );
        let before = cached.linear_input_cache_stats();
        assert_eq!(before.misses, 1);
        assert_eq!(before.hits, 0);
        assert_eq!(
            before.cached_device_bytes,
            input.len() * std::mem::size_of::<f32>()
        );

        let second = cached
            .linear_vjp(&input, &weight_b, &delta_b, 2, 3, 5, true)
            .unwrap();
        assert_eq!(
            second,
            uncached
                .linear_vjp(&input, &weight_b, &delta_b, 2, 3, 5, true)
                .unwrap()
        );
        let after = cached.linear_input_cache_stats();
        assert_eq!(after.hits, 1);
        assert_eq!(after.misses, 1);
        assert_eq!(after.evictions, before.evictions);
        assert_eq!(after.cached_device_bytes, before.cached_device_bytes);
        assert_eq!(after.cached_host_bytes, before.cached_host_bytes);
    }

    #[cfg(all(feature = "cuda", unix))]
    #[test]
    #[ignore = "requires CUDA-capable 64-bit Linux with libcuda and cuBLAS"]
    fn non_linear_matmul_clears_cached_linear_input() {
        use super::{CudaBackend, CudaWeightCacheConfig};

        let cuda = CudaBackend::open_with_cache_config(
            0,
            512 << 20,
            CudaWeightCacheConfig {
                max_device_bytes: 1 << 20,
                max_host_bytes: 1 << 20,
            },
        )
        .unwrap();
        let input = [0.25, -0.5, 1.0, 1.5, 0.125, -0.75];
        let weight = [
            0.5, -0.25, 0.75, -1.0, 0.125, 0.25, 0.75, 0.5, -0.5, 0.25, -0.75, 0.125,
        ];
        cuda.linear(&input, &weight, None, 2, 3, 4).unwrap();

        let before = cuda.linear_input_cache_stats();
        assert_eq!(
            before.cached_device_bytes,
            input.len() * std::mem::size_of::<f32>()
        );

        let left = [0.5, -0.25, 0.75, -1.0, 0.125, 0.25];
        let right = [0.25, 0.5, -0.5, 0.75, 0.125, -0.25];
        cuda.matmul(&left, &right, 1, 2, 3, 2).unwrap();

        let after = cuda.linear_input_cache_stats();
        assert_eq!(after.cached_device_bytes, 0);
        assert_eq!(after.cached_host_bytes, 0);
        assert_eq!(after.evictions, before.evictions + 1);
    }
}

static NEXT_OPERATOR_ID: AtomicU64 = AtomicU64::new(1);

fn next_operator_id() -> Result<u64> {
    let mut current = NEXT_OPERATOR_ID.load(Ordering::Relaxed);
    loop {
        let next = current.checked_add(1).ok_or(Error::Overflow)?;
        match NEXT_OPERATOR_ID.compare_exchange_weak(
            current,
            next,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => return Ok(current),
            Err(observed) => current = observed,
        }
    }
}

/// Host-side input saved for the linear projection's backward pass.
#[derive(Clone, Debug)]
pub struct LinearTape {
    operator_id: u64,
    parameter_version: u64,
    rows: usize,
    input: Vec<f32>,
}

/// Gradients returned by [`StrictLinear::backward`].
#[derive(Clone, Debug, PartialEq)]
pub struct LinearGradients {
    /// Gradient with respect to input, row-major `[rows, input_width]`.
    pub input: Vec<f32>,
    /// Gradient with respect to weights, row-major `[output_width, input_width]`.
    pub weight: Vec<f32>,
    /// Optional gradient with respect to bias, `[output_width]`.
    pub bias: Option<Vec<f32>>,
}

/// FP32 `y = x W^T + b` using the strict CUDA/cuBLAS GEMM path.
///
/// Inputs and outputs use contiguous row-major storage. Weights are stored as
/// `[output_width, input_width]`, matching PyTorch's `nn.Linear` convention.
/// Bias addition and bias-gradient reduction are performed on the host after
/// the strict FP32 GEMM. All matrix products run on the selected CUDA device.
pub struct StrictLinear {
    _device: Device,
    stream: Stream,
    gemm: Gemm,
    weight: DeviceBuffer<f32>,
    bias: Option<Vec<f32>>,
    input_width: usize,
    output_width: usize,
    operator_id: u64,
    parameter_version: u64,
}

impl StrictLinear {
    /// Open an explicit CUDA device and create the operator on it.
    ///
    /// This method never falls back to CPU. An unavailable driver, missing
    /// ordinal, or cuBLAS load failure is returned as [`Error::Cuda`].
    pub fn open(
        ordinal: i32,
        budget_bytes: usize,
        input_width: usize,
        output_width: usize,
        weight: &[f32],
        bias: Option<&[f32]>,
    ) -> Result<Self> {
        let device = Device::open_with_budget(ordinal, budget_bytes)?;
        Self::new(device, input_width, output_width, weight, bias)
    }

    /// Create the operator from host weights. CUDA must be available; errors
    /// from `Device::open` or cuBLAS construction are returned unchanged.
    pub fn new(
        device: Device,
        input_width: usize,
        output_width: usize,
        weight: &[f32],
        bias: Option<&[f32]>,
    ) -> Result<Self> {
        if input_width == 0 || output_width == 0 {
            return Err(Error::Invalid("weight dimensions must be positive"));
        }
        let expected = output_width
            .checked_mul(input_width)
            .ok_or(Error::Overflow)?;
        if weight.len() != expected {
            return Err(Error::Invalid("weight extent"));
        }
        if !weight.iter().all(|value| value.is_finite()) {
            return Err(Error::Invalid("weight must be finite"));
        }
        if let Some(values) = bias {
            if values.len() != output_width {
                return Err(Error::Invalid("bias extent"));
            }
            if !values.iter().all(|value| value.is_finite()) {
                return Err(Error::Invalid("bias must be finite"));
            }
        }

        let stream = device.stream()?;
        let gemm = Gemm::new(&stream)?;
        let weight = device.upload(weight)?;
        let operator_id = next_operator_id()?;
        Ok(Self {
            _device: device,
            stream,
            gemm,
            weight,
            bias: bias.map(<[f32]>::to_vec),
            input_width,
            output_width,
            operator_id,
            parameter_version: 0,
        })
    }

    /// Replace weights and optional bias after an optimizer update.
    ///
    /// The new values are validated before upload. Updating parameters
    /// invalidates tapes created by earlier forwards, so a caller cannot
    /// accidentally compute gradients with a different weight snapshot.
    pub fn set_parameters(&mut self, weight: &[f32], bias: Option<&[f32]>) -> Result<()> {
        let expected = self
            .output_width
            .checked_mul(self.input_width)
            .ok_or(Error::Overflow)?;
        if weight.len() != expected {
            return Err(Error::Invalid("weight extent"));
        }
        if !weight.iter().all(|value| value.is_finite()) {
            return Err(Error::Invalid("weight must be finite"));
        }
        if let Some(values) = bias {
            if values.len() != self.output_width {
                return Err(Error::Invalid("bias extent"));
            }
            if !values.iter().all(|value| value.is_finite()) {
                return Err(Error::Invalid("bias must be finite"));
            }
        }
        let next_version = self
            .parameter_version
            .checked_add(1)
            .ok_or(Error::Overflow)?;
        self.weight.copy_from(weight)?;
        self.bias = bias.map(<[f32]>::to_vec);
        self.parameter_version = next_version;
        Ok(())
    }

    /// Apply the projection to row-major `[rows, input_width]` input.
    pub fn forward(&mut self, input: &[f32], rows: usize) -> Result<(Vec<f32>, LinearTape)> {
        if rows == 0 {
            return Err(Error::Invalid("rows must be positive"));
        }
        let input_len = rows.checked_mul(self.input_width).ok_or(Error::Overflow)?;
        let output_len = rows.checked_mul(self.output_width).ok_or(Error::Overflow)?;
        if input.len() != input_len {
            return Err(Error::Invalid("input extent"));
        }
        if !input.iter().all(|value| value.is_finite()) {
            return Err(Error::Invalid("input must be finite"));
        }

        let input_device = self._device.upload(input)?;
        let mut output_device = self._device.allocate::<f32>(output_len)?;
        self.gemm.multiply(
            (
                &input_device,
                Matrix {
                    rows,
                    cols: self.input_width,
                    batch: 1,
                    transpose: false,
                },
            ),
            (
                &self.weight,
                Matrix {
                    rows: self.output_width,
                    cols: self.input_width,
                    batch: 1,
                    transpose: true,
                },
            ),
            (
                &mut output_device,
                Matrix {
                    rows,
                    cols: self.output_width,
                    batch: 1,
                    transpose: false,
                },
            ),
            1.0,
            0.0,
        )?;

        let mut output = vec![0.0; output_len];
        output_device.download(&mut output)?;
        if let Some(bias) = &self.bias {
            for row in output.chunks_exact_mut(self.output_width) {
                for (value, offset) in row.iter_mut().zip(bias) {
                    *value += offset;
                }
            }
        }
        if !output.iter().all(|value| value.is_finite()) {
            return Err(Error::Invalid("non-finite projection output"));
        }
        Ok((
            output,
            LinearTape {
                operator_id: self.operator_id,
                parameter_version: self.parameter_version,
                rows,
                input: input.to_vec(),
            },
        ))
    }

    /// Compute the linear layer's analytic input/weight/bias gradients.
    ///
    /// `grad_output` is row-major `[tape.rows, output_width]`. Both matrix
    /// products use strict CUDA GEMM; the bias reduction is a deterministic
    /// host sum in row order.
    pub fn backward(&mut self, tape: &LinearTape, grad_output: &[f32]) -> Result<LinearGradients> {
        if tape.operator_id != self.operator_id {
            return Err(Error::Invalid("tape belongs to another operator"));
        }
        if tape.parameter_version != self.parameter_version {
            return Err(Error::Invalid("stale tape after parameter update"));
        }
        let output_len = tape
            .rows
            .checked_mul(self.output_width)
            .ok_or(Error::Overflow)?;
        let input_len = tape
            .rows
            .checked_mul(self.input_width)
            .ok_or(Error::Overflow)?;
        if tape.rows == 0 || tape.input.len() != input_len || grad_output.len() != output_len {
            return Err(Error::Invalid("tape or output-gradient extent"));
        }
        if !grad_output.iter().all(|value| value.is_finite()) {
            return Err(Error::Invalid("output gradient must be finite"));
        }

        let grad_output_device = self._device.upload(grad_output)?;
        let input_device = self._device.upload(&tape.input)?;
        let mut grad_input_device = self._device.allocate::<f32>(input_len)?;
        let mut grad_weight_device = self
            ._device
            .allocate::<f32>(self.output_width * self.input_width)?;

        self.gemm.multiply(
            (
                &grad_output_device,
                Matrix {
                    rows: tape.rows,
                    cols: self.output_width,
                    batch: 1,
                    transpose: false,
                },
            ),
            (
                &self.weight,
                Matrix {
                    rows: self.output_width,
                    cols: self.input_width,
                    batch: 1,
                    transpose: false,
                },
            ),
            (
                &mut grad_input_device,
                Matrix {
                    rows: tape.rows,
                    cols: self.input_width,
                    batch: 1,
                    transpose: false,
                },
            ),
            1.0,
            0.0,
        )?;

        self.gemm.multiply(
            (
                &grad_output_device,
                Matrix {
                    rows: tape.rows,
                    cols: self.output_width,
                    batch: 1,
                    transpose: true,
                },
            ),
            (
                &input_device,
                Matrix {
                    rows: tape.rows,
                    cols: self.input_width,
                    batch: 1,
                    transpose: false,
                },
            ),
            (
                &mut grad_weight_device,
                Matrix {
                    rows: self.output_width,
                    cols: self.input_width,
                    batch: 1,
                    transpose: false,
                },
            ),
            1.0,
            0.0,
        )?;

        let mut grad_input = vec![0.0; input_len];
        grad_input_device.download(&mut grad_input)?;
        let mut grad_weight = vec![0.0; self.output_width * self.input_width];
        grad_weight_device.download(&mut grad_weight)?;
        let grad_bias = self.bias.as_ref().map(|_| {
            let mut values = vec![0.0f32; self.output_width];
            for row in grad_output.chunks_exact(self.output_width) {
                for (sum, value) in values.iter_mut().zip(row) {
                    *sum += value;
                }
            }
            values
        });
        if !grad_input.iter().all(|value| value.is_finite())
            || !grad_weight.iter().all(|value| value.is_finite())
            || grad_bias
                .as_ref()
                .is_some_and(|values| !values.iter().all(|value| value.is_finite()))
        {
            return Err(Error::Invalid("non-finite projection gradient"));
        }
        Ok(LinearGradients {
            input: grad_input,
            weight: grad_weight,
            bias: grad_bias,
        })
    }

    /// Synchronize the submission stream and report CUDA errors.
    pub fn synchronize(&self) -> Result<()> {
        self.stream.synchronize()?;
        Ok(())
    }
}
