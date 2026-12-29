use std::cell::Cell;
use std::ffi::{CStr, c_void};
use std::marker::PhantomData;
use std::mem::size_of;
use std::ops::Range;
use std::ptr::{NonNull, null_mut};
use std::rc::Rc;

use crate::ffi::{Driver, Handle, Ptr};
use crate::{Error, Result, check};

#[path = "cra.rs"]
mod cra;
#[path = "gemm.rs"]
mod gemm;
#[path = "general_adamw.rs"]
mod general_adamw;
#[path = "general_pair_select.rs"]
mod general_pair_select;
#[path = "general_pair_select_f64.rs"]
mod general_pair_select_f64;
#[path = "norm.rs"]
mod norm;
#[path = "pair.rs"]
mod pair;
#[cfg(feature = "v02-parity-probe")]
pub use cra::v02_probe;
pub use cra::{
    CraRead, CraReadVjp, CraSlots, FixedHead, FixedHeadGradients, FixedHeadOps, FixedHeadShape,
    FixedHeadTape, FixedHeadVjp, FixedHeadWeights, FixedRoundTrace, PoolInput, PoolOutput,
    PoolShape, PoolVjp, ProjectedWriteInput, ProjectedWriteScratch, ProjectedWriteShape,
    ProjectedWriteWeights, ReadGradients, ReadInput, ReadOutput, ReadShape, WriteInput,
    WriteOutput, WriteVjp,
};
pub use gemm::{Gemm, Matrix};
pub use general_adamw::{
    DeviceAdamW, DeviceAdamWConfig, DeviceAdamWStats, DeviceGradientNorm, TrustedGeneralAdamwPtx,
};
pub use general_pair_select::{GlobalPairSelect, GlobalPairSelection};
pub use general_pair_select_f64::{
    GlobalPairSelectF64, GlobalPairSelectionF64, TrustedGeneralPairPartitionedPtx,
    TrustedGeneralPairPtx,
};
pub use norm::{RMS_NORM_EPSILON, RmsNorm, RmsNormBackward, RmsNormShape};
pub use pair::{PairKernel, PairOutput, PairShape};

/// Private CUDA context on its creating thread. Clones share the same allocation
/// budget and cleanup status; handles intentionally do not implement Send/Sync.
#[derive(Clone)]
pub struct Device(Rc<Context>);

struct Context {
    api: Driver,
    handle: Handle,
    sm: (i32, i32),
    memory: Cell<Budget>,
    stream_live: Cell<bool>,
    #[cfg(feature = "cleanup-pending-fence")]
    pending_work: PendingWork,
    cleanup_failure: Cell<Option<(&'static str, i32)>>,
}

/// Tracks work which might still reference resources in this context.
///
/// This optimization is opt-in because its lifecycle rules need real-device
/// validation. A boolean is deliberately conservative: event completion does
/// not clear it, since later work may have been submitted after that event.
#[cfg(feature = "cleanup-pending-fence")]
#[derive(Default)]
struct PendingWork(Cell<bool>);

#[cfg(feature = "cleanup-pending-fence")]
impl PendingWork {
    fn mark(&self) {
        self.0.set(true);
    }

    fn is_pending(&self) -> bool {
        self.0.get()
    }

    fn barrier_succeeded(&self) {
        self.0.set(false);
    }

    fn after_barrier(&self, result: Result<()>) -> Result<()> {
        if result.is_ok() {
            self.barrier_succeeded();
        } else {
            // A failed barrier cannot establish that the context is idle,
            // even if no work was previously known to be pending.
            self.mark();
        }
        result
    }
}

#[derive(Clone, Copy)]
struct Budget {
    limit: usize,
    current: usize,
    peak: usize,
}

impl Budget {
    fn reserve(self, bytes: usize) -> Result<usize> {
        let total = self.current.checked_add(bytes).ok_or(Error::Overflow)?;
        if total > self.limit {
            return Err(Error::Invalid("explicit device allocation budget"));
        }
        Ok(total)
    }
    fn commit(&mut self, total: usize) {
        self.current = total;
        self.peak = self.peak.max(total);
    }
}

impl Context {
    fn with<T>(&self, f: impl FnOnce(&Driver) -> Result<T>) -> Result<T> {
        self.healthy()?;
        let guard = self.enter()?;
        let result = f(&self.api);
        drop(guard);
        self.healthy()?;
        result
    }

    /// Run a submission closure after marking its work as pending. Marking
    /// happens before the native call, so a failed BLAS/kernel submission is
    /// still followed by a cleanup barrier before buffers or modules are freed.
    fn with_pending<T>(&self, f: impl FnOnce(&Driver) -> Result<T>) -> Result<T> {
        #[cfg(not(feature = "cleanup-pending-fence"))]
        {
            self.with(f)
        }
        #[cfg(feature = "cleanup-pending-fence")]
        {
            self.healthy()?;
            let guard = self.enter()?;
            self.pending_work.mark();
            let result = f(&self.api);
            drop(guard);
            self.healthy()?;
            result
        }
    }

    /// Record a host barrier result and clear pending work only if it succeeded.
    fn barrier_result(&self, operation: &'static str, code: i32) -> Result<()> {
        let result = check(operation, code);
        #[cfg(feature = "cleanup-pending-fence")]
        {
            self.pending_work.after_barrier(result)
        }
        #[cfg(not(feature = "cleanup-pending-fence"))]
        {
            result
        }
    }

    /// A successful context-wide barrier completes all work submitted through
    /// the private context and is the only host-side operation, besides the
    /// unique-stream barrier, allowed to clear the pending flag.
    fn context_barrier(&self, operation: &'static str) -> Result<()> {
        self.with(|api| self.barrier_result(operation, unsafe { (api.ctx_sync)() }))
    }

    fn healthy(&self) -> Result<()> {
        match self.cleanup_failure.get() {
            Some((operation, code)) => Err(Error::Cleanup { operation, code }),
            None => Ok(()),
        }
    }

    fn enter(&self) -> Result<Current<'_>> {
        check("cuCtxPushCurrent", unsafe {
            (self.api.ctx_push)(self.handle)
        })?;
        Ok(Current(self))
    }

    fn failed_cleanup(&self, operation: &'static str, code: i32) {
        if code != 0 && self.cleanup_failure.get().is_none() {
            self.cleanup_failure.set(Some((operation, code)));
        }
    }

    fn release(&self, operation: &'static str, f: impl FnOnce(&Driver) -> i32) -> bool {
        let Ok(_guard) = self.enter() else {
            self.failed_cleanup("cuCtxPushCurrent during cleanup", -1);
            return false;
        };
        // Keep pointers, modules and streams live until submitted work finishes.
        // The default build preserves the historical unconditional barrier.
        // The opt-in path skips it only when every successful barrier has
        // already completed all submitted work.
        #[cfg(feature = "cleanup-pending-fence")]
        let needs_barrier = self.pending_work.is_pending();
        #[cfg(not(feature = "cleanup-pending-fence"))]
        let needs_barrier = true;
        if needs_barrier {
            let sync = unsafe { (self.api.ctx_sync)() };
            if sync != 0 {
                self.failed_cleanup("cuCtxSynchronize during cleanup", sync);
                return false; // private context destruction reclaims remaining CUDA resources
            }
            #[cfg(feature = "cleanup-pending-fence")]
            self.pending_work.barrier_succeeded();
        }
        let code = f(&self.api);
        self.failed_cleanup(operation, code);
        code == 0
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        let result = unsafe { (self.api.ctx_destroy)(self.handle) };
        if result != 0 {
            eprintln!("cuCtxDestroy failed: {result}");
        }
        if let Err(error) = self.healthy() {
            eprintln!("{error}");
        }
    }
}

struct Current<'a>(&'a Context);
impl Drop for Current<'_> {
    fn drop(&mut self) {
        let mut previous = null_mut();
        let result = unsafe { (self.0.api.ctx_pop)(&mut previous) };
        self.0.failed_cleanup(
            "cuCtxPopCurrent",
            if result == 0 && previous != self.0.handle {
                -1
            } else {
                result
            },
        );
    }
}

impl Device {
    pub fn open(ordinal: i32) -> Result<Self> {
        Self::open_with_budget(ordinal, 1 << 30)
    }

    /// Budget counts only explicit requested buffers, not CUDA/cuBLAS internals.
    pub fn open_with_budget(ordinal: i32, bytes: usize) -> Result<Self> {
        if ordinal < 0 || bytes == 0 {
            return Err(Error::Invalid("device ordinal or budget"));
        }
        if !cfg!(all(target_os = "linux", target_pointer_width = "64")) {
            return Err(Error::Unavailable("CUDA needs 64-bit Linux"));
        }
        let api = Driver::load()?;
        let mut device = 0;
        check("cuInit", unsafe { (api.init)(0) })?;
        check("cuDeviceGet", unsafe { (api.device)(&mut device, ordinal) })?;
        let mut sm = (0, 0);
        check("cuDeviceGetAttribute MAJOR", unsafe {
            (api.attribute)(&mut sm.0, 75, device)
        })?;
        check("cuDeviceGetAttribute MINOR", unsafe {
            (api.attribute)(&mut sm.1, 76, device)
        })?;
        let mut handle = null_mut();
        check("cuCtxCreate", unsafe {
            (api.ctx_create)(&mut handle, 0, device)
        })?;
        if handle.is_null() {
            return Err(Error::Invalid("null CUDA context"));
        }
        let ctx = Context {
            api,
            handle,
            sm,
            memory: Cell::new(Budget {
                limit: bytes,
                current: 0,
                peak: 0,
            }),
            stream_live: Cell::new(false),
            #[cfg(feature = "cleanup-pending-fence")]
            pending_work: PendingWork::default(),
            cleanup_failure: Cell::new(None),
        };
        drop(Current(&ctx)); // cuCtxCreate makes the new context current.
        ctx.healthy()?;
        Ok(Self(Rc::new(ctx)))
    }

    pub fn compute_capability(&self) -> (i32, i32) {
        self.0.sm
    }
    pub fn explicit_bytes(&self) -> usize {
        self.0.memory.get().current
    }
    pub fn peak_explicit_bytes(&self) -> usize {
        self.0.memory.get().peak
    }
    pub fn memory_info(&self) -> Result<(usize, usize)> {
        self.0.with(|api| {
            let (mut free, mut total) = (0, 0);
            check("cuMemGetInfo", unsafe {
                (api.mem_info)(&mut free, &mut total)
            })?;
            Ok((free, total))
        })
    }
    pub fn synchronize(&self) -> Result<()> {
        self.0.context_barrier("cuCtxSynchronize")
    }

    pub fn stream(&self) -> Result<Stream> {
        // All queued accesses to a context's buffers have one ordering domain.
        if self.0.stream_live.get() {
            return Err(Error::Invalid("one submission stream per context"));
        }
        let handle = self.0.with(|api| {
            let mut handle = null_mut();
            check("cuStreamCreate", unsafe {
                (api.stream_create)(&mut handle, 1)
            })?;
            nonnull(handle)
        })?;
        self.0.stream_live.set(true);
        Ok(Stream(Rc::new(StreamState {
            ctx: self.0.clone(),
            handle,
        })))
    }

    pub fn allocate<T: Element>(&self, len: usize) -> Result<DeviceBuffer<T>> {
        if len == 0 {
            return Err(Error::Invalid("empty device allocation"));
        }
        let bytes = len.checked_mul(size_of::<T>()).ok_or(Error::Overflow)?;
        let mut budget = self.0.memory.get();
        let next = budget.reserve(bytes)?;
        let ptr = self.0.with(|api| {
            let mut ptr = 0;
            check("cuMemAlloc", unsafe { (api.mem_alloc)(&mut ptr, bytes) })?;
            if ptr == 0 {
                return Err(Error::Invalid("null CUDA allocation"));
            }
            Ok(ptr)
        })?;
        budget.commit(next);
        self.0.memory.set(budget);
        Ok(DeviceBuffer {
            ctx: self.0.clone(),
            ptr,
            len,
            bytes,
            initialized: Cell::new(false),
            _type: PhantomData,
        })
    }

    pub fn upload<T: Element>(&self, values: &[T]) -> Result<DeviceBuffer<T>> {
        let mut buffer = self.allocate(values.len())?;
        buffer.copy_from(values)?;
        Ok(buffer)
    }
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
    impl Sealed for i32 {}
    impl Sealed for u16 {}
}

/// Plain, fixed-width scalars with no padding and all bit patterns valid.
pub trait Element: Copy + sealed::Sealed {}
impl Element for f32 {}
impl Element for f64 {}
impl Element for i32 {}
impl Element for u16 {}

pub struct DeviceBuffer<T: Element> {
    ctx: Rc<Context>,
    ptr: Ptr,
    len: usize,
    bytes: usize,
    initialized: Cell<bool>,
    _type: PhantomData<T>,
}

impl<T: Element> DeviceBuffer<T> {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn copy_from(&mut self, values: &[T]) -> Result<()> {
        if values.len() != self.len {
            return Err(Error::Invalid("upload length"));
        }
        self.initialized.set(false);
        self.ctx.with(|api| {
            self.ctx
                .barrier_result("cuCtxSynchronize before upload", unsafe {
                    (api.ctx_sync)()
                })?;
            // Conservatively keep cleanup fenced if the synchronous copy
            // reports an error after partially touching its destination.
            #[cfg(feature = "cleanup-pending-fence")]
            self.ctx.pending_work.mark();
            check("cuMemcpyHtoD", unsafe {
                (api.htod)(self.ptr, values.as_ptr().cast(), self.bytes)
            })?;
            self.ctx
                .barrier_result("cuCtxSynchronize after upload", unsafe { (api.ctx_sync)() })?;
            Ok(())
        })?;
        self.initialized.set(true);
        Ok(())
    }

    pub fn download(&self, values: &mut [T]) -> Result<()> {
        if values.len() != self.len || !self.initialized.get() {
            return Err(Error::Invalid("download extent or unwritten device buffer"));
        }
        self.ctx.with(|api| {
            self.ctx
                .barrier_result("cuCtxSynchronize before download", unsafe {
                    (api.ctx_sync)()
                })?;
            let result = check("cuMemcpyDtoH", unsafe {
                (api.dtoh)(values.as_mut_ptr().cast(), self.ptr, self.bytes)
            });
            #[cfg(feature = "cleanup-pending-fence")]
            if result.is_err() {
                // The synchronous read failed; retain a conservative cleanup
                // fence in case the driver left the transfer incomplete.
                self.ctx.pending_work.mark();
            }
            result
        })
    }

    /// Download one initialized subrange without staging the full allocation
    /// on the host. `offset` and `values.len()` are measured in elements.
    pub fn download_range(&self, offset: usize, values: &mut [T]) -> Result<()> {
        let range = checked_device_range(self.len, offset, values.len())?;
        if !self.initialized.get() {
            return Err(Error::Invalid("download from unwritten device buffer"));
        }
        if values.is_empty() {
            return Ok(());
        }
        let byte_offset = range
            .start
            .checked_mul(size_of::<T>())
            .ok_or(Error::Overflow)?;
        let byte_len = values
            .len()
            .checked_mul(size_of::<T>())
            .ok_or(Error::Overflow)?;
        let byte_offset = u64::try_from(byte_offset).map_err(|_| Error::Overflow)?;
        let ptr = self.ptr.checked_add(byte_offset).ok_or(Error::Overflow)?;
        self.ctx.with(|api| {
            self.ctx
                .barrier_result("cuCtxSynchronize before ranged download", unsafe {
                    (api.ctx_sync)()
                })?;
            let result = check("cuMemcpyDtoH ranged", unsafe {
                (api.dtoh)(values.as_mut_ptr().cast(), ptr, byte_len)
            });
            #[cfg(feature = "cleanup-pending-fence")]
            if result.is_err() {
                self.ctx.pending_work.mark();
            }
            result
        })
    }
}

fn checked_device_range(len: usize, offset: usize, count: usize) -> Result<Range<usize>> {
    let end = offset.checked_add(count).ok_or(Error::Overflow)?;
    if end > len {
        return Err(Error::Invalid("download range exceeds device buffer"));
    }
    Ok(offset..end)
}

impl<T: Element> Drop for DeviceBuffer<T> {
    fn drop(&mut self) {
        if self
            .ctx
            .release("cuMemFree", |api| unsafe { (api.mem_free)(self.ptr) })
        {
            let mut budget = self.ctx.memory.get();
            budget.current -= self.bytes;
            self.ctx.memory.set(budget);
        }
    }
}

pub struct Stream(Rc<StreamState>);

struct StreamState {
    ctx: Rc<Context>,
    handle: NonNull<c_void>,
}

impl Stream {
    pub fn synchronize(&self) -> Result<()> {
        self.0.ctx.with(|api| {
            // Device::stream forbids additional submission streams for this
            // context, so this barrier covers every queued device operation.
            self.0.ctx.barrier_result("cuStreamSynchronize", unsafe {
                (api.stream_sync)(self.0.handle.as_ptr())
            })
        })
    }

    pub fn record(&self) -> Result<Event> {
        let ctx = self.0.ctx.clone();
        let handle = ctx.with(|api| {
            let mut handle = null_mut();
            check("cuEventCreate", unsafe {
                (api.event_create)(&mut handle, 0)
            })?;
            nonnull(handle)
        })?;
        let event = Event {
            stream: self.0.clone(),
            handle,
        };
        ctx.with_pending(|api| {
            check("cuEventRecord", unsafe {
                (api.event_record)(handle.as_ptr(), self.0.handle.as_ptr())
            })
        })?;
        Ok(event)
    }

    fn owns<T: Element>(&self, buf: &DeviceBuffer<T>) -> bool {
        Rc::ptr_eq(&self.0.ctx, &buf.ctx)
    }
}

impl Drop for StreamState {
    fn drop(&mut self) {
        if self.ctx.release("cuStreamDestroy", |api| unsafe {
            (api.stream_destroy)(self.handle.as_ptr())
        }) {
            self.ctx.stream_live.set(false);
        }
    }
}

pub struct Event {
    stream: Rc<StreamState>,
    handle: NonNull<c_void>,
}

impl Event {
    pub fn synchronize(&self) -> Result<()> {
        self.stream.ctx.with(|api| {
            check("cuEventSynchronize", unsafe {
                (api.event_sync)(self.handle.as_ptr())
            })
        })
    }

    pub fn elapsed_ms(&self, end: &Event) -> Result<f32> {
        if !Rc::ptr_eq(&self.stream, &end.stream) {
            return Err(Error::Invalid("event stream mismatch"));
        }
        end.synchronize()?;
        self.stream.ctx.with(|api| {
            let mut ms = 0.0;
            check("cuEventElapsedTime", unsafe {
                (api.event_elapsed)(&mut ms, self.handle.as_ptr(), end.handle.as_ptr())
            })?;
            if !ms.is_finite() || ms < 0.0 {
                return Err(Error::Invalid("invalid event interval"));
            }
            Ok(ms)
        })
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        self.stream.ctx.release("cuEventDestroy", |api| unsafe {
            (api.event_destroy)(self.handle.as_ptr())
        });
    }
}

fn nonnull(handle: Handle) -> Result<NonNull<c_void>> {
    NonNull::new(handle).ok_or(Error::Invalid("null CUDA handle"))
}

struct Module {
    ctx: Rc<Context>,
    handle: NonNull<c_void>,
}
impl Module {
    unsafe fn load(device: &Device, ptx: &CStr) -> Result<Self> {
        let handle = device.0.with(|api| {
            let mut handle = null_mut();
            check("cuModuleLoadData", unsafe {
                (api.module_load)(&mut handle, ptx.as_ptr().cast())
            })?;
            nonnull(handle)
        })?;
        Ok(Self {
            ctx: device.0.clone(),
            handle,
        })
    }
    fn function(&self, name: &CStr) -> Result<NonNull<c_void>> {
        self.ctx.with(|api| {
            let mut handle = null_mut();
            check("cuModuleGetFunction", unsafe {
                (api.function)(&mut handle, self.handle.as_ptr(), name.as_ptr())
            })?;
            nonnull(handle)
        })
    }
}
impl Drop for Module {
    fn drop(&mut self) {
        self.ctx.release("cuModuleUnload", |api| unsafe {
            (api.module_unload)(self.handle.as_ptr())
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "cleanup-pending-fence")]
    #[test]
    fn pending_work_requires_a_successful_non_event_barrier_to_clear() {
        let work = PendingWork::default();

        // A failed barrier from a clean state must become conservative too.
        assert!(!work.is_pending());
        assert_eq!(
            work.after_barrier(Err(Error::Api {
                operation: "cuCtxSynchronize",
                code: 719,
            })),
            Err(Error::Api {
                operation: "cuCtxSynchronize",
                code: 719,
            })
        );
        assert!(work.is_pending());
        assert_eq!(work.after_barrier(Ok(())), Ok(()));
        assert!(!work.is_pending());

        // Submission is marked before the native call, so even an errored
        // enqueue stays fenced until a later successful context/stream sync.
        work.mark();
        assert!(work.is_pending());
        assert_eq!(
            work.after_barrier(Err(Error::Api {
                operation: "cuStreamSynchronize",
                code: 719,
            })),
            Err(Error::Api {
                operation: "cuStreamSynchronize",
                code: 719,
            })
        );
        assert!(work.is_pending());

        // Event synchronization deliberately has no path to after_barrier:
        // work submitted after the event must remain covered by cleanup.
        assert!(work.is_pending());
        work.mark();
        assert!(work.is_pending());

        assert_eq!(work.after_barrier(Ok(())), Ok(()));
        assert!(!work.is_pending());
    }

    #[test]
    fn budget_failed_reservation_does_not_charge() {
        let mut b = Budget {
            limit: 80,
            current: 16,
            peak: 32,
        };
        assert!(b.reserve(65).is_err());
        assert_eq!(b.reserve(usize::MAX), Err(Error::Overflow));
        assert_eq!((b.current, b.peak), (16, 32));
        b.commit(b.reserve(64).unwrap());
        assert_eq!((b.current, b.peak), (80, 80));
    }

    #[test]
    fn device_buffer_range_checks_element_bounds_and_overflow() {
        assert_eq!(checked_device_range(5, 1, 3).unwrap(), 1..4);
        assert_eq!(checked_device_range(5, 5, 0).unwrap(), 5..5);
        assert!(checked_device_range(5, 3, 3).is_err());
        assert_eq!(checked_device_range(5, usize::MAX, 2), Err(Error::Overflow));
    }

    #[test]
    #[ignore = "requires CUDA-capable 64-bit Linux with libcuda"]
    fn device_buffer_download_range_copies_only_the_requested_slice() {
        let device = Device::open(0).expect("CUDA device");
        let values = [1.0f32, 2.0, 3.0, 4.0, 5.0];
        let buffer = device.upload(&values).unwrap();
        let mut slice = [0.0f32; 3];
        buffer.download_range(1, &mut slice).unwrap();
        assert_eq!(slice, [2.0, 3.0, 4.0]);
        assert!(buffer.download_range(usize::MAX, &mut slice).is_err());
        assert!(buffer.download_range(3, &mut slice).is_err());

        let chunk_len = 256 * 1024;
        let large: Vec<f32> = (0..(2 * chunk_len + 9)).map(|x| x as f32).collect();
        let large_buffer = device.upload(&large).unwrap();
        for start in [chunk_len - 2, chunk_len, 2 * chunk_len] {
            let mut chunk = [0.0f32; 5];
            large_buffer.download_range(start, &mut chunk).unwrap();
            assert_eq!(chunk, std::array::from_fn(|index| (start + index) as f32));
        }
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn unsupported_platform_reports_unavailable() {
        assert!(matches!(Device::open(0), Err(Error::Unavailable(_))));
    }
}
