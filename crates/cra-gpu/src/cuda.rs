use std::cell::Cell;
use std::ffi::{CStr, c_void};
use std::marker::PhantomData;
use std::ptr::{NonNull, null_mut};
use std::rc::Rc;

use crate::ffi::{Driver, Handle, Ptr};
use crate::{Error, Result, check};

#[path = "gemm.rs"]
mod gemm;
#[path = "norm.rs"]
mod norm;
#[path = "pair.rs"]
mod pair;
pub use gemm::{Gemm, Matrix};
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
    cleanup_failure: Cell<Option<(&'static str, i32)>>,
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
        // Cold path only. Keep pointers, modules and streams live until all submitted work finishes.
        let sync = unsafe { (self.api.ctx_sync)() };
        if sync != 0 {
            self.failed_cleanup("cuCtxSynchronize during cleanup", sync);
            return false; // private context destruction reclaims remaining CUDA resources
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
        self.0
            .with(|api| check("cuCtxSynchronize", unsafe { (api.ctx_sync)() }))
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
    impl Sealed for i32 {}
    impl Sealed for u16 {}
}

/// Plain, fixed-width scalars with no padding and all bit patterns valid.
pub trait Element: Copy + sealed::Sealed {}
impl Element for f32 {}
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
            check("cuCtxSynchronize before upload", unsafe {
                (api.ctx_sync)()
            })?;
            check("cuMemcpyHtoD", unsafe {
                (api.htod)(self.ptr, values.as_ptr().cast(), self.bytes)
            })?;
            check("cuCtxSynchronize after upload", unsafe { (api.ctx_sync)() })
        })?;
        self.initialized.set(true);
        Ok(())
    }

    pub fn download(&self, values: &mut [T]) -> Result<()> {
        if values.len() != self.len || !self.initialized.get() {
            return Err(Error::Invalid("download extent or unwritten device buffer"));
        }
        self.ctx.with(|api| {
            check("cuCtxSynchronize before download", unsafe {
                (api.ctx_sync)()
            })?;
            check("cuMemcpyDtoH", unsafe {
                (api.dtoh)(values.as_mut_ptr().cast(), self.ptr, self.bytes)
            })
        })
    }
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
            check("cuStreamSynchronize", unsafe {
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
        ctx.with(|api| {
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

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn unsupported_platform_reports_unavailable() {
        assert!(matches!(Device::open(0), Err(Error::Unavailable(_))));
    }
}
