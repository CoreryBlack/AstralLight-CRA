use std::ffi::{CStr, c_char, c_void};
use std::ptr::NonNull;

use crate::{Error, Result};

const RTLD_NOW: i32 = 2;
#[cfg_attr(target_os = "linux", link(name = "dl"))]
unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> i32;
}

pub(super) type Handle = *mut c_void;
pub(super) type Ptr = u64;

pub(super) struct Library(NonNull<c_void>);

impl Library {
    pub(super) fn open(name: &CStr, reason: &'static str) -> Result<Self> {
        // Resolve only system CUDA/cuBLAS sonames; no fixture or project DLLs.
        NonNull::new(unsafe { dlopen(name.as_ptr(), RTLD_NOW) })
            .map(Self)
            .ok_or(Error::Unavailable(reason))
    }

    unsafe fn symbol<T: Copy>(&self, name: &CStr, reason: &'static str) -> Result<T> {
        let address = unsafe { dlsym(self.0.as_ptr(), name.as_ptr()) };
        if address.is_null() {
            return Err(Error::Unavailable(reason));
        }
        assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<Handle>());
        // Callers list the exact C signatures associated with each CUDA symbol.
        Ok(unsafe { std::mem::transmute_copy(&address) })
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        unsafe { dlclose(self.0.as_ptr()) };
    }
}

macro_rules! api {
    ($api:ident, [$($so:literal),+], { $($field:ident = $symbol:literal ($($ty:ty),*) ;)* }) => {
        pub(super) struct $api {
            $(pub(super) $field: unsafe extern "C" fn($($ty),*) -> i32,)*
            _lib: Library,
        }
        impl $api {
            pub(super) fn load() -> Result<Self> {
                let library = [$($so),+].into_iter().find_map(|so| Library::open(so, stringify!($api)).ok())
                    .ok_or(Error::Unavailable(stringify!($api)))?;
                Ok(Self {
                    $($field: unsafe { library.symbol($symbol, stringify!($field)) }?,)*
                    _lib: library,
                })
            }
        }
    };
}

api!(Driver, [c"libcuda.so.1"], {
    init = c"cuInit"(u32);
    device = c"cuDeviceGet"(*mut i32, i32);
    attribute = c"cuDeviceGetAttribute"(*mut i32, i32, i32);
    ctx_create = c"cuCtxCreate_v2"(*mut Handle, u32, i32);
    ctx_destroy = c"cuCtxDestroy_v2"(Handle);
    ctx_push = c"cuCtxPushCurrent_v2"(Handle);
    ctx_pop = c"cuCtxPopCurrent_v2"(*mut Handle);
    ctx_sync = c"cuCtxSynchronize"();
    mem_info = c"cuMemGetInfo_v2"(*mut usize, *mut usize);
    mem_alloc = c"cuMemAlloc_v2"(*mut Ptr, usize);
    mem_free = c"cuMemFree_v2"(Ptr);
    memset_d32 = c"cuMemsetD32Async"(Ptr, u32, usize, Handle);
    htod = c"cuMemcpyHtoD_v2"(Ptr, *const c_void, usize);
    dtoh = c"cuMemcpyDtoH_v2"(*mut c_void, Ptr, usize);
    stream_create = c"cuStreamCreate"(*mut Handle, u32);
    stream_destroy = c"cuStreamDestroy_v2"(Handle);
    stream_sync = c"cuStreamSynchronize"(Handle);
    event_create = c"cuEventCreate"(*mut Handle, u32);
    event_destroy = c"cuEventDestroy_v2"(Handle);
    event_record = c"cuEventRecord"(Handle, Handle);
    event_sync = c"cuEventSynchronize"(Handle);
    event_elapsed = c"cuEventElapsedTime"(*mut f32, Handle, Handle);
    module_load = c"cuModuleLoadData"(*mut Handle, *const c_void);
    module_unload = c"cuModuleUnload"(Handle);
    function = c"cuModuleGetFunction"(*mut Handle, Handle, *const c_char);
    launch = c"cuLaunchKernel"(Handle, u32, u32, u32, u32, u32, u32, u32, Handle, *mut Handle, *mut Handle);
});

api!(Blas, [c"libcublas.so.13", c"libcublas.so.12"], {
    create = c"cublasCreate_v2"(*mut Handle);
    destroy = c"cublasDestroy_v2"(Handle);
    stream = c"cublasSetStream_v2"(Handle, Handle);
    pointer_mode = c"cublasSetPointerMode_v2"(Handle, i32);
    gemm = c"cublasGemmEx"(Handle, i32, i32, i32, i32, i32, *const c_void, *const c_void, i32, i32, *const c_void, i32, i32, *const c_void, *mut c_void, i32, i32, i32, i32);
    batched = c"cublasGemmStridedBatchedEx"(Handle, i32, i32, i32, i32, i32, *const c_void, *const c_void, i32, i32, i64, *const c_void, i32, i32, i64, *const c_void, *mut c_void, i32, i32, i64, i32, i32, i32);
});
