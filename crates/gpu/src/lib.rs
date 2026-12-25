// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! `astral-gpu`: the single `unsafe` boundary for GPU access (R-RT-1).
//!
//! `libcuda` and NVML are loaded at runtime, so Astral binaries build and start
//! on machines without CUDA and report a clear error instead of failing to link.
//! Every handle here owns an `Arc<Context>`, so a context always outlives the
//! buffers, streams, events and modules created in it.

/// Generates a table of `extern "C"` function pointers loaded by symbol name.
macro_rules! api_table {
    ($vis:vis struct $tname:ident -> $ret:ty { $( $name:ident ( $($arg:ty),* ) ; )* }) => {
        #[allow(non_snake_case)]
        $vis struct $tname {
            $( pub $name: unsafe extern "C" fn($($arg),*) -> $ret, )*
        }
        impl $tname {
            #[allow(non_snake_case)]
            pub(crate) unsafe fn load(lib: &libloading::Library) -> std::result::Result<Self, String> {
                $(
                    // SAFETY: the caller guarantees each symbol has the declared signature.
                    let $name = *unsafe { lib.get::<unsafe extern "C" fn($($arg),*) -> $ret>(concat!(stringify!($name), "\0").as_bytes()) }
                        .map_err(|e| format!("{}: {}", stringify!($name), e))?;
                )*
                Ok(Self { $($name,)* })
            }
        }
    };
}

pub mod filemap;
pub mod graph;
pub mod nvml;
pub mod sys;
pub mod vmm;

pub use filemap::FileMap;
pub use graph::GraphExec;
pub use vmm::{BlockPool, PagedRange, VirtualRange};

use astral_core::{AstralError, Result};
use std::ffi::{c_char, c_void, CStr, CString};
use std::marker::PhantomData;
use std::sync::Arc;

/// A raw device address.
pub type DevicePtr = sys::CUdeviceptr;

/// Waits for work queued on the legacy default stream (synchronous memset / memcpy calls).
pub(crate) fn sync_legacy_stream(d: &sys::Driver) -> Result<()> {
    // SAFETY: the null handle names the legacy default stream of the bound context.
    check("cuStreamSynchronize", unsafe { (d.fns.cuStreamSynchronize)(std::ptr::null_mut()) })
}

fn drv() -> Result<&'static sys::Driver> {
    sys::driver().map_err(|detail| AstralError::LibraryNotFound { lib: "libcuda".into(), detail })
}

fn check(call: &'static str, code: sys::CUresult) -> Result<()> {
    if code == sys::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(AstralError::Cuda { call, code, name: error_name(code) })
    }
}

fn error_name(code: sys::CUresult) -> String {
    if let Ok(d) = sys::driver() {
        let mut p: *const c_char = std::ptr::null();
        // SAFETY: cuGetErrorName writes a pointer to a static string or fails.
        unsafe {
            if (d.fns.cuGetErrorName)(code, &mut p) == sys::CUDA_SUCCESS && !p.is_null() {
                return CStr::from_ptr(p).to_string_lossy().into_owned();
            }
        }
    }
    format!("CUresult {code}")
}

/// Whether the CUDA driver can be loaded and initialised on this machine.
pub fn is_available() -> bool {
    sys::driver().is_ok()
}

/// CUDA driver API version as reported by `cuDriverGetVersion` (e.g. 13000).
pub fn driver_version() -> Result<i32> {
    let d = drv()?;
    let mut v = 0;
    // SAFETY: out-pointer to a local.
    check("cuDriverGetVersion", unsafe { (d.fns.cuDriverGetVersion)(&mut v) })?;
    Ok(v)
}

/// `CUdevice_attribute` values used by Astral (from `cuda.h`).
pub mod attr {
    pub const MAX_THREADS_PER_BLOCK: i32 = 1;
    pub const WARP_SIZE: i32 = 10;
    pub const CLOCK_RATE_KHZ: i32 = 13;
    pub const MULTIPROCESSOR_COUNT: i32 = 16;
    pub const INTEGRATED: i32 = 18;
    pub const ECC_ENABLED: i32 = 32;
    pub const PCI_BUS_ID: i32 = 33;
    pub const PCI_DEVICE_ID: i32 = 34;
    pub const MEMORY_CLOCK_RATE_KHZ: i32 = 36;
    pub const GLOBAL_MEMORY_BUS_WIDTH: i32 = 37;
    pub const L2_CACHE_SIZE: i32 = 38;
    pub const MAX_THREADS_PER_MULTIPROCESSOR: i32 = 39;
    pub const PCI_DOMAIN_ID: i32 = 50;
    pub const COMPUTE_CAPABILITY_MAJOR: i32 = 75;
    pub const COMPUTE_CAPABILITY_MINOR: i32 = 76;
    pub const MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: i32 = 81;
    pub const MAX_REGISTERS_PER_MULTIPROCESSOR: i32 = 82;
    pub const MANAGED_MEMORY: i32 = 83;
    pub const PAGEABLE_MEMORY_ACCESS: i32 = 88;
    pub const CONCURRENT_MANAGED_ACCESS: i32 = 89;
    pub const MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: i32 = 97;
    pub const VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED: i32 = 102;
    pub const MEMORY_POOLS_SUPPORTED: i32 = 115;
    pub const CLUSTER_LAUNCH: i32 = 120;
}

/// A CUDA device handle.
#[derive(Clone, Copy, Debug)]
pub struct Device {
    ordinal: i32,
    raw: sys::CUdevice,
}

impl Device {
    pub fn count() -> Result<usize> {
        let d = drv()?;
        let mut n = 0;
        // SAFETY: out-pointer to a local.
        check("cuDeviceGetCount", unsafe { (d.fns.cuDeviceGetCount)(&mut n) })?;
        Ok(n.max(0) as usize)
    }

    pub fn get(ordinal: usize) -> Result<Self> {
        let d = drv()?;
        let mut raw = 0;
        // SAFETY: out-pointer to a local.
        check("cuDeviceGet", unsafe { (d.fns.cuDeviceGet)(&mut raw, ordinal as i32) })?;
        Ok(Self { ordinal: ordinal as i32, raw })
    }

    pub fn ordinal(&self) -> usize {
        self.ordinal as usize
    }

    pub fn name(&self) -> Result<String> {
        let d = drv()?;
        let mut buf = [0 as c_char; 256];
        // SAFETY: buffer length is passed; the driver NUL-terminates within it.
        check("cuDeviceGetName", unsafe { (d.fns.cuDeviceGetName)(buf.as_mut_ptr(), buf.len() as i32, self.raw) })?;
        // SAFETY: NUL-terminated by the driver.
        Ok(unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned())
    }

    /// UUID formatted like NVML/nvidia-smi: `GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`.
    pub fn uuid(&self) -> Result<String> {
        let d = drv()?;
        let mut u = [0u8; 16];
        // SAFETY: CUuuid is 16 bytes.
        check("cuDeviceGetUuid", unsafe { (d.fns.cuDeviceGetUuid)(u.as_mut_ptr(), self.raw) })?;
        let h = |b: &[u8]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
        Ok(format!("GPU-{}-{}-{}-{}-{}", h(&u[0..4]), h(&u[4..6]), h(&u[6..8]), h(&u[8..10]), h(&u[10..16])))
    }

    pub fn total_mem(&self) -> Result<usize> {
        let d = drv()?;
        let mut b = 0usize;
        // SAFETY: out-pointer to a local.
        check("cuDeviceTotalMem_v2", unsafe { (d.fns.cuDeviceTotalMem_v2)(&mut b, self.raw) })?;
        Ok(b)
    }

    pub fn attribute(&self, attribute: i32) -> Result<i32> {
        let d = drv()?;
        let mut v = 0;
        // SAFETY: out-pointer to a local.
        check("cuDeviceGetAttribute", unsafe { (d.fns.cuDeviceGetAttribute)(&mut v, attribute, self.raw) })?;
        Ok(v)
    }

    pub fn compute_capability(&self) -> Result<(i32, i32)> {
        Ok((self.attribute(attr::COMPUTE_CAPABILITY_MAJOR)?, self.attribute(attr::COMPUTE_CAPABILITY_MINOR)?))
    }
}

/// The device's primary context. Released when the last `Arc` is dropped.
pub struct Context {
    device: Device,
    raw: sys::CUcontext,
    /// Launch kernels with programmatic dependent launch (Hopper+; kernels begin with
    /// `griddepcontrol.wait`, so this only overlaps launch latency, never data). `pdl_supported`
    /// is fixed; `pdl` can be switched off per phase (e.g. prefill).
    pdl_supported: bool,
    pdl: std::sync::atomic::AtomicBool,
    /// Q4-17e: the open [`BumpScope`]'s range, if any; allocating [`DeviceBuffer`] constructors
    /// (`zeroed`, `from_slice`, `from_slice_zero_padded`) carve from it.
    bump: std::sync::Mutex<Option<Arc<Bump>>>,
}

/// Q4-17e: a bump allocator over one reserved VMM range ([`VirtualRange`]). Allocations are carved at 256-byte
/// aligned offsets and the range is backed by physical memory in granules (2 MiB) as it grows, so many allocations
/// share their granules instead of each `cuMemAlloc` being rounded up on its own. Nothing is freed one by one: the
/// range and its memory go when the last buffer carved from it drops.
pub struct Bump {
    inner: std::sync::Mutex<(VirtualRange, usize)>,
}

impl Bump {
    /// Alignment of every carved allocation (what `cuMemAlloc` guarantees).
    pub const ALIGN: usize = 256;

    fn carve(&self, bytes: usize) -> Result<DevicePtr> {
        let mut g = self.inner.lock().map_err(|_| AstralError::Invalid("bump allocator poisoned".into()))?;
        let (range, used) = &mut *g;
        let off = used.div_ceil(Self::ALIGN) * Self::ALIGN;
        let end = off.checked_add(bytes).filter(|&e| e <= range.reserved()).ok_or_else(|| AstralError::Invalid(format!("bump: {bytes} bytes at {off} exceed the reservation {}", range.reserved())))?;
        range.map_up_to(end)?;
        *used = end;
        Ok(range.base() + off as u64)
    }

    /// (bytes carved, bytes of physical memory mapped).
    pub fn usage(&self) -> Result<(usize, usize)> {
        let g = self.inner.lock().map_err(|_| AstralError::Invalid("bump allocator poisoned".into()))?;
        Ok((g.1, g.0.mapped()))
    }
}

/// Q4-17e: while it lives, every allocating [`DeviceBuffer`] constructor (`zeroed`, `from_slice`,
/// `from_slice_zero_padded`) in its context comes from one [`Bump`] range; dropping it (or
/// [`BumpScope::finish`]) ends the scope. The buffers keep the range alive.
pub struct BumpScope {
    ctx: Arc<Context>,
    bump: Arc<Bump>,
}

impl BumpScope {
    /// Ends the scope; returns (bytes carved, bytes mapped).
    pub fn finish(self) -> Result<(usize, usize)> {
        self.bump.usage()
    }

    /// Q4-21: bytes carved so far (the offset the next allocation starts from, before alignment).
    pub fn carved(&self) -> Result<usize> {
        Ok(self.bump.usage()?.0)
    }

    /// Q4-21: moves the carve offset to `to` (at most the reservation). Allocations after a move back reuse the device
    /// memory of the buffers carved past `to`: the caller must never use two buffers that share memory this way while
    /// either still holds data the other's user needs (Session's scratch groups: each is written before it is read within
    /// one phase of a layer). Host memory safety is not involved: device memory is only reached through kernels and copies.
    pub fn set_carved(&self, to: usize) -> Result<()> {
        let mut g = self.bump.inner.lock().map_err(|_| AstralError::Invalid("bump allocator poisoned".into()))?;
        if to > g.0.reserved() {
            return Err(AstralError::Invalid(format!("bump: offset {to} past the reservation {}", g.0.reserved())));
        }
        g.1 = to;
        Ok(())
    }
}

impl Drop for BumpScope {
    fn drop(&mut self) {
        if let Ok(mut g) = self.ctx.bump.lock() {
            *g = None;
        }
    }
}

// SAFETY: a primary-context handle may be made current and used from any thread.
unsafe impl Send for Context {}
unsafe impl Sync for Context {}

impl Context {
    /// Retains the device's primary context and makes it current on this thread.
    pub fn new(device: Device) -> Result<Arc<Self>> {
        let d = drv()?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: out-pointer to a local; released in Drop.
        check("cuDevicePrimaryCtxRetain", unsafe { (d.fns.cuDevicePrimaryCtxRetain)(&mut raw, device.raw) })?;
        let pdl = device.compute_capability().map(|(m, _)| m >= 9).unwrap_or(false) && astral_core::settings::var("ASTRAL_PDL").map_or(true, |v| v != "0");
        let ctx = Arc::new(Self { device, raw, pdl_supported: pdl, pdl: std::sync::atomic::AtomicBool::new(pdl), bump: std::sync::Mutex::new(None) });
        ctx.bind()?;
        Ok(ctx)
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// Q4-17e: opens a [`BumpScope`] over a fresh reservation of `reserve` bytes of address space (physical memory
    /// is mapped only as allocations need it). One scope at a time per context.
    pub fn bump_scope(self: &Arc<Self>, reserve: usize) -> Result<BumpScope> {
        let mut g = self.bump.lock().map_err(|_| AstralError::Invalid("bump allocator poisoned".into()))?;
        if g.is_some() {
            return Err(AstralError::Invalid("a bump scope is already open".into()));
        }
        let bump = Arc::new(Bump { inner: std::sync::Mutex::new((VirtualRange::reserve(self, reserve)?, 0)) });
        *g = Some(bump.clone());
        Ok(BumpScope { ctx: self.clone(), bump })
    }

    /// Whether kernels are launched with programmatic dependent launch.
    pub fn pdl(&self) -> bool {
        self.pdl.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Enables or disables programmatic dependent launch for later launches (and captures);
    /// returns the previous setting. No effect where it is unsupported.
    pub fn set_pdl(&self, on: bool) -> bool {
        self.pdl.swap(on && self.pdl_supported, std::sync::atomic::Ordering::Relaxed)
    }

    /// Makes this context current on the calling thread.
    pub fn bind(&self) -> Result<()> {
        let d = drv()?;
        // SAFETY: `raw` is a retained primary context.
        check("cuCtxSetCurrent", unsafe { (d.fns.cuCtxSetCurrent)(self.raw) })
    }

    pub fn synchronize(&self) -> Result<()> {
        self.bind()?;
        let d = drv()?;
        // SAFETY: context is current.
        check("cuCtxSynchronize", unsafe { (d.fns.cuCtxSynchronize)() })
    }

    /// L0a: `cuProfilerStart` (`on`) or `cuProfilerStop` after a synchronize, so a profiler whose capture starts off
    /// (`ncu --profile-from-start off`, `nsys --capture-range=cudaProfilerApi`) sees only the work in between.
    pub fn profiler(&self, on: bool) -> Result<()> {
        self.synchronize()?;
        let d = drv()?;
        // SAFETY: context is current; both calls take no arguments.
        if on {
            check("cuProfilerStart", unsafe { (d.fns.cuProfilerStart)() })
        } else {
            check("cuProfilerStop", unsafe { (d.fns.cuProfilerStop)() })
        }
    }

    /// (free, total) bytes as reported by `cuMemGetInfo`.
    /// On unified-memory devices this over-reports free memory (spec 01 §4).
    pub fn mem_info(&self) -> Result<(usize, usize)> {
        self.bind()?;
        let d = drv()?;
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: out-pointers to locals.
        check("cuMemGetInfo_v2", unsafe { (d.fns.cuMemGetInfo_v2)(&mut free, &mut total) })?;
        Ok((free, total))
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        if let Ok(d) = sys::driver() {
            // SAFETY: balances the retain in `new`.
            unsafe {
                (d.fns.cuDevicePrimaryCtxRelease_v2)(self.device.raw);
            }
        }
    }
}

/// Types that may be copied bit-for-bit between host and device.
///
/// # Safety
/// Implementors must be plain old data: no pointers, no invariants on bit patterns.
pub unsafe trait DeviceCopy: Copy + Send + Sync + 'static {}
unsafe impl DeviceCopy for u8 {}
unsafe impl DeviceCopy for i8 {}
unsafe impl DeviceCopy for u16 {}
unsafe impl DeviceCopy for i16 {}
unsafe impl DeviceCopy for u32 {}
unsafe impl DeviceCopy for i32 {}
unsafe impl DeviceCopy for u64 {}
unsafe impl DeviceCopy for i64 {}
unsafe impl DeviceCopy for f32 {}
unsafe impl DeviceCopy for f64 {}

/// A typed device allocation of `len` elements.
pub struct DeviceBuffer<T: DeviceCopy> {
    ptr: sys::CUdeviceptr,
    len: usize,
    ctx: Arc<Context>,
    /// Q4-17e / KV-1: the range ([`Bump`], [`PagedRange`]) the buffer was carved from, kept alive by it (the buffer is not freed on its
    /// own), or none (its own `cuMemAlloc`).
    backing: Option<Arc<dyn std::any::Any + Send + Sync>>,
    _t: PhantomData<T>,
}

fn checked_alloc_bytes<T>(len: usize) -> Result<usize> {
    len.checked_mul(size_of::<T>()).ok_or_else(|| AstralError::Invalid("allocation size overflows usize".into()))
}

fn checked_padded_len(data_len: usize, pad_len: usize) -> Result<usize> {
    data_len.checked_add(pad_len).ok_or_else(|| AstralError::Invalid("allocation size overflows usize".into()))
}

impl<T: DeviceCopy> DeviceBuffer<T> {
    /// Allocates `len` uninitialized elements from the active [`BumpScope`] or `cuMemAlloc_v2`.
    fn alloc_uninit(ctx: &Arc<Context>, len: usize) -> Result<Self> {
        let bytes = checked_alloc_bytes::<T>(len)?;
        ctx.bind()?;
        let d = drv()?;
        let mut ptr = 0;
        let bump = if bytes > 0 { ctx.bump.lock().map_err(|_| AstralError::Invalid("bump allocator poisoned".into()))?.clone() } else { None };
        if let Some(b) = &bump {
            ptr = b.carve(bytes)?;
        } else if bytes > 0 {
            // SAFETY: out-pointer to a local; freed in Drop.
            check("cuMemAlloc_v2", unsafe { (d.fns.cuMemAlloc_v2)(&mut ptr, bytes) })?;
        }
        let backing = bump.map(|b| b as Arc<dyn std::any::Any + Send + Sync>);
        Ok(Self { ptr, len, ctx: ctx.clone(), backing, _t: PhantomData })
    }

    /// Allocates `len` elements and zero-fills them.
    pub fn zeroed(ctx: &Arc<Context>, len: usize) -> Result<Self> {
        let buf = Self::alloc_uninit(ctx, len)?;
        let bytes = buf.bytes();
        if bytes > 0 {
            let d = drv()?;
            // SAFETY: `buf.ptr` is a live allocation of `bytes` bytes.
            check("cuMemsetD8_v2", unsafe { (d.fns.cuMemsetD8_v2)(buf.ptr, 0, bytes) })?;
            // cuMemsetD8 on device memory is asynchronous on the legacy stream, which does not
            // order with Astral's CU_STREAM_NON_BLOCKING streams: wait so a later kernel cannot
            // be overwritten by the fill.
            sync_legacy_stream(d)?;
        }
        Ok(buf)
    }

    /// KV-1: `len` elements at byte `off` (a multiple of 256) of `range`. Nothing is written or mapped: the caller maps the blocks an
    /// access reaches ([`PagedRange::map`]) before it, and carves no two live buffers over the same bytes.
    pub fn in_range(range: &Arc<PagedRange>, off: usize, len: usize) -> Result<Self> {
        let end = len.checked_mul(size_of::<T>()).and_then(|b| b.checked_add(off));
        if !off.is_multiple_of(Bump::ALIGN) || end.is_none_or(|e| e > range.reserved()) {
            return Err(AstralError::Invalid(format!("buffer of {len} elements at byte {off} of a range of {}", range.reserved())));
        }
        Ok(Self { ptr: range.base() + off as u64, len, ctx: range.context().clone(), backing: Some(range.clone()), _t: PhantomData })
    }

    /// KV-2: the paged range the buffer was carved from and its byte offset there; None for a buffer of its own.
    pub fn paged(&self) -> Option<(Arc<PagedRange>, usize)> {
        let r = self.backing.clone()?.downcast::<PagedRange>().ok()?;
        let off = (self.ptr - r.base()) as usize;
        Some((r, off))
    }

    pub fn from_slice(ctx: &Arc<Context>, data: &[T]) -> Result<Self> {
        let mut b = Self::alloc_uninit(ctx, data.len())?;
        b.copy_from_slice(data)?;
        Ok(b)
    }

    /// Allocates `data.len() + pad_len` elements, copies `data` into the prefix, and zero-fills
    /// only the `pad_len` trailing elements.
    pub fn from_slice_zero_padded(ctx: &Arc<Context>, data: &[T], pad_len: usize) -> Result<Self> {
        let total = checked_padded_len(data.len(), pad_len)?;
        let buf = Self::alloc_uninit(ctx, total)?;
        let data_bytes = std::mem::size_of_val(data);
        let pad_bytes = pad_len * size_of::<T>();
        if data_bytes == 0 && pad_bytes == 0 {
            return Ok(buf);
        }
        let d = drv()?;
        if data_bytes > 0 {
            // SAFETY: `buf` holds `data_bytes + pad_bytes` live bytes; `data` is valid for `data_bytes` reads.
            check("cuMemcpyHtoD_v2", unsafe { (d.fns.cuMemcpyHtoD_v2)(buf.ptr, data.as_ptr() as *const c_void, data_bytes) })?;
        }
        if pad_bytes > 0 {
            let tail = buf.ptr + data_bytes as u64;
            // SAFETY: `tail` points to the trailing `pad_bytes` bytes of the live allocation `buf`.
            check("cuMemsetD8_v2", unsafe { (d.fns.cuMemsetD8_v2)(tail, 0, pad_bytes) })?;
        }
        // Both cuMemcpyHtoD_v2 (from pageable memory) and cuMemsetD8_v2 run on the legacy stream,
        // which does not order with Astral's CU_STREAM_NON_BLOCKING streams: wait once so all
        // uploaded and zero-padded bytes are visible before any non-blocking stream reads `buf`.
        sync_legacy_stream(d)?;
        Ok(buf)
    }

    /// Synchronous host-to-device copy. `data.len()` must equal `self.len()`.
    pub fn copy_from_slice(&mut self, data: &[T]) -> Result<()> {
        if data.len() != self.len {
            return Err(AstralError::Invalid(format!("copy_from_slice: {} elements into buffer of {}", data.len(), self.len)));
        }
        if self.bytes() == 0 {
            return Ok(());
        }
        self.ctx.bind()?;
        let d = drv()?;
        // SAFETY: both regions are `bytes()` long; the host slice is valid for reads.
        check("cuMemcpyHtoD_v2", unsafe { (d.fns.cuMemcpyHtoD_v2)(self.ptr, data.as_ptr() as *const c_void, self.bytes()) })?;
        // From pageable memory the call can return before the DMA lands; non-blocking streams
        // are not ordered after it, so finish it here to keep the copy synchronous.
        sync_legacy_stream(d)
    }

    /// M4-A1: synchronous host-to-device copy of `data` into the buffer's first `data.len()` elements; the rest is
    /// left as it is.
    pub fn copy_prefix_from_slice(&mut self, data: &[T]) -> Result<()> {
        let dst = self.range(0, data.len())?;
        let bytes = std::mem::size_of_val(data);
        if bytes == 0 {
            return Ok(());
        }
        self.ctx.bind()?;
        let d = drv()?;
        // SAFETY: the range was bounds-checked; the host slice is valid for `bytes` reads.
        check("cuMemcpyHtoD_v2", unsafe { (d.fns.cuMemcpyHtoD_v2)(dst, data.as_ptr() as *const c_void, bytes) })?;
        // As in `copy_from_slice`: a copy from pageable memory must land before non-blocking streams run.
        sync_legacy_stream(d)
    }

    /// Synchronous device-to-host copy of the whole buffer.
    pub fn to_vec(&self) -> Result<Vec<T>> {
        let mut v: Vec<T> = Vec::with_capacity(self.len);
        if self.bytes() > 0 {
            self.ctx.bind()?;
            let d = drv()?;
            // SAFETY: `v` has capacity for `len` elements; length is set only after success.
            unsafe {
                check("cuMemcpyDtoH_v2", (d.fns.cuMemcpyDtoH_v2)(v.as_mut_ptr() as *mut c_void, self.ptr, self.bytes()))?;
                v.set_len(self.len);
            }
        }
        Ok(v)
    }

    /// Synchronous device-to-host copy of `len` elements starting at `offset`.
    pub fn to_vec_range(&self, offset: usize, len: usize) -> Result<Vec<T>> {
        let src = self.range(offset, len)?;
        let mut v: Vec<T> = Vec::with_capacity(len);
        let bytes = len * size_of::<T>();
        if bytes > 0 {
            self.ctx.bind()?;
            let d = drv()?;
            // SAFETY: the range was bounds-checked; `v` has capacity for `len` elements and its
            // length is set only after the copy succeeded.
            unsafe {
                check("cuMemcpyDtoH_v2", (d.fns.cuMemcpyDtoH_v2)(v.as_mut_ptr() as *mut c_void, src, bytes))?;
                v.set_len(len);
            }
        }
        Ok(v)
    }

    /// Asynchronous device-to-device copy on `stream`. Lengths must match.
    pub fn copy_from_device_async(&mut self, src: &DeviceBuffer<T>, stream: &Stream) -> Result<()> {
        if src.len != self.len {
            return Err(AstralError::Invalid("copy_from_device_async: length mismatch".into()));
        }
        if self.bytes() == 0 {
            return Ok(());
        }
        self.ctx.bind()?;
        let d = drv()?;
        // SAFETY: both allocations are live and `bytes()` long; ordering is on `stream`.
        check("cuMemcpyDtoDAsync_v2", unsafe { (d.fns.cuMemcpyDtoDAsync_v2)(self.ptr, src.ptr, self.bytes(), stream.raw) })
    }

    /// Asynchronously zero-fills the buffer on `stream`.
    pub fn zero_async(&mut self, stream: &Stream) -> Result<()> {
        if self.bytes() == 0 {
            return Ok(());
        }
        self.ctx.bind()?;
        let d = drv()?;
        // SAFETY: live allocation of `bytes()` bytes; ordering is on `stream`.
        check("cuMemsetD8Async", unsafe { (d.fns.cuMemsetD8Async)(self.ptr, 0, self.bytes(), stream.raw) })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn bytes(&self) -> usize {
        self.len * size_of::<T>()
    }

    pub fn device_ptr(&self) -> DevicePtr {
        self.ptr
    }

    pub fn context(&self) -> &Arc<Context> {
        &self.ctx
    }
}

impl<T: DeviceCopy> Drop for DeviceBuffer<T> {
    fn drop(&mut self) {
        if self.ptr != 0
            && self.backing.is_none()
            && let Ok(d) = sys::driver()
        {
            let _ = self.ctx.bind();
            // SAFETY: `ptr` came from cuMemAlloc (not a bump range) and is freed exactly once.
            unsafe {
                (d.fns.cuMemFree_v2)(self.ptr);
            }
        }
    }
}

/// Q4-24: `posix_fadvise(POSIX_FADV_DONTNEED)` of `len` bytes of `file` from `offset`: the kernel drops the clean page cache pages
/// wholly inside the range. Here (the crate with the FFI) for the host tier: its page-locked chunks then come from free memory
/// instead of from evicting pages that are still read.
#[cfg(target_os = "linux")]
pub fn drop_page_cache(file: &std::fs::File, offset: u64, len: u64) -> std::io::Result<()> {
    use std::os::fd::AsRawFd;
    unsafe extern "C" {
        fn posix_fadvise(fd: std::ffi::c_int, offset: i64, len: i64, advice: std::ffi::c_int) -> std::ffi::c_int;
    }
    const POSIX_FADV_DONTNEED: std::ffi::c_int = 4;
    let (Ok(o), Ok(l)) = (i64::try_from(offset), i64::try_from(len)) else {
        return Err(std::io::Error::from(std::io::ErrorKind::InvalidInput));
    };
    // SAFETY: an open descriptor; the call only advises the kernel about the file's cached pages.
    match unsafe { posix_fadvise(file.as_raw_fd(), o, l, POSIX_FADV_DONTNEED) } {
        0 => Ok(()),
        e => Err(std::io::Error::from_raw_os_error(e)),
    }
}

/// Not available off Linux.
#[cfg(not(target_os = "linux"))]
pub fn drop_page_cache(_file: &std::fs::File, _offset: u64, _len: u64) -> std::io::Result<()> {
    Err(std::io::Error::from(std::io::ErrorKind::Unsupported))
}

/// Q4-21: page-locked host memory of `len` elements (zero-filled), the source of [`DeviceBuffer::copy_prefix_from_pinned_async`].
pub struct PinnedBuffer<T: DeviceCopy> {
    ptr: *mut T,
    len: usize,
    ctx: Arc<Context>,
    /// Q4-24: an anonymous mapping registered with the driver ([`PinnedBuffer::registered`]), not a driver allocation.
    registered: bool,
}

// SAFETY: the buffer owns its host allocation; access goes through &self / &mut self.
unsafe impl<T: DeviceCopy> Send for PinnedBuffer<T> {}

impl<T: DeviceCopy> PinnedBuffer<T> {
    pub fn zeroed(ctx: &Arc<Context>, len: usize) -> Result<Self> {
        let bytes = len.checked_mul(size_of::<T>()).ok_or_else(|| AstralError::Invalid("allocation size overflows usize".into()))?;
        if bytes == 0 {
            return Ok(Self { ptr: std::ptr::NonNull::dangling().as_ptr(), len: 0, ctx: ctx.clone(), registered: false });
        }
        ctx.bind()?;
        let d = drv()?;
        let mut p = std::ptr::null_mut();
        // SAFETY: out-pointer to a local; freed in Drop.
        check("cuMemAllocHost_v2", unsafe { (d.fns.cuMemAllocHost_v2)(&mut p, bytes) })?;
        // SAFETY: `p` holds `bytes` writable bytes (page aligned), and all-zero bytes are a valid T (DeviceCopy: plain numbers).
        unsafe { std::ptr::write_bytes(p as *mut u8, 0, bytes) };
        Ok(Self { ptr: p as *mut T, len, ctx: ctx.clone(), registered: false })
    }

    /// Q4-24: page-locked host memory of `len` elements (zero-filled) that the driver does not allocate: an anonymous mapping whose
    /// pages this thread faults in, then registered with cuMemHostRegister. The driver's own allocation ([`PinnedBuffer::zeroed`])
    /// holds its locks for the whole call, about 80 ms a 256 MiB chunk on the 4090, and other threads' CUDA calls and memory maps
    /// wait for it; registering pages already there holds them about 10 ms (v3.0.461, hp_pinlat.py).
    #[cfg(target_os = "linux")]
    pub fn registered(ctx: &Arc<Context>, len: usize) -> Result<Self> {
        use std::ffi::c_int;
        unsafe extern "C" {
            fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
            fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
            fn munmap(addr: *mut c_void, len: usize) -> c_int;
        }
        const PROT_READ_WRITE: c_int = 0x3;
        const MAP_PRIVATE_ANONYMOUS: c_int = 0x02 | 0x20;
        const MADV_DONTFORK: c_int = 10;
        const PAGE: usize = 4096;
        let bytes = len.checked_mul(size_of::<T>()).ok_or_else(|| AstralError::Invalid("allocation size overflows usize".into()))?;
        if bytes == 0 {
            return Ok(Self { ptr: std::ptr::NonNull::dangling().as_ptr(), len: 0, ctx: ctx.clone(), registered: false });
        }
        // SAFETY: a new private anonymous mapping (no address hint, no file); the result is checked against MAP_FAILED.
        let p = unsafe { mmap(std::ptr::null_mut(), bytes, PROT_READ_WRITE, MAP_PRIVATE_ANONYMOUS, -1, 0) };
        if p as isize == -1 {
            return Err(AstralError::Invalid(format!("mmap of {bytes} bytes: {}", std::io::Error::last_os_error())));
        }
        let fail = |e: AstralError| {
            // SAFETY: the mapping made above, unmapped once on this error path (never registered).
            unsafe { munmap(p, bytes) };
            Err(e)
        };
        // SAFETY: the mapping holds `bytes` writable bytes; a page-locked range is not inherited by a child process. One write per
        // page faults the pages in here (the kernel's zero pages, so the buffer reads as zeros, a valid T).
        unsafe {
            madvise(p, bytes, MADV_DONTFORK);
            for off in (0..bytes).step_by(PAGE) {
                std::ptr::write_volatile((p as *mut u8).add(off), 0);
            }
        }
        if let Err(e) = ctx.bind() {
            return fail(e);
        }
        let d = match drv() {
            Ok(d) => d,
            Err(e) => return fail(e),
        };
        // SAFETY: `p` is a live, page-aligned mapping of `bytes` bytes; unregistered in Drop before it is unmapped.
        if let Err(e) = check("cuMemHostRegister_v2", unsafe { (d.fns.cuMemHostRegister_v2)(p, bytes, 0) }) {
            return fail(e);
        }
        Ok(Self { ptr: p as *mut T, len, ctx: ctx.clone(), registered: true })
    }

    /// Not available off Linux: the driver's allocation.
    #[cfg(not(target_os = "linux"))]
    pub fn registered(ctx: &Arc<Context>, len: usize) -> Result<Self> {
        Self::zeroed(ctx, len)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: `ptr` holds `len` initialised elements owned by self (dangling but aligned when len == 0).
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    pub fn as_slice(&self) -> &[T] {
        // SAFETY: as in as_mut_slice.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl<T: DeviceCopy> Drop for PinnedBuffer<T> {
    fn drop(&mut self) {
        if self.len > 0
            && let Ok(d) = sys::driver()
        {
            let _ = self.ctx.bind();
            if self.registered {
                unsafe extern "C" {
                    fn munmap(addr: *mut c_void, len: usize) -> std::ffi::c_int;
                }
                // SAFETY: `ptr` is the registered mapping of len elements, unregistered and unmapped exactly once.
                unsafe {
                    (d.fns.cuMemHostUnregister)(self.ptr as *mut c_void);
                    munmap(self.ptr as *mut c_void, self.len * size_of::<T>());
                }
            } else {
                // SAFETY: `ptr` came from cuMemAllocHost and is freed exactly once.
                unsafe {
                    (d.fns.cuMemFreeHost)(self.ptr as *mut c_void);
                }
            }
        }
    }
}

impl<T: DeviceCopy> DeviceBuffer<T> {
    /// Q4-21: asynchronous host-to-device copy of the first `len` elements of `src` into this buffer's first `len`, ordered on
    /// `stream`. The caller keeps `src` unchanged (and alive) until the stream has passed the copy.
    pub fn copy_prefix_from_pinned_async(&mut self, src: &PinnedBuffer<T>, len: usize, stream: &Stream) -> Result<()> {
        let dst = self.range(0, len)?;
        if len > src.len {
            return Err(AstralError::Invalid(format!("pinned copy of {len} from {}", src.len)));
        }
        if len == 0 {
            return Ok(());
        }
        self.ctx.bind()?;
        let d = drv()?;
        // SAFETY: the device range was bounds-checked and the pinned source holds at least `len` elements; ordering is on `stream`.
        check("cuMemcpyHtoDAsync_v2", unsafe { (d.fns.cuMemcpyHtoDAsync_v2)(dst, src.ptr as *const c_void, len * size_of::<T>(), stream.raw) })
    }
}

impl<T: DeviceCopy> DeviceBuffer<T> {
    /// Asynchronous device-to-host copy of elements `[offset, offset + len)` into `dst[dst_offset..dst_offset + len]`, ordered on
    /// `stream`. The caller reads `dst` (and keeps both alive) only after the stream has passed the copy.
    pub fn copy_range_to_pinned_async(&self, offset: usize, len: usize, dst: &mut PinnedBuffer<T>, dst_offset: usize, stream: &Stream) -> Result<()> {
        let src = self.range(offset, len)?;
        check_pinned_range(dst_offset, len, dst.len)?;
        let bytes = len * size_of::<T>();
        if bytes == 0 {
            return Ok(());
        }
        self.ctx.bind()?;
        let d = drv()?;
        // SAFETY: the device range and the pinned host range were bounds-checked; ordering is on `stream`.
        check("cuMemcpyDtoHAsync_v2", unsafe { (d.fns.cuMemcpyDtoHAsync_v2)(dst.ptr.add(dst_offset) as *mut c_void, src, bytes, stream.raw) })
    }

    /// Q4-21: asynchronous device-to-host copy of this whole buffer into `dst[offset..offset + len()]`, ordered on `stream`. The
    /// caller reads `dst` only after the stream has passed the copy.
    pub fn copy_to_pinned_async(&self, dst: &mut PinnedBuffer<T>, offset: usize, stream: &Stream) -> Result<()> {
        if offset.checked_add(self.len).is_none_or(|e| e > dst.len) {
            return Err(AstralError::Invalid(format!("pinned copy of {} at {offset} into {}", self.len, dst.len)));
        }
        if self.len == 0 {
            return Ok(());
        }
        self.ctx.bind()?;
        let d = drv()?;
        // SAFETY: the host range was bounds-checked against dst's allocation; the device buffer is live; ordering is on `stream`.
        check("cuMemcpyDtoHAsync_v2", unsafe { (d.fns.cuMemcpyDtoHAsync_v2)(dst.ptr.add(offset) as *mut c_void, self.ptr, self.bytes(), stream.raw) })
    }

    /// Q4-21: asynchronous host-to-device copy of `src[offset..offset + len()]` into this whole buffer, ordered on `stream`.
    pub fn copy_from_pinned_at_async(&mut self, src: &PinnedBuffer<T>, offset: usize, stream: &Stream) -> Result<()> {
        if offset.checked_add(self.len).is_none_or(|e| e > src.len) {
            return Err(AstralError::Invalid(format!("pinned copy of {} at {offset} from {}", self.len, src.len)));
        }
        if self.len == 0 {
            return Ok(());
        }
        self.ctx.bind()?;
        let d = drv()?;
        // SAFETY: the host range was bounds-checked against src's allocation; the device buffer is live; ordering is on `stream`.
        check("cuMemcpyHtoDAsync_v2", unsafe { (d.fns.cuMemcpyHtoDAsync_v2)(self.ptr, src.ptr.add(offset) as *const c_void, self.bytes(), stream.raw) })
    }
}

impl<T: DeviceCopy> DeviceBuffer<T> {
    /// Q4-24: asynchronous device-to-host copy of elements `[off, off + len)` into the page-locked bytes `dst[at..]`, ordered on
    /// `stream`. The caller reads `dst` (and keeps both alive) only after the stream has passed the copy.
    pub fn copy_range_to_host_async(&self, off: usize, len: usize, dst: &mut PinnedBuffer<u8>, at: usize, stream: &Stream) -> Result<()> {
        let src = self.range(off, len)?;
        let bytes = len * size_of::<T>();
        if at.checked_add(bytes).is_none_or(|e| e > dst.len) {
            return Err(AstralError::Invalid(format!("host copy of {bytes} bytes at {at} into {}", dst.len)));
        }
        if bytes == 0 {
            return Ok(());
        }
        self.ctx.bind()?;
        let d = drv()?;
        // SAFETY: the device range and the host range were bounds-checked; ordering is on `stream`.
        check("cuMemcpyDtoHAsync_v2", unsafe { (d.fns.cuMemcpyDtoHAsync_v2)(dst.ptr.add(at) as *mut c_void, src, bytes, stream.raw) })
    }

    /// Q4-24: asynchronous host-to-device copy of `len` elements from the page-locked bytes `src[at..]` into elements
    /// `[off, off + len)`, ordered on `stream`. The caller keeps `src` unchanged until the stream has passed the copy.
    pub fn copy_range_from_host_async(&mut self, off: usize, src: &PinnedBuffer<u8>, at: usize, len: usize, stream: &Stream) -> Result<()> {
        let dst = self.range(off, len)?;
        let bytes = len * size_of::<T>();
        if at.checked_add(bytes).is_none_or(|e| e > src.len) {
            return Err(AstralError::Invalid(format!("host copy of {bytes} bytes at {at} from {}", src.len)));
        }
        if bytes == 0 {
            return Ok(());
        }
        self.ctx.bind()?;
        let d = drv()?;
        // SAFETY: the device range and the host range were bounds-checked; ordering is on `stream`.
        check("cuMemcpyHtoDAsync_v2", unsafe { (d.fns.cuMemcpyHtoDAsync_v2)(dst, src.ptr.add(at) as *const c_void, bytes, stream.raw) })
    }
}

/// Read access to a typed device range (a whole buffer or a view of one).
pub trait Dev<T: DeviceCopy> {
    fn dptr(&self) -> DevicePtr;
    fn dlen(&self) -> usize;
}

/// Write access to a typed device range.
pub trait DevMut<T: DeviceCopy>: Dev<T> {}

impl<T: DeviceCopy> Dev<T> for DeviceBuffer<T> {
    fn dptr(&self) -> DevicePtr {
        self.ptr
    }
    fn dlen(&self) -> usize {
        self.len
    }
}
impl<T: DeviceCopy> DevMut<T> for DeviceBuffer<T> {}

/// A shared borrow of `len` elements of a [`DeviceBuffer`], starting at an element offset.
pub struct DeviceView<'a, T: DeviceCopy> {
    ptr: DevicePtr,
    len: usize,
    _b: PhantomData<&'a DeviceBuffer<T>>,
}

/// An exclusive borrow of a range of a [`DeviceBuffer`].
pub struct DeviceViewMut<'a, T: DeviceCopy> {
    ptr: DevicePtr,
    len: usize,
    _b: PhantomData<&'a mut DeviceBuffer<T>>,
}

impl<T: DeviceCopy> Dev<T> for DeviceView<'_, T> {
    fn dptr(&self) -> DevicePtr {
        self.ptr
    }
    fn dlen(&self) -> usize {
        self.len
    }
}
impl<T: DeviceCopy> Dev<T> for DeviceViewMut<'_, T> {
    fn dptr(&self) -> DevicePtr {
        self.ptr
    }
    fn dlen(&self) -> usize {
        self.len
    }
}
impl<T: DeviceCopy> DevMut<T> for DeviceViewMut<'_, T> {}

impl<'a, T: DeviceCopy> DeviceViewMut<'a, T> {
    /// Splits this view into two disjoint views: `[0, mid)` and `[mid, len)`.
    pub fn split_at_mut_views(self, mid: usize) -> Result<(DeviceViewMut<'a, T>, DeviceViewMut<'a, T>)> {
        if mid > self.len {
            return Err(AstralError::Invalid(format!("split at {mid} outside view of {}", self.len)));
        }
        let b = self.ptr + (mid * size_of::<T>()) as u64;
        Ok((DeviceViewMut { ptr: self.ptr, len: mid, _b: PhantomData }, DeviceViewMut { ptr: b, len: self.len - mid, _b: PhantomData }))
    }
}

impl<T: DeviceCopy> DeviceBuffer<T> {
    fn range(&self, offset: usize, len: usize) -> Result<DevicePtr> {
        match offset.checked_add(len) {
            Some(end) if end <= self.len => Ok(self.ptr + (offset * size_of::<T>()) as u64),
            _ => Err(AstralError::Invalid(format!("view [{offset}, +{len}) outside buffer of {}", self.len))),
        }
    }

    pub fn view(&self, offset: usize, len: usize) -> Result<DeviceView<'_, T>> {
        Ok(DeviceView { ptr: self.range(offset, len)?, len, _b: PhantomData })
    }

    pub fn view_mut(&mut self, offset: usize, len: usize) -> Result<DeviceViewMut<'_, T>> {
        Ok(DeviceViewMut { ptr: self.range(offset, len)?, len, _b: PhantomData })
    }

    /// The whole buffer's bytes as elements of `U`, no larger than `T` (so the start stays aligned): a view for kernels that store
    /// a narrower type in scratch sized for `T`.
    pub fn view_as_mut<U: DeviceCopy>(&mut self) -> Result<DeviceViewMut<'_, U>> {
        let (t, u) = (size_of::<T>(), size_of::<U>());
        if u == 0 || u > t {
            return Err(AstralError::Invalid(format!("view of {t}-byte elements as {u}-byte ones")));
        }
        Ok(DeviceViewMut { ptr: self.ptr, len: self.len * t / u, _b: PhantomData })
    }

    /// [`DeviceBuffer::view_as_mut`], read only.
    pub fn view_as<U: DeviceCopy>(&self) -> Result<DeviceView<'_, U>> {
        let (t, u) = (size_of::<T>(), size_of::<U>());
        if u == 0 || u > t {
            return Err(AstralError::Invalid(format!("view of {t}-byte elements as {u}-byte ones")));
        }
        Ok(DeviceView { ptr: self.ptr, len: self.len * t / u, _b: PhantomData })
    }

    /// Two disjoint mutable views: `[0, mid)` and `[mid, len)`.
    pub fn split_at_mut_views(&mut self, mid: usize) -> Result<(DeviceViewMut<'_, T>, DeviceViewMut<'_, T>)> {
        if mid > self.len {
            return Err(AstralError::Invalid(format!("split at {mid} outside buffer of {}", self.len)));
        }
        let b = self.ptr + (mid * size_of::<T>()) as u64;
        Ok((DeviceViewMut { ptr: self.ptr, len: mid, _b: PhantomData }, DeviceViewMut { ptr: b, len: self.len - mid, _b: PhantomData }))
    }

    /// Asynchronous device-to-device copy of `len` elements between ranges of two buffers.
    pub fn copy_range_from_async(&mut self, dst_off: usize, src: &DeviceBuffer<T>, src_off: usize, len: usize, stream: &Stream) -> Result<()> {
        let dst = self.range(dst_off, len)?;
        let s = src.range(src_off, len)?;
        if len == 0 {
            return Ok(());
        }
        self.ctx.bind()?;
        let d = drv()?;
        // SAFETY: both ranges were bounds-checked; ordering is on `stream`.
        check("cuMemcpyDtoDAsync_v2", unsafe { (d.fns.cuMemcpyDtoDAsync_v2)(dst, s, len * size_of::<T>(), stream.raw) })
    }
}

/// A non-blocking CUDA stream.
pub struct Stream {
    raw: sys::CUstream,
    ctx: Arc<Context>,
}

// SAFETY: stream handles may be used from any thread with the context current.
unsafe impl Send for Stream {}

impl Stream {
    pub fn new(ctx: &Arc<Context>) -> Result<Self> {
        ctx.bind()?;
        let d = drv()?;
        let mut raw = std::ptr::null_mut();
        const CU_STREAM_NON_BLOCKING: u32 = 0x1;
        // SAFETY: out-pointer to a local; destroyed in Drop.
        check("cuStreamCreate", unsafe { (d.fns.cuStreamCreate)(&mut raw, CU_STREAM_NON_BLOCKING) })?;
        Ok(Self { raw, ctx: ctx.clone() })
    }

    pub fn synchronize(&self) -> Result<()> {
        self.ctx.bind()?;
        let d = drv()?;
        // SAFETY: live stream.
        check("cuStreamSynchronize", unsafe { (d.fns.cuStreamSynchronize)(self.raw) })
    }

    pub fn context(&self) -> &Arc<Context> {
        &self.ctx
    }

    pub(crate) fn raw(&self) -> sys::CUstream {
        self.raw
    }

    /// The stream's handle as a number, to key per-stream state (it identifies the stream while it lives).
    pub fn id(&self) -> usize {
        self.raw as usize
    }

    /// Work queued on this stream after the call waits for `event`'s last record.
    pub fn wait_event(&self, event: &Event) -> Result<()> {
        self.ctx.bind()?;
        let d = drv()?;
        // SAFETY: live stream and event in the same context; flags 0.
        check("cuStreamWaitEvent", unsafe { (d.fns.cuStreamWaitEvent)(self.raw, event.raw, 0) })
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if let Ok(d) = sys::driver() {
            let _ = self.ctx.bind();
            // SAFETY: destroyed exactly once.
            unsafe {
                (d.fns.cuStreamDestroy_v2)(self.raw);
            }
        }
    }
}

/// A timing-capable CUDA event.
pub struct Event {
    raw: sys::CUevent,
    ctx: Arc<Context>,
}

// SAFETY: event handles may be used from any thread with the context current.
unsafe impl Send for Event {}

impl Event {
    pub fn new(ctx: &Arc<Context>) -> Result<Self> {
        ctx.bind()?;
        let d = drv()?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: out-pointer to a local; flags 0 = default (timing enabled).
        check("cuEventCreate", unsafe { (d.fns.cuEventCreate)(&mut raw, 0) })?;
        Ok(Self { raw, ctx: ctx.clone() })
    }

    /// An event without timing (cheaper to record), for ordering streams only.
    pub fn new_untimed(ctx: &Arc<Context>) -> Result<Self> {
        ctx.bind()?;
        let d = drv()?;
        let mut raw = std::ptr::null_mut();
        const CU_EVENT_DISABLE_TIMING: u32 = 0x2;
        // SAFETY: out-pointer to a local; destroyed in Drop.
        check("cuEventCreate", unsafe { (d.fns.cuEventCreate)(&mut raw, CU_EVENT_DISABLE_TIMING) })?;
        Ok(Self { raw, ctx: ctx.clone() })
    }

    pub fn record(&self, stream: &Stream) -> Result<()> {
        self.ctx.bind()?;
        let d = drv()?;
        // SAFETY: live event and stream in the same context.
        check("cuEventRecord", unsafe { (d.fns.cuEventRecord)(self.raw, stream.raw) })
    }

    pub fn synchronize(&self) -> Result<()> {
        self.ctx.bind()?;
        let d = drv()?;
        // SAFETY: live event.
        check("cuEventSynchronize", unsafe { (d.fns.cuEventSynchronize)(self.raw) })
    }

    /// Q4-24: whether the work before the event's record has completed (without waiting).
    pub fn query(&self) -> Result<bool> {
        const CUDA_ERROR_NOT_READY: sys::CUresult = 600;
        self.ctx.bind()?;
        let d = drv()?;
        // SAFETY: live event.
        match unsafe { (d.fns.cuEventQuery)(self.raw) } {
            CUDA_ERROR_NOT_READY => Ok(false),
            code => check("cuEventQuery", code).map(|()| true),
        }
    }

    /// Milliseconds from `self` to `end`. Both must have completed.
    pub fn elapsed_ms(&self, end: &Event) -> Result<f32> {
        self.ctx.bind()?;
        let d = drv()?;
        let mut ms = 0f32;
        // SAFETY: out-pointer to a local; both events live.
        check("cuEventElapsedTime", unsafe { (d.cuEventElapsedTime)(&mut ms, self.raw, end.raw) })?;
        Ok(ms)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        if let Ok(d) = sys::driver() {
            let _ = self.ctx.bind();
            // SAFETY: destroyed exactly once.
            unsafe {
                (d.fns.cuEventDestroy_v2)(self.raw);
            }
        }
    }
}

/// A loaded cubin/fatbin module.
pub struct Module {
    raw: sys::CUmodule,
    ctx: Arc<Context>,
}

// SAFETY: module handles are context-scoped and immutable after load.
unsafe impl Send for Module {}
unsafe impl Sync for Module {}

impl Module {
    /// Loads a cubin or fatbin image. The image is copied to 8-byte-aligned storage first.
    pub fn load(ctx: &Arc<Context>, image: &[u8]) -> Result<Arc<Self>> {
        if image.is_empty() {
            return Err(AstralError::Invalid("empty kernel image".into()));
        }
        let mut aligned = vec![0u64; image.len().div_ceil(8) + 1];
        // SAFETY: `aligned` holds at least `image.len()` bytes; regions do not overlap.
        unsafe {
            std::ptr::copy_nonoverlapping(image.as_ptr(), aligned.as_mut_ptr() as *mut u8, image.len());
        }
        ctx.bind()?;
        let d = drv()?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: the driver reads the image during this call only.
        check("cuModuleLoadData", unsafe { (d.fns.cuModuleLoadData)(&mut raw, aligned.as_ptr() as *const c_void) })?;
        Ok(Arc::new(Self { raw, ctx: ctx.clone() }))
    }

    pub fn function(self: &Arc<Self>, name: &str) -> Result<Function> {
        let cname = CString::new(name).map_err(|_| AstralError::Invalid(format!("kernel name {name:?}")))?;
        self.ctx.bind()?;
        let d = drv()?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: out-pointer to a local; `cname` outlives the call.
        check("cuModuleGetFunction", unsafe { (d.fns.cuModuleGetFunction)(&mut raw, self.raw, cname.as_ptr()) }).map_err(|e| match e {
            AstralError::Cuda { code, name: n, .. } => AstralError::Cuda { call: "cuModuleGetFunction", code, name: format!("{n} (kernel `{name}`)") },
            other => other,
        })?;
        Ok(Function { raw, module: self.clone() })
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        if let Ok(d) = sys::driver() {
            let _ = self.ctx.bind();
            // SAFETY: unloaded exactly once; Functions hold an Arc to keep it alive.
            unsafe {
                (d.fns.cuModuleUnload)(self.raw);
            }
        }
    }
}

/// A kernel entry point. Keeps its module loaded.
pub struct Function {
    raw: sys::CUfunction,
    module: Arc<Module>,
}

// SAFETY: function handles are immutable and context-scoped.
unsafe impl Send for Function {}
unsafe impl Sync for Function {}

/// Launch geometry.
#[derive(Clone, Copy, Debug)]
pub struct LaunchConfig {
    pub grid: (u32, u32, u32),
    pub block: (u32, u32, u32),
    pub shared_mem_bytes: u32,
}

impl Function {
    /// Allows launches with up to `bytes` of dynamic shared memory (above the 48 KB default;
    /// `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`).
    pub fn set_max_dynamic_shared(&self, bytes: u32) -> Result<()> {
        self.module.ctx.bind()?;
        let d = drv()?;
        const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: i32 = 8;
        // SAFETY: live function handle; the attribute only changes launch limits.
        check("cuFuncSetAttribute", unsafe { (d.fns.cuFuncSetAttribute)(self.raw, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, bytes as i32) })
    }

    /// Preferred shared-memory carveout in percent of the maximum (0 = prefer L1, 100 = prefer
    /// shared; `CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT`). A hint: a kernel that needs
    /// more shared memory still gets it.
    pub fn set_carveout(&self, percent: i32) -> Result<()> {
        self.module.ctx.bind()?;
        let d = drv()?;
        const CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: i32 = 9;
        // SAFETY: live function handle; the attribute is a scheduling hint.
        check("cuFuncSetAttribute", unsafe { (d.fns.cuFuncSetAttribute)(self.raw, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, percent) })
    }

    /// Launches the kernel asynchronously on `stream`.
    ///
    /// # Safety
    /// `params` must point to values whose types, order and count exactly match the
    /// kernel's C signature, and every device pointer passed must be valid for the
    /// accesses the kernel performs. Typed wrappers in `astral-kernels` uphold this.
    pub unsafe fn launch(&self, cfg: LaunchConfig, stream: &Stream, params: &mut [*mut c_void]) -> Result<()> {
        self.module.ctx.bind()?;
        let d = drv()?;
        if self.module.ctx.pdl() {
            let mut attr = sys::CUlaunchAttribute { id: sys::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION, pad: [0; 4], value: [0; 64] };
            attr.value[0] = 1; // programmaticStreamSerializationAllowed
            let lc = sys::CUlaunchConfig {
                grid_x: cfg.grid.0,
                grid_y: cfg.grid.1,
                grid_z: cfg.grid.2,
                block_x: cfg.block.0,
                block_y: cfg.block.1,
                block_z: cfg.block.2,
                shared_mem_bytes: cfg.shared_mem_bytes,
                stream: stream.raw,
                attrs: &mut attr,
                num_attrs: 1,
            };
            // SAFETY: the caller guarantees `params` matches the kernel signature (see above).
            return check("cuLaunchKernelEx", unsafe { (d.fns.cuLaunchKernelEx)(&lc, self.raw, params.as_mut_ptr(), std::ptr::null_mut()) });
        }
        // SAFETY: as above.
        check("cuLaunchKernel", unsafe {
            (d.fns.cuLaunchKernel)(self.raw, cfg.grid.0, cfg.grid.1, cfg.grid.2, cfg.block.0, cfg.block.1, cfg.block.2, cfg.shared_mem_bytes, stream.raw, params.as_mut_ptr(), std::ptr::null_mut())
        })
    }
}

/// Converts a reference to a kernel-parameter pointer for [`Function::launch`].
pub fn param<T>(v: &mut T) -> *mut c_void {
    v as *mut T as *mut c_void
}

fn check_pinned_range(offset: usize, len: usize, capacity: usize) -> Result<()> {
    if offset.checked_add(len).is_none_or(|e| e > capacity) {
        return Err(AstralError::Invalid(format!("pinned copy of {len} at {offset} into {capacity}")));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_size_helpers_reject_overflow() {
        assert_eq!(checked_alloc_bytes::<u8>(0).unwrap(), 0);
        assert_eq!(checked_alloc_bytes::<u32>(16).unwrap(), 64);
        assert!(matches!(checked_alloc_bytes::<u32>(usize::MAX / 2), Err(AstralError::Invalid(_))));
        assert_eq!(checked_padded_len(0, 0).unwrap(), 0);
        assert_eq!(checked_padded_len(128, 16).unwrap(), 144);
        assert!(matches!(checked_padded_len(1, usize::MAX), Err(AstralError::Invalid(_))));
    }

    #[test]
    fn check_pinned_range_validates_bounds_and_overflow() {
        assert!(check_pinned_range(0, 0, 0).is_ok());
        assert!(check_pinned_range(4, 0, 4).is_ok());
        assert!(check_pinned_range(2, 3, 5).is_ok());
        assert!(check_pinned_range(3, 3, 5).is_err());
        assert!(check_pinned_range(6, 0, 5).is_err());
        assert!(check_pinned_range(usize::MAX, 1, usize::MAX).is_err());
    }

    #[test]
    fn copy_range_to_pinned_async_bounds_noop_and_round_trip() {
        let Ok(ctx) = Device::get(0).and_then(Context::new) else {
            return;
        };
        let stream = Stream::new(&ctx).unwrap();
        let data: Vec<i32> = (0..16).map(|i| i * 17 - 5).collect();
        let mut dev = DeviceBuffer::<i32>::zeroed(&ctx, data.len()).unwrap();
        let mut src_pin = PinnedBuffer::<i32>::zeroed(&ctx, data.len()).unwrap();
        src_pin.as_mut_slice().copy_from_slice(&data);
        dev.copy_prefix_from_pinned_async(&src_pin, data.len(), &stream).unwrap();

        let mut dst_pin = PinnedBuffer::<i32>::zeroed(&ctx, 10).unwrap();
        dst_pin.as_mut_slice().fill(-999);

        // Bounds checks on device and host slices (including overflow).
        assert!(dev.copy_range_to_pinned_async(17, 0, &mut dst_pin, 0, &stream).is_err());
        assert!(dev.copy_range_to_pinned_async(12, 5, &mut dst_pin, 0, &stream).is_err());
        assert!(dev.copy_range_to_pinned_async(0, 4, &mut dst_pin, 7, &stream).is_err());
        assert!(dev.copy_range_to_pinned_async(0, 0, &mut dst_pin, 11, &stream).is_err());
        assert!(dev.copy_range_to_pinned_async(usize::MAX, 1, &mut dst_pin, 0, &stream).is_err());
        assert!(dev.copy_range_to_pinned_async(0, 1, &mut dst_pin, usize::MAX, &stream).is_err());

        // Zero-length no-op leaves destination untouched.
        dev.copy_range_to_pinned_async(4, 0, &mut dst_pin, 3, &stream).unwrap();
        dev.copy_range_to_pinned_async(16, 0, &mut dst_pin, 10, &stream).unwrap();

        // Exact sub-range round-trip into a non-zero host offset on the non-blocking stream.
        dev.copy_range_to_pinned_async(5, 6, &mut dst_pin, 2, &stream).unwrap();
        stream.synchronize().unwrap();

        assert_eq!(&dst_pin.as_slice()[0..2], &[-999, -999]);
        assert_eq!(&dst_pin.as_slice()[2..8], &data[5..11]);
        assert_eq!(&dst_pin.as_slice()[8..10], &[-999, -999]);
    }
}
