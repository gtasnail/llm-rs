//! Thin safe layer over the CUDA driver API: one context, stream-ordered memory pool,
//! L2 persistence control, and cross-platform NVRTC compilation.
use crate::ffi::*;
use crate::err::Result;
use crate::{anyhow, bail};
use std::ffi::{c_void, CStr, CString};
use std::path::PathBuf;
use std::sync::atomic::{AtomicPtr, Ordering};

static STREAM: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());
/// The thread whose Gpu set STREAM (0: none yet). A Gpu made on another thread (a helper such
/// as the background cutter) must not take STREAM over: buffers dropped on the first thread
/// would then be freed on the helper's stream while that thread's kernels still use them.
static STREAM_OWNER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static NEXT_TID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

thread_local! {
    /// this thread's Gpu stream (buffers dropped on this thread are freed on it)
    static TL_STREAM: std::cell::Cell<CUstream> = const { std::cell::Cell::new(std::ptr::null_mut()) };
    static TID: u64 = NEXT_TID.fetch_add(1, Ordering::Relaxed);
}

/// The stream to free a buffer on: this thread's Gpu's, else the process's first Gpu's.
fn free_stream() -> CUstream {
    let t = TL_STREAM.with(|c| c.get());
    if t.is_null() { STREAM.load(Ordering::Relaxed) } else { t }
}

/// The compute stream of this thread's Gpu (else the process's).
pub fn current_stream() -> CUstream {
    free_stream()
}

pub fn ck(r: CUresult, what: &str) -> Result<()> {
    if r == 0 {
        return Ok(());
    }
    let mut s: *const std::ffi::c_char = std::ptr::null();
    unsafe { cuGetErrorString(r, &mut s) };
    let msg = if s.is_null() { "unknown".into() } else { unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned() };
    Err(anyhow!("CUDA error {r} ({msg}) in {what}"))
}

/// Cross-platform cubin cache directory (`%LOCALAPPDATA%\llm-rs` on Windows, `$XDG_CACHE_HOME/llm-rs` or `~/.cache/llm-rs` on Unix).
pub fn cache_dir() -> PathBuf {
    #[cfg(windows)]
    {
        std::env::var("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|_| std::env::temp_dir())
            .join("llm-rs")
    }
    #[cfg(not(windows))]
    {
        if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
            if !xdg.is_empty() {
                return PathBuf::from(xdg).join("llm-rs");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            if !home.is_empty() {
                return PathBuf::from(home).join(".cache").join("llm-rs");
            }
        }
        std::env::temp_dir().join("llm-rs")
    }
}

/// Cross-platform CUDA toolkit `include` directory for NVRTC.
/// Checks a bundled `include/` folder next to the executable first (portable releases),
/// then `CUDA_PATH` / `CUDA_HOME` / `CUDA_ROOT`, then standard system paths.
pub fn cuda_include_dir() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let bundled = dir.join("include");
            if bundled.join("cuda_fp16.h").is_file() {
                return bundled;
            }
        }
    }
    for var in ["CUDA_PATH", "CUDA_HOME", "CUDA_ROOT"] {
        if let Ok(v) = std::env::var(var) {
            if !v.is_empty() {
                return PathBuf::from(v).join("include");
            }
        }
    }
    #[cfg(windows)]
    {
        let base = PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
        if let Ok(rd) = std::fs::read_dir(&base) {
            let mut dirs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
            dirs.sort();
            if let Some(latest) = dirs.pop() {
                return latest.join("include");
            }
        }
        base.join("v13.0").join("include")
    }
    #[cfg(not(windows))]
    {
        PathBuf::from("/usr/local/cuda/include")
    }
}

/// Non-owning device pointer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Ptr(pub u64);

impl Ptr {
    pub const NULL: Ptr = Ptr(0);
    pub fn bf16(self, elems: usize) -> Ptr { Ptr(self.0 + 2 * elems as u64) }
    pub fn f32(self, elems: usize) -> Ptr { Ptr(self.0 + 4 * elems as u64) }
}

/// Owning device allocation, returned to the stream-ordered pool on drop.
pub struct Buf {
    pub ptr: Ptr,
    pub bytes: usize,
}

unsafe impl Send for Buf {}
unsafe impl Sync for Buf {}

impl Buf {
    pub fn p(&self) -> Ptr { self.ptr }
}

impl Drop for Buf {
    fn drop(&mut self) {
        if self.ptr.0 != 0 {
            unsafe { cuMemFreeAsync(self.ptr.0, free_stream()) };
        }
    }
}

/// Page-locked host memory for fast async transfers.
pub struct Pinned {
    pub ptr: *mut u8,
    pub bytes: usize,
}

impl Pinned {
    pub fn new(bytes: usize) -> Result<Self> {
        let mut p = std::ptr::null_mut();
        ck(unsafe { cuMemHostAlloc(&mut p, bytes, CU_MEMHOSTALLOC_PORTABLE) }, "cuMemHostAlloc")?;
        Ok(Pinned { ptr: p as *mut u8, bytes })
    }
    pub fn slice_mut(&mut self) -> &mut [u8] { unsafe { std::slice::from_raw_parts_mut(self.ptr, self.bytes) } }
}

impl Drop for Pinned {
    fn drop(&mut self) { unsafe { cuMemFreeHost(self.ptr as *mut c_void) }; }
}

pub struct Event(pub CUevent);

impl Event {
    pub fn new() -> Result<Self> {
        let mut e = std::ptr::null_mut();
        ck(unsafe { cuEventCreate(&mut e, 0) }, "cuEventCreate")?;
        Ok(Event(e))
    }
    /// Event used only for ordering (cheaper than a timing event).
    pub fn sync_only() -> Result<Self> {
        let mut e = std::ptr::null_mut();
        ck(unsafe { cuEventCreate(&mut e, CU_EVENT_DISABLE_TIMING) }, "cuEventCreate")?;
        Ok(Event(e))
    }
    pub fn record_on(&self, s: CUstream) -> Result<()> { ck(unsafe { cuEventRecord(self.0, s) }, "cuEventRecord") }
    /// Make stream `s` wait (on the GPU) until this event has fired.
    pub fn wait_on(&self, s: CUstream) -> Result<()> { ck(unsafe { cuStreamWaitEvent(s, self.0, 0) }, "cuStreamWaitEvent") }
    pub fn record(&self, g: &Gpu) -> Result<()> { ck(unsafe { cuEventRecord(self.0, g.stream) }, "cuEventRecord") }
    pub fn sync(&self) -> Result<()> { ck(unsafe { cuEventSynchronize(self.0) }, "cuEventSynchronize") }
    pub fn ms_since(&self, start: &Event) -> Result<f32> {
        self.sync()?;
        let mut ms = 0f32;
        ck(unsafe { cuEventElapsedTime_v2(&mut ms, start.0, self.0) }, "cuEventElapsedTime")?;
        Ok(ms)
    }
}

/// Kernel argument; each is passed through an 8-byte slot.
#[derive(Clone, Copy)]
pub enum A {
    P(Ptr),
    I(i32),
    F(f32),
    L(i64),
}

/// Device-wide GPU telemetry from NVML (all processes), safe to poll from any thread.
#[derive(Clone, Copy, Debug, Default)]
pub struct Telemetry {
    pub used: u64,
    pub total: u64,
    /// SM utilisation, percent.
    pub util: u32,
    pub temp_c: u32,
}

pub fn telemetry() -> Option<Telemetry> {
    unsafe {
        let mut dev = std::ptr::null_mut();
        if nvmlInit_v2() != 0 || nvmlDeviceGetHandleByIndex_v2(0, &mut dev) != 0 {
            return None;
        }
        let mut m = nvmlMemory_t::default();
        if nvmlDeviceGetMemoryInfo(dev, &mut m) != 0 {
            return None;
        }
        let mut u = nvmlUtilization_t::default();
        nvmlDeviceGetUtilizationRates(dev, &mut u);
        let mut t = 0;
        nvmlDeviceGetTemperature(dev, 0, &mut t);
        Some(Telemetry { used: m.used, total: m.total, util: u.gpu, temp_c: t })
    }
}

pub struct Gpu {
    pub stream: CUstream,
    pool: CUmemoryPool,
    /// Second stream used for async host->device copies.
    pub copy_stream: CUstream,
    pub name: String,
    pub sm: (i32, i32),
    pub sms: i32,
}

unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

impl Gpu {
    pub fn new() -> Result<Self> {
        unsafe {
            ck(cuInit(0), "cuInit")?;
            let mut dev = 0;
            ck(cuDeviceGet(&mut dev, 0), "cuDeviceGet")?;
            let mut ctx = std::ptr::null_mut();
            ck(cuDevicePrimaryCtxRetain(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
            ck(cuCtxSetCurrent(ctx), "cuCtxSetCurrent")?;
            let mut name = [0i8; 256];
            ck(cuDeviceGetName(name.as_mut_ptr(), 256, dev), "cuDeviceGetName")?;
            let name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
            let (mut maj, mut min, mut sms) = (0, 0, 0);
            ck(cuDeviceGetAttribute(&mut maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev), "attr")?;
            ck(cuDeviceGetAttribute(&mut min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev), "attr")?;
            ck(cuDeviceGetAttribute(&mut sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev), "attr")?;
            let mut stream = std::ptr::null_mut();
            ck(cuStreamCreate(&mut stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate")?;
            TL_STREAM.with(|c| c.set(stream));
            // the process stream: the first thread to make a Gpu keeps it (and may renew it)
            let me = TID.with(|t| *t);
            if STREAM_OWNER.compare_exchange(0, me, Ordering::AcqRel, Ordering::Acquire).is_ok() || STREAM_OWNER.load(Ordering::Acquire) == me {
                STREAM.store(stream, Ordering::Relaxed);
            }
            let mut copy_stream = std::ptr::null_mut();
            ck(cuStreamCreate(&mut copy_stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate")?;

            // Keep freed blocks in the pool instead of returning them to the OS.
            let mut pool = std::ptr::null_mut();
            ck(cuDeviceGetDefaultMemPool(&mut pool, dev), "cuDeviceGetDefaultMemPool")?;
            let mut thresh: u64 = u64::MAX;
            ck(cuMemPoolSetAttribute(pool, CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &mut thresh as *mut u64 as *mut c_void), "pool attr")?;

            Ok(Gpu { stream, pool, copy_stream, name, sm: (maj, min), sms })
        }
    }

    pub fn sync(&self) -> Result<()> { ck(unsafe { cuStreamSynchronize(self.stream) }, "cuStreamSynchronize") }

    /// Return all cached-but-free pool memory to the driver. Called between phases (encode,
    /// denoise, decode) so their differently sized buffers never pile up past physical VRAM,
    /// which under Windows WDDM silently pages GPU memory to system RAM.
    pub fn trim(&self) -> Result<()> {
        self.sync()?;
        ck(unsafe { cuMemPoolTrimTo(self.pool, 0) }, "cuMemPoolTrimTo")
    }

    /// (free, total) device memory. Prefers NVML, which accounts for every process on the GPU;
    /// on Windows cuMemGetInfo reports only this process's view and overstates what is free.
    pub fn mem_info(&self) -> (usize, usize) {
        unsafe {
            let mut dev = std::ptr::null_mut();
            let mut m = nvmlMemory_t::default();
            if nvmlInit_v2() == 0 && nvmlDeviceGetHandleByIndex_v2(0, &mut dev) == 0 && nvmlDeviceGetMemoryInfo(dev, &mut m) == 0 {
                return (m.free as usize, m.total as usize);
            }
            let (mut f, mut t) = (0, 0);
            cuMemGetInfo_v2(&mut f, &mut t);
            (f, t)
        }
    }

    pub fn alloc(&self, bytes: usize) -> Result<Buf> {
        let mut p = 0u64;
        ck(unsafe { cuMemAllocAsync(&mut p, bytes.max(256), self.stream) }, &format!("alloc {} MB", bytes >> 20))?;
        Ok(Buf { ptr: Ptr(p), bytes })
    }
    pub fn zeros(&self, bytes: usize) -> Result<Buf> {
        let b = self.alloc(bytes)?;
        self.memset(b.p(), bytes)?;
        Ok(b)
    }
    pub fn memset(&self, p: Ptr, bytes: usize) -> Result<()> {
        ck(unsafe { cuMemsetD8Async(p.0, 0, bytes, self.stream) }, "memset")
    }
    pub fn htod_raw(&self, dst: Ptr, src: *const u8, bytes: usize) -> Result<()> {
        ck(unsafe { cuMemcpyHtoDAsync_v2(dst.0, src as *const c_void, bytes, self.stream) }, "htod")
    }
    pub fn dtoh_raw(&self, dst: *mut u8, src: Ptr, bytes: usize) -> Result<()> {
        ck(unsafe { cuMemcpyDtoHAsync_v2(dst as *mut c_void, src.0, bytes, self.stream) }, "dtoh")
    }
    /// Host->device copy on the copy stream (truly async only from pinned memory).
    pub fn htod_copy_stream(&self, dst: Ptr, src: *const u8, bytes: usize) -> Result<()> {
        ck(unsafe { cuMemcpyHtoDAsync_v2(dst.0, src as *const c_void, bytes, self.copy_stream) }, "htod (copy stream)")
    }
    pub fn upload<T: Copy>(&self, v: &[T]) -> Result<Buf> {
        let bytes = std::mem::size_of_val(v);
        let b = self.alloc(bytes)?;
        self.htod_raw(b.p(), v.as_ptr() as *const u8, bytes)?;
        self.sync()?; // the host slice may not outlive the async copy
        Ok(b)
    }
    pub fn upload_to<T: Copy>(&self, dst: Ptr, v: &[T]) -> Result<()> {
        self.htod_raw(dst, v.as_ptr() as *const u8, std::mem::size_of_val(v))?;
        self.sync()
    }
    pub fn download<T: Copy + Default>(&self, src: Ptr, n: usize) -> Result<Vec<T>> {
        let mut v = vec![T::default(); n];
        ck(unsafe { cuMemcpyDtoHAsync_v2(v.as_mut_ptr() as *mut c_void, src.0, n * std::mem::size_of::<T>(), self.stream) }, "dtoh")?;
        self.sync()?;
        Ok(v)
    }
    pub fn copy(&self, dst: Ptr, src: Ptr, bytes: usize) -> Result<()> {
        ck(unsafe { cuMemcpyDtoDAsync_v2(dst.0, src.0, bytes, self.stream) }, "dtod")
    }

    /// Pin a hot scratch window in L2 cache on sm_80+ GPUs (pass bytes = 0 to clear).
    pub fn set_l2_persist(&self, ptr: Ptr, bytes: usize, hit_ratio: f32) {
        if self.sm.0 < 8 {
            return;
        }
        unsafe {
            if bytes == 0 {
                let win = CUaccessPolicyWindow {
                    base_ptr: std::ptr::null_mut(),
                    num_bytes: 0,
                    hit_ratio: 0.0,
                    hit_prop: CU_ACCESS_PROPERTY_NORMAL,
                    miss_prop: CU_ACCESS_PROPERTY_NORMAL,
                    _pad: [0u8; 36],
                };
                let _ = cuStreamSetAttribute(self.stream, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &win as *const _ as *const c_void);
                return;
            }
            let mut dev = 0;
            if cuDeviceGet(&mut dev, 0) != 0 {
                return;
            }
            let mut max_l2 = 0i32;
            if cuDeviceGetAttribute(&mut max_l2, CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE, dev) != 0 || max_l2 <= 0 {
                return;
            }
            let persist = bytes.min(max_l2 as usize);
            let _ = cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, persist);
            let win = CUaccessPolicyWindow {
                base_ptr: ptr.0 as *mut c_void,
                num_bytes: persist,
                hit_ratio: hit_ratio.clamp(0.0, 1.0),
                hit_prop: CU_ACCESS_PROPERTY_PERSISTING,
                miss_prop: CU_ACCESS_PROPERTY_STREAMING,
                _pad: [0u8; 36],
            };
            let _ = cuStreamSetAttribute(self.stream, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &win as *const _ as *const c_void);
        }
    }
}

pub fn nvrtc_compile(src: &str, arch: &str) -> Result<Vec<u8>> {
    let inc = cuda_include_dir();
    let opts = [
        format!("--gpu-architecture={arch}"),
        "-std=c++17".into(),
        format!("-I{}", inc.display()),
        "-DNDEBUG".into(),
        "--extra-device-vectorization".into(),
        // cuda_fp8.hpp in CUDA 13 trips its own "double4 is deprecated" warning
        "-diag-suppress=1444".into(),
    ];
    let csrc = CString::new(src)?;
    let name = CString::new("llmrs_kernels.cu")?;
    let copts: Vec<CString> = opts.iter().map(|o| CString::new(o.as_str()).unwrap()).collect();
    let optp: Vec<*const std::ffi::c_char> = copts.iter().map(|c| c.as_ptr()).collect();
    unsafe {
        let mut prog = std::ptr::null_mut();
        if nvrtcCreateProgram(&mut prog, csrc.as_ptr(), name.as_ptr(), 0, std::ptr::null(), std::ptr::null()) != 0 {
            bail!("nvrtcCreateProgram failed");
        }
        let r = nvrtcCompileProgram(prog, optp.len() as i32, optp.as_ptr());
        let mut log_n = 0usize;
        nvrtcGetProgramLogSize(prog, &mut log_n);
        let mut log = vec![0u8; log_n.max(1)];
        nvrtcGetProgramLog(prog, log.as_mut_ptr() as *mut _);
        let log = String::from_utf8_lossy(&log[..log_n.saturating_sub(1)]).into_owned();
        if r != 0 {
            nvrtcDestroyProgram(&mut prog);
            bail!("NVRTC compile failed:\n{log}");
        }
        if log.contains("warning") && std::env::var_os("LLMRS_VERBOSE").is_some() {
            eprintln!("[llm-rs] nvrtc warnings:\n{log}");
        }
        let mut n = 0usize;
        nvrtcGetCUBINSize(prog, &mut n);
        let mut cubin = vec![0u8; n];
        nvrtcGetCUBIN(prog, cubin.as_mut_ptr() as *mut _);
        nvrtcDestroyProgram(&mut prog);
        Ok(cubin)
    }
}
