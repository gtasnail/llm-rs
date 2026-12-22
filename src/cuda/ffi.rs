//! Raw bindings to the NVIDIA libraries llm-rs uses: the CUDA driver API,
//! NVRTC (runtime kernel compilation) and cuBLAS. Only the handful of entry
//! points the engine needs are declared.
#![allow(non_camel_case_types, dead_code)]

use std::ffi::{c_char, c_int, c_uint, c_void};

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUdeviceptr = u64;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUmemoryPool = *mut c_void;

pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE: c_int = 108;
pub const CU_LIMIT_PERSISTING_L2_CACHE_SIZE: c_int = 6;
pub const CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW: c_int = 1;
pub const CU_ACCESS_PROPERTY_NORMAL: c_int = 0;
pub const CU_ACCESS_PROPERTY_STREAMING: c_int = 1;
pub const CU_ACCESS_PROPERTY_PERSISTING: c_int = 2;
pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;
pub const CU_MEMPOOL_ATTR_RELEASE_THRESHOLD: c_int = 4;
pub const CU_STREAM_NON_BLOCKING: c_uint = 1;
pub const CU_EVENT_DISABLE_TIMING: c_uint = 2;
pub const CU_MEMHOSTALLOC_PORTABLE: c_uint = 1;

#[repr(C)]
pub struct CUaccessPolicyWindow {
    pub base_ptr: *mut c_void,
    pub num_bytes: usize,
    pub hit_ratio: f32,
    pub hit_prop: c_int,
    pub miss_prop: c_int,
    pub _pad: [u8; 36],
}


unsafe extern "system" {
    pub fn cuInit(flags: c_uint) -> CUresult;
    pub fn cuGetErrorString(err: CUresult, s: *mut *const c_char) -> CUresult;
    pub fn cuDeviceGet(dev: *mut CUdevice, ordinal: c_int) -> CUresult;
    pub fn cuDeviceGetName(name: *mut c_char, len: c_int, dev: CUdevice) -> CUresult;
    pub fn cuDeviceGetAttribute(v: *mut c_int, attr: c_int, dev: CUdevice) -> CUresult;
    pub fn cuDevicePrimaryCtxRetain(ctx: *mut CUcontext, dev: CUdevice) -> CUresult;
    pub fn cuCtxSetCurrent(ctx: CUcontext) -> CUresult;
    pub fn cuCtxSetLimit(limit: c_int, value: usize) -> CUresult;
    pub fn cuCtxSynchronize() -> CUresult;
    pub fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> CUresult;
    pub fn cuMemAlloc_v2(ptr: *mut CUdeviceptr, bytes: usize) -> CUresult;
    pub fn cuMemFree_v2(ptr: CUdeviceptr) -> CUresult;
    pub fn cuMemAllocAsync(ptr: *mut CUdeviceptr, bytes: usize, s: CUstream) -> CUresult;
    pub fn cuMemFreeAsync(ptr: CUdeviceptr, s: CUstream) -> CUresult;
    pub fn cuDeviceGetDefaultMemPool(pool: *mut CUmemoryPool, dev: CUdevice) -> CUresult;
    pub fn cuMemPoolSetAttribute(pool: CUmemoryPool, attr: c_int, value: *mut c_void) -> CUresult;
    pub fn cuMemPoolTrimTo(pool: CUmemoryPool, min_keep: usize) -> CUresult;
    pub fn cuMemHostAlloc(pp: *mut *mut c_void, bytes: usize, flags: c_uint) -> CUresult;
    pub fn cuMemFreeHost(p: *mut c_void) -> CUresult;
    pub fn cuMemcpyHtoDAsync_v2(dst: CUdeviceptr, src: *const c_void, bytes: usize, s: CUstream) -> CUresult;
    pub fn cuMemcpyDtoHAsync_v2(dst: *mut c_void, src: CUdeviceptr, bytes: usize, s: CUstream) -> CUresult;
    pub fn cuMemcpyDtoDAsync_v2(dst: CUdeviceptr, src: CUdeviceptr, bytes: usize, s: CUstream) -> CUresult;
    pub fn cuMemsetD8Async(dst: CUdeviceptr, v: u8, n: usize, s: CUstream) -> CUresult;
    pub fn cuStreamCreate(s: *mut CUstream, flags: c_uint) -> CUresult;
    pub fn cuStreamSetAttribute(s: CUstream, attr: c_int, value: *const c_void) -> CUresult;
    pub fn cuStreamSynchronize(s: CUstream) -> CUresult;
    pub fn cuEventCreate(e: *mut CUevent, flags: c_uint) -> CUresult;
    pub fn cuStreamWaitEvent(s: CUstream, e: CUevent, flags: c_uint) -> CUresult;
    pub fn cuEventRecord(e: CUevent, s: CUstream) -> CUresult;
    pub fn cuEventSynchronize(e: CUevent) -> CUresult;
    pub fn cuEventElapsedTime_v2(ms: *mut f32, start: CUevent, end: CUevent) -> CUresult;
    pub fn cuModuleLoadData(m: *mut CUmodule, image: *const c_void) -> CUresult;
    pub fn cuModuleGetFunction(f: *mut CUfunction, m: CUmodule, name: *const c_char) -> CUresult;
    pub fn cuFuncSetAttribute(f: CUfunction, attr: c_int, value: c_int) -> CUresult;
    pub fn cuLaunchKernel(
        f: CUfunction,
        gx: c_uint, gy: c_uint, gz: c_uint,
        bx: c_uint, by: c_uint, bz: c_uint,
        smem: c_uint, s: CUstream,
        params: *mut *mut c_void, extra: *mut *mut c_void,
    ) -> CUresult;
}

pub type nvrtcResult = c_int;
pub type nvrtcProgram = *mut c_void;


unsafe extern "system" {
    pub fn nvrtcVersion(major: *mut c_int, minor: *mut c_int) -> nvrtcResult;
    pub fn nvrtcCreateProgram(
        p: *mut nvrtcProgram, src: *const c_char, name: *const c_char,
        n_headers: c_int, headers: *const *const c_char, include_names: *const *const c_char,
    ) -> nvrtcResult;
    pub fn nvrtcCompileProgram(p: nvrtcProgram, n_opts: c_int, opts: *const *const c_char) -> nvrtcResult;
    pub fn nvrtcGetProgramLogSize(p: nvrtcProgram, size: *mut usize) -> nvrtcResult;
    pub fn nvrtcGetProgramLog(p: nvrtcProgram, log: *mut c_char) -> nvrtcResult;
    pub fn nvrtcGetCUBINSize(p: nvrtcProgram, size: *mut usize) -> nvrtcResult;
    pub fn nvrtcGetCUBIN(p: nvrtcProgram, cubin: *mut c_char) -> nvrtcResult;
    pub fn nvrtcDestroyProgram(p: *mut nvrtcProgram) -> nvrtcResult;
}

pub type cublasStatus_t = c_int;
pub type cublasHandle_t = *mut c_void;

pub const CUBLAS_OP_N: c_int = 0;
pub const CUBLAS_OP_T: c_int = 1;
pub const CUDA_R_32F: c_int = 0;
pub const CUDA_R_16BF: c_int = 14;
pub const CUBLAS_COMPUTE_16F: c_int = 64;
pub const CUBLAS_COMPUTE_32F: c_int = 68;
pub const CUBLAS_GEMM_DEFAULT: c_int = -1;


unsafe extern "system" {
    pub fn cublasCreate_v2(h: *mut cublasHandle_t) -> cublasStatus_t;
    pub fn cublasSetStream_v2(h: cublasHandle_t, s: CUstream) -> cublasStatus_t;
    pub fn cublasSetWorkspace_v2(h: cublasHandle_t, ws: *mut c_void, bytes: usize) -> cublasStatus_t;
    pub fn cublasGemmEx(
        h: cublasHandle_t, transa: c_int, transb: c_int,
        m: c_int, n: c_int, k: c_int,
        alpha: *const c_void,
        a: *const c_void, atype: c_int, lda: c_int,
        b: *const c_void, btype: c_int, ldb: c_int,
        beta: *const c_void,
        c: *mut c_void, ctype: c_int, ldc: c_int,
        compute: c_int, algo: c_int,
    ) -> cublasStatus_t;
    pub fn cublasGemmStridedBatchedEx(
        h: cublasHandle_t, transa: c_int, transb: c_int,
        m: c_int, n: c_int, k: c_int,
        alpha: *const c_void,
        a: *const c_void, atype: c_int, lda: c_int, stride_a: i64,
        b: *const c_void, btype: c_int, ldb: c_int, stride_b: i64,
        beta: *const c_void,
        c: *mut c_void, ctype: c_int, ldc: c_int, stride_c: i64,
        batch: c_int, compute: c_int, algo: c_int,
    ) -> cublasStatus_t;
}

pub type cublasLtHandle_t = *mut c_void;
pub type cublasLtMatmulDesc_t = *mut c_void;
pub type cublasLtMatrixLayout_t = *mut c_void;
pub type cublasLtMatmulPreference_t = *mut c_void;

/// Opaque 64-byte algorithm blob filled in by the heuristic query.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct cublasLtMatmulAlgo_t {
    pub data: [u64; 8],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct cublasLtMatmulHeuristicResult_t {
    pub algo: cublasLtMatmulAlgo_t,
    pub workspace_size: usize,
    pub state: cublasStatus_t,
    pub waves_count: f32,
    pub reserved: [c_int; 4],
}

pub const CUDA_R_8F_E4M3: c_int = 28;
pub const CUBLASLT_MATMUL_DESC_TRANSA: c_int = 3;
pub const CUBLASLT_MATMUL_DESC_TRANSB: c_int = 4;
pub const CUBLASLT_MATMUL_DESC_EPILOGUE: c_int = 7;
pub const CUBLASLT_MATMUL_DESC_BIAS_POINTER: c_int = 8;
pub const CUBLASLT_MATMUL_DESC_A_SCALE_POINTER: c_int = 17;
pub const CUBLASLT_MATMUL_DESC_B_SCALE_POINTER: c_int = 18;
pub const CUBLASLT_MATMUL_DESC_FAST_ACCUM: c_int = 25;
pub const CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE: c_int = 26;
pub const CUBLASLT_MATMUL_DESC_A_SCALE_MODE: c_int = 31;
pub const CUBLASLT_MATMUL_DESC_B_SCALE_MODE: c_int = 32;
pub const CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F: c_int = 0;
pub const CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F: c_int = 3;
pub const CUBLASLT_EPILOGUE_DEFAULT: c_int = 1;
pub const CUBLASLT_EPILOGUE_GELU: c_int = 32;
pub const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: c_int = 1;

unsafe extern "system" {
    pub fn cublasLtCreate(h: *mut cublasLtHandle_t) -> cublasStatus_t;
    pub fn cublasLtMatmulDescCreate(d: *mut cublasLtMatmulDesc_t, compute: c_int, scale_type: c_int) -> cublasStatus_t;
    pub fn cublasLtMatmulDescDestroy(d: cublasLtMatmulDesc_t) -> cublasStatus_t;
    pub fn cublasLtMatmulDescSetAttribute(d: cublasLtMatmulDesc_t, attr: c_int, buf: *const c_void, size: usize) -> cublasStatus_t;
    pub fn cublasLtMatrixLayoutCreate(l: *mut cublasLtMatrixLayout_t, ty: c_int, rows: u64, cols: u64, ld: i64) -> cublasStatus_t;
    pub fn cublasLtMatrixLayoutDestroy(l: cublasLtMatrixLayout_t) -> cublasStatus_t;
    pub fn cublasLtMatmulPreferenceCreate(p: *mut cublasLtMatmulPreference_t) -> cublasStatus_t;
    pub fn cublasLtMatmulPreferenceSetAttribute(p: cublasLtMatmulPreference_t, attr: c_int, buf: *const c_void, size: usize) -> cublasStatus_t;
    pub fn cublasLtMatmulAlgoGetHeuristic(
        h: cublasLtHandle_t, d: cublasLtMatmulDesc_t,
        a: cublasLtMatrixLayout_t, b: cublasLtMatrixLayout_t, c: cublasLtMatrixLayout_t, dl: cublasLtMatrixLayout_t,
        pref: cublasLtMatmulPreference_t, requested: c_int,
        results: *mut cublasLtMatmulHeuristicResult_t, returned: *mut c_int,
    ) -> cublasStatus_t;
    pub fn cublasLtMatmul(
        h: cublasLtHandle_t, d: cublasLtMatmulDesc_t,
        alpha: *const c_void, a: *const c_void, al: cublasLtMatrixLayout_t,
        b: *const c_void, bl: cublasLtMatrixLayout_t,
        beta: *const c_void, c: *const c_void, cl: cublasLtMatrixLayout_t,
        dptr: *mut c_void, dl: cublasLtMatrixLayout_t,
        algo: *const cublasLtMatmulAlgo_t, ws: *mut c_void, ws_size: usize, s: CUstream,
    ) -> cublasStatus_t;
}

// NVML: device-wide memory usage including other processes (cuMemGetInfo under Windows WDDM
// only sees this process's view and over-reports free memory).
#[repr(C)]
#[derive(Default)]
pub struct nvmlMemory_t {
    pub total: u64,
    pub free: u64,
    pub used: u64,
}

unsafe extern "system" {
    pub fn nvmlInit_v2() -> c_int;
    pub fn nvmlDeviceGetHandleByIndex_v2(index: c_uint, device: *mut *mut c_void) -> c_int;
    pub fn nvmlDeviceGetMemoryInfo(device: *mut c_void, memory: *mut nvmlMemory_t) -> c_int;
    pub fn nvmlDeviceGetUtilizationRates(device: *mut c_void, util: *mut nvmlUtilization_t) -> c_int;
    pub fn nvmlDeviceGetTemperature(device: *mut c_void, sensor: c_int, temp: *mut c_uint) -> c_int;
}

#[repr(C)]
#[derive(Default)]
pub struct nvmlUtilization_t {
    pub gpu: c_uint,
    pub memory: c_uint,
}
