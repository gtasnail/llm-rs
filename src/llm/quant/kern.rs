//! The LLM kernels live in their own NVRTC module (cached as a cubin like the main set), plus a
//! private cuBLAS handle for the fp16 prefill GEMMs.
use crate::ffi::*;
use crate::gpu::{ck, Buf, Gpu, Ptr, A};
use crate::anyhow;
use crate::err::Result;
use std::collections::HashMap;
use std::ffi::{c_void, CString};

// exp/*.cu: experiments (drop one from this list to remove it)
const SRC: &str = concat!(
    include_str!("kernels_llm.cu"),
    include_str!("../exp/mega.cu"),
    include_str!("../exp/fuse.cu"),
    include_str!("../exp/q4b.cu"),
    include_str!("../exp/q4g.cu"),
    include_str!("../exp/q4h.cu")
);
pub const CUDA_R_16F: i32 = 2;

unsafe extern "system" {
    pub fn cuStreamBeginCapture_v2(s: CUstream, mode: i32) -> CUresult;
    pub fn cuStreamEndCapture(s: CUstream, graph: *mut *mut c_void) -> CUresult;
    pub fn cuGraphInstantiateWithFlags(exec: *mut *mut c_void, graph: *mut c_void, flags: u64) -> CUresult;
    pub fn cuGraphLaunch(exec: *mut c_void, s: CUstream) -> CUresult;
    pub fn cuGraphExecDestroy(exec: *mut c_void) -> CUresult;
    pub fn cuGraphDestroy(graph: *mut c_void) -> CUresult;
    pub fn cuMemHostGetDevicePointer_v2(dptr: *mut u64, p: *mut c_void, flags: u32) -> CUresult;
}
pub const CU_MEMHOSTALLOC_DEVICEMAP: u32 = 2;
pub const CU_MEMHOSTALLOC_WRITECOMBINED: u32 = 4;

pub struct Kern {
    funcs: HashMap<String, CUfunction>,
    blas: cublasHandle_t,
    _ws: Buf,
    debug: bool,
}

unsafe impl Send for Kern {}
unsafe impl Sync for Kern {}

fn names(src: &str) -> Vec<String> {
    src.lines()
        .filter_map(|l| l.trim_start().strip_prefix("KERNEL "))
        // `KERNEL __launch_bounds__(a, b) name(`
        .map(|r| if r.starts_with("__launch_bounds__") { r.split_once(") ").map_or(r, |x| x.1) } else { r })
        .filter_map(|r| r.split('(').next())
        .map(|s| s.trim().to_string())
        .collect()
}

impl Kern {
    pub fn new(g: &Gpu) -> Result<Kern> {
        let arch = if g.sm.0 == 12 {
            format!("sm_{}{}a", g.sm.0, g.sm.1)
        } else {
            format!("sm_{}{}", g.sm.0, g.sm.1)
        };
        let (mut vmaj, mut vmin) = (0, 0);
        unsafe { nvrtcVersion(&mut vmaj, &mut vmin) };
        let mut h: u64 = 0xcbf29ce484222325;
        for b in SRC.bytes().chain(arch.bytes()).chain(format!("{vmaj}.{vmin}").bytes()) {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
        let dir = crate::gpu::cache_dir();
        let path = dir.join(format!("llm-{arch}-{h:016x}.cubin"));
        let cubin = match std::fs::read(&path) {
            Ok(c) => c,
            Err(_) => {
                let t = std::time::Instant::now();
                let c = crate::gpu::nvrtc_compile(SRC, &arch)?;
                eprintln!("[llm] kernels compiled in {:.1}s", t.elapsed().as_secs_f32());
                let _ = std::fs::create_dir_all(&dir);
                let _ = std::fs::write(&path, &c);
                c
            }
        };
        let mut module = std::ptr::null_mut();
        ck(unsafe { cuModuleLoadData(&mut module, cubin.as_ptr() as *const c_void) }, "cuModuleLoadData(llm)")?;
        let mut funcs = HashMap::new();
        for name in names(SRC) {
            let c = CString::new(name.clone()).unwrap();
            let mut f = std::ptr::null_mut();
            ck(unsafe { cuModuleGetFunction(&mut f, module, c.as_ptr()) }, &format!("get {name}"))?;
            unsafe { cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 96 * 1024) };
            funcs.insert(name, f);
        }
        let mut blas = std::ptr::null_mut();
        unsafe {
            if cublasCreate_v2(&mut blas) != 0 {
                return Err(anyhow!("cublasCreate failed"));
            }
            cublasSetStream_v2(blas, g.stream);
        }
        let ws = g.alloc(32 << 20)?;
        unsafe { cublasSetWorkspace_v2(blas, ws.ptr.0 as *mut c_void, ws.bytes) };
        Ok(Kern { funcs, blas, _ws: ws, debug: std::env::var("LLMRS_DEBUG").map_or(false, |v| v == "2") })
    }

    /// A CUfunction attribute of a kernel (e.g. 4 = registers, 3 = local bytes, 1 = static smem).
    pub fn attr(&self, name: &str, attr: i32) -> i32 {
        unsafe extern "system" {
            fn cuFuncGetAttribute(v: *mut i32, attr: i32, f: CUfunction) -> CUresult;
        }
        let mut v = -1;
        if let Some(&f) = self.funcs.get(name) {
            unsafe { cuFuncGetAttribute(&mut v, attr, f) };
        }
        v
    }

    pub fn launch(&self, g: &Gpu, name: &str, grid: (u32, u32, u32), block: u32, smem: u32, args: &[A]) -> Result<()> {
        self.launch_on_stream(g.stream, name, grid, block, smem, args)
    }

    pub fn launch_on_stream(&self, stream: CUstream, name: &str, grid: (u32, u32, u32), block: u32, smem: u32, args: &[A]) -> Result<()> {
        let f = *self.funcs.get(name).ok_or_else(|| anyhow!("no kernel {name}"))?;
        let mut slots: Vec<u64> = args
            .iter()
            .map(|a| match *a {
                A::P(p) => p.0,
                A::I(i) => i as u32 as u64,
                A::F(f) => f.to_bits() as u64,
                A::L(l) => l as u64,
            })
            .collect();
        let mut ptrs: Vec<*mut c_void> = slots.iter_mut().map(|s| s as *mut u64 as *mut c_void).collect();
        ck(
            unsafe { cuLaunchKernel(f, grid.0, grid.1, grid.2, block, 1, 1, smem, stream, ptrs.as_mut_ptr(), std::ptr::null_mut()) },
            name,
        )?;
        if self.debug {
            let t = std::time::Instant::now();
            ck(unsafe { cuStreamSynchronize(stream) }, "cuStreamSynchronize")?;
            eprintln!("[llm dbg] {name} grid {grid:?} block {block}: {:.3} ms", t.elapsed().as_secs_f64() * 1e3);
        }
        Ok(())
    }

    /// Y[m, n] (ldc) = X[m, k] (fp16, row-major, lda) @ W[n, k]^T (fp16, row-major) * alpha + beta*Y.
    /// `c16` = fp16 output, else fp32.
    pub fn gemm_h(&self, m: usize, n: usize, k: usize, x: Ptr, lda: usize, w: Ptr, c: Ptr, ldc: usize, beta: f32, c16: bool) -> Result<()> {
        let use_16f = c16 && m >= 64 && std::env::var_os("LLMRS_FP32_ACC").is_none();
        let r = if use_16f {
            let alpha = crate::sys::f16::from_f32(1.0);
            let betah = crate::sys::f16::from_f32(beta);
            unsafe {
                cublasGemmEx(
                    self.blas, CUBLAS_OP_T, CUBLAS_OP_N, n as i32, m as i32, k as i32,
                    &alpha as *const crate::sys::f16 as *const c_void,
                    w.0 as *const c_void, CUDA_R_16F, k as i32,
                    x.0 as *const c_void, CUDA_R_16F, lda as i32,
                    &betah as *const crate::sys::f16 as *const c_void,
                    c.0 as *mut c_void, CUDA_R_16F, ldc as i32,
                    CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT,
                )
            }
        } else {
            let alpha = 1f32;
            unsafe {
                cublasGemmEx(
                    self.blas, CUBLAS_OP_T, CUBLAS_OP_N, n as i32, m as i32, k as i32,
                    &alpha as *const f32 as *const c_void,
                    w.0 as *const c_void, CUDA_R_16F, k as i32,
                    x.0 as *const c_void, CUDA_R_16F, lda as i32,
                    &beta as *const f32 as *const c_void,
                    c.0 as *mut c_void, if c16 { CUDA_R_16F } else { CUDA_R_32F }, ldc as i32,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT,
                )
            }
        };
        if r != 0 {
            return Err(anyhow!("cublasGemmEx (fp16 TN) status {r} (m {m} n {n} k {k})"));
        }
        Ok(())
    }

    /// Y[m, n] (ldc) = X[m, k] (fp16, row-major, lda) @ W_T[k, n] (fp16, row-major, ldb=n) + beta*Y.
    /// Used for transposed neuron-major `LQ4_64T` weights during batched Tensor Core prefill.
    pub fn gemm_h_nn(&self, m: usize, n: usize, k: usize, x: Ptr, lda: usize, wt: Ptr, c: Ptr, ldc: usize, beta: f32, c16: bool) -> Result<()> {
        let use_16f = c16 && m >= 64 && std::env::var_os("LLMRS_FP32_ACC").is_none();
        let r = if use_16f {
            let alpha = crate::sys::f16::from_f32(1.0);
            let betah = crate::sys::f16::from_f32(beta);
            unsafe {
                cublasGemmEx(
                    self.blas, CUBLAS_OP_N, CUBLAS_OP_N, n as i32, m as i32, k as i32,
                    &alpha as *const crate::sys::f16 as *const c_void,
                    wt.0 as *const c_void, CUDA_R_16F, n as i32,
                    x.0 as *const c_void, CUDA_R_16F, lda as i32,
                    &betah as *const crate::sys::f16 as *const c_void,
                    c.0 as *mut c_void, CUDA_R_16F, ldc as i32,
                    CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT,
                )
            }
        } else {
            let alpha = 1f32;
            unsafe {
                cublasGemmEx(
                    self.blas, CUBLAS_OP_N, CUBLAS_OP_N, n as i32, m as i32, k as i32,
                    &alpha as *const f32 as *const c_void,
                    wt.0 as *const c_void, CUDA_R_16F, n as i32,
                    x.0 as *const c_void, CUDA_R_16F, lda as i32,
                    &beta as *const f32 as *const c_void,
                    c.0 as *mut c_void, if c16 { CUDA_R_16F } else { CUDA_R_32F }, ldc as i32,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT,
                )
            }
        };
        if r != 0 {
            return Err(anyhow!("cublasGemmEx (fp16 NN) status {r} (m {m} n {n} k {k})"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    /// The kernel source compiles for sm_120a (NVRTC only, no GPU needed):
    /// `cargo test --release kernels_compile -- --ignored`
    #[test]
    #[ignore]
    fn kernels_compile() {
        let t = std::time::Instant::now();
        crate::gpu::nvrtc_compile(super::SRC, "sm_120a").unwrap();
        eprintln!("compiled in {:.1}s", t.elapsed().as_secs_f32());
    }
}
