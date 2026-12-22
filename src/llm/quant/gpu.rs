//! GPU-accelerated GGML quantization via NVRTC CUDA kernels (`kernels_quant.cu`).
//! Keeps reusable device buffers so streaming multi-quant GGUF conversion uploads each tensor
//! chunk once and quantizes it to every requested `GType` directly on the GPU.
use crate::llm::gguf::GType;
use crate::ffi::*;
use crate::gpu::{ck, Buf, Gpu, Ptr, A};
use crate::err::Result;
use crate::{anyhow, bail};
use std::collections::HashMap;
use std::ffi::{c_void, CString};

const SRC: &str = include_str!("kernels_quant.cu");

fn kernel_names(src: &str) -> Vec<String> {
    src.lines()
        .filter_map(|l| l.trim_start().strip_prefix("KERNEL "))
        .filter_map(|r| r.split('(').next())
        .map(|s| s.trim().to_string())
        .collect()
}

pub struct GpuQuant {
    g: Gpu,
    funcs: HashMap<String, CUfunction>,
    d_src: Buf,
    d_dst: Buf,
    d_aux: Buf,
    uploaded_elems: usize,
}

impl GpuQuant {
    pub fn new() -> Result<Self> {
        let g = Gpu::new()?;
        let arch = format!("sm_{}{}", g.sm.0, g.sm.1);
        let (mut vmaj, mut vmin) = (0, 0);
        unsafe { nvrtcVersion(&mut vmaj, &mut vmin) };
        let mut h: u64 = 0xcbf29ce484222325;
        for b in SRC.bytes().chain(arch.bytes()).chain(format!("{vmaj}.{vmin}").bytes()) {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
        let dir = crate::gpu::cache_dir();
        let path = dir.join(format!("quant-{arch}-{h:016x}.cubin"));
        let cubin = match std::fs::read(&path) {
            Ok(c) => c,
            Err(_) => {
                let t = std::time::Instant::now();
                let c = crate::gpu::nvrtc_compile(SRC, &arch)?;
                eprintln!("[quant-gpu] compiled CUDA quant kernels for {arch} in {:.1}s", t.elapsed().as_secs_f32());
                let _ = std::fs::create_dir_all(&dir);
                let _ = std::fs::write(&path, &c);
                c
            }
        };
        let mut module = std::ptr::null_mut();
        ck(unsafe { cuModuleLoadData(&mut module, cubin.as_ptr() as *const c_void) }, "cuModuleLoadData(quant)")?;
        let mut funcs = HashMap::new();
        for name in kernel_names(SRC) {
            let c = CString::new(name.clone()).unwrap();
            let mut f = std::ptr::null_mut();
            ck(unsafe { cuModuleGetFunction(&mut f, module, c.as_ptr()) }, &format!("get {name}"))?;
            funcs.insert(name, f);
        }
        let d_src = g.alloc(4)?;
        let d_dst = g.alloc(4)?;
        let d_aux = g.alloc(4)?;
        eprintln!("[quant-gpu] using {} (sm_{}{})", g.name, g.sm.0, g.sm.1);
        Ok(Self { g, funcs, d_src, d_dst, d_aux, uploaded_elems: 0 })
    }

    fn ensure_src(&mut self, bytes: usize) -> Result<()> {
        if self.d_src.bytes < bytes {
            self.d_src = self.g.alloc(bytes.next_power_of_two().max(bytes))?;
        }
        Ok(())
    }

    fn ensure_dst(&mut self, bytes: usize) -> Result<()> {
        if self.d_dst.bytes < bytes {
            self.d_dst = self.g.alloc(bytes.next_power_of_two().max(bytes))?;
        }
        Ok(())
    }

    fn ensure_aux(&mut self, bytes: usize) -> Result<()> {
        if self.d_aux.bytes < bytes {
            self.d_aux = self.g.alloc(bytes.next_power_of_two().max(bytes))?;
        }
        Ok(())
    }

    fn launch(&self, name: &str, grid_x: u32, block_x: u32, args: &[A]) -> Result<()> {
        let f = *self.funcs.get(name).ok_or_else(|| anyhow!("missing quant kernel {name}"))?;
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
            unsafe { cuLaunchKernel(f, grid_x, 1, 1, block_x, 1, 1, 0, self.g.stream, ptrs.as_mut_ptr(), std::ptr::null_mut()) },
            name,
        )
    }

    /// Upload an f32 tensor (or row chunk) once to VRAM.
    pub fn upload_f32(&mut self, src: &[f32]) -> Result<()> {
        let bytes = std::mem::size_of_val(src);
        self.ensure_src(bytes)?;
        self.g.htod_raw(self.d_src.p(), src.as_ptr() as *const u8, bytes)?;
        self.g.sync()?;
        self.uploaded_elems = src.len();
        Ok(())
    }

    /// Quantize the currently uploaded f32 buffer to `ty` on the GPU and download the bytes.
    pub fn quantize_uploaded(&mut self, ty: GType) -> Result<Vec<u8>> {
        let n = self.uploaded_elems;
        if ty == GType::F32 {
            return self.g.download::<u8>(self.d_src.p(), n * 4);
        }
        let (bs, bb) = ty.block().ok_or_else(|| anyhow!("unsupported GPU quant type {ty:?}"))?;
        if n % bs != 0 {
            bail!("GPU quant {ty:?}: element count {n} not divisible by block size {bs}");
        }
        let n_blocks = n / bs;
        let out_bytes = n_blocks * bb;
        self.ensure_dst(out_bytes)?;

        let src_p: Ptr = self.d_src.p();
        let dst_p: Ptr = self.d_dst.p();
        match ty {
            GType::Q4K => {
                // 128 threads = 16 super-blocks per CTA
                let grid = n_blocks.div_ceil(16) as u32;
                self.launch("quant_q4_k", grid, 128, &[A::P(src_p), A::P(dst_p), A::L(n_blocks as i64)])?;
            }
            GType::LQ4_64 | GType::LQ4_64T => {
                // 128 threads = 16 super-blocks (512 weights each) per CTA
                let grid = n_blocks.div_ceil(16) as u32;
                self.launch("quant_lq4_64", grid, 128, &[A::P(src_p), A::P(dst_p), A::L(n_blocks as i64)])?;
            }
            GType::LQ3_64 | GType::LQ3_64T => {
                let grid = n_blocks.div_ceil(16) as u32;
                self.launch("quant_lq3_64", grid, 128, &[A::P(src_p), A::P(dst_p), A::L(n_blocks as i64)])?;
            }
            GType::Q5K => {
                let grid = n_blocks.div_ceil(16) as u32;
                self.launch("quant_q5_k", grid, 128, &[A::P(src_p), A::P(dst_p), A::L(n_blocks as i64)])?;
            }
            GType::Q6K => {
                // 128 threads = 8 super-blocks per CTA (16 threads/super-block)
                let grid = n_blocks.div_ceil(8) as u32;
                self.launch("quant_q6_k", grid, 128, &[A::P(src_p), A::P(dst_p), A::L(n_blocks as i64)])?;
            }
            GType::Q8_0 => {
                let grid = n_blocks.div_ceil(256) as u32;
                self.launch("quant_q8_0", grid, 256, &[A::P(src_p), A::P(dst_p), A::L(n_blocks as i64)])?;
            }
            GType::Q4_0 => {
                let grid = n_blocks.div_ceil(256) as u32;
                self.launch("quant_q4_0", grid, 256, &[A::P(src_p), A::P(dst_p), A::L(n_blocks as i64)])?;
            }
            GType::BF16 => {
                let grid = n.div_ceil(256) as u32;
                self.launch("quant_bf16", grid, 256, &[A::P(src_p), A::P(dst_p), A::L(n as i64)])?;
            }
            GType::F16 => {
                let grid = n.div_ceil(256) as u32;
                self.launch("quant_f16", grid, 256, &[A::P(src_p), A::P(dst_p), A::L(n as i64)])?;
            }
            other => bail!("GPU quantizer does not support {other:?}"),
        }
        self.g.download::<u8>(dst_p, out_bytes)
    }

    /// Convenience: upload + quantize one tensor.
    pub fn quantize_tensor(&mut self, src: &[f32], ty: GType) -> Result<Vec<u8>> {
        self.upload_f32(src)?;
        self.quantize_uploaded(ty)
    }

    /// Quantize a `[rows, cols]` f32 chunk into Basalt `NVFP4_PLANES` (type 45):
    /// returns `(codes [rows * cols / 2], tiled_scales [rows * cols / 16])`.
    /// Requires `rows % 128 == 0` and `cols % 64 == 0`.
    pub fn quantize_nvfp4_chunk(&mut self, src: &[f32], rows: usize, cols: usize, gs: f32) -> Result<(Vec<u8>, Vec<u8>)> {
        if rows % 128 != 0 || cols % 64 != 0 {
            bail!("quantize_nvfp4_chunk: shape [{rows}, {cols}] must be multiples of [128, 64]");
        }
        if src.len() != rows * cols {
            bail!("quantize_nvfp4_chunk: len {} != {} * {}", src.len(), rows, cols);
        }
        self.upload_f32(src)?;
        let code_bytes = rows * cols / 2;
        let scale_bytes = rows * cols / 16;
        self.ensure_dst(code_bytes)?;
        self.ensure_aux(scale_bytes)?;
        let groups = rows * (cols / 16);
        let grid = groups.div_ceil(128) as u32;
        self.launch(
            "quant_nvfp4_planes",
            grid,
            128,
            &[
                A::P(self.d_src.p()),
                A::P(self.d_dst.p()),
                A::P(self.d_aux.p()),
                A::L(rows as i64),
                A::L(cols as i64),
                A::F(gs),
            ],
        )?;
        let codes = self.g.download::<u8>(self.d_dst.p(), code_bytes)?;
        let scales = self.g.download::<u8>(self.d_aux.p(), scale_bytes)?;
        Ok((codes, scales))
    }

    /// Quantize a `[rows, cols]` f32 chunk into Basalt `F8_E4M3` (type 44) using per-row scales.
    pub fn quantize_f8_e4m3_chunk(&mut self, src: &[f32], rows: usize, cols: usize, row_scales: &[f32]) -> Result<Vec<u8>> {
        if src.len() != rows * cols || row_scales.len() != rows {
            bail!("quantize_f8_e4m3_chunk: shape mismatch");
        }
        self.upload_f32(src)?;
        let out_bytes = rows * cols;
        self.ensure_dst(out_bytes)?;
        let rs_bytes = std::mem::size_of_val(row_scales);
        self.ensure_aux(rs_bytes)?;
        self.g.htod_raw(self.d_aux.p(), row_scales.as_ptr() as *const u8, rs_bytes)?;
        let grid = out_bytes.div_ceil(256) as u32;
        self.launch(
            "quant_f8_e4m3_rows",
            grid,
            256,
            &[
                A::P(self.d_src.p()),
                A::P(self.d_dst.p()),
                A::P(self.d_aux.p()),
                A::L(rows as i64),
                A::L(cols as i64),
            ],
        )?;
        self.g.download::<u8>(self.d_dst.p(), out_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::quant::{dequantize_row, quantize_tensor};

    #[test]
    fn gpu_matches_cpu_all_types() {
        let mut gq = GpuQuant::new().expect("GpuQuant::new failed");
        // non-multiple-of-16 block count to exercise tail cta guards
        let n = 23 * 512;
        let mut s = 0xdead_beef_cafe_babeu64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
        };
        let mut x: Vec<f32> = (0..n).map(|_| (next() + next() + next()) * 0.05).collect();
        // all-zero super-block in the middle to exercise the q6_k zero guard
        x[5 * 256..6 * 256].fill(0.0);

        gq.upload_f32(&x).unwrap();
        for ty in [GType::Q4K, GType::LQ4_64, GType::LQ3_64, GType::Q5K, GType::Q6K, GType::Q8_0, GType::Q4_0, GType::BF16, GType::F16] {
            let cpu = quantize_tensor(&x, 1, n, ty);
            let gpu = gq.quantize_uploaded(ty).unwrap();
            assert_eq!(cpu.len(), gpu.len(), "{ty:?} byte len mismatch");
            let mut dc = vec![0.0f32; n];
            let mut dg = vec![0.0f32; n];
            dequantize_row(&cpu, &mut dc, ty);
            dequantize_row(&gpu, &mut dg, ty);
            let mut e_cg = 0.0f64;
            let mut e_c = 0.0f64;
            let mut e_g = 0.0f64;
            let mut x2 = 0.0f64;
            for i in 0..n {
                e_cg += ((dc[i] - dg[i]) as f64).powi(2);
                e_c += ((x[i] - dc[i]) as f64).powi(2);
                e_g += ((x[i] - dg[i]) as f64).powi(2);
                x2 += (x[i] as f64).powi(2);
            }
            let diff_rms = (e_cg / x2).sqrt();
            let cpu_rms = (e_c / x2).sqrt();
            let gpu_rms = (e_g / x2).sqrt();
            let exact_bytes = cpu.iter().zip(&gpu).filter(|(a, b)| a == b).count();
            eprintln!(
                "[quant-gpu test] {:4}: cpu_rmse={:.6} gpu_rmse={:.6} diff_rms={:.6} exact_bytes={}/{} ({:.2}%)",
                ty.name(),
                cpu_rms,
                gpu_rms,
                diff_rms,
                exact_bytes,
                cpu.len(),
                100.0 * exact_bytes as f64 / cpu.len() as f64,
            );
            assert!(
                (cpu_rms - gpu_rms).abs() < 1e-3,
                "{ty:?}: gpu quality diverged from cpu (cpu={cpu_rms}, gpu={gpu_rms}, diff={diff_rms})"
            );
            if matches!(ty, GType::Q8_0 | GType::Q4_0 | GType::BF16 | GType::F16) {
                assert!(diff_rms < 1e-4, "{ty:?}: expected near-exact match, got diff_rms={diff_rms}");
            }
        }
    }

    #[test]
    fn gpu_nvfp4_and_f8_e4m3_roundtrip() {
        fn ue4m3_cpu(c: u8) -> f32 {
            let e = (c >> 3) as i32;
            let m = (c & 7) as i32;
            if e == 0 {
                (m as f32) / 512.0
            } else {
                (1.0 + (m as f32) / 8.0) * 2.0f32.powi(e - 7)
            }
        }
        const E2M1: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];

        let mut gq = GpuQuant::new().expect("GpuQuant::new failed");
        let (rows, cols) = (256usize, 256usize);
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
        };
        let mut x: Vec<f32> = (0..rows * cols).map(|_| (next() + next() + next()) * 0.08).collect();
        // Zero row to test zero-row handling
        x[17 * cols..18 * cols].fill(0.0);

        let amax = x.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let gs = amax / (6.0 * 448.0);
        let (codes, scales) = gq.quantize_nvfp4_chunk(&x, rows, cols, gs).unwrap();
        assert_eq!(codes.len(), rows * cols / 2);
        assert_eq!(scales.len(), rows * cols / 16);
        assert!(scales.iter().all(|&c| c <= 126), "invalid UE4M3 scale code");

        // Dequantize using Basalt's 128x4 tiled scale layout
        let mut err2 = 0.0f64;
        let mut x2 = 0.0f64;
        for r in 0..rows {
            for c in 0..cols {
                let g = c / 16;
                let tile_off = ((r / 128) * (cols / 64) + (g / 4)) * 512
                    + (r % 32) * 16
                    + ((r % 128) / 32) * 4
                    + (g % 4);
                let sd = ue4m3_cpu(scales[tile_off]) * gs;
                let byte = codes[(r * cols + c) / 2];
                let nib = if c & 1 == 0 { byte & 0xF } else { byte >> 4 };
                let dec = E2M1[nib as usize] * sd;
                let orig = x[r * cols + c];
                err2 += ((orig - dec) as f64).powi(2);
                x2 += (orig as f64).powi(2);
            }
        }
        let nvfp4_rms = (err2 / x2).sqrt();
        eprintln!("[quant-gpu test] NVFP4_PLANES: rel_rmse={nvfp4_rms:.6}");
        assert!(nvfp4_rms < 0.09, "NVFP4 rel_rmse too high: {nvfp4_rms}");

        // Verify zero row decoded to exact 0.0
        for c in 0..cols {
            let g = c / 16;
            let r = 17;
            let tile_off = ((r / 128) * (cols / 64) + (g / 4)) * 512
                + (r % 32) * 16
                + ((r % 128) / 32) * 4
                + (g % 4);
            let sd = ue4m3_cpu(scales[tile_off]) * gs;
            let byte = codes[(r * cols + c) / 2];
            let nib = if c & 1 == 0 { byte & 0xF } else { byte >> 4 };
            assert_eq!(E2M1[nib as usize] * sd, 0.0);
        }

        // F8_E4M3 per-row test
        let row_scales: Vec<f32> = (0..rows)
            .map(|r| {
                let ra = x[r * cols..(r + 1) * cols].iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                if ra > 0.0 { ra / 448.0 } else { 1.0 }
            })
            .collect();
        let f8 = gq.quantize_f8_e4m3_chunk(&x, rows, cols, &row_scales).unwrap();
        assert_eq!(f8.len(), rows * cols);
        assert!(f8.iter().all(|&b| (b & 0x7F) != 0x7F && b != 0x80), "NaN or -0 in E4M3");
        let mut f8_err2 = 0.0f64;
        for r in 0..rows {
            for c in 0..cols {
                let b = f8[r * cols + c];
                let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
                let dec = sign * ue4m3_cpu(b & 0x7F) * row_scales[r];
                f8_err2 += ((x[r * cols + c] - dec) as f64).powi(2);
            }
        }
        let f8_rms = (f8_err2 / x2).sqrt();
        eprintln!("[quant-gpu test] F8_E4M3: rel_rmse={f8_rms:.6}");
        assert!(f8_rms < 0.04, "F8_E4M3 rel_rmse too high: {f8_rms}");
    }
}
