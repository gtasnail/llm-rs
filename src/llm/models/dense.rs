//! Llama-family transformer on the GPU: weight upload (k-quants kept quantized), VRAM planning
//! (KV type, resident vs host-mapped layers), KV cache and the forward pass.
//!
//! Two execution paths share the same weights:
//! - rows <= 8 (decode / tiny prefill): fused dequant GEMVs on int8 activations (dp4a),
//!   split-K decode attention straight over the KV cache;
//! - rows > 8 (prefill chunks): weights dequantized to fp16 slabs + cuBLAS tensor-core GEMMs,
//!   causal flash attention (mma.sync fp16) over the cache.
use crate::llm::gguf::{GType, Gguf, TensorInfo};
use crate::llm::kern::*;
use crate::llm::KvType;
use crate::gpu::{ck, Buf, Event, Gpu, Ptr, A};
use crate::err::Result;
use crate::{anyhow, bail};
use std::ffi::c_void;

#[derive(Clone, Debug)]
pub struct Cfg {
    pub arch: String,
    pub d: usize,
    pub n_layer: usize,
    pub h: usize,
    pub hk: usize,
    pub hd: usize,
    /// the file's head dim: 64-dim heads (Qwen2.5-0.5B, draft models) are zero-padded to 128 at
    /// load (real dims first), so the 128-dim attention kernels run them unchanged
    pub hd_src: usize,
    pub ff: usize,
    pub eps: f32,
    /// Post-branch RMSNorm epsilon (Muse-Glimmer uses 1e-8; defaults to `eps`)
    pub post_norm_eps: f32,
    pub n_rot: usize,
    pub rope_mode: i32,
    pub rope_base: f32,
    pub inv_freq: Vec<f32>,
    pub mscale: f32,
    pub vocab: usize,
    pub ctx_train: usize,
    /// Embedding multiplier (sqrt(d) for Gemma / Gemma 2 / Gemma 3; 1.0 otherwise)
    pub embd_scale: f32,
    /// Scaleless RMSNorm on token embeddings (Muse-Glimmer)
    pub embd_norm: bool,
    /// GeGLU activation (Gemma family) instead of SwiGLU
    pub use_gelu: bool,
    /// Sliding window attention size (0 = full causal)
    pub sliding_window: usize,
    /// Per-layer sliding window mask (empty = all layers use `sliding_window`)
    pub swa_layers: Vec<bool>,
    /// Per-layer RoPE mask (empty = all layers rotate; false = NoPE)
    pub rope_layers: Vec<bool>,
    /// Final logit multiplier (Muse-Glimmer `output_multiplier`, 1.0 otherwise)
    pub logit_scale: f32,
    /// Final logit tanh softcapping (0.0 = off)
    pub final_logit_softcapping: f32,
}

impl Cfg {
    pub fn qd(&self) -> usize { self.h * self.hd }
    pub fn kvd(&self) -> usize { self.hk * self.hd }
    pub fn qkv(&self) -> usize { self.qd() + 2 * self.kvd() }
    /// attention scale: 1 / sqrt(the real head dim)
    pub fn attn_scale(&self) -> f32 { 1.0 / (self.hd_src as f32).sqrt() }
    pub fn layer_sw(&self, li: usize) -> usize {
        if self.swa_layers.get(li).copied().unwrap_or(true) { self.sliding_window } else { 0 }
    }
    pub fn layer_n_rot(&self, li: usize) -> usize {
        if self.rope_layers.get(li).copied().unwrap_or(true) { self.n_rot } else { 0 }
    }

    pub fn from_gguf(g: &Gguf, rope_scale: Option<f32>) -> Result<Cfg> {
        let arch = g.arch();
        let rope_mode = match arch.as_str() {
            "llama" | "mistral" | "mistral3" | "granite" | "internlm2" => 0,
            "qwen2" | "qwen3" | "phi3" | "phi4" | "gemma" | "gemma2" | "gemma3" | "stablelm" | "gptneox"
            | "starcoder2" | "command-r" | "olmo2" | "deepseek2" | "muse-glimmer" => 1,
            a => bail!("architecture '{a}' not supported yet"),
        };
        let is_gemma = matches!(arch.as_str(), "gemma" | "gemma2" | "gemma3");
        let is_mg = arch == "muse-glimmer";
        let sliding_window = g.au("attention.sliding_window").unwrap_or(0) as usize;
        let need = |k: &str| g.au(k).ok_or_else(|| anyhow!("GGUF missing {arch}.{k}"));
        let d = need("embedding_length")? as usize;
        let n_layer = need("block_count")? as usize;
        let h = need("attention.head_count")? as usize;
        let hk = g.au("attention.head_count_kv").unwrap_or(h as u64) as usize;
        let hd = g.au("attention.key_length").unwrap_or((d / h) as u64) as usize;
        let ff = need("feed_forward_length")? as usize;
        let eps = g.af("attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32;
        let post_norm_eps = g.af("attention.post_norm_rms_epsilon").map(|v| v as f32).unwrap_or(eps);
        let logit_scale = g.af("logit_scale").unwrap_or(1.0) as f32;
        let final_logit_softcapping = g.af("final_logit_softcapping").unwrap_or(0.0) as f32;
        let bool_arr = |k: &str| -> Vec<bool> {
            g.get(&format!("{arch}.{k}"))
                .and_then(|v| v.as_arr())
                .map(|a| a.iter().filter_map(|v| v.as_u64()).map(|v| v != 0).collect())
                .unwrap_or_default()
        };
        let mut swa_layers = bool_arr("attention.sliding_window_layers");
        if swa_layers.len() != n_layer {
            swa_layers = if is_mg { (0..n_layer).map(|i| i % 4 != 3).collect() } else { vec![] };
        }
        let mut rope_layers = bool_arr("rope.layers");
        if rope_layers.len() != n_layer {
            rope_layers = if is_mg { (0..n_layer).map(|i| i % 4 != 3).collect() } else { vec![] };
        }
        let n_rot = g.au("rope.dimension_count").unwrap_or(hd as u64) as usize;
        let rope_base = g.af("rope.freq_base").unwrap_or(10000.0) as f32;
        let ctx_train = g.au("context_length").unwrap_or(4096) as usize;
        let vocab = g
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_arr())
            .map(|a| a.len())
            .filter(|&n| n > 0)
            .or_else(|| g.tensor("token_embd.weight").map(|t| t.n_rows()))
            .unwrap_or(32000);
        if hd != 128 && hd != 64 {
            bail!("head dim {hd} not supported yet (64 and 128 are)");
        }
        // RoPE frequencies, with optional context-extension scaling folded in.
        let mut base = rope_base;
        let mut freq_scale = 1.0f32;
        let mut mscale = 1.0f32;
        let file_type = g.s(&format!("{arch}.rope.scaling.type")).unwrap_or("none").to_string();
        let file_factor = g.af("rope.scaling.factor").unwrap_or(1.0) as f32;
        let mut yarn = false;
        if file_type == "linear" && file_factor > 1.0 {
            freq_scale = 1.0 / file_factor;
        } else if file_type == "yarn" && file_factor > 1.0 {
            freq_scale = 1.0 / file_factor;
            yarn = true;
        }
        if let Some(s) = rope_scale {
            if s > 1.0 {
                // NTK-aware base scaling: works without fine-tuning for moderate factors.
                base *= s.powf(n_rot as f32 / (n_rot as f32 - 2.0));
            }
        }
        let half = n_rot / 2;
        let mut inv_freq = Vec::with_capacity(half);
        let orig_ctx = g.au("rope.scaling.original_context_length").unwrap_or(ctx_train as u64) as f32;
        // YaRN correction dims (llama.cpp ggml_rope_yarn_corr_dims, beta_fast 32, beta_slow 1)
        let corr = |nrot: f32| -> f32 {
            n_rot as f32 * (orig_ctx / (nrot * 2.0 * std::f32::consts::PI)).ln() / (2.0 * base.ln())
        };
        let (lo, hi) = (corr(32.0).floor().max(0.0), corr(1.0).ceil().min(n_rot as f32 - 1.0));
        for i in 0..half {
            let theta = base.powf(-2.0 * i as f32 / n_rot as f32);
            let f = if yarn {
                let y = ((i as f32) - lo) / (hi - lo).max(0.001);
                let ramp = 1.0 - y.clamp(0.0, 1.0);
                theta * (freq_scale * (1.0 - ramp) + ramp)
            } else {
                theta * freq_scale
            };
            inv_freq.push(f);
        }
        if yarn {
            mscale = 1.0 + 0.1 * (1.0 / freq_scale).ln();
        }
        let embd_scale = if is_gemma { (d as f32).sqrt() } else { 1.0 };
        // n_rot stays the file's (64): the padded dims past it are left unrotated (zeros)
        Ok(Cfg {
            arch, d, n_layer, h, hk, hd: 128, hd_src: hd, ff, eps, post_norm_eps, n_rot, rope_mode, rope_base: base,
            inv_freq, mscale, vocab, ctx_train, embd_scale, embd_norm: is_mg, use_gelu: is_gemma, sliding_window,
            swa_layers, rope_layers, logit_scale, final_logit_softcapping,
        })
    }
}

/// A weight matrix in GPU format: `n` rows of `k` values.
#[derive(Clone, Copy, Debug)]
pub struct Wt {
    pub p: Ptr,
    pub ty: i32,
    pub n: usize,
    pub k: usize,
}

pub fn row_bytes(ty: i32, k: usize) -> usize {
    match ty {
        0 => k / 256 * 144,
        1 => k / 256 * 176,
        2 => k / 256 * 216,
        3 => k / 32 * 36,
        5 | 6 => k / 512 * 272,
        9 | 10 => k / 512 * 208,
        _ => k / 32 * 20,
    }
}

/// GPU type id + size in GPU format for a 2-D GGUF/LLMRQ tensor.
pub fn gpu_format(t: &TensorInfo) -> Result<(i32, usize)> {
    let (k, n) = (t.row_len(), t.n_rows());
    let ty = match t.ty {
        GType::Q4K => 0,
        GType::Q5K => 1,
        GType::Q6K => 2,
        GType::Q8_0 | GType::F16 | GType::BF16 | GType::F32 => 3,
        GType::Q4_0 => 4,
        GType::LQ4_64 => 5,
        GType::LQ4_64T => 6,
        GType::LQ3_64 => 9,
        GType::LQ3_64T => 10,
        o => bail!("tensor {} has quant type {} which is not supported yet (Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, LQ4_64, LQ4_64T, LQ3_64, LQ3_64T, F16, BF16, F32 are)", t.name, o.name()),
    };
    let bs = if ty >= 5 { 512 } else if ty <= 2 { 256 } else { 32 };
    if k % bs != 0 {
        bail!("tensor {} row length {k} not a multiple of the block size {bs}", t.name);
    }
    Ok((ty, row_bytes(ty, k) * n))
}

/// How a layer matrix is padded for 64-dim heads: q/k/v get 64 zero ROWS after each head's 64,
/// attn_output gets 64 zero COLUMNS after each head's 64 (whole 32-value blocks, so only
/// block-32 types: Q8_0 / Q4_0 / floats).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Pad {
    None,
    Rows,
    Cols,
}

/// (GPU type, bytes, rows, row length) of a layer matrix after padding.
pub fn padded_format(cfg: &Cfg, t: &TensorInfo, pad: Pad) -> Result<(i32, usize, usize, usize)> {
    let (ty, bytes) = gpu_format(t)?;
    let (n, k) = (t.n_rows(), t.row_len());
    if cfg.hd_src == cfg.hd || pad == Pad::None {
        return Ok((ty, bytes, n, k));
    }
    if ty < 3 {
        bail!("tensor {}: 64-dim heads need a block-32 quant (Q8_0 / Q4_0 / F16), not a k-quant", t.name);
    }
    let r = cfg.hd / cfg.hd_src;
    Ok(match pad {
        Pad::Rows => (ty, bytes * r, n * r, k),
        _ => (ty, bytes * r, n, k * r),
    })
}

/// `convert`, then pad for 64-dim heads (see `Pad`); zero bytes are zero values in every type.
pub fn convert_padded(cfg: &Cfg, t: &TensorInfo, src: &[u8], out: &mut [u8], pad: Pad) -> Result<()> {
    if cfg.hd_src == cfg.hd || pad == Pad::None {
        return convert(t, src, out);
    }
    let (ty, bytes) = gpu_format(t)?;
    let mut tmp = vec![0u8; bytes];
    convert(t, src, &mut tmp)?;
    out.fill(0);
    let (hs, hd) = (cfg.hd_src, cfg.hd);
    let rb = row_bytes(ty, t.row_len());
    match pad {
        Pad::Rows => {
            // head j's rows -> rows j*hd .. j*hd+hs
            for (i, row) in tmp.chunks_exact(rb).enumerate() {
                let (j, r) = (i / hs, i % hs);
                let o = (j * hd + r) * rb;
                out[o..o + rb].copy_from_slice(row);
            }
        }
        _ => {
            // in each row: head j's hs values -> columns j*hd .. j*hd+hs (whole blocks)
            let blk = row_bytes(ty, 32);
            let (per_src, per_dst) = (hs / 32 * blk, hd / 32 * blk);
            let rb2 = rb * hd / hs;
            for (i, row) in tmp.chunks_exact(rb).enumerate() {
                for (j, head) in row.chunks_exact(per_src).enumerate() {
                    let o = i * rb2 + j * per_dst;
                    out[o..o + per_src].copy_from_slice(head);
                }
            }
        }
    }
    Ok(())
}

/// A draft model (`lean`) keeps its MLP and output matrices as Q4_0 (GPU type 4) instead of
/// Q8_0: ~45% less VRAM for slightly worse guesses (the big model checks every one anyway).
fn lean_format(lean: bool, pad: Pad, f: (i32, usize, usize, usize)) -> (i32, usize, usize, usize) {
    if lean && pad == Pad::None && f.0 == 3 {
        (4, f.1 / 36 * 20, f.2, f.3)
    } else {
        f
    }
}

/// GPU-format Q8_0 blocks (f16 d, 2 pad, 32 x i8) -> GPU-format Q4_0 blocks (f16 d, 2 pad,
/// 16 bytes: value j in the low nibble of byte j, value j+16 in the high one, (q - 8) * d).
fn q8_to_q4(src: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; src.len() / 36 * 20];
    for (b, o) in src.chunks_exact(36).zip(out.chunks_exact_mut(20)) {
        let d8 = f16_to_f32([b[0], b[1]]);
        let x: Vec<f32> = b[4..36].iter().map(|&q| q as i8 as f32 * d8).collect();
        // ggml: d = (the value with the largest magnitude) / -8
        let mx = x.iter().copied().fold(0f32, |m, v| if v.abs() > m.abs() { v } else { m });
        let d = mx / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        o[0..2].copy_from_slice(&crate::sys::f16::from_f32(d).to_le_bytes());
        for j in 0..16 {
            let q = |v: f32| ((v * id + 8.5) as i32).clamp(0, 15) as u8;
            o[4 + j] = q(x[j]) | (q(x[j + 16]) << 4);
        }
    }
    out
}

/// A bias vector padded like its matrix's rows.
fn pad_bias(cfg: &Cfg, v: &[f32]) -> Vec<f32> {
    if cfg.hd_src == cfg.hd {
        return v.to_vec();
    }
    let mut out = vec![0f32; v.len() / cfg.hd_src * cfg.hd];
    for (j, head) in v.chunks_exact(cfg.hd_src).enumerate() {
        out[j * cfg.hd..j * cfg.hd + cfg.hd_src].copy_from_slice(head);
    }
    out
}

fn f16_to_f32(b: [u8; 2]) -> f32 { crate::sys::f16::from_le_bytes(b).to_f32() }
fn bf16_to_f32(b: [u8; 2]) -> f32 { crate::sys::bf16::from_le_bytes(b).to_f32() }

/// Convert raw GGUF bytes to the GPU format into `out` (len = gpu size).
pub fn convert(t: &TensorInfo, src: &[u8], out: &mut [u8]) -> Result<()> {
    match t.ty {
        GType::Q4K | GType::Q5K | GType::LQ4_64 | GType::LQ4_64T | GType::LQ3_64 | GType::LQ3_64T => out.copy_from_slice(src),
        GType::Q6K => {
            for (i, b) in src.chunks_exact(210).enumerate() {
                let o = &mut out[i * 216..i * 216 + 216];
                o[..210].copy_from_slice(b);
                o[210..].fill(0);
            }
        }
        GType::Q8_0 => {
            for (i, b) in src.chunks_exact(34).enumerate() {
                let o = &mut out[i * 36..i * 36 + 36];
                o[0..2].copy_from_slice(&b[0..2]);
                o[2..4].fill(0);
                o[4..36].copy_from_slice(&b[2..34]);
            }
        }
        GType::Q4_0 => {
            for (i, b) in src.chunks_exact(18).enumerate() {
                let o = &mut out[i * 20..i * 20 + 20];
                o[0..2].copy_from_slice(&b[0..2]);
                o[2..4].fill(0);
                o[4..20].copy_from_slice(&b[2..18]);
            }
        }
        GType::F16 | GType::BF16 | GType::F32 => {
            // float matrices -> Q8_0 (per 32 absmax), so every matrix runs through the same kernels
            let n = t.n_elems() as usize;
            let get = |i: usize| -> f32 {
                match t.ty {
                    GType::F16 => f16_to_f32([src[2 * i], src[2 * i + 1]]),
                    GType::BF16 => bf16_to_f32([src[2 * i], src[2 * i + 1]]),
                    _ => f32::from_le_bytes(src[4 * i..4 * i + 4].try_into().unwrap()),
                }
            };
            for b in 0..n / 32 {
                let v: Vec<f32> = (0..32).map(|j| get(b * 32 + j)).collect();
                let a = v.iter().fold(0f32, |m, x| m.max(x.abs()));
                let d = a / 127.0;
                let id = if d > 0.0 { 1.0 / d } else { 0.0 };
                let o = &mut out[b * 36..b * 36 + 36];
                o[0..2].copy_from_slice(&crate::sys::f16::from_f32(d).to_le_bytes());
                o[2..4].fill(0);
                for j in 0..32 {
                    o[4 + j] = (v[j] * id).round().clamp(-127.0, 127.0) as i8 as u8;
                }
            }
        }
        _ => bail!("unsupported"),
    }
    Ok(())
}

/// 1-D float tensor (norm weights) as f32.
fn vec_f32(g: &Gguf, t: &TensorInfo) -> Result<Vec<f32>> {
    let src = g.data(t);
    Ok(match t.ty {
        GType::F32 => src.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
        GType::F16 => src.chunks_exact(2).map(|c| f16_to_f32([c[0], c[1]])).collect(),
        GType::BF16 => src.chunks_exact(2).map(|c| bf16_to_f32([c[0], c[1]])).collect(),
        o => bail!("norm tensor {} has type {}", t.name, o.name()),
    })
}

/// Page-locked host memory mapped into the GPU address space (zero-copy weights).
pub struct HostMap {
    pub ptr: *mut u8,
    pub dev: u64,
    pub bytes: usize,
}
unsafe impl Send for HostMap {}
unsafe impl Sync for HostMap {}
impl HostMap {
    pub fn new(bytes: usize) -> Result<HostMap> {
        let mut p = std::ptr::null_mut();
        ck(unsafe { crate::ffi::cuMemHostAlloc(&mut p, bytes.max(4096), crate::ffi::CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_WRITECOMBINED) }, "cuMemHostAlloc(mapped)")?;
        let mut d = 0u64;
        ck(unsafe { cuMemHostGetDevicePointer_v2(&mut d, p, 0) }, "cuMemHostGetDevicePointer")?;
        Ok(HostMap { ptr: p as *mut u8, dev: d, bytes })
    }
}
impl Drop for HostMap {
    fn drop(&mut self) { unsafe { crate::ffi::cuMemFreeHost(self.ptr as *mut c_void) }; }
}

/// Plain (non-pool) device allocation: dropping it returns the VRAM to the driver at once (the
/// stream-ordered pool would keep it cached), which the elastic KV cache / layer demotion needs.
pub struct DevMem {
    p: u64,
    pub bytes: usize,
}
unsafe impl Send for DevMem {}
unsafe impl Sync for DevMem {}
impl DevMem {
    pub fn new(bytes: usize) -> Result<DevMem> {
        let mut p = 0u64;
        ck(unsafe { crate::ffi::cuMemAlloc_v2(&mut p, bytes.max(256)) }, &format!("cuMemAlloc {} MB", bytes >> 20))?;
        Ok(DevMem { p, bytes })
    }
    pub fn p(&self) -> Ptr { Ptr(self.p) }
}
impl Drop for DevMem {
    fn drop(&mut self) { unsafe { crate::ffi::cuMemFree_v2(self.p) }; }
}

#[derive(Clone, Copy)]
pub struct Layer {
    pub attn_norm: Ptr,
    pub attn_post_norm: Ptr,
    pub ffn_norm: Ptr,
    pub ffn_post_norm: Ptr,
    /// optional per-head Q/K RMSNorm weights (Qwen3 / Gemma 3 / OLMo 2 / Muse-Glimmer)
    pub q_norm: Ptr,
    pub k_norm: Ptr,
    /// q|k|v bias (Qwen2), fp32 [qkv]; NULL = none
    pub bqkv: Ptr,
    /// weights; `p` is the byte offset inside the layer blob (`Model::at` makes it absolute)
    pub q: Wt,
    pub k: Wt,
    pub v: Wt,
    pub attn_gate: Option<Wt>,
    pub o: Wt,
    pub gate: Wt,
    pub up: Wt,
    pub down: Wt,
    /// blob size in bytes
    pub bytes: usize,
    /// offset of the blob in pinned RAM; usize::MAX = no host copy (the layer is never demoted)
    pub host_off: usize,
}

pub struct Kv {
    /// quantized cache (int8 or int4 values + fp16 scale per 32)
    pub q8: bool,
    /// 4-bit values (with `q8`)
    pub q4: bool,
    /// maximum context (positions)
    pub ctx: usize,
    /// positions currently allocated for full-attention layers; grows and shrinks with `Model::fit`
    pub cap: usize,
    /// fixed ring-buffer capacity for sliding-window layers (0 = disabled, all layers use `cap`)
    pub swa_ring: usize,
    /// per layer: (k, v) data and (k, v) scales (q8 only)
    pub k: Vec<DevMem>,
    pub v: Vec<DevMem>,
    pub ks: Vec<DevMem>,
    pub vs: Vec<DevMem>,
}

/// prefill rows per forward; 512 keeps the activation scratch ~250 MB smaller than 1024 for a
/// 24B (VRAM that holds layers instead) at a small prefill cost
pub const CHUNK_MAX: usize = 512;
pub const DEQ_BYTES: usize = 64 << 20;
const DEC_SPLITS: usize = 64;
/// KV capacity granularity (positions)
pub const KV_STEP: usize = 256;
/// cuBLAS / driver allocations that appear lazily
const RESERVE: usize = 96 << 20;

pub struct Scratch {
    pub chunk: usize,
    ids: Buf,
    pub x: Buf,
    hn: Buf,
    qkvh: Buf,
    qh: Buf,
    gu: Buf,
    deq: Buf,
    deq_bytes: usize,
    /// fp16 K|V of the q8 cache for prefill attention, sized with the KV capacity
    kvdeq: Option<DevMem>,
    xq: Buf,
    xd: Buf,
    xs: Buf,
    y: Buf,
    qf: Buf,
    agate: Buf,
    h_buf: Buf,
    act_idx: Buf,
    act_val: Buf,
    d_rms: Buf,
    d_cnt: Buf,
    post_tmp: Buf,
    part: Buf,
    pub dpos: Buf,
    pub logits: Buf,
    inv_freq: Buf,
}

pub struct Model {
    pub cfg: Cfg,
    pub layers: Vec<Layer>,
    /// VRAM blob of each resident layer; None = streamed from pinned RAM every forward.
    /// Streamed layers are always a suffix of the stack.
    dev: Vec<Option<DevMem>>,
    pub embd: Wt,
    pub out_norm: Ptr,
    pub output: Wt,
    pub kv: Kv,
    pub s: Scratch,
    pub sparse: f32,
    thresh_mul: f32,
    _vram: Vec<Buf>,
    _host: Option<HostMap>,
    host_ptr: usize,
    slots: Vec<DevMem>,
    ev_copy: Vec<Event>,
    ev_done: Vec<Event>,
    pub weight_bytes: usize,
    graph: Option<GraphExec>,
    verify_graphs: std::collections::HashMap<(usize, bool, u64, u64), GraphExec>,
    /// scratch + output head + norms + fixed SWA ring KV
    fixed_bytes: usize,
    /// KV bytes per position over full-attention layers (incl. prefill dequant buffer)
    kv_tok: usize,
    /// fixed ring-buffer KV bytes over sliding-window layers
    swa_kv_bytes: usize,
    /// number of full-attention (non-ring) layers
    n_full_kv: usize,
    headroom: usize,
    max_layer: usize,
    /// demotable layers in demotion order (evenly spread through the stack, so each PCIe copy
    /// overlaps with the compute of resident layers); promotion goes in reverse
    order: Vec<usize>,
    /// the first two streamed layers of the next forward are already being copied
    prefetched: std::sync::atomic::AtomicBool,
    copy_stream: usize,
}

impl Drop for Model {
    fn drop(&mut self) {
        // layer copies may still be in flight into the streaming slots
        unsafe { crate::ffi::cuStreamSynchronize(self.copy_stream as crate::ffi::CUstream) };
    }
}

/// `k` layer indices of `0..n` spread evenly (van der Corput order: n/2, n/4, 3n/4, ...).
fn spread_order(n: usize, k: usize) -> Vec<usize> {
    let mut out = vec![];
    let mut seen = vec![false; n];
    let mut i = 1u32;
    while out.len() < k && i < (1 << 16) {
        let (mut x, mut f, mut j) = (0f64, 0.5f64, i);
        while j > 0 {
            if j & 1 == 1 {
                x += f;
            }
            f *= 0.5;
            j >>= 1;
        }
        let l = ((x * n as f64) as usize).min(n - 1);
        if !seen[l] {
            seen[l] = true;
            out.push(l);
        }
        i += 1;
    }
    for l in (0..n).rev() {
        if out.len() >= k {
            break;
        }
        if !seen[l] {
            seen[l] = true;
            out.push(l);
        }
    }
    out
}

/// Instantiated CUDA graph (decode step).
pub struct GraphExec(*mut c_void);
unsafe impl Send for GraphExec {}
unsafe impl Sync for GraphExec {}
impl Drop for GraphExec {
    fn drop(&mut self) { unsafe { cuGraphExecDestroy(self.0) }; }
}

impl Model {
    pub fn load(g: &Gpu, gg: &Gguf, cfg: Cfg, ctx: usize, kv: KvType, lean: bool, sparse_req: Option<f32>, progress: &mut dyn FnMut(f32)) -> Result<Model> {
        let n_layer = cfg.n_layer;
        let is_llmrq = gg.u("llmrq.version").is_some();
        let sparse = sparse_req
            .or_else(|| gg.f("llmrq.sparse_default").map(|v| v as f32))
            .unwrap_or(0.0)
            .clamp(0.0, 0.85);
        let thresh_mul = if sparse <= 0.0 { 0.0 } else { 0.72 * sparse.powf(1.45) };
        let names = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"];
        let pads = [Pad::Rows, Pad::Rows, Pad::Rows, Pad::Cols, Pad::None, Pad::None, Pad::None];
        let tens = |n: &str| gg.tensor(n).ok_or_else(|| anyhow!("GGUF missing tensor {n}"));
        let mut has_attn_gate = false;
        let mut has_sparse_down = false;
        // sizes (each tensor padded to 256 B inside a layer blob)
        let mut layer_bytes = vec![0usize; n_layer];
        for (l, lb) in layer_bytes.iter_mut().enumerate() {
            for (n, pad) in names.iter().zip(pads) {
                let t = tens(&format!("blk.{l}.{n}.weight"))?;
                if *n == "ffn_down" && matches!(t.ty, GType::LQ4_64T | GType::LQ3_64T) {
                    has_sparse_down = true;
                }
                *lb += lean_format(lean, pad, padded_format(&cfg, t, pad)?).1.div_ceil(256) * 256;
            }
            if let Some(t) = gg.tensor(&format!("blk.{l}.attn_gate.weight")) {
                has_attn_gate = true;
                *lb += lean_format(lean, Pad::Rows, padded_format(&cfg, t, Pad::Rows)?).1.div_ceil(256) * 256;
            }
        }
        let embd_t = tens("token_embd.weight")?;
        let out_t = gg.tensor("output.weight").unwrap_or(embd_t);
        let out_fmt = lean_format(lean, Pad::None, { let (t, b) = gpu_format(out_t)?; (t, b, out_t.n_rows(), out_t.row_len()) });
        let out_bytes = out_fmt.1;
        let embd_bytes = gpu_format(embd_t)?.1;
        let kvd = cfg.kvd();
        let max_df = cfg.d.max(cfg.ff);
        let gu_row_bytes = (2 * cfg.ff * 2).max(cfg.d * 4).max(cfg.qd() * 2);
        let nsplit = DEC_SPLITS;
        let mb = 16usize;
        let sparse_scratch = if has_sparse_down {
            mb * cfg.ff * 4 + cfg.ff * 4 + mb * cfg.ff * 4 + mb * cfg.d * 4 + 128
        } else {
            1024
        };
        let agate_bytes = if has_attn_gate { mb * cfg.qd() * 4 } else { 256 };
        let y_bytes = (mb * cfg.qkv().max(2 * cfg.ff)).max(8 * cfg.vocab) * 4;
        let fixed_scratch = mb * (max_df + max_df / 4 + cfg.qd() * 4)
            + y_bytes
            + agate_bytes
            + sparse_scratch
            + mb * cfg.h * nsplit * (cfg.hd + 2) * 4
            + cfg.vocab * 4;
        let per_tok_scratch = cfg.d * 4 + max_df * 2 + cfg.qkv() * 2 + cfg.qd() * 2 + gu_row_bytes;
        let all_layers: usize = layer_bytes.iter().sum();
        let max_layer = layer_bytes.iter().copied().max().unwrap_or(0);
        // VRAM left free for Windows and other apps (below it, WDDM pages VRAM to RAM and
        // everything crawls); LLMRS_HEADROOM_GB overrides
        let default_headroom = if is_llmrq { 0.20 } else { 1.0 };
        let headroom = ["LLMRS_HEADROOM_GB"]
            .iter()
            .find_map(|k| std::env::var(k).ok().and_then(|v| v.parse::<f64>().ok()))
            .unwrap_or(default_headroom);
        let headroom = (headroom * (1u64 << 30) as f64) as usize;
        let (free0, total) = g.mem_info();
        let swa_layout = |ch: usize| {
            let n_swa = if cfg.sliding_window > 0 && ctx > cfg.sliding_window + ch {
                (0..n_layer).filter(|&l| cfg.layer_sw(l) > 0).count()
            } else {
                0
            };
            let swa_ring = if n_swa > 0 { (cfg.sliding_window + ch).div_ceil(64) * 64 } else { 0 };
            let n_full_kv = n_layer - n_swa;
            let kv_tok_f16 = n_full_kv * 2 * kvd * 2 + if swa_ring > 0 { kvd * 4 } else { 0 };
            let kv_tok_q8 = n_full_kv * 2 * (kvd + kvd / 32 * 2) + kvd * 4;
            let kv_tok_q4 = n_full_kv * 2 * (kvd / 2 + kvd / 32 * 2) + kvd * 4;
            let swa_b = |q8: bool, q4: bool| -> usize {
                if n_swa == 0 { return 0; }
                let per = if q4 { swa_ring * kvd / 2 + swa_ring * kvd / 32 * 2 }
                    else if q8 { swa_ring * kvd + swa_ring * kvd / 32 * 2 }
                    else { swa_ring * kvd * 2 };
                n_swa * 2 * per
            };
            (n_swa, swa_ring, n_full_kv, kv_tok_f16, kv_tok_q8, kv_tok_q4, swa_b(false, false), swa_b(true, false), swa_b(true, true))
        };
        let env_chunk = std::env::var("LLMRS_PREFILL_CHUNK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|c| c.clamp(64, 1024));
        let (chunk, deq_bytes) = if let Some(ch) = env_chunk {
            let db = if lean {
                DEQ_BYTES.min((cfg.ff * cfg.d * 2).next_multiple_of(1 << 20))
            } else if is_llmrq {
                32 << 20
            } else {
                DEQ_BYTES
            };
            (ch, db)
        } else if lean {
            (256, DEQ_BYTES.min((cfg.ff * cfg.d * 2).next_multiple_of(1 << 20)))
        } else if is_llmrq {
            let candidates = [(1024usize, 32usize << 20), (512, 32 << 20), (512, 16 << 20), (256, 16 << 20)];
            candidates
                .iter()
                .copied()
                .find(|&(ch, db)| {
                    let (_, _, _, kt_f16, kt_q8, kt_q4, sw_f16, sw_q8, sw_q4) = swa_layout(ch);
                    let (kt, sw_b) = match kv {
                        KvType::F16 => (kt_f16, sw_f16),
                        KvType::Q8 => (kt_q8, sw_q8),
                        KvType::Q4 | KvType::Auto => (kt_q4, sw_q4),
                    };
                    let sc = ch * per_tok_scratch + db + fixed_scratch;
                    all_layers + sw_b + ctx * kt + sc + out_bytes + RESERVE + headroom <= free0
                })
                .unwrap_or((256, 16 << 20))
        } else {
            (CHUNK_MAX, DEQ_BYTES)
        };
        let (n_swa, swa_ring, n_full_kv, kv_tok_f16, kv_tok_q8, kv_tok_q4, swa_f16, swa_q8, swa_q4) = swa_layout(chunk);
        let scratch = chunk * per_tok_scratch + deq_bytes + fixed_scratch;
        let fits_all = |kt: usize, swa_b: usize| all_layers + swa_b + ctx * kt + scratch + out_bytes + RESERVE + headroom <= free0;
        let (kv_q8, kv_q4) = match kv {
            KvType::F16 => (false, false),
            KvType::Q8 => (true, false),
            KvType::Q4 => (true, true),
            KvType::Auto => {
                if !is_llmrq && fits_all(kv_tok_f16, swa_f16) {
                    (false, false)
                } else if fits_all(kv_tok_q8, swa_q8) {
                    (true, false)
                } else {
                    (true, true)
                }
            }
        };
        let kv_tok = if kv_q4 { kv_tok_q4 } else if kv_q8 { kv_tok_q8 } else { kv_tok_f16 };
        let swa_kv_bytes = if kv_q4 { swa_q4 } else if kv_q8 { swa_q8 } else { swa_f16 };

        // 1) fixed allocations (scratch, output head), then measure what is really free
        let mut vram: Vec<Buf> = vec![];
        let s = Scratch {
            chunk,
            ids: g.alloc(chunk * 4)?,
            x: g.alloc(chunk * cfg.d * 4)?,
            hn: g.alloc(chunk * max_df * 2)?,
            qkvh: g.alloc(chunk * cfg.qkv() * 2)?,
            qh: g.alloc(chunk * cfg.qd() * 2)?,
            gu: g.alloc(chunk * gu_row_bytes)?,
            deq: g.alloc(deq_bytes)?,
            deq_bytes,
            kvdeq: None,
            xq: g.alloc(mb * max_df)?,
            xd: g.alloc(mb * max_df / 32 * 4)?,
            xs: g.alloc(mb * max_df / 32 * 4)?,
            y: g.alloc(y_bytes)?,
            qf: g.alloc(mb * cfg.qd() * 4)?,
            agate: g.alloc(agate_bytes)?,
            h_buf: g.alloc(if has_sparse_down { mb * cfg.ff * 4 } else { 256 })?,
            act_idx: g.alloc(if has_sparse_down { cfg.ff * 4 } else { 256 })?,
            act_val: g.alloc(if has_sparse_down { mb * cfg.ff * 4 } else { 256 })?,
            d_rms: g.zeros(mb * 4)?,
            d_cnt: g.zeros(4)?,
            post_tmp: g.zeros(if has_sparse_down { mb * cfg.d * 4 } else { 256 })?,
            part: g.alloc(mb * cfg.h * nsplit * (cfg.hd + 2) * 4)?,
            dpos: g.alloc(256)?,
            logits: g.alloc(cfg.vocab * 4)?,
            inv_freq: g.upload(&cfg.inv_freq)?,
        };
        let total_bytes = all_layers + out_bytes + embd_bytes;
        let mut done = 0usize;
        let mut stage: Vec<u8> = vec![];
        let output = {
            let (ty, bytes, _, _) = out_fmt;
            let b = g.alloc(bytes)?;
            let (_, b0) = gpu_format(out_t)?;
            stage.resize(b0, 0);
            convert(out_t, gg.data(out_t), &mut stage)?;
            if ty == 4 && out_t.ty != GType::Q4_0 {
                stage = q8_to_q4(&stage);
            }
            g.htod_raw(b.p(), stage.as_ptr(), bytes)?;
            let p = b.p();
            vram.push(b);
            done += bytes;
            progress(done as f32 / total_bytes as f32);
            Wt { p, ty, n: out_t.n_rows(), k: out_t.row_len() }
        };
        let upload_vec = |v: &[f32], vram: &mut Vec<Buf>| -> Result<Ptr> {
            let b = g.upload(v)?;
            let p = b.p();
            vram.push(b);
            Ok(p)
        };
        let out_norm = upload_vec(&vec_f32(gg, tens("output_norm.weight")?)?, &mut vram)?;
        g.sync()?;
        let fixed_bytes = scratch + out_bytes + (2 * n_layer + 1) * cfg.d * 4 + swa_kv_bytes;
        let (free1, _) = g.mem_info();
        let avail = free1.saturating_sub(headroom + RESERVE + (2 * n_layer) * cfg.d * 4 + swa_kv_bytes);

        // 2) plan: KV capacity to start with, which layers get a pinned-RAM copy (can be
        //    demoted when the context grows), which are resident now
        let full = all_layers + ctx * kv_tok;
        let cap0 = if lean {
            KV_STEP.min(ctx)
        } else if full <= avail {
            ctx
        } else {
            let room = avail.saturating_sub(all_layers) / kv_tok.max(1);
            (room / KV_STEP * KV_STEP).max(KV_STEP).min(ctx)
        };
        let n_spill = if full <= avail {
            0
        } else {
            let over = full - avail + 2 * max_layer;
            let (mut n, mut freed) = (0, 0);
            while n < n_layer && freed < over {
                freed += layer_bytes[n_layer - 1 - n];
                n += 1;
            }
            (n + 2).min(n_layer)
        };
        let order = spread_order(n_layer, n_spill);
        let mut is_spill = vec![false; n_layer];
        for &l in &order {
            is_spill[l] = true;
        }
        let mut n_demote = 0;
        let need = |nd: usize| all_layers - order[..nd].iter().map(|&l| layer_bytes[l]).sum::<usize>() + cap0 * kv_tok + if nd > 0 { 2 * max_layer } else { 0 };
        while n_demote < n_spill && need(n_demote) > avail {
            n_demote += 1;
        }
        let mut demoted0 = vec![false; n_layer];
        for &l in &order[..n_demote] {
            demoted0[l] = true;
        }
        let resident = n_layer - n_demote;
        let swa_note = if swa_ring > 0 {
            format!(", SWA ring {} ({} layers, {:.0} MB fixed)", swa_ring, n_swa, swa_kv_bytes as f64 / 1e6)
        } else {
            String::new()
        };
        eprintln!(
            "[llm] VRAM free {:.2} / {:.2} GB at start, {:.2} GB after scratch; headroom {:.1} GB; weights {:.2} GB; KV {} {:.1} KB/token{swa_note}, ctx {} (capacity now {}); {} / {} layers resident, {} demotable",
            free0 as f64 / 1e9, total as f64 / 1e9, free1 as f64 / 1e9, headroom as f64 / 1e9, all_layers as f64 / 1e9,
            if kv_q4 { "q4" } else if kv_q8 { "q8" } else { "f16" }, kv_tok as f64 / 1024.0, ctx, cap0, resident, n_layer, n_spill
        );

        // 3) layers
        let host_bytes: usize = order.iter().map(|&l| layer_bytes[l]).sum::<usize>() + embd_bytes + 4096;
        let host = HostMap::new(host_bytes)?;
        let mut host_off = 0usize;
        let mut layers = Vec::with_capacity(n_layer);
        let mut dev = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let spill = is_spill[l];
            let blob: &mut [u8] = if spill {
                unsafe { std::slice::from_raw_parts_mut(host.ptr.add(host_off), layer_bytes[l]) }
            } else {
                stage.resize(layer_bytes[l], 0);
                &mut stage[..]
            };
            let mut w = vec![];
            let mut off = 0usize;
            for (n, pad) in names.iter().zip(pads) {
                let t = tens(&format!("blk.{l}.{n}.weight"))?;
                let f0 = padded_format(&cfg, t, pad)?;
                let (ty, bytes, rows, cols) = lean_format(lean, pad, f0);
                if ty != f0.0 {
                    let mut tmp = vec![0u8; f0.1];
                    convert_padded(&cfg, t, gg.data(t), &mut tmp, pad)?;
                    blob[off..off + bytes].copy_from_slice(&q8_to_q4(&tmp));
                } else {
                    convert_padded(&cfg, t, gg.data(t), &mut blob[off..off + bytes], pad)?;
                }
                w.push(Wt { p: Ptr(off as u64), ty, n: rows, k: cols });
                off += bytes.div_ceil(256) * 256;
                done += bytes;
                progress(done as f32 / total_bytes as f32);
            }
            let attn_gate = if let Some(t) = gg.tensor(&format!("blk.{l}.attn_gate.weight")) {
                let f0 = padded_format(&cfg, t, Pad::Rows)?;
                let (ty, bytes, rows, cols) = lean_format(lean, Pad::Rows, f0);
                if ty != f0.0 {
                    let mut tmp = vec![0u8; f0.1];
                    convert_padded(&cfg, t, gg.data(t), &mut tmp, Pad::Rows)?;
                    blob[off..off + bytes].copy_from_slice(&q8_to_q4(&tmp));
                } else {
                    convert_padded(&cfg, t, gg.data(t), &mut blob[off..off + bytes], Pad::Rows)?;
                }
                let wt = Wt { p: Ptr(off as u64), ty, n: rows, k: cols };
                off += bytes.div_ceil(256) * 256;
                done += bytes;
                progress(done as f32 / total_bytes as f32);
                Some(wt)
            } else {
                None
            };
            let _ = off;
            if !demoted0[l] {
                let d = DevMem::new(layer_bytes[l])?;
                g.htod_raw(d.p(), blob.as_ptr(), layer_bytes[l])?;
                dev.push(Some(d));
            } else {
                dev.push(None);
            }
            let an = vec_f32(gg, tens(&format!("blk.{l}.attn_norm.weight"))?)?;
            let fnm = vec_f32(gg, tens(&format!("blk.{l}.ffn_norm.weight"))?)?;
            let attn_post_norm = match gg.tensor(&format!("blk.{l}.attn_post_norm.weight")) {
                Some(t) => upload_vec(&vec_f32(gg, t)?, &mut vram)?,
                None => Ptr::NULL,
            };
            let ffn_post_norm = match gg.tensor(&format!("blk.{l}.ffn_post_norm.weight")) {
                Some(t) => upload_vec(&vec_f32(gg, t)?, &mut vram)?,
                None => Ptr::NULL,
            };
            let q_norm = match gg.tensor(&format!("blk.{l}.attn_q_norm.weight")) {
                Some(t) => upload_vec(&vec_f32(gg, t)?, &mut vram)?,
                None => Ptr::NULL,
            };
            let k_norm = match gg.tensor(&format!("blk.{l}.attn_k_norm.weight")) {
                Some(t) => upload_vec(&vec_f32(gg, t)?, &mut vram)?,
                None => Ptr::NULL,
            };
            // q / k / v biases (Qwen2): one padded [qkv] vector, or none
            let bqkv = match ["attn_q", "attn_k", "attn_v"].map(|n| gg.tensor(&format!("blk.{l}.{n}.bias"))) {
                [Some(bq), Some(bk), Some(bv)] => {
                    let mut b = pad_bias(&cfg, &vec_f32(gg, bq)?);
                    b.extend(pad_bias(&cfg, &vec_f32(gg, bk)?));
                    b.extend(pad_bias(&cfg, &vec_f32(gg, bv)?));
                    upload_vec(&b, &mut vram)?
                }
                _ => Ptr::NULL,
            };
            layers.push(Layer {
                attn_norm: upload_vec(&an, &mut vram)?,
                attn_post_norm,
                ffn_norm: upload_vec(&fnm, &mut vram)?,
                ffn_post_norm,
                q_norm,
                k_norm,
                bqkv,
                q: w[0], k: w[1], v: w[2], attn_gate, o: w[3], gate: w[4], up: w[5], down: w[6],
                bytes: layer_bytes[l],
                host_off: if spill { host_off } else { usize::MAX },
            });
            if spill {
                host_off += layer_bytes[l];
            }
        }
        // token embeddings: zero-copy from pinned RAM (only a few rows are read per step)
        let embd = {
            let (ty, bytes) = gpu_format(embd_t)?;
            let dst = unsafe { std::slice::from_raw_parts_mut(host.ptr.add(host_off), bytes) };
            convert(embd_t, gg.data(embd_t), dst)?;
            let p = Ptr(host.dev + host_off as u64);
            done += bytes;
            progress(done as f32 / total_bytes as f32);
            Wt { p, ty, n: embd_t.n_rows(), k: embd_t.row_len() }
        };
        let mut slots = vec![];
        if resident < n_layer {
            for _ in 0..2 {
                slots.push(DevMem::new(max_layer)?);
            }
        }
        g.sync()?;
        drop(stage);
        let mut m = Model {
            weight_bytes: total_bytes,
            graph: None,
            verify_graphs: std::collections::HashMap::new(),
            cfg, layers, dev, embd, out_norm, output,
            kv: Kv { q8: kv_q8, q4: kv_q4, ctx, cap: 0, swa_ring, k: vec![], v: vec![], ks: vec![], vs: vec![] },
            s,
            sparse,
            thresh_mul,
            host_ptr: host.ptr as usize,
            _vram: vram, _host: Some(host),
            slots, ev_copy: vec![Event::sync_only()?, Event::sync_only()?], ev_done: vec![Event::sync_only()?, Event::sync_only()?],
            fixed_bytes, kv_tok, swa_kv_bytes, n_full_kv, headroom, max_layer, order,
            prefetched: std::sync::atomic::AtomicBool::new(false),
            copy_stream: g.copy_stream as usize,
        };
        m.realloc_kv(g, cap0, 0)?;
        Ok(m)
    }

    // ------------------------------------------------------------------ elastic KV / residency

    pub fn host_layers(&self) -> usize { self.dev.iter().filter(|d| d.is_none()).count() }
    /// Wait for the compute and the layer-copy stream (before freeing / reusing slots).
    fn sync_all(&self, g: &Gpu) -> Result<()> {
        g.sync()?;
        self.prefetched.store(false, std::sync::atomic::Ordering::Relaxed);
        ck(unsafe { crate::ffi::cuStreamSynchronize(self.copy_stream as crate::ffi::CUstream) }, "sync copy stream")
    }

    /// VRAM held by this model (weights resident now + KV at its current capacity + scratch).
    pub fn vram_bytes(&self) -> usize {
        self.fixed_bytes
            + self.dev.iter().flatten().map(|d| d.bytes).sum::<usize>()
            + self.slots.iter().map(|d| d.bytes).sum::<usize>()
            + self.kv.cap * self.kv_tok
    }

    fn avail(&self, g: &Gpu) -> usize { g.mem_info().0.saturating_sub(self.headroom + RESERVE) }

    /// Layer `li` with absolute weight pointers for a blob at `base`.
    fn at(&self, li: usize, base: u64) -> Layer {
        let mut l = self.layers[li];
        for w in [&mut l.q, &mut l.k, &mut l.v, &mut l.o, &mut l.gate, &mut l.up, &mut l.down] {
            w.p = Ptr(base + w.p.0);
        }
        if let Some(ref mut ag) = l.attn_gate {
            ag.p = Ptr(base + ag.p.0);
        }
        l
    }

    /// Reallocate the KV cache for `cap` positions (full-attention layers only; SWA ring layers keep
    /// their fixed `swa_ring` buffers), keeping the first `keep`.
    fn realloc_kv(&mut self, g: &Gpu, cap: usize, keep: usize) -> Result<()> {
        self.sync_all(g)?;
        self.graph = None;
        self.verify_graphs.clear();
        self.s.kvdeq = None;
        let kvd = self.cfg.kvd();
        let keep = keep.min(cap).min(self.kv.cap);
        // bytes of K (or V) data for n positions
        let data = |n: usize| if self.kv.q4 { n * kvd / 2 } else if self.kv.q8 { n * kvd } else { n * kvd * 2 };
        let n_layer = self.layers.len();
        let fresh = self.kv.k.is_empty();
        for l in 0..n_layer {
            let is_ring = self.kv.swa_ring > 0 && self.cfg.layer_sw(l) > 0;
            if is_ring && !fresh {
                continue;
            }
            let lcap = if is_ring { self.kv.swa_ring } else { cap };
            let mut bufs = vec![DevMem::new(data(lcap))?, DevMem::new(data(lcap))?];
            if self.kv.q8 {
                bufs.push(DevMem::new(lcap * kvd / 32 * 2)?);
                bufs.push(DevMem::new(lcap * kvd / 32 * 2)?);
            }
            if !fresh && keep > 0 {
                let olds: Vec<Ptr> = if self.kv.q8 {
                    vec![self.kv.k[l].p(), self.kv.v[l].p(), self.kv.ks[l].p(), self.kv.vs[l].p()]
                } else {
                    vec![self.kv.k[l].p(), self.kv.v[l].p()]
                };
                for (i, (nb, op)) in bufs.iter().zip(olds).enumerate() {
                    let n = if i < 2 { data(keep) } else { keep * kvd / 32 * 2 };
                    g.copy(nb.p(), op, n)?;
                }
                g.sync()?;
            }
            let mut it = bufs.into_iter();
            let (k, v) = (it.next().unwrap(), it.next().unwrap());
            if fresh {
                self.kv.k.push(k);
                self.kv.v.push(v);
            } else {
                self.kv.k[l] = k;
                self.kv.v[l] = v;
            }
            if self.kv.q8 {
                let (ks, vs) = (it.next().unwrap(), it.next().unwrap());
                if fresh {
                    self.kv.ks.push(ks);
                    self.kv.vs.push(vs);
                } else {
                    self.kv.ks[l] = ks;
                    self.kv.vs[l] = vs;
                }
            }
        }
        if self.kv.q8 || self.kv.swa_ring > 0 {
            let deq_pos = cap.max(self.kv.swa_ring);
            self.s.kvdeq = Some(DevMem::new(deq_pos * kvd * 4)?);
        }
        self.kv.cap = cap;
        let _ = self.swa_kv_bytes;
        g.sync()
    }

    /// Make room for at least `min` positions (aiming for `want`), keeping the first `keep`
    /// cached positions. Growing demotes layers to pinned-RAM streaming only when VRAM runs out;
    /// `compact` also shrinks an oversized cache and promotes streamed layers back into VRAM.
    /// Returns the new capacity.
    pub fn fit(&mut self, g: &Gpu, want: usize, min: usize, keep: usize, compact: bool) -> Result<usize> {
        let ctx = self.kv.ctx;
        let min = min.min(ctx);
        let target = (want.max(min).max(1).div_ceil(KV_STEP) * KV_STEP).min(ctx);
        if target > self.kv.cap {
            self.grow(g, target, min, keep)?;
        } else if compact && target < self.kv.cap {
            self.realloc_kv(g, target, keep)?;
        }
        if compact {
            self.promote(g)?;
        }
        Ok(self.kv.cap)
    }

    fn grow(&mut self, g: &Gpu, target: usize, min: usize, keep: usize) -> Result<()> {
        self.sync_all(g)?;
        self.graph = None;
        self.verify_graphs.clear();
        self.s.kvdeq = None; // prefill scratch; realloc_kv makes it again
        let mut target = target;
        let mut demoted = 0;
        let n_full = self.n_full_kv.max(1);
        loop {
            let avail = self.avail(g);
            let transient = self.kv.cap * self.kv_tok / n_full; // one full layer's old KV while copying
            let slot_need = if self.host_layers() > 0 && self.slots.is_empty() { 2 * self.max_layer } else { 0 };
            let need = (target - self.kv.cap) * self.kv_tok + transient + slot_need;
            if avail >= need {
                break;
            }
            if let Some(&li) = self.order.iter().find(|&&l| self.dev[l].is_some()) {
                self.dev[li] = None; // from now on streamed from pinned RAM
                demoted += 1;
                continue;
            }
            // nothing left to demote: take what fits
            let room = avail.saturating_sub(transient + slot_need) / self.kv_tok.max(1);
            let t = ((self.kv.cap + room) / 64 * 64).min(target);
            if t < min || t <= self.kv.cap {
                if self.kv.q8 || self.kv.swa_ring > 0 {
                    self.s.kvdeq = Some(DevMem::new(self.kv.cap.max(self.kv.swa_ring) * self.cfg.kvd() * 4)?);
                }
                bail!("not enough VRAM for {min} tokens of context ({} fit); close other GPU programs or use a smaller context", self.kv.cap.max(t));
            }
            target = t;
            break;
        }
        if self.host_layers() > 0 && self.slots.is_empty() {
            for _ in 0..2 {
                self.slots.push(DevMem::new(self.max_layer)?);
            }
        }
        if demoted > 0 {
            eprintln!("[llm] context {} -> {} tokens: {} layer(s) moved to RAM streaming ({} streamed now; decode slows down)", self.kv.cap, target, demoted, self.host_layers());
        }
        self.realloc_kv(g, target, keep)
    }

    /// Move streamed layers back into VRAM while it fits.
    fn promote(&mut self, g: &Gpu) -> Result<()> {
        let mut n = 0;
        self.sync_all(g)?;
        // if every streamed layer fits once the two streaming slots are freed, free them first
        let rest: usize = (0..self.layers.len()).filter(|&i| self.dev[i].is_none()).map(|i| self.layers[i].bytes).sum();
        let slot_bytes: usize = self.slots.iter().map(|s| s.bytes).sum();
        let all_fit = self.host_layers() > 0 && self.avail(g) + slot_bytes >= rest;
        if all_fit {
            self.slots.clear();
        }
        while self.host_layers() > 0 {
            let li = *self.order.iter().rev().find(|&&l| self.dev[l].is_none()).unwrap();
            if !all_fit && self.avail(g) < self.layers[li].bytes {
                eprintln!("[llm] promote stops: avail {:.0} MB (free {:.0} MB), layer {:.0} MB, rest {:.0} MB, slots {:.0} MB",
                    self.avail(g) as f64 / 1e6, g.mem_info().0 as f64 / 1e6, self.layers[li].bytes as f64 / 1e6, rest as f64 / 1e6, slot_bytes as f64 / 1e6);
                break;
            }
            g.sync()?;
            let d = DevMem::new(self.layers[li].bytes)?;
            g.htod_raw(d.p(), (self.host_ptr + self.layers[li].host_off) as *const u8, self.layers[li].bytes)?;
            g.sync()?;
            self.dev[li] = Some(d);
            n += 1;
        }
        if n > 0 {
            self.graph = None;
            self.verify_graphs.clear();
            eprintln!("[llm] {n} layer(s) back in VRAM ({} streamed)", self.host_layers());
        }
        Ok(())
    }

    // ------------------------------------------------------------------ building blocks

    /// y[B, rows] (+)= W . xq for the fused segments.
    fn gemv(&self, g: &Gpu, k: &Kern, segs: &[Wt], b: usize, y: Ptr, ldy: usize, acc: bool) -> Result<()> {
        let kk = segs[0].k;
        let mut a = vec![];
        let mut rows = 0;
        for i in 0..3 {
            if let Some(w) = segs.get(i) {
                a.extend([A::P(w.p), A::I(w.ty), A::I(w.n as i32)]);
                rows += w.n;
            } else {
                a.extend([A::P(Ptr::NULL), A::I(0), A::I(0)]);
            }
        }
        a.extend([A::P(self.s.xq.p()), A::P(self.s.xd.p()), A::P(y), A::I(kk as i32), A::I(ldy as i32), A::I(acc as i32)]);
        let name = match b {
            1 => "llm_gemv1",
            2 => "llm_gemv2",
            3 | 4 => "llm_gemv4",
            _ => "llm_gemv8",
        };
        k.launch(g, name, (rows.div_ceil(4) as u32, 1, 1), 128, 0, &a)
    }

    /// 1-token zero-spill LQ4_64 / LQ3_64 GEMV over up to 4 segments with per-segment output
    /// pointers and optional output multiplier + tanh softcap. Requires `s.xs` populated.
    fn gemv_lq_4(&self, g: &Gpu, k: &Kern, segs: &[(Wt, Ptr)], acc: bool, scale: f32, softcap: f32) -> Result<()> {
        let kk = segs[0].0.k;
        let is_lq3 = segs[0].0.ty == 9;
        let mut a = Vec::with_capacity(19);
        let mut rows = 0usize;
        for i in 0..4 {
            if let Some(&(w, out)) = segs.get(i) {
                a.extend([A::P(w.p), A::I(w.n as i32), A::P(out)]);
                rows += w.n;
            } else {
                a.extend([A::P(Ptr::NULL), A::I(0), A::P(Ptr::NULL)]);
            }
        }
        a.extend([
            A::P(self.s.xq.p()), A::P(self.s.xd.p()), A::P(self.s.xs.p()),
            A::I(kk as i32), A::I(acc as i32), A::F(scale), A::F(softcap),
        ]);
        let name = if is_lq3 { "llmrq_gemv1_lq3_4" } else { "llmrq_gemv1_4" };
        k.launch(g, name, (rows.div_ceil(4) as u32, 1, 1), 128, 0, &a)
    }

    /// Fast LQ4_64 / LQ3_64 GEMV/GEMM using precomputed `s.xs` block sums (`llmrq_gemv1_*` for b==1,
    /// INT8 Tensor Core `llmrq_gemm8_lq4` for 2<=b<=8), falling back to generic `gemv`.
    fn gemv_xs(&self, g: &Gpu, k: &Kern, segs: &[Wt], b: usize, y: Ptr, ldy: usize, acc: bool) -> Result<()> {
        let all_lq4 = segs.iter().all(|w| w.ty == 5);
        let all_lq3 = segs.iter().all(|w| w.ty == 9);
        if (all_lq4 || all_lq3) && b == 1 {
            let mut off = 0usize;
            let mut pairs = Vec::with_capacity(segs.len());
            for &w in segs {
                pairs.push((w, y.f32(off)));
                off += w.n;
            }
            return self.gemv_lq_4(g, k, &pairs, acc, 1.0, 0.0);
        }
        if all_lq4 && (2..=16).contains(&b) && segs.len() <= 2 {
            let w0 = segs[0];
            let (w1p, n1) = segs.get(1).map_or((Ptr::NULL, 0i32), |w| (w.p, w.n as i32));
            let rows = w0.n + n1 as usize;
            let kname = if b <= 8 { "llmrq_gemm8_lq4_out" } else { "llmrq_gemm16_lq4" };
            return k.launch(g, kname, (rows.div_ceil(32) as u32, 1, 1), 128, 0, &[
                A::P(w0.p), A::I(w0.n as i32), A::P(w1p), A::I(n1),
                A::P(self.s.xq.p()), A::P(self.s.xd.p()), A::P(self.s.xs.p()),
                A::P(y), A::P(Ptr::NULL), A::I(w0.k as i32), A::I(ldy as i32), A::I(0),
                A::I(acc as i32), A::I(b as i32), A::F(1.0), A::F(0.0),
            ]);
        }
        if all_lq3 && (2..=16).contains(&b) && segs.len() <= 2 {
            let mut pairs = Vec::with_capacity(segs.len());
            let mut off = 0usize;
            for &w in segs {
                pairs.push((w, y.f32(off), ldy));
                off += w.n;
            }
            return self.gemm_lq3_4(g, k, &pairs, b, acc);
        }
        self.gemv(g, k, segs, b, y, ldy, acc)
    }

    /// Fused 4-segment direct packed LQ3_64 INT8 Tensor Core GEMM for 2..=16 tokens.
    fn gemm_lq3_4(&self, g: &Gpu, k: &Kern, segs: &[(Wt, Ptr, usize)], b: usize, acc: bool) -> Result<()> {
        let kk = segs[0].0.k;
        let mut a = Vec::with_capacity(22);
        let mut rows = 0usize;
        for i in 0..4 {
            if let Some(&(w, out, ld)) = segs.get(i) {
                a.extend([A::P(w.p), A::I(w.n as i32), A::P(out), A::I(ld as i32)]);
                rows += w.n;
            } else {
                a.extend([A::P(Ptr::NULL), A::I(0), A::P(Ptr::NULL), A::I(0)]);
            }
        }
        a.extend([
            A::P(self.s.xq.p()), A::P(self.s.xd.p()), A::P(self.s.xs.p()),
            A::I(kk as i32), A::I(acc as i32), A::I(b as i32),
        ]);
        let name = if b <= 8 { "llmrq_gemm8_lq3_4" } else { "llmrq_gemm16_lq3_4" };
        k.launch(g, name, (rows.div_ceil(32) as u32, 1, 1), 128, 0, &a)
    }

    /// out[m, col0 + r] = x[m, :] . W[r, :] via fp16 dequant slabs + cuBLAS.
    fn linear_h(&self, g: &Gpu, k: &Kern, w: &Wt, x: Ptr, m: usize, out: Ptr, ldc: usize, col0: usize, beta: f32, c16: bool) -> Result<()> {
        self.linear_h_ex(g, k, w, x, m, out, ldc, col0, beta, c16, false)
    }

    fn linear_h_ex(&self, g: &Gpu, k: &Kern, w: &Wt, x: Ptr, m: usize, out: Ptr, ldc: usize, col0: usize, beta: f32, c16: bool, no_had: bool) -> Result<()> {
        if w.ty == 6 || w.ty == 10 {
            let kk = w.n;
            let nn = w.k;
            let rb = row_bytes(w.ty, nn);
            let deq_k = if w.ty == 10 {
                if no_had { "llmrq_deq_lq3_64_h_nohad" } else { "llmrq_deq_lq3_64_h" }
            } else {
                "llmrq_deq_lq4_64_h"
            };
            let mut strip = (self.s.deq_bytes / (nn * 2)).min(kk).max(1);
            if strip < kk && strip >= 128 {
                strip &= !63;
            }
            let es = if c16 { 2 } else { 4 };
            let out_ptr = Ptr(out.0 + (col0 * es) as u64);
            let mut k0 = 0usize;
            while k0 < kk {
                let nk = strip.min(kk - k0);
                let nsb = nk * (nn / 512);
                k.launch(g, deq_k, (nsb.div_ceil(4) as u32, 1, 1), 128, 0,
                    &[A::P(Ptr(w.p.0 + (k0 * rb) as u64)), A::I(nn as i32), A::I(nk as i32), A::P(self.s.deq.p())])?;
                let x_ptr = Ptr(x.0 + (k0 * 2) as u64);
                let b_cur = if k0 == 0 { beta } else { 1.0 };
                k.gemm_h_nn(m, nn, nk, x_ptr, kk, self.s.deq.p(), out_ptr, ldc, b_cur, c16)?;
                k0 += nk;
            }
            return Ok(());
        }
        let rb = row_bytes(w.ty, w.k);
        let mut rps = (self.s.deq_bytes / (w.k * 2)).min(w.n);
        if rps < w.n {
            rps = (rps / 64 * 64).max(64);
        }
        let mut r0 = 0;
        while r0 < w.n {
            let rows = rps.min(w.n - r0);
            if (w.ty == 5 || w.ty == 9) && w.k % 512 == 0 {
                let deq_k = if w.ty == 9 {
                    if no_had { "llmrq_deq_lq3_64_h_nohad" } else { "llmrq_deq_lq3_64_h" }
                } else {
                    "llmrq_deq_lq4_64_h"
                };
                let nsb = rows * (w.k / 512);
                k.launch(g, deq_k, (nsb.div_ceil(4) as u32, 1, 1), 128, 0,
                    &[A::P(Ptr(w.p.0 + (r0 * rb) as u64)), A::I(w.k as i32), A::I(rows as i32), A::P(self.s.deq.p())])?;
            } else {
                let groups = rows * w.k / 8;
                k.launch(g, "llm_deq_h", (groups.div_ceil(256) as u32, 1, 1), 256, 0,
                    &[A::P(Ptr(w.p.0 + (r0 * rb) as u64)), A::I(w.ty), A::I(w.k as i32), A::I(rows as i32), A::P(self.s.deq.p())])?;
            }
            let es = if c16 { 2 } else { 4 };
            k.gemm_h(m, rows, w.k, x, w.k, self.s.deq.p(), Ptr(out.0 + ((col0 + r0) * es) as u64), ldc, beta, c16)?;
            r0 += rows;
        }
        Ok(())
    }

    /// cache format for the kernels: 0 fp16, 1 int8, 2 int4
    fn kv_mode(&self) -> i32 {
        if self.kv.q4 {
            2
        } else {
            self.kv.q8 as i32
        }
    }

    fn kv_ptrs(&self, l: usize) -> [Ptr; 6] {
        let kv = &self.kv;
        if kv.q8 {
            [Ptr::NULL, Ptr::NULL, kv.k[l].p(), kv.ks[l].p(), kv.v[l].p(), kv.vs[l].p()]
        } else {
            [kv.k[l].p(), kv.v[l].p(), Ptr::NULL, Ptr::NULL, Ptr::NULL, Ptr::NULL]
        }
    }

    /// Run `tokens` (<= chunk) at positions pos0.. through the model, filling the KV cache.
    /// Logits of the last row land in `s.logits` when `want_logits`. If `all_logits` is given,
    /// logits of every row are written there ([M, vocab] fp32).
    pub fn forward(&self, g: &Gpu, k: &Kern, tokens: &[u32], pos0: usize, want_logits: bool, all_logits: Option<Ptr>) -> Result<()> {
        self.forward_cap(g, k, tokens, pos0, want_logits, all_logits, None)
    }

    /// Like `forward`, with optional post-layer hidden-state capture for DFlash-2 (`cap_layers`
    /// sorted layer indices written contiguously into `cap_buf` as `[m, cap_layers.len() * d]` fp32,
    /// i.e. row-major per token with `cap_layers.len()` slices concatenated per token).
    pub fn forward_cap(
        &self,
        g: &Gpu,
        k: &Kern,
        tokens: &[u32],
        pos0: usize,
        want_logits: bool,
        all_logits: Option<Ptr>,
        capture: Option<(&[usize], Ptr)>,
    ) -> Result<()> {
        let m = tokens.len();
        assert!(m >= 1 && m <= self.s.chunk);
        if pos0 + m > self.kv.cap {
            bail!("KV cache full ({} + {m} > {}); call fit() first", pos0, self.kv.cap);
        }
        let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        g.htod_raw(self.s.ids.p(), ids.as_ptr() as *const u8, m * 4)?;
        let dp = [pos0 as i32];
        g.htod_raw(self.s.dpos.p(), dp.as_ptr() as *const u8, 4)?;
        self.run(g, k, m, pos0, want_logits, all_logits, false, capture)
    }

    /// Like `forward_cap`, with CUDA Graph capture for resident small-batch verification passes
    /// (`m <= 16`) so WDDM launch overhead across 50+ layers collapses to a single graph launch.
    pub fn forward_cap_graph(
        &mut self,
        g: &Gpu,
        k: &Kern,
        tokens: &[u32],
        pos0: usize,
        want_logits: bool,
        all_logits: Option<Ptr>,
        capture: Option<(&[usize], Ptr)>,
    ) -> Result<()> {
        let m = tokens.len();
        let has_lq3 = self.layers.first().is_some_and(|l| l.q.ty == 9);
        let small_ok = if has_lq3 { m <= 16 } else { m <= 8 && all_logits.is_none() };
        let use_graph = small_ok
            && self.host_layers() == 0
            && std::env::var_os("LLMRS_DEBUG").is_none()
            && std::env::var_os("LLMRS_NO_GRAPH").is_none();
        if !use_graph {
            return self.forward_cap(g, k, tokens, pos0, want_logits, all_logits, capture);
        }
        assert!(m >= 1 && m <= self.s.chunk);
        if pos0 + m > self.kv.cap {
            bail!("KV cache full ({} + {m} > {}); call fit() first", pos0, self.kv.cap);
        }
        let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        g.htod_raw(self.s.ids.p(), ids.as_ptr() as *const u8, m * 4)?;
        let dp = [pos0 as i32];
        g.htod_raw(self.s.dpos.p(), dp.as_ptr() as *const u8, 4)?;
        let key = (m, want_logits, all_logits.map_or(0, |p| p.0), capture.map_or(0, |(_, p)| p.0));
        if !self.verify_graphs.contains_key(&key) {
            let mut graph = std::ptr::null_mut();
            ck(unsafe { cuStreamBeginCapture_v2(g.stream, 1) }, "cuStreamBeginCapture")?;
            let r = self.run(g, k, m, pos0, want_logits, all_logits, false, capture);
            let e = unsafe { cuStreamEndCapture(g.stream, &mut graph) };
            r?;
            ck(e, "cuStreamEndCapture")?;
            let mut exec = std::ptr::null_mut();
            let e = unsafe { cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
            unsafe { cuGraphDestroy(graph) };
            ck(e, "cuGraphInstantiate")?;
            self.verify_graphs.insert(key, GraphExec(exec));
        }
        ck(unsafe { cuGraphLaunch(self.verify_graphs[&key].0, g.stream) }, "cuGraphLaunch")
    }

    /// Speculative verify: run `tokens` (2..=8, the last sampled token then the drafted ones) at
    /// pos0.. on the small-batch path (weights, and any layers streamed from RAM, read once for
    /// all rows) and leave the logits of EVERY row in `s.y` ([m, output.n] fp32).
    pub fn verify(&self, g: &Gpu, k: &Kern, tokens: &[u32], pos0: usize) -> Result<Ptr> {
        let m = tokens.len();
        assert!((1..=8).contains(&m));
        if pos0 + m > self.kv.cap {
            bail!("KV cache full ({} + {m} > {}); call fit() first", pos0, self.kv.cap);
        }
        let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        g.htod_raw(self.s.ids.p(), ids.as_ptr() as *const u8, m * 4)?;
        let dp = [pos0 as i32];
        g.htod_raw(self.s.dpos.p(), dp.as_ptr() as *const u8, 4)?;
        self.run(g, k, m, pos0, true, None, true, None)?;
        Ok(self.s.y.p())
    }

    /// One decode token (logits into `s.logits`). With every layer in VRAM the whole step is a
    /// CUDA graph captured once (inputs are read from device memory: ids, dpos).
    pub fn decode(&mut self, g: &Gpu, k: &Kern, token: u32, pos: usize) -> Result<()> {
        if pos + 1 > self.kv.cap {
            bail!("KV cache full ({pos} + 1 > {}); call fit() first", self.kv.cap);
        }
        let use_graph = self.host_layers() == 0 && std::env::var_os("LLMRS_DEBUG").is_none() && std::env::var_os("LLMRS_NO_GRAPH").is_none();
        if !use_graph {
            return self.forward(g, k, &[token], pos, true, None);
        }
        let ids = [token as i32];
        g.htod_raw(self.s.ids.p(), ids.as_ptr() as *const u8, 4)?;
        let dp = [pos as i32];
        g.htod_raw(self.s.dpos.p(), dp.as_ptr() as *const u8, 4)?;
        if self.graph.is_none() {
            let mut graph = std::ptr::null_mut();
            ck(unsafe { cuStreamBeginCapture_v2(g.stream, 1) }, "cuStreamBeginCapture")?;
            let r = self.run(g, k, 1, pos, true, None, false, None);
            let e = unsafe { cuStreamEndCapture(g.stream, &mut graph) };
            r?;
            ck(e, "cuStreamEndCapture")?;
            let mut exec = std::ptr::null_mut();
            let e = unsafe { cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
            unsafe { cuGraphDestroy(graph) };
            ck(e, "cuGraphInstantiate")?;
            self.graph = Some(GraphExec(exec));
        }
        ck(unsafe { cuGraphLaunch(self.graph.as_ref().unwrap().0, g.stream) }, "cuGraphLaunch")
    }

    /// `rows`: logits of every row (small batch) into `s.y` instead of the last row's into `s.logits`.
    fn run(
        &self,
        g: &Gpu,
        k: &Kern,
        m: usize,
        pos0: usize,
        want_logits: bool,
        all_logits: Option<Ptr>,
        rows: bool,
        capture: Option<(&[usize], Ptr)>,
    ) -> Result<()> {
        let c = &self.cfg;
        k.launch(g, "llm_embed", (m as u32, 1, 1), 64, 0, &[A::P(self.s.ids.p()), A::P(self.embd.p), A::I(self.embd.ty), A::I(c.d as i32), A::P(self.s.x.p())])?;
        if c.embd_norm {
            k.launch(g, "llm_rms_norm_inplace", (m as u32, 1, 1), 256, 0, &[A::P(self.s.x.p()), A::I(c.d as i32), A::F(c.eps)])?;
        } else if c.embd_scale != 1.0 {
            let n = (m * c.d) as i64;
            k.launch(g, "llm_scale", ((n as usize).div_ceil(256) as u32, 1, 1), 256, 0, &[A::P(self.s.x.p()), A::L(n), A::F(c.embd_scale)])?;
        }
        let has_lq3 = self.layers.first().is_some_and(|l| l.q.ty == 9);
        let small = if has_lq3 { m <= 16 } else { m <= 8 && all_logits.is_none() };
        let (qd, kvd, s_qkv) = (c.qd(), c.kvd(), c.qkv());
        let x = self.s.x.p();
        let nsplit = DEC_SPLITS;
        // streamed layers in stack order; the j-th uses slot j % 2
        let host: Vec<usize> = (0..self.layers.len()).filter(|&i| self.dev[i].is_none()).collect();
        let mut rank = vec![0usize; self.layers.len()];
        for (j, &l) in host.iter().enumerate() {
            rank[l] = j;
        }
        if !self.prefetched.swap(false, std::sync::atomic::Ordering::Relaxed) {
            for j in 0..host.len().min(2) {
                self.copy_layer(g, host[j], j % 2)?;
            }
        }
        if !small {
            g.set_l2_persist(self.s.deq.p(), self.s.deq_bytes, 1.0);
        }
        let mut pre_normed = false;
        for li in 0..self.layers.len() {
            let on_host = self.dev[li].is_none();
            let base = match &self.dev[li] {
                Some(d) => d.p().0,
                None => {
                    let sl = rank[li] % 2;
                    self.ev_copy[sl].wait_on(g.stream)?;
                    self.slots[sl].p().0
                }
            };
            let l = self.at(li, base);
            let kvp = self.kv_ptrs(li);
            let kv8 = self.kv_mode();
            let sw = c.layer_sw(li) as i32;
            let kv_ring = if self.kv.swa_ring > 0 && sw > 0 { self.kv.swa_ring as i32 } else { 0 };
            if small {
                // ---- attention
                let had_qkv = if l.q.ty == 9 { 1 } else { 0 };
                let had_o = if l.o.ty == 9 { 1 } else { 0 };
                let had_mlp = if l.gate.ty == 9 { 1 } else { 0 };
                if !pre_normed {
                    k.launch(g, "llmrq_norm_q8_xs_had", (m as u32, 1, 1), 1024, 0, &[
                        A::P(x), A::P(l.attn_norm), A::I(c.d as i32), A::F(c.eps), A::I(had_qkv),
                        A::P(self.s.xq.p()), A::P(self.s.xd.p()), A::P(self.s.xs.p()), A::P(Ptr::NULL), A::P(Ptr::NULL),
                    ])?;
                }
                pre_normed = false;
                let qkv_lq4 = l.q.ty == 5 && l.k.ty == 5 && l.v.ty == 5;
                let qkv_lq3 = l.q.ty == 9 && l.k.ty == 9 && l.v.ty == 9;
                if m == 1 && ((qkv_lq4 && l.attn_gate.map_or(true, |ag| ag.ty == 5)) || (qkv_lq3 && l.attn_gate.map_or(true, |ag| ag.ty == 9))) {
                    let y0 = self.s.y.p();
                    let mut segs = Vec::with_capacity(4);
                    segs.push((l.q, y0));
                    segs.push((l.k, y0.f32(qd)));
                    segs.push((l.v, y0.f32(qd + kvd)));
                    if let Some(ag) = l.attn_gate {
                        segs.push((ag, self.s.agate.p()));
                    }
                    self.gemv_lq_4(g, k, &segs, false, 1.0, 0.0)?;
                } else if m >= 2 && qkv_lq3 && l.attn_gate.map_or(true, |ag| ag.ty == 9) {
                    let y0 = self.s.y.p();
                    let mut segs = Vec::with_capacity(4);
                    segs.push((l.q, y0, s_qkv));
                    segs.push((l.k, y0.f32(qd), s_qkv));
                    segs.push((l.v, y0.f32(qd + kvd), s_qkv));
                    if let Some(ag) = l.attn_gate {
                        segs.push((ag, self.s.agate.p(), qd));
                    }
                    self.gemm_lq3_4(g, k, &segs, m, false)?;
                } else if m >= 2 && (qkv_lq4 || qkv_lq3) {
                    self.gemv_xs(g, k, &[l.q, l.k], m, self.s.y.p(), s_qkv, false)?;
                    self.gemv_xs(g, k, &[l.v], m, self.s.y.p().f32(qd + kvd), s_qkv, false)?;
                    if let Some(ag) = l.attn_gate {
                        self.gemv_xs(g, k, &[ag], m, self.s.agate.p(), qd, false)?;
                    }
                } else {
                    self.gemv(g, k, &[l.q, l.k, l.v], m, self.s.y.p(), s_qkv, false)?;
                    if let Some(ag) = l.attn_gate {
                        self.gemv_xs(g, k, &[ag], m, self.s.agate.p(), qd, false)?;
                    }
                }
                if l.bqkv.0 != 0 {
                    k.launch(g, "llm_add_bias", ((m * s_qkv).div_ceil(256) as u32, 1, 1), 256, 0, &[A::P(self.s.y.p()), A::P(Ptr::NULL), A::P(l.bqkv), A::I(m as i32), A::I(s_qkv as i32)])?;
                }
                if l.q_norm.0 != 0 && l.k_norm.0 != 0 {
                    k.launch(g, "llm_qk_norm", (m as u32, (c.h + c.hk) as u32, 1), c.hd as u32, 0, &[
                        A::P(self.s.y.p()), A::P(Ptr::NULL), A::P(l.q_norm), A::P(l.k_norm),
                        A::I(c.h as i32), A::I(c.hk as i32), A::I(c.hd as i32), A::I(c.hd_src as i32),
                        A::I(s_qkv as i32), A::F(c.eps),
                    ])?;
                }
                self.rope(g, k, Some(self.s.y.p()), None, m, pos0, Some(self.s.qf.p()), None, li)?;
                let mut attn_nsplit = nsplit;
                if m >= 2 && m <= 16 && c.hd == 128 && c.h % c.hk == 0 && (c.h / c.hk) * m >= 32 {
                    let q_tiles = ((c.h / c.hk) * m).div_ceil(128);
                    let sms = g.sms.max(1) as usize;
                    let ctas_per_split = (q_tiles * c.hk).max(1);
                    let max_waves = (nsplit * ctas_per_split) / sms;
                    if max_waves >= 1 {
                        attn_nsplit = ((max_waves * sms) / ctas_per_split).clamp(1, nsplit);
                    }
                    let scale_log2 = c.attn_scale() * std::f32::consts::LOG2_E;
                    k.launch(g, "llm_attn_dec_gqa_tc", (q_tiles as u32, attn_nsplit as u32, c.hk as u32), 256, 2 * 64 * (128 + 8) * 2, &[
                        A::P(self.s.qf.p()), A::P(kvp[0]), A::P(kvp[1]), A::P(kvp[2]), A::P(kvp[3]), A::P(kvp[4]), A::P(kvp[5]),
                        A::I(kv8), A::I(c.h as i32), A::I(c.hk as i32), A::P(self.s.dpos.p()), A::I(m as i32), A::F(scale_log2), A::I(sw), A::I(kv_ring), A::P(self.s.part.p()),
                    ])?;
                } else if m >= 2 && m <= 16 {
                    let ak = if m <= 8 { "llm_attn_dec_m8" } else { "llm_attn_dec_m16" };
                    k.launch(g, ak, (c.h as u32, nsplit as u32, 1), 128, 0, &[
                        A::P(self.s.qf.p()), A::P(kvp[0]), A::P(kvp[1]), A::P(kvp[2]), A::P(kvp[3]), A::P(kvp[4]), A::P(kvp[5]),
                        A::I(kv8), A::I(c.h as i32), A::I(c.hk as i32), A::P(self.s.dpos.p()), A::I(m as i32), A::F(c.attn_scale()), A::I(sw), A::I(kv_ring), A::P(self.s.part.p()),
                    ])?;
                } else {
                    k.launch(g, "llm_attn_dec", (c.h as u32, nsplit as u32, m as u32), 128, 0, &[
                        A::P(self.s.qf.p()), A::P(kvp[0]), A::P(kvp[1]), A::P(kvp[2]), A::P(kvp[3]), A::P(kvp[4]), A::P(kvp[5]),
                        A::I(kv8), A::I(c.h as i32), A::I(c.hk as i32), A::P(self.s.dpos.p()), A::F(c.attn_scale()), A::I(sw), A::I(kv_ring), A::P(self.s.part.p()),
                    ])?;
                }
                let ag_ptr = if l.attn_gate.is_some() { self.s.agate.p() } else { Ptr::NULL };
                k.launch(g, "llm_attn_merge_xs_had", (c.h as u32, m as u32, 1), 128, 0, &[
                    A::P(self.s.part.p()), A::I(attn_nsplit as i32), A::P(self.s.dpos.p()), A::I(sw),
                    A::P(ag_ptr), A::I(had_o), A::P(self.s.xq.p()), A::P(self.s.xd.p()), A::P(self.s.xs.p()),
                ])?;
                let fused_mlp_lq4 = m == 1 && l.gate.ty == 5 && l.up.ty == 5 && l.down.ty == 6 && !c.use_gelu;
                let fused_mlp_lq3 = m == 1 && l.gate.ty == 9 && l.up.ty == 9 && l.down.ty == 10 && !c.use_gelu;
                let fused_mlp = fused_mlp_lq4 || fused_mlp_lq3;
                let ss_reset = if fused_mlp { self.s.d_rms.p() } else { Ptr::NULL };
                if l.attn_post_norm.0 != 0 {
                    self.gemv_xs(g, k, &[l.o], m, self.s.y.p(), c.d, false)?;
                    k.launch(g, "llm_rms_norm_add_q8_xs_had", (m as u32, 1, 1), 1024, 0, &[
                        A::P(x), A::P(self.s.y.p()), A::P(l.attn_post_norm), A::P(l.ffn_norm),
                        A::I(c.d as i32), A::F(c.post_norm_eps), A::F(c.eps), A::I(0), A::I(had_mlp),
                        A::P(self.s.xq.p()), A::P(self.s.xd.p()), A::P(self.s.xs.p()), A::P(ss_reset),
                    ])?;
                } else {
                    self.gemv_xs(g, k, &[l.o], m, x, c.d, true)?;
                    k.launch(g, "llmrq_norm_q8_xs_had", (m as u32, 1, 1), 1024, 0, &[
                        A::P(x), A::P(l.ffn_norm), A::I(c.d as i32), A::F(c.eps), A::I(had_mlp),
                        A::P(self.s.xq.p()), A::P(self.s.xd.p()), A::P(self.s.xs.p()), A::P(ss_reset), A::P(Ptr::NULL),
                    ])?;
                }
                // ---- mlp
                let next_norm = |pre_flag: &mut bool| -> (Ptr, i32) {
                    if li + 1 < self.layers.len() {
                        *pre_flag = true;
                        (self.layers[li + 1].attn_norm, if self.layers[li + 1].q.ty == 9 { 1 } else { 0 })
                    } else if (want_logits && (m == 1 || rows)) || (small && all_logits.is_some() && self.output.ty == 5) {
                        *pre_flag = true;
                        (self.out_norm, if self.output.ty == 9 { 1 } else { 0 })
                    } else {
                        (Ptr::NULL, 0)
                    }
                };
                if fused_mlp {
                    let has_pn = l.ffn_post_norm.0 != 0;
                    let dst = if has_pn { self.s.post_tmp.p() } else { x };
                    let gu_k = if fused_mlp_lq3 { "llmrq_gate_up_silu_lq3_64" } else { "llmrq_gate_up_silu_lq4_64" };
                    let dn_k = if fused_mlp_lq3 { "llmrq_down_sparse_pipe_lq3" } else { "llmrq_down_sparse_pipe" };
                    k.launch(g, gu_k, (c.ff.div_ceil(4) as u32, 1, 1), 128, 0, &[
                        A::P(l.gate.p), A::P(l.up.p), A::P(self.s.xq.p()), A::P(self.s.xd.p()), A::P(self.s.xs.p()),
                        A::I(c.d as i32), A::I(c.ff as i32), A::P(self.s.h_buf.p()), A::P(self.s.d_rms.p()),
                    ])?;
                    let nsp = c.ff.div_ceil(512).max(24) as u32;
                    k.launch(g, dn_k, ((c.d / 512) as u32, nsp, 1), 128, 0, &[
                        A::P(l.down.p), A::P(self.s.h_buf.p()), A::I(c.ff as i32), A::P(self.s.d_rms.p()),
                        A::F(self.thresh_mul), A::I(c.d as i32), A::P(dst),
                    ])?;
                    if has_pn {
                        let (wn, hn_had) = next_norm(&mut pre_normed);
                        k.launch(g, "llm_rms_norm_add_q8_xs_had", (1, 1, 1), 1024, 0, &[
                            A::P(x), A::P(dst), A::P(l.ffn_post_norm), A::P(wn),
                            A::I(c.d as i32), A::F(c.post_norm_eps), A::F(c.eps), A::I(1), A::I(hn_had),
                            A::P(self.s.xq.p()), A::P(self.s.xd.p()), A::P(self.s.xs.p()), A::P(Ptr::NULL),
                        ])?;
                    }
                } else if l.down.ty == 6 || l.down.ty == 10 {
                    self.gemv_xs(g, k, &[l.gate, l.up], m, self.s.y.p(), 2 * c.ff, false)?;
                    let has_pn = l.ffn_post_norm.0 != 0;
                    let dst = if has_pn { self.s.post_tmp.p() } else { x };
                    if m == 1 {
                        k.launch(g, "llmrq_silu_rms", (1, 1, 1), 1024, 0, &[
                            A::P(self.s.y.p()), A::I(c.ff as i32), A::P(self.s.h_buf.p()), A::P(self.s.d_rms.p()), A::P(self.s.d_cnt.p()),
                        ])?;
                        k.launch(g, "llmrq_compact", (c.ff.div_ceil(256) as u32, 1, 1), 256, 0, &[
                            A::P(self.s.h_buf.p()), A::I(c.ff as i32), A::P(self.s.d_rms.p()), A::F(self.thresh_mul),
                            A::P(self.s.act_idx.p()), A::P(self.s.act_val.p()), A::P(self.s.d_cnt.p()),
                        ])?;
                        k.launch(g, "llmrq_down_sparse_lq4_64", ((c.d / 512) as u32, 48, 1), 128, 0, &[
                            A::P(l.down.p), A::P(self.s.act_idx.p()), A::P(self.s.act_val.p()), A::P(self.s.d_cnt.p()),
                            A::I(c.d as i32), A::P(dst),
                        ])?;
                    } else if l.down.ty == 10 {
                        k.launch(g, "llmrq_silu_h_t", (c.ff.div_ceil(256) as u32, 1, 1), 256, 0, &[
                            A::P(self.s.y.p()), A::I(c.ff as i32), A::I(m as i32), A::P(self.s.h_buf.p()),
                        ])?;
                        let dn_seq = if m <= 8 { "llmrq_down_lq3t_seq8" } else { "llmrq_down_lq3t_seq16" };
                        k.launch(g, dn_seq, ((c.d / 512) as u32, 32, 1), 256, 0, &[
                            A::P(l.down.p), A::P(self.s.h_buf.p()), A::I(c.ff as i32),
                            A::I(c.d as i32), A::I(m as i32), A::P(dst),
                        ])?;
                    } else {
                        k.launch(g, "llmrq_silu_rms_b", (m as u32, 1, 1), 1024, 0, &[
                            A::P(self.s.y.p()), A::I(c.ff as i32), A::P(self.s.h_buf.p()), A::P(self.s.d_rms.p()), A::P(self.s.d_cnt.p()),
                        ])?;
                        k.launch(g, "llmrq_compact_b", (c.ff.div_ceil(256) as u32, 1, 1), 256, 0, &[
                            A::P(self.s.h_buf.p()), A::I(c.ff as i32), A::I(m as i32), A::P(self.s.d_rms.p()), A::F(self.thresh_mul),
                            A::P(self.s.act_idx.p()), A::P(self.s.act_val.p()), A::P(self.s.d_cnt.p()),
                        ])?;
                        k.launch(g, "llmrq_down_sparse_mma", ((c.d / 512) as u32, 48, 1), 128, 0, &[
                            A::P(l.down.p), A::P(self.s.act_idx.p()), A::P(self.s.act_val.p()), A::P(self.s.d_cnt.p()),
                            A::I(c.d as i32), A::I(m as i32), A::P(dst),
                        ])?;
                    }
                    if has_pn {
                        let (wn, hn_had) = next_norm(&mut pre_normed);
                        k.launch(g, "llm_rms_norm_add_q8_xs_had", (m as u32, 1, 1), 1024, 0, &[
                            A::P(x), A::P(dst), A::P(l.ffn_post_norm), A::P(wn),
                            A::I(c.d as i32), A::F(c.post_norm_eps), A::F(c.eps), A::I(1), A::I(hn_had),
                            A::P(self.s.xq.p()), A::P(self.s.xd.p()), A::P(self.s.xs.p()), A::P(Ptr::NULL),
                        ])?;
                    }
                } else {
                    self.gemv_xs(g, k, &[l.gate, l.up], m, self.s.y.p(), 2 * c.ff, false)?;
                    let act_k = if c.use_gelu { "llm_geglu_q8" } else { "llm_silu_q8" };
                    k.launch(g, act_k, (c.ff.div_ceil(256) as u32, m as u32, 1), 256, 0, &[A::P(self.s.y.p()), A::I(c.ff as i32), A::P(self.s.xq.p()), A::P(self.s.xd.p())])?;
                    if l.ffn_post_norm.0 != 0 {
                        self.gemv(g, k, &[l.down], m, self.s.y.p(), c.d, false)?;
                        let (wn, hn_had) = next_norm(&mut pre_normed);
                        k.launch(g, "llm_rms_norm_add_q8_xs_had", (m as u32, 1, 1), 1024, 0, &[
                            A::P(x), A::P(self.s.y.p()), A::P(l.ffn_post_norm), A::P(wn),
                            A::I(c.d as i32), A::F(c.post_norm_eps), A::F(c.eps), A::I(0), A::I(hn_had),
                            A::P(self.s.xq.p()), A::P(self.s.xd.p()), A::P(self.s.xs.p()), A::P(Ptr::NULL),
                        ])?;
                    } else {
                        self.gemv(g, k, &[l.down], m, x, c.d, true)?;
                    }
                }
            } else {
                let hn = self.s.hn.p();
                let qkv_nohad = l.q.ty == 9 && l.k.ty == 9 && l.v.ty == 9 && l.attn_gate.map_or(true, |ag| ag.ty == 9);
                if !pre_normed {
                    k.launch(g, "llm_norm_h_had", (m as u32, 1, 1), 256, 0, &[
                        A::P(x), A::P(l.attn_norm), A::I(c.d as i32), A::F(c.eps), A::I(qkv_nohad as i32), A::P(hn),
                    ])?;
                }
                pre_normed = false;
                let qkv = self.s.qkvh.p();
                self.linear_h_ex(g, k, &l.q, hn, m, qkv, s_qkv, 0, 0.0, true, qkv_nohad)?;
                self.linear_h_ex(g, k, &l.k, hn, m, qkv, s_qkv, qd, 0.0, true, qkv_nohad)?;
                self.linear_h_ex(g, k, &l.v, hn, m, qkv, s_qkv, qd + kvd, 0.0, true, qkv_nohad)?;
                if let Some(ag) = l.attn_gate {
                    self.linear_h_ex(g, k, &ag, hn, m, self.s.gu.p(), qd, 0, 0.0, true, qkv_nohad)?;
                }
                if l.bqkv.0 != 0 {
                    k.launch(g, "llm_add_bias", ((m * s_qkv).div_ceil(256) as u32, 1, 1), 256, 0, &[A::P(Ptr::NULL), A::P(qkv), A::P(l.bqkv), A::I(m as i32), A::I(s_qkv as i32)])?;
                }
                if l.q_norm.0 != 0 && l.k_norm.0 != 0 {
                    k.launch(g, "llm_qk_norm", (m as u32, (c.h + c.hk) as u32, 1), c.hd as u32, 0, &[
                        A::P(Ptr::NULL), A::P(qkv), A::P(l.q_norm), A::P(l.k_norm),
                        A::I(c.h as i32), A::I(c.hk as i32), A::I(c.hd as i32), A::I(c.hd_src as i32),
                        A::I(s_qkv as i32), A::F(c.eps),
                    ])?;
                }
                self.rope(g, k, None, Some(qkv), m, pos0, None, Some(self.s.qh.p()), li)?;
                let (kp, vp, flash_pos0) = if kv_ring > 0 {
                    let k_start = (pos0 + 1).saturating_sub(sw as usize);
                    let n_pos = pos0 + m - k_start;
                    let kd = self.s.kvdeq.as_ref().unwrap();
                    let deq_cap = self.kv.cap.max(self.kv.swa_ring);
                    let kd0 = kd.p();
                    let vd0 = Ptr(kd0.0 + (deq_cap * kvd * 2) as u64);
                    let total = n_pos * kvd;
                    k.launch(g, "llm_kv_deq_ring", (total.div_ceil(256) as u32, 1, 1), 256, 0, &[
                        A::P(kvp[0]), A::P(kvp[2]), A::P(kvp[3]), A::P(kd0),
                        A::I(k_start as i32), A::I(n_pos as i32), A::I(kvd as i32), A::I(kv_ring), A::I(kv8),
                    ])?;
                    k.launch(g, "llm_kv_deq_ring", (total.div_ceil(256) as u32, 1, 1), 256, 0, &[
                        A::P(kvp[1]), A::P(kvp[4]), A::P(kvp[5]), A::P(vd0),
                        A::I(k_start as i32), A::I(n_pos as i32), A::I(kvd as i32), A::I(kv_ring), A::I(kv8),
                    ])?;
                    (kd0, vd0, pos0 - k_start)
                } else if let Some(kd) = &self.s.kvdeq {
                    let nk = pos0 + m;
                    let n = (nk * kvd) as i64;
                    let deq_cap = self.kv.cap.max(self.kv.swa_ring);
                    let kd0 = kd.p();
                    let vd0 = Ptr(kd0.0 + (deq_cap * kvd * 2) as u64);
                    k.launch(g, "llm_kv_deq", ((n as usize).div_ceil(256) as u32, 1, 1), 256, 0, &[A::P(kvp[2]), A::P(kvp[3]), A::P(kd0), A::L(n), A::I(kv8)])?;
                    k.launch(g, "llm_kv_deq", ((n as usize).div_ceil(256) as u32, 1, 1), 256, 0, &[A::P(kvp[4]), A::P(kvp[5]), A::P(vd0), A::L(n), A::I(kv8)])?;
                    (kd0, vd0, pos0)
                } else {
                    (kvp[0], kvp[1], pos0)
                };
                let scale_log2 = c.attn_scale() * std::f32::consts::LOG2_E;
                k.launch(g, "llm_flash", (m.div_ceil(64) as u32, c.h as u32, 1), 128, 2 * 64 * (128 + 8) * 2, &[
                    A::P(self.s.qh.p()), A::P(kp), A::P(vp), A::P(hn), A::I(m as i32), A::I(flash_pos0 as i32), A::I(c.h as i32), A::I(c.hk as i32),
                    A::I(qd as i32), A::I(kvd as i32), A::I(qd as i32), A::F(scale_log2), A::I(sw),
                ])?;
                let o_nohad = l.o.ty == 9;
                if l.attn_gate.is_some() || o_nohad {
                    let ng = (m * qd) as i64;
                    let gp = if l.attn_gate.is_some() { self.s.gu.p() } else { Ptr::NULL };
                    k.launch(g, "llm_mul_sigm_fwht32_h", ((ng as usize).div_ceil(256) as u32, 1, 1), 256, 0, &[
                        A::P(hn), A::P(gp), A::L(ng), A::I(o_nohad as i32),
                    ])?;
                }
                let mlp_nohad = l.gate.ty == 9 && l.up.ty == 9;
                if l.attn_post_norm.0 != 0 {
                    self.linear_h_ex(g, k, &l.o, hn, m, self.s.gu.p(), c.d, 0, 0.0, true, o_nohad)?;
                    k.launch(g, "llm_rms_norm_add_norm_h_had", (m as u32, 1, 1), 256, 0, &[
                        A::P(x), A::P(self.s.gu.p()), A::P(l.attn_post_norm), A::P(l.ffn_norm),
                        A::I(c.d as i32), A::F(c.post_norm_eps), A::F(c.eps), A::I(0), A::I(mlp_nohad as i32), A::P(hn),
                    ])?;
                } else {
                    self.linear_h_ex(g, k, &l.o, hn, m, x, c.d, 0, 1.0, false, o_nohad)?;
                    k.launch(g, "llm_norm_h_had", (m as u32, 1, 1), 256, 0, &[
                        A::P(x), A::P(l.ffn_norm), A::I(c.d as i32), A::F(c.eps), A::I(mlp_nohad as i32), A::P(hn),
                    ])?;
                }
                let gu = self.s.gu.p();
                self.linear_h_ex(g, k, &l.gate, hn, m, gu, 2 * c.ff, 0, 0.0, true, mlp_nohad)?;
                self.linear_h_ex(g, k, &l.up, hn, m, gu, 2 * c.ff, c.ff, 0.0, true, mlp_nohad)?;
                if !c.use_gelu && c.ff % 8 == 0 {
                    k.launch(g, "llm_silu_h8", ((c.ff / 8).div_ceil(256) as u32, m as u32, 1), 256, 0, &[
                        A::P(gu), A::I(c.ff as i32), A::P(hn),
                    ])?;
                } else {
                    let n = m * c.ff;
                    let act_h = if c.use_gelu { "llm_geglu_h" } else { "llm_silu_h" };
                    k.launch(g, act_h, (n.div_ceil(256) as u32, 1, 1), 256, 0, &[A::P(gu), A::I(c.ff as i32), A::I(m as i32), A::P(hn)])?;
                }
                let dn_nohad = l.down.ty == 10;
                if l.ffn_post_norm.0 != 0 {
                    self.linear_h_ex(g, k, &l.down, hn, m, gu, c.d, 0, 0.0, true, dn_nohad)?;
                    let (wn, next_had) = if li + 1 < self.layers.len() {
                        let nl = &self.layers[li + 1];
                        let nh = nl.q.ty == 9 && nl.k.ty == 9 && nl.v.ty == 9 && nl.attn_gate.map_or(true, |ag| ag.ty == 9);
                        pre_normed = true;
                        (nl.attn_norm, nh as i32)
                    } else {
                        (Ptr::NULL, 0)
                    };
                    k.launch(g, "llm_rms_norm_add_norm_h_had", (m as u32, 1, 1), 256, 0, &[
                        A::P(x), A::P(gu), A::P(l.ffn_post_norm), A::P(wn),
                        A::I(c.d as i32), A::F(c.post_norm_eps), A::F(c.eps), A::I(dn_nohad as i32), A::I(next_had), A::P(hn),
                    ])?;
                } else if dn_nohad {
                    self.linear_h_ex(g, k, &l.down, hn, m, gu, c.d, 0, 0.0, false, true)?;
                    let nd = (m * c.d) as i64;
                    k.launch(g, "llm_fwht32_add", ((nd as usize).div_ceil(256) as u32, 1, 1), 256, 0, &[A::P(x), A::P(gu), A::L(nd)])?;
                } else {
                    self.linear_h_ex(g, k, &l.down, hn, m, x, c.d, 0, 1.0, false, false)?;
                }
            }
            if let Some((cap_layers, cap_buf)) = capture {
                if let Some(ci) = cap_layers.iter().position(|&id| id == li) {
                    let n_cap = cap_layers.len();
                    k.launch(g, "llm_cap_hidden", (c.d.div_ceil(256) as u32, m as u32, 1), 256, 0, &[
                        A::P(x), A::P(cap_buf), A::I(c.d as i32), A::I(n_cap as i32), A::I(ci as i32),
                    ])?;
                }
            }
            if std::env::var_os("LLMRS_DEBUG").is_some() {
                g.sync()?;
                let xs = g.download::<f32>(x, c.d)?;
                eprintln!("[llm dbg] layer {li} host {} x[0..4] {:?} max {:.2}", on_host, &xs[..4], xs.iter().fold(0f32, |a, b| a.max(b.abs())));
            }
            if on_host {
                let j = rank[li];
                self.ev_done[j % 2].record(g)?;
                if j + 2 < host.len() {
                    self.copy_layer(g, host[j + 2], j % 2)?;
                }
            }
        }
        if !small {
            g.set_l2_persist(Ptr::NULL, 0, 0.0);
        }
        // start copying the next forward's first streamed layers right away
        if !host.is_empty() {
            for j in 0..host.len().min(2) {
                self.copy_layer(g, host[j], j % 2)?;
            }
            self.prefetched.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(out) = all_logits {
            if small && m <= 16 && self.output.ty == 5 {
                if !pre_normed {
                    k.launch(g, "llmrq_norm_q8_xs_had", (m as u32, 1, 1), 1024, 0, &[
                        A::P(x), A::P(self.out_norm), A::I(c.d as i32), A::F(c.eps), A::I(0),
                        A::P(self.s.xq.p()), A::P(self.s.xd.p()), A::P(self.s.xs.p()), A::P(Ptr::NULL), A::P(Ptr::NULL),
                    ])?;
                }
                let out_k = if m <= 8 { "llmrq_gemm8_lq4_out" } else { "llmrq_gemm16_lq4" };
                k.launch(g, out_k, (self.output.n.div_ceil(32) as u32, 1, 1), 128, 0, &[
                    A::P(self.output.p), A::I(self.output.n as i32), A::P(Ptr::NULL), A::I(0),
                    A::P(self.s.xq.p()), A::P(self.s.xd.p()), A::P(self.s.xs.p()),
                    A::P(out), A::P(Ptr::NULL), A::I(self.output.k as i32), A::I(self.output.n as i32), A::I(0),
                    A::I(0), A::I(m as i32), A::F(c.logit_scale), A::F(c.final_logit_softcapping),
                ])?;
            } else {
                let hn = self.s.hn.p();
                k.launch(g, "llm_norm_h", (m as u32, 1, 1), 256, 0, &[A::P(x), A::P(self.out_norm), A::I(c.d as i32), A::F(c.eps), A::P(hn)])?;
                self.linear_h(g, k, &self.output, hn, m, out, self.output.n, 0, 0.0, false)?;
                if c.logit_scale != 1.0 || c.final_logit_softcapping > 0.0 {
                    let total = (m * self.output.n) as i64;
                    k.launch(g, "llm_logit_scale_softcap", ((total as usize).div_ceil(256) as u32, 1, 1), 256, 0, &[
                        A::P(out), A::L(total), A::F(c.logit_scale), A::F(c.final_logit_softcapping),
                    ])?;
                }
            }
        }
        if want_logits {
            let n = if rows { m } else { 1 };
            let dst = if rows { self.s.y.p() } else { self.s.logits.p() };
            let had_out = if self.output.ty == 9 { 1 } else { 0 };
            if !pre_normed {
                let xl = Ptr(x.0 + ((m - n) * c.d * 4) as u64);
                k.launch(g, "llmrq_norm_q8_xs_had", (n as u32, 1, 1), 1024, 0, &[
                    A::P(xl), A::P(self.out_norm), A::I(c.d as i32), A::F(c.eps), A::I(had_out),
                    A::P(self.s.xq.p()), A::P(self.s.xd.p()), A::P(self.s.xs.p()), A::P(Ptr::NULL), A::P(Ptr::NULL),
                ])?;
            }
            if n == 1 && (self.output.ty == 5 || self.output.ty == 9) {
                self.gemv_lq_4(g, k, &[(self.output, dst)], false, c.logit_scale, c.final_logit_softcapping)?;
            } else {
                self.gemv_xs(g, k, &[self.output], n, dst, self.output.n, false)?;
                if c.logit_scale != 1.0 || c.final_logit_softcapping > 0.0 {
                    let total = (n * self.output.n) as i64;
                    k.launch(g, "llm_logit_scale_softcap", ((total as usize).div_ceil(256) as u32, 1, 1), 256, 0, &[
                        A::P(dst), A::L(total), A::F(c.logit_scale), A::F(c.final_logit_softcapping),
                    ])?;
                }
            }
        }
        Ok(())
    }

    /// Final hidden state `[D]` of the last processed token.
    pub fn last_hidden(&self, g: &Gpu, last_chunk_len: usize) -> Result<Vec<f32>> {
        let d = self.cfg.d;
        let off = last_chunk_len.saturating_sub(1) * d;
        g.download::<f32>(self.s.x.p().f32(off), d)
    }

    /// Microbenchmark of the decode kernels on layer 0 (event timed, `iters` launches each).
    pub fn bench_kernels(&self, g: &Gpu, k: &Kern, iters: usize) -> Result<()> {
        let c = &self.cfg;
        let l = self.at(0, self.dev[0].as_ref().map_or(0, |d| d.p().0));
        let e0 = Event::new()?;
        let e1 = Event::new()?;
        let wb = |w: &[Wt]| w.iter().map(|w| row_bytes(w.ty, w.k) * w.n).sum::<usize>();
        // cycle through all resident layers so the weights come from DRAM, not L2
        let res: Vec<Layer> = (0..self.layers.len()).filter_map(|i| self.dev[i].as_ref().map(|d| self.at(i, d.p().0))).collect();
        let cases: Vec<(&str, Vec<Vec<Wt>>, usize)> = vec![
            ("qkv", res.iter().map(|l| vec![l.q, l.k, l.v]).collect(), c.qkv()),
            ("o", res.iter().map(|l| vec![l.o]).collect(), c.d),
            ("gate|up", res.iter().map(|l| vec![l.gate, l.up]).collect(), 2 * c.ff),
            ("down", res.iter().map(|l| vec![l.down]).collect(), c.d),
            ("output", vec![vec![self.output]], self.output.n),
        ];
        let mut total = 0f32;
        for (name, segs, ldy) in &cases {
            // activations: any finite int8 values
            g.memset(self.s.xq.p(), 8 * c.d.max(c.ff))?;
            g.memset(self.s.xd.p(), 8 * c.d.max(c.ff) / 32 * 4)?;
            self.gemv(g, k, &segs[0], 1, self.s.y.p(), *ldy, false)?;
            e0.record(g)?;
            for i in 0..iters {
                self.gemv(g, k, &segs[i % segs.len()], 1, self.s.y.p(), *ldy, false)?;
            }
            e1.record(g)?;
            let ms = e1.ms_since(&e0)? / iters as f32;
            let by = wb(&segs[0]);
            if *name != "output" {
                total += ms;
            }
            eprintln!("[kbench] gemv {name:8} {:7.2} MB  {:.4} ms  {:6.1} GB/s", by as f64 / 1e6, ms, by as f64 / ms as f64 / 1e6);
        }
        eprintln!("[kbench] gemv per layer {total:.4} ms -> x{} layers {:.2} ms", c.n_layer, total * c.n_layer as f32);
        {
            // plain streaming read over the gate|up weights of several layers (ceiling for the GEMVs)
            let n = (row_bytes(l.gate.ty, l.gate.k) * l.gate.n / 16) as i64;
            for &bl in &[256u32, 512, 1024] {
                for gm in [4u32, 8, 16] {
                    let grid = g.sms as u32 * gm;
                    e0.record(g)?;
                    for i in 0..iters {
                        let w = res[i % res.len()].gate.p;
                        k.launch(g, "llm_readbw", (grid, 1, 1), bl, 0, &[A::P(w), A::L(n), A::P(self.s.dpos.p())])?;
                    }
                    e1.record(g)?;
                    let ms = e1.ms_since(&e0)? / iters as f32;
                    eprintln!("[kbench] readbw block {bl} grid {grid}: {:6.1} GB/s", (n * 16) as f64 / ms as f64 / 1e6);
                }
            }
        }
        {
            // prefill pieces for one layer at m = chunk rows
            let m = self.s.chunk;
            let hn = self.s.hn.p();
            g.memset(hn, m * c.d.max(c.ff) * 2)?;
            let it = 5;
            let time = |f: &dyn Fn() -> Result<()>| -> Result<f32> {
                f()?;
                e0.record(g)?;
                for _ in 0..it {
                    f()?;
                }
                e1.record(g)?;
                Ok(e1.ms_since(&e0)? / it as f32)
            };
            let full = time(&|| {
                for (i, w) in [l.q, l.k, l.v, l.o, l.gate, l.up, l.down].iter().enumerate() {
                    let out = if i == 6 || i == 3 { self.s.x.p() } else { self.s.gu.p() };
                    self.linear_h(g, k, w, hn, m, out, w.n, 0, 0.0, !(i == 6 || i == 3))?;
                }
                Ok(())
            })?;
            let deq = time(&|| {
                for w in [l.q, l.k, l.v, l.o, l.gate, l.up, l.down] {
                    let rows = (self.s.deq_bytes / (w.k * 2)).min(w.n);
                    let mut r0 = 0;
                    while r0 < w.n {
                        let rr = rows.min(w.n - r0);
                        k.launch(g, "llm_deq_h", ((rr * w.k / 8).div_ceil(256) as u32, 1, 1), 256, 0,
                            &[A::P(Ptr(w.p.0 + (r0 * row_bytes(w.ty, w.k)) as u64)), A::I(w.ty), A::I(w.k as i32), A::I(rr as i32), A::P(self.s.deq.p())])?;
                        r0 += rr;
                    }
                }
                Ok(())
            })?;
            let flops = 2.0 * m as f64 * (c.qkv() * c.d + c.d * c.d + 3 * c.ff * c.d) as f64;
            eprintln!("[kbench] prefill linears m={m}: {full:.2} ms/layer ({:.1} TFLOPS incl. dequant); dequant alone {deq:.2} ms -> x{} layers {:.0} ms",
                flops / full as f64 / 1e9, c.n_layer, full * c.n_layer as f32);
            for &p0 in &[0usize, 1536, 3584] {
                if p0 + m > self.kv.cap {
                    continue;
                }
                let kvp = self.kv_ptrs(0);
                let (kp, vp) = match &self.s.kvdeq {
                    Some(kd) => (kd.p(), Ptr(kd.p().0 + (self.kv.cap * c.kvd() * 2) as u64)),
                    None => (kvp[0], kvp[1]),
                };
                let fl = time(&|| {
                    k.launch(g, "llm_flash", (m.div_ceil(64) as u32, c.h as u32, 1), 128, 2 * 64 * (128 + 8) * 2, &[
                        A::P(self.s.qh.p()), A::P(kp), A::P(vp), A::P(hn), A::I(m as i32), A::I(p0 as i32), A::I(c.h as i32), A::I(c.hk as i32),
                        A::I(c.qd() as i32), A::I(c.kvd() as i32), A::I(c.qd() as i32), A::F(0.1),
                    ])
                })?;
                eprintln!("[kbench] flash m={m} pos0={p0}: {fl:.3} ms/layer");
            }
        }
        let smalls: Vec<(&str, Box<dyn Fn() -> Result<()>>)> = vec![
            ("norm_q8", Box::new(|| k.launch(g, "llm_norm_q8", (1, 1, 1), 1024, 0, &[A::P(self.s.x.p()), A::P(l.attn_norm), A::I(c.d as i32), A::F(c.eps), A::P(self.s.xq.p()), A::P(self.s.xd.p())]))),
            ("silu_q8", Box::new(|| k.launch(g, "llm_silu_q8", (c.ff.div_ceil(256) as u32, 1, 1), 256, 0, &[A::P(self.s.y.p()), A::I(c.ff as i32), A::P(self.s.xq.p()), A::P(self.s.xd.p())]))),
        ];
        g.memset(self.s.x.p(), c.d * 4)?;
        for (name, f) in &smalls {
            f()?;
            e0.record(g)?;
            for _ in 0..iters {
                f()?;
            }
            e1.record(g)?;
            eprintln!("[kbench] {name:8} {:.4} ms", e1.ms_since(&e0)? / iters as f32);
        }
        Ok(())
    }

    /// DMA a host layer's weights into its VRAM slot on the copy stream.
    fn copy_layer(&self, g: &Gpu, l: usize, sl: usize) -> Result<()> {
        let (off, bytes) = (self.layers[l].host_off, self.layers[l].bytes);
        self.ev_done[sl].wait_on(g.copy_stream)?;
        ck(unsafe { crate::ffi::cuMemcpyHtoDAsync_v2(self.slots[sl].p().0, (self.host_ptr + off) as *const c_void, bytes, g.copy_stream) }, "layer stream copy")?;
        self.ev_copy[sl].record_on(g.copy_stream)
    }

    fn rope(&self, g: &Gpu, k: &Kern, qkvf: Option<Ptr>, qkvh: Option<Ptr>, m: usize, pos0: usize, qf: Option<Ptr>, qh: Option<Ptr>, li: usize) -> Result<()> {
        let c = &self.cfg;
        let kvp = self.kv_ptrs(li);
        let kv_ring = if self.kv.swa_ring > 0 && c.layer_sw(li) > 0 { self.kv.swa_ring as i32 } else { 0 };
        k.launch(g, "llm_rope_kv", (m as u32, (c.h + 2 * c.hk) as u32, 1), (c.hd / 2) as u32, 0, &[
            A::P(qkvf.unwrap_or(Ptr::NULL)), A::P(qkvh.unwrap_or(Ptr::NULL)), A::I(m as i32), A::I(c.h as i32), A::I(c.hk as i32),
            A::I(c.hd as i32), A::I(c.layer_n_rot(li) as i32), A::I(c.rope_mode), A::P(self.s.inv_freq.p()), A::F(c.mscale), A::I(pos0 as i32),
            A::P(self.s.dpos.p()), A::P(qf.unwrap_or(Ptr::NULL)), A::P(qh.unwrap_or(Ptr::NULL)), A::I(self.kv_mode()),
            A::P(kvp[0]), A::P(kvp[1]), A::P(kvp[2]), A::P(kvp[3]), A::P(kvp[4]), A::P(kvp[5]), A::I(kv_ring),
        ])
    }
}
