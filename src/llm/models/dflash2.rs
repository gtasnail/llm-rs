//! Native DFlash-2 parallel block-diffusion speculative drafter (`DFlash2DraftModel`).
//!
//! Conditions on hidden states captured from `target_layer_ids` of the target model via
//! `fc` + `hidden_norm` + per-layer KV injection into a fixed 2048-position FP16 sliding-window
//! ring buffer (~42 MB VRAM total even at 256K target context). Drafts a full 16-token block in
//! one forward pass with grouped dynamic causal convolutions and low-rank Viterbi path selection.
use crate::llm::gguf::{GType, Gguf, TensorInfo};
use crate::llm::kern::{
    cuGraphDestroy, cuGraphExecDestroy, cuGraphInstantiateWithFlags, cuGraphLaunch,
    cuStreamBeginCapture_v2, cuStreamEndCapture, Kern,
};
use super::dense::{convert, gpu_format, row_bytes, Model, Wt};
use crate::err::Result;
use crate::gpu::{ck, Buf, Gpu, Ptr, A};
use crate::{anyhow, bail};
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;

struct GraphExec(*mut c_void);
impl Drop for GraphExec {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { cuGraphExecDestroy(self.0) };
        }
    }
}

pub struct DFlash2Cfg {
    pub d: usize,
    pub ff: usize,
    pub n_layer: usize,
    pub h: usize,
    pub hk: usize,
    pub hd: usize,
    pub eps: f32,
    pub rope_base: f32,
    pub sliding_window: usize,
    pub vocab: usize,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub target_layer_ids: Vec<usize>,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
}

struct DraftLayer {
    attn_norm: Ptr,
    ffn_norm: Ptr,
    q_norm: Ptr,
    k_norm: Ptr,
    q: Wt,
    k: Wt,
    v: Wt,
    o: Wt,
    gate: Wt,
    up: Wt,
    down: Wt,
    attn_conv_base: Option<Ptr>,
    attn_conv_proj: Option<Wt>,
    mlp_conv_base: Option<Ptr>,
    mlp_conv_proj: Option<Wt>,
    kc: Buf,
    vc: Buf,
}

struct Selector {
    hidden_proj: Wt,
    rank: usize,
    top_k: usize,
    /// Host Q8_0 rows `[vocab, rank]` (34 bytes per 32 elements)
    pred_q8: Vec<u8>,
    succ_q8: Vec<u8>,
}

pub struct DFlash2 {
    pub cfg: DFlash2Cfg,
    fc: Wt,
    hidden_norm: Ptr,
    norm: Ptr,
    layers: Vec<DraftLayer>,
    selector: Option<Selector>,
    inv_freq: Buf,
    _vram: Vec<Buf>,
    // Scratch buffers
    ids: Buf,
    x: Buf,
    hn: Buf,
    conv_tmp: Buf,
    dk: Buf,
    qkvh: Buf,
    gu: Buf,
    deq: Buf,
    deq_bytes: usize,
    xq: Buf,
    xd: Buf,
    xs: Buf,
    /// Reusable target hidden capture buffer `[cap_max, n_cap * d]` fp16
    pub cap_buf: Buf,
    cap_max: usize,
    ingest_max: usize,
    /// Reusable target verify logits `[block_size, vocab]` fp32
    pub verify_logits: Buf,
    /// Draft block logits `[block_size, vocab]` fp32 (reuses `verify_logits`!)
    top16_buf: Buf,
    sel_h: Buf,
    ctx_k: Buf,
    ctx_v: Buf,
    /// `[pos, ctx_start, ctx_len]` on device so `propose` can run inside a CUDA graph
    dmeta: Buf,
    propose_graphs: HashMap<(usize, bool, u64, u64), GraphExec>,
    /// Number of committed context tokens currently tracked (`0..ctx_pos` in target)
    pub ctx_pos: usize,
    pub vram_bytes: usize,
}

fn load_vec_f32(g: &Gpu, gg: &Gguf, name: &str, vram: &mut Vec<Buf>) -> Result<Ptr> {
    let t = gg.tensor(name).ok_or_else(|| anyhow!("dflash2 missing tensor {name}"))?;
    let src = gg.data(t);
    let v: Vec<f32> = match t.ty {
        GType::F32 => src.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
        GType::F16 => src.chunks_exact(2).map(|c| crate::sys::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        GType::BF16 => src.chunks_exact(2).map(|c| crate::sys::bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        o => bail!("dflash2 tensor {name} unexpected type {}", o.name()),
    };
    let b = g.upload(&v)?;
    let p = b.p();
    vram.push(b);
    Ok(p)
}

fn load_wt(g: &Gpu, gg: &Gguf, t: &TensorInfo, vram: &mut Vec<Buf>, stage: &mut Vec<u8>) -> Result<Wt> {
    let (ty, bytes) = gpu_format(t)?;
    stage.resize(bytes, 0);
    convert(t, gg.data(t), stage)?;
    let b = g.alloc(bytes)?;
    g.htod_raw(b.p(), stage.as_ptr(), bytes)?;
    let p = b.p();
    vram.push(b);
    Ok(Wt { p, ty, n: t.n_rows(), k: t.row_len() })
}

fn deq_q8_row(raw: &[u8], row: usize, cols: usize, out: &mut [f32]) {
    let rb = (cols / 32) * 34;
    let src = &raw[row * rb..(row + 1) * rb];
    for blk in 0..(cols / 32) {
        let b = &src[blk * 34..(blk + 1) * 34];
        let d = crate::sys::f16::from_le_bytes([b[0], b[1]]).to_f32();
        for j in 0..32 {
            out[blk * 32 + j] = (b[2 + j] as i8 as f32) * d;
        }
    }
}

impl DFlash2 {
    pub fn is_dflash2_file(path: &Path) -> bool {
        Gguf::open(path, true).map(|g| g.arch() == "dflash2").unwrap_or(false)
    }

    pub fn load(g: &Gpu, path: &Path) -> Result<Self> {
        let gg = Gguf::open(path, false)?;
        if gg.arch() != "dflash2" {
            bail!("expected dflash2 archive, got '{}'", gg.arch());
        }
        let need = |k: &str| gg.au(k).ok_or_else(|| anyhow!("dflash2 missing dflash2.{k}"));
        let d = need("embedding_length")? as usize;
        let ff = need("feed_forward_length")? as usize;
        let n_layer = need("block_count")? as usize;
        let h = need("attention.head_count")? as usize;
        let hk = gg.au("attention.head_count_kv").unwrap_or(h as u64) as usize;
        let hd = gg.au("attention.key_length").unwrap_or(128) as usize;
        let eps = gg.af("attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32;
        let rope_base = gg.af("rope.freq_base").unwrap_or(500_000.0) as f32;
        let sliding_window = gg.au("attention.sliding_window").unwrap_or(2048) as usize;
        let vocab = need("vocab_size")? as usize;
        let block_size = gg.au("block_size").unwrap_or(16) as usize;
        let mask_token_id = gg.au("mask_token_id").unwrap_or(0) as u32;
        let conv_kernel_size = gg.au("conv_kernel_size").unwrap_or(2) as usize;
        let conv_group_size = gg.au("conv_group_size").unwrap_or(16) as usize;
        let selector_rank = gg.au("selector_rank").unwrap_or(256) as usize;
        let selector_top_k = gg.au("selector_top_k").unwrap_or(16) as usize;
        let layer_shift: isize = std::env::var("LLMRS_DF2_LAYER_SHIFT")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let target_layer_ids: Vec<usize> = gg
            .get("dflash2.target_layer_ids")
            .and_then(|v| v.as_arr())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_u64().map(|n| (n as isize + layer_shift).max(0) as usize))
                    .collect()
            })
            .unwrap_or_default();

        if hd != 128 {
            bail!("dflash2 head_dim {hd} != 128");
        }
        if target_layer_ids.is_empty() {
            bail!("dflash2 missing target_layer_ids");
        }

        let cfg = DFlash2Cfg {
            d, ff, n_layer, h, hk, hd, eps, rope_base, sliding_window, vocab, block_size,
            mask_token_id, target_layer_ids, conv_kernel_size, conv_group_size,
            selector_rank, selector_top_k,
        };

        let mut vram: Vec<Buf> = Vec::new();
        let mut stage: Vec<u8> = Vec::new();
        let mut total_vram = 0usize;

        let fc_t = gg.tensor("fc.weight").ok_or_else(|| anyhow!("dflash2 missing fc.weight"))?;
        let fc = load_wt(g, &gg, fc_t, &mut vram, &mut stage)?;
        let hidden_norm = load_vec_f32(g, &gg, "hidden_norm.weight", &mut vram)?;
        let norm = load_vec_f32(g, &gg, "norm.weight", &mut vram)?;

        let ring = sliding_window.max(256);
        let kvd = hk * hd;
        let kv_buf_bytes = ring * kvd * 2;
        let mut layers = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            let bp = format!("blk.{il}.");
            let attn_norm = load_vec_f32(g, &gg, &format!("{bp}attn_norm.weight"), &mut vram)?;
            let ffn_norm = load_vec_f32(g, &gg, &format!("{bp}ffn_norm.weight"), &mut vram)?;
            let q_norm = load_vec_f32(g, &gg, &format!("{bp}attn_q_norm.weight"), &mut vram)?;
            let k_norm = load_vec_f32(g, &gg, &format!("{bp}attn_k_norm.weight"), &mut vram)?;
            let lw = |n: &str, vram: &mut Vec<Buf>, stage: &mut Vec<u8>| -> Result<Wt> {
                let full = format!("{bp}{n}");
                let t = gg.tensor(&full).ok_or_else(|| anyhow!("dflash2 missing {full}"))?;
                load_wt(g, &gg, t, vram, stage)
            };
            let q = lw("attn_q.weight", &mut vram, &mut stage)?;
            let k = lw("attn_k.weight", &mut vram, &mut stage)?;
            let v = lw("attn_v.weight", &mut vram, &mut stage)?;
            let o = lw("attn_output.weight", &mut vram, &mut stage)?;
            let gate = lw("ffn_gate.weight", &mut vram, &mut stage)?;
            let up = lw("ffn_up.weight", &mut vram, &mut stage)?;
            let down = lw("ffn_down.weight", &mut vram, &mut stage)?;
            let attn_conv_base = if gg.tensor(&format!("{bp}attn_conv_base")).is_some() {
                Some(load_vec_f32(g, &gg, &format!("{bp}attn_conv_base"), &mut vram)?)
            } else {
                None
            };
            let attn_conv_proj = if let Some(t) = gg.tensor(&format!("{bp}attn_conv_proj.weight")) {
                Some(load_wt(g, &gg, t, &mut vram, &mut stage)?)
            } else {
                None
            };
            let mlp_conv_base = if gg.tensor(&format!("{bp}mlp_conv_base")).is_some() {
                Some(load_vec_f32(g, &gg, &format!("{bp}mlp_conv_base"), &mut vram)?)
            } else {
                None
            };
            let mlp_conv_proj = if let Some(t) = gg.tensor(&format!("{bp}mlp_conv_proj.weight")) {
                Some(load_wt(g, &gg, t, &mut vram, &mut stage)?)
            } else {
                None
            };
            let kc = g.alloc(kv_buf_bytes)?;
            let vc = g.alloc(kv_buf_bytes)?;
            total_vram += 2 * kv_buf_bytes;
            layers.push(DraftLayer {
                attn_norm, ffn_norm, q_norm, k_norm,
                q, k, v, o, gate, up, down,
                attn_conv_base, attn_conv_proj, mlp_conv_base, mlp_conv_proj,
                kc, vc,
            });
        }

        let selector = if let (Some(hp_t), Some(pt), Some(st_t)) = (
            gg.tensor("selector.hidden_proj.weight"),
            gg.tensor("selector.pred_codebook"),
            gg.tensor("selector.succ_codebook"),
        ) {
            if pt.ty == GType::Q8_0 && st_t.ty == GType::Q8_0 {
                let hidden_proj = load_wt(g, &gg, hp_t, &mut vram, &mut stage)?;
                Some(Selector {
                    hidden_proj,
                    rank: selector_rank,
                    top_k: selector_top_k.min(16),
                    pred_q8: gg.data(pt).to_vec(),
                    succ_q8: gg.data(st_t).to_vec(),
                })
            } else {
                None
            }
        } else {
            None
        };

        let half = hd / 2;
        let inv_freq_v: Vec<f32> = (0..half).map(|i| rope_base.powf(-2.0 * i as f32 / hd as f32)).collect();
        let inv_freq = g.upload(&inv_freq_v)?;

        let qd = h * hd;
        let s_qkv = qd + 2 * kvd;
        let conv_proj_rows = 2 * conv_kernel_size * (d / conv_group_size);
        let cap_max = 1024usize.max(block_size);
        let ingest_max = 256usize.max(block_size);
        let n_cap = cfg.target_layer_ids.len();
        let deq_bytes = 8 << 20;
        let max_q8_k = (n_cap * d).max(ff);

        let ids = g.alloc(block_size * 4)?;
        let x = g.alloc(ingest_max * d * 4)?;
        let hn = g.alloc((ingest_max * d).max(block_size * max_q8_k) * 2)?;
        let conv_tmp = g.alloc(block_size * d * 2)?;
        let dk = g.alloc(block_size * conv_proj_rows * 4)?;
        let qkvh = g.alloc(block_size * s_qkv * 2)?;
        let gu = g.alloc(block_size * (2 * ff * 2).max(d * 4))?;
        let deq = g.alloc(deq_bytes)?;
        let xq = g.alloc(block_size * max_q8_k)?;
        let xd = g.alloc(block_size * (max_q8_k / 32) * 4)?;
        let xs = g.alloc(block_size * (max_q8_k / 32) * 4)?;
        let cap_buf = g.alloc(cap_max * n_cap * d * 2)?;
        let verify_logits = g.alloc(block_size * vocab * 4)?;
        let top16_buf = g.alloc(block_size * 32 * 4)?;
        let sel_h = g.alloc(block_size * selector_rank * 4)?;
        let ctx_k = g.alloc(ingest_max * kvd * 2)?;
        let ctx_v = g.alloc(ingest_max * kvd * 2)?;
        let dmeta = g.alloc(16)?;

        for b in &vram {
            total_vram += b.bytes;
        }
        total_vram += inv_freq.bytes + ids.bytes + x.bytes + hn.bytes + conv_tmp.bytes + dk.bytes
            + qkvh.bytes + gu.bytes + deq.bytes + xq.bytes + xd.bytes + xs.bytes
            + cap_buf.bytes + verify_logits.bytes + top16_buf.bytes + sel_h.bytes
            + ctx_k.bytes + ctx_v.bytes + dmeta.bytes;

        eprintln!(
            "[dflash2] loaded {} ({} layers, block={}, target_layers={:?}, selector={}, {:.2} GB vram)",
            path.file_name().and_then(|s| s.to_str()).unwrap_or("dflash2"),
            n_layer,
            block_size,
            cfg.target_layer_ids,
            if selector.is_some() { "on" } else { "off" },
            total_vram as f64 / 1e9,
        );

        Ok(Self {
            cfg, fc, hidden_norm, norm, layers, selector, inv_freq, _vram: vram,
            ids, x, hn, conv_tmp, dk, qkvh, gu, deq, deq_bytes, xq, xd, xs,
            cap_buf, cap_max, ingest_max, verify_logits, top16_buf, sel_h, ctx_k, ctx_v,
            dmeta, propose_graphs: HashMap::new(),
            ctx_pos: 0, vram_bytes: total_vram,
        })
    }

    pub fn reset(&mut self) {
        self.ctx_pos = 0;
    }

    pub fn cap_max(&self) -> usize { self.cap_max }

    fn linear_h(&self, g: &Gpu, k: &Kern, w: &Wt, x: Ptr, m: usize, out: Ptr, ldc: usize, col0: usize, beta: f32, c16: bool) -> Result<()> {
        let rb = row_bytes(w.ty, w.k);
        let mut rps = (self.deq_bytes / (w.k * 2)).min(w.n);
        if rps < w.n {
            rps = (rps / 64 * 64).max(64);
        }
        let mut r0 = 0;
        while r0 < w.n {
            let rows = rps.min(w.n - r0);
            if (w.ty == 5 || w.ty == 9) && w.k % 512 == 0 {
                let deq_k = if w.ty == 9 { "llmrq_deq_lq3_64_h" } else { "llmrq_deq_lq4_64_h" };
                let nsb = rows * (w.k / 512);
                k.launch(g, deq_k, (nsb.div_ceil(4) as u32, 1, 1), 128, 0, &[
                    A::P(Ptr(w.p.0 + (r0 * rb) as u64)), A::I(w.k as i32), A::I(rows as i32), A::P(self.deq.p()),
                ])?;
            } else {
                let groups = rows * w.k / 8;
                k.launch(g, "llm_deq_h", (groups.div_ceil(256) as u32, 1, 1), 256, 0, &[
                    A::P(Ptr(w.p.0 + (r0 * rb) as u64)), A::I(w.ty), A::I(w.k as i32), A::I(rows as i32), A::P(self.deq.p()),
                ])?;
            }
            let es = if c16 { 2 } else { 4 };
            k.gemm_h(m, rows, w.k, x, w.k, self.deq.p(), Ptr(out.0 + ((col0 + r0) * es) as u64), ldc, beta, c16)?;
            r0 += rows;
        }
        Ok(())
    }

    fn quant_h(&self, g: &Gpu, k: &Kern, xh: Ptr, m: usize, kk: usize) -> Result<()> {
        k.launch(g, "df2_h_to_q8_xs", (kk.div_ceil(256) as u32, m as u32, 1), 256, 0, &[
            A::P(xh), A::I(kk as i32), A::P(self.xq.p()), A::P(self.xd.p()), A::P(self.xs.p()),
        ])
    }

    fn gemm_lq4_q8(
        &self,
        g: &Gpu,
        k: &Kern,
        w0: &Wt,
        w1: Option<&Wt>,
        m: usize,
        yf: Ptr,
        yh: Ptr,
        ldy: usize,
        col0: usize,
        acc: bool,
        scale: f32,
        softcap: f32,
    ) -> Result<()> {
        let (w1p, n1) = w1.map_or((Ptr::NULL, 0i32), |w| (w.p, w.n as i32));
        let rows = w0.n + n1 as usize;
        let kname = if m <= 8 { "llmrq_gemm8_lq4_out" } else { "llmrq_gemm16_lq4" };
        k.launch(g, kname, (rows.div_ceil(32) as u32, 1, 1), 128, 0, &[
            A::P(w0.p), A::I(w0.n as i32), A::P(w1p), A::I(n1),
            A::P(self.xq.p()), A::P(self.xd.p()), A::P(self.xs.p()),
            A::P(yf), A::P(yh), A::I(w0.k as i32), A::I(ldy as i32), A::I(col0 as i32),
            A::I(acc as i32), A::I(m as i32), A::F(scale), A::F(softcap),
        ])
    }

    /// Ingest `n` captured target hidden states stored at `cap_buf[0..n]` (`[n, n_cap * d]` fp16)
    /// for absolute positions `pos0 .. pos0 + n`, updating all 5 draft layers' FP16 context KV ring.
    pub fn ingest_context(&mut self, g: &Gpu, k: &Kern, n: usize, pos0: usize) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        assert!(n <= self.cap_max);
        let c = &self.cfg;
        let fc_in = c.target_layer_ids.len() * c.d;
        let kvd = c.hk * c.hd;
        let ring = c.sliding_window.max(256);
        let mut off = 0usize;
        while off < n {
            let sub = self.ingest_max.min(n - off);
            let cap_p = Ptr(self.cap_buf.p().0 + (off * fc_in * 2) as u64);
            // 1. x = fc(cap_buf_h) [sub, d] fp32
            if sub <= c.block_size && self.fc.ty == 5 {
                self.quant_h(g, k, cap_p, sub, fc_in)?;
                self.gemm_lq4_q8(g, k, &self.fc, None, sub, self.x.p(), Ptr::NULL, c.d, 0, false, 1.0, 0.0)?;
            } else {
                self.linear_h(g, k, &self.fc, cap_p, sub, self.x.p(), c.d, 0, 0.0, false)?;
            }
            // 2. hn = hidden_norm(x) [sub, d] fp16 (or q8 directly when sub <= block_size)
            let fast_ctx = sub <= c.block_size && self.layers.first().is_some_and(|l| l.k.ty == 5 && l.v.ty == 5);
            if fast_ctx {
                k.launch(g, "llmrq_norm_q8_xs_had", (sub as u32, 1, 1), 1024, 0, &[
                    A::P(self.x.p()), A::P(self.hidden_norm), A::I(c.d as i32), A::F(c.eps), A::I(0),
                    A::P(self.xq.p()), A::P(self.xd.p()), A::P(self.xs.p()), A::P(Ptr::NULL), A::P(Ptr::NULL),
                ])?;
            } else {
                k.launch(g, "llm_norm_h", (sub as u32, 1, 1), 256, 0, &[
                    A::P(self.x.p()), A::P(self.hidden_norm), A::I(c.d as i32), A::F(c.eps), A::P(self.hn.p()),
                ])?;
            }
            // 3. For each draft layer: project K/V, QK-norm + RoPE K, write into ring
            for l in &self.layers {
                if fast_ctx {
                    self.gemm_lq4_q8(g, k, &l.k, None, sub, Ptr::NULL, self.ctx_k.p(), kvd, 0, false, 1.0, 0.0)?;
                    self.gemm_lq4_q8(g, k, &l.v, None, sub, Ptr::NULL, self.ctx_v.p(), kvd, 0, false, 1.0, 0.0)?;
                } else {
                    self.linear_h(g, k, &l.k, self.hn.p(), sub, self.ctx_k.p(), kvd, 0, 0.0, true)?;
                    self.linear_h(g, k, &l.v, self.hn.p(), sub, self.ctx_v.p(), kvd, 0, 0.0, true)?;
                }
                k.launch(g, "df2_rope_ctx_kv", (sub as u32, c.hk as u32, 1), c.hd as u32, 0, &[
                    A::P(self.ctx_k.p()), A::P(self.ctx_v.p()), A::P(l.k_norm), A::P(self.inv_freq.p()),
                    A::P(l.kc.p()), A::P(l.vc.p()),
                    A::I(sub as i32), A::I(c.hk as i32), A::I(c.hd as i32),
                    A::I((pos0 + off) as i32), A::I(ring as i32), A::F(c.eps),
                ])?;
            }
            off += sub;
        }
        self.ctx_pos = pos0 + n;
        Ok(())
    }

    fn propose_body(&self, g: &Gpu, k: &Kern, target: &Model, b: usize, use_sel: bool) -> Result<()> {
        let c = &self.cfg;
        // 1. Shared token embeddings from target model
        k.launch(g, "llm_embed", (b as u32, 1, 1), 64, 0, &[
            A::P(self.ids.p()), A::P(target.embd.p), A::I(target.embd.ty), A::I(c.d as i32), A::P(self.x.p()),
        ])?;
        if target.cfg.embd_norm {
            k.launch(g, "llm_rms_norm_inplace", (b as u32, 1, 1), 256, 0, &[
                A::P(self.x.p()), A::I(c.d as i32), A::F(c.eps),
            ])?;
        }

        let qd = c.h * c.hd;
        let kvd = c.hk * c.hd;
        let s_qkv = qd + 2 * kvd;
        let ring = c.sliding_window.max(256);
        let attn_scale = 1.0 / (c.hd as f32).sqrt();
        let bd_grid = (b * c.d).div_ceil(256) as u32;

        // 2. Five DFlash-2 decoder layers
        for l in &self.layers {
            k.launch(g, "llm_norm_h", (b as u32, 1, 1), 256, 0, &[
                A::P(self.x.p()), A::P(l.attn_norm), A::I(c.d as i32), A::F(c.eps), A::P(self.hn.p()),
            ])?;
            let attn_in = if let (Some(cb), Some(cp)) = (l.attn_conv_base, l.attn_conv_proj.as_ref()) {
                self.linear_h(g, k, cp, self.hn.p(), b, self.dk.p(), cp.n, 0, 0.0, false)?;
                k.launch(g, "df2_dyn_conv", (bd_grid, 1, 1), 256, 0, &[
                    A::P(self.hn.p()), A::P(Ptr::NULL), A::P(self.dk.p()), A::P(cb),
                    A::P(self.conv_tmp.p()), A::P(Ptr::NULL),
                    A::I(b as i32), A::I(c.d as i32), A::I(c.conv_group_size as i32), A::I(0),
                ])?;
                self.conv_tmp.p()
            } else {
                self.hn.p()
            };

            if l.q.ty == 5 && l.k.ty == 5 && l.v.ty == 5 {
                self.quant_h(g, k, attn_in, b, c.d)?;
                self.gemm_lq4_q8(g, k, &l.q, Some(&l.k), b, Ptr::NULL, self.qkvh.p(), s_qkv, 0, false, 1.0, 0.0)?;
                self.gemm_lq4_q8(g, k, &l.v, None, b, Ptr::NULL, self.qkvh.p(), s_qkv, qd + kvd, false, 1.0, 0.0)?;
            } else {
                self.linear_h(g, k, &l.q, attn_in, b, self.qkvh.p(), s_qkv, 0, 0.0, true)?;
                self.linear_h(g, k, &l.k, attn_in, b, self.qkvh.p(), s_qkv, qd, 0.0, true)?;
                self.linear_h(g, k, &l.v, attn_in, b, self.qkvh.p(), s_qkv, qd + kvd, 0.0, true)?;
            }

            k.launch(g, "llm_qk_norm", (b as u32, (c.h + c.hk) as u32, 1), c.hd as u32, 0, &[
                A::P(Ptr::NULL), A::P(self.qkvh.p()), A::P(l.q_norm), A::P(l.k_norm),
                A::I(c.h as i32), A::I(c.hk as i32), A::I(c.hd as i32), A::I(c.hd as i32),
                A::I(s_qkv as i32), A::F(c.eps),
            ])?;
            k.launch(g, "df2_rope_blk_qk", (b as u32, (c.h + c.hk) as u32, 1), (c.hd / 2) as u32, 0, &[
                A::P(self.qkvh.p()), A::P(self.inv_freq.p()),
                A::I(c.h as i32), A::I(c.hk as i32), A::I(c.hd as i32), A::P(self.dmeta.p()),
            ])?;

            k.launch(g, "df2_attn_blk", (c.h as u32, b as u32, 1), c.hd as u32, 0, &[
                A::P(self.qkvh.p()), A::P(l.kc.p()), A::P(l.vc.p()), A::P(self.hn.p()),
                A::I(b as i32), A::I(c.h as i32), A::I(c.hk as i32), A::I(c.hd as i32),
                A::P(self.dmeta.p()), A::I(ring as i32), A::F(attn_scale),
            ])?;

            if let Some(cb) = l.attn_conv_base {
                if l.o.ty == 5 {
                    self.quant_h(g, k, self.hn.p(), b, qd)?;
                    self.gemm_lq4_q8(g, k, &l.o, None, b, self.gu.p(), Ptr::NULL, c.d, 0, false, 1.0, 0.0)?;
                } else {
                    self.linear_h(g, k, &l.o, self.hn.p(), b, self.gu.p(), c.d, 0, 0.0, false)?;
                }
                k.launch(g, "df2_dyn_conv", (bd_grid, 1, 1), 256, 0, &[
                    A::P(Ptr::NULL), A::P(self.gu.p()), A::P(self.dk.p()), A::P(cb),
                    A::P(Ptr::NULL), A::P(self.x.p()),
                    A::I(b as i32), A::I(c.d as i32), A::I(c.conv_group_size as i32), A::I(1),
                ])?;
            } else if l.o.ty == 5 {
                self.quant_h(g, k, self.hn.p(), b, qd)?;
                self.gemm_lq4_q8(g, k, &l.o, None, b, self.x.p(), Ptr::NULL, c.d, 0, true, 1.0, 0.0)?;
            } else {
                self.linear_h(g, k, &l.o, self.hn.p(), b, self.x.p(), c.d, 0, 1.0, false)?;
            }

            k.launch(g, "llm_norm_h", (b as u32, 1, 1), 256, 0, &[
                A::P(self.x.p()), A::P(l.ffn_norm), A::I(c.d as i32), A::F(c.eps), A::P(self.hn.p()),
            ])?;
            let mlp_in = if let (Some(cb), Some(cp)) = (l.mlp_conv_base, l.mlp_conv_proj.as_ref()) {
                self.linear_h(g, k, cp, self.hn.p(), b, self.dk.p(), cp.n, 0, 0.0, false)?;
                k.launch(g, "df2_dyn_conv", (bd_grid, 1, 1), 256, 0, &[
                    A::P(self.hn.p()), A::P(Ptr::NULL), A::P(self.dk.p()), A::P(cb),
                    A::P(self.conv_tmp.p()), A::P(Ptr::NULL),
                    A::I(b as i32), A::I(c.d as i32), A::I(c.conv_group_size as i32), A::I(0),
                ])?;
                self.conv_tmp.p()
            } else {
                self.hn.p()
            };

            if l.gate.ty == 5 && l.up.ty == 5 {
                self.quant_h(g, k, mlp_in, b, c.d)?;
                self.gemm_lq4_q8(g, k, &l.gate, Some(&l.up), b, Ptr::NULL, self.gu.p(), 2 * c.ff, 0, false, 1.0, 0.0)?;
            } else {
                self.linear_h(g, k, &l.gate, mlp_in, b, self.gu.p(), 2 * c.ff, 0, 0.0, true)?;
                self.linear_h(g, k, &l.up, mlp_in, b, self.gu.p(), 2 * c.ff, c.ff, 0.0, true)?;
            }
            let n_act = b * c.ff;
            k.launch(g, "llm_silu_h", (n_act.div_ceil(256) as u32, 1, 1), 256, 0, &[
                A::P(self.gu.p()), A::I(c.ff as i32), A::I(b as i32), A::P(self.hn.p()),
            ])?;
            if let Some(cb) = l.mlp_conv_base {
                if l.down.ty == 5 {
                    self.quant_h(g, k, self.hn.p(), b, c.ff)?;
                    self.gemm_lq4_q8(g, k, &l.down, None, b, self.gu.p(), Ptr::NULL, c.d, 0, false, 1.0, 0.0)?;
                } else {
                    self.linear_h(g, k, &l.down, self.hn.p(), b, self.gu.p(), c.d, 0, 0.0, false)?;
                }
                k.launch(g, "df2_dyn_conv", (bd_grid, 1, 1), 256, 0, &[
                    A::P(Ptr::NULL), A::P(self.gu.p()), A::P(self.dk.p()), A::P(cb),
                    A::P(Ptr::NULL), A::P(self.x.p()),
                    A::I(b as i32), A::I(c.d as i32), A::I(c.conv_group_size as i32), A::I(1),
                ])?;
            } else if l.down.ty == 5 {
                self.quant_h(g, k, self.hn.p(), b, c.ff)?;
                self.gemm_lq4_q8(g, k, &l.down, None, b, self.x.p(), Ptr::NULL, c.d, 0, true, 1.0, 0.0)?;
            } else {
                self.linear_h(g, k, &l.down, self.hn.p(), b, self.x.p(), c.d, 0, 1.0, false)?;
            }
        }

        // 3. Final norm + shared target lm_head on positions 1..b -> verify_logits [nd, vocab] fp32
        let nd = b - 1;
        let lscale = target.cfg.logit_scale;
        let lcap = target.cfg.final_logit_softcapping;
        let hn_draft = Ptr(self.hn.p().0 + (c.d * 2) as u64);
        if target.output.ty == 5 && !use_sel {
            let x_draft = Ptr(self.x.p().0 + (c.d * 4) as u64);
            k.launch(g, "llmrq_norm_q8_xs_had", (nd as u32, 1, 1), 1024, 0, &[
                A::P(x_draft), A::P(self.norm), A::I(c.d as i32), A::F(c.eps), A::I(0),
                A::P(self.xq.p()), A::P(self.xd.p()), A::P(self.xs.p()), A::P(Ptr::NULL), A::P(Ptr::NULL),
            ])?;
            self.gemm_lq4_q8(g, k, &target.output, None, nd, self.verify_logits.p(), Ptr::NULL, target.output.n, 0, false, lscale, lcap)?;
        } else {
            k.launch(g, "llm_norm_h", (b as u32, 1, 1), 256, 0, &[
                A::P(self.x.p()), A::P(self.norm), A::I(c.d as i32), A::F(c.eps), A::P(self.hn.p()),
            ])?;
            if target.output.ty == 5 {
                self.quant_h(g, k, hn_draft, nd, c.d)?;
                self.gemm_lq4_q8(g, k, &target.output, None, nd, self.verify_logits.p(), Ptr::NULL, target.output.n, 0, false, lscale, lcap)?;
            } else {
                self.linear_h(g, k, &target.output, hn_draft, nd, self.verify_logits.p(), target.output.n, 0, 0.0, false)?;
                if lscale != 1.0 || lcap > 0.0 {
                    let total = (nd * target.output.n) as i64;
                    k.launch(g, "llm_logit_scale_softcap", ((total as usize).div_ceil(256) as u32, 1, 1), 256, 0, &[
                        A::P(self.verify_logits.p()), A::L(total), A::F(lscale), A::F(lcap),
                    ])?;
                }
            }
        }

        // 4. GPU top-16 extraction + optional selector hidden projection
        k.launch(g, "df2_top16", (nd as u32, 1, 1), 512, 0, &[
            A::P(self.verify_logits.p()), A::I(c.vocab.min(target.output.n) as i32),
            A::I(target.output.n as i32), A::P(self.top16_buf.p()),
        ])?;
        if let Some(sel) = self.selector.as_ref().filter(|_| use_sel) {
            self.linear_h(g, k, &sel.hidden_proj, hn_draft, nd, self.sel_h.p(), sel.rank, 0, 0.0, false)?;
        }
        Ok(())
    }

    /// Draft `n_draft` (`<= block_size - 1`) tokens following `anchor_tok` at position `pos`.
    pub fn propose(
        &mut self,
        g: &Gpu,
        k: &Kern,
        target: &Model,
        anchor_tok: u32,
        pos: usize,
        n_draft: usize,
    ) -> Result<Vec<u32>> {
        let c = &self.cfg;
        let b = (1 + n_draft).min(c.block_size);
        if b <= 1 {
            return Ok(vec![]);
        }
        let ring = c.sliding_window.max(256);
        let ctx_len = self.ctx_pos.min(ring);
        let ctx_start = self.ctx_pos.saturating_sub(ctx_len);
        let mut tok_ids = vec![c.mask_token_id as i32; b];
        tok_ids[0] = anchor_tok as i32;
        let meta = [pos as i32, ctx_start as i32, ctx_len as i32];
        g.htod_raw(self.ids.p(), tok_ids.as_ptr() as *const u8, b * 4)?;
        g.htod_raw(self.dmeta.p(), meta.as_ptr() as *const u8, 12)?;

        let nd = b - 1;
        let use_sel = self.selector.is_some() && std::env::var("LLMRS_DF2_SEL").ok().as_deref() != Some("0");
        let use_graph = std::env::var_os("LLMRS_DEBUG").is_none() && std::env::var_os("LLMRS_NO_GRAPH").is_none();
        if use_graph {
            let key = (b, use_sel, target.embd.p.0, target.output.p.0);
            if !self.propose_graphs.contains_key(&key) {
                let mut graph = std::ptr::null_mut();
                ck(unsafe { cuStreamBeginCapture_v2(g.stream, 1) }, "cuStreamBeginCapture(df2)")?;
                let r = self.propose_body(g, k, target, b, use_sel);
                let e = unsafe { cuStreamEndCapture(g.stream, &mut graph) };
                r?;
                ck(e, "cuStreamEndCapture(df2)")?;
                let mut exec = std::ptr::null_mut();
                let e = unsafe { cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
                unsafe { cuGraphDestroy(graph) };
                ck(e, "cuGraphInstantiate(df2)")?;
                self.propose_graphs.insert(key, GraphExec(exec));
            }
            ck(unsafe { cuGraphLaunch(self.propose_graphs[&key].0, g.stream) }, "cuGraphLaunch(df2)")?;
        } else {
            self.propose_body(g, k, target, b, use_sel)?;
        }

        let proj_h = if let Some(sel) = self.selector.as_ref().filter(|_| use_sel) {
            g.download::<f32>(self.sel_h.p(), nd * sel.rank)?
        } else {
            vec![]
        };
        let top16_raw = g.download::<u32>(self.top16_buf.p(), nd * 32)?;

        let mut cand_ids = vec![[0u32; 16]; nd];
        let mut cand_lg = vec![[f32::NEG_INFINITY; 16]; nd];
        for t in 0..nd {
            let row = &top16_raw[t * 32..(t + 1) * 32];
            for j in 0..16 {
                cand_ids[t][j] = row[j];
                cand_lg[t][j] = f32::from_bits(row[16 + j]);
            }
        }

        if !use_sel {
            return Ok((0..nd).map(|t| cand_ids[t][0]).collect());
        }

        // 6. Greedy low-rank bilinear CandidateSelector walk over top-K candidates
        let sel = self.selector.as_ref().unwrap();
        let tk = sel.top_k;
        let rank = sel.rank;
        let sel_scale = 1.0 / (rank as f32).sqrt();
        let mut pred_v = vec![0.0f32; rank];
        let mut succ_v = vec![0.0f32; rank];
        let mut ctx_v = vec![0.0f32; rank];
        let mut out = vec![0u32; nd];
        let mut prev_tok = anchor_tok;
        for t in 0..nd {
            deq_q8_row(&sel.pred_q8, prev_tok as usize, rank, &mut pred_v);
            let ht = &proj_h[t * rank..(t + 1) * rank];
            for r in 0..rank {
                ctx_v[r] = pred_v[r] * ht[r] * sel_scale;
            }
            let mut best_s = f32::NEG_INFINITY;
            let mut best_j = 0usize;
            for j in 0..tk {
                let cid = cand_ids[t][j] as usize;
                deq_q8_row(&sel.succ_q8, cid, rank, &mut succ_v);
                let mut dot = 0.0f32;
                for r in 0..rank {
                    dot += ctx_v[r] * succ_v[r];
                }
                let s = cand_lg[t][j] + dot;
                if s > best_s {
                    best_s = s;
                    best_j = j;
                }
            }
            out[t] = cand_ids[t][best_j];
            prev_tok = out[t];
        }
        Ok(out)
    }
}
