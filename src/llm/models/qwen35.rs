//! Qwen3.5 / Qwen3.8 dense hybrid models (`qwen35`, e.g. Qwen3.5-27B/9B/4B):
//! 3 of every 4 layers are Gated DeltaNet (causal conv4 + 128x128 recurrent state per value head
//! + SiLU/Swish gated RMSNorm), every 4th layer is gated full attention (Q/K RMSNorm, partial
//! NeoX/MRoPE, sigmoid output gate), and every layer has a dense SwiGLU FFN.
//!
//! Layers that fit stay in VRAM; any overflow layers live in CUDA-mapped pinned host RAM
//! (`HostMap`) and stream over PCIe with zero extra copies.
use crate::llm::basalt::{BasaltFile, TYPE_BF16, TYPE_F16, TYPE_F32, TYPE_F8_E4M3, TYPE_NVFP4_PLANES};
use crate::llm::gguf::{GType, Gguf, TensorInfo};
use crate::llm::kern::{cuGraphDestroy, cuGraphExecDestroy, cuGraphInstantiateWithFlags, cuGraphLaunch, cuStreamBeginCapture_v2, cuStreamEndCapture, Kern};
use super::dense::{convert, gpu_format, row_bytes, HostMap};
use crate::llm::quant::dequantize_row;
use super::qwen4::{Mat, Shards};
use crate::llm::KvType;
use crate::gpu::{ck, Buf, Gpu, Ptr, A};
use crate::err::Result;
use crate::{anyhow, bail};
use crate::sys::{bf16, f16};
use std::cell::Cell;
use std::ffi::c_void;
use std::path::{Path, PathBuf};

#[path = "../exp/mega.rs"]
mod mega;
#[path = "../exp/fuse.rs"]
mod fuse;

struct GraphExec(*mut c_void);
unsafe impl Send for GraphExec {}
impl Drop for GraphExec {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { cuGraphExecDestroy(self.0) };
        }
    }
}

fn floats(t: &TensorInfo, d: &[u8]) -> Result<Vec<f32>> {
    Ok(match t.ty {
        GType::F32 => d.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        GType::F16 => d.chunks_exact(2).map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        GType::BF16 => d.chunks_exact(2).map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        o => bail!("tensor {} is {o:?}, a float type was expected", t.name),
    })
}

pub fn is_qwen35(path: &Path) -> bool {
    Gguf::open(path, true).is_ok_and(|g| g.arch() == "qwen35")
}

#[derive(Clone, Debug)]
pub struct Cfg {
    pub d: usize,
    pub n_layer: usize,
    pub ff: usize,
    pub eps: f32,
    // Gated DeltaNet
    pub s: usize,
    pub nk: usize,
    pub nv: usize,
    // full attention
    pub nh: usize,
    pub nkv: usize,
    pub hd: usize,
    pub n_rot: usize,
    pub rope_base: f32,
    pub recr: Vec<bool>,
    pub vocab: usize,
    pub ctx_train: usize,
}

impl Cfg {
    pub fn from_gguf(g: &Gguf) -> Result<Cfg> {
        let u = |k: &str| g.au(k).map(|v| v as usize).ok_or_else(|| anyhow!("qwen35.{k} missing"));
        let n_all = u("block_count")?;
        let n_layer = n_all - g.au("nextn_predict_layers").unwrap_or(0) as usize;
        let full_interval = g.au("full_attention_interval").unwrap_or(4) as usize;
        let recr_arr: Vec<u64> = g
            .get("qwen35.attention.recurrent_layers")
            .and_then(|v| v.as_arr())
            .map(|a| a.iter().filter_map(|v| v.as_u64()).collect())
            .unwrap_or_default();
        let recr: Vec<bool> = (0..n_layer)
            .map(|i| recr_arr.get(i).map_or((i + 1) % full_interval != 0, |&v| v != 0))
            .collect();
        let d = u("embedding_length")?;
        let nh = u("attention.head_count")?;
        let nkv = g.au("attention.head_count_kv").unwrap_or(nh as u64) as usize;
        let hd = g.au("attention.key_length").unwrap_or((d / nh) as u64) as usize;
        let n_rot = g.au("rope.dimension_count").unwrap_or((hd / 4) as u64) as usize;
        let s = u("ssm.state_size")?;
        if s != 128 {
            bail!("qwen35 ssm.state_size {s} not supported (128 expected)");
        }
        if hd > 256 {
            bail!("qwen35 head_dim {hd} > 256 not supported");
        }
        Ok(Cfg {
            d,
            n_layer,
            ff: u("feed_forward_length")?,
            eps: g.af("attention.layer_norm_rms_epsilon").unwrap_or(1e-6) as f32,
            s,
            nk: u("ssm.group_count")?,
            nv: u("ssm.time_step_rank")?,
            nh,
            nkv,
            hd,
            n_rot,
            rope_base: g.af("rope.freq_base").unwrap_or(1e7) as f32,
            recr,
            vocab: g.au("vocab_size").unwrap_or(0) as usize,
            ctx_train: g.au("context_length").unwrap_or(262144) as usize,
        })
    }

    pub fn from_basalt(b: &BasaltFile) -> Result<Cfg> {
        let u = |k: &str| b.au(k).map(|v| v as usize).ok_or_else(|| anyhow!("qwen35.{k} missing in basalt meta"));
        let n_all = u("block_count")?;
        let n_layer = n_all - b.au("nextn_predict_layers").unwrap_or(0) as usize;
        let full_interval = b.au("full_attention_interval").unwrap_or(4) as usize;
        let recr_arr: Vec<bool> = b
            .gguf_kv
            .get("qwen35.attention.recurrent_layers")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .map(|v| v.as_bool().unwrap_or_else(|| v.as_u64().unwrap_or(0) != 0))
                    .collect()
            })
            .unwrap_or_default();
        let recr: Vec<bool> = (0..n_layer)
            .map(|i| recr_arr.get(i).copied().unwrap_or_else(|| (i + 1) % full_interval != 0))
            .collect();
        let d = u("embedding_length")?;
        let nh = u("attention.head_count")?;
        let nkv = b.au("attention.head_count_kv").unwrap_or(nh as u64) as usize;
        let hd = b.au("attention.key_length").unwrap_or((d / nh) as u64) as usize;
        let n_rot = b.au("rope.dimension_count").unwrap_or((hd / 4) as u64) as usize;
        let s = u("ssm.state_size")?;
        if s != 128 {
            bail!("qwen35 ssm.state_size {s} not supported (128 expected)");
        }
        if hd > 256 {
            bail!("qwen35 head_dim {hd} > 256 not supported");
        }
        Ok(Cfg {
            d,
            n_layer,
            ff: u("feed_forward_length")?,
            eps: b.af("attention.layer_norm_rms_epsilon").unwrap_or(1e-6) as f32,
            s,
            nk: u("ssm.group_count")?,
            nv: u("ssm.time_step_rank")?,
            nh,
            nkv,
            hd,
            n_rot,
            rope_base: b.af("rope.freq_base").unwrap_or(1e7) as f32,
            recr,
            vocab: b.au("vocab_size").unwrap_or(0) as usize,
            ctx_train: b.au("context_length").unwrap_or(262144) as usize,
        })
    }
}

enum EmbedSource {
    Gguf(Shards),
    Basalt(BasaltFile),
}

impl EmbedSource {
    fn read_row(&self, tok: u32, d: usize, out: &mut [f32]) -> Result<()> {
        match self {
            EmbedSource::Gguf(sh) => {
                let (gg, t) = sh.need("token_embd.weight")?;
                let (bs, bb) = t.ty.block().ok_or_else(|| anyhow!("unsupported embed type {:?}", t.ty))?;
                let rb = d / bs * bb;
                let data = gg.data(t);
                dequantize_row(&data[tok as usize * rb..(tok as usize + 1) * rb], out, t.ty);
                Ok(())
            }
            EmbedSource::Basalt(bf) => {
                let t = bf.need("token_embd.weight")?;
                let data = bf.data(t);
                match t.ty_id {
                    TYPE_BF16 => {
                        let rb = d * 2;
                        dequantize_row(&data[tok as usize * rb..(tok as usize + 1) * rb], out, GType::BF16);
                    }
                    TYPE_F16 => {
                        let rb = d * 2;
                        dequantize_row(&data[tok as usize * rb..(tok as usize + 1) * rb], out, GType::F16);
                    }
                    TYPE_F32 => {
                        let rb = d * 4;
                        let sl = &data[tok as usize * rb..(tok as usize + 1) * rb];
                        for (dst, c) in out.iter_mut().zip(sl.chunks_exact(4)) {
                            *dst = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        }
                    }
                    other => bail!("unsupported basalt token_embd type_id {other}"),
                }
                Ok(())
            }
        }
    }
}

struct Layer {
    recr: bool,
    attn_norm: Ptr,
    post_norm: Ptr,
    // Gated DeltaNet (supports both merged attn_qkv_gate/ssm_beta_alpha and separate layouts)
    qkvz: Option<Mat>,
    qkv: Option<Mat>,
    z_gate: Option<Mat>,
    ba: Option<Mat>,
    beta: Option<Mat>,
    alpha: Option<Mat>,
    conv_w: Ptr,
    dt: Ptr,
    a: Ptr,
    ssm_norm: Ptr,
    ssm_out: Option<Mat>,
    // full attention
    wq: Option<Mat>,
    wk: Option<Mat>,
    wv: Option<Mat>,
    wo: Option<Mat>,
    qn: Ptr,
    kn: Ptr,
    // dense SwiGLU FFN
    ffn_gate: Mat,
    ffn_up: Mat,
    ffn_down: Mat,
}

struct Scratch {
    x: Buf,
    xq: Buf,
    xd: Buf,
    xs: Buf,
    proj: Buf,
    kv: Buf,
    ba: Buf,
    conv: Buf,
    gdn: Buf,
    qrot: Buf,
    part_m: Buf,
    part_l: Buf,
    part_o: Buf,
    gu: Buf,
    fq: Buf,
    fd: Buf,
    logits: Buf,
    // CUDA Graph dynamic pos + llmrquant sparse SwiGLU scratch
    d_pos: Buf,
    h_buf: Buf,
    act_idx: Buf,
    act_val: Buf,
    d_rms: Buf,
    d_cnt: Buf,
    // Batched FP16 Tensor Core prefill buffers (CHUNK <= 64, ~55 MB total)
    slab: Buf,
    slab_halfs: usize,
    bx: Buf,
    bh: Buf,
    bproj: Buf,
    bkv: Buf,
    bba: Buf,
    bconv: Buf,
    bgdn: Buf,
}

const DEFAULT_PREFILL_CHUNK: usize = 256;
const ATTN_SPLITS: usize = 16;
/// Most nodes (last token + guesses) one speculative pass can check.
pub const MAX_VERIFY: usize = 8;
const TREE_SPLITS: usize = 16;

/// Scratch of a speculative pass. The recurrent states are only read while verifying, so there is
/// nothing to snapshot: `raw`/`k`/`delta`/`decay` hold what `commit_path` needs per node and layer.
struct SpecBuf {
    raw: Vec<Buf>,
    sv_k: Vec<Buf>,
    sv_d: Vec<Buf>,
    sv_dec: Vec<Buf>,
    xq: Buf,
    xd: Buf,
    xs: Buf,
    gu: Buf,
    h: Buf,
    act_val: Buf,
    rms: Buf,
    part_m: Buf,
    part_l: Buf,
    part_o: Buf,
    logits: Buf,
    pos0: usize,
    toks: Vec<u32>,
}

impl SpecBuf {
    fn sizes(c: &Cfg, n_recr: usize, xq_len: usize, out_n: usize) -> ([usize; 4], [usize; 11]) {
        let m = MAX_VERIFY;
        let conv_ch = 2 * c.nk * c.s + c.nv * c.s;
        let _ = n_recr;
        (
            [m * conv_ch * 4, m * c.nk * c.s * 4, m * c.nv * c.s * 4, m * c.nv * 4],
            [
                m * xq_len, m * xq_len / 32 * 4, m * xq_len / 32 * 4, m * 2 * c.ff * 4, m * c.ff * 4, m * c.ff * 4, m * 4,
                c.nh * m * TREE_SPLITS * 4, c.nh * m * TREE_SPLITS * 4, c.nh * m * TREE_SPLITS * c.hd * 4, m * out_n * 4,
            ],
        )
    }
    fn bytes(c: &Cfg, n_recr: usize, xq_len: usize, out_n: usize) -> usize {
        let (a, b) = Self::sizes(c, n_recr, xq_len, out_n);
        n_recr * a.iter().sum::<usize>() + b.iter().sum::<usize>()
    }
    fn new(g: &Gpu, c: &Cfg, n_recr: usize, xq_len: usize, out_n: usize) -> Result<SpecBuf> {
        let (a, b) = Self::sizes(c, n_recr, xq_len, out_n);
        let per = |bytes: usize| -> Result<Vec<Buf>> { (0..n_recr).map(|_| g.alloc(bytes)).collect() };
        Ok(SpecBuf {
            raw: per(a[0])?, sv_k: per(a[1])?, sv_d: per(a[2])?, sv_dec: per(a[3])?,
            xq: g.alloc(b[0])?, xd: g.alloc(b[1])?, xs: g.alloc(b[2])?, gu: g.alloc(b[3])?, h: g.alloc(b[4])?,
            act_val: g.alloc(b[5])?, rms: g.alloc(b[6])?, part_m: g.alloc(b[7])?, part_l: g.alloc(b[8])?,
            part_o: g.alloc(b[9])?, logits: g.alloc(b[10])?,
            pos0: 0, toks: vec![],
        })
    }
}

/// Small integers packed as 4-bit fields of one kernel argument (tree parents, depths, paths).
fn nibbles(v: &[usize]) -> A {
    A::L(v.iter().enumerate().fold(0u64, |a, (i, &x)| a | ((x as u64 & 15) << (4 * i))) as i64)
}

/// Optional built-in Multi-Token Prediction (MTP) speculative draft head:
/// 1 full-attention Qwen3.5 block fed by `fc([norm(emb) | norm(hid)])`, sharing `self.output`.
struct MtpHead {
    pre_fc_norm_emb: Ptr,
    pre_fc_norm_hid: Ptr,
    fc: Mat,
    layer: Layer,
    norm: Ptr,
    kc: Buf,
    vc: Buf,
    ks: Buf,
    vs: Buf,
    emb: Buf,
    hid: Buf,
    cat_h: Buf,
    cat_xq: Buf,
    cat_xd: Buf,
    d_pos: Buf,
    d_arg: Buf,
    kv_len: Cell<usize>,
    pending_kv_len: Cell<usize>,
}

pub struct Qwen35 {
    pub cfg: Cfg,
    embed: EmbedSource,
    layers: Vec<Layer>,
    out_norm: Ptr,
    output: Mat,
    s: Scratch,
    stage: HostMap,
    spec: Option<SpecBuf>,
    mtp: Option<MtpHead>,
    pub seq: Vec<u32>,
    conv_state: Vec<Buf>,
    ssm_state: Vec<Buf>,
    kc: Vec<Buf>,
    vc: Vec<Buf>,
    ks: Vec<Buf>,
    vs: Vec<Buf>,
    /// 0 = f16, 1 = q8, 2 = q4
    pub kv_mode: i32,
    pub sparse: f32,
    thresh_mul: f32,
    pub cap: usize,
    pub prefill_chunk: usize,
    _bufs: Vec<Buf>,
    _host: Option<HostMap>,
    graph: Option<GraphExec>,
    mega: Option<mega::Mega>,
    fuse: Option<fuse::Fuse>,
    vram: usize,
    pub host_layers: usize,
}

unsafe impl Send for Qwen35 {}

fn grid(n: usize, b: usize) -> u32 {
    n.div_ceil(b) as u32
}

impl Qwen35 {
    pub fn load(g: &Gpu, sh: Shards, ctx: usize, kv_req: KvType, sparse_req: Option<f32>, progress: &mut dyn FnMut(f32)) -> Result<Qwen35> {
        let t0 = std::time::Instant::now();
        let mut cfg = Cfg::from_gguf(&sh.files[0])?;
        let (_, te) = sh.need("token_embd.weight")?;
        cfg.vocab = te.dims[1] as usize;
        if te.ty.block().is_none() {
            bail!("token_embd.weight has unsupported type {:?}", te.ty);
        }
        let is_llmrq = sh.files[0].u("llmrq.version").is_some();
        let sparse = sparse_req
            .or_else(|| sh.files[0].f("llmrq.sparse_default").map(|v| v as f32))
            .unwrap_or(0.0)
            .clamp(0.0, 0.85);
        // Empirically calibrated on Qwen3.5-27B SwiGLU h = silu(gate)*up:
        // p=0.0 -> 0.0 (exact), p=0.30 -> 0.126 (~30% skip), p=0.45 -> 0.226 (~45% skip), p=0.50 -> 0.264 (~50% skip)
        let thresh_mul = if sparse <= 0.0 { 0.0 } else { 0.72 * sparse.powf(1.45) };

        let cap = ctx.max(64);
        let mut bufs: Vec<Buf> = vec![];
        let mut vram = 0usize;

        let up_f32 = |g: &Gpu, name: &str, bufs: &mut Vec<Buf>, vram: &mut usize| -> Result<Ptr> {
            let (gg, t) = sh.need(name)?;
            let v = floats(t, gg.data(t))?;
            let b = g.upload(&v)?;
            let p = b.p();
            *vram += b.bytes;
            bufs.push(b);
            Ok(p)
        };

        // Pre-compute weight size so KvType::Auto knows whether Q8 KV is needed to fit all layers in VRAM
        let mat_names_for = |il: usize| -> Vec<String> {
            let p = format!("blk.{il}");
            let mut v = vec![];
            if cfg.recr[il] {
                if sh.get(&format!("{p}.attn_qkv_gate.weight")).is_some() {
                    v.push(format!("{p}.attn_qkv_gate.weight"));
                } else {
                    v.push(format!("{p}.attn_qkv.weight"));
                    v.push(format!("{p}.attn_gate.weight"));
                }
                if sh.get(&format!("{p}.ssm_beta_alpha.weight")).is_some() {
                    v.push(format!("{p}.ssm_beta_alpha.weight"));
                } else {
                    v.push(format!("{p}.ssm_beta.weight"));
                    v.push(format!("{p}.ssm_alpha.weight"));
                }
                v.push(format!("{p}.ssm_out.weight"));
            } else {
                v.push(format!("{p}.attn_q.weight"));
                v.push(format!("{p}.attn_k.weight"));
                v.push(format!("{p}.attn_v.weight"));
                v.push(format!("{p}.attn_output.weight"));
            }
            v.push(format!("{p}.ffn_gate.weight"));
            v.push(format!("{p}.ffn_up.weight"));
            v.push(format!("{p}.ffn_down.weight"));
            v
        };
        let align256 = |n: usize| (n + 255) & !255;
        let out_name = if sh.get("output.weight").is_some() { "output.weight" } else { "token_embd.weight" };
        let (_, out_t) = sh.need(out_name)?;
        let out_n = out_t.n_rows();
        let (_, out_raw_bytes) = gpu_format(out_t)?;
        let out_bytes = align256(out_raw_bytes);
        let mut layer_bytes = vec![0usize; cfg.n_layer];
        for il in 0..cfg.n_layer {
            for nm in mat_names_for(il) {
                let (_, t) = sh.need(&nm)?;
                layer_bytes[il] += align256(gpu_format(t)?.1);
            }
        }
        let total_weight_bytes: usize = out_bytes + layer_bytes.iter().sum::<usize>();
        let n_full = cfg.recr.iter().filter(|&&r| !r).count();
        let n_recr = cfg.n_layer - n_full;
        let conv_ch = 2 * cfg.nk * cfg.s + cfg.nv * cfg.s;
        let states_est = n_recr * (3 * conv_ch * 4 + cfg.nv * cfg.s * cfg.s * 4);
        let f16_kv_est = n_full * 2 * cap * cfg.nkv * cfg.hd * 2;
        let q8_kv_est = n_full * 2 * (cap * cfg.nkv * cfg.hd + (cap * cfg.nkv * cfg.hd / 32) * 2);
        let scratch_est = 160_000_000usize;
        let default_reserve = if is_llmrq { 250_000_000 } else { 1_100_000_000 };
        let reserve: usize = std::env::var("LLMRS_HEADROOM_GB")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .map_or(default_reserve, |v| (v * 1e9) as usize);
        let (free_init, _) = g.mem_info();
        let avail = free_init.saturating_sub(reserve);
        let kv_mode: i32 = match kv_req {
            KvType::F16 => 0,
            KvType::Q8 => 1,
            KvType::Q4 => 2,
            KvType::Auto => {
                if !is_llmrq && total_weight_bytes + states_est + f16_kv_est + scratch_est <= avail {
                    0
                } else if total_weight_bytes + states_est + q8_kv_est + scratch_est <= avail {
                    1
                } else {
                    2
                }
            }
        };

        // 1. Allocate recurrent states, KV caches (only for full-attention layers), and scratch first
        //    so our VRAM budget for layer weights is exact.
        let mut conv_state = vec![];
        let mut ssm_state = vec![];
        let mut kc = vec![];
        let mut vc = vec![];
        let mut ks = vec![];
        let mut vs = vec![];
        for il in 0..cfg.n_layer {
            if cfg.recr[il] {
                let cs = g.zeros(3 * conv_ch * 4)?;
                let ss = g.zeros(cfg.nv * cfg.s * cfg.s * 4)?;
                vram += cs.bytes + ss.bytes;
                conv_state.push(cs);
                ssm_state.push(ss);
            } else if kv_mode > 0 {
                let elems = cap * cfg.nkv * cfg.hd;
                let data_bytes = if kv_mode == 2 { elems / 2 } else { elems };
                let kb = g.zeros(data_bytes)?;
                let vb = g.zeros(data_bytes)?;
                let ksb = g.zeros((elems / 32) * 2)?;
                let vsb = g.zeros((elems / 32) * 2)?;
                vram += kb.bytes + vb.bytes + ksb.bytes + vsb.bytes;
                kc.push(kb);
                vc.push(vb);
                ks.push(ksb);
                vs.push(vsb);
            } else {
                let kb = g.zeros(cap * cfg.nkv * cfg.hd * 2)?;
                let vb = g.zeros(cap * cfg.nkv * cfg.hd * 2)?;
                vram += kb.bytes + vb.bytes;
                kc.push(kb);
                vc.push(vb);
            }
        }

        let xq_len = cfg.d.max(cfg.nv * cfg.s).max(cfg.nh * cfg.hd);
        let qkvz_max = (conv_ch + cfg.nv * cfg.s).max(cfg.nh * cfg.hd * 2);
        // 16.8 mb fp16 dequant slab fits in l2 to avoid dram round-trips during prefill
        let max_k = cfg.d.max(cfg.ff).max(cfg.nv * cfg.s).max(cfg.nh * cfg.hd);
        let slab_halfs = (8_388_608usize).max(max_k * 256);
        let bh_cols = cfg.d.max(cfg.ff).max(cfg.nv * cfg.s).max(cfg.nh * cfg.hd);
        let bproj_row_bytes = (qkvz_max * 4).max(2 * cfg.ff * 2);
        let bgdn_cols = (cfg.nv * cfg.s).max(cfg.nh * cfg.hd);
        let batch_bytes_for = |ch: usize| -> usize {
            ch * (cfg.d * 4 + bh_cols * 2 + bproj_row_bytes + 2 * cfg.nkv * cfg.hd * 4 + 2 * cfg.nv * 4 + conv_ch * 4 + bgdn_cols * 4)
        };
        g.sync()?;
        let (free_now, _) = g.mem_info();
        let prefill_chunk = std::env::var("LLMRS_PREFILL_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|v| v.clamp(64, 1024))
            .unwrap_or_else(|| {
                if free_now >= total_weight_bytes + batch_bytes_for(512) + 450_000_000 {
                    512
                } else {
                    DEFAULT_PREFILL_CHUNK
                }
            });

        let s = Scratch {
            x: g.alloc(cfg.d * 4)?,
            xq: g.alloc(xq_len)?,
            xd: g.alloc(xq_len / 32 * 4)?,
            xs: g.alloc(xq_len / 32 * 4)?,
            proj: g.alloc(qkvz_max * 4)?,
            kv: g.alloc(2 * cfg.nkv * cfg.hd * 4)?,
            ba: g.alloc(2 * cfg.nv * 4)?,
            conv: g.alloc(conv_ch * 4)?,
            gdn: g.alloc(cfg.nv * cfg.s * 4)?,
            qrot: g.alloc(cfg.nh * cfg.hd * 4)?,
            part_m: g.alloc(cfg.nh * ATTN_SPLITS * 4)?,
            part_l: g.alloc(cfg.nh * ATTN_SPLITS * 4)?,
            part_o: g.alloc(cfg.nh * ATTN_SPLITS * cfg.hd * 4)?,
            gu: g.alloc(2 * cfg.ff * 4)?,
            fq: g.alloc(cfg.ff)?,
            fd: g.alloc(cfg.ff / 32 * 4)?,
            logits: g.alloc(out_n * 4)?,
            d_pos: g.zeros(4)?,
            h_buf: g.alloc(cfg.ff * 4)?,
            act_idx: g.alloc(cfg.ff * 4)?,
            act_val: g.alloc(cfg.ff * 4)?,
            d_rms: g.zeros(4)?,
            d_cnt: g.zeros(4)?,
            slab: g.alloc(slab_halfs * 2)?,
            slab_halfs,
            bx: g.alloc(prefill_chunk * cfg.d * 4)?,
            bh: g.alloc(prefill_chunk * bh_cols * 2)?,
            bproj: g.alloc(prefill_chunk * bproj_row_bytes)?,
            bkv: g.alloc(prefill_chunk * 2 * cfg.nkv * cfg.hd * 4)?,
            bba: g.alloc(prefill_chunk * 2 * cfg.nv * 4)?,
            bconv: g.alloc(prefill_chunk * conv_ch * 4)?,
            bgdn: g.alloc(prefill_chunk * bgdn_cols * 4)?,
        };
        vram += s.x.bytes + s.xq.bytes + s.xd.bytes + s.proj.bytes + s.kv.bytes + s.ba.bytes
            + s.conv.bytes + s.gdn.bytes + s.qrot.bytes + s.part_m.bytes + s.part_l.bytes + s.part_o.bytes + s.gu.bytes
            + s.fq.bytes + s.fd.bytes + s.logits.bytes
            + s.d_pos.bytes + s.h_buf.bytes + s.act_idx.bytes + s.act_val.bytes + s.d_rms.bytes + s.d_cnt.bytes
            + s.slab.bytes + s.bx.bytes + s.bh.bytes + s.bproj.bytes + s.bkv.bytes + s.bba.bytes
            + s.bconv.bytes + s.bgdn.bytes;
        let stage = HostMap::new(cfg.d * 4 + 64)?;

        let out_norm = up_f32(g, "output_norm.weight", &mut bufs, &mut vram)?;

        // 2. Plan VRAM vs CUDA-mapped pinned host RAM (HostMap). Sync first so NVML reflects KV/scratch.
        g.sync()?;
        let (free, _) = g.mem_info();
        let mut budget = free.saturating_sub(reserve);
        let out_in_vram = out_bytes <= budget;
        if out_in_vram {
            budget -= out_bytes;
        }
        let mut on_gpu = vec![false; cfg.n_layer];
        let mut host_bytes = if out_in_vram { 0 } else { out_bytes };
        let mut host_layers = 0usize;
        for il in 0..cfg.n_layer {
            if layer_bytes[il] <= budget {
                on_gpu[il] = true;
                budget -= layer_bytes[il];
            } else {
                host_bytes += layer_bytes[il];
                host_layers += 1;
            }
        }
        let host = if host_bytes > 0 { Some(HostMap::new(host_bytes)?) } else { None };
        let mut host_off = 0usize;
        let mut stage_tmp: Vec<u8> = Vec::new();

        if std::env::var_os("LLMRS_VERBOSE").is_some() {
            eprintln!(
                "[qwen35] {} layers ({} in VRAM, {} streamed from pinned RAM: {:.2} GB), KV({})/states {:.2} GB (ctx {cap}){}",
                cfg.n_layer,
                cfg.n_layer - host_layers,
                host_layers,
                host_bytes as f64 / 1e9,
                match kv_mode {
                    2 => "q4",
                    1 => "q8",
                    _ => "f16",
                },
                vram as f64 / 1e9,
                if is_llmrq { format!(", llmrquant sparse={:.0}% (thr={:.3})", sparse * 100.0, thresh_mul) } else { String::new() },
            );
        }

        let mut load_mat = |name: &str, in_vram: bool, bufs: &mut Vec<Buf>, vram: &mut usize, host_off: &mut usize, slab: &mut (u64, usize, usize)| -> Result<Mat> {
            let (gg, t) = sh.need(name)?;
            let (ty, bytes) = gpu_format(t)?;
            let aligned = align256(bytes);
            if in_vram {
                if stage_tmp.len() < bytes {
                    stage_tmp.resize(bytes, 0);
                }
                convert(t, gg.data(t), &mut stage_tmp[..bytes])?;
                if slab.0 != 0 && slab.2 + aligned <= slab.1 {
                    let p = Ptr(slab.0 + slab.2 as u64);
                    g.upload_to(p, &stage_tmp[..bytes])?;
                    slab.2 += aligned;
                    Ok(Mat::new(p, ty, t.n_rows(), t.row_len()))
                } else {
                    let b = g.upload(&stage_tmp[..bytes])?;
                    let m = Mat::new(b.p(), ty, t.n_rows(), t.row_len());
                    *vram += bytes;
                    bufs.push(b);
                    Ok(m)
                }
            } else {
                let h = host.as_ref().unwrap();
                let dst = unsafe { std::slice::from_raw_parts_mut(h.ptr.add(*host_off), bytes) };
                convert(t, gg.data(t), dst)?;
                let m = Mat::new(Ptr(h.dev + *host_off as u64), ty, t.n_rows(), t.row_len());
                *host_off += aligned;
                Ok(m)
            }
        };

        let mut slab_state = (0u64, 0usize, 0usize);
        let output = load_mat(out_name, out_in_vram, &mut bufs, &mut vram, &mut host_off, &mut slab_state)?;

        // 4. Upload layers
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let p = format!("blk.{il}");
            let recr = cfg.recr[il];
            let gpu_ok = on_gpu[il];
            if gpu_ok && layer_bytes[il] > 0 {
                let b = g.alloc(layer_bytes[il])?;
                slab_state = (b.p().0, b.bytes, 0);
                vram += b.bytes;
                bufs.push(b);
            } else {
                slab_state = (0, 0, 0);
            }

            let attn_norm = up_f32(g, &format!("{p}.attn_norm.weight"), &mut bufs, &mut vram)?;
            let post_norm = up_f32(g, &format!("{p}.post_attention_norm.weight"), &mut bufs, &mut vram)?;

            let mut l = Layer {
                recr,
                attn_norm,
                post_norm,
                qkvz: None,
                qkv: None,
                z_gate: None,
                ba: None,
                beta: None,
                alpha: None,
                conv_w: Ptr(0),
                dt: Ptr(0),
                a: Ptr(0),
                ssm_norm: Ptr(0),
                ssm_out: None,
                wq: None,
                wk: None,
                wv: None,
                wo: None,
                qn: Ptr(0),
                kn: Ptr(0),
                ffn_gate: load_mat(&format!("{p}.ffn_gate.weight"), gpu_ok, &mut bufs, &mut vram, &mut host_off, &mut slab_state)?,
                ffn_up: load_mat(&format!("{p}.ffn_up.weight"), gpu_ok, &mut bufs, &mut vram, &mut host_off, &mut slab_state)?,
                ffn_down: load_mat(&format!("{p}.ffn_down.weight"), gpu_ok, &mut bufs, &mut vram, &mut host_off, &mut slab_state)?,
            };

            if recr {
                if sh.get(&format!("{p}.attn_qkv_gate.weight")).is_some() {
                    l.qkvz = Some(load_mat(&format!("{p}.attn_qkv_gate.weight"), gpu_ok, &mut bufs, &mut vram, &mut host_off, &mut slab_state)?);
                } else {
                    l.qkv = Some(load_mat(&format!("{p}.attn_qkv.weight"), gpu_ok, &mut bufs, &mut vram, &mut host_off, &mut slab_state)?);
                    l.z_gate = Some(load_mat(&format!("{p}.attn_gate.weight"), gpu_ok, &mut bufs, &mut vram, &mut host_off, &mut slab_state)?);
                }
                if sh.get(&format!("{p}.ssm_beta_alpha.weight")).is_some() {
                    l.ba = Some(load_mat(&format!("{p}.ssm_beta_alpha.weight"), gpu_ok, &mut bufs, &mut vram, &mut host_off, &mut slab_state)?);
                } else {
                    l.beta = Some(load_mat(&format!("{p}.ssm_beta.weight"), gpu_ok, &mut bufs, &mut vram, &mut host_off, &mut slab_state)?);
                    l.alpha = Some(load_mat(&format!("{p}.ssm_alpha.weight"), gpu_ok, &mut bufs, &mut vram, &mut host_off, &mut slab_state)?);
                }
                l.conv_w = up_f32(g, &format!("{p}.ssm_conv1d.weight"), &mut bufs, &mut vram)?;
                l.dt = up_f32(g, &format!("{p}.ssm_dt.bias"), &mut bufs, &mut vram)?;
                l.a = up_f32(g, &format!("{p}.ssm_a"), &mut bufs, &mut vram)?;
                l.ssm_norm = up_f32(g, &format!("{p}.ssm_norm.weight"), &mut bufs, &mut vram)?;
                l.ssm_out = Some(load_mat(&format!("{p}.ssm_out.weight"), gpu_ok, &mut bufs, &mut vram, &mut host_off, &mut slab_state)?);
            } else {
                l.wq = Some(load_mat(&format!("{p}.attn_q.weight"), gpu_ok, &mut bufs, &mut vram, &mut host_off, &mut slab_state)?);
                l.wk = Some(load_mat(&format!("{p}.attn_k.weight"), gpu_ok, &mut bufs, &mut vram, &mut host_off, &mut slab_state)?);
                l.wv = Some(load_mat(&format!("{p}.attn_v.weight"), gpu_ok, &mut bufs, &mut vram, &mut host_off, &mut slab_state)?);
                l.wo = Some(load_mat(&format!("{p}.attn_output.weight"), gpu_ok, &mut bufs, &mut vram, &mut host_off, &mut slab_state)?);
                l.qn = up_f32(g, &format!("{p}.attn_q_norm.weight"), &mut bufs, &mut vram)?;
                l.kn = up_f32(g, &format!("{p}.attn_k_norm.weight"), &mut bufs, &mut vram)?;
            }

            layers.push(l);
            progress((il + 1) as f32 / cfg.n_layer as f32);
        }
        slab_state = (0, 0, 0);

        g.sync()?;

        // Optional built-in MTP speculative head (supports both llm-rs `mtp.*` and llama.cpp `blk.{n_layer}.nextn.*` layouts).
        let mtp_names = if sh.get("mtp.fc.weight").is_some() && sh.get("mtp.blk.0.attn_q.weight").is_some() {
            Some((
                "mtp.pre_fc_norm_embedding.weight".to_string(),
                "mtp.pre_fc_norm_hidden.weight".to_string(),
                "mtp.fc.weight".to_string(),
                "mtp.norm.weight".to_string(),
                "mtp.blk.0".to_string(),
            ))
        } else {
            let il = cfg.n_layer;
            if sh.get(&format!("blk.{il}.nextn.eh_proj.weight")).is_some()
                && sh.get(&format!("blk.{il}.attn_q.weight")).is_some()
            {
                Some((
                    format!("blk.{il}.nextn.embed_norm.weight"),
                    format!("blk.{il}.nextn.hidden_norm.weight"),
                    format!("blk.{il}.nextn.eh_proj.weight"),
                    format!("blk.{il}.nextn.shared_head_norm.weight"),
                    format!("blk.{il}"),
                ))
            } else {
                None
            }
        };
        let mtp = if host_layers == 0 && std::env::var_os("LLMRS_NO_MTP").is_none() {
            if let Some((n_emb, n_hid, n_fc, n_out, mp)) = mtp_names {
                let (free_mtp, _) = g.mem_info();
                let mut mtp_bytes = gpu_format(sh.need(&n_fc)?.1)?.1;
                for suf in ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"] {
                    mtp_bytes += gpu_format(sh.need(&format!("{mp}.{suf}.weight"))?.1)?.1;
                }
                if free_mtp >= mtp_bytes + 256_000_000 {
                    let pre_fc_norm_emb = up_f32(g, &n_emb, &mut bufs, &mut vram)?;
                    let pre_fc_norm_hid = up_f32(g, &n_hid, &mut bufs, &mut vram)?;
                    let fc = load_mat(&n_fc, true, &mut bufs, &mut vram, &mut host_off, &mut slab_state)?;
                    let norm = up_f32(g, &n_out, &mut bufs, &mut vram)?;
                    let layer = Layer {
                        recr: false,
                        attn_norm: up_f32(g, &format!("{mp}.attn_norm.weight"), &mut bufs, &mut vram)?,
                        post_norm: up_f32(g, &format!("{mp}.post_attention_norm.weight"), &mut bufs, &mut vram)?,
                        qkvz: None, qkv: None, z_gate: None, ba: None, beta: None, alpha: None,
                        conv_w: Ptr(0), dt: Ptr(0), a: Ptr(0), ssm_norm: Ptr(0), ssm_out: None,
                        wq: Some(load_mat(&format!("{mp}.attn_q.weight"), true, &mut bufs, &mut vram, &mut host_off, &mut slab_state)?),
                        wk: Some(load_mat(&format!("{mp}.attn_k.weight"), true, &mut bufs, &mut vram, &mut host_off, &mut slab_state)?),
                        wv: Some(load_mat(&format!("{mp}.attn_v.weight"), true, &mut bufs, &mut vram, &mut host_off, &mut slab_state)?),
                        wo: Some(load_mat(&format!("{mp}.attn_output.weight"), true, &mut bufs, &mut vram, &mut host_off, &mut slab_state)?),
                        qn: up_f32(g, &format!("{mp}.attn_q_norm.weight"), &mut bufs, &mut vram)?,
                        kn: up_f32(g, &format!("{mp}.attn_k_norm.weight"), &mut bufs, &mut vram)?,
                        ffn_gate: load_mat(&format!("{mp}.ffn_gate.weight"), true, &mut bufs, &mut vram, &mut host_off, &mut slab_state)?,
                        ffn_up: load_mat(&format!("{mp}.ffn_up.weight"), true, &mut bufs, &mut vram, &mut host_off, &mut slab_state)?,
                        ffn_down: load_mat(&format!("{mp}.ffn_down.weight"), true, &mut bufs, &mut vram, &mut host_off, &mut slab_state)?,
                    };
                    let elems = cap * cfg.nkv * cfg.hd;
                    let (mkc, mvc, mks, mvs) = if kv_mode > 0 {
                        let db = if kv_mode == 2 { elems / 2 } else { elems };
                        (g.zeros(db)?, g.zeros(db)?, g.zeros((elems / 32) * 2)?, g.zeros((elems / 32) * 2)?)
                    } else {
                        (g.zeros(elems * 2)?, g.zeros(elems * 2)?, g.zeros(4)?, g.zeros(4)?)
                    };
                    let emb = g.alloc(cfg.d * 4)?;
                    let hid = g.alloc(cfg.d * 4)?;
                    let cat_h = g.alloc(2 * cfg.d * 2)?;
                    let cat_xq = g.alloc(2 * cfg.d)?;
                    let cat_xd = g.alloc((2 * cfg.d / 32) * 4)?;
                    let d_pos = g.zeros(4)?;
                    let d_arg = g.zeros(4)?;
                    vram += mkc.bytes + mvc.bytes + mks.bytes + mvs.bytes
                        + emb.bytes + hid.bytes + cat_h.bytes + cat_xq.bytes + cat_xd.bytes + d_pos.bytes + d_arg.bytes;
                    Some(MtpHead {
                        pre_fc_norm_emb, pre_fc_norm_hid, fc, layer, norm,
                        kc: mkc, vc: mvc, ks: mks, vs: mvs,
                        emb, hid, cat_h, cat_xq, cat_xd, d_pos, d_arg,
                        kv_len: Cell::new(0),
                        pending_kv_len: Cell::new(0),
                    })
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        // Allocate recurrent state snapshots for speculative verification when MTP is active or VRAM permits.
        let (free_after, _) = g.mem_info();
        let force_spec = std::env::var_os("LLMRS_SPEC").is_some();
        let spec_est = SpecBuf::bytes(&cfg, n_recr, xq_len, out_n);
        let spec = if force_spec || free_after >= spec_est + 48_000_000 {
            vram += spec_est;
            Some(SpecBuf::new(g, &cfg, n_recr, xq_len, out_n)?)
        } else {
            None
        };

        if std::env::var_os("LLMRS_VERBOSE").is_some() {
            eprintln!(
                "[qwen35] loaded in {:.1}s, VRAM {:.2} GB ({host_layers} host layers{})",
                t0.elapsed().as_secs_f32(),
                vram as f64 / 1e9,
                if spec.is_some() { ", spec-verify on" } else { "" },
            );
        }
        let _ = row_bytes;
        let mut q = Qwen35 {
            cfg,
            embed: EmbedSource::Gguf(sh),
            layers,
            out_norm,
            output,
            s,
            stage,
            spec,
            mtp,
            seq: vec![],
            conv_state,
            ssm_state,
            kc,
            vc,
            ks,
            vs,
            kv_mode,
            sparse,
            thresh_mul,
            cap,
            prefill_chunk,
            _bufs: bufs,
            _host: host,
            graph: None,
            mega: None,
            fuse: None,
            vram,
            host_layers,
        };
        q.mega = q.mega_build(g)?;
        q.fuse = q.fuse_build(g)?;
        Ok(q)
    }

    /// Load a Basalt v2 (`.basalt`) NVFP4 Qwen3.5 pack directly into VRAM (with HostMap overflow).
    pub fn load_basalt(
        g: &Gpu,
        bf: BasaltFile,
        ctx: usize,
        kv_req: KvType,
        progress: &mut dyn FnMut(f32),
    ) -> Result<Qwen35> {
        let t0 = std::time::Instant::now();
        let mut cfg = Cfg::from_basalt(&bf)?;
        let te = bf.need("token_embd.weight")?;
        cfg.vocab = te.n_rows();

        let cap = ctx.max(64);
        let mut bufs: Vec<Buf> = vec![];
        let mut vram = 0usize;

        let up_f32 = |g: &Gpu, name: &str, bufs: &mut Vec<Buf>, vram: &mut usize| -> Result<Ptr> {
            let t = bf.need(name)?;
            let d = bf.data(t);
            let v: Vec<f32> = match t.ty_id {
                TYPE_F32 => d.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
                TYPE_F16 => d.chunks_exact(2).map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
                TYPE_BF16 => d.chunks_exact(2).map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
                other => bail!("basalt tensor '{name}': unsupported float type_id {other}"),
            };
            let b = g.upload(&v)?;
            let p = b.p();
            *vram += b.bytes;
            bufs.push(b);
            Ok(p)
        };

        let mat_names_for = |il: usize| -> Vec<String> {
            let p = format!("blk.{il}");
            let mut v = vec![];
            if cfg.recr[il] {
                if bf.tensor(&format!("{p}.attn_qkv_gate.weight")).is_some() {
                    v.push(format!("{p}.attn_qkv_gate.weight"));
                } else {
                    v.push(format!("{p}.attn_qkv.weight"));
                    v.push(format!("{p}.attn_gate.weight"));
                }
                if bf.tensor(&format!("{p}.ssm_beta_alpha.weight")).is_some() {
                    v.push(format!("{p}.ssm_beta_alpha.weight"));
                } else {
                    v.push(format!("{p}.ssm_beta.weight"));
                    v.push(format!("{p}.ssm_alpha.weight"));
                }
                v.push(format!("{p}.ssm_out.weight"));
            } else {
                v.push(format!("{p}.attn_q.weight"));
                v.push(format!("{p}.attn_k.weight"));
                v.push(format!("{p}.attn_v.weight"));
                v.push(format!("{p}.attn_output.weight"));
            }
            v.push(format!("{p}.ffn_gate.weight"));
            v.push(format!("{p}.ffn_up.weight"));
            v.push(format!("{p}.ffn_down.weight"));
            v
        };

        let out_name = if bf.tensor("output.weight").is_some() { "output.weight" } else { "token_embd.weight" };
        let out_t = bf.need(out_name)?;
        let out_n = out_t.n_rows();
        let out_bytes = out_t.bytes;
        let mut layer_bytes = vec![0usize; cfg.n_layer];
        for il in 0..cfg.n_layer {
            for nm in mat_names_for(il) {
                layer_bytes[il] += bf.need(&nm)?.bytes;
            }
        }
        let total_weight_bytes: usize = out_bytes + layer_bytes.iter().sum::<usize>();
        let n_full = cfg.recr.iter().filter(|&&r| !r).count();
        let n_recr = cfg.n_layer - n_full;
        let conv_ch = 2 * cfg.nk * cfg.s + cfg.nv * cfg.s;
        let states_est = n_recr * (3 * conv_ch * 4 + cfg.nv * cfg.s * cfg.s * 4);
        let q8_kv_est = n_full * 2 * (cap * cfg.nkv * cfg.hd + (cap * cfg.nkv * cfg.hd / 32) * 2);
        let reserve: usize = std::env::var("LLMRS_HEADROOM_GB")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .map_or(80_000_000, |v| (v * 1e9) as usize);
        let (free_init, _) = g.mem_info();
        let avail = free_init.saturating_sub(reserve);
        let kv_mode: i32 = match kv_req {
            KvType::F16 => 0,
            KvType::Q8 => 1,
            KvType::Q4 => 2,
            KvType::Auto => {
                if total_weight_bytes + states_est + q8_kv_est + 64_000_000 <= avail {
                    1
                } else {
                    2
                }
            }
        };

        let mut conv_state = vec![];
        let mut ssm_state = vec![];
        let mut kc = vec![];
        let mut vc = vec![];
        let mut ks = vec![];
        let mut vs = vec![];
        for il in 0..cfg.n_layer {
            if cfg.recr[il] {
                let cs = g.zeros(3 * conv_ch * 4)?;
                let ss = g.zeros(cfg.nv * cfg.s * cfg.s * 4)?;
                vram += cs.bytes + ss.bytes;
                conv_state.push(cs);
                ssm_state.push(ss);
            } else if kv_mode > 0 {
                let elems = cap * cfg.nkv * cfg.hd;
                let data_bytes = if kv_mode == 2 { elems / 2 } else { elems };
                let kb = g.zeros(data_bytes)?;
                let vb = g.zeros(data_bytes)?;
                let ksb = g.zeros((elems / 32) * 2)?;
                let vsb = g.zeros((elems / 32) * 2)?;
                vram += kb.bytes + vb.bytes + ksb.bytes + vsb.bytes;
                kc.push(kb);
                vc.push(vb);
                ks.push(ksb);
                vs.push(vsb);
            } else {
                let kb = g.zeros(cap * cfg.nkv * cfg.hd * 2)?;
                let vb = g.zeros(cap * cfg.nkv * cfg.hd * 2)?;
                vram += kb.bytes + vb.bytes;
                kc.push(kb);
                vc.push(vb);
            }
        }

        let xq_len = cfg.d.max(cfg.nv * cfg.s).max(cfg.nh * cfg.hd);
        let qkvz_max = (conv_ch + cfg.nv * cfg.s).max(cfg.nh * cfg.hd * 2);
        let max_k = cfg.d.max(cfg.ff).max(cfg.nv * cfg.s).max(cfg.nh * cfg.hd);
        let slab_halfs = (8_388_608usize).max(max_k * 256);
        let bh_cols = cfg.d.max(cfg.ff).max(cfg.nv * cfg.s).max(cfg.nh * cfg.hd);
        let bproj_row_bytes = (qkvz_max * 4).max(2 * cfg.ff * 2);
        let bgdn_cols = (cfg.nv * cfg.s).max(cfg.nh * cfg.hd);
        let batch_bytes_for = |ch: usize| -> usize {
            ch * (cfg.d * 4 + bh_cols * 2 + bproj_row_bytes + 2 * cfg.nkv * cfg.hd * 4 + 2 * cfg.nv * 4 + conv_ch * 4 + bgdn_cols * 4)
        };
        g.sync()?;
        let (free_now, _) = g.mem_info();
        let prefill_chunk = std::env::var("LLMRS_PREFILL_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|v| v.clamp(64, 1024))
            .unwrap_or_else(|| {
                if free_now >= total_weight_bytes + batch_bytes_for(512) + 450_000_000 {
                    512
                } else {
                    DEFAULT_PREFILL_CHUNK
                }
            });

        let s = Scratch {
            x: g.alloc(cfg.d * 4)?,
            xq: g.alloc(xq_len)?,
            xd: g.alloc(xq_len / 32 * 4)?,
            xs: g.alloc(xq_len / 32 * 4)?,
            proj: g.alloc(qkvz_max * 4)?,
            kv: g.alloc(2 * cfg.nkv * cfg.hd * 4)?,
            ba: g.alloc(2 * cfg.nv * 4)?,
            conv: g.alloc(conv_ch * 4)?,
            gdn: g.alloc(cfg.nv * cfg.s * 4)?,
            qrot: g.alloc(cfg.nh * cfg.hd * 4)?,
            part_m: g.alloc(cfg.nh * ATTN_SPLITS * 4)?,
            part_l: g.alloc(cfg.nh * ATTN_SPLITS * 4)?,
            part_o: g.alloc(cfg.nh * ATTN_SPLITS * cfg.hd * 4)?,
            gu: g.alloc(2 * cfg.ff * 4)?,
            fq: g.alloc(cfg.ff)?,
            fd: g.alloc(cfg.ff / 32 * 4)?,
            logits: g.alloc(out_n * 4)?,
            d_pos: g.zeros(4)?,
            h_buf: g.alloc(4)?,
            act_idx: g.alloc(4)?,
            act_val: g.alloc(4)?,
            d_rms: g.zeros(4)?,
            d_cnt: g.zeros(4)?,
            slab: g.alloc(slab_halfs * 2)?,
            slab_halfs,
            bx: g.alloc(prefill_chunk * cfg.d * 4)?,
            bh: g.alloc(prefill_chunk * bh_cols * 2)?,
            bproj: g.alloc(prefill_chunk * bproj_row_bytes)?,
            bkv: g.alloc(prefill_chunk * 2 * cfg.nkv * cfg.hd * 4)?,
            bba: g.alloc(prefill_chunk * 2 * cfg.nv * 4)?,
            bconv: g.alloc(prefill_chunk * conv_ch * 4)?,
            bgdn: g.alloc(prefill_chunk * bgdn_cols * 4)?,
        };
        vram += s.x.bytes + s.xq.bytes + s.xd.bytes + s.xs.bytes + s.proj.bytes + s.kv.bytes + s.ba.bytes
            + s.conv.bytes + s.gdn.bytes + s.qrot.bytes + s.part_m.bytes + s.part_l.bytes + s.part_o.bytes + s.gu.bytes
            + s.fq.bytes + s.fd.bytes + s.logits.bytes
            + s.d_pos.bytes + s.h_buf.bytes + s.act_idx.bytes + s.act_val.bytes + s.d_rms.bytes + s.d_cnt.bytes
            + s.slab.bytes + s.bx.bytes + s.bh.bytes + s.bproj.bytes + s.bkv.bytes + s.bba.bytes
            + s.bconv.bytes + s.bgdn.bytes;
        let stage = HostMap::new(cfg.d * 4 + 64)?;
        let out_norm = up_f32(g, "output_norm.weight", &mut bufs, &mut vram)?;

        let (free, _) = g.mem_info();
        let mut budget = free.saturating_sub(reserve);
        let out_in_vram = out_bytes <= budget;
        if out_in_vram {
            budget -= out_bytes;
        }
        let mut on_gpu = vec![false; cfg.n_layer];
        let mut host_bytes = if out_in_vram { 0 } else { out_bytes };
        let mut host_layers = 0usize;
        for il in 0..cfg.n_layer {
            if layer_bytes[il] <= budget {
                on_gpu[il] = true;
                budget -= layer_bytes[il];
            } else {
                host_bytes += layer_bytes[il];
                host_layers += 1;
            }
        }
        let host = if host_bytes > 0 { Some(HostMap::new(host_bytes)?) } else { None };
        let mut host_off = 0usize;

        if std::env::var_os("LLMRS_VERBOSE").is_some() {
            eprintln!(
                "[qwen35-basalt] {} layers ({} in VRAM, {} streamed from pinned RAM: {:.2} GB), KV({})/states {:.2} GB (ctx {cap})",
                cfg.n_layer,
                cfg.n_layer - host_layers,
                host_layers,
                host_bytes as f64 / 1e9,
                match kv_mode { 2 => "q4", 1 => "q8", _ => "f16" },
                vram as f64 / 1e9,
            );
        }

        let load_mat = |name: &str, in_vram: bool, bufs: &mut Vec<Buf>, vram: &mut usize, host_off: &mut usize| -> Result<Mat> {
            let t = bf.need(name)?;
            let raw = bf.data(t);
            let n = t.n_rows();
            let k = t.row_len();
            match t.ty_id {
                TYPE_NVFP4_PLANES => {
                    let gs = bf.scale_f32(name)?;
                    let p = if in_vram {
                        let b = g.upload(raw)?;
                        let p = b.p();
                        *vram += raw.len();
                        bufs.push(b);
                        p
                    } else {
                        let h = host.as_ref().unwrap();
                        let dst = unsafe { std::slice::from_raw_parts_mut(h.ptr.add(*host_off), raw.len()) };
                        dst.copy_from_slice(raw);
                        let p = Ptr(h.dev + *host_off as u64);
                        *host_off += raw.len();
                        p
                    };
                    Ok(Mat::nvfp4(p, n, k, gs))
                }
                TYPE_F8_E4M3 => {
                    let sname = format!("{}.scale", name.trim_end_matches(".weight"));
                    let sc_ptr = up_f32(g, &sname, bufs, vram)?;
                    let p = if in_vram {
                        let b = g.upload(raw)?;
                        let p = b.p();
                        *vram += raw.len();
                        bufs.push(b);
                        p
                    } else {
                        let h = host.as_ref().unwrap();
                        let dst = unsafe { std::slice::from_raw_parts_mut(h.ptr.add(*host_off), raw.len()) };
                        dst.copy_from_slice(raw);
                        let p = Ptr(h.dev + *host_off as u64);
                        *host_off += raw.len();
                        p
                    };
                    Ok(Mat::f8(p, n, k, sc_ptr))
                }
                TYPE_BF16 | TYPE_F16 => {
                    // Convert BF16 -> F16 so ty=2 is uniformly F16 across decode and prefill kernels
                    let mut tmp = vec![0u8; raw.len()];
                    if t.ty_id == TYPE_BF16 {
                        for (src, dst) in raw.chunks_exact(2).zip(tmp.chunks_exact_mut(2)) {
                            let h16 = f16::from_f32(bf16::from_le_bytes([src[0], src[1]]).to_f32());
                            dst.copy_from_slice(&h16.to_le_bytes());
                        }
                    } else {
                        tmp.copy_from_slice(raw);
                    }
                    let p = if in_vram {
                        let b = g.upload(&tmp)?;
                        let p = b.p();
                        *vram += tmp.len();
                        bufs.push(b);
                        p
                    } else {
                        let h = host.as_ref().unwrap();
                        let dst = unsafe { std::slice::from_raw_parts_mut(h.ptr.add(*host_off), tmp.len()) };
                        dst.copy_from_slice(&tmp);
                        let p = Ptr(h.dev + *host_off as u64);
                        *host_off += tmp.len();
                        p
                    };
                    Ok(Mat::new(p, 9, n, k))
                }
                other => bail!("basalt matrix '{name}': unsupported type_id {other}"),
            }
        };

        let output = load_mat(out_name, out_in_vram, &mut bufs, &mut vram, &mut host_off)?;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let p = format!("blk.{il}");
            let recr = cfg.recr[il];
            let gpu_ok = on_gpu[il];

            let attn_norm = up_f32(g, &format!("{p}.attn_norm.weight"), &mut bufs, &mut vram)?;
            let post_norm = up_f32(g, &format!("{p}.post_attention_norm.weight"), &mut bufs, &mut vram)?;

            let mut l = Layer {
                recr,
                attn_norm,
                post_norm,
                qkvz: None,
                qkv: None,
                z_gate: None,
                ba: None,
                beta: None,
                alpha: None,
                conv_w: Ptr(0),
                dt: Ptr(0),
                a: Ptr(0),
                ssm_norm: Ptr(0),
                ssm_out: None,
                wq: None,
                wk: None,
                wv: None,
                wo: None,
                qn: Ptr(0),
                kn: Ptr(0),
                ffn_gate: load_mat(&format!("{p}.ffn_gate.weight"), gpu_ok, &mut bufs, &mut vram, &mut host_off)?,
                ffn_up: load_mat(&format!("{p}.ffn_up.weight"), gpu_ok, &mut bufs, &mut vram, &mut host_off)?,
                ffn_down: load_mat(&format!("{p}.ffn_down.weight"), gpu_ok, &mut bufs, &mut vram, &mut host_off)?,
            };

            if recr {
                if bf.tensor(&format!("{p}.attn_qkv_gate.weight")).is_some() {
                    l.qkvz = Some(load_mat(&format!("{p}.attn_qkv_gate.weight"), gpu_ok, &mut bufs, &mut vram, &mut host_off)?);
                } else {
                    l.qkv = Some(load_mat(&format!("{p}.attn_qkv.weight"), gpu_ok, &mut bufs, &mut vram, &mut host_off)?);
                    l.z_gate = Some(load_mat(&format!("{p}.attn_gate.weight"), gpu_ok, &mut bufs, &mut vram, &mut host_off)?);
                }
                if bf.tensor(&format!("{p}.ssm_beta_alpha.weight")).is_some() {
                    l.ba = Some(load_mat(&format!("{p}.ssm_beta_alpha.weight"), gpu_ok, &mut bufs, &mut vram, &mut host_off)?);
                } else {
                    l.beta = Some(load_mat(&format!("{p}.ssm_beta.weight"), gpu_ok, &mut bufs, &mut vram, &mut host_off)?);
                    l.alpha = Some(load_mat(&format!("{p}.ssm_alpha.weight"), gpu_ok, &mut bufs, &mut vram, &mut host_off)?);
                }
                l.conv_w = up_f32(g, &format!("{p}.ssm_conv1d.weight"), &mut bufs, &mut vram)?;
                l.dt = up_f32(g, &format!("{p}.ssm_dt.bias"), &mut bufs, &mut vram)?;
                l.a = up_f32(g, &format!("{p}.ssm_a"), &mut bufs, &mut vram)?;
                l.ssm_norm = up_f32(g, &format!("{p}.ssm_norm.weight"), &mut bufs, &mut vram)?;
                l.ssm_out = Some(load_mat(&format!("{p}.ssm_out.weight"), gpu_ok, &mut bufs, &mut vram, &mut host_off)?);
            } else {
                l.wq = Some(load_mat(&format!("{p}.attn_q.weight"), gpu_ok, &mut bufs, &mut vram, &mut host_off)?);
                l.wk = Some(load_mat(&format!("{p}.attn_k.weight"), gpu_ok, &mut bufs, &mut vram, &mut host_off)?);
                l.wv = Some(load_mat(&format!("{p}.attn_v.weight"), gpu_ok, &mut bufs, &mut vram, &mut host_off)?);
                l.wo = Some(load_mat(&format!("{p}.attn_output.weight"), gpu_ok, &mut bufs, &mut vram, &mut host_off)?);
                l.qn = up_f32(g, &format!("{p}.attn_q_norm.weight"), &mut bufs, &mut vram)?;
                l.kn = up_f32(g, &format!("{p}.attn_k_norm.weight"), &mut bufs, &mut vram)?;
            }
            layers.push(l);
            progress((il + 1) as f32 / cfg.n_layer as f32);
        }

        g.sync()?;
        let (free_after, _) = g.mem_info();
        let force_spec = std::env::var_os("LLMRS_SPEC").is_some();
        let spec_est = SpecBuf::bytes(&cfg, n_recr, xq_len, out_n);
        let spec = if force_spec || free_after >= spec_est + 48_000_000 {
            vram += spec_est;
            Some(SpecBuf::new(g, &cfg, n_recr, xq_len, out_n)?)
        } else {
            None
        };

        if std::env::var_os("LLMRS_VERBOSE").is_some() {
            eprintln!(
                "[qwen35-basalt] loaded in {:.1}s, VRAM {:.2} GB ({host_layers} host layers{})",
                t0.elapsed().as_secs_f32(),
                vram as f64 / 1e9,
                if spec.is_some() { ", spec-verify on" } else { "" },
            );
        }
        Ok(Qwen35 {
            cfg,
            embed: EmbedSource::Basalt(bf),
            layers,
            out_norm,
            output,
            s,
            stage,
            spec,
            mtp: None,
            seq: vec![],
            conv_state,
            ssm_state,
            kc,
            vc,
            ks,
            vs,
            kv_mode,
            sparse: 0.0,
            thresh_mul: 0.0,
            cap,
            prefill_chunk,
            _bufs: bufs,
            _host: host,
            graph: None,
            mega: None,
            fuse: None,
            vram,
            host_layers,
        })
    }

    pub fn vram_bytes(&self) -> usize { self.vram }
    pub fn logits_ptr(&self) -> Ptr { self.s.logits.p() }
    pub fn n_out(&self) -> usize { self.output.n }
    pub fn can_verify(&self) -> bool { self.spec.is_some() }
    pub fn has_mtp(&self) -> bool { self.mtp.is_some() }

    /// Propose up to `n_draft` greedy speculative draft tokens using the built-in MTP head
    /// (chained single-layer full-attention predictor sharing `self.output`).
    /// Leaves `self.s.x` (the base model's last pre-final-norm hidden state) untouched.
    pub fn propose_mtp(&mut self, g: &Gpu, k: &Kern, last_tok: u32, n_draft: usize, eos: &[u32]) -> Result<Vec<u32>> {
        let Some(ref mtp) = self.mtp else { return Ok(vec![]) };
        if n_draft == 0 {
            return Ok(vec![]);
        }
        let c = &self.cfg;
        let s = &self.s;
        let start_pos = mtp.kv_len.get();
        if start_pos + n_draft >= self.cap {
            return Ok(vec![]);
        }
        mtp.pending_kv_len.set(start_pos);

        // Seed MTP hidden state from base model's last pre-final-norm hidden state `s.x`
        g.copy(mtp.hid.p(), s.x.p(), c.d * 4)?;

        let vocab = self.cfg.vocab.min(self.output.n);
        let mut out = Vec::with_capacity(n_draft);
        let mut cur_tok = last_tok;
        let mut cur_pos = start_pos;
        let kv_q8_i = self.kv_mode;
        let l = &mtp.layer;
        let nvfp4 = l.ffn_gate.ty >= 7;

        for _ in 0..n_draft {
            // Upload embedding of `cur_tok` and MTP KV position `cur_pos`
            unsafe {
                let row = std::slice::from_raw_parts_mut(self.stage.ptr as *mut f32, c.d);
                self.embed.read_row(cur_tok, c.d, row)?;
                *(self.stage.ptr.add(c.d * 4) as *mut i32) = cur_pos as i32;
                g.htod_raw(mtp.emb.p(), self.stage.ptr, c.d * 4)?;
                g.htod_raw(mtp.d_pos.p(), self.stage.ptr.add(c.d * 4), 4)?;
            }

            // 1. Pre-FC RMSNorm on emb & hid -> concatenated [2*D] -> fc -> mtp.hid [D]
            if mtp.fc.ty >= 7 {
                k.launch(
                    g,
                    "llm_norm_h",
                    (1, 1, 1),
                    256,
                    0,
                    &[A::P(mtp.emb.p()), A::P(mtp.pre_fc_norm_emb), A::I(c.d as i32), A::F(c.eps), A::P(mtp.cat_h.p())],
                )?;
                k.launch(
                    g,
                    "llm_norm_h",
                    (1, 1, 1),
                    256,
                    0,
                    &[
                        A::P(mtp.hid.p()), A::P(mtp.pre_fc_norm_hid), A::I(c.d as i32), A::F(c.eps),
                        A::P(Ptr(mtp.cat_h.p().0 + (c.d * 2) as u64)),
                    ],
                )?;
                self.gemv_h(g, k, &[mtp.fc], mtp.cat_h.p(), mtp.hid.p(), false)?;
            } else {
                k.launch(
                    g,
                    "llm_norm_q8",
                    (1, 1, 1),
                    1024,
                    0,
                    &[A::P(mtp.emb.p()), A::P(mtp.pre_fc_norm_emb), A::I(c.d as i32), A::F(c.eps), A::P(mtp.cat_xq.p()), A::P(mtp.cat_xd.p())],
                )?;
                k.launch(
                    g,
                    "llm_norm_q8",
                    (1, 1, 1),
                    1024,
                    0,
                    &[
                        A::P(mtp.hid.p()), A::P(mtp.pre_fc_norm_hid), A::I(c.d as i32), A::F(c.eps),
                        A::P(Ptr(mtp.cat_xq.p().0 + c.d as u64)),
                        A::P(Ptr(mtp.cat_xd.p().0 + ((c.d / 32) * 4) as u64)),
                    ],
                )?;
                self.gemv(g, k, &[mtp.fc], mtp.cat_xq.p(), mtp.cat_xd.p(), mtp.hid.p(), false)?;
            }

            // 2. Single full-attention Qwen3.5 block on `mtp.hid`
            if nvfp4 {
                k.launch(g, "llm_norm_h", (1, 1, 1), 256, 0, &[A::P(mtp.hid.p()), A::P(l.attn_norm), A::I(c.d as i32), A::F(c.eps), A::P(s.bh.p())])?;
                self.gemv_h(g, k, &[l.wq.unwrap()], s.bh.p(), s.proj.p(), false)?;
                self.gemv_h(g, k, &[l.wk.unwrap(), l.wv.unwrap()], s.bh.p(), s.kv.p(), false)?;
            } else {
                k.launch(
                    g,
                    "llmrq_norm_q8_xs",
                    (1, 1, 1),
                    1024,
                    0,
                    &[
                        A::P(mtp.hid.p()), A::P(l.attn_norm), A::I(c.d as i32), A::F(c.eps),
                        A::P(s.xq.p()), A::P(s.xd.p()), A::P(s.xs.p()), A::P(Ptr::NULL), A::P(Ptr::NULL),
                    ],
                )?;
                self.gemv_xs(g, k, &[l.wq.unwrap()], s.xq.p(), s.xd.p(), s.xs.p(), s.proj.p(), false)?;
                self.gemv_xs(g, k, &[l.wk.unwrap(), l.wv.unwrap()], s.xq.p(), s.xd.p(), s.xs.p(), s.kv.p(), false)?;
            }
            let kvw = c.nkv * c.hd;
            let (kc_p, vc_p, kq_p, ks_p, vq_p, vs_p) = if self.kv_mode > 0 {
                (Ptr::NULL, Ptr::NULL, mtp.kc.p(), mtp.ks.p(), mtp.vc.p(), mtp.vs.p())
            } else {
                (mtp.kc.p(), mtp.vc.p(), Ptr::NULL, Ptr::NULL, Ptr::NULL, Ptr::NULL)
            };
            k.launch(
                g,
                "q35_qk_rope_d",
                ((c.nh + c.nkv) as u32, 1, 1),
                c.hd as u32,
                0,
                &[
                    A::P(s.proj.p()), A::P(s.kv.p()), A::P(s.kv.p().f32(kvw)), A::P(l.qn), A::P(l.kn),
                    A::I(c.nh as i32), A::I(c.nkv as i32), A::I(c.hd as i32), A::I(c.n_rot as i32),
                    A::F(c.rope_base), A::F(c.eps), A::P(mtp.d_pos.p()),
                    A::P(s.qrot.p()), A::I(kv_q8_i), A::P(kc_p), A::P(vc_p),
                    A::P(kq_p), A::P(ks_p), A::P(vq_p), A::P(vs_p),
                ],
            )?;
            k.launch(
                g,
                "q35_attn_dec_split_d",
                (c.nh as u32, ATTN_SPLITS as u32, 1),
                c.hd as u32,
                0,
                &[
                    A::P(s.qrot.p()), A::I(kv_q8_i), A::P(kc_p), A::P(vc_p),
                    A::P(kq_p), A::P(ks_p), A::P(vq_p), A::P(vs_p),
                    A::P(mtp.d_pos.p()), A::I(c.nkv as i32), A::I(c.hd as i32),
                    A::I((c.nh / c.nkv) as i32), A::F(1.0 / (c.hd as f32).sqrt()),
                    A::P(s.part_m.p()), A::P(s.part_l.p()), A::P(s.part_o.p()),
                ],
            )?;
            k.launch(
                g,
                "q35_attn_merge_d",
                (c.nh as u32, 1, 1),
                c.hd as u32,
                0,
                &[
                    A::P(s.part_m.p()), A::P(s.part_l.p()), A::P(s.part_o.p()),
                    A::I(ATTN_SPLITS as i32), A::I(c.hd as i32),
                    A::P(s.proj.p()), A::P(s.xq.p()), A::P(s.xd.p()),
                ],
            )?;
            if nvfp4 {
                k.launch(g, "llm_q8_to_h", (grid(c.nh * c.hd, 256), 1, 1), 256, 0, &[A::P(s.xq.p()), A::P(s.xd.p()), A::I((c.nh * c.hd) as i32), A::P(s.bh.p())])?;
                self.gemv_h(g, k, &[l.wo.unwrap()], s.bh.p(), mtp.hid.p(), true)?;
            } else {
                self.gemv(g, k, &[l.wo.unwrap()], s.xq.p(), s.xd.p(), mtp.hid.p(), true)?;
            }

            // 3. FFN block on `mtp.hid`
            if nvfp4 {
                k.launch(g, "llm_norm_h", (1, 1, 1), 256, 0, &[A::P(mtp.hid.p()), A::P(l.post_norm), A::I(c.d as i32), A::F(c.eps), A::P(s.bh.p())])?;
                self.gemv_h(g, k, &[l.ffn_gate, l.ffn_up], s.bh.p(), s.gu.p(), false)?;
                k.launch(g, "llm_silu_f2h", (grid(c.ff, 256), 1, 1), 256, 0, &[A::P(s.gu.p()), A::I(c.ff as i32), A::I(1), A::P(s.bh.p())])?;
                self.gemv_h(g, k, &[l.ffn_down], s.bh.p(), mtp.hid.p(), true)?;
            } else {
                k.launch(
                    g,
                    "llmrq_norm_q8_xs",
                    (1, 1, 1),
                    1024,
                    0,
                    &[
                        A::P(mtp.hid.p()), A::P(l.post_norm), A::I(c.d as i32), A::F(c.eps),
                        A::P(s.xq.p()), A::P(s.xd.p()), A::P(s.xs.p()), A::P(Ptr::NULL), A::P(Ptr::NULL),
                    ],
                )?;
                self.gemv_xs(g, k, &[l.ffn_gate, l.ffn_up], s.xq.p(), s.xd.p(), s.xs.p(), s.gu.p(), false)?;
                if l.ffn_down.ty == 6 {
                    k.launch(g, "llmrq_silu_rms", (1, 1, 1), 1024, 0, &[A::P(s.gu.p()), A::I(c.ff as i32), A::P(s.h_buf.p()), A::P(s.d_rms.p()), A::P(s.d_cnt.p())])?;
                    k.launch(g, "llmrq_compact", (grid(c.ff, 256), 1, 1), 256, 0, &[A::P(s.h_buf.p()), A::I(c.ff as i32), A::P(s.d_rms.p()), A::F(self.thresh_mul), A::P(s.act_idx.p()), A::P(s.act_val.p()), A::P(s.d_cnt.p())])?;
                    k.launch(g, "llmrq_down_sparse_lq4_64", ((c.d / 512) as u32, 48, 1), 128, 0, &[A::P(l.ffn_down.p), A::P(s.act_idx.p()), A::P(s.act_val.p()), A::P(s.d_cnt.p()), A::I(c.d as i32), A::P(mtp.hid.p())])?;
                } else {
                    k.launch(g, "llm_silu_q8", (grid(c.ff, 256), 1, 1), 256, 0, &[A::P(s.gu.p()), A::I(c.ff as i32), A::P(s.fq.p()), A::P(s.fd.p())])?;
                    self.gemv(g, k, &[l.ffn_down], s.fq.p(), s.fd.p(), mtp.hid.p(), true)?;
                }
            }

            // 4. Final MTP norm + shared LM head -> GPU argmax
            if self.output.ty >= 7 {
                k.launch(g, "llm_norm_h", (1, 1, 1), 256, 0, &[A::P(mtp.hid.p()), A::P(mtp.norm), A::I(c.d as i32), A::F(c.eps), A::P(s.bh.p())])?;
                self.gemv_h(g, k, &[self.output], s.bh.p(), s.logits.p(), false)?;
            } else {
                k.launch(g, "llm_norm_q8", (1, 1, 1), 1024, 0, &[A::P(mtp.hid.p()), A::P(mtp.norm), A::I(c.d as i32), A::F(c.eps), A::P(s.xq.p()), A::P(s.xd.p())])?;
                self.gemv(g, k, &[self.output], s.xq.p(), s.xd.p(), s.logits.p(), false)?;
            }
            k.launch(g, "llm_argmax", (1, 1, 1), 512, 0, &[A::P(s.logits.p()), A::I(vocab as i32), A::P(mtp.d_arg.p())])?;
            let draft_tok = g.download::<u32>(mtp.d_arg.p(), 1)?[0];
            cur_pos += 1;
            mtp.kv_len.set(cur_pos);
            if eos.contains(&draft_tok) {
                break;
            }
            out.push(draft_tok);
            cur_tok = draft_tok;
        }
        Ok(out)
    }

    /// Final hidden state `[D]` of the last processed token (from batch `bx` or decode `x`).
    pub fn last_hidden(&self, g: &Gpu, last_chunk_len: usize) -> Result<Vec<f32>> {
        let d = self.cfg.d;
        let ptr = if last_chunk_len >= 4 {
            self.s.bx.p().f32((last_chunk_len - 1) * d)
        } else {
            self.s.x.p()
        };
        g.download::<f32>(ptr, d)
    }

    pub fn reset(&self, g: &Gpu) -> Result<()> {
        for b in self.conv_state.iter().chain(&self.ssm_state) {
            g.memset(b.p(), b.bytes)?;
        }
        if let Some(ref mtp) = self.mtp {
            mtp.kv_len.set(0);
            mtp.pending_kv_len.set(0);
        }
        Ok(())
    }

    /// Bytes per position per K or V tensor: `(data_bytes, scale_bytes)`.
    fn kv_row_bytes(&self) -> (usize, usize) {
        let elems = self.cfg.nkv * self.cfg.hd;
        match self.kv_mode {
            2 => (elems / 2, (elems / 32) * 2),
            1 => (elems, (elems / 32) * 2),
            _ => (elems * 2, 0),
        }
    }

    /// Bytes of attention K/V per cached token (all full-attention layers, K and V + scales).
    pub fn kv_token_bytes(&self) -> usize {
        let (dr, sr) = self.kv_row_bytes();
        self.kc.len() * 2 * (dr + sr)
    }

    /// Save attention K/V of positions `0..n` to host memory (for multi-conversation `slots`).
    pub fn kv_save(&self, g: &Gpu, n: usize) -> Result<Vec<u8>> {
        let (dr, sr) = self.kv_row_bytes();
        let mut buf = vec![0u8; n * self.kv_token_bytes()];
        let mut off = 0usize;
        for ia in 0..self.kc.len() {
            for b in [&self.kc[ia], &self.vc[ia]] {
                unsafe { g.dtoh_raw(buf.as_mut_ptr().add(off), b.p(), n * dr)? };
                off += n * dr;
            }
            if sr > 0 {
                for b in [&self.ks[ia], &self.vs[ia]] {
                    unsafe { g.dtoh_raw(buf.as_mut_ptr().add(off), b.p(), n * sr)? };
                    off += n * sr;
                }
            }
        }
        g.sync()?;
        Ok(buf)
    }

    /// Restore positions `0..n` from a `kv_save` blob that holds `total` positions.
    pub fn kv_load(&self, g: &Gpu, blob: &[u8], total: usize, n: usize) -> Result<()> {
        let (dr, sr) = self.kv_row_bytes();
        if blob.len() != total * self.kv_token_bytes() || n > total || n > self.cap {
            bail!("kv blob mismatch: {} bytes for {total} positions, {n} wanted", blob.len());
        }
        let mut off = 0usize;
        for ia in 0..self.kc.len() {
            for b in [&self.kc[ia], &self.vc[ia]] {
                unsafe { g.htod_raw(b.p(), blob.as_ptr().add(off), n * dr)? };
                off += total * dr;
            }
            if sr > 0 {
                for b in [&self.ks[ia], &self.vs[ia]] {
                    unsafe { g.htod_raw(b.p(), blob.as_ptr().add(off), n * sr)? };
                    off += total * sr;
                }
            }
        }
        g.sync()
    }

    pub fn snapshot_recurrent_host(&self, g: &Gpu) -> Result<Vec<u8>> {
        let total: usize = self.conv_state.iter().chain(&self.ssm_state).map(|b| b.bytes).sum();
        let mut buf = vec![0u8; total];
        let mut off = 0usize;
        for b in self.conv_state.iter().chain(&self.ssm_state) {
            unsafe { g.dtoh_raw(buf.as_mut_ptr().add(off), b.p(), b.bytes)? };
            off += b.bytes;
        }
        g.sync()?;
        Ok(buf)
    }

    pub fn restore_recurrent_host(&mut self, g: &Gpu, data: &[u8], seq_prefix: &[u32]) -> Result<()> {
        let total: usize = self.conv_state.iter().chain(&self.ssm_state).map(|b| b.bytes).sum();
        if data.len() != total {
            bail!("recurrent snapshot size mismatch: got {}, expected {total}", data.len());
        }
        let mut off = 0usize;
        for b in self.conv_state.iter().chain(&self.ssm_state) {
            unsafe { g.htod_raw(b.p(), data.as_ptr().add(off), b.bytes)? };
            off += b.bytes;
        }
        g.sync()?;
        self.seq.clear();
        self.seq.extend_from_slice(seq_prefix);
        Ok(())
    }

    fn gemv(&self, g: &Gpu, k: &Kern, ms: &[Mat], xq: Ptr, xd: Ptr, y: Ptr, acc: bool) -> Result<()> {
        self.gemv_b(g, k, 1, ms, xq, xd, y, acc)
    }

    fn gemv_xs(&self, g: &Gpu, k: &Kern, ms: &[Mat], xq: Ptr, xd: Ptr, xs: Ptr, y: Ptr, acc: bool) -> Result<()> {
        let kk = ms[0].k;
        if ms.len() <= 2 && (kk % 512 == 0) && ms.iter().all(|m| m.ty == 5) {
            let a = ms[0];
            let b = ms.get(1).copied().unwrap_or(Mat::new(Ptr(0), 5, 0, kk));
            let rows = a.n + b.n;
            return k.launch(
                g,
                "llmrq_gemv1_lq4_64",
                (grid(rows, 4), 1, 1),
                128,
                0,
                &[
                    A::P(a.p),
                    A::I(a.n as i32),
                    A::P(b.p),
                    A::I(b.n as i32),
                    A::P(xq),
                    A::P(xd),
                    A::P(xs),
                    A::P(y),
                    A::I(kk as i32),
                    A::I(acc as i32),
                ],
            );
        }
        self.gemv_b(g, k, 1, ms, xq, xd, y, acc)
    }

    fn gemv_b(&self, g: &Gpu, k: &Kern, b_cols: usize, ms: &[Mat], xq: Ptr, xd: Ptr, y: Ptr, acc: bool) -> Result<()> {
        let kk = ms[0].k;
        let z = Mat::new(Ptr(0), 3, 0, kk);
        let m = |i: usize| ms.get(i).copied().unwrap_or(z);
        let (a, b, c) = (m(0), m(1), m(2));
        let rows = a.n + b.n + c.n;
        let name = match b_cols {
            1 => "llm_gemv1",
            2 => "llm_gemv2",
            3..=4 => "llm_gemv4",
            _ => "llm_gemv8",
        };
        k.launch(
            g,
            name,
            (grid(rows, 4), 1, 1),
            128,
            0,
            &[
                A::P(a.p), A::I(a.ty), A::I(a.n as i32),
                A::P(b.p), A::I(b.ty), A::I(b.n as i32),
                A::P(c.p), A::I(c.ty), A::I(c.n as i32),
                A::P(xq), A::P(xd), A::P(y),
                A::I(kk as i32), A::I(rows as i32), A::I(acc as i32),
            ],
        )
    }

    fn embed_and_pos(&self, g: &Gpu, tok: u32, pos: usize) -> Result<()> {
        let d = self.cfg.d;
        // write directly into pinned staging buffer for async dma without stream sync
        unsafe {
            let row = std::slice::from_raw_parts_mut(self.stage.ptr as *mut f32, d);
            self.embed.read_row(tok, d, row)?;
            *(self.stage.ptr.add(d * 4) as *mut i32) = pos as i32;
            g.htod_raw(self.s.x.p(), self.stage.ptr, d * 4)?;
            g.htod_raw(self.s.d_pos.p(), self.stage.ptr.add(d * 4), 4)?;
        }
        Ok(())
    }

    fn embed_batch(&self, g: &Gpu, toks: &[u32]) -> Result<()> {
        let d = self.cfg.d;
        let mut rows = vec![0.0f32; toks.len() * d];
        for (i, &tok) in toks.iter().enumerate() {
            self.embed.read_row(tok, d, &mut rows[i * d..(i + 1) * d])?;
        }
        g.upload_to(self.s.bx.p(), &rows)
    }

    /// Single-token GEMV from FP16 activations `x_h[K]` for NVFP4_PLANES (ty=7), F8_E4M3 (ty=8), or BF16 (ty=2).
    fn gemv_h(&self, g: &Gpu, k: &Kern, ms: &[Mat], x_h: Ptr, y: Ptr, acc: bool) -> Result<()> {
        let kk = ms[0].k;
        match ms[0].ty {
            7 => {
                let z = Mat::nvfp4(Ptr::NULL, 0, kk, 1.0);
                let a = ms[0];
                let b = ms.get(1).copied().unwrap_or(z);
                let c = ms.get(2).copied().unwrap_or(z);
                let rows = a.n + b.n + c.n;
                k.launch(
                    g,
                    "nvfp4_gemv1",
                    (grid(rows, 4), 1, 1),
                    128,
                    0,
                    &[
                        A::P(a.p), A::F(a.gs), A::I(a.n as i32),
                        A::P(b.p), A::F(b.gs), A::I(b.n as i32),
                        A::P(c.p), A::F(c.gs), A::I(c.n as i32),
                        A::P(x_h), A::P(y), A::I(kk as i32), A::I(acc as i32),
                    ],
                )
            }
            8 => {
                let a = ms[0];
                k.launch(
                    g,
                    "f8_e4m3_gemv1",
                    (grid(a.n, 4), 1, 1),
                    128,
                    0,
                    &[A::P(a.p), A::P(a.scale), A::P(x_h), A::P(y), A::I(kk as i32), A::I(a.n as i32), A::I(acc as i32)],
                )
            }
            9 => {
                let a = ms[0];
                let b = ms.get(1).copied().unwrap_or(Mat::new(Ptr::NULL, 9, 0, kk));
                let rows = a.n + b.n;
                k.launch(
                    g,
                    "llm_f16_gemv1_h",
                    (grid(rows, 4), 1, 1),
                    128,
                    0,
                    &[A::P(a.p), A::I(a.n as i32), A::P(b.p), A::I(b.n as i32), A::P(x_h), A::P(y), A::I(kk as i32), A::I(acc as i32)],
                )
            }
            other => bail!("gemv_h: unsupported matrix type {other}"),
        }
    }

    /// Tiled FP16 dequant + cuBLAS Tensor Core GEMM for batched prefill (`M` tokens).
    /// Handles both row-major weights (`ty = 0..5`) and transposed neuron-major `LQ4_64T` (`ty = 6`).
    #[allow(clippy::too_many_arguments)]
    fn linear_h_tiled(
        &self,
        g: &Gpu,
        k: &Kern,
        m_mat: Mat,
        m_tok: usize,
        x_h: Ptr,
        lda: usize,
        y: Ptr,
        ldy: usize,
        col_off: usize,
        beta: f32,
        c16: bool,
    ) -> Result<()> {
        let elem_b = if c16 { 2usize } else { 4usize };
        let slab = self.s.slab.p();
        if m_mat.ty == 6 {
            // Transposed [K=m_mat.n, N=m_mat.k]: Y[M, N] (+)= X[M, K] @ W_T[K, N]
            let kk = m_mat.n;
            let nn = m_mat.k;
            let rb = row_bytes(6, nn);
            let mut strip = (self.s.slab_halfs / nn).min(kk).max(1);
            if strip < kk && strip >= 128 {
                strip &= !63;
            }
            let y_ptr = Ptr(y.0 + (col_off * elem_b) as u64);
            let mut k0 = 0usize;
            while k0 < kk {
                let nk = strip.min(kk - k0);
                let w_ptr = Ptr(m_mat.p.0 + (k0 * rb) as u64);
                k.launch(
                    g,
                    "llmrq_deq_lq4_64_h",
                    (grid(nk * (nn / 512), 4), 1, 1),
                    128,
                    0,
                    &[A::P(w_ptr), A::I(nn as i32), A::I(nk as i32), A::P(slab)],
                )?;
                let x_ptr = Ptr(x_h.0 + (k0 * 2) as u64);
                let b_cur = if k0 == 0 { beta } else { 1.0 };
                k.gemm_h_nn(m_tok, nn, nk, x_ptr, lda, slab, y_ptr, ldy, b_cur, c16)?;
                k0 += nk;
            }
        } else if m_mat.ty == 7 {
            // NVFP4_PLANES [N=m_mat.n, K=m_mat.k]
            let nn = m_mat.n;
            let kk = m_mat.k;
            let mut strip = (self.s.slab_halfs / kk).min(nn).max(1);
            if strip < nn && strip >= 128 {
                strip &= !127;
            }
            let mut r0 = 0usize;
            while r0 < nn {
                let nr = strip.min(nn - r0);
                k.launch(
                    g,
                    "nvfp4_deq_h",
                    (grid(nr * (kk / 16), 128), 1, 1),
                    128,
                    0,
                    &[
                        A::P(m_mat.p), A::I(nn as i32), A::I(kk as i32),
                        A::I(r0 as i32), A::I(nr as i32), A::F(m_mat.gs), A::P(slab),
                    ],
                )?;
                let y_ptr = Ptr(y.0 + ((col_off + r0) * elem_b) as u64);
                k.gemm_h(m_tok, nr, kk, x_h, lda, slab, y_ptr, ldy, beta, c16)?;
                r0 += nr;
            }
        } else if m_mat.ty == 8 {
            // F8_E4M3 [N=m_mat.n, K=m_mat.k] with per-row FP32 scales
            let nn = m_mat.n;
            let kk = m_mat.k;
            let mut strip = (self.s.slab_halfs / kk).min(nn).max(1);
            if strip < nn && strip >= 128 {
                strip &= !63;
            }
            let mut r0 = 0usize;
            while r0 < nn {
                let nr = strip.min(nn - r0);
                k.launch(
                    g,
                    "f8_e4m3_deq_h",
                    (grid(nr * (kk / 8), 256), 1, 1),
                    256,
                    0,
                    &[
                        A::P(m_mat.p), A::P(m_mat.scale), A::I(kk as i32),
                        A::I(r0 as i32), A::I(nr as i32), A::P(slab),
                    ],
                )?;
                let y_ptr = Ptr(y.0 + ((col_off + r0) * elem_b) as u64);
                k.gemm_h(m_tok, nr, kk, x_h, lda, slab, y_ptr, ldy, beta, c16)?;
                r0 += nr;
            }
        } else if m_mat.ty == 9 {
            // Contiguous FP16 [N=m_mat.n, K=m_mat.k]: direct Tensor Core GEMM (zero dequant!)
            let y_ptr = Ptr(y.0 + (col_off * elem_b) as u64);
            k.gemm_h(m_tok, m_mat.n, m_mat.k, x_h, lda, m_mat.p, y_ptr, ldy, beta, c16)?;
        } else {
            // Row-major [N=m_mat.n, K=m_mat.k]: Y[M, N] (+)= X[M, K] @ W[N, K]^T
            let nn = m_mat.n;
            let kk = m_mat.k;
            let rb = row_bytes(m_mat.ty, kk);
            let mut strip = (self.s.slab_halfs / kk).min(nn).max(1);
            if strip < nn && strip >= 128 {
                strip &= !63;
            }
            let mut r0 = 0usize;
            while r0 < nn {
                let nr = strip.min(nn - r0);
                let w_ptr = Ptr(m_mat.p.0 + (r0 * rb) as u64);
                if m_mat.ty == 5 && kk % 512 == 0 {
                    k.launch(
                        g,
                        "llmrq_deq_lq4_64_h",
                        (grid(nr * (kk / 512), 4), 1, 1),
                        128,
                        0,
                        &[A::P(w_ptr), A::I(kk as i32), A::I(nr as i32), A::P(slab)],
                    )?;
                } else {
                    k.launch(
                        g,
                        "llm_deq_h",
                        (grid(nr * (kk / 8), 256), 1, 1),
                        256,
                        0,
                        &[A::P(w_ptr), A::I(m_mat.ty), A::I(kk as i32), A::I(nr as i32), A::P(slab)],
                    )?;
                }
                let y_ptr = Ptr(y.0 + ((col_off + r0) * elem_b) as u64);
                k.gemm_h(m_tok, nr, kk, x_h, lda, slab, y_ptr, ldy, beta, c16)?;
                r0 += nr;
            }
        }
        Ok(())
    }

    /// Batched Tensor Core prefill for `M` tokens (`1 <= M <= PREFILL_CHUNK`) starting at `pos0`.
    pub fn step_batch(
        &self,
        g: &Gpu,
        k: &Kern,
        toks: &[u32],
        pos0: usize,
        want_last_logits: bool,
        all_logits: Option<Ptr>,
    ) -> Result<()> {
        let m = toks.len();
        let c = &self.cfg;
        let s = &self.s;
        if pos0 + m > self.cap {
            bail!("context full ({} positions)", self.cap);
        }
        self.embed_batch(g, toks)?;
        g.set_l2_persist(s.slab.p(), s.slab.bytes, 1.0);
        let conv_ch = 2 * c.nk * c.s + c.nv * c.s;
        let qkvz_stride = conv_ch + c.nv * c.s;
        let kv_q8_i = self.kv_mode;
        let (mut ir, mut ia) = (0usize, 0usize);

        for l in &self.layers {
            // 1. Pre-attention RMSNorm -> FP16 [M, D]
            k.launch(
                g,
                "llm_norm_h",
                (m as u32, 1, 1),
                256,
                0,
                &[A::P(s.bx.p()), A::P(l.attn_norm), A::I(c.d as i32), A::F(c.eps), A::P(s.bh.p())],
            )?;

            // 2. Token mixer (Gated DeltaNet or Full Attention), accumulated directly into s.bx [M, D]
            if l.recr {
                if let Some(qkvz) = l.qkvz {
                    self.linear_h_tiled(g, k, qkvz, m, s.bh.p(), c.d, s.bproj.p(), qkvz_stride, 0, 0.0, false)?;
                } else {
                    self.linear_h_tiled(g, k, l.qkv.unwrap(), m, s.bh.p(), c.d, s.bproj.p(), qkvz_stride, 0, 0.0, false)?;
                    self.linear_h_tiled(g, k, l.z_gate.unwrap(), m, s.bh.p(), c.d, s.bproj.p(), qkvz_stride, conv_ch, 0.0, false)?;
                }
                if let Some(ba) = l.ba {
                    self.linear_h_tiled(g, k, ba, m, s.bh.p(), c.d, s.bba.p(), 2 * c.nv, 0, 0.0, false)?;
                } else {
                    self.linear_h_tiled(g, k, l.beta.unwrap(), m, s.bh.p(), c.d, s.bba.p(), 2 * c.nv, 0, 0.0, false)?;
                    self.linear_h_tiled(g, k, l.alpha.unwrap(), m, s.bh.p(), c.d, s.bba.p(), 2 * c.nv, c.nv, 0.0, false)?;
                }
                if m >= 16 {
                    k.launch(
                        g,
                        "q35_gdn_conv_batch_par",
                        (grid(conv_ch, 256), grid(m, 8), 1),
                        256,
                        0,
                        &[
                            A::P(s.bproj.p()), A::I(qkvz_stride as i32), A::P(self.conv_state[ir].p()),
                            A::P(l.conv_w), A::I(conv_ch as i32), A::I(m as i32), A::P(s.bconv.p()),
                        ],
                    )?;
                    k.launch(
                        g,
                        "q35_gdn_conv_state_update",
                        (grid(conv_ch, 256), 1, 1),
                        256,
                        0,
                        &[
                            A::P(s.bproj.p()), A::I(qkvz_stride as i32), A::P(self.conv_state[ir].p()),
                            A::I(conv_ch as i32), A::I(m as i32),
                        ],
                    )?;
                } else {
                    k.launch(
                        g,
                        "q35_gdn_conv_batch",
                        (grid(conv_ch, 256), 1, 1),
                        256,
                        0,
                        &[
                            A::P(s.bproj.p()), A::I(qkvz_stride as i32), A::P(self.conv_state[ir].p()),
                            A::P(l.conv_w), A::I(conv_ch as i32), A::I(m as i32), A::P(s.bconv.p()),
                            A::P(Ptr::NULL),
                        ],
                    )?;
                }
                k.launch(
                    g,
                    "q35_gdn_step_batch",
                    (c.nv as u32, 4, 1),
                    256,
                    0,
                    &[
                        A::P(s.bconv.p()), A::P(s.bba.p()), A::P(l.dt), A::P(l.a),
                        A::P(self.ssm_state[ir].p()), A::P(s.bgdn.p()),
                        A::I(c.nk as i32), A::I(c.nv as i32), A::I(c.s as i32), A::I(m as i32), A::F(c.eps),
                    ],
                )?;
                k.launch(
                    g,
                    "q35_gated_norm_h_batch",
                    (c.nv as u32, m as u32, 1),
                    c.s as u32,
                    0,
                    &[
                        A::P(s.bgdn.p()), A::P(s.bproj.p()), A::I(qkvz_stride as i32), A::I(conv_ch as i32),
                        A::P(l.ssm_norm), A::I(c.nv as i32), A::I(c.s as i32), A::F(c.eps), A::P(s.bh.p()),
                    ],
                )?;
                self.linear_h_tiled(g, k, l.ssm_out.unwrap(), m, s.bh.p(), c.nv * c.s, s.bx.p(), c.d, 0, 1.0, false)?;
                ir += 1;
            } else {
                let q_cols = c.nh * c.hd * 2;
                let kvw = c.nkv * c.hd;
                self.linear_h_tiled(g, k, l.wq.unwrap(), m, s.bh.p(), c.d, s.bproj.p(), q_cols, 0, 0.0, false)?;
                // Store K [M, kvw] then V [M, kvw] contiguously inside s.bkv
                let b_k = s.bkv.p();
                let b_v = s.bkv.p().f32(m * kvw);
                self.linear_h_tiled(g, k, l.wk.unwrap(), m, s.bh.p(), c.d, b_k, kvw, 0, 0.0, false)?;
                self.linear_h_tiled(g, k, l.wv.unwrap(), m, s.bh.p(), c.d, b_v, kvw, 0, 0.0, false)?;
                let (kc_p, vc_p, kq_p, ks_p, vq_p, vs_p) = if self.kv_mode > 0 {
                    (Ptr::NULL, Ptr::NULL, self.kc[ia].p(), self.ks[ia].p(), self.vc[ia].p(), self.vs[ia].p())
                } else {
                    (self.kc[ia].p(), self.vc[ia].p(), Ptr::NULL, Ptr::NULL, Ptr::NULL, Ptr::NULL)
                };
                k.launch(
                    g,
                    "q35_qk_rope_batch",
                    ((c.nh + c.nkv) as u32, m as u32, 1),
                    c.hd as u32,
                    0,
                    &[
                        A::P(s.bproj.p()), A::P(b_k), A::P(b_v), A::P(l.qn), A::P(l.kn),
                        A::I(c.nh as i32), A::I(c.nkv as i32), A::I(c.hd as i32), A::I(c.n_rot as i32),
                        A::F(c.rope_base), A::F(c.eps), A::I(pos0 as i32),
                        A::P(s.bgdn.p()), A::I(kv_q8_i), A::P(kc_p), A::P(vc_p),
                        A::P(kq_p), A::P(ks_p), A::P(vq_p), A::P(vs_p), A::I(0), A::L(0),
                    ],
                )?;
                if c.hd == 256 && m >= 16 {
                    let smem = ((64 + 32 + 32) * (256 + 8) * 2) as u32;
                    let scale_log2 = (1.0 / (c.hd as f32).sqrt()) * std::f32::consts::LOG2_E;
                    k.launch(
                        g,
                        "q35_flash256_h",
                        (grid(m, 64), c.nh as u32, 1),
                        128,
                        smem,
                        &[
                            A::P(s.bgdn.p()), A::I(kv_q8_i), A::P(kc_p), A::P(vc_p),
                            A::P(kq_p), A::P(ks_p), A::P(vq_p), A::P(vs_p),
                            A::I(m as i32), A::I(pos0 as i32), A::I(c.nh as i32), A::I(c.nkv as i32),
                            A::I((c.nh / c.nkv) as i32), A::F(scale_log2),
                            A::P(s.bproj.p()), A::P(s.bh.p()),
                        ],
                    )?;
                } else {
                    k.launch(
                        g,
                        "q35_attn_prefill_batch",
                        (c.nh as u32, m as u32, 1),
                        c.hd as u32,
                        0,
                        &[
                            A::P(s.bgdn.p()), A::I(kv_q8_i), A::P(kc_p), A::P(vc_p),
                            A::P(kq_p), A::P(ks_p), A::P(vq_p), A::P(vs_p),
                            A::I(pos0 as i32), A::I(c.nh as i32), A::I(c.nkv as i32), A::I(c.hd as i32),
                            A::I((c.nh / c.nkv) as i32), A::F(1.0 / (c.hd as f32).sqrt()),
                            A::P(s.bproj.p()), A::P(s.bh.p()),
                        ],
                    )?;
                }
                self.linear_h_tiled(g, k, l.wo.unwrap(), m, s.bh.p(), c.nh * c.hd, s.bx.p(), c.d, 0, 1.0, false)?;
                ia += 1;
            }

            // 3. Post-attention RMSNorm + Dense SwiGLU FFN via Tensor Cores, accumulated into s.bx [M, D]
            k.launch(
                g,
                "llm_norm_h",
                (m as u32, 1, 1),
                256,
                0,
                &[A::P(s.bx.p()), A::P(l.post_norm), A::I(c.d as i32), A::F(c.eps), A::P(s.bh.p())],
            )?;
            // Reuse s.bproj as FP16 gu [M, 2*FF]
            self.linear_h_tiled(g, k, l.ffn_gate, m, s.bh.p(), c.d, s.bproj.p(), 2 * c.ff, 0, 0.0, true)?;
            self.linear_h_tiled(g, k, l.ffn_up, m, s.bh.p(), c.d, s.bproj.p(), 2 * c.ff, c.ff, 0.0, true)?;
            k.launch(
                g,
                "llm_silu_h",
                (grid(m * c.ff, 256), 1, 1),
                256,
                0,
                &[A::P(s.bproj.p()), A::I(c.ff as i32), A::I(m as i32), A::P(s.bh.p())],
            )?;
            self.linear_h_tiled(g, k, l.ffn_down, m, s.bh.p(), c.ff, s.bx.p(), c.d, 0, 1.0, false)?;
        }

        // 4. Final RMSNorm + LM head
        if let Some(out_all) = all_logits {
            k.launch(
                g,
                "llm_norm_h",
                (m as u32, 1, 1),
                256,
                0,
                &[A::P(s.bx.p()), A::P(self.out_norm), A::I(c.d as i32), A::F(c.eps), A::P(s.bh.p())],
            )?;
            self.linear_h_tiled(g, k, self.output, m, s.bh.p(), c.d, out_all, self.output.n, 0, 0.0, false)?;
            if want_last_logits {
                g.copy(s.logits.p(), out_all.f32((m - 1) * self.output.n), self.output.n * 4)?;
            }
        } else if want_last_logits {
            // Keep `s.x` updated with the last token's pre-final-norm hidden state (for MTP / embeddings)
            g.copy(s.x.p(), s.bx.p().f32((m - 1) * c.d), c.d * 4)?;
            if self.output.ty >= 7 {
                k.launch(
                    g,
                    "llm_norm_h",
                    (1, 1, 1),
                    256,
                    0,
                    &[A::P(s.bx.p().f32((m - 1) * c.d)), A::P(self.out_norm), A::I(c.d as i32), A::F(c.eps), A::P(s.bh.p())],
                )?;
                self.gemv_h(g, k, &[self.output], s.bh.p(), s.logits.p(), false)?;
            } else {
                k.launch(
                    g,
                    "llm_norm_q8",
                    (1, 1, 1),
                    1024,
                    0,
                    &[
                        A::P(s.bx.p().f32((m - 1) * c.d)), A::P(self.out_norm), A::I(c.d as i32),
                        A::F(c.eps), A::P(s.xq.p()), A::P(s.xd.p()),
                    ],
                )?;
                self.gemv(g, k, &[self.output], s.xq.p(), s.xd.p(), s.logits.p(), false)?;
            }
        }
        g.set_l2_persist(Ptr::NULL, 0, 0.0);
        Ok(())
    }

    /// B-column q8 GEMV: the LQ4_64 kernel with precomputed block sums when it applies.
    fn gemv_tree(&self, g: &Gpu, k: &Kern, m: usize, ms: &[Mat], sp: &SpecBuf, y: Ptr, acc: bool) -> Result<()> {
        let kk = ms[0].k;
        if ms.len() > 2 || kk % 512 != 0 || ms.iter().any(|w| w.ty != 5) {
            return self.gemv_b(g, k, m, ms, sp.xq.p(), sp.xd.p(), y, acc);
        }
        let a = ms[0];
        let b = ms.get(1).copied().unwrap_or(Mat::new(Ptr(0), 5, 0, kk));
        let rows = a.n + b.n;
        let mut args = vec![
            A::P(a.p), A::I(a.n as i32), A::P(b.p), A::I(b.n as i32), A::P(sp.xq.p()), A::P(sp.xd.p()), A::P(sp.xs.p()),
            A::P(y), A::I(kk as i32), A::I(rows as i32), A::I(acc as i32),
        ];
        if m == 1 {
            return k.launch(g, "llmrq_gemv_xs1", (grid(rows, 4), 1, 1), 128, 0, &args);
        }
        args.push(A::I(m as i32));
        k.launch(g, "llmrq_gemm8_lq4", (grid(rows, 32), 1, 1), 128, 0, &args)
    }

    /// Chain verification: `toks[0]` is the last sampled token, the rest guesses in order.
    pub fn verify(&mut self, g: &Gpu, k: &Kern, toks: &[u32], pos0: usize) -> Result<Ptr> {
        let parents: Vec<usize> = (0..toks.len()).map(|i| i.saturating_sub(1)).collect();
        self.verify_tree(g, k, toks, &parents, pos0)
    }

    /// Check a tree of up to `MAX_VERIFY` tokens in one pass. Node 0 is the last sampled token, node
    /// `n` continues node `parents[n] < n`. Returns `[toks.len(), vocab]` fp32 logits. The recurrent
    /// states are untouched until `commit_path` says which path was accepted.
    pub fn verify_tree(&mut self, g: &Gpu, k: &Kern, toks: &[u32], parents: &[usize], pos0: usize) -> Result<Ptr> {
        let m = toks.len();
        if m == 0 || m > MAX_VERIFY || parents.len() != m {
            bail!("qwen35 verify expects 1..={MAX_VERIFY} tokens, got {m}");
        }
        if pos0 + m > self.cap {
            bail!("context full ({} positions)", self.cap);
        }
        let mut depth = vec![0usize; m];
        for n in 1..m {
            if parents[n] >= n {
                bail!("tree node {n} comes before its parent {}", parents[n]);
            }
            depth[n] = depth[parents[n]] + 1;
        }
        {
            let sp = self.spec.as_mut().ok_or_else(|| anyhow!("speculative verify unavailable"))?;
            sp.pos0 = pos0;
            sp.toks = toks.to_vec();
        }
        let par = || nibbles(parents);
        let sp = self.spec.as_ref().unwrap();
        let c = &self.cfg;
        let s = &self.s;
        self.embed_batch(g, toks)?;
        let conv_ch = 2 * c.nk * c.s + c.nv * c.s;
        let qkvz_stride = conv_ch + c.nv * c.s;
        let mu = m as u32;
        let norm = |w: Ptr, half: bool| -> Result<()> {
            if half {
                k.launch(g, "llm_norm_h", (mu, 1, 1), 256, 0, &[A::P(s.bx.p()), A::P(w), A::I(c.d as i32), A::F(c.eps), A::P(s.bh.p())])
            } else {
                k.launch(g, "llmrq_norm_q8_xs", (mu, 1, 1), 1024, 0, &[
                    A::P(s.bx.p()), A::P(w), A::I(c.d as i32), A::F(c.eps),
                    A::P(sp.xq.p()), A::P(sp.xd.p()), A::P(sp.xs.p()), A::P(Ptr::NULL), A::P(Ptr::NULL),
                ])
            }
        };
        let sums = |n: usize| k.launch(g, "llmrq_xs", (grid(n, 256), 1, 1), 256, 0, &[A::P(sp.xq.p()), A::P(sp.xd.p()), A::I(n as i32), A::P(sp.xs.p())]);
        let (mut ir, mut ia) = (0usize, 0usize);

        for l in &self.layers {
            let fp = l.ffn_gate.ty >= 7; // nvfp4: fp16 activations + tensor cores
            norm(l.attn_norm, fp)?;
            if l.recr {
                let qkvz: Vec<Mat> = l.qkvz.map_or_else(|| vec![l.qkv.unwrap(), l.z_gate.unwrap()], |w| vec![w]);
                let ba: Vec<Mat> = l.ba.map_or_else(|| vec![l.beta.unwrap(), l.alpha.unwrap()], |w| vec![w]);
                if fp {
                    let mut off = 0;
                    for w in &qkvz {
                        self.linear_h_tiled(g, k, *w, m, s.bh.p(), c.d, s.bproj.p(), qkvz_stride, off, 0.0, false)?;
                        off += w.n;
                    }
                    off = 0;
                    for w in &ba {
                        self.linear_h_tiled(g, k, *w, m, s.bh.p(), c.d, s.bba.p(), 2 * c.nv, off, 0.0, false)?;
                        off += w.n;
                    }
                } else {
                    self.gemv_tree(g, k, m, &qkvz, sp, s.bproj.p(), false)?;
                    self.gemv_tree(g, k, m, &ba, sp, s.bba.p(), false)?;
                }
                k.launch(g, "q35_gdn_conv_tree", (grid(conv_ch, 256), 1, 1), 256, 0, &[
                    A::P(s.bproj.p()), A::I(qkvz_stride as i32), A::P(self.conv_state[ir].p()), A::P(l.conv_w),
                    A::I(conv_ch as i32), par(), A::I(m as i32), A::P(s.bconv.p()), A::P(sp.raw[ir].p()),
                ])?;
                k.launch(g, "q35_gdn_tree", (c.nv as u32, 4, 1), 256, 0, &[
                    A::P(s.bconv.p()), A::P(s.bba.p()), A::P(l.dt), A::P(l.a), A::P(self.ssm_state[ir].p()), A::P(s.bgdn.p()),
                    A::P(sp.sv_k[ir].p()), A::P(sp.sv_d[ir].p()), A::P(sp.sv_dec[ir].p()), par(),
                    A::I(c.nk as i32), A::I(c.nv as i32), A::I(c.s as i32), A::I(m as i32), A::F(c.eps),
                ])?;
                let gn = [
                    A::P(s.bgdn.p()), A::P(s.bproj.p()), A::I(qkvz_stride as i32), A::I(conv_ch as i32),
                    A::P(l.ssm_norm), A::I(c.nv as i32), A::I(c.s as i32), A::F(c.eps),
                ];
                let wo = l.ssm_out.unwrap();
                if fp {
                    let mut a = gn.to_vec();
                    a.push(A::P(s.bh.p()));
                    k.launch(g, "q35_gated_norm_h_batch", (c.nv as u32, mu, 1), c.s as u32, 0, &a)?;
                    self.linear_h_tiled(g, k, wo, m, s.bh.p(), c.nv * c.s, s.bx.p(), c.d, 0, 1.0, false)?;
                } else {
                    let mut a = gn.to_vec();
                    a.extend([A::P(sp.xq.p()), A::P(sp.xd.p())]);
                    k.launch(g, "q35_gated_norm_q8_batch", (c.nv as u32, mu, 1), c.s as u32, 0, &a)?;
                    sums(m * c.nv * c.s)?;
                    self.gemv_tree(g, k, m, &[wo], sp, s.bx.p(), true)?;
                }
                ir += 1;
            } else {
                let (q_cols, kvw) = (c.nh * c.hd * 2, c.nkv * c.hd);
                let (b_k, b_v) = (s.bkv.p(), s.bkv.p().f32(MAX_VERIFY * kvw));
                for (w, y, ldy) in [(l.wq.unwrap(), s.bproj.p(), q_cols), (l.wk.unwrap(), b_k, kvw), (l.wv.unwrap(), b_v, kvw)] {
                    if fp {
                        self.linear_h_tiled(g, k, w, m, s.bh.p(), c.d, y, ldy, 0, 0.0, false)?;
                    } else {
                        self.gemv_tree(g, k, m, &[w], sp, y, false)?;
                    }
                }
                let (kc_p, vc_p, kq_p, ks_p, vq_p, vs_p) = if self.kv_mode > 0 {
                    (Ptr::NULL, Ptr::NULL, self.kc[ia].p(), self.ks[ia].p(), self.vc[ia].p(), self.vs[ia].p())
                } else {
                    (self.kc[ia].p(), self.vc[ia].p(), Ptr::NULL, Ptr::NULL, Ptr::NULL, Ptr::NULL)
                };
                k.launch(g, "q35_qk_rope_batch", ((c.nh + c.nkv) as u32, mu, 1), c.hd as u32, 0, &[
                    A::P(s.bproj.p()), A::P(b_k), A::P(b_v), A::P(l.qn), A::P(l.kn),
                    A::I(c.nh as i32), A::I(c.nkv as i32), A::I(c.hd as i32), A::I(c.n_rot as i32),
                    A::F(c.rope_base), A::F(c.eps), A::I(pos0 as i32), A::P(s.bgdn.p()), A::I(self.kv_mode),
                    A::P(kc_p), A::P(vc_p), A::P(kq_p), A::P(ks_p), A::P(vq_p), A::P(vs_p), A::I(1), nibbles(&depth),
                ])?;
                let (tpm, tpl, tpo, tnsp) = match self.fuse_tree_attn(g, k, s.bgdn.p(), pos0, par(), m, [kq_p, ks_p, vq_p, vs_p])? {
                    Some(t) => t,
                    None => {
                        k.launch(g, "q35_attn_tree_split", (c.nh as u32, TREE_SPLITS as u32, 1), 256, 0, &[
                            A::P(s.bgdn.p()), A::I(self.kv_mode), A::P(kc_p), A::P(vc_p), A::P(kq_p), A::P(ks_p), A::P(vq_p), A::P(vs_p),
                            A::I(pos0 as i32), par(), A::I(m as i32), A::I(c.nkv as i32), A::I(c.hd as i32), A::I((c.nh / c.nkv) as i32),
                            A::F(1.0 / (c.hd as f32).sqrt()), A::P(sp.part_m.p()), A::P(sp.part_l.p()), A::P(sp.part_o.p()),
                        ])?;
                        (sp.part_m.p(), sp.part_l.p(), sp.part_o.p(), TREE_SPLITS)
                    }
                };
                k.launch(g, "q35_attn_tree_merge", (c.nh as u32, mu, 1), c.hd as u32, 0, &[
                    A::P(tpm), A::P(tpl), A::P(tpo), A::I(tnsp as i32), A::I(c.hd as i32),
                    A::P(s.bproj.p()), A::P(sp.xq.p()), A::P(sp.xd.p()), A::P(if fp { s.bh.p() } else { Ptr::NULL }),
                ])?;
                let wo = l.wo.unwrap();
                if fp {
                    self.linear_h_tiled(g, k, wo, m, s.bh.p(), c.nh * c.hd, s.bx.p(), c.d, 0, 1.0, false)?;
                } else {
                    sums(m * c.nh * c.hd)?;
                    self.gemv_tree(g, k, m, &[wo], sp, s.bx.p(), true)?;
                }
                ia += 1;
            }

            norm(l.post_norm, fp)?;
            if fp {
                self.linear_h_tiled(g, k, l.ffn_gate, m, s.bh.p(), c.d, s.bproj.p(), 2 * c.ff, 0, 0.0, true)?;
                self.linear_h_tiled(g, k, l.ffn_up, m, s.bh.p(), c.d, s.bproj.p(), 2 * c.ff, c.ff, 0.0, true)?;
                k.launch(g, "llm_silu_h", (grid(m * c.ff, 256), 1, 1), 256, 0, &[A::P(s.bproj.p()), A::I(c.ff as i32), A::I(m as i32), A::P(s.bh.p())])?;
                self.linear_h_tiled(g, k, l.ffn_down, m, s.bh.p(), c.ff, s.bx.p(), c.d, 0, 1.0, false)?;
                continue;
            }
            self.gemv_tree(g, k, m, &[l.ffn_gate, l.ffn_up], sp, sp.gu.p(), false)?;
            if l.ffn_down.ty == 6 {
                k.launch(g, "llmrq_silu_rms_b", (mu, 1, 1), 1024, 0, &[
                    A::P(sp.gu.p()), A::I(c.ff as i32), A::P(sp.h.p()), A::P(sp.rms.p()), A::P(s.d_cnt.p()),
                ])?;
                k.launch(g, "llmrq_compact_b", (grid(c.ff, 256), 1, 1), 256, 0, &[
                    A::P(sp.h.p()), A::I(c.ff as i32), A::I(m as i32), A::P(sp.rms.p()), A::F(self.thresh_mul),
                    A::P(s.act_idx.p()), A::P(sp.act_val.p()), A::P(s.d_cnt.p()),
                ])?;
                let head = [A::P(l.ffn_down.p), A::P(s.act_idx.p()), A::P(sp.act_val.p()), A::P(s.d_cnt.p()), A::I(c.d as i32)];
                let grid = ((c.d / 512) as u32, 48, 1);
                if m == 1 {
                    k.launch(g, "llmrq_down_sparse_lq4_64", grid, 128, 0, &[&head[..], &[A::P(s.bx.p())]].concat())?;
                } else {
                    k.launch(g, "llmrq_down_sparse_mma", grid, 128, 0, &[&head[..], &[A::I(m as i32), A::P(s.bx.p())]].concat())?;
                }
            } else {
                k.launch(g, "llm_silu_q8", (grid(c.ff, 256), mu, 1), 256, 0, &[A::P(sp.gu.p()), A::I(c.ff as i32), A::P(sp.xq.p()), A::P(sp.xd.p())])?;
                self.gemv_b(g, k, m, &[l.ffn_down], sp.xq.p(), sp.xd.p(), s.bx.p(), true)?;
            }
        }

        let fp = self.output.ty >= 7;
        norm(self.out_norm, fp)?;
        if fp {
            self.linear_h_tiled(g, k, self.output, m, s.bh.p(), c.d, sp.logits.p(), self.output.n, 0, 0.0, false)?;
        } else {
            self.gemv_tree(g, k, m, &[self.output], sp, sp.logits.p(), false)?;
        }
        self.seq.truncate(pos0);
        Ok(sp.logits.p())
    }

    /// Commit `accepted` tokens of a chain checked by `verify`.
    pub fn commit_verify(&mut self, g: &Gpu, k: &Kern, accepted: usize, _verified: usize) -> Result<()> {
        self.commit_path(g, k, &(0..accepted).collect::<Vec<_>>())
    }

    /// Advance the states along `path` (node indices from the root down) of the last `verify_tree`.
    /// Nothing else changes: rejected nodes never reached the states.
    pub fn commit_path(&mut self, g: &Gpu, k: &Kern, path: &[usize]) -> Result<()> {
        let sp = self.spec.as_ref().ok_or_else(|| anyhow!("speculative verify unavailable"))?;
        let c = &self.cfg;
        let Some(&end) = path.last() else { return Ok(()) };
        // pre-final-norm hidden state of the last accepted token (MTP chaining)
        g.copy(self.s.x.p(), self.s.bx.p().f32(end * c.d), c.d * 4)?;
        if let Some(ref mtp) = self.mtp {
            mtp.kv_len.set((mtp.pending_kv_len.get() + path.len()).min(self.cap.saturating_sub(1)));
        }
        let conv_ch = 2 * c.nk * c.s + c.nv * c.s;
        let r = path.len() as i32;
        for ir in 0..self.ssm_state.len() {
            k.launch(g, "q35_gdn_commit", (c.nv as u32, 2, 1), 256, 0, &[
                A::P(self.ssm_state[ir].p()), A::P(sp.sv_k[ir].p()), A::P(sp.sv_d[ir].p()), A::P(sp.sv_dec[ir].p()),
                nibbles(path), A::I(r), A::I(c.nk as i32), A::I(c.nv as i32), A::I(c.s as i32),
            ])?;
            k.launch(g, "q35_gdn_conv_commit", (grid(conv_ch, 256), 1, 1), 256, 0, &[
                A::P(self.conv_state[ir].p()), A::P(sp.raw[ir].p()), A::I(conv_ch as i32), nibbles(path), A::I(r),
            ])?;
        }
        // K/V of accepted nodes move from their tree slot to their position
        let w = c.nkv * c.hd;
        let (data, scale) = match self.kv_mode {
            2 => (w / 2, w / 32 * 2),
            1 => (w, w / 32 * 2),
            _ => (w * 2, 0),
        };
        for (d, &n) in path.iter().enumerate().filter(|(d, n)| d != *n) {
            let mv = |b: &Buf, bytes: usize| g.copy(Ptr(b.p().0 + ((sp.pos0 + d) * bytes) as u64), Ptr(b.p().0 + ((sp.pos0 + n) * bytes) as u64), bytes);
            for ia in 0..self.kc.len() {
                mv(&self.kc[ia], data)?;
                mv(&self.vc[ia], data)?;
                if scale > 0 {
                    mv(&self.ks[ia], scale)?;
                    mv(&self.vs[ia], scale)?;
                }
            }
        }
        self.seq.truncate(sp.pos0);
        let t: Vec<u32> = path.iter().map(|&n| sp.toks[n]).collect();
        self.seq.extend(t);
        Ok(())
    }

    pub fn step(&mut self, g: &Gpu, k: &Kern, tok: u32, pos: usize, dump: Option<&mut Vec<Vec<f32>>>) -> Result<()> {
        if pos >= self.cap {
            bail!("context full ({} positions)", self.cap);
        }
        self.embed_and_pos(g, tok, pos)?;

        // capture single-token decode into a cuda graph when all layers are in vram
        if self.host_layers == 0 && dump.is_none() && std::env::var_os("LLMRS_NO_GRAPH").is_none() {
            if self.graph.is_none() {
                let mut graph = std::ptr::null_mut();
                ck(unsafe { cuStreamBeginCapture_v2(g.stream, 1) }, "cuStreamBeginCapture(q35)")?;
                let r = self.run_step_kernels(g, k, None);
                let e = unsafe { cuStreamEndCapture(g.stream, &mut graph) };
                r?;
                ck(e, "cuStreamEndCapture(q35)")?;
                let mut exec = std::ptr::null_mut();
                let e = unsafe { cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
                unsafe { cuGraphDestroy(graph) };
                ck(e, "cuGraphInstantiate(q35)")?;
                self.graph = Some(GraphExec(exec));
            }
            return ck(unsafe { cuGraphLaunch(self.graph.as_ref().unwrap().0, g.stream) }, "cuGraphLaunch(q35)");
        }
        self.run_step_kernels(g, k, dump)
    }

    fn run_step_kernels(&self, g: &Gpu, k: &Kern, mut dump: Option<&mut Vec<Vec<f32>>>) -> Result<()> {
        let c = &self.cfg;
        let s = &self.s;
        let conv_ch = 2 * c.nk * c.s + c.nv * c.s;
        let (mut ir, mut ia) = (0usize, 0usize);
        let kv_q8_i = self.kv_mode;
        let mut layers: &[Layer] = &self.layers;
        if let Some(m) = self.mega.as_ref().filter(|m| m.on && dump.is_none()) {
            self.mega_run(g, k, m)?;
            layers = &[];
        } else if let Some(f) = self.fuse.as_ref().filter(|f| f.on && dump.is_none()) {
            self.fuse_run(g, k, f)?;
            layers = &[];
        }

        for l in layers {
            let nvfp4 = l.ffn_gate.ty >= 7;
            // 1. Pre-attention RMSNorm
            if nvfp4 {
                k.launch(
                    g,
                    "llm_norm_h",
                    (1, 1, 1),
                    256,
                    0,
                    &[A::P(s.x.p()), A::P(l.attn_norm), A::I(c.d as i32), A::F(c.eps), A::P(s.bh.p())],
                )?;
            } else {
                k.launch(
                    g,
                    "llmrq_norm_q8_xs",
                    (1, 1, 1),
                    1024,
                    0,
                    &[
                        A::P(s.x.p()), A::P(l.attn_norm), A::I(c.d as i32), A::F(c.eps),
                        A::P(s.xq.p()), A::P(s.xd.p()), A::P(s.xs.p()), A::P(Ptr::NULL), A::P(Ptr::NULL),
                    ],
                )?;
            }

            // 2. Token mixer (Gated DeltaNet or Gated Full Attention), accumulated directly into s.x
            if l.recr {
                if nvfp4 {
                    if let Some(qkvz) = l.qkvz {
                        self.gemv_h(g, k, &[qkvz], s.bh.p(), s.proj.p(), false)?;
                    } else {
                        self.gemv_h(g, k, &[l.qkv.unwrap(), l.z_gate.unwrap()], s.bh.p(), s.proj.p(), false)?;
                    }
                    if let Some(ba) = l.ba {
                        self.gemv_h(g, k, &[ba], s.bh.p(), s.ba.p(), false)?;
                    } else {
                        self.gemv_h(g, k, &[l.beta.unwrap(), l.alpha.unwrap()], s.bh.p(), s.ba.p(), false)?;
                    }
                } else {
                    if let Some(qkvz) = l.qkvz {
                        self.gemv_xs(g, k, &[qkvz], s.xq.p(), s.xd.p(), s.xs.p(), s.proj.p(), false)?;
                    } else {
                        self.gemv_xs(g, k, &[l.qkv.unwrap(), l.z_gate.unwrap()], s.xq.p(), s.xd.p(), s.xs.p(), s.proj.p(), false)?;
                    }
                    if let Some(ba) = l.ba {
                        self.gemv_xs(g, k, &[ba], s.xq.p(), s.xd.p(), s.xs.p(), s.ba.p(), false)?;
                    } else {
                        self.gemv_xs(g, k, &[l.beta.unwrap(), l.alpha.unwrap()], s.xq.p(), s.xd.p(), s.xs.p(), s.ba.p(), false)?;
                    }
                }
                k.launch(
                    g,
                    "q4_gdn_conv",
                    (grid(conv_ch, 256), 1, 1),
                    256,
                    0,
                    &[A::P(s.proj.p()), A::P(self.conv_state[ir].p()), A::P(l.conv_w), A::I(conv_ch as i32), A::P(s.conv.p())],
                )?;
                k.launch(
                    g,
                    "q4_gdn_step",
                    (c.nv as u32, 1, 1),
                    c.s as u32,
                    0,
                    &[
                        A::P(s.conv.p()), A::P(s.ba.p()), A::P(l.dt), A::P(l.a), A::P(self.ssm_state[ir].p()), A::P(s.gdn.p()),
                        A::I(c.nk as i32), A::I(c.nv as i32), A::I(c.s as i32), A::F(c.eps),
                    ],
                )?;
                if nvfp4 {
                    k.launch(
                        g,
                        "q35_gated_norm_h_batch",
                        (c.nv as u32, 1, 1),
                        c.s as u32,
                        0,
                        &[
                            A::P(s.gdn.p()), A::P(s.proj.p()), A::I((conv_ch + c.nv * c.s) as i32), A::I(conv_ch as i32),
                            A::P(l.ssm_norm), A::I(c.nv as i32), A::I(c.s as i32), A::F(c.eps), A::P(s.bh.p()),
                        ],
                    )?;
                    self.gemv_h(g, k, &[l.ssm_out.unwrap()], s.bh.p(), s.x.p(), true)?;
                } else {
                    k.launch(
                        g,
                        "q35_gated_norm",
                        (c.nv as u32, 1, 1),
                        c.s as u32,
                        0,
                        &[
                            A::P(s.gdn.p()), A::P(s.proj.p().f32(conv_ch)), A::P(l.ssm_norm),
                            A::I(c.s as i32), A::F(c.eps), A::P(s.xq.p()), A::P(s.xd.p()),
                        ],
                    )?;
                    self.gemv(g, k, &[l.ssm_out.unwrap()], s.xq.p(), s.xd.p(), s.x.p(), true)?;
                }
                ir += 1;
            } else {
                if nvfp4 {
                    self.gemv_h(g, k, &[l.wq.unwrap()], s.bh.p(), s.proj.p(), false)?;
                    self.gemv_h(g, k, &[l.wk.unwrap(), l.wv.unwrap()], s.bh.p(), s.kv.p(), false)?;
                } else {
                    self.gemv_xs(g, k, &[l.wq.unwrap()], s.xq.p(), s.xd.p(), s.xs.p(), s.proj.p(), false)?;
                    self.gemv_xs(g, k, &[l.wk.unwrap(), l.wv.unwrap()], s.xq.p(), s.xd.p(), s.xs.p(), s.kv.p(), false)?;
                }
                let kvw = c.nkv * c.hd;
                let (kc_p, vc_p, kq_p, ks_p, vq_p, vs_p) = if self.kv_mode > 0 {
                    (Ptr::NULL, Ptr::NULL, self.kc[ia].p(), self.ks[ia].p(), self.vc[ia].p(), self.vs[ia].p())
                } else {
                    (self.kc[ia].p(), self.vc[ia].p(), Ptr::NULL, Ptr::NULL, Ptr::NULL, Ptr::NULL)
                };
                k.launch(
                    g,
                    "q35_qk_rope_d",
                    ((c.nh + c.nkv) as u32, 1, 1),
                    c.hd as u32,
                    0,
                    &[
                        A::P(s.proj.p()), A::P(s.kv.p()), A::P(s.kv.p().f32(kvw)), A::P(l.qn), A::P(l.kn),
                        A::I(c.nh as i32), A::I(c.nkv as i32), A::I(c.hd as i32), A::I(c.n_rot as i32),
                        A::F(c.rope_base), A::F(c.eps), A::P(s.d_pos.p()),
                        A::P(s.qrot.p()), A::I(kv_q8_i), A::P(kc_p), A::P(vc_p),
                        A::P(kq_p), A::P(ks_p), A::P(vq_p), A::P(vs_p),
                    ],
                )?;
                k.launch(
                    g,
                    "q35_attn_dec_split_d",
                    (c.nh as u32, ATTN_SPLITS as u32, 1),
                    c.hd as u32,
                    0,
                    &[
                        A::P(s.qrot.p()), A::I(kv_q8_i), A::P(kc_p), A::P(vc_p),
                        A::P(kq_p), A::P(ks_p), A::P(vq_p), A::P(vs_p),
                        A::P(s.d_pos.p()), A::I(c.nkv as i32), A::I(c.hd as i32),
                        A::I((c.nh / c.nkv) as i32), A::F(1.0 / (c.hd as f32).sqrt()),
                        A::P(s.part_m.p()), A::P(s.part_l.p()), A::P(s.part_o.p()),
                    ],
                )?;
                k.launch(
                    g,
                    "q35_attn_merge_d",
                    (c.nh as u32, 1, 1),
                    c.hd as u32,
                    0,
                    &[
                        A::P(s.part_m.p()), A::P(s.part_l.p()), A::P(s.part_o.p()),
                        A::I(ATTN_SPLITS as i32), A::I(c.hd as i32),
                        A::P(s.proj.p()), A::P(s.xq.p()), A::P(s.xd.p()),
                    ],
                )?;
                if nvfp4 {
                    k.launch(
                        g,
                        "llm_q8_to_h",
                        (grid(c.nh * c.hd, 256), 1, 1),
                        256,
                        0,
                        &[A::P(s.xq.p()), A::P(s.xd.p()), A::I((c.nh * c.hd) as i32), A::P(s.bh.p())],
                    )?;
                    self.gemv_h(g, k, &[l.wo.unwrap()], s.bh.p(), s.x.p(), true)?;
                } else {
                    self.gemv(g, k, &[l.wo.unwrap()], s.xq.p(), s.xd.p(), s.x.p(), true)?;
                }
                ia += 1;
            }

            // 3. Post-attention RMSNorm + Dense SwiGLU FFN, accumulated directly into s.x
            if nvfp4 {
                k.launch(
                    g,
                    "llm_norm_h",
                    (1, 1, 1),
                    256,
                    0,
                    &[A::P(s.x.p()), A::P(l.post_norm), A::I(c.d as i32), A::F(c.eps), A::P(s.bh.p())],
                )?;
                self.gemv_h(g, k, &[l.ffn_gate, l.ffn_up], s.bh.p(), s.gu.p(), false)?;
                k.launch(
                    g,
                    "llm_silu_f2h",
                    (grid(c.ff, 256), 1, 1),
                    256,
                    0,
                    &[A::P(s.gu.p()), A::I(c.ff as i32), A::I(1), A::P(s.bh.p())],
                )?;
                self.gemv_h(g, k, &[l.ffn_down], s.bh.p(), s.x.p(), true)?;
            } else {
                k.launch(
                    g,
                    "llmrq_norm_q8_xs",
                    (1, 1, 1),
                    1024,
                    0,
                    &[
                        A::P(s.x.p()), A::P(l.post_norm), A::I(c.d as i32), A::F(c.eps),
                        A::P(s.xq.p()), A::P(s.xd.p()), A::P(s.xs.p()), A::P(Ptr::NULL), A::P(Ptr::NULL),
                    ],
                )?;
                self.gemv_xs(g, k, &[l.ffn_gate, l.ffn_up], s.xq.p(), s.xd.p(), s.xs.p(), s.gu.p(), false)?;
                if l.ffn_down.ty == 6 {
                    // llmrquant v1: transposed neuron-major LQ4_64T with online dynamic SwiGLU neuron skipping
                    k.launch(
                        g,
                        "llmrq_silu_rms",
                        (1, 1, 1),
                        1024,
                        0,
                        &[A::P(s.gu.p()), A::I(c.ff as i32), A::P(s.h_buf.p()), A::P(s.d_rms.p()), A::P(s.d_cnt.p())],
                    )?;
                    k.launch(
                        g,
                        "llmrq_compact",
                        (grid(c.ff, 256), 1, 1),
                        256,
                        0,
                        &[
                            A::P(s.h_buf.p()), A::I(c.ff as i32), A::P(s.d_rms.p()), A::F(self.thresh_mul),
                            A::P(s.act_idx.p()), A::P(s.act_val.p()), A::P(s.d_cnt.p()),
                        ],
                    )?;
                    k.launch(
                        g,
                        "llmrq_down_sparse_lq4_64",
                        ((c.d / 512) as u32, 48, 1),
                        128,
                        0,
                        &[
                            A::P(l.ffn_down.p), A::P(s.act_idx.p()), A::P(s.act_val.p()), A::P(s.d_cnt.p()),
                            A::I(c.d as i32), A::P(s.x.p()),
                        ],
                    )?;
                } else {
                    k.launch(
                        g,
                        "llm_silu_q8",
                        (grid(c.ff, 256), 1, 1),
                        256,
                        0,
                        &[A::P(s.gu.p()), A::I(c.ff as i32), A::P(s.fq.p()), A::P(s.fd.p())],
                    )?;
                    self.gemv(g, k, &[l.ffn_down], s.fq.p(), s.fd.p(), s.x.p(), true)?;
                }
            }

            if let Some(dv) = dump.as_deref_mut() {
                dv.push(g.download::<f32>(s.x.p(), c.d)?);
            }
        }

        // 4. Final RMSNorm + LM head
        if self.output.ty >= 7 {
            k.launch(
                g,
                "llm_norm_h",
                (1, 1, 1),
                256,
                0,
                &[A::P(s.x.p()), A::P(self.out_norm), A::I(c.d as i32), A::F(c.eps), A::P(s.bh.p())],
            )?;
            self.gemv_h(g, k, &[self.output], s.bh.p(), s.logits.p(), false)
        } else {
            k.launch(
                g,
                "llm_norm_q8",
                (1, 1, 1),
                1024,
                0,
                &[A::P(s.x.p()), A::P(self.out_norm), A::I(c.d as i32), A::F(c.eps), A::P(s.xq.p()), A::P(s.xd.p())],
            )?;
            self.gemv(g, k, &[self.output], s.xq.p(), s.xd.p(), s.logits.p(), false)
        }
    }

    pub fn forward(&mut self, g: &Gpu, k: &Kern, toks: &[u32], pos0: usize, all: Option<Ptr>) -> Result<()> {
        if pos0 + toks.len() > self.cap {
            bail!("context full ({} positions)", self.cap);
        }
        if pos0 > self.seq.len() {
            bail!("position {pos0} skips tokens (only {} are in the states)", self.seq.len());
        }
        let mut seq = std::mem::take(&mut self.seq);
        let start = if pos0 < seq.len() || pos0 == 0 {
            self.reset(g)?;
            0
        } else {
            seq.len()
        };
        seq.truncate(pos0);
        seq.extend_from_slice(toks);
        let r = (|| {
            let dump_dir = std::env::var_os("LLMRS_Q35_DUMP").map(PathBuf::from);
            let no_batch = std::env::var_os("LLMRS_NO_BATCH").is_some();
            let mut p = start;
            while p < seq.len() {
                let rem = seq.len() - p;
                if !no_batch && dump_dir.is_none() && rem >= 4 {
                    // Align boundary at pos0 when `all` logits are requested
                    let max_m = if all.is_some() && p < pos0 { pos0 - p } else { rem };
                    let m = max_m.min(self.prefill_chunk);
                    let out_all = all.and_then(|a| {
                        if p >= pos0 {
                            Some(a.f32((p - pos0) * self.output.n))
                        } else {
                            None
                        }
                    });
                    let want_last = p + m == seq.len();
                    self.step_batch(g, k, &seq[p..p + m], p, want_last, out_all)?;
                    p += m;
                } else {
                    let mut dv: Vec<Vec<f32>> = vec![];
                    self.step(g, k, seq[p], p, dump_dir.as_ref().map(|_| &mut dv))?;
                    if let Some(dir) = &dump_dir {
                        let _ = std::fs::create_dir_all(dir);
                        let bytes: Vec<u8> = dv.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
                        std::fs::write(dir.join(format!("res_{p}.bin")), bytes)?;
                        let lg = g.download::<f32>(self.s.logits.p(), self.output.n)?;
                        std::fs::write(dir.join(format!("logits_{p}.bin")), lg.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
                    }
                    if let Some(a) = all {
                        if p >= pos0 {
                            g.copy(a.f32((p - pos0) * self.output.n), self.s.logits.p(), self.output.n * 4)?;
                        }
                    }
                    // When looping >1 sequential steps without draining logits, ensure pinned stage copy finished
                    if p + 1 < seq.len() {
                        g.sync()?;
                    }
                    p += 1;
                }
            }
            Ok(())
        })();
        if r.is_err() {
            seq.clear();
        }
        self.seq = seq;
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::quant::{dequantize_row, quantize_tensor};

    #[test]
    fn gpu_lq4_64_gemv_and_sparse_down_parity() {
        let g = Gpu::new().expect("Gpu::new");
        let k = Kern::new(&g).expect("Kern::new");
        let d = 1024usize; // 2 super-blocks of 512
        let ff = 1024usize; // 2 super-blocks of 512

        let mut s = 0x55aa_1234_9876_fedcu64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
        };
        let mut rng_g = || (next() + next() + next()) * 0.2;

        // 1. Test dot_lq4_64 (ty = 5) in llm_gemv1
        let w_f32: Vec<f32> = (0..d * ff).map(|_| rng_g()).collect();
        let x_f32: Vec<f32> = (0..ff).map(|_| rng_g()).collect();
        let w_q = quantize_tensor(&w_f32, d, ff, GType::LQ4_64);
        let d_w = g.upload(&w_q).unwrap();

        // Dequantize on CPU to get exact quantized-weight reference
        let rb_w = ff / 512 * 272;
        let mut w_deq = vec![0.0f32; d * ff];
        for r in 0..d {
            dequantize_row(&w_q[r * rb_w..(r + 1) * rb_w], &mut w_deq[r * ff..(r + 1) * ff], GType::LQ4_64);
        }

        // Quantize x to q8 (per 32) just like llm_norm_q8
        let mut xq = vec![0i8; ff];
        let mut xd = vec![0.0f32; ff / 32];
        for blk in 0..ff / 32 {
            let mut amax = 0.0f32;
            for i in 0..32 {
                amax = amax.max(x_f32[blk * 32 + i].abs());
            }
            let sc = amax / 127.0;
            let isc = if sc > 0.0 { 1.0 / sc } else { 0.0 };
            xd[blk] = sc;
            for i in 0..32 {
                xq[blk * 32 + i] = (x_f32[blk * 32 + i] * isc).round_ties_even().clamp(-127.0, 127.0) as i8;
            }
        }
        let d_xq = g.upload(&xq).unwrap();
        let d_xd = g.upload(&xd).unwrap();
        let d_y = g.zeros(d * 4).unwrap();

        k.launch(
            &g,
            "llm_gemv1",
            (grid(d, 4), 1, 1),
            128,
            0,
            &[
                A::P(d_w.p()), A::I(5), A::I(d as i32),
                A::P(Ptr(0)), A::I(3), A::I(0),
                A::P(Ptr(0)), A::I(3), A::I(0),
                A::P(d_xq.p()), A::P(d_xd.p()), A::P(d_y.p()),
                A::I(ff as i32), A::I(d as i32), A::I(0),
            ],
        )
        .unwrap();
        let y_gpu = g.download::<f32>(d_y.p(), d).unwrap();

        let mut e2 = 0.0f64;
        let mut r2 = 0.0f64;
        for r in 0..d {
            let mut acc = 0.0f64;
            for c in 0..ff {
                let x_rec = (xq[c] as f32 * xd[c / 32]) as f64;
                acc += w_deq[r * ff + c] as f64 * x_rec;
            }
            e2 += (y_gpu[r] as f64 - acc).powi(2);
            r2 += acc * acc;
        }
        let gemv_rel = (e2 / r2).sqrt();
        eprintln!("[llmrq test] dot_lq4_64 GEMV rel_err vs deq*q8 ref = {gemv_rel:.6e}");
        assert!(gemv_rel < 1e-4, "dot_lq4_64 mismatch: rel_err={gemv_rel}");

        // 2. Test llmrq_silu_rms + llmrq_compact + llmrq_down_sparse_lq4_64 (ty = 6, transposed [FF, D])
        let wt_f32: Vec<f32> = (0..ff * d).map(|_| rng_g()).collect();
        let wt_q = quantize_tensor(&wt_f32, ff, d, GType::LQ4_64T);
        let d_wt = g.upload(&wt_q).unwrap();
        let rb_t = d / 512 * 272;
        let mut wt_deq = vec![0.0f32; ff * d];
        for j in 0..ff {
            dequantize_row(&wt_q[j * rb_t..(j + 1) * rb_t], &mut wt_deq[j * d..(j + 1) * d], GType::LQ4_64T);
        }

        let gu: Vec<f32> = (0..2 * ff).map(|_| rng_g() * 2.5).collect();
        let d_gu = g.upload(&gu).unwrap();
        let d_h = g.alloc(ff * 4).unwrap();
        let d_idx = g.alloc(ff * 4).unwrap();
        let d_val = g.alloc(ff * 4).unwrap();
        let d_rms = g.zeros(4).unwrap();
        let d_cnt = g.zeros(4).unwrap();
        let d_out = g.zeros(d * 4).unwrap();

        // Exact dense mode (thresh_mul = 0.0)
        k.launch(&g, "llmrq_silu_rms", (1, 1, 1), 1024, 0, &[A::P(d_gu.p()), A::I(ff as i32), A::P(d_h.p()), A::P(d_rms.p()), A::P(d_cnt.p())]).unwrap();
        k.launch(&g, "llmrq_compact", (grid(ff, 256), 1, 1), 256, 0, &[A::P(d_h.p()), A::I(ff as i32), A::P(d_rms.p()), A::F(0.0), A::P(d_idx.p()), A::P(d_val.p()), A::P(d_cnt.p())]).unwrap();
        k.launch(&g, "llmrq_down_sparse_lq4_64", ((d / 512) as u32, 32, 1), 128, 0, &[A::P(d_wt.p()), A::P(d_idx.p()), A::P(d_val.p()), A::P(d_cnt.p()), A::I(d as i32), A::P(d_out.p())]).unwrap();
        let out_exact = g.download::<f32>(d_out.p(), d).unwrap();
        let cnt_exact = g.download::<i32>(d_cnt.p(), 1).unwrap()[0];

        let mut h_cpu = vec![0.0f32; ff];
        for j in 0..ff {
            let g0 = gu[j];
            h_cpu[j] = (g0 / (1.0 + (-g0).exp())) * gu[ff + j];
        }
        let mut ref_out = vec![0.0f64; d];
        for j in 0..ff {
            let hj = h_cpu[j] as f64;
            for i in 0..d {
                ref_out[i] += hj * wt_deq[j * d + i] as f64;
            }
        }
        let mut se2 = 0.0f64;
        let mut sr2 = 0.0f64;
        for i in 0..d {
            se2 += (out_exact[i] as f64 - ref_out[i]).powi(2);
            sr2 += ref_out[i] * ref_out[i];
        }
        let sparse0_rel = (se2 / sr2).sqrt();
        eprintln!("[llmrq test] sparse_down(thr=0.0): active={cnt_exact}/{ff}, rel_err={sparse0_rel:.6e}");
        assert!(sparse0_rel < 1e-4, "llmrq_down_sparse_lq4_64 exact mismatch: rel_err={sparse0_rel}");

        // Sparse mode (p = 0.45 -> thresh_mul = 0.72 * 0.45^1.45 = 0.226)
        g.memset(d_out.p(), d * 4).unwrap();
        let thr = 0.72 * 0.45f32.powf(1.45);
        k.launch(&g, "llmrq_silu_rms", (1, 1, 1), 1024, 0, &[A::P(d_gu.p()), A::I(ff as i32), A::P(d_h.p()), A::P(d_rms.p()), A::P(d_cnt.p())]).unwrap();
        k.launch(&g, "llmrq_compact", (grid(ff, 256), 1, 1), 256, 0, &[A::P(d_h.p()), A::I(ff as i32), A::P(d_rms.p()), A::F(thr), A::P(d_idx.p()), A::P(d_val.p()), A::P(d_cnt.p())]).unwrap();
        k.launch(&g, "llmrq_down_sparse_lq4_64", ((d / 512) as u32, 32, 1), 128, 0, &[A::P(d_wt.p()), A::P(d_idx.p()), A::P(d_val.p()), A::P(d_cnt.p()), A::I(d as i32), A::P(d_out.p())]).unwrap();
        let out_sp = g.download::<f32>(d_out.p(), d).unwrap();
        let cnt_sp = g.download::<i32>(d_cnt.p(), 1).unwrap()[0];
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for i in 0..d {
            dot += out_sp[i] as f64 * ref_out[i];
            na += (out_sp[i] as f64).powi(2);
            nb += ref_out[i] * ref_out[i];
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        eprintln!("[llmrq test] sparse_down(p=0.45): active={cnt_sp}/{ff} ({:.1}% skipped), cos={cos:.6}", 100.0 * (1.0 - cnt_sp as f64 / ff as f64));
        assert!(cnt_sp < ff as i32 && cnt_sp > 0, "expected partial sparsity, got {cnt_sp}/{ff}");
        assert!(cos > 0.99, "sparse_down cosine too low: {cos}");
    }

    #[test]
    fn gpu_q35_batch_prefill_kernels_parity() {
        let g = Gpu::new().expect("Gpu::new");
        let k = Kern::new(&g).expect("Kern::new");
        let m = 8usize;
        let nk = 2usize;
        let nv = 4usize;
        let s_dim = 128usize;
        let conv_ch = (2 * nk + nv) * s_dim; // 1024
        let proj_stride = conv_ch + nv * s_dim; // 1536
        let nh = 4usize;
        let nkv = 2usize;
        let hd = 256usize;
        let n_rot = 64usize;
        let eps = 1e-6f32;
        let base = 1e7f32;

        let mut st = 0xfeed_beef_cafe_1337u64;
        let mut next = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            ((st >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
        };
        let mut rg = || (next() + next() + next()) * 0.25;

        // 1. Verify gemm_h_nn on dequantized LQ4_64T matches CPU FP32 ref
        let d = 512usize;
        let ff = 512usize;
        let wt_f32: Vec<f32> = (0..ff * d).map(|_| rg()).collect();
        let wt_q = quantize_tensor(&wt_f32, ff, d, GType::LQ4_64T);
        let d_wt = g.upload(&wt_q).unwrap();
        let d_slab = g.alloc(ff * d * 2).unwrap();
        k.launch(&g, "llm_deq_h", (grid(ff * (d / 8), 256), 1, 1), 256, 0, &[A::P(d_wt.p()), A::I(6), A::I(d as i32), A::I(ff as i32), A::P(d_slab.p())]).unwrap();

        let x_f32: Vec<f32> = (0..m * ff).map(|_| rg()).collect();
        let x_h: Vec<f16> = x_f32.iter().map(|&v| f16::from_f32(v)).collect();
        let d_xh = g.upload(&x_h).unwrap();
        let d_y = g.zeros(m * d * 4).unwrap();
        k.gemm_h_nn(m, d, ff, d_xh.p(), ff, d_slab.p(), d_y.p(), d, 0.0, false).unwrap();
        let y_gpu = g.download::<f32>(d_y.p(), m * d).unwrap();

        let mut wt_deq = vec![0.0f32; ff * d];
        let rb = d / 512 * 272;
        for r in 0..ff {
            dequantize_row(&wt_q[r * rb..(r + 1) * rb], &mut wt_deq[r * d..(r + 1) * d], GType::LQ4_64T);
        }
        let mut e2 = 0.0f64;
        let mut r2 = 0.0f64;
        for i in 0..m {
            for col in 0..d {
                let mut acc = 0.0f64;
                for kk in 0..ff {
                    acc += x_h[i * ff + kk].to_f32() as f64 * wt_deq[kk * d + col] as f64;
                }
                e2 += (y_gpu[i * d + col] as f64 - acc).powi(2);
                r2 += acc * acc;
            }
        }
        let gemm_err = (e2 / r2).sqrt();
        eprintln!("[batch test] gemm_h_nn(LQ4_64T) rel_err = {gemm_err:.6e}");
        assert!(gemm_err < 1e-3, "gemm_h_nn mismatch: {gemm_err}");

        // 2. Verify q35_gdn_conv_batch + q35_gdn_step_batch match sequential single-token q4_gdn_conv + q4_gdn_step
        let proj: Vec<f32> = (0..m * proj_stride).map(|_| rg()).collect();
        let conv_w: Vec<f32> = (0..conv_ch * 4).map(|_| rg()).collect();
        let ba: Vec<f32> = (0..m * 2 * nv).map(|_| rg()).collect();
        let dt: Vec<f32> = (0..nv).map(|_| rg()).collect();
        let ssm_a: Vec<f32> = (0..nv).map(|_| -0.5 - rg().abs()).collect();

        let d_proj = g.upload(&proj).unwrap();
        let d_cw = g.upload(&conv_w).unwrap();
        let d_ba = g.upload(&ba).unwrap();
        let d_dt = g.upload(&dt).unwrap();
        let d_a = g.upload(&ssm_a).unwrap();

        let cs_seq = g.zeros(3 * conv_ch * 4).unwrap();
        let ss_seq = g.zeros(nv * s_dim * s_dim * 4).unwrap();
        let conv_seq = g.alloc(conv_ch * 4).unwrap();
        let gdn_seq = g.alloc(m * nv * s_dim * 4).unwrap();
        for t in 0..m {
            k.launch(&g, "q4_gdn_conv", (grid(conv_ch, 256), 1, 1), 256, 0, &[A::P(d_proj.p().f32(t * proj_stride)), A::P(cs_seq.p()), A::P(d_cw.p()), A::I(conv_ch as i32), A::P(conv_seq.p())]).unwrap();
            k.launch(&g, "q4_gdn_step", (nv as u32, 1, 1), s_dim as u32, 0, &[A::P(conv_seq.p()), A::P(d_ba.p().f32(t * 2 * nv)), A::P(d_dt.p()), A::P(d_a.p()), A::P(ss_seq.p()), A::P(gdn_seq.p().f32(t * nv * s_dim)), A::I(nk as i32), A::I(nv as i32), A::I(s_dim as i32), A::F(eps)]).unwrap();
        }
        let gdn_seq_h = g.download::<f32>(gdn_seq.p(), m * nv * s_dim).unwrap();
        let ss_seq_h = g.download::<f32>(ss_seq.p(), nv * s_dim * s_dim).unwrap();

        let cs_bat = g.zeros(3 * conv_ch * 4).unwrap();
        let ss_bat = g.zeros(nv * s_dim * s_dim * 4).unwrap();
        let conv_bat = g.alloc(m * conv_ch * 4).unwrap();
        let gdn_bat = g.alloc(m * nv * s_dim * 4).unwrap();
        k.launch(&g, "q35_gdn_conv_batch", (grid(conv_ch, 256), 1, 1), 256, 0, &[A::P(d_proj.p()), A::I(proj_stride as i32), A::P(cs_bat.p()), A::P(d_cw.p()), A::I(conv_ch as i32), A::I(m as i32), A::P(conv_bat.p()), A::P(Ptr::NULL)]).unwrap();
        k.launch(&g, "q35_gdn_step_batch", (nv as u32, 4, 1), 256, 0, &[A::P(conv_bat.p()), A::P(d_ba.p()), A::P(d_dt.p()), A::P(d_a.p()), A::P(ss_bat.p()), A::P(gdn_bat.p()), A::I(nk as i32), A::I(nv as i32), A::I(s_dim as i32), A::I(m as i32), A::F(eps)]).unwrap();
        let gdn_bat_h = g.download::<f32>(gdn_bat.p(), m * nv * s_dim).unwrap();
        let ss_bat_h = g.download::<f32>(ss_bat.p(), nv * s_dim * s_dim).unwrap();

        let gdn_max_diff = gdn_seq_h.iter().zip(&gdn_bat_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let ss_max_diff = ss_seq_h.iter().zip(&ss_bat_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("[batch test] GDN batch vs seq: out_max_diff={gdn_max_diff:.3e}, state_max_diff={ss_max_diff:.3e}");
        assert!(gdn_max_diff < 1e-5 && ss_max_diff < 1e-5, "GDN batch mismatch: {gdn_max_diff}, {ss_max_diff}");

        // 3. Verify q35_qk_rope_batch + q35_attn_prefill_batch (Q8 KV) match sequential q35_qk_rope_d + q35_attn_dec_d
        let cap = 32usize;
        let qf: Vec<f32> = (0..m * nh * 2 * hd).map(|_| rg()).collect();
        let kv_k: Vec<f32> = (0..m * nkv * hd).map(|_| rg()).collect();
        let kv_v: Vec<f32> = (0..m * nkv * hd).map(|_| rg()).collect();
        let qw: Vec<f32> = (0..hd).map(|_| 1.0 + rg() * 0.1).collect();
        let kw: Vec<f32> = (0..hd).map(|_| 1.0 + rg() * 0.1).collect();
        let d_qf = g.upload(&qf).unwrap();
        let d_kk = g.upload(&kv_k).unwrap();
        let d_vv = g.upload(&kv_v).unwrap();
        let d_qw = g.upload(&qw).unwrap();
        let d_kw = g.upload(&kw).unwrap();

        let elems = cap * nkv * hd;
        let (kq1, ks1, vq1, vs1) = (g.zeros(elems).unwrap(), g.zeros(elems / 32 * 2).unwrap(), g.zeros(elems).unwrap(), g.zeros(elems / 32 * 2).unwrap());
        let d_q1 = g.alloc(nh * hd * 4).unwrap();
        let d_sc = g.alloc(nh * cap * 4).unwrap();
        let d_xq = g.alloc(nh * hd).unwrap();
        let d_xd = g.alloc(nh * hd / 32 * 4).unwrap();
        let d_pos = g.zeros(4).unwrap();
        let mut seq_last = vec![0.0f32; nh * hd];
        for t in 0..m {
            g.upload_to(d_pos.p(), &[t as i32]).unwrap();
            k.launch(&g, "q35_qk_rope_d", ((nh + nkv) as u32, 1, 1), hd as u32, 0, &[
                A::P(d_qf.p().f32(t * nh * 2 * hd)), A::P(d_kk.p().f32(t * nkv * hd)), A::P(d_vv.p().f32(t * nkv * hd)),
                A::P(d_qw.p()), A::P(d_kw.p()), A::I(nh as i32), A::I(nkv as i32), A::I(hd as i32), A::I(n_rot as i32),
                A::F(base), A::F(eps), A::P(d_pos.p()), A::P(d_q1.p()), A::I(1),
                A::P(Ptr::NULL), A::P(Ptr::NULL), A::P(kq1.p()), A::P(ks1.p()), A::P(vq1.p()), A::P(vs1.p()),
            ]).unwrap();
            k.launch(&g, "q35_attn_dec_d", (nh as u32, 1, 1), hd as u32, 0, &[
                A::P(d_q1.p()), A::I(1), A::P(Ptr::NULL), A::P(Ptr::NULL), A::P(kq1.p()), A::P(ks1.p()), A::P(vq1.p()), A::P(vs1.p()),
                A::P(d_pos.p()), A::I(cap as i32), A::I(nkv as i32), A::I(hd as i32), A::I((nh / nkv) as i32),
                A::F(1.0 / (hd as f32).sqrt()), A::P(d_sc.p()), A::P(d_qf.p().f32(t * nh * 2 * hd)), A::P(d_xq.p()), A::P(d_xd.p()),
            ]).unwrap();
            if t == m - 1 {
                let xq_h = g.download::<i8>(d_xq.p(), nh * hd).unwrap();
                let xd_h = g.download::<f32>(d_xd.p(), nh * hd / 32).unwrap();
                for i in 0..nh * hd {
                    seq_last[i] = xq_h[i] as f32 * xd_h[i / 32];
                }
            }
        }

        let (kq2, ks2, vq2, vs2) = (g.zeros(elems).unwrap(), g.zeros(elems / 32 * 2).unwrap(), g.zeros(elems).unwrap(), g.zeros(elems / 32 * 2).unwrap());
        let d_qb = g.alloc(m * nh * hd * 4).unwrap();
        let d_ob = g.alloc(m * nh * hd * 2).unwrap();
        k.launch(&g, "q35_qk_rope_batch", ((nh + nkv) as u32, m as u32, 1), hd as u32, 0, &[
            A::P(d_qf.p()), A::P(d_kk.p()), A::P(d_vv.p()), A::P(d_qw.p()), A::P(d_kw.p()),
            A::I(nh as i32), A::I(nkv as i32), A::I(hd as i32), A::I(n_rot as i32),
            A::F(base), A::F(eps), A::I(0), A::P(d_qb.p()), A::I(1),
            A::P(Ptr::NULL), A::P(Ptr::NULL), A::P(kq2.p()), A::P(ks2.p()), A::P(vq2.p()), A::P(vs2.p()), A::I(0), A::L(0),
        ]).unwrap();
        k.launch(&g, "q35_attn_prefill_batch", (nh as u32, m as u32, 1), hd as u32, 0, &[
            A::P(d_qb.p()), A::I(1), A::P(Ptr::NULL), A::P(Ptr::NULL), A::P(kq2.p()), A::P(ks2.p()), A::P(vq2.p()), A::P(vs2.p()),
            A::I(0), A::I(nh as i32), A::I(nkv as i32), A::I(hd as i32), A::I((nh / nkv) as i32),
            A::F(1.0 / (hd as f32).sqrt()), A::P(d_qf.p()), A::P(d_ob.p()),
        ]).unwrap();
        let ob_h = g.download::<f16>(d_ob.p(), m * nh * hd).unwrap();
        let bat_last: Vec<f32> = ob_h[(m - 1) * nh * hd..].iter().map(|v| v.to_f32()).collect();
        let mut ae2 = 0.0f64;
        let mut ar2 = 0.0f64;
        for (a, b) in seq_last.iter().zip(&bat_last) {
            ae2 += (*a as f64 - *b as f64).powi(2);
            ar2 += (*b as f64).powi(2);
        }
        let attn_rel = (ae2 / ar2).sqrt();
        eprintln!("[batch test] Full-Attn Q8 batch vs seq rel_err = {attn_rel:.6e}");
        assert!(attn_rel < 0.01, "Full-Attn batch mismatch: {attn_rel}");

        // 4. Verify FlashDecoding Split-K (q35_attn_dec_split_d + q35_attn_merge_d) matches q35_attn_prefill_batch
        let d_pm = g.alloc(nh * ATTN_SPLITS * 4).unwrap();
        let d_pl = g.alloc(nh * ATTN_SPLITS * 4).unwrap();
        let d_po = g.alloc(nh * ATTN_SPLITS * hd * 4).unwrap();
        g.upload_to(d_pos.p(), &[(m - 1) as i32]).unwrap();
        k.launch(&g, "q35_attn_dec_split_d", (nh as u32, ATTN_SPLITS as u32, 1), hd as u32, 0, &[
            A::P(d_q1.p()), A::I(1), A::P(Ptr::NULL), A::P(Ptr::NULL), A::P(kq1.p()), A::P(ks1.p()), A::P(vq1.p()), A::P(vs1.p()),
            A::P(d_pos.p()), A::I(nkv as i32), A::I(hd as i32), A::I((nh / nkv) as i32),
            A::F(1.0 / (hd as f32).sqrt()), A::P(d_pm.p()), A::P(d_pl.p()), A::P(d_po.p()),
        ]).unwrap();
        k.launch(&g, "q35_attn_merge_d", (nh as u32, 1, 1), hd as u32, 0, &[
            A::P(d_pm.p()), A::P(d_pl.p()), A::P(d_po.p()), A::I(ATTN_SPLITS as i32), A::I(hd as i32),
            A::P(d_qf.p().f32((m - 1) * nh * 2 * hd)), A::P(d_xq.p()), A::P(d_xd.p()),
        ]).unwrap();
        let xq_s = g.download::<i8>(d_xq.p(), nh * hd).unwrap();
        let xd_s = g.download::<f32>(d_xd.p(), nh * hd / 32).unwrap();
        let mut se2 = 0.0f64;
        for i in 0..nh * hd {
            let v = xq_s[i] as f32 * xd_s[i / 32];
            se2 += (v as f64 - seq_last[i] as f64).powi(2);
        }
        let sp_rel = (se2 / ar2).sqrt();
        eprintln!("[batch test] FlashDecoding Split-K vs seq rel_err = {sp_rel:.6e}");
        assert!(sp_rel < 1e-4, "Split-K attention mismatch: {sp_rel}");

        // 5. Verify Q4 KV cache (kv_mode = 2) write + prefill + split-K decode parity
        let (kq4, ks4, vq4, vs4) = (
            g.zeros(elems / 2).unwrap(),
            g.zeros(elems / 32 * 2).unwrap(),
            g.zeros(elems / 2).unwrap(),
            g.zeros(elems / 32 * 2).unwrap(),
        );
        k.launch(&g, "q35_qk_rope_batch", ((nh + nkv) as u32, m as u32, 1), hd as u32, 0, &[
            A::P(d_qf.p()), A::P(d_kk.p()), A::P(d_vv.p()), A::P(d_qw.p()), A::P(d_kw.p()),
            A::I(nh as i32), A::I(nkv as i32), A::I(hd as i32), A::I(n_rot as i32),
            A::F(base), A::F(eps), A::I(0), A::P(d_qb.p()), A::I(2),
            A::P(Ptr::NULL), A::P(Ptr::NULL), A::P(kq4.p()), A::P(ks4.p()), A::P(vq4.p()), A::P(vs4.p()), A::I(0), A::L(0),
        ]).unwrap();
        k.launch(&g, "q35_attn_prefill_batch", (nh as u32, m as u32, 1), hd as u32, 0, &[
            A::P(d_qb.p()), A::I(2), A::P(Ptr::NULL), A::P(Ptr::NULL), A::P(kq4.p()), A::P(ks4.p()), A::P(vq4.p()), A::P(vs4.p()),
            A::I(0), A::I(nh as i32), A::I(nkv as i32), A::I(hd as i32), A::I((nh / nkv) as i32),
            A::F(1.0 / (hd as f32).sqrt()), A::P(d_qf.p()), A::P(d_ob.p()),
        ]).unwrap();
        let ob_q4 = g.download::<f16>(d_ob.p(), m * nh * hd).unwrap();
        let q4_last: Vec<f32> = ob_q4[(m - 1) * nh * hd..].iter().map(|v| v.to_f32()).collect();
        let mut q4e2 = 0.0f64;
        for (a, b) in q4_last.iter().zip(&bat_last) {
            q4e2 += (*a as f64 - *b as f64).powi(2);
        }
        let q4_rel = (q4e2 / ar2).sqrt();
        eprintln!("[batch test] Q4 KV prefill vs Q8 KV rel_err = {q4_rel:.6e}");
        assert!(q4_rel < 0.15, "Q4 KV prefill error too high: {q4_rel}");

        // Verify split-K decode with Q4 KV matches Q4 prefill
        let d_q_last = g.upload(&g.download::<f32>(d_qb.p().f32((m - 1) * nh * hd), nh * hd).unwrap()).unwrap();
        k.launch(&g, "q35_attn_dec_split_d", (nh as u32, ATTN_SPLITS as u32, 1), hd as u32, 0, &[
            A::P(d_q_last.p()), A::I(2), A::P(Ptr::NULL), A::P(Ptr::NULL), A::P(kq4.p()), A::P(ks4.p()), A::P(vq4.p()), A::P(vs4.p()),
            A::P(d_pos.p()), A::I(nkv as i32), A::I(hd as i32), A::I((nh / nkv) as i32),
            A::F(1.0 / (hd as f32).sqrt()), A::P(d_pm.p()), A::P(d_pl.p()), A::P(d_po.p()),
        ]).unwrap();
        k.launch(&g, "q35_attn_merge_d", (nh as u32, 1, 1), hd as u32, 0, &[
            A::P(d_pm.p()), A::P(d_pl.p()), A::P(d_po.p()), A::I(ATTN_SPLITS as i32), A::I(hd as i32),
            A::P(d_qf.p().f32((m - 1) * nh * 2 * hd)), A::P(d_xq.p()), A::P(d_xd.p()),
        ]).unwrap();
        let xq4 = g.download::<i8>(d_xq.p(), nh * hd).unwrap();
        let xd4 = g.download::<f32>(d_xd.p(), nh * hd / 32).unwrap();
        let mut q4de2 = 0.0f64;
        for i in 0..nh * hd {
            let v = xq4[i] as f32 * xd4[i / 32];
            q4de2 += (v as f64 - q4_last[i] as f64).powi(2);
        }
        let q4_dec_rel = (q4de2 / ar2).sqrt();
        eprintln!("[batch test] Q4 KV split-K decode vs Q4 prefill rel_err = {q4_dec_rel:.6e}");
        assert!(q4_dec_rel < 0.01, "Q4 KV split-K mismatch: {q4_dec_rel}");

        // 6. Verify Tensor-Core FlashAttention-2 (q35_flash256_h) matches scalar q35_attn_prefill_batch
        let d_of = g.alloc(m * nh * hd * 2).unwrap();
        let smem = ((64 + 32 + 32) * (256 + 8) * 2) as u32;
        let scale_log2 = (1.0 / (hd as f32).sqrt()) * std::f32::consts::LOG2_E;
        k.launch(&g, "q35_flash256_h", (grid(m, 64), nh as u32, 1), 128, smem, &[
            A::P(d_qb.p()), A::I(1), A::P(Ptr::NULL), A::P(Ptr::NULL),
            A::P(kq2.p()), A::P(ks2.p()), A::P(vq2.p()), A::P(vs2.p()),
            A::I(m as i32), A::I(0), A::I(nh as i32), A::I(nkv as i32),
            A::I((nh / nkv) as i32), A::F(scale_log2),
            A::P(d_qf.p()), A::P(d_of.p()),
        ]).unwrap();
        let of_h = g.download::<f16>(d_of.p(), m * nh * hd).unwrap();
        let mut fe2 = 0.0f64;
        let mut fr2 = 0.0f64;
        for (a, b) in of_h.iter().zip(&ob_h) {
            fe2 += (a.to_f32() as f64 - b.to_f32() as f64).powi(2);
            fr2 += (b.to_f32() as f64).powi(2);
        }
        let flash_rel = (fe2 / fr2.max(1e-12)).sqrt();
        eprintln!("[batch test] FlashAttn-2 (hd=256, Q8 KV) vs scalar rel_err = {flash_rel:.6e}");
        assert!(flash_rel < 2e-3, "q35_flash256_h Q8 KV mismatch: {flash_rel}");

        // Also test q35_flash256_h with Q4 KV
        k.launch(&g, "q35_flash256_h", (grid(m, 64), nh as u32, 1), 128, smem, &[
            A::P(d_qb.p()), A::I(2), A::P(Ptr::NULL), A::P(Ptr::NULL),
            A::P(kq4.p()), A::P(ks4.p()), A::P(vq4.p()), A::P(vs4.p()),
            A::I(m as i32), A::I(0), A::I(nh as i32), A::I(nkv as i32),
            A::I((nh / nkv) as i32), A::F(scale_log2),
            A::P(d_qf.p()), A::P(d_of.p()),
        ]).unwrap();
        let of_q4 = g.download::<f16>(d_of.p(), m * nh * hd).unwrap();
        let mut fq4e2 = 0.0f64;
        for (a, b) in of_q4.iter().zip(&ob_q4) {
            fq4e2 += (a.to_f32() as f64 - b.to_f32() as f64).powi(2);
        }
        let flash_q4_rel = (fq4e2 / fr2.max(1e-12)).sqrt();
        eprintln!("[batch test] FlashAttn-2 (hd=256, Q4 KV) vs scalar rel_err = {flash_q4_rel:.6e}");
        assert!(flash_q4_rel < 2e-3, "q35_flash256_h Q4 KV mismatch: {flash_q4_rel}");
    }

    #[test]
    fn gpu_fused_lq4_gemv_and_gate_up_parity() {
        let g = Gpu::new().unwrap();
        let k = Kern::new(&g).unwrap();
        let (kk, ff) = (1024usize, 128usize);
        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut next_f = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((rng >> 33) as f32) / (u32::MAX as f32) - 0.5) * 0.4
        };
        let x: Vec<f32> = (0..kk).map(|_| next_f()).collect();
        let nw: Vec<f32> = (0..kk).map(|_| 1.0 + 0.1 * next_f()).collect();
        let wg_f: Vec<f32> = (0..ff * kk).map(|_| next_f()).collect();
        let wu_f: Vec<f32> = (0..ff * kk).map(|_| next_f()).collect();

        let mut wg_q = vec![0u8; ff * (kk / 512) * 272];
        let mut wu_q = vec![0u8; ff * (kk / 512) * 272];
        for r in 0..ff {
            crate::llm::quant::quantize_row_lq4_64(&wg_f[r * kk..(r + 1) * kk], &mut wg_q[r * (kk / 512) * 272..(r + 1) * (kk / 512) * 272]);
            crate::llm::quant::quantize_row_lq4_64(&wu_f[r * kk..(r + 1) * kk], &mut wu_q[r * (kk / 512) * 272..(r + 1) * (kk / 512) * 272]);
        }

        let d_x = g.upload(&x).unwrap();
        let d_nw = g.upload(&nw).unwrap();
        let d_wg = g.upload(&wg_q).unwrap();
        let d_wu = g.upload(&wu_q).unwrap();
        let d_xq = g.alloc(kk).unwrap();
        let d_xd = g.alloc((kk / 32) * 4).unwrap();
        let d_xs = g.alloc((kk / 32) * 4).unwrap();
        let d_gu_ref = g.alloc(2 * ff * 4).unwrap();
        let d_gu_fast = g.alloc(2 * ff * 4).unwrap();
        let d_h_ref = g.alloc(ff * 4).unwrap();
        let d_h_fast = g.alloc(ff * 4).unwrap();
        let d_rms = g.zeros(4).unwrap();
        let d_ss = g.zeros(4).unwrap();
        let d_cnt = g.zeros(4).unwrap();

        k.launch(&g, "llmrq_norm_q8_xs", (1, 1, 1), 1024, 0, &[
            A::P(d_x.p()), A::P(d_nw.p()), A::I(kk as i32), A::F(1e-6),
            A::P(d_xq.p()), A::P(d_xd.p()), A::P(d_xs.p()), A::P(d_ss.p()), A::P(d_cnt.p()),
        ]).unwrap();

        // Reference llm_gemv1
        k.launch(&g, "llm_gemv1", (grid(2 * ff, 4), 1, 1), 128, 0, &[
            A::P(d_wg.p()), A::I(5), A::I(ff as i32),
            A::P(d_wu.p()), A::I(5), A::I(ff as i32),
            A::P(Ptr::NULL), A::I(3), A::I(0),
            A::P(d_xq.p()), A::P(d_xd.p()), A::P(d_gu_ref.p()),
            A::I(kk as i32), A::I((2 * ff) as i32), A::I(0),
        ]).unwrap();
        // Fast llmrq_gemv1_lq4_64
        k.launch(&g, "llmrq_gemv1_lq4_64", (grid(2 * ff, 4), 1, 1), 128, 0, &[
            A::P(d_wg.p()), A::I(ff as i32), A::P(d_wu.p()), A::I(ff as i32),
            A::P(d_xq.p()), A::P(d_xd.p()), A::P(d_xs.p()), A::P(d_gu_fast.p()),
            A::I(kk as i32), A::I(0),
        ]).unwrap();

        let ref_gu = g.download::<f32>(d_gu_ref.p(), 2 * ff).unwrap();
        let fast_gu = g.download::<f32>(d_gu_fast.p(), 2 * ff).unwrap();
        let max_gemv_err = ref_gu.iter().zip(&fast_gu).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("[lq4 fast test] llmrq_gemv1_lq4_64 max_abs_err = {max_gemv_err:.6e}");
        assert!(max_gemv_err < 1e-4, "llmrq_gemv1_lq4_64 mismatch: {max_gemv_err}");

        // Reference silu_rms vs fused llmrq_gate_up_silu_lq4_64
        k.launch(&g, "llmrq_silu_rms", (1, 1, 1), 1024, 0, &[
            A::P(d_gu_ref.p()), A::I(ff as i32), A::P(d_h_ref.p()), A::P(d_rms.p()), A::P(d_cnt.p()),
        ]).unwrap();
        k.launch(&g, "llmrq_gate_up_silu_lq4_64", (grid(ff, 4), 1, 1), 128, 0, &[
            A::P(d_wg.p()), A::P(d_wu.p()), A::P(d_xq.p()), A::P(d_xd.p()), A::P(d_xs.p()),
            A::I(kk as i32), A::I(ff as i32), A::P(d_h_fast.p()), A::P(d_ss.p()),
        ]).unwrap();
        let h_ref = g.download::<f32>(d_h_ref.p(), ff).unwrap();
        let h_fast = g.download::<f32>(d_h_fast.p(), ff).unwrap();
        let mut he2 = 0.0f64;
        let mut hr2 = 0.0f64;
        for (a, b) in h_ref.iter().zip(&h_fast) {
            he2 += (*a as f64 - *b as f64).powi(2);
            hr2 += (*a as f64).powi(2);
        }
        let h_rel = (he2 / hr2.max(1e-12)).sqrt();
        let rms_ref = g.download::<f32>(d_rms.p(), 1).unwrap()[0];
        let ss_fast = g.download::<f32>(d_ss.p(), 1).unwrap()[0];
        let rms_fast = (ss_fast / ff as f32).sqrt();
        let rms_rel = ((rms_ref - rms_fast).abs() / rms_ref.abs().max(1e-6)) as f64;
        eprintln!("[lq4 fast test] fused gate_up_silu h_rel = {h_rel:.6e}, rms_rel = {rms_rel:.6e}");
        assert!(h_rel < 1e-4, "fused gate_up_silu h mismatch: {h_rel}");
        assert!(rms_rel < 1e-4, "fused gate_up_silu rms mismatch: {rms_ref} vs {rms_fast}");
    }

    #[test]
    fn gpu_nvfp4_and_f8_e4m3_kernels_parity() {
        use crate::llm::quant_gpu::GpuQuant;
        let mut gq = GpuQuant::new().expect("GpuQuant::new");
        let g = Gpu::new().expect("Gpu::new");
        let k = Kern::new(&g).expect("Kern::new");

        let rows = 256usize;
        let cols = 1024usize;
        let mut st = 0x51a7_cafe_1234_9999u64;
        let mut next = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            ((st >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
        };
        let w: Vec<f32> = (0..rows * cols).map(|_| (next() + next()) * 0.5).collect();
        let x: Vec<f32> = (0..cols).map(|_| (next() + next()) * 0.5).collect();
        let x_h: Vec<f16> = x.iter().map(|&v| f16::from_f32(v)).collect();
        let d_xh = g.upload(&x_h).unwrap();

        // 1. NVFP4_PLANES: nvfp4_gemv1 + nvfp4_deq_h + gemm_h
        let amax = w.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let gs = amax / (6.0 * 448.0);
        let (codes, scales) = gq.quantize_nvfp4_chunk(&w, rows, cols, gs).unwrap();
        let mut packed = Vec::with_capacity(codes.len() + scales.len());
        packed.extend_from_slice(&codes);
        packed.extend_from_slice(&scales);
        let d_w = g.upload(&packed).unwrap();

        let d_y = g.zeros(rows * 4).unwrap();
        k.launch(
            &g,
            "nvfp4_gemv1",
            (grid(rows, 4), 1, 1),
            128,
            0,
            &[
                A::P(d_w.p()), A::F(gs), A::I(rows as i32),
                A::P(Ptr::NULL), A::F(1.0), A::I(0),
                A::P(Ptr::NULL), A::F(1.0), A::I(0),
                A::P(d_xh.p()), A::P(d_y.p()), A::I(cols as i32), A::I(0),
            ],
        )
        .unwrap();
        let y_gemv = g.download::<f32>(d_y.p(), rows).unwrap();

        let d_slab = g.alloc(rows * cols * 2).unwrap();
        k.launch(
            &g,
            "nvfp4_deq_h",
            (grid(rows * (cols / 16), 128), 1, 1),
            128,
            0,
            &[A::P(d_w.p()), A::I(rows as i32), A::I(cols as i32), A::I(0), A::I(rows as i32), A::F(gs), A::P(d_slab.p())],
        )
        .unwrap();
        let d_y2 = g.zeros(rows * 4).unwrap();
        k.gemm_h(1, rows, cols, d_xh.p(), cols, d_slab.p(), d_y2.p(), rows, 0.0, false).unwrap();
        let y_deq = g.download::<f32>(d_y2.p(), rows).unwrap();

        let mut e_gemv = 0.0f64;
        let mut e_vs_orig = 0.0f64;
        let mut r2 = 0.0f64;
        for r in 0..rows {
            let mut acc = 0.0f64;
            for c in 0..cols {
                acc += w[r * cols + c] as f64 * x_h[c].to_f32() as f64;
            }
            e_gemv += (y_gemv[r] as f64 - y_deq[r] as f64).powi(2);
            e_vs_orig += (y_gemv[r] as f64 - acc).powi(2);
            r2 += acc * acc;
        }
        let gemv_vs_deq = (e_gemv / r2).sqrt();
        let gemv_vs_f32 = (e_vs_orig / r2).sqrt();
        eprintln!("[nvfp4 test] gemv1 vs deq+gemm rel_err={gemv_vs_deq:.6e}, vs orig f32 rel_err={gemv_vs_f32:.6e}");
        assert!(gemv_vs_deq < 1e-3, "nvfp4_gemv1 vs nvfp4_deq_h mismatch: {gemv_vs_deq}");
        assert!(gemv_vs_f32 < 0.12, "nvfp4 vs f32 error too high: {gemv_vs_f32}");

        // 2. F8_E4M3: f8_e4m3_gemv1 + f8_e4m3_deq_h + gemm_h
        let row_scales: Vec<f32> = (0..rows)
            .map(|r| w[r * cols..(r + 1) * cols].iter().fold(0.0f32, |a, &v| a.max(v.abs())) / 448.0)
            .collect();
        let f8_bytes = gq.quantize_f8_e4m3_chunk(&w, rows, cols, &row_scales).unwrap();
        let d_f8 = g.upload(&f8_bytes).unwrap();
        let d_rs = g.upload(&row_scales).unwrap();
        let d_yf8 = g.zeros(rows * 4).unwrap();
        k.launch(
            &g,
            "f8_e4m3_gemv1",
            (grid(rows, 4), 1, 1),
            128,
            0,
            &[A::P(d_f8.p()), A::P(d_rs.p()), A::P(d_xh.p()), A::P(d_yf8.p()), A::I(cols as i32), A::I(rows as i32), A::I(0)],
        )
        .unwrap();
        let yf8_gemv = g.download::<f32>(d_yf8.p(), rows).unwrap();

        k.launch(
            &g,
            "f8_e4m3_deq_h",
            (grid(rows * (cols / 8), 256), 1, 1),
            256,
            0,
            &[A::P(d_f8.p()), A::P(d_rs.p()), A::I(cols as i32), A::I(0), A::I(rows as i32), A::P(d_slab.p())],
        )
        .unwrap();
        let d_yf8_2 = g.zeros(rows * 4).unwrap();
        k.gemm_h(1, rows, cols, d_xh.p(), cols, d_slab.p(), d_yf8_2.p(), rows, 0.0, false).unwrap();
        let yf8_deq = g.download::<f32>(d_yf8_2.p(), rows).unwrap();

        let mut f8_diff = 0.0f64;
        let mut f8_orig = 0.0f64;
        for r in 0..rows {
            let mut acc = 0.0f64;
            for c in 0..cols {
                acc += w[r * cols + c] as f64 * x_h[c].to_f32() as f64;
            }
            f8_diff += (yf8_gemv[r] as f64 - yf8_deq[r] as f64).powi(2);
            f8_orig += (yf8_gemv[r] as f64 - acc).powi(2);
        }
        let f8_vs_deq = (f8_diff / r2).sqrt();
        let f8_vs_f32 = (f8_orig / r2).sqrt();
        eprintln!("[f8 test] gemv1 vs deq+gemm rel_err={f8_vs_deq:.6e}, vs orig f32 rel_err={f8_vs_f32:.6e}");
        assert!(f8_vs_deq < 1e-3, "f8_e4m3_gemv1 vs f8_e4m3_deq_h mismatch: {f8_vs_deq}");
        assert!(f8_vs_f32 < 0.03, "f8_e4m3 vs f32 error too high: {f8_vs_f32}");
    }

    #[test]
    fn gpu_mtp_head_fc_and_chained_step_parity() {
        // Verify the MTP head's concatenated pre-FC RMSNorm + [D, 2*D] FC projection matches CPU FP32 reference.
        let g = Gpu::new().expect("Gpu::new");
        let k = Kern::new(&g).expect("Kern::new");
        let d = 512usize;
        let eps = 1e-6f32;
        let mut st = 0x7777_beef_1234_abcd_u64;
        let mut next = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            ((st >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
        };

        let emb: Vec<f32> = (0..d).map(|_| next()).collect();
        let hid: Vec<f32> = (0..d).map(|_| next()).collect();
        let w_emb: Vec<f32> = (0..d).map(|_| 1.0 + 0.1 * next()).collect();
        let w_hid: Vec<f32> = (0..d).map(|_| 1.0 + 0.1 * next()).collect();
        let fc_f32: Vec<f32> = (0..d * 2 * d).map(|_| next() * 0.2).collect();
        let fc_q = quantize_tensor(&fc_f32, d, 2 * d, GType::LQ4_64);

        let d_emb = g.upload(&emb).unwrap();
        let d_hid = g.upload(&hid).unwrap();
        let d_we = g.upload(&w_emb).unwrap();
        let d_wh = g.upload(&w_hid).unwrap();
        let d_fc = g.upload(&fc_q).unwrap();
        let d_xq = g.alloc(2 * d).unwrap();
        let d_xd = g.alloc((2 * d / 32) * 4).unwrap();
        let d_out = g.zeros(d * 4).unwrap();

        k.launch(&g, "llm_norm_q8", (1, 1, 1), 1024, 0, &[A::P(d_emb.p()), A::P(d_we.p()), A::I(d as i32), A::F(eps), A::P(d_xq.p()), A::P(d_xd.p())]).unwrap();
        k.launch(
            &g,
            "llm_norm_q8",
            (1, 1, 1),
            1024,
            0,
            &[
                A::P(d_hid.p()), A::P(d_wh.p()), A::I(d as i32), A::F(eps),
                A::P(Ptr(d_xq.p().0 + d as u64)),
                A::P(Ptr(d_xd.p().0 + ((d / 32) * 4) as u64)),
            ],
        )
        .unwrap();
        k.launch(
            &g,
            "llm_gemv1",
            (grid(d, 4), 1, 1),
            128,
            0,
            &[
                A::P(d_fc.p()), A::I(5), A::I(d as i32),
                A::P(Ptr::NULL), A::I(5), A::I(0),
                A::P(Ptr::NULL), A::I(5), A::I(0),
                A::P(d_xq.p()), A::P(d_xd.p()), A::P(d_out.p()),
                A::I((2 * d) as i32), A::I(d as i32), A::I(0),
            ],
        )
        .unwrap();
        let gpu_out = g.download::<f32>(d_out.p(), d).unwrap();

        // CPU reference against dequantized LQ4_64 weights
        let rms_norm = |x: &[f32], w: &[f32]| -> Vec<f32> {
            let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
            let inv = 1.0 / (ss + eps).sqrt();
            x.iter().zip(w).map(|(&a, &b)| a * inv * b).collect()
        };
        let mut cat = rms_norm(&emb, &w_emb);
        cat.extend_from_slice(&rms_norm(&hid, &w_hid));
        let rb = (2 * d / 512) * 272;
        let mut w_row = vec![0.0f32; 2 * d];
        let mut cpu_out = vec![0.0f32; d];
        for r in 0..d {
            dequantize_row(&fc_q[r * rb..(r + 1) * rb], &mut w_row, GType::LQ4_64);
            let mut acc = 0.0f64;
            for c in 0..2 * d {
                acc += w_row[c] as f64 * cat[c] as f64;
            }
            cpu_out[r] = acc as f32;
        }
        let mut e2 = 0.0f64;
        let mut r2 = 0.0f64;
        for (a, b) in gpu_out.iter().zip(&cpu_out) {
            e2 += (*a as f64 - *b as f64).powi(2);
            r2 += (*b as f64).powi(2);
        }
        let rel = (e2 / r2).sqrt();
        eprintln!("[mtp test] pre-fc concat norm + fc[D, 2D] rel_err = {rel:.6e}");
        assert!(rel < 1e-2, "MTP FC projection mismatch: {rel}");
    }
}
