//! Qwen4 (`qwen4exp`, e.g. Qwen4-35B-A3B): a 40-layer hybrid mixture-of-experts model, ported
//! from llama.cpp (src/models/qwen4exp.cpp, ggml's gated_delta_net / ssm_conv ops).
//!
//! * Residual: 4 parallel streams ("hyper-connections") instead of norms. Before each block a
//!   mixer RMS-normalizes every stream, gates it (a rank-256 bottleneck) and averages the streams
//!   into the block's input; after it the block output is added to every stream, scaled by
//!   2 sigmoid(inject_s).
//! * Token mixers: 3 of every 4 layers are Gated DeltaNet (linear attention: a causal conv(4)
//!   over q|k|v, a 128x128 state per value head), the 4th is gated full attention (16 q heads,
//!   2 kv heads, head dim 256, rope on 64 dims). Its sparse selection ("QSA": the top 2048
//!   tokens by an indexer) is the full causal attention while the context is at most 2048
//!   tokens; longer contexts attend densely here (not yet the indexer's selection).
//! * MoE: 256 experts of 512, 8 routed (softmax, renormalized) + 1 shared with a sigmoid gate.
//!   The experts that fit stay in VRAM; the rest live in pinned host memory mapped into the
//!   GPU's address space, so a token reads only its 8 experts over PCIe.
//! * Layer 1 adds hashed 2-/3-gram embeddings (a 160M x 128 table read from disk per token).
//! * The MTP head (layer 40) is not used.
use crate::llm::{exp, KvType};
use crate::llm::gguf::{GType, Gguf, TensorInfo};
use crate::llm::kern::Kern;
use super::dense::{convert, gpu_format, row_bytes, HostMap};
use crate::gpu::{Buf, Gpu, Ptr, A};
use crate::err::Result;
use crate::{anyhow, bail};
use crate::sys::{bf16, f16};
use std::path::{Path, PathBuf};

#[path = "../exp/q4b.rs"]
mod q4b;
#[path = "../exp/q4g.rs"]
mod q4g;
#[path = "../exp/q4h.rs"]
mod q4h;

/// A GGUF split into several files ("-00001-of-00002.gguf").
pub struct Shards {
    pub files: Vec<Gguf>,
}

impl Shards {
    pub fn open(path: &Path) -> Result<Shards> {
        let first = Gguf::open(path, false)?;
        let n = first.u("split.count").unwrap_or(1) as usize;
        let mut files = vec![first];
        if n > 1 {
            let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
            let tag = format!("-00001-of-{n:05}");
            if !name.contains(&tag) {
                bail!("{name}: split {n} files, but the name has no {tag}");
            }
            for i in 2..=n {
                let p = path.with_file_name(name.replace(&tag, &format!("-{i:05}-of-{n:05}")));
                files.push(Gguf::open(&p, false).map_err(|e| anyhow!("{}: {e}", p.display()))?);
            }
        }
        Ok(Shards { files })
    }

    pub fn get(&self, name: &str) -> Option<(&Gguf, &TensorInfo)> {
        self.files.iter().find_map(|f| f.tensor(name).map(|t| (f, t)))
    }

    pub fn need(&self, name: &str) -> Result<(&Gguf, &TensorInfo)> {
        self.get(name).ok_or_else(|| anyhow!("tensor {name} missing"))
    }

    pub fn is_qwen4(path: &Path) -> bool {
        Gguf::open(path, true).is_ok_and(|g| g.arch() == "qwen4exp")
    }
}

/// A weight matrix on the GPU in the GEMV formats (see kernels_llm.cu): n rows of k.
/// `ty`: 0=Q4_K, 1=Q5_K, 2=Q6_K, 3=Q8_0, 4=Q4_0, 5=LQ4_64, 6=LQ4_64T, 7=NVFP4_PLANES, 8=F8_E4M3, 9=F16.
#[derive(Clone, Copy, Debug)]
pub struct Mat {
    pub p: Ptr,
    pub ty: i32,
    pub n: usize,
    pub k: usize,
    /// Per-row FP32 scales on GPU (used by F8_E4M3 `ty == 8`).
    pub scale: Ptr,
    /// Global scalar tensor scale (used by NVFP4_PLANES `ty == 7`).
    pub gs: f32,
}

impl Mat {
    pub fn new(p: Ptr, ty: i32, n: usize, k: usize) -> Self {
        Self { p, ty, n, k, scale: Ptr::NULL, gs: 1.0 }
    }
    pub fn nvfp4(p: Ptr, n: usize, k: usize, gs: f32) -> Self {
        Self { p, ty: 7, n, k, scale: Ptr::NULL, gs }
    }
    pub fn f8(p: Ptr, n: usize, k: usize, scale: Ptr) -> Self {
        Self { p, ty: 8, n, k, scale, gs: 1.0 }
    }
}

const IQ4NL: [f32; 16] = [-127., -104., -83., -65., -49., -35., -22., -10., 1., 13., 25., 38., 53., 69., 89., 113.];

/// Dequantize IQ4_NL blocks (f16 d, 16 bytes: value j in the low nibble of byte j, j+16 high).
pub fn deq_iq4nl(src: &[u8], out: &mut [f32]) {
    for (b, o) in src.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        for j in 0..16 {
            o[j] = d * IQ4NL[(b[2 + j] & 15) as usize];
            o[j + 16] = d * IQ4NL[(b[2 + j] >> 4) as usize];
        }
    }
}

/// A float tensor (F32 / F16 / BF16) as f32.
fn floats(t: &TensorInfo, d: &[u8]) -> Result<Vec<f32>> {
    Ok(match t.ty {
        GType::F32 => d.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        GType::F16 => d.chunks_exact(2).map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        GType::BF16 => d.chunks_exact(2).map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        o => bail!("tensor {} is {o:?}, a float type was expected", t.name),
    })
}

#[derive(Clone, Debug)]
pub struct Cfg {
    pub d: usize,
    pub n_layer: usize,
    pub hc: usize,
    pub hc_lr: usize,
    pub n_exp: usize,
    pub n_used: usize,
    pub ff_exp: usize,
    pub ff_sh: usize,
    pub eps: f32,
    // Gated DeltaNet
    pub s: usize,
    pub nk: usize,
    pub nv: usize,
    // attention
    pub nh: usize,
    pub nkv: usize,
    pub hd: usize,
    pub n_rot: usize,
    pub rope_base: f32,
    pub recr: Vec<bool>,
    pub vocab: usize,
    pub ctx_train: usize,
    // n-gram embedding (PLE)
    pub ple_layer: Option<usize>,
    pub ple_ngram: usize,
    pub ple_per_gram: usize,
    pub ple_dim: usize,
    pub ple_eos: u32,
    pub ple_mult: Vec<u64>,
    pub ple_off: Vec<u64>,
    pub ple_vocab: Vec<u64>,
}

impl Cfg {
    pub fn from_gguf(g: &Gguf) -> Result<Cfg> {
        let u = |k: &str| g.au(k).map(|v| v as usize).ok_or_else(|| anyhow!("qwen4exp.{k} missing"));
        let arr = |k: &str| -> Vec<u64> {
            g.get(&format!("qwen4exp.{k}")).and_then(|v| v.as_arr()).map(|a| a.iter().filter_map(|v| v.as_u64()).collect()).unwrap_or_default()
        };
        let n_all = u("block_count")?;
        let n_layer = n_all - g.au("nextn_predict_layers").unwrap_or(0) as usize;
        let recr_arr = arr("attention.recurrent_layers");
        let recr: Vec<bool> = (0..n_layer).map(|i| recr_arr.get(i).map_or((i + 1) % 4 != 0, |&v| v != 0)).collect();
        let ple_layers = arr("ple.layers");
        let ple_n = (u("ple.ngram_size").unwrap_or(0).saturating_sub(1)) * u("ple.heads_per_ngram").unwrap_or(0);
        Ok(Cfg {
            d: u("embedding_length")?,
            n_layer,
            hc: u("hyper_connection.count")?,
            hc_lr: u("hyper_connection.low_rank")?,
            n_exp: u("expert_count")?,
            n_used: u("expert_used_count")?,
            ff_exp: u("expert_feed_forward_length")?,
            ff_sh: u("expert_shared_feed_forward_length")?,
            eps: g.af("attention.layer_norm_rms_epsilon").unwrap_or(1e-6) as f32,
            s: u("ssm.state_size")?,
            nk: u("ssm.group_count")?,
            nv: u("ssm.time_step_rank")?,
            nh: u("attention.head_count")?,
            nkv: u("attention.head_count_kv")?,
            hd: u("attention.key_length")?,
            n_rot: u("rope.dimension_count")?,
            rope_base: g.af("rope.freq_base").unwrap_or(1e7) as f32,
            recr,
            vocab: 0,
            ctx_train: u("context_length").unwrap_or(262144),
            ple_layer: ple_layers.first().map(|&l| l as usize),
            ple_ngram: u("ple.ngram_size").unwrap_or(0),
            ple_per_gram: u("ple.heads_per_ngram").unwrap_or(0),
            ple_dim: u("embedding_length_per_layer_input").unwrap_or(0),
            ple_eos: g.au("ple.eos_token_id").unwrap_or(0) as u32,
            ple_mult: arr("ple.layer_multipliers"),
            ple_off: arr("ple.head_offsets").into_iter().take(ple_n).collect(),
            ple_vocab: arr("ple.head_vocab_sizes").into_iter().take(ple_n).collect(),
        })
    }

    /// The n-gram table rows of token i of `toks`: for n = 2..=ngram the hash of the token and
    /// its n-1 predecessors (an EOS, or the sequence start, cuts the window and reads as EOS),
    /// one row per head: (mixed % vocab[h]) + offset[h].
    pub fn ple_rows(&self, toks: &[u32], i: usize) -> Vec<u64> {
        let ng = self.ple_ngram;
        let mut ctx = vec![toks[i] as u64; ng];
        let mut cut = false;
        for s in 1..ng {
            let t = if cut || i < s { None } else { Some(toks[i - s]) };
            cut = cut || t.is_none_or(|t| t == self.ple_eos);
            ctx[s] = if cut { self.ple_eos as u64 } else { t.unwrap() as u64 };
        }
        let mut rows = Vec::with_capacity(self.ple_off.len());
        for n in 2..=ng {
            let mut mixed = ctx[0].wrapping_mul(self.ple_mult[0]);
            for j in 1..n {
                mixed ^= ctx[j].wrapping_mul(self.ple_mult[j]);
            }
            for g in 0..self.ple_per_gram {
                let h = (n - 2) * self.ple_per_gram + g;
                rows.push(mixed % self.ple_vocab[h] + self.ple_off[h]);
            }
        }
        rows
    }
}

/// One layer's weights.
struct Layer {
    recr: bool,
    hc_attn: Mixer,
    hc_ffn: Mixer,
    // Gated DeltaNet
    qkvz: Option<Mat>,
    ba: Option<Mat>,
    conv_w: Ptr,
    dt: Ptr,
    a: Ptr,
    ssm_norm: Ptr,
    ssm_out: Option<Mat>,
    // attention
    wq: Option<Mat>,
    wk: Option<Mat>,
    wv: Option<Mat>,
    wo: Option<Mat>,
    qn: Ptr,
    kn: Ptr,
    // n-gram embedding
    ple: Option<Ple>,
    // MoE
    router: Ptr,
    sh_gate_w: Ptr,
    sh_gate: Mat,
    sh_up: Mat,
    sh_down: Mat,
    tg: i32,
    tu: i32,
    td: i32,
    pg: Buf,
    pu: Buf,
    pd: Buf,
    resident: usize,
}

struct Mixer {
    norm: Ptr,
    down: Mat,
    up: Mat,
    inject: bool,
}

struct Ple {
    key: Mat,
    value: Mat,
    nk: Ptr,
    nq: Ptr,
    nc: Ptr,
    cw: Ptr,
}

/// Per-token scratch.
struct Scratch {
    res: Buf,
    xn: Buf,
    xq: Buf,
    xd: Buf,
    li: Buf,
    lq: Buf,
    ld: Buf,
    inj_a: Buf,
    inj_f: Buf,
    gate: Buf,
    mixed: Buf,
    mq: Buf,
    md: Buf,
    proj: Buf,
    kv: Buf,
    ba: Buf,
    conv: Buf,
    gdn: Buf,
    qrot: Buf,
    dpos: Buf,
    part: Option<(Buf, Buf, Buf)>,
    out: Buf,
    ids: Buf,
    wts: Buf,
    shg: Buf,
    gu: Buf,
    fq: Buf,
    fd: Buf,
    y: Buf,
    gu_sh: Buf,
    sq: Buf,
    sd: Buf,
    ysh: Buf,
    emb: Buf,
    ple_kv: Buf,
    logits: Buf,
}

pub struct Qwen4 {
    pub cfg: Cfg,
    sh: Shards,
    layers: Vec<Layer>,
    head: Mixer,
    output: Mat,
    s: Scratch,
    /// the tokens folded into the recurrent states, in order (a DeltaNet state cannot be
    /// rolled back: going back means replaying from the start)
    pub seq: Vec<u32>,
    /// per DeltaNet layer: conv state [3, conv] and the recurrent state [nv, S, S]
    conv_state: Vec<Buf>,
    ssm_state: Vec<Buf>,
    /// per attention layer: K / V (f16, or q8/q4 data + fp16 per-32 scales)
    kc: Vec<Buf>,
    vc: Vec<Buf>,
    ks: Vec<Buf>,
    vs: Vec<Buf>,
    /// 0 = f16, 1 = q8, 2 = q4
    pub kv_mode: i32,
    ple_hist: Option<Buf>,
    pub cap: usize,
    _bufs: Vec<Buf>,
    _host: Option<HostMap>,
    /// exp q4batch: VRAM staging of host experts for long passes
    stage: Option<q4b::Stage>,
    vram: usize,
    pub host_experts: usize,
    /// experiment `q4batch` (exp/q4b.rs): buffers for prompt passes of many tokens
    b: Option<q4b::Bufs>,
    /// experiment `q4graph` (exp/q4g.rs): the decode step as a CUDA graph
    gr: Option<q4g::G>,
    /// experiment `q4hot` (exp/q4h.rs): the most used experts move into VRAM
    hot: Option<q4h::Hot>,
}

unsafe impl Send for Qwen4 {}

fn grid(n: usize, b: usize) -> u32 {
    n.div_ceil(b) as u32
}

impl Qwen4 {
    pub fn load(g: &Gpu, sh: Shards, ctx: usize, kv_req: KvType, progress: &mut dyn FnMut(f32)) -> Result<Qwen4> {
        let t0 = std::time::Instant::now();
        let mut cfg = Cfg::from_gguf(&sh.files[0])?;
        let (_, te) = sh.need("token_embd.weight")?;
        cfg.vocab = te.dims[1] as usize;
        if te.ty != GType::IQ4NL && !matches!(te.ty, GType::F32 | GType::F16 | GType::BF16 | GType::Q8_0) {
            bail!("token_embd is {:?}; IQ4_NL / Q8_0 / floats are supported", te.ty);
        }
        let cap = ctx.max(64);
        let mut bufs: Vec<Buf> = vec![];
        let mut vram = 0usize;
        // LLMRS_Q4_ALT=FILE (testing: which weights cost quality): the trunk matrices (not the
        // experts) come from FILE, e.g. a Q6_K conversion of the same model
        let alt = match std::env::var_os("LLMRS_Q4_ALT") {
            Some(p) => {
                eprintln!("[qwen4] trunk matrices from {}", PathBuf::from(&p).display());
                Some(Shards::open(Path::new(&p))?)
            }
            None => None,
        };
        let mut up_mat = |g: &Gpu, name: &str, bufs: &mut Vec<Buf>, vram: &mut usize| -> Result<Mat> {
            // LLMRS_Q4_ALT_ONLY=a,b: only names containing one of these come from FILE
            let pick = alt.as_ref().filter(|_| std::env::var("LLMRS_Q4_ALT_ONLY").map_or(true, |v| v.split(',').any(|p| name.contains(p))));
            let (gg, t) = match pick {
                Some(a) => a.need(name)?,
                None => sh.need(name)?,
            };
            let (ty, bytes) = gpu_format(t)?;
            let mut host = vec![0u8; bytes];
            convert(t, gg.data(t), &mut host)?;
            let b = g.upload(&host)?;
            let m = Mat::new(b.p(), ty, t.n_rows(), t.row_len());
            *vram += bytes;
            bufs.push(b);
            Ok(m)
        };
        let up_f32 = |g: &Gpu, name: &str, bufs: &mut Vec<Buf>| -> Result<Ptr> {
            let (gg, t) = sh.need(name)?;
            let v = floats(t, gg.data(t))?;
            let b = g.upload(&v)?;
            let p = b.p();
            bufs.push(b);
            Ok(p)
        };
        let mixer = |g: &Gpu, pre: &str, inject: bool, bufs: &mut Vec<Buf>, vram: &mut usize, up_mat: &mut dyn FnMut(&Gpu, &str, &mut Vec<Buf>, &mut usize) -> Result<Mat>| -> Result<Mixer> {
            let norm = up_f32(g, &format!("{pre}_norm.weight"), bufs)?;
            let down = up_mat(g, &format!("{pre}_{}.weight", if inject { "down_inject" } else { "down" }), bufs, vram)?;
            let up = up_mat(g, &format!("{pre}_up.weight"), bufs, vram)?;
            Ok(Mixer { norm, down, up, inject })
        };

        // the trunk without the experts
        let mut layers = vec![];
        for il in 0..cfg.n_layer {
            let p = format!("blk.{il}");
            let recr = cfg.recr[il];
            let hc_attn = mixer(g, &format!("{p}.hc_attn"), true, &mut bufs, &mut vram, &mut up_mat)?;
            let hc_ffn = mixer(g, &format!("{p}.hc_ffn"), true, &mut bufs, &mut vram, &mut up_mat)?;
            let mut l = Layer {
                recr,
                hc_attn,
                hc_ffn,
                qkvz: None,
                ba: None,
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
                ple: None,
                router: up_f32(g, &format!("{p}.ffn_gate_inp.weight"), &mut bufs)?,
                sh_gate_w: up_f32(g, &format!("{p}.ffn_gate_inp_shexp.weight"), &mut bufs)?,
                sh_gate: up_mat(g, &format!("{p}.ffn_gate_shexp.weight"), &mut bufs, &mut vram)?,
                sh_up: up_mat(g, &format!("{p}.ffn_up_shexp.weight"), &mut bufs, &mut vram)?,
                sh_down: up_mat(g, &format!("{p}.ffn_down_shexp.weight"), &mut bufs, &mut vram)?,
                tg: 0,
                tu: 0,
                td: 0,
                pg: g.alloc(8 * cfg.n_exp)?,
                pu: g.alloc(8 * cfg.n_exp)?,
                pd: g.alloc(8 * cfg.n_exp)?,
                resident: 0,
            };
            if recr {
                if sh.get(&format!("{p}.attn_qkv_gate.weight")).is_none() {
                    bail!("{p}: only the merged attn_qkv_gate layout is supported");
                }
                l.qkvz = Some(up_mat(g, &format!("{p}.attn_qkv_gate.weight"), &mut bufs, &mut vram)?);
                l.ba = Some(up_mat(g, &format!("{p}.ssm_beta_alpha.weight"), &mut bufs, &mut vram)?);
                l.conv_w = up_f32(g, &format!("{p}.ssm_conv1d.weight"), &mut bufs)?;
                l.dt = up_f32(g, &format!("{p}.ssm_dt.bias"), &mut bufs)?;
                l.a = up_f32(g, &format!("{p}.ssm_a"), &mut bufs)?;
                l.ssm_norm = up_f32(g, &format!("{p}.ssm_norm.weight"), &mut bufs)?;
                l.ssm_out = Some(up_mat(g, &format!("{p}.ssm_out.weight"), &mut bufs, &mut vram)?);
            } else {
                l.wq = Some(up_mat(g, &format!("{p}.attn_q.weight"), &mut bufs, &mut vram)?);
                l.wk = Some(up_mat(g, &format!("{p}.attn_k.weight"), &mut bufs, &mut vram)?);
                l.wv = Some(up_mat(g, &format!("{p}.attn_v.weight"), &mut bufs, &mut vram)?);
                l.wo = Some(up_mat(g, &format!("{p}.attn_output.weight"), &mut bufs, &mut vram)?);
                l.qn = up_f32(g, &format!("{p}.attn_q_norm.weight"), &mut bufs)?;
                l.kn = up_f32(g, &format!("{p}.attn_k_norm.weight"), &mut bufs)?;
            }
            if cfg.ple_layer == Some(il) {
                l.ple = Some(Ple {
                    key: up_mat(g, &format!("{p}.ple_key.weight"), &mut bufs, &mut vram)?,
                    value: up_mat(g, &format!("{p}.ple_value.weight"), &mut bufs, &mut vram)?,
                    nk: up_f32(g, &format!("{p}.ple_norm_key.weight"), &mut bufs)?,
                    nq: up_f32(g, &format!("{p}.ple_norm_query.weight"), &mut bufs)?,
                    nc: up_f32(g, &format!("{p}.ple_norm_conv.weight"), &mut bufs)?,
                    cw: up_f32(g, &format!("{p}.ple_conv1d.weight"), &mut bufs)?,
                });
            }
            layers.push(l);
            progress(0.25 * (il + 1) as f32 / cfg.n_layer as f32);
        }
        let head = mixer(g, "output_hc", false, &mut bufs, &mut vram, &mut up_mat)?;
        let output = up_mat(g, "output.weight", &mut bufs, &mut vram)?;
        if cfg.ple_layer.is_some() && sh.get("per_layer_token_embd.weight").is_none() {
            bail!("per_layer_token_embd.weight missing (the n-gram table file, -00002-of-00002)");
        }

        // pre-scan expert sizes so KvType::Auto knows whether Q8 KV buys more resident experts
        let exp_names = ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"];
        let mut per_exp = vec![[0usize; 3]; cfg.n_layer];
        let mut types = vec![[0i32; 3]; cfg.n_layer];
        let mut total = 0usize;
        for il in 0..cfg.n_layer {
            for (j, nm) in exp_names.iter().enumerate() {
                let (_, t) = sh.need(&format!("blk.{il}.{nm}.weight"))?;
                let ty = gpu_format(t)?.0;
                let (rows, kk) = (t.dims[1] as usize, t.dims[0] as usize);
                per_exp[il][j] = row_bytes(ty, kk) * rows;
                types[il][j] = ty;
                total += per_exp[il][j] * cfg.n_exp;
            }
        }

        // states, KV cache, and scratch
        let verbose = std::env::var_os("LLMRS_VERBOSE").is_some();
        let (d, hc) = (cfg.d, cfg.hc);
        let conv_ch = 2 * cfg.nk * cfg.s + cfg.nv * cfg.s;
        let n_attn = cfg.recr.iter().filter(|r| !**r).count();
        let n_recr = cfg.n_layer - n_attn;
        let reserve: usize = std::env::var("LLMRS_HEADROOM_GB")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .map_or(1_300_000_000, |v| (v * 1e9) as usize);
        let (free_pre, _) = g.mem_info();
        let avail_pre = free_pre.saturating_sub(reserve);
        let states_est = n_recr * (3 * conv_ch * 4 + cfg.nv * cfg.s * cfg.s * 4);
        let f16_kv_est = n_attn * 2 * cap * cfg.nkv * cfg.hd * 2;
        let kv_mode: i32 = match kv_req {
            KvType::F16 => 0,
            KvType::Q8 => 1,
            KvType::Q4 => 2,
            KvType::Auto => {
                if cfg.hd % 32 != 0 {
                    0
                } else if cap < 8192 && total + states_est + f16_kv_est + 300_000_000 <= avail_pre {
                    0
                } else {
                    1
                }
            }
        };
        if kv_mode > 0 && cfg.hd % 32 != 0 {
            bail!("qwen4 q8/q4 KV cache requires head_dim % 32 == 0 (got {})", cfg.hd);
        }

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
        let qkvz_n = layers.iter().filter_map(|l| l.qkvz.map(|m| m.n)).max().unwrap_or(0);
        let wq_n = layers.iter().filter_map(|l| l.wq.map(|m| m.n)).max().unwrap_or(0);
        let f = cfg.ff_exp.max(cfg.ff_sh);
        let k = cfg.n_used;
        let big = hc * d;
        // allocate batched prefill and decode graph buffers before experts claim remaining VRAM
        let b = if exp::on("q4batch") { Some(q4b::Bufs::new(g, &cfg, qkvz_n, wq_n)?) } else { None };
        let gr = if exp::on("q4graph") { Some(q4g::G::new(g, &cfg, kv_mode)?) } else { None };
        let part = if gr.is_none() {
            const NSP: usize = 32;
            Some((g.alloc(cfg.nh * NSP * 4)?, g.alloc(cfg.nh * NSP * 4)?, g.alloc(cfg.nh * NSP * cfg.hd * 4)?))
        } else {
            None
        };
        let s = Scratch {
            res: g.alloc(big * 4)?,
            xn: g.alloc(big * 4)?,
            xq: g.alloc(big.max(cfg.nv * cfg.s).max(cfg.nh * cfg.hd))?,
            xd: g.alloc(big.max(cfg.nv * cfg.s).max(cfg.nh * cfg.hd) / 32 * 4)?,
            li: g.alloc((cfg.hc_lr + hc) * 4)?,
            lq: g.alloc(cfg.hc_lr)?,
            ld: g.alloc(cfg.hc_lr / 32 * 4)?,
            inj_a: g.alloc(hc * 4)?,
            inj_f: g.alloc(hc * 4)?,
            gate: g.alloc(big * 4)?,
            mixed: g.alloc(d * 4)?,
            mq: g.alloc(d.max(cfg.ple_dim * cfg.ple_off.len()))?,
            md: g.alloc(d.max(cfg.ple_dim * cfg.ple_off.len()) / 32 * 4)?,
            proj: g.alloc(qkvz_n.max(wq_n) * 4)?,
            kv: g.alloc(2 * cfg.nkv * cfg.hd * 4)?,
            ba: g.alloc(2 * cfg.nv * 4)?,
            conv: g.alloc(conv_ch * 4)?,
            gdn: g.alloc(cfg.nv * cfg.s * 4)?,
            qrot: g.alloc(cfg.nh * cfg.hd * 4)?,
            dpos: g.alloc(4)?,
            part,
            out: g.alloc(d * 4)?,
            ids: g.alloc(k * 4)?,
            wts: g.alloc(k * 4)?,
            shg: g.alloc(4)?,
            gu: g.alloc(k * 2 * f * 4)?,
            fq: g.alloc(k * f)?,
            fd: g.alloc(k * f / 32 * 4)?,
            y: g.alloc(k * d * 4)?,
            gu_sh: g.alloc(2 * cfg.ff_sh * 4)?,
            sq: g.alloc(cfg.ff_sh)?,
            sd: g.alloc(cfg.ff_sh / 32 * 4)?,
            ysh: g.alloc(d * 4)?,
            emb: g.alloc(d.max(cfg.ple_dim * cfg.ple_off.len()) * 4)?,
            ple_kv: g.alloc((hc + 1) * d * 4)?,
            logits: g.alloc(output.n * 4)?,
        };
        let ple_hist = if cfg.ple_layer.is_some() { Some(g.zeros(9 * hc * d * 4)?) } else { None };
        if let Some(h) = &ple_hist {
            vram += h.bytes;
        }
        if let Some(bb) = &b {
            vram += bb.bytes();
        }
        if let Some(gg) = &gr {
            vram += gg.bytes();
        }

        // the experts: as many as fit in VRAM (the same share of every layer), the rest in
        // mapped host memory. Sync first so NVML reflects every async KV/scratch allocation above.
        g.sync()?;
        let (free, _) = g.mem_info();
        // leave room for HostMap page tables, q4hot buffers, and lazy cuBLAS/CUDA-graph workspace
        let runtime_pad: usize = 256_000_000;
        let budget = free.saturating_sub(reserve.saturating_add(runtime_pad));
        let share = (budget as f64 / total as f64).min(1.0);
        let mut n_res = ((cfg.n_exp as f64 * share) as usize).min(cfg.n_exp);
        // exp q4batch staging: two VRAM buffers of one layer's host experts come out of the budget
        let stage_on = b.is_some() && q4b::Stage::wanted();
        let per_layer = per_exp.iter().map(|p| p.iter().sum::<usize>()).max().unwrap_or(0);
        if stage_on {
            while n_res > 0 && n_res < cfg.n_exp && n_res * (total / cfg.n_exp) + 2 * (cfg.n_exp - n_res) * per_layer > budget {
                n_res -= 1;
            }
        }
        let host_bytes: usize = per_exp.iter().map(|p| p.iter().sum::<usize>() * (cfg.n_exp - n_res)).sum();
        let host = if host_bytes > 0 { Some(HostMap::new(host_bytes)?) } else { None };
        if verbose {
            let kv_tag = match kv_mode { 2 => "q4", 1 => "q8", _ => "f16" };
            eprintln!(
                "[qwen4] experts {:.1} GB: {n_res}/{} per layer in VRAM, {:.1} GB in mapped host memory, kv {kv_tag}",
                total as f64 / 1e9, cfg.n_exp, host_bytes as f64 / 1e9
            );
        }
        // per-layer 256-byte-aligned VRAM slab for resident experts (zero fragmentation, WDDM-safe residency)
        let align256 = |n: usize| (n + 255) & !255;
        let mut host_off = 0usize;
        let mut span = vec![];
        for il in 0..cfg.n_layer {
            span.push((host_off, per_exp[il].iter().sum::<usize>() * (cfg.n_exp - n_res)));
            let layer_res_bytes: usize = per_exp[il].iter().map(|&dst_per| align256(dst_per * n_res)).sum();
            let layer_slab = if layer_res_bytes > 0 { Some(g.alloc(layer_res_bytes)?) } else { None };
            let layer_base = layer_slab.as_ref().map_or(0u64, |b| b.p().0);
            if let Some(slab) = layer_slab {
                vram += slab.bytes;
                bufs.push(slab);
            }
            let mut res_off = 0usize;
            let l = &mut layers[il];
            l.resident = n_res;
            [l.tg, l.tu, l.td] = types[il];
            let mut tables = [vec![0u64; cfg.n_exp], vec![0u64; cfg.n_exp], vec![0u64; cfg.n_exp]];
            for (j, nm) in exp_names.iter().enumerate() {
                let (gg, t) = sh.need(&format!("blk.{il}.{nm}.weight"))?;
                let src = gg.data(t);
                let src_per = src.len() / cfg.n_exp;
                let dst_per = per_exp[il][j];
                let dev_base = layer_base + res_off as u64;
                res_off += align256(dst_per * n_res);
                let mut tmp = vec![0u8; dst_per];
                for e in 0..cfg.n_exp {
                    convert(t, &src[e * src_per..(e + 1) * src_per], &mut tmp)?;
                    if e < n_res {
                        let p = Ptr(dev_base + (e * dst_per) as u64);
                        g.upload_to(p, &tmp)?;
                        tables[j][e] = p.0;
                    } else {
                        let h = host.as_ref().unwrap();
                        unsafe { std::ptr::copy_nonoverlapping(tmp.as_ptr(), h.ptr.add(host_off), dst_per) };
                        tables[j][e] = h.dev + host_off as u64;
                        host_off += dst_per;
                    }
                }
            }
            g.upload_to(l.pg.p(), &tables[0])?;
            g.upload_to(l.pu.p(), &tables[1])?;
            g.upload_to(l.pd.p(), &tables[2])?;
            progress(0.25 + 0.75 * (il + 1) as f32 / cfg.n_layer as f32);
        }
        let stage = if stage_on && host.is_some() { Some(q4b::Stage::new(g, cfg.n_exp, span)?) } else { None };
        if let Some(st) = &stage {
            vram += st.bytes();
            if verbose {
                eprintln!(
                    "[exp q4batch] host experts staged through 2 x {:.0} MB of VRAM for passes of {}+ tokens",
                    st.buf[0].bytes as f64 / 1e6,
                    st.min
                );
            }
        }
        g.sync()?;
        if verbose {
            eprintln!("[qwen4] loaded in {:.1}s, VRAM {:.2} GB", t0.elapsed().as_secs_f32(), vram as f64 / 1e9);
        }
        let mut q = Qwen4 {
            cfg,
            sh,
            layers,
            head,
            output,
            s,
            seq: vec![],
            conv_state,
            ssm_state,
            kc,
            vc,
            ks,
            vs,
            kv_mode,
            ple_hist,
            cap,
            _bufs: bufs,
            _host: host,
            stage,
            vram,
            host_experts: host_bytes,
            b,
            gr,
            hot: None,
        };
        if exp::on("q4hot") {
            q.hot_init(g)?;
        }
        Ok(q)
    }

    pub fn vram_bytes(&self) -> usize { self.vram }
    /// Tokens per forward() call when reading a prompt.
    /// Tokens per forward() call: a q4batch super-chunk (run layer by layer), else 64.
    pub fn chunk(&self) -> usize { self.b.as_ref().map_or(64, |b| b.chunk()) }
    pub fn logits_ptr(&self) -> Ptr { self.s.logits.p() }
    pub fn n_out(&self) -> usize { self.output.n }

    /// Final hidden state `[D]` of the last processed token.
    pub fn last_hidden(&self, g: &Gpu) -> Result<Vec<f32>> {
        g.download::<f32>(self.s.mixed.p(), self.cfg.d)
    }

    /// Clear the recurrent states (a new sequence starts at position 0).
    pub fn reset(&self, g: &Gpu) -> Result<()> {
        for b in self.conv_state.iter().chain(&self.ssm_state) {
            g.memset(b.p(), b.bytes)?;
        }
        if let Some(h) = &self.ple_hist {
            g.memset(h.p(), h.bytes)?;
        }
        Ok(())
    }

    /// Device pointers `(kc, vc, kq, ks, vq, vs)` for attention layer `ia`.
    pub(super) fn kv_ptrs(&self, ia: usize) -> (Ptr, Ptr, Ptr, Ptr, Ptr, Ptr) {
        if self.kv_mode > 0 {
            (Ptr::NULL, Ptr::NULL, self.kc[ia].p(), self.ks[ia].p(), self.vc[ia].p(), self.vs[ia].p())
        } else {
            (self.kc[ia].p(), self.vc[ia].p(), Ptr::NULL, Ptr::NULL, Ptr::NULL, Ptr::NULL)
        }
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

    /// Bytes of attention K/V per cached token (all attention layers, K and V + scales).
    pub fn kv_token_bytes(&self) -> usize {
        let (dr, sr) = self.kv_row_bytes();
        self.kc.len() * 2 * (dr + sr)
    }

    /// Save attention K/V of positions `0..n` to host memory (per attention layer: K, V, and scales if quantized).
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
        let total: usize = self
            .conv_state
            .iter()
            .chain(&self.ssm_state)
            .chain(self.ple_hist.iter())
            .map(|b| b.bytes)
            .sum();
        let mut buf = vec![0u8; total];
        let mut off = 0usize;
        for b in self.conv_state.iter().chain(&self.ssm_state).chain(self.ple_hist.iter()) {
            unsafe { g.dtoh_raw(buf.as_mut_ptr().add(off), b.p(), b.bytes)? };
            off += b.bytes;
        }
        g.sync()?;
        Ok(buf)
    }

    pub fn restore_recurrent_host(&mut self, g: &Gpu, data: &[u8], seq_prefix: &[u32]) -> Result<()> {
        let total: usize = self
            .conv_state
            .iter()
            .chain(&self.ssm_state)
            .chain(self.ple_hist.iter())
            .map(|b| b.bytes)
            .sum();
        if data.len() != total {
            bail!("recurrent snapshot size mismatch: got {}, expected {total}", data.len());
        }
        let mut off = 0usize;
        for b in self.conv_state.iter().chain(&self.ssm_state).chain(self.ple_hist.iter()) {
            unsafe { g.htod_raw(b.p(), data.as_ptr().add(off), b.bytes)? };
            off += b.bytes;
        }
        g.sync()?;
        self.seq.clear();
        self.seq.extend_from_slice(seq_prefix);
        Ok(())
    }

    fn gemv(&self, g: &Gpu, k: &Kern, ms: &[Mat], xq: Ptr, xd: Ptr, y: Ptr, acc: bool) -> Result<()> {
        let kk = ms[0].k;
        let z = Mat::new(Ptr(0), 3, 0, kk);
        let m = |i: usize| ms.get(i).copied().unwrap_or(z);
        let (a, b, c) = (m(0), m(1), m(2));
        let rows = a.n + b.n + c.n;
        k.launch(g, "llm_gemv1", (grid(rows, 4), 1, 1), 128, 0, &[
            A::P(a.p), A::I(a.ty), A::I(a.n as i32), A::P(b.p), A::I(b.ty), A::I(b.n as i32), A::P(c.p), A::I(c.ty), A::I(c.n as i32),
            A::P(xq), A::P(xd), A::P(y), A::I(kk as i32), A::I(rows as i32), A::I(acc as i32),
        ])
    }

    /// The hyper-connection mixer of the residual: the block input (s.mixed fp32, s.mq / s.md
    /// q8) and, with an inject matrix, the scatter weights into `inject`.
    fn mix(&self, g: &Gpu, k: &Kern, m: &Mixer, inject: Ptr) -> Result<()> {
        let (c, s) = (&self.cfg, &self.s);
        let (d, hc) = (c.d, c.hc);
        if self.gr.as_ref().is_some_and(|gr| gr.mix) && m.down.ty == 3 && m.up.ty == 3 && d % 32 == 0 && c.hc_lr % 32 == 0 && c.hc_lr <= 1024 && hc <= 8 {
            // exp q4graph: the same mixer in 3 launches (2 more saved by fusing a waiting combine)
            match self.gr.as_ref().unwrap().pend.take() {
                Some(inj) => k.launch(g, "q4g_combine_norm", (hc as u32, 1, 1), 1024, 0, &[
                    A::P(s.res.p()), A::P(s.out.p()), A::P(Ptr(inj)), A::P(m.norm), A::I(d as i32), A::F(c.eps), A::P(s.xn.p()), A::P(s.xq.p()), A::P(s.xd.p()),
                ])?,
                None => k.launch(g, "q4_hc_norm", (hc as u32, 1, 1), 1024, 0, &[A::P(s.res.p()), A::P(m.norm), A::I(d as i32), A::F(c.eps), A::P(s.xn.p()), A::P(s.xq.p()), A::P(s.xd.p())])?,
            }
            k.launch(g, "q4g_hc_down", (m.down.n as u32, 1, 1), 256, 0, &[A::P(m.down.p), A::I(m.down.k as i32), A::P(s.xq.p()), A::P(s.xd.p()), A::P(s.li.p())])?;
            return k.launch(g, "q4g_hc_up_mix", ((d / 32) as u32, 1, 1), 256, 0, &[
                A::P(s.li.p()), A::I(c.hc_lr as i32), A::I(hc as i32), A::F(1.0 / hc as f32), A::P(if m.inject { inject } else { Ptr(0) }),
                A::P(m.up.p), A::P(s.xn.p()), A::I(d as i32), A::P(s.mixed.p()), A::P(s.mq.p()), A::P(s.md.p()),
            ]);
        }
        self.flush_combine(g, k)?;
        k.launch(g, "q4_hc_norm", (hc as u32, 1, 1), 256, 0, &[A::P(s.res.p()), A::P(m.norm), A::I(d as i32), A::F(c.eps), A::P(s.xn.p()), A::P(s.xq.p()), A::P(s.xd.p())])?;
        self.gemv(g, k, &[m.down], s.xq.p(), s.xd.p(), s.li.p(), false)?;
        let nlo = c.hc_lr;
        k.launch(g, "q4_hc_lo", (1, 1, 1), 256, 0, &[
            A::P(s.li.p()), A::I(nlo as i32), A::I(hc as i32), A::F(1.0 / hc as f32), A::P(s.lq.p()), A::P(s.ld.p()), A::P(if m.inject { inject } else { Ptr(0) }),
        ])?;
        self.gemv(g, k, &[m.up], s.lq.p(), s.ld.p(), s.gate.p(), false)?;
        k.launch(g, "q4_hc_mix", (grid(d, 256), 1, 1), 256, 0, &[A::P(s.xn.p()), A::P(s.gate.p()), A::I(d as i32), A::I(hc as i32), A::P(s.mixed.p()), A::P(s.mq.p()), A::P(s.md.p())])
    }

    /// exp q4graph: launch a residual combine still waiting for a mixer.
    fn flush_combine(&self, g: &Gpu, k: &Kern) -> Result<()> {
        if let Some(inj) = self.gr.as_ref().and_then(|gr| gr.pend.take()) {
            let d = self.cfg.d;
            k.launch(g, "q4_hc_combine", (grid(d, 256), self.cfg.hc as u32, 1), 256, 0, &[A::P(self.s.res.p()), A::P(self.s.out.p()), A::P(Ptr(inj)), A::I(d as i32)])?;
        }
        Ok(())
    }

    fn combine(&self, g: &Gpu, k: &Kern, inject: Ptr) -> Result<()> {
        if let Some(gr) = self.gr.as_ref().filter(|gr| gr.fuse.get()) {
            // exp q4graph: done by the next mixer's norm (q4g_combine_norm)
            self.flush_combine(g, k)?;
            gr.pend.set(Some(inject.0));
            return Ok(());
        }
        let d = self.cfg.d;
        k.launch(g, "q4_hc_combine", (grid(d, 256), self.cfg.hc as u32, 1), 256, 0, &[A::P(self.s.res.p()), A::P(self.s.out.p()), A::P(inject), A::I(d as i32)])
    }

    /// Token embedding row (host: the table stays in the file mapping).
    fn embed_row(&self, tok: u32, row: &mut [f32]) -> Result<()> {
        let (gg, t) = self.sh.need("token_embd.weight")?;
        let d = self.cfg.d;
        let data = gg.data(t);
        match t.ty {
            GType::IQ4NL => {
                let rb = d / 32 * 18;
                deq_iq4nl(&data[tok as usize * rb..(tok as usize + 1) * rb], row);
            }
            GType::Q8_0 => {
                let rb = d / 32 * 34;
                for (b, o) in data[tok as usize * rb..(tok as usize + 1) * rb].chunks_exact(34).zip(row.chunks_exact_mut(32)) {
                    let dd = f16::from_le_bytes([b[0], b[1]]).to_f32();
                    for j in 0..32 {
                        o[j] = dd * b[2 + j] as i8 as f32;
                    }
                }
            }
            _ => {
                let es = if t.ty == GType::F32 { 4 } else { 2 };
                let f = floats(t, &data[tok as usize * d * es..(tok as usize + 1) * d * es])?;
                row.copy_from_slice(&f);
            }
        }
        Ok(())
    }

    /// Token embedding as hc identical streams in s.res.
    fn embed(&self, g: &Gpu, tok: u32) -> Result<()> {
        let d = self.cfg.d;
        let mut row = vec![0f32; d];
        self.embed_row(tok, &mut row)?;
        let mut all = Vec::with_capacity(self.cfg.hc * d);
        for _ in 0..self.cfg.hc {
            all.extend_from_slice(&row);
        }
        g.upload_to(self.s.res.p(), &all)
    }

    /// The n-gram embedding rows of token i of `toks`, gathered from the table (host).
    fn ple_embed(&self, toks: &[u32], i: usize) -> Result<Vec<f32>> {
        let (gg, t) = self.sh.need("per_layer_token_embd.weight")?;
        ple_gather(&self.cfg, t.ty, gg.data(t), toks, i)
    }

    /// A Gated DeltaNet token mixer (layer l, its ir-th recurrent state): s.mq -> s.out.
    fn gdn_kernels(&self, g: &Gpu, k: &Kern, l: &Layer, ir: usize) -> Result<()> {
        let (c, s) = (&self.cfg, &self.s);
        let qkvz = l.qkvz.unwrap();
        let conv_ch = 2 * c.nk * c.s + c.nv * c.s;
        self.gemv(g, k, &[qkvz], s.mq.p(), s.md.p(), s.proj.p(), false)?;
        self.gemv(g, k, &[l.ba.unwrap()], s.mq.p(), s.md.p(), s.ba.p(), false)?;
        k.launch(g, "q4_gdn_conv", (grid(conv_ch, 256), 1, 1), 256, 0, &[A::P(s.proj.p()), A::P(self.conv_state[ir].p()), A::P(l.conv_w), A::I(conv_ch as i32), A::P(s.conv.p())])?;
        k.launch(g, "q4_gdn_step", (c.nv as u32, 1, 1), c.s as u32, 0, &[
            A::P(s.conv.p()), A::P(s.ba.p()), A::P(l.dt), A::P(l.a), A::P(self.ssm_state[ir].p()), A::P(s.gdn.p()), A::I(c.nk as i32), A::I(c.nv as i32),
            A::I(c.s as i32), A::F(c.eps),
        ])?;
        k.launch(g, "q4_gated_norm", (c.nv as u32, 1, 1), c.s as u32, 0, &[
            A::P(s.gdn.p()), A::P(s.proj.p().f32(conv_ch)), A::P(l.ssm_norm), A::I(c.s as i32), A::F(c.eps), A::P(s.xq.p()), A::P(s.xd.p()),
        ])?;
        self.gemv(g, k, &[l.ssm_out.unwrap()], s.xq.p(), s.xd.p(), s.out.p(), false)?;
        Ok(())
    }

    /// The MoE block (with its mixer and the residual update) of layer l.
    fn moe_kernels(&self, g: &Gpu, k: &Kern, il: usize, l: &Layer) -> Result<()> {
        let (c, s) = (&self.cfg, &self.s);
        let d = c.d;
        self.mix(g, k, &l.hc_ffn, s.inj_f.p())?;
        let (f, nu) = (c.ff_exp, c.n_used);
        match self.gr.as_ref().and_then(|gr| gr.router.as_ref()) {
            // experiment q4graph: the router's dot products in parallel
            Some(lg) => {
                k.launch(g, "q4g_router_lg", (grid(c.n_exp + 1, 8), 1, 1), 256, 0, &[
                    A::P(s.mixed.p()), A::P(l.router), A::P(l.sh_gate_w), A::I(d as i32), A::I(c.n_exp as i32), A::P(lg.p()),
                ])?;
                k.launch(g, "q4g_router_topk", (1, 1, 1), 256, 0, &[A::P(lg.p()), A::I(c.n_exp as i32), A::I(nu as i32), A::P(s.ids.p()), A::P(s.wts.p()), A::P(s.shg.p())])?;
            }
            None => k.launch(g, "q4_router", (1, 1, 1), 256, 0, &[
                A::P(s.mixed.p()), A::P(l.router), A::P(l.sh_gate_w), A::I(d as i32), A::I(c.n_exp as i32), A::I(nu as i32), A::P(s.ids.p()), A::P(s.wts.p()),
                A::P(s.shg.p()),
            ])?,
        }
        self.hot_count(g, k, il, s.ids.p(), nu)?;
        self.gemv(g, k, &[l.sh_gate, l.sh_up], s.mq.p(), s.md.p(), s.gu_sh.p(), false)?;
        k.launch(g, "llm_silu_q8", (grid(c.ff_sh, 256), 1, 1), 256, 0, &[A::P(s.gu_sh.p()), A::I(c.ff_sh as i32), A::P(s.sq.p()), A::P(s.sd.p())])?;
        self.gemv(g, k, &[l.sh_down], s.sq.p(), s.sd.p(), s.ysh.p(), false)?;
        k.launch(g, "q4_moe_gu", (grid(2 * f, 4), nu as u32, 1), 128, 0, &[
            A::P(l.pg.p()), A::P(l.pu.p()), A::I(l.tg), A::I(l.tu), A::P(s.ids.p()), A::I(f as i32), A::I(d as i32), A::P(s.mq.p()), A::P(s.md.p()), A::P(s.gu.p()),
        ])?;
        k.launch(g, "llm_silu_q8", (grid(f, 256), nu as u32, 1), 256, 0, &[A::P(s.gu.p()), A::I(f as i32), A::P(s.fq.p()), A::P(s.fd.p())])?;
        k.launch(g, "q4_moe_down", (grid(d, 4), nu as u32, 1), 128, 0, &[
            A::P(l.pd.p()), A::I(l.td), A::P(s.ids.p()), A::I(d as i32), A::I(f as i32), A::P(s.fq.p()), A::P(s.fd.p()), A::P(s.y.p()),
        ])?;
        k.launch(g, "q4_moe_combine", (grid(d, 256), 1, 1), 256, 0, &[A::P(s.y.p()), A::P(s.wts.p()), A::I(nu as i32), A::P(s.ysh.p()), A::P(s.shg.p()), A::I(d as i32), A::P(s.out.p())])?;
        self.combine(g, k, s.inj_f.p())?;
        Ok(())
    }

    /// One token through the model: `toks` is the whole sequence so far (the n-gram rows read
    /// the token's predecessors), the token is toks[pos], its cache row pos. Leaves the next
    /// token's logits in s.logits. `dump`: per-layer residuals (host) for checks.
    pub fn step(&self, g: &Gpu, k: &Kern, toks: &[u32], pos: usize, mut dump: Option<&mut Vec<Vec<f32>>>) -> Result<()> {
        let c = &self.cfg;
        let s = &self.s;
        if pos >= self.cap {
            bail!("context full ({} positions)", self.cap);
        }
        if dump.is_none() {
            if let Some(gr) = &self.gr {
                return self.step_graph(g, k, gr, toks, pos);
            }
        }
        let (d, hc) = (c.d, c.hc);
        self.embed(g, toks[pos])?;
        let pos_i32 = pos as i32;
        g.upload_to(s.dpos.p(), &[pos_i32])?;
        let (part_m, part_l, part_o, nsp) = if let Some((pm, pl, po)) = &s.part {
            (pm.p(), pl.p(), po.p(), 32usize)
        } else {
            let gr = self.gr.as_ref().unwrap();
            (gr.part_m.p(), gr.part_l.p(), gr.part_o.p(), gr.nsp)
        };
        let (mut ir, mut ia) = (0usize, 0usize);
        for (il, l) in self.layers.iter().enumerate() {
            if let Some(p) = &l.ple {
                let e = self.ple_embed(toks, pos)?;
                g.upload_to(s.emb.p(), &e)?;
                k.launch(g, "q4_quant", (grid(e.len(), 256), 1, 1), 256, 0, &[A::P(s.emb.p()), A::I(e.len() as i32), A::P(s.mq.p()), A::P(s.md.p())])?;
                self.gemv(g, k, &[p.key, p.value], s.mq.p(), s.md.p(), s.ple_kv.p(), false)?;
                k.launch(g, "q4_ple", (hc as u32, 1, 1), 256, 0, &[
                    A::P(s.ple_kv.p()), A::P(s.res.p()), A::P(p.nk), A::P(p.nq), A::P(p.nc), A::P(p.cw), A::P(self.ple_hist.as_ref().unwrap().p()),
                    A::I(pos as i32), A::I(d as i32), A::I(hc as i32), A::F(c.eps),
                ])?;
            }
            self.mix(g, k, &l.hc_attn, s.inj_a.p())?;
            if l.recr {
                self.gdn_kernels(g, k, l, ir)?;
                ir += 1;
            } else {
                self.gemv(g, k, &[l.wq.unwrap()], s.mq.p(), s.md.p(), s.proj.p(), false)?;
                self.gemv(g, k, &[l.wk.unwrap(), l.wv.unwrap()], s.mq.p(), s.md.p(), s.kv.p(), false)?;
                let kvw = c.nkv * c.hd;
                let (kc, vc, kq, ks, vq, vs) = self.kv_ptrs(ia);
                k.launch(g, "q35_qk_rope_d", ((c.nh + c.nkv) as u32, 1, 1), c.hd as u32, 0, &[
                    A::P(s.proj.p()), A::P(s.kv.p()), A::P(s.kv.p().f32(kvw)), A::P(l.qn), A::P(l.kn), A::I(c.nh as i32), A::I(c.nkv as i32),
                    A::I(c.hd as i32), A::I(c.n_rot as i32), A::F(c.rope_base), A::F(c.eps), A::P(s.dpos.p()), A::P(s.qrot.p()),
                    A::I(self.kv_mode), A::P(kc), A::P(vc), A::P(kq), A::P(ks), A::P(vq), A::P(vs),
                ])?;
                k.launch(g, "q35_attn_dec_split_d", (c.nh as u32, nsp as u32, 1), c.hd as u32, 0, &[
                    A::P(s.qrot.p()), A::I(self.kv_mode), A::P(kc), A::P(vc), A::P(kq), A::P(ks), A::P(vq), A::P(vs),
                    A::P(s.dpos.p()), A::I(c.nkv as i32), A::I(c.hd as i32), A::I((c.nh / c.nkv) as i32),
                    A::F(1.0 / (c.hd as f32).sqrt()), A::P(part_m), A::P(part_l), A::P(part_o),
                ])?;
                k.launch(g, "q35_attn_merge_d", (c.nh as u32, 1, 1), c.hd as u32, 0, &[
                    A::P(part_m), A::P(part_l), A::P(part_o), A::I(nsp as i32), A::I(c.hd as i32), A::P(s.proj.p()), A::P(s.xq.p()), A::P(s.xd.p()),
                ])?;
                self.gemv(g, k, &[l.wo.unwrap()], s.xq.p(), s.xd.p(), s.out.p(), false)?;
                ia += 1;
            }
            self.combine(g, k, s.inj_a.p())?;

            self.moe_kernels(g, k, il, l)?;
            if let Some(dv) = dump.as_deref_mut() {
                dv.push(g.download::<f32>(s.res.p(), hc * d)?);
            }
            let _ = il;
        }
        // the final mixer is the output norm
        self.mix(g, k, &self.head, Ptr(0))?;
        self.gemv(g, k, &[self.output], s.mq.p(), s.md.p(), s.logits.p(), false)
    }

    /// Run `toks` at positions pos0.. (pos0 <= the tokens already folded in; going back
    /// replays from the start). `all`: every token's logits into all[i * n_out..].
    pub fn forward(&mut self, g: &Gpu, k: &Kern, toks: &[u32], pos0: usize, all: Option<Ptr>) -> Result<()> {
        if pos0 + toks.len() > self.cap {
            bail!("context full ({} positions)", self.cap);
        }
        if pos0 > self.seq.len() {
            bail!("position {pos0} skips tokens (only {} are in the states)", self.seq.len());
        }
        let mut seq = std::mem::take(&mut self.seq);
        let start = if pos0 < seq.len() || pos0 == 0 {
            // the recurrent states hold later tokens: start over
            self.reset(g)?;
            0
        } else {
            seq.len()
        };
        seq.truncate(pos0);
        seq.extend_from_slice(toks);
        let r = (|| {
            // LLMRS_Q4_DUMP=dir: every layer's residual and the logits per position (checks)
            let dump_dir = std::env::var_os("LLMRS_Q4_DUMP").map(PathBuf::from);
            if self.b.is_some() && dump_dir.is_none() {
                return self.forward_batched(g, k, &seq, start, pos0, all);
            }
            for p in start..seq.len() {
                let mut dv: Vec<Vec<f32>> = vec![];
                self.step(g, k, &seq, p, dump_dir.as_ref().map(|_| &mut dv))?;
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
            }
            Ok(())
        })();
        if r.is_err() {
            seq.clear();
        }
        let n = seq.len().saturating_sub(start);
        self.seq = seq;
        r?;
        self.hot_after(g, k, n)
    }

    /// Expert ids routed for the last token, per layer (testing).
    pub fn last_ids(&self, g: &Gpu) -> Result<Vec<i32>> { g.download::<i32>(self.s.ids.p(), self.cfg.n_used) }
}

/// The n-gram embedding rows of token i of `toks` from the table `data` (type `ty`), as f32.
pub(crate) fn ple_gather(cfg: &Cfg, ty: GType, data: &[u8], toks: &[u32], i: usize) -> Result<Vec<f32>> {
    let dim = cfg.ple_dim;
    let rows = cfg.ple_rows(toks, i);
    let mut out = vec![0f32; dim * rows.len()];
    for (h, &r) in rows.iter().enumerate() {
        let o = &mut out[h * dim..(h + 1) * dim];
        match ty {
            GType::IQ4NL => {
                let rb = dim / 32 * 18;
                deq_iq4nl(&data[r as usize * rb..(r as usize + 1) * rb], o);
            }
            GType::Q8_0 => {
                let rb = dim / 32 * 34;
                for (b, oo) in data[r as usize * rb..(r as usize + 1) * rb].chunks_exact(34).zip(o.chunks_exact_mut(32)) {
                    let dd = f16::from_le_bytes([b[0], b[1]]).to_f32();
                    for j in 0..32 {
                        oo[j] = dd * b[2 + j] as i8 as f32;
                    }
                }
            }
            GType::Q5_1 => {
                let rb = dim / 32 * 24;
                for (b, oo) in data[r as usize * rb..(r as usize + 1) * rb].chunks_exact(24).zip(o.chunks_exact_mut(32)) {
                    let dd = f16::from_le_bytes([b[0], b[1]]).to_f32();
                    let m = f16::from_le_bytes([b[2], b[3]]).to_f32();
                    let qh = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
                    for j in 0..16 {
                        let x0 = (b[8 + j] & 15) as u32 | (((qh >> j) & 1) << 4);
                        let x1 = (b[8 + j] >> 4) as u32 | (((qh >> (j + 16)) & 1) << 4);
                        oo[j] = dd * x0 as f32 + m;
                        oo[j + 16] = dd * x1 as f32 + m;
                    }
                }
            }
            o2 => bail!("n-gram table type {o2:?} not supported"),
        }
    }
    Ok(out)
}

pub fn path_of(p: &Path) -> PathBuf { p.to_path_buf() }
