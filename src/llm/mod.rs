//! Local LLM inference for GGUF text models (llama-family), pure Rust + NVRTC CUDA + cuBLAS.
//!
//! ```ignore
//! let mut llm = Llm::load(&gpu, path, &LoadOpts::default(), &mut |f| eprint!("\r{:.0}%", f * 100.0))?;
//! let prompt = llm.tokenize("### Instruction:\nSay hi.\n\n### Response:\n", true);
//! let (text, stats) = llm.generate(&gpu, &prompt, &SampleParams::default(), &mut |t| { print!("{t}"); true })?;
//! ```
//!
//! * `generate` keeps the KV cache of the previous call and reuses the longest common token
//!   prefix, so in a chat only the new turn is prefilled. Any other prompt simply recomputes
//!   from the first differing token. Side passes (summaries, mood JSON) are cheapest when they
//!   are the chat prompt + an instruction appended at the end.
//! * Tokenize the whole prompt text in one `tokenize` call: SentencePiece adds a leading space
//!   to each separately tokenized piece, so concatenating pieces' tokens is not the same text.
//! * VRAM (elastic): weights are kept quantized (Q4_K/Q5_K/Q6_K...) and every layer starts in
//!   VRAM; the KV cache (int8 by default, `KvType`) is allocated for what the conversation
//!   needs (256-token steps) and grows with it, keeping `LLMRS_HEADROOM_GB` (default 1.0)
//!   of NVML free memory. When the KV needs more room than is free, layers (spread through the
//!   stack) are demoted to pinned RAM and streamed over PCIe each forward (~4 ms per layer per
//!   token on PCIe 5); `reset_cache()` + the next `generate` shrink the cache and move them back.
//!   `info()` reports the current `host_layers` / `vram_bytes` after every `generate`.
//! * Speed (RTX 5080, 20B Q4_K_S): decode ~55-58 tok/s while all layers are in VRAM (CUDA
//!   graph, fused dp4a k-quant GEMVs at ~750 GB/s), prefill ~1200-1850 tok/s (fp16 dequant
//!   slabs + cuBLAS tensor cores, mma.sync flash attention).
//! * Kernels must stay free of divergent warp syncs: every `__shfl_*_sync(0xffffffff)` and
//!   `__syncthreads` in kernels_llm.cu is reached by all lanes/threads with uniform trip counts
//!   (a violation hangs the GPU until a driver reset).
//! * Adding an architecture: map its GGUF tensor names/hparams in `model.rs` (`Cfg::from_gguf`,
//!   `Model::load`); norms/rope variants are kernel flags (rope_mode 0 = llama pairs, 1 = neox).
pub mod exp;
pub mod formats;
pub mod models;
pub mod quant;
pub mod text;

#[path = "exp/slots.rs"]
mod slots;

pub use formats::{basalt, gguf};
pub use models::{dense as model, dflash2, qwen35, qwen4};
pub use quant::{gpu as quant_gpu, kern};
pub use text::{grammar, sampler, tokenizer};

use crate::gpu::Gpu;
use crate::bail;
use crate::err::Result;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// KV cache precision. `Auto` = fp16 when the full context fits in VRAM with all weights,
/// else int8. Q4 (4-bit, fp16 scale per 32) halves the cache again: long chats keep more
/// layers in VRAM (faster decode) at a small quality cost.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum KvType {
    #[default]
    Auto,
    F16,
    Q8,
    Q4,
}

#[derive(Clone, Debug, Default)]
pub struct LoadOpts {
    /// Context length in tokens; 0 = the model's training context (times rope_scale).
    pub ctx: usize,
    pub kv: KvType,
    /// Context extension factor (> 1 enables NTK-aware RoPE scaling), None = off.
    pub rope_scale: Option<f32>,
    /// a draft model: as little VRAM as possible (8-bit KV that only grows as the chat does,
    /// a small dequant slab), so the big model keeps its layers on the GPU
    pub lean: bool,
    /// llmrquant dynamic SwiGLU neuron skip fraction (0.0 = exact dense, 0.45 = default for .llmrq).
    pub sparse: Option<f32>,
}

#[derive(Clone, Debug)]
pub struct ModelInfo {
    pub name: String,
    pub arch: String,
    pub path: PathBuf,
    pub ctx_train: usize,
    /// Context the KV cache was allocated for.
    pub ctx: usize,
    pub vocab: usize,
    /// `tokenizer.chat_template` if the file has one (Jinja text, not rendered here).
    pub chat_template: Option<String>,
    pub bos: Option<u32>,
    pub eos: Vec<u32>,
    /// VRAM used by this model (weights + KV + scratch).
    pub vram_bytes: usize,
    /// "q4", "q8" or "f16"
    pub kv_type: String,
    /// Layers read from pinned RAM because they did not fit (0 = all in VRAM, fast).
    pub host_layers: usize,
    pub quant: String,
    pub n_params: u64,
}

#[derive(Clone, Debug)]
pub struct SampleParams {
    /// <= 0 = greedy
    pub temperature: f32,
    /// 0 = off
    pub top_k: usize,
    /// 1 = off
    pub top_p: f32,
    /// 0 = off
    pub min_p: f32,
    /// 1 = off
    pub typical_p: f32,
    /// 1 = off
    pub rep_penalty: f32,
    /// tokens looked back for rep/presence/frequency penalties (0 = whole context)
    pub rep_window: usize,
    pub presence: f32,
    pub frequency: f32,
    /// leave punctuation / whitespace / markup tokens ("*", quotes, newlines, ".") out of the
    /// repetition / presence / frequency penalties: a roleplay prompt is full of them, and
    /// penalising them breaks the *action* / "speech" markup and the paragraphs
    pub rep_skip_punct: bool,
    /// subtracted from the logit of the token just written when it is part of a word (not
    /// punctuation): stops stutters like "her eyes tw tw twinkle". 0 = off
    pub stutter: f32,
    /// quadratic sampling ("smoothing", as in KoboldCpp / text-generation-webui): after the
    /// temperature, logit -> max - k*f*d^2 + s*f*d^3 with d = logit - max, k = (3-curve)/2,
    /// s = (curve-1)/2. Near-ties stay close, the tail drops away. 0 = off
    pub smoothing: f32,
    pub smoothing_curve: f32,
    /// DRY: 0 = off
    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub dry_allowed_len: usize,
    /// tokens looked back by DRY (0 = whole context)
    pub dry_range: usize,
    pub dry_breakers: Vec<String>,
    pub logit_bias: Vec<(u32, f32)>,
    pub max_tokens: usize,
    /// u64::MAX = random
    pub seed: u64,
    /// stop strings (checked on the decoded text; not included in the output)
    pub stop: Vec<String>,
    /// stop at the model's EOS tokens
    pub stop_at_eos: bool,
    /// speculative decoding: up to this many tokens guessed ahead (from earlier text, see
    /// `draft_ngram`) and checked in ONE forward pass; 0 = off. The output is unchanged: every
    /// token is still sampled from the model, a guess only saves the pass when it matches.
    pub draft: usize,
    /// a draft model stops guessing when its top token is below this probability
    pub draft_min_p: f32,
    /// optional incremental JSON / JSON-Schema constraint for structured outputs
    pub json_constraint: Option<grammar::JsonConstraint>,
}

impl Default for SampleParams {
    fn default() -> Self {
        SampleParams {
            temperature: 0.8,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.05,
            typical_p: 1.0,
            rep_penalty: 1.05,
            rep_window: 1024,
            presence: 0.0,
            frequency: 0.0,
            rep_skip_punct: true,
            stutter: 8.0,
            smoothing: 0.0,
            smoothing_curve: 1.0,
            dry_multiplier: 0.8,
            dry_base: 1.75,
            dry_allowed_len: 2,
            dry_range: 0,
            // only line breaks and "Name:" end a match: with "*" or quotes as breakers a loop
            // like `Cross it out.* Cross it out.*` never counted as more than a few tokens
            dry_breakers: vec!["\n".into(), ":".into()],
            logit_bias: vec![],
            max_tokens: 512,
            seed: u64::MAX,
            stop: vec![],
            stop_at_eos: true,
            draft: 7,
            draft_min_p: 0.3,
            json_constraint: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum StopReason {
    Eos,
    Stop(String),
    MaxTokens,
    Cancelled,
    ContextFull,
}

#[derive(Clone, Debug)]
pub struct GenStats {
    pub prompt_tokens: usize,
    /// prompt tokens whose KV came from the previous call
    pub reused_tokens: usize,
    pub new_tokens: usize,
    pub prefill_tps: f32,
    pub decode_tps: f32,
    pub stop_reason: StopReason,
    pub prefill_ms: f32,
    pub decode_ms: f32,
    /// speculative decoding: forward passes run while generating, tokens guessed and accepted
    pub passes: usize,
    pub drafted: usize,
    pub accepted: usize,
}

/// Header-only scan result for model pickers.
#[derive(Clone, Debug)]
pub struct ModelEntry {
    pub path: PathBuf,
    pub name: String,
    pub arch: String,
    pub file_bytes: u64,
    pub ctx_train: usize,
    pub quant: String,
    pub n_params: u64,
    pub has_chat_template: bool,
    /// Some(reason) when the file cannot be loaded
    pub error: Option<String>,
}

pub struct Llm {
    info: ModelInfo,
    pub tok: tokenizer::Tokenizer,
    pub model: Backend,
    kern: kern::Kern,
    /// tokens whose K/V are in the cache, in order
    cache: Vec<u32>,
    /// reset_cache() was called: the next generate shrinks the KV cache and moves streamed
    /// layers back into VRAM
    compact: bool,
    /// a small model with the same vocabulary that guesses tokens ahead (speculative decoding)
    draft: Option<Box<Llm>>,
    /// optional native DFlash-2 parallel block-diffusion drafter
    dflash: Option<Box<dflash2::DFlash2>>,
    /// Host-RAM LRU checkpoints of recurrent states (token prefix -> serialized conv/ssm states).
    prefix_ckpts: Vec<(Vec<u32>, Vec<u8>)>,
    prefix_ckpt_cap: usize,
    next_ckpt_hints: Vec<usize>,
    /// CPU context-mixing drafter for tree speculation; persists across calls like the cache
    tree_drafter: exp::tree::Drafter,
    replay: Option<Vec<u32>>,
    /// `--exp slots`: other conversations' caches parked in host RAM
    slots: Option<slots::Slots>,
}

/// The engine behind an `Llm`: dense llama-family, Qwen3.5/3.8 hybrid dense, or Qwen4 hybrid MoE.
pub enum Backend {
    Dense(model::Model),
    Q35(qwen35::Qwen35),
    Q4(qwen4::Qwen4),
}

impl Backend {
    fn ctx(&self) -> usize {
        match self {
            Backend::Dense(m) => m.kv.ctx,
            Backend::Q35(q) => q.cap,
            Backend::Q4(q) => q.cap,
        }
    }
    fn cap(&self) -> usize {
        match self {
            Backend::Dense(m) => m.kv.cap,
            Backend::Q35(q) => q.cap,
            Backend::Q4(q) => q.cap,
        }
    }
    fn chunk(&self) -> usize {
        match self {
            Backend::Dense(m) => m.s.chunk,
            Backend::Q35(q) => q.prefill_chunk,
            Backend::Q4(q) => q.chunk(),
        }
    }
    fn logits_ptr(&self) -> crate::gpu::Ptr {
        match self {
            Backend::Dense(m) => m.s.logits.p(),
            Backend::Q35(q) => q.logits_ptr(),
            Backend::Q4(q) => q.logits_ptr(),
        }
    }
    fn n_out(&self) -> usize {
        match self {
            Backend::Dense(m) => m.output.n,
            Backend::Q35(q) => q.n_out(),
            Backend::Q4(q) => q.n_out(),
        }
    }
    fn fit(&mut self, g: &Gpu, want: usize, min: usize, keep: usize, compact: bool) -> Result<usize> {
        match self {
            Backend::Dense(m) => m.fit(g, want, min, keep, compact),
            Backend::Q35(q) => {
                let _ = (want, keep, compact);
                if min > q.cap {
                    bail!("context full ({} positions)", q.cap);
                }
                Ok(q.cap)
            }
            Backend::Q4(q) => {
                let _ = (want, keep, compact);
                if min > q.cap {
                    bail!("context full ({} positions)", q.cap);
                }
                Ok(q.cap)
            }
        }
    }
    fn host_layers(&self) -> usize {
        match self {
            Backend::Dense(m) => m.host_layers(),
            Backend::Q35(q) => q.host_layers,
            Backend::Q4(_) => 0,
        }
    }
    fn vram_bytes(&self) -> usize {
        match self {
            Backend::Dense(m) => m.vram_bytes(),
            Backend::Q35(q) => q.vram_bytes(),
            Backend::Q4(q) => q.vram_bytes(),
        }
    }
    fn forward(&mut self, g: &Gpu, k: &kern::Kern, toks: &[u32], pos0: usize, want_logits: bool, all: Option<crate::gpu::Ptr>) -> Result<()> {
        match self {
            Backend::Dense(m) => m.forward(g, k, toks, pos0, want_logits, all),
            Backend::Q35(q) => q.forward(g, k, toks, pos0, all),
            Backend::Q4(q) => q.forward(g, k, toks, pos0, all),
        }
    }
    fn decode(&mut self, g: &Gpu, k: &kern::Kern, t: u32, pos: usize) -> Result<()> {
        match self {
            Backend::Dense(m) => m.decode(g, k, t, pos),
            Backend::Q35(q) => q.forward(g, k, &[t], pos, None),
            Backend::Q4(q) => q.forward(g, k, &[t], pos, None),
        }
    }
    fn verify(&mut self, g: &Gpu, k: &kern::Kern, toks: &[u32], pos0: usize) -> Result<crate::gpu::Ptr> {
        match self {
            Backend::Dense(m) => m.verify(g, k, toks, pos0),
            Backend::Q35(q) => q.verify(g, k, toks, pos0),
            Backend::Q4(_) => {
                let _ = (g, k, toks, pos0);
                bail!("recurrent model: no speculative verify")
            }
        }
    }
    fn verify_tree(&mut self, g: &Gpu, k: &kern::Kern, toks: &[u32], parents: &[usize], pos0: usize) -> Result<crate::gpu::Ptr> {
        match self {
            Backend::Q35(q) => q.verify_tree(g, k, toks, parents, pos0),
            _ => self.verify(g, k, toks, pos0),
        }
    }
    fn commit_path(&mut self, g: &Gpu, k: &kern::Kern, path: &[usize]) -> Result<()> {
        match self {
            Backend::Q35(q) => q.commit_path(g, k, path),
            _ => Ok(()),
        }
    }
    /// Branching guesses need per-node states; other backends check a single chain.
    fn can_branch(&self) -> bool { matches!(self, Backend::Q35(_)) }
    fn can_verify(&self) -> bool {
        match self {
            Backend::Dense(_) => true,
            Backend::Q35(q) => q.can_verify(),
            Backend::Q4(_) => false,
        }
    }
    fn has_mtp(&self) -> bool {
        match self {
            Backend::Q35(q) => q.has_mtp(),
            Backend::Dense(_) | Backend::Q4(_) => false,
        }
    }
    fn propose_mtp(&mut self, g: &Gpu, k: &kern::Kern, last_tok: u32, n_draft: usize, eos: &[u32]) -> Result<Vec<u32>> {
        match self {
            Backend::Q35(q) => q.propose_mtp(g, k, last_tok, n_draft, eos),
            Backend::Dense(_) | Backend::Q4(_) => Ok(vec![]),
        }
    }
    fn commit_verify(&mut self, g: &Gpu, k: &kern::Kern, accepted: usize, verified: usize) -> Result<()> {
        match self {
            Backend::Dense(_) | Backend::Q4(_) => Ok(()),
            Backend::Q35(q) => q.commit_verify(g, k, accepted, verified),
        }
    }
    /// Recurrent models cannot drop the tail of their states outside speculative rollback.
    fn recurrent(&self) -> bool { matches!(self, Backend::Q35(_) | Backend::Q4(_)) }
    fn swa_ring(&self) -> usize {
        match self {
            Backend::Dense(m) => m.kv.swa_ring,
            _ => 0,
        }
    }
    fn swa_window(&self) -> usize {
        match self {
            Backend::Dense(m) => m.cfg.sliding_window,
            _ => 0,
        }
    }
    fn snapshot_recurrent_host(&self, g: &Gpu) -> Result<Vec<u8>> {
        match self {
            Backend::Q35(q) => q.snapshot_recurrent_host(g),
            Backend::Q4(q) => q.snapshot_recurrent_host(g),
            Backend::Dense(_) => Ok(vec![]),
        }
    }
    fn restore_recurrent_host(&mut self, g: &Gpu, data: &[u8], seq_prefix: &[u32]) -> Result<()> {
        match self {
            Backend::Q35(q) => q.restore_recurrent_host(g, data, seq_prefix),
            Backend::Q4(q) => q.restore_recurrent_host(g, data, seq_prefix),
            Backend::Dense(_) => Ok(()),
        }
    }
    /// Multi-conversation `slots`: attention K/V bytes per cached token, for backends that can park their cache
    fn kv_token_bytes(&self) -> Option<usize> {
        match self {
            Backend::Q35(q) => Some(q.kv_token_bytes()),
            Backend::Q4(q) => Some(q.kv_token_bytes()),
            Backend::Dense(_) => None,
        }
    }
    fn kv_save(&self, g: &Gpu, n: usize) -> Result<Vec<u8>> {
        match self {
            Backend::Q35(q) => q.kv_save(g, n),
            Backend::Q4(q) => q.kv_save(g, n),
            Backend::Dense(_) => bail!("this model cannot park its cache"),
        }
    }
    fn kv_load(&self, g: &Gpu, blob: &[u8], total: usize, n: usize) -> Result<()> {
        match self {
            Backend::Q35(q) => q.kv_load(g, blob, total, n),
            Backend::Q4(q) => q.kv_load(g, blob, total, n),
            Backend::Dense(_) => bail!("this model cannot park its cache"),
        }
    }
    fn last_hidden(&self, g: &Gpu, last_chunk_len: usize) -> Result<Vec<f32>> {
        match self {
            Backend::Dense(m) => m.last_hidden(g, last_chunk_len),
            Backend::Q35(q) => q.last_hidden(g, last_chunk_len),
            Backend::Q4(q) => q.last_hidden(g),
        }
    }
}

fn default_prefix_ckpt_cap() -> usize {
    std::env::var("LLMRS_PREFIX_CACHE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6)
}

impl Llm {
    pub fn load(g: &Gpu, path: &Path, opts: &LoadOpts, progress: &mut dyn FnMut(f32)) -> Result<Llm> {
        if basalt::BasaltFile::is_basalt(path) {
            return Self::load_basalt(g, path, opts, progress);
        }
        if qwen35::is_qwen35(path) {
            return Self::load_qwen35(g, path, opts, progress);
        }
        if qwen4::Shards::is_qwen4(path) {
            return Self::load_qwen4(g, path, opts, progress);
        }
        let gg = gguf::Gguf::open(path, false)?;
        let cfg = model::Cfg::from_gguf(&gg, opts.rope_scale)?;
        let tok = tokenizer::Tokenizer::from_gguf(&gg)?;
        let scale = opts.rope_scale.filter(|&s| s > 1.0).unwrap_or(1.0);
        let ctx = if opts.ctx == 0 { (cfg.ctx_train as f32 * scale) as usize } else { opts.ctx };
        let ctx = ctx.max(64).div_ceil(64) * 64;
        let kern = kern::Kern::new(g)?;
        let name = gg.s("general.name").map(|s| s.to_string()).unwrap_or_else(|| path.file_stem().unwrap_or_default().to_string_lossy().into_owned());
        let info0 = (cfg.arch.clone(), cfg.ctx_train, tok.vocab(), gg.s("tokenizer.chat_template").map(|s| s.to_string()), gg.main_quant(), gg.n_params());
        let kv = if opts.lean && opts.kv == KvType::Auto { KvType::Q8 } else { opts.kv };
        let model = Backend::Dense(model::Model::load(g, &gg, cfg, ctx, kv, opts.lean, opts.sparse, progress)?);
        drop(gg);
        let (free, _) = g.mem_info();
        eprintln!("[llm] loaded: VRAM free now {:.2} GB{}", free as f64 / 1e9,
            if free < (1u64 << 30) as usize * 3 / 2 { " (below 1.5 GB: Windows may page VRAM and slow everything down)" } else { "" });
        let info = ModelInfo {
            name,
            arch: info0.0,
            path: path.to_path_buf(),
            ctx_train: info0.1,
            ctx,
            vocab: info0.2,
            chat_template: info0.3,
            bos: tok.bos,
            eos: tok.eos.clone(),
            vram_bytes: model.vram_bytes(),
            kv_type: match &model {
                Backend::Dense(m) if m.kv.q4 => "q4".into(),
                Backend::Dense(m) if m.kv.q8 => "q8".into(),
                _ => "f16".into(),
            },
            host_layers: model.host_layers(),
            quant: info0.4,
            n_params: info0.5,
        };
        Ok(Llm {
            info,
            tok,
            model,
            kern,
            cache: vec![],
            compact: false,
            draft: None,
            dflash: None,
            prefix_ckpts: vec![],
            prefix_ckpt_cap: 0,
            next_ckpt_hints: vec![],
            tree_drafter: exp::tree::Drafter::new(),
            replay: None,
            slots: slots::Slots::new(),
        })
    }

    /// Qwen3.5 / Qwen3.8 (`qwen35`): hybrid Gated DeltaNet + full attention (src/llm/qwen35.rs).
    fn load_qwen35(g: &Gpu, path: &Path, opts: &LoadOpts, progress: &mut dyn FnMut(f32)) -> Result<Llm> {
        let sh = qwen4::Shards::open(path)?;
        let gg = &sh.files[0];
        let tok = tokenizer::Tokenizer::from_gguf(gg)?;
        let ctx = if opts.ctx == 0 { 8192 } else { opts.ctx };
        let kern = kern::Kern::new(g)?;
        let name = gg.s("general.name").map(|s| s.to_string()).unwrap_or_else(|| path.file_stem().unwrap_or_default().to_string_lossy().into_owned());
        let template = gg.s("tokenizer.chat_template").map(|s| s.to_string());
        let quant = gg.main_quant();
        let n_params: u64 = sh.files.iter().map(|f| f.n_params()).sum();
        let ctx_train = gg.au("context_length").unwrap_or(262144) as usize;
        let q = qwen35::Qwen35::load(g, sh, ctx, opts.kv, opts.sparse, progress)?;
        if std::env::var_os("LLMRS_VERBOSE").is_some() {
            let (free, _) = g.mem_info();
            eprintln!("[llm] loaded: VRAM free now {:.2} GB", free as f64 / 1e9);
        }
        let info = ModelInfo {
            name,
            arch: "qwen35".into(),
            path: path.to_path_buf(),
            ctx_train,
            ctx: q.cap,
            vocab: tok.vocab(),
            chat_template: template,
            bos: tok.bos,
            eos: tok.eos.clone(),
            vram_bytes: q.vram_bytes(),
            kv_type: match q.kv_mode {
                2 => "q4".into(),
                1 => "q8".into(),
                _ => "f16".into(),
            },
            host_layers: q.host_layers,
            quant,
            n_params,
        };
        Ok(Llm {
            info,
            tok,
            model: Backend::Q35(q),
            kern,
            cache: vec![],
            compact: false,
            draft: None,
            dflash: None,
            prefix_ckpts: vec![],
            prefix_ckpt_cap: default_prefix_ckpt_cap(),
            next_ckpt_hints: vec![],
            tree_drafter: exp::tree::Drafter::new(),
            replay: None,
            slots: slots::Slots::new(),
        })
    }

    /// Native Basalt v2 (`.basalt`) NVFP4 loader.
    fn load_basalt(g: &Gpu, path: &Path, opts: &LoadOpts, progress: &mut dyn FnMut(f32)) -> Result<Llm> {
        let bf = basalt::BasaltFile::open(path)?;
        if bf.arch != "qwen35" {
            bail!("unsupported .basalt architecture '{}' (supported: qwen35)", bf.arch);
        }
        let tok = bf.tokenizer()?;
        let ctx = if opts.ctx == 0 { 8192 } else { opts.ctx };
        let kern = kern::Kern::new(g)?;
        let name = bf.name.clone();
        let template = bf.chat_template();
        let n_params = bf.total_params();
        let ctx_train = bf.au("context_length").unwrap_or(262144) as usize;
        let q = qwen35::Qwen35::load_basalt(g, bf, ctx, opts.kv, progress)?;
        if std::env::var_os("LLMRS_VERBOSE").is_some() {
            let (free, _) = g.mem_info();
            eprintln!("[llm] loaded: VRAM free now {:.2} GB", free as f64 / 1e9);
        }
        let info = ModelInfo {
            name,
            arch: "qwen35".into(),
            path: path.to_path_buf(),
            ctx_train,
            ctx: q.cap,
            vocab: tok.vocab(),
            chat_template: template,
            bos: tok.bos,
            eos: tok.eos.clone(),
            vram_bytes: q.vram_bytes(),
            kv_type: match q.kv_mode {
                2 => "q4".into(),
                1 => "q8".into(),
                _ => "f16".into(),
            },
            host_layers: q.host_layers,
            quant: "NVFP4".into(),
            n_params,
        };
        Ok(Llm {
            info,
            tok,
            model: Backend::Q35(q),
            kern,
            cache: vec![],
            compact: false,
            draft: None,
            dflash: None,
            prefix_ckpts: vec![],
            prefix_ckpt_cap: default_prefix_ckpt_cap(),
            next_ckpt_hints: vec![],
            tree_drafter: exp::tree::Drafter::new(),
            replay: None,
            slots: slots::Slots::new(),
        })
    }

    /// Qwen4 (qwen4exp): its own engine (src/llm/qwen4.rs); the context defaults to 8192.
    fn load_qwen4(g: &Gpu, path: &Path, opts: &LoadOpts, progress: &mut dyn FnMut(f32)) -> Result<Llm> {
        let sh = qwen4::Shards::open(path)?;
        let gg = &sh.files[0];
        let tok = tokenizer::Tokenizer::from_gguf(gg)?;
        let ctx = if opts.ctx == 0 { 8192 } else { opts.ctx };
        let kern = kern::Kern::new(g)?;
        let name = gg.s("general.name").map(|s| s.to_string()).unwrap_or_else(|| path.file_stem().unwrap_or_default().to_string_lossy().into_owned());
        let template = gg.s("tokenizer.chat_template").map(|s| s.to_string());
        let quant = gg.main_quant();
        let n_params: u64 = sh.files.iter().map(|f| f.n_params()).sum();
        let ctx_train = gg.au("context_length").unwrap_or(0) as usize;
        let q = qwen4::Qwen4::load(g, sh, ctx, opts.kv, progress)?;
        if std::env::var_os("LLMRS_VERBOSE").is_some() {
            let (free, _) = g.mem_info();
            eprintln!("[llm] loaded: VRAM free now {:.2} GB", free as f64 / 1e9);
        }
        let info = ModelInfo {
            name,
            arch: "qwen4exp".into(),
            path: path.to_path_buf(),
            ctx_train,
            ctx: q.cap,
            vocab: tok.vocab(),
            chat_template: template,
            bos: tok.bos,
            eos: tok.eos.clone(),
            vram_bytes: q.vram_bytes(),
            kv_type: match q.kv_mode {
                2 => "q4".into(),
                1 => "q8".into(),
                _ => "f16".into(),
            },
            host_layers: 0,
            quant,
            n_params,
        };
        Ok(Llm {
            info,
            tok,
            model: Backend::Q4(q),
            kern,
            cache: vec![],
            compact: false,
            draft: None,
            dflash: None,
            prefix_ckpts: vec![],
            prefix_ckpt_cap: default_prefix_ckpt_cap(),
            next_ckpt_hints: vec![],
            tree_drafter: exp::tree::Drafter::new(),
            replay: None,
            slots: slots::Slots::new(),
        })
    }

    pub fn info(&self) -> &ModelInfo { &self.info }

    /// Tokenize; special tokens written in the text (e.g. `<|im_start|>`) become single tokens.
    pub fn tokenize(&self, text: &str, add_bos: bool) -> Vec<u32> { self.tok.encode(text, add_bos && self.tok.add_bos) }

    pub fn count_tokens(&self, text: &str) -> usize { self.tok.encode(text, false).len() }

    pub fn detokenize(&self, ids: &[u32]) -> String { self.tok.decode(ids) }

    /// Forget the KV cache (next generate prefills everything). Call it when a new chat starts:
    /// the next `generate` also shrinks the KV allocation to what that chat needs and moves any
    /// layers that were streamed from RAM (long contexts) back into VRAM.
    pub fn reset_cache(&mut self) {
        self.cache.clear();
        if let Some(df) = &mut self.dflash {
            df.reset();
        }
        self.prefix_ckpts.clear();
        if let Some(s) = &mut self.slots {
            s.clear();
        }
        self.tree_drafter = exp::tree::Drafter::new();
        self.next_ckpt_hints.clear();
        self.compact = true;
    }

    /// Optional token boundaries (e.g. end of system prompt, start of final assistant turn)
    /// where the next prefill should snapshot recurrent states into host RAM.
    pub fn set_next_checkpoints(&mut self, offsets: &[usize]) {
        self.next_ckpt_hints.clear();
        self.next_ckpt_hints.extend_from_slice(offsets);
    }

    fn save_prefix_ckpt(&mut self, g: &Gpu) -> Result<()> {
        if self.prefix_ckpt_cap == 0 || self.cache.is_empty() {
            return Ok(());
        }
        if let Some(idx) = self.prefix_ckpts.iter().position(|(t, _)| t == &self.cache) {
            let entry = self.prefix_ckpts.remove(idx);
            self.prefix_ckpts.push(entry);
            return Ok(());
        }
        let bytes = self.model.snapshot_recurrent_host(g)?;
        while self.prefix_ckpts.len() >= self.prefix_ckpt_cap {
            self.prefix_ckpts.remove(0);
        }
        self.prefix_ckpts.push((self.cache.clone(), bytes));
        Ok(())
    }

    /// Make the KV cache hold at least `min` positions (aiming for `want`); keeps the cached
    /// prefix `keep`. May demote/promote layers; refreshes `info.host_layers` / `vram_bytes`.
    fn fit(&mut self, g: &Gpu, want: usize, min: usize, keep: usize) -> Result<usize> {
        let compact = self.compact || keep == 0;
        let r = self.model.fit(g, want, min, keep, compact);
        if r.is_ok() {
            self.compact = false;
        } else {
            self.cache.truncate(keep.min(self.model.cap()));
        }
        self.info.host_layers = self.model.host_layers();
        self.info.vram_bytes = self.model.vram_bytes();
        r
    }

    /// Tokens currently held in the KV cache.
    pub fn cached_tokens(&self) -> &[u32] { &self.cache }

    pub fn free(self, g: &Gpu) {
        let _ = g.sync();
        drop(self);
        let _ = g.trim();
    }

    /// Bring the cache to exactly `prompt` and return (reused tokens, prefill seconds).
    /// Logits of the last prompt token are left in the model's logits buffer.
    fn prefill(&mut self, g: &Gpu, prompt: &[u32], want: usize) -> Result<(usize, f32)> {
        let hints = std::mem::take(&mut self.next_ckpt_hints);
        if self.slots.is_some() {
            // --exp slots: park this conversation / bring back the one `prompt` continues
            slots::switch(self, g, prompt)?;
        }
        let mut live_common = self.cache.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        if live_common == prompt.len() {
            live_common -= 1; // recompute the last token to get its logits
        }
        let mut common = live_common;
        let swa_ring = self.model.swa_ring();
        if swa_ring > 0
            && self.cache.len() > swa_ring
            && self.cache.len().saturating_sub(common) > swa_ring.saturating_sub(self.model.swa_window())
        {
            common = 0;
        }
        if let Some(df) = self.dflash.as_mut() {
            let sw = df.cfg.sliding_window;
            if common < df.ctx_pos && df.ctx_pos > sw {
                common = 0;
                df.reset();
            } else if common < df.ctx_pos {
                df.ctx_pos = common;
            }
        }
        if self.model.recurrent() && common < self.cache.len() {
            // Try restoring the longest host-RAM recurrent checkpoint <= live_common.
            // Because ckpt_len <= live_common, full-attention KV positions 0..ckpt_len in VRAM
            // are still identical and untouched.
            let best_idx = self
                .prefix_ckpts
                .iter()
                .enumerate()
                .filter(|(_, (toks, _))| {
                    !toks.is_empty()
                        && toks.len() <= live_common
                        && toks.len() < prompt.len()
                        && prompt.starts_with(toks)
                })
                .max_by_key(|(_, (toks, _))| toks.len())
                .map(|(i, _)| i);
            if let Some(idx) = best_idx {
                let entry = self.prefix_ckpts.remove(idx);
                let restored_len = entry.0.len();
                self.model.restore_recurrent_host(g, &entry.1, &entry.0)?;
                self.prefix_ckpts.push(entry); // mark MRU
                common = restored_len;
            } else {
                common = 0;
            }
        }
        self.cache.truncate(common);
        let t0 = Instant::now();
        self.fit(g, want.max(prompt.len() + 1), prompt.len() + 1, common)?;

        // Target checkpoint positions in (common..prompt.len()) for recurrent models.
        let mut targets: Vec<usize> = Vec::new();
        if self.model.recurrent() && self.prefix_ckpt_cap > 0 {
            for &h in &hints {
                if h > common && h < prompt.len() {
                    targets.push(h);
                }
            }
            if prompt.len() >= 1536 {
                let mut k = ((common / 1024) + 1) * 1024;
                while k + 128 < prompt.len() {
                    targets.push(k);
                    k += 1024;
                }
            }
            targets.sort_unstable();
            targets.dedup();
        }
        let mut t_idx = 0usize;

        let chunk = self.model.chunk();
        let df_sw = self.dflash.as_ref().map_or(0, |d| d.cfg.sliding_window);
        let df_cap_max = self.dflash.as_ref().map_or(0, |d| d.cap_max());
        let df_start = prompt.len().saturating_sub(df_sw);
        let mut pos = common;
        while pos < prompt.len() {
            while t_idx < targets.len() && targets[t_idx] <= pos {
                t_idx += 1;
            }
            let stop_at = targets.get(t_idx).copied().unwrap_or(prompt.len());
            let mut n = chunk.min(stop_at - pos);
            let need_df = self.dflash.is_some() && pos + n > df_start;
            if need_df && pos < df_start {
                n = df_start - pos;
            } else if need_df && df_cap_max > 0 {
                n = n.min(df_cap_max);
            }
            let last = pos + n == prompt.len();
            let do_cap = self.dflash.is_some() && pos >= df_start;
            let fwd_res = if do_cap {
                if let (Backend::Dense(m), Some(df)) = (&mut self.model, self.dflash.as_mut()) {
                    let r = m.forward_cap(
                        g,
                        &self.kern,
                        &prompt[pos..pos + n],
                        pos,
                        last,
                        None,
                        Some((&df.cfg.target_layer_ids, df.cap_buf.p())),
                    );
                    if r.is_ok() {
                        df.ingest_context(g, &self.kern, n, pos)?;
                    }
                    r
                } else {
                    self.model.forward(g, &self.kern, &prompt[pos..pos + n], pos, last, None)
                }
            } else {
                self.model.forward(g, &self.kern, &prompt[pos..pos + n], pos, last, None)
            };
            if let Err(e) = fwd_res {
                self.cache.clear();
                if let Some(df) = &mut self.dflash {
                    df.reset();
                }
                return Err(e);
            }
            self.cache.extend_from_slice(&prompt[pos..pos + n]);
            pos += n;
            if t_idx < targets.len() && pos == targets[t_idx] {
                let _ = self.save_prefix_ckpt(g);
                t_idx += 1;
            }
        }
        g.sync()?;
        Ok((common, t0.elapsed().as_secs_f32()))
    }

    fn logits(&self, g: &Gpu) -> Result<Vec<f32>> { g.download::<f32>(self.model.logits_ptr(), self.info.vocab.min(self.model.n_out())) }

    /// Compute an L2-normalized embedding vector from the final hidden state of `text`.
    /// Returns `(embedding, token_count)`.
    pub fn embed(&mut self, g: &Gpu, text: &str) -> Result<(Vec<f32>, usize)> {
        let mut toks = self.tokenize(text, true);
        if toks.is_empty() {
            if let Some(bos) = self.tok.bos {
                toks.push(bos);
            } else {
                toks.push(0);
            }
        }
        let max_ctx = self.model.ctx().saturating_sub(1).max(1);
        if toks.len() > max_ctx {
            toks.truncate(max_ctx);
        }
        let n = toks.len();
        self.reset_cache();
        self.fit(g, n + 1, n + 1, 0)?;
        let chunk = self.model.chunk();
        let mut pos = 0usize;
        let mut last_m = 1usize;
        while pos < n {
            let m = chunk.min(n - pos);
            self.model.forward(g, &self.kern, &toks[pos..pos + m], pos, false, None)?;
            pos += m;
            last_m = m;
        }
        g.sync()?;
        let mut v = self.model.last_hidden(g, last_m)?;
        let norm: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        if norm > 1e-12 {
            let inv = (1.0 / norm) as f32;
            for x in &mut v {
                *x *= inv;
            }
        }
        Ok((v, n))
    }

    /// Generate a continuation of `prompt` (token ids, normally starting with BOS). `on_text`
    /// receives the text as it streams (UTF-8 safe, stop strings held back); return false to
    /// cancel. Returns the full generated text (without the stop string) and stats.
    ///
    /// Speculative decoding (`p.draft` > 0): tokens are guessed ahead from the text so far and
    /// the model checks the last token plus the guesses in one pass (the weights, and layers
    /// streamed from RAM, are read once for all of them). Each position is then sampled from the
    /// model's own logits in order; a guess counts only if it equals that sample, so the text is
    /// exactly what plain decoding with the same sampler would give.
    pub fn generate(&mut self, g: &Gpu, prompt: &[u32], p: &SampleParams, on_text: &mut dyn FnMut(&str) -> bool) -> Result<(String, GenStats)> {
        // benchmarking: LLMRS_REPLAY=FILE (token ids) makes every pick that token, so drafters and pass
        // costs can be compared on identical text; LLMRS_SAVE_IDS=FILE writes the reply's ids
        self.replay = std::env::var_os("LLMRS_REPLAY")
            .and_then(|f| std::fs::read_to_string(f).ok())
            .map(|s| s.split_whitespace().filter_map(|x| x.parse().ok()).collect());
        let r = self.generate_inner(g, prompt, p, on_text);
        if let (Some(f), Ok(_)) = (std::env::var_os("LLMRS_SAVE_IDS"), &r) {
            let ids: Vec<String> = self.cache.iter().skip(prompt.len()).map(|t| t.to_string()).collect();
            let _ = std::fs::write(f, ids.join(" "));
        }
        r
    }

    fn generate_inner(&mut self, g: &Gpu, prompt: &[u32], p: &SampleParams, on_text: &mut dyn FnMut(&str) -> bool) -> Result<(String, GenStats)> {
        let tree = self.draft.is_none()
            && p.draft > 0
            && p.json_constraint.is_none()
            && self.model.can_branch()
            && self.model.can_verify()
            && !self.model.has_mtp()
            && exp::on("tree")
            && std::env::var_os("LLMRS_TRACE").is_none();
        if tree {
            return self.generate_tree(g, prompt, p, on_text);
        }
        let mut dm = self.draft.take();
        let r = self.generate_with(g, prompt, p, on_text, dm.as_deref_mut());
        self.draft = dm;
        r
    }

    /// Use `d` (a small model with the same vocabulary) to guess tokens ahead; it should be loaded
    /// with the same context size. Without one, guesses come from earlier text (`draft_ngram`).
    pub fn set_draft(&mut self, d: Llm) -> Result<()> {
        if d.tok.vocab() != self.tok.vocab() {
            bail!("draft model vocabulary ({}) differs from the model's ({})", d.tok.vocab(), self.tok.vocab());
        }
        self.draft = Some(Box::new(d));
        Ok(())
    }

    /// Attach a DFlash-2 parallel block-diffusion drafter to a dense model.
    pub fn set_dflash(&mut self, df: dflash2::DFlash2) -> Result<()> {
        let Backend::Dense(m) = &self.model else {
            bail!("DFlash-2 is only supported on dense models");
        };
        if df.cfg.d != m.cfg.d {
            bail!("DFlash-2 hidden_size ({}) != model hidden_size ({})", df.cfg.d, m.cfg.d);
        }
        if df.cfg.vocab != self.info.vocab {
            bail!("DFlash-2 vocab ({}) != model vocab ({})", df.cfg.vocab, self.info.vocab);
        }
        self.dflash = Some(Box::new(df));
        Ok(())
    }

    pub fn has_draft(&self) -> bool { self.draft.is_some() || self.dflash.is_some() }

    /// As a draft model: greedy guesses for the tokens after `all`, up to `k`, stopping early
    /// when the model is unsure (top probability below `min_p`). Its cache follows `all`, so
    /// each call only runs what is new.
    pub fn propose(&mut self, g: &Gpu, all: &[u32], k: usize, min_p: f32) -> Result<Vec<u32>> {
        if k == 0 || all.len() + k + 1 >= self.model.ctx() {
            return Ok(vec![]);
        }
        self.prefill(g, all, all.len() + k + 256)?;
        let mut out = Vec::with_capacity(k);
        loop {
            let lg = self.logits(g)?;
            let (mut best, mut mx) = (0usize, f32::MIN);
            for (i, &v) in lg.iter().enumerate() {
                if v > mx {
                    mx = v;
                    best = i;
                }
            }
            let z: f32 = lg.iter().map(|&v| (v - mx).exp()).sum();
            let t = best as u32;
            if 1.0 / z < min_p || self.tok.eos.contains(&t) {
                break;
            }
            out.push(t);
            if out.len() >= k {
                break;
            }
            let pos = self.cache.len();
            if pos + 1 > self.model.cap() && self.fit(g, pos + k + 256, pos + 1, pos).is_err() {
                break;
            }
            self.model.decode(g, &self.kern, t, pos)?;
            self.cache.push(t);
        }
        Ok(out)
    }

    fn generate_with(&mut self, g: &Gpu, prompt: &[u32], p: &SampleParams, on_text: &mut dyn FnMut(&str) -> bool, mut dm: Option<&mut Llm>) -> Result<(String, GenStats)> {
        if prompt.is_empty() {
            bail!("empty prompt");
        }
        let ctx = self.model.ctx();
        let mut st = GenStats {
            prompt_tokens: prompt.len(), reused_tokens: 0, new_tokens: 0, prefill_tps: 0.0, decode_tps: 0.0,
            stop_reason: StopReason::MaxTokens, prefill_ms: 0.0, decode_ms: 0.0, passes: 0, drafted: 0, accepted: 0,
        };
        if prompt.len() >= ctx {
            st.stop_reason = StopReason::ContextFull;
            return Ok((String::new(), st));
        }
        let (reused, secs) = self.prefill(g, prompt, prompt.len() + p.max_tokens.min(256))?;
        st.reused_tokens = reused;
        st.prefill_ms = secs * 1e3;
        st.prefill_tps = (prompt.len() - reused) as f32 / secs.max(1e-6);

        let vocab = self.info.vocab.min(self.model.n_out());
        let ldo = self.model.n_out();
        let mut sampler = {
            let tok = &self.tok;
            sampler::Sampler::new(p, self.info.vocab, &|id| tok.piece(id).to_vec())
        };
        let mut all: Vec<u32> = prompt.to_vec();
        let mut out = Emitter::new(p);
        let t0 = Instant::now();
        let mut rows: Vec<f32> = Vec::new();
        let mut fast_rows: Vec<u32> = Vec::new();
        let mut n_rows = 1usize;
        let mut draft: Vec<u32> = vec![];
        let mut pending_verify = 0usize;
        let mut pending_df_pos: Option<usize> = None;
        let mut jc = p.json_constraint.clone();
        let pure_greedy = p.temperature <= 0.0
            && p.rep_penalty == 1.0
            && p.presence == 0.0
            && p.frequency == 0.0
            && p.dry_multiplier == 0.0
            && p.stutter == 0.0
            && p.logit_bias.is_empty()
            && jc.is_none() && std::env::var_os("LLMRS_TRACE").is_none();
        let mut trace = std::env::var_os("LLMRS_TRACE").and_then(|p| std::fs::File::create(p).ok());
        if let Some(f) = trace.as_mut() {
            use std::io::Write;
            let _ = writeln!(f, "{}", prompt.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" "));
        }
        let d_arg = if pure_greedy { Some(g.alloc(4)?) } else { None };
        let d_top16_ver = if pure_greedy && self.dflash.is_some() { Some(g.alloc(16 * 32 * 4)?) } else { None };
        let mut fast_tok: Option<u32> = if let Some(ref db) = d_arg {
            Some(self.argmax_gpu(g, db.p(), vocab)?)
        } else {
            rows = self.logits(g)?;
            None
        };
        'generate: loop {
            let mut last = None;
            let mut accepted_drafts = 0usize;
            for i in 0..n_rows {
                if st.new_tokens >= p.max_tokens {
                    st.stop_reason = StopReason::MaxTokens;
                    if pending_verify > 0 {
                        let _ = self.model.commit_verify(g, &self.kern, 1 + accepted_drafts, pending_verify);
                    }
                    if let (Some(p0), Some(df)) = (pending_df_pos.take(), self.dflash.as_mut()) {
                        let _ = df.ingest_context(g, &self.kern, 1 + accepted_drafts, p0);
                    }
                    break 'generate;
                }
                let forced = self.replay.as_ref().map(|r| r.get(st.new_tokens).copied());
                if let Some(None) = forced {
                    st.stop_reason = StopReason::MaxTokens;
                    if pending_verify > 0 {
                        let _ = self.model.commit_verify(g, &self.kern, 1 + accepted_drafts, pending_verify);
                    }
                    if let (Some(p0), Some(df)) = (pending_df_pos.take(), self.dflash.as_mut()) {
                        let _ = df.ingest_context(g, &self.kern, 1 + accepted_drafts, p0);
                    }
                    break 'generate;
                }
                let t = if let Some(Some(f)) = forced {
                    fast_tok = None;
                    f
                } else if let Some(ft) = fast_tok.take() {
                    ft
                } else if !fast_rows.is_empty() {
                    fast_rows[i]
                } else {
                    let row = &mut rows[i * ldo..i * ldo + vocab];
                    if let Some(ref c) = jc {
                        let tok = &self.tok;
                        grammar::mask_logits_for_json(row, c, &tok.eos, &|id| tok.piece(id), &|id| tok.is_control(id));
                    }
                    sampler.sample(row, &all, p)
                };
                if p.stop_at_eos && self.tok.eos.contains(&t) {
                    st.stop_reason = StopReason::Eos;
                    if pending_verify > 0 {
                        let _ = self.model.commit_verify(g, &self.kern, 1 + accepted_drafts, pending_verify);
                    }
                    if let (Some(p0), Some(df)) = (pending_df_pos.take(), self.dflash.as_mut()) {
                        let _ = df.ingest_context(g, &self.kern, 1 + accepted_drafts, p0);
                    }
                    break 'generate;
                }
                if let Some(ref mut c) = jc {
                    c.feed_bytes(self.tok.piece(t));
                }
                if let (Some(f), false) = (trace.as_mut(), rows.is_empty()) {
                    use std::io::Write;
                    let row = &rows[i * ldo..i * ldo + vocab];
                    let mut ix: Vec<u32> = (0..vocab as u32).collect();
                    ix.select_nth_unstable_by(8, |a, b| row[*b as usize].total_cmp(&row[*a as usize]));
                    ix.truncate(8);
                    ix.sort_by(|a, b| row[*b as usize].total_cmp(&row[*a as usize]));
                    let mx = row[ix[0] as usize];
                    let z: f32 = row.iter().map(|&v| (v - mx).exp()).sum();
                    let _ = write!(f, "{t}");
                    for j in &ix {
                        let _ = write!(f, " {}:{:.4}", j, (row[*j as usize] - mx).exp() / z);
                    }
                    let _ = writeln!(f);
                }
                all.push(t);
                st.new_tokens += 1;
                if let Some(r) = out.push(self.tok.piece(t), p, on_text) {
                    st.stop_reason = r;
                    if pending_verify > 0 {
                        let _ = self.model.commit_verify(g, &self.kern, 1 + accepted_drafts, pending_verify);
                    }
                    if let (Some(p0), Some(df)) = (pending_df_pos.take(), self.dflash.as_mut()) {
                        let _ = df.ingest_context(g, &self.kern, 1 + accepted_drafts, p0);
                    }
                    break 'generate;
                }
                if i < draft.len() && draft[i] == t {
                    st.accepted += 1;
                    accepted_drafts += 1;
                    self.cache.push(t);
                    continue;
                }
                last = Some(t);
                break;
            }
            fast_rows.clear();
            if pending_verify > 0 {
                self.model.commit_verify(g, &self.kern, 1 + accepted_drafts, pending_verify)?;
                pending_verify = 0;
            }
            if let (Some(p0), Some(df)) = (pending_df_pos.take(), self.dflash.as_mut()) {
                df.ingest_context(g, &self.kern, 1 + accepted_drafts, p0)?;
            }
            let Some(t) = last else { unreachable!("every row ends in a mismatch or is the last row") };
            let pos = self.cache.len();
            if pos + 1 >= ctx {
                st.stop_reason = StopReason::ContextFull;
                break;
            }
            let room = ctx.saturating_sub(pos + 1).min(p.max_tokens.saturating_sub(st.new_tokens));
            let df_on = self.dflash.is_some();
            let mtp_on = self.model.has_mtp() && std::env::var_os("LLMRS_NO_MTP").is_none();
            let draft_budget = if df_on {
                let df_max = self.dflash.as_ref().unwrap().cfg.block_size.saturating_sub(1);
                if p.draft == 0 {
                    0
                } else if p.draft == 7 {
                    df_max
                } else {
                    p.draft.min(df_max)
                }
            } else if p.draft > 0 {
                p.draft
            } else if mtp_on {
                3
            } else {
                0
            };
            draft = if jc.is_none() && draft_budget > 0 && room > 1 && self.model.can_verify() {
                if df_on {
                    let k = draft_budget.min(room - 1);
                    if let (Backend::Dense(m), Some(df)) = (&self.model, self.dflash.as_mut()) {
                        df.propose(g, &self.kern, m, t, pos, k).unwrap_or_default()
                    } else {
                        vec![]
                    }
                } else {
                    let k = draft_budget.min(7).min(room - 1);
                    let mut d = if mtp_on && dm.is_none() {
                        self.model.propose_mtp(g, &self.kern, t, k.min(4), &self.tok.eos).unwrap_or_default()
                    } else {
                        match dm.as_deref_mut() {
                            Some(dr) => dr.propose(g, &all, k, p.draft_min_p).unwrap_or_default(),
                            None => vec![],
                        }
                    };
                    if d.is_empty() && p.draft > 0 {
                        let min_n = if self.model.recurrent() { 4 } else { 2 };
                        d = draft_suffix(&all, k, min_n);
                    }
                    d
                }
            } else {
                vec![]
            };
            let m = 1 + draft.len();
            if pos + m > self.model.cap() {
                let left = p.max_tokens.saturating_sub(st.new_tokens).min(1024);
                if self.fit(g, pos + m + left, pos + m, pos).is_err() {
                    if self.fit(g, pos + 1 + left, pos + 1, pos).is_err() {
                        st.stop_reason = StopReason::ContextFull;
                        break;
                    }
                    draft.clear();
                }
            }
            st.passes += 1;
            if draft.is_empty() {
                let res = if let (Backend::Dense(mdl), Some(df)) = (&mut self.model, self.dflash.as_mut()) {
                    let r = mdl.forward_cap_graph(g, &self.kern, &[t], pos, true, None, Some((&df.cfg.target_layer_ids, df.cap_buf.p())));
                    if r.is_ok() {
                        pending_df_pos = Some(pos);
                    }
                    r
                } else {
                    self.model.decode(g, &self.kern, t, pos)
                };
                if let Err(e) = res {
                    self.cache.clear();
                    return Err(e);
                }
                if let Some(ref db) = d_arg {
                    fast_tok = Some(self.argmax_gpu(g, db.p(), vocab)?);
                } else {
                    rows = self.logits(g)?;
                }
            } else if self.dflash.is_some() {
                let mut toks = vec![t];
                toks.extend_from_slice(&draft);
                st.drafted += draft.len();
                let res = if let (Backend::Dense(mdl), Some(df)) = (&mut self.model, self.dflash.as_ref()) {
                    let vl = df.verify_logits.p();
                    mdl.forward_cap_graph(
                        g,
                        &self.kern,
                        &toks,
                        pos,
                        false,
                        Some(vl),
                        Some((&df.cfg.target_layer_ids, df.cap_buf.p())),
                    )?;
                    pending_df_pos = Some(pos);
                    if let Some(ref tb) = d_top16_ver {
                        self.kern.launch(g, "df2_top16", (toks.len() as u32, 1, 1), 512, 0, &[
                            crate::gpu::A::P(vl), crate::gpu::A::I(vocab as i32), crate::gpu::A::I(ldo as i32), crate::gpu::A::P(tb.p()),
                        ])?;
                        let raw = g.download::<u32>(tb.p(), toks.len() * 32)?;
                        fast_rows = (0..toks.len()).map(|r| raw[r * 32]).collect();
                        Ok(())
                    } else {
                        rows = g.download::<f32>(vl, toks.len() * ldo)?;
                        Ok(())
                    }
                } else {
                    bail!("dflash requires dense backend");
                };
                if let Err(e) = res {
                    self.cache.clear();
                    return Err(e);
                }
            } else {
                let mut toks = vec![t];
                toks.extend_from_slice(&draft);
                st.drafted += draft.len();
                pending_verify = toks.len();
                let r = self.model.verify(g, &self.kern, &toks, pos).and_then(|y| g.download::<f32>(y, toks.len() * ldo));
                match r {
                    Ok(v) => rows = v,
                    Err(e) => {
                        self.cache.clear();
                        return Err(e);
                    }
                }
            }
            self.cache.push(t);
            n_rows = 1 + draft.len();
        }
        let text = out.finish(st.stop_reason != StopReason::Cancelled, on_text);
        let ds = t0.elapsed().as_secs_f32();
        st.decode_ms = ds * 1e3;
        st.decode_tps = st.new_tokens as f32 / ds.max(1e-6);
        Ok((text, st))
    }

    /// Mean negative log-likelihood -> perplexity of `tokens` (from position 0, one window).
    pub fn perplexity(&mut self, g: &Gpu, tokens: &[u32]) -> Result<f32> {
        self.cache.clear();
        let n = tokens.len().min(self.model.ctx());
        self.fit(g, n, n, 0)?;
        let chunk = self.model.chunk();
        let v = self.model.n_out();
        let buf = g.alloc(chunk * v * 4)?;
        let mut nll = 0f64;
        let mut cnt = 0usize;
        let mut pos = 0;
        while pos < n {
            let m = chunk.min(n - pos);
            self.model.forward(g, &self.kern, &tokens[pos..pos + m], pos, false, Some(buf.p()))?;
            let lg = g.download::<f32>(buf.p(), m * v)?;
            for r in 0..m {
                let tgt = pos + r + 1;
                if tgt >= n {
                    break;
                }
                let row = &lg[r * v..(r + 1) * v];
                let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let lse = row.iter().map(|&x| ((x - mx) as f64).exp()).sum::<f64>().ln() + mx as f64;
                nll += lse - row[tokens[tgt] as usize] as f64;
                cnt += 1;
            }
            pos += m;
        }
        self.cache.clear();
        Ok((nll / cnt.max(1) as f64).exp() as f32)
    }

    /// Greedy next-token logits for a prompt (testing).
    pub fn logits_for(&mut self, g: &Gpu, prompt: &[u32]) -> Result<Vec<f32>> {
        self.prefill(g, prompt, prompt.len() + 1)?;
        self.logits(g)
    }

    /// The same logits through the decode kernels: prefill all but the last `k` tokens, then
    /// decode those one by one (testing: should match `logits_for`).
    pub fn logits_decoded(&mut self, g: &Gpu, prompt: &[u32], k: usize) -> Result<Vec<f32>> {
        let k = k.clamp(1, prompt.len() - 1);
        self.reset_cache();
        let n = prompt.len();
        self.prefill(g, &prompt[..n - k], n + 1)?;
        for &t in &prompt[n - k..] {
            let pos = self.cache.len();
            self.model.decode(g, &self.kern, t, pos)?;
            self.cache.push(t);
        }
        let l = self.logits(g)?;
        self.reset_cache();
        Ok(l)
    }

    /// Decode-kernel microbenchmark (stderr).
    pub fn bench_kernels(&self, g: &Gpu) -> Result<()> {
        match &self.model {
            Backend::Dense(m) => m.bench_kernels(g, &self.kern, 200),
            Backend::Q35(_) | Backend::Q4(_) => Ok(()),
        }
    }

    fn argmax_gpu(&self, g: &Gpu, d_out: crate::gpu::Ptr, vocab: usize) -> Result<u32> {
        self.kern.launch(
            g,
            "llm_argmax",
            (1, 1, 1),
            512,
            0,
            &[crate::gpu::A::P(self.model.logits_ptr()), crate::gpu::A::I(vocab as i32), crate::gpu::A::P(d_out)],
        )?;
        Ok(g.download::<u32>(d_out, 1)?[0])
    }

    /// Cost of one speculative pass as a function of its width (stderr-free, prints a table).
    pub fn bench_spec(&mut self, g: &Gpu, prompt: &[u32]) -> Result<()> {
        if !self.model.can_verify() {
            bail!("speculative verification is not available for this model / VRAM");
        }
        self.cache.clear();
        self.prefill(g, prompt, prompt.len() + 512)?;
        let reps = 12usize;
        let t = prompt[prompt.len() / 2];
        let run = |me: &mut Self, m: usize| -> Result<f32> {
            let t0 = Instant::now();
            for _ in 0..reps {
                let pos = me.cache.len();
                if m == 1 {
                    me.model.decode(g, &me.kern, t, pos)?;
                } else {
                    me.model.verify(g, &me.kern, &vec![t; m], pos)?;
                    me.model.commit_verify(g, &me.kern, 1, m)?;
                }
                g.sync()?;
                me.cache.push(t);
            }
            Ok(t0.elapsed().as_secs_f32() * 1e3 / reps as f32)
        };
        run(self, 1)?;
        let base = run(self, 1)?;
        println!("width  1: {base:7.2} ms");
        for m in 2..=8 {
            run(self, m)?;
            let ms = run(self, m)?;
            println!("width {m:2}: {ms:7.2} ms  ({:.2}x one token)", ms / base);
        }
        Ok(())
    }

    /// Check tree verification against one-token decoding on this model: every node's logits, then
    /// the states after a side branch is committed.
    pub fn check_spec(&mut self, g: &Gpu, text: &[u32]) -> Result<()> {
        if !self.model.can_verify() || !self.model.can_branch() {
            bail!("tree verification is not available for this model / VRAM");
        }
        let n = text.len() - 8;
        self.cache.clear();
        self.prefill(g, &text[..n], text.len() + 16)?;
        let snap = self.model.snapshot_recurrent_host(g)?;
        // 0 - 1 - 2 - 3      and side branches 0 - 4 - 5 - 6, 4 - 7
        let parents = [0usize, 0, 1, 2, 0, 4, 5, 4];
        let mut toks: Vec<u32> = text[n..n + 8].to_vec();
        toks[4] = text[n / 2];
        toks[5] = text[n / 2 + 1];
        toks[6] = text[n / 2 + 2];
        toks[7] = text[n / 3];
        let v = self.model.n_out();
        let y = self.model.verify_tree(g, &self.kern, &toks, &parents, n)?;
        let tree = g.download::<f32>(y, 8 * v)?;
        self.model.commit_path(g, &self.kern, &[0, 4, 5])?;
        self.model.decode(g, &self.kern, text[7], n + 3)?;
        let after = g.download::<f32>(self.model.logits_ptr(), v)?;
        let report = |name: &str, a: &[f32], b: &[f32]| {
            let mse: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>() / v as f64;
            let mx = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            let same = sampler::argmax(a) == sampler::argmax(b);
            println!("{name:<28} rms diff {:.2e}   max {:.2e}   same top token: {same}", mse.sqrt(), mx);
        };
        // run-to-run noise of plain decoding (float atomics), the yardstick for the rest
        let mut reps = vec![];
        for _ in 0..2 {
            self.model.restore_recurrent_host(g, &snap, &text[..n])?;
            for d in 0..4 {
                self.model.decode(g, &self.kern, toks[d], n + d)?;
                reps.push(g.download::<f32>(self.model.logits_ptr(), v)?);
            }
        }
        for d in 0..4 {
            report(&format!("decode vs decode, step {d}"), &reps[d], &reps[4 + d]);
        }
        for path in [vec![0usize, 1, 2, 3], vec![0, 4, 5, 6], vec![0, 4, 7]] {
            self.model.restore_recurrent_host(g, &snap, &text[..n])?;
            for (d, &i) in path.iter().enumerate() {
                self.model.decode(g, &self.kern, toks[i], n + d)?;
                let l = g.download::<f32>(self.model.logits_ptr(), v)?;
                report(&format!("node {i} (path {:?})", &path[..=d]), &tree[i * v..(i + 1) * v], &l);
            }
        }
        self.model.restore_recurrent_host(g, &snap, &text[..n])?;
        for (d, &t) in [toks[0], toks[4], toks[5], text[7]].iter().enumerate() {
            self.model.decode(g, &self.kern, t, n + d)?;
            g.sync()?; // decode reuses one pinned staging buffer
        }
        report("next token after commit", &after, &g.download::<f32>(self.model.logits_ptr(), v)?);
        self.reset_cache();
        Ok(())
    }

    /// Experiment `mega`: logits of the megakernel against normal decoding from the same state
    /// (teacher-forced on `text`), with the decode-vs-decode noise as yardstick, then ms per token.
    pub fn check_mega(&mut self, g: &Gpu, text: &[u32]) -> Result<()> {
        self.check_exp(g, text, "mega")
    }

    /// Experiment `mega` or `fuse` against normal decoding (see check_mega).
    pub fn check_exp(&mut self, g: &Gpu, text: &[u32], which: &str) -> Result<()> {
        let n = text.len() - 64;
        self.cache.clear();
        self.prefill(g, &text[..n], text.len() + 16)?;
        let snap = self.model.snapshot_recurrent_host(g)?;
        let v = self.model.n_out();
        let run = |me: &mut Self, mega: bool, steps: usize| -> Result<(Vec<Vec<f32>>, f64)> {
            if let Backend::Q35(q) = &mut me.model {
                let ok = if which == "fuse" { q.set_fuse(mega) } else { q.set_mega(mega) };
                if !ok && mega {
                    bail!("experiment {which} is not available (run with --exp {which})");
                }
            }
            me.model.restore_recurrent_host(g, &snap, &text[..n])?;
            let mut out = vec![];
            let t = Instant::now();
            for d in 0..steps {
                me.model.decode(g, &me.kern, text[n + d], n + d)?;
                if d < 12 {
                    out.push(g.download::<f32>(me.model.logits_ptr(), v)?);
                } else {
                    g.sync()?;
                }
            }
            Ok((out, t.elapsed().as_secs_f64() * 1e3))
        };
        let report = |name: &str, a: &[f32], b: &[f32]| {
            let mse: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>() / v as f64;
            let mx = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            let same = sampler::argmax(a) == sampler::argmax(b);
            println!("{name:<26} rms diff {:.2e}   max {:.2e}   same top token: {same}", mse.sqrt(), mx);
        };
        let (a, _) = run(self, false, 12)?;
        let (b, _) = run(self, false, 12)?;
        let (m, _) = run(self, true, 12)?;
        for d in [0, 1, 5, 11] {
            report(&format!("decode vs decode, step {d}"), &a[d], &b[d]);
            report(&format!("{which} vs decode, step {d}"), &m[d], &a[d]);
        }
        if let Backend::Q35(q) = &mut self.model {
            if which == "mega" {
                q.set_mega(true);
                q.step(g, &self.kern, text[n], n, None)?;
                q.mega_prof_print(g, &self.kern)?;
            }
        }
        for _ in 0..2 {
            let (_, t0) = run(self, false, 64)?;
            let (_, t1) = run(self, true, 64)?;
            println!("64 tokens: normal {:.2} ms/token   {which} {:.2} ms/token", t0 / 64.0, t1 / 64.0);
        }
        if let Backend::Q35(q) = &mut self.model {
            if which == "fuse" { q.set_fuse(true); } else { q.set_mega(true); }
        }
        self.reset_cache();
        Ok(())
    }

    /// Timing helpers for benchmarks: prefill `n` tokens from scratch, then decode `d` tokens greedily.
    pub fn bench(&mut self, g: &Gpu, prompt: &[u32], d: usize) -> Result<(f32, f32)> {
        self.cache.clear();
        let (_, ps) = self.prefill(g, prompt, prompt.len() + d)?;
        let vocab = self.info.vocab.min(self.model.n_out());
        let d_out = g.alloc(4)?;
        let t0 = Instant::now();
        for _ in 0..d {
            let t = self.argmax_gpu(g, d_out.p(), vocab)?;
            let pos = self.cache.len();
            if pos >= self.model.cap() {
                break;
            }
            self.model.decode(g, &self.kern, t, pos)?;
            self.cache.push(t);
        }
        g.sync()?;
        Ok((prompt.len() as f32 / ps, d as f32 / t0.elapsed().as_secs_f32()))
    }
}

fn floor_char(s: &str, mut i: usize) -> usize {
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Scan `dir` (recursively) for .gguf files, reading only headers.
pub fn scan_models(dir: &Path) -> Vec<ModelEntry> {
    let mut out = vec![];
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else {
            continue;
        };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().map_or(false, |x| {
                x.eq_ignore_ascii_case("gguf") || x.eq_ignore_ascii_case("llmrq") || x.eq_ignore_ascii_case("basalt")
            }) {
                out.push(scan_one(&p));
            }
        }
    }
    out.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    out
}

pub fn scan_one(p: &Path) -> ModelEntry {
    let stem = p.file_stem().unwrap_or_default().to_string_lossy().into_owned();
    if basalt::BasaltFile::is_basalt(p) {
        let file_bytes = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        return match basalt::BasaltFile::open(p) {
            Ok(bf) => {
                let mut error = None;
                if bf.arch != "qwen35" {
                    error = Some(format!("unsupported basalt arch '{}'", bf.arch));
                } else if let Err(e) = qwen35::Cfg::from_basalt(&bf) {
                    error = Some(e.to_string());
                }
                ModelEntry {
                    path: p.to_path_buf(),
                    name: bf.name.clone(),
                    ctx_train: bf.au("context_length").unwrap_or(0) as usize,
                    quant: "NVFP4".into(),
                    n_params: bf.total_params(),
                    has_chat_template: bf.chat_template().is_some(),
                    file_bytes,
                    arch: bf.arch,
                    error,
                }
            }
            Err(e) => ModelEntry {
                path: p.to_path_buf(),
                name: stem,
                ctx_train: 0,
                quant: "NVFP4".into(),
                n_params: 0,
                has_chat_template: false,
                file_bytes,
                arch: String::new(),
                error: Some(e.to_string()),
            },
        };
    }
    match gguf::Gguf::open(p, true) {
        Ok(g) => {
            let arch = g.arch();
            let mut error = None;
            if arch == "qwen35" {
                if let Err(e) = qwen35::Cfg::from_gguf(&g) {
                    error = Some(e.to_string());
                }
            } else if arch == "qwen4exp" {
                if let Err(e) = qwen4::Cfg::from_gguf(&g) {
                    error = Some(e.to_string());
                }
            } else if let Err(e) = model::Cfg::from_gguf(&g, None) {
                error = Some(e.to_string());
            } else {
                for t in &g.tensors {
                    if t.dims.len() == 2 {
                        if let Err(e) = model::gpu_format(t) {
                            error = Some(e.to_string());
                            break;
                        }
                    }
                }
            }
            ModelEntry {
                path: p.to_path_buf(),
                name: g.s("general.name").map(|s| s.to_string()).unwrap_or(stem),
                ctx_train: g.au("context_length").unwrap_or(0) as usize,
                quant: g.main_quant(),
                n_params: g.n_params(),
                has_chat_template: g.get("tokenizer.chat_template").is_some(),
                file_bytes: g.file_bytes,
                arch,
                error,
            }
        }
        Err(e) => ModelEntry {
            path: p.to_path_buf(), name: stem, arch: String::new(), file_bytes: 0, ctx_train: 0, quant: String::new(),
            n_params: 0, has_chat_template: false, error: Some(e.to_string()),
        },
    }
}

/// Suffix-lookup drafting: matches the longest suffix (12 down to `min_n` tokens) at the end of `all`
/// against earlier context and proposes its continuation with adaptive depth.
pub fn draft_suffix(all: &[u32], k: usize, min_n: usize) -> Vec<u32> {
    if k == 0 || all.len() <= min_n {
        return vec![];
    }
    let len = all.len();
    let max_n = 12usize.min(len - 1);
    for n in (min_n.max(2)..=max_n).rev() {
        let tail = &all[len - n..];
        let mut i = len - n;
        while i > 0 {
            i -= 1;
            if &all[i..i + n] == tail {
                let from = i + n;
                let cap = if n == 2 { k.min(3) } else { k };
                let to = (from + cap).min(len);
                if to > from {
                    return all[from..to].to_vec();
                }
            }
        }
    }
    vec![]
}

pub fn draft_ngram(all: &[u32], k: usize) -> Vec<u32> {
    draft_suffix(all, k, 2)
}

/// The streamed text of a reply: UTF-8 safe pieces, stop strings found and held back.
struct Emitter {
    utf: tokenizer::Utf8Stream,
    text: String,
    emitted: usize,
    max_stop: usize,
    done: Option<String>,
}

impl Emitter {
    fn new(p: &SampleParams) -> Emitter {
        Emitter { utf: Default::default(), text: String::new(), emitted: 0, max_stop: p.stop.iter().map(|s| s.len()).max().unwrap_or(0), done: None }
    }

    /// Adds a token's bytes; Some(reason) when the reply ends (a stop string, or cancelled).
    fn push(&mut self, piece: &[u8], p: &SampleParams, on_text: &mut dyn FnMut(&str) -> bool) -> Option<StopReason> {
        let piece = self.utf.push(piece);
        self.text.push_str(&piece);
        // stop strings
        let mut stop_hit: Option<(usize, String)> = None;
        if self.max_stop > 0 {
            let from = floor_char(&self.text, self.emitted.saturating_sub(self.max_stop));
            for s in &p.stop {
                if s.is_empty() {
                    continue;
                }
                if let Some(i) = self.text[from..].find(s.as_str()) {
                    let at = from + i;
                    if stop_hit.as_ref().map_or(true, |(a, _)| at < *a) {
                        stop_hit = Some((at, s.clone()));
                    }
                }
            }
        }
        if let Some((at, s)) = stop_hit {
            if at > self.emitted {
                on_text(&self.text[self.emitted..at]);
            }
            self.text.truncate(at);
            self.emitted = at;
            self.done = Some(self.text.clone());
            return Some(StopReason::Stop(s));
        }
        // hold back a suffix that could start a stop string
        let text = &self.text;
        let mut hold = 0;
        for s in &p.stop {
            for k in (1..s.len().min(text.len() + 1)).rev() {
                if k > hold && text.is_char_boundary(text.len() - k) && s.as_bytes().starts_with(&text.as_bytes()[text.len() - k..]) {
                    hold = k;
                    break;
                }
            }
        }
        let upto = floor_char(text, text.len() - hold);
        if upto > self.emitted {
            let ok = on_text(&self.text[self.emitted..upto]);
            self.emitted = upto;
            if !ok {
                return Some(StopReason::Cancelled);
            }
        }
        None
    }

    /// The whole reply; the rest of the text is streamed unless the reply was cancelled.
    fn finish(mut self, flush: bool, on_text: &mut dyn FnMut(&str) -> bool) -> String {
        if let Some(t) = self.done {
            return t;
        }
        self.text.push_str(&self.utf.flush());
        if flush && self.text.len() > self.emitted {
            on_text(&self.text[self.emitted..]);
        }
        self.text
    }
}

#[cfg(test)]
mod spec_tests {
    use super::draft_ngram;

    #[test]
    fn ngram_drafts() {
        // "a b c d | x y | a b c" -> guesses "d x y"
        let all = [1, 2, 3, 4, 9, 8, 1, 2, 3];
        assert_eq!(draft_ngram(&all, 3), vec![4, 9, 8]);
        assert_eq!(draft_ngram(&all, 1), vec![4]);
        assert!(draft_ngram(&[1, 2, 3, 4], 3).is_empty());
        assert!(draft_ngram(&all, 0).is_empty());
    }
}
