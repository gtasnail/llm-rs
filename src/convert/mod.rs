//! Pure-Rust HuggingFace Safetensors -> GGUF v3 streaming converter & quantizer.
//!
//! Currently supports Qwen3.5 / Qwen3.8 (`Qwen3_5ForConditionalGeneration`, `Qwen3_5ForCausalLM`,
//! `Qwen3_5TextModel`) with exact upstream `llama.cpp` metadata, tokenizer, V-head reordering,
//! shared-input merges, zero-centered RMSNorm offset, and mixed-precision K-quant recipes.
use crate::llm::gguf::GType;
use crate::llm::quant::quantize_tensor;
use crate::llm::quant_gpu::GpuQuant;
use crate::err::{Context, Result};
use crate::json::{self, Value};
use crate::sys::{bf16, f16, Mmap};
use crate::{anyhow, bail};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const GGUF_ALIGN: usize = 32;

pub mod basalt;
mod dflash2;
mod muse_glimmer;
mod qwen4;

pub(crate) struct Tok {
    pub tokens: Vec<String>,
    pub token_types: Vec<i32>,
    pub merges: Vec<String>,
    pub eos: u32,
    pub pad: u32,
    pub bos: Option<u32>,
    pub template: Option<String>,
}

/// Target quantization recipe (matches llama.cpp `LlamaFileType` values).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantRecipe {
    F32,
    F16,
    BF16,
    Q8_0,
    Q6K,
    Q5KM,
    Q4KM,
    Q4KS,
    Q4_0,
    /// llmrquant v1 (.llmrq): 4.25 bpw LQ4_64 + transposed neuron-major LQ4_64T ffn_down
    LLMRQ,
    /// llmrquant v2 (.llmrq): Hadamard-32 rotated 3.25 bpw LQ3_64 + LQ3_64T ffn_down (output head kept LQ4_64)
    LLMRQ3,
}

impl QuantRecipe {
    /// Standard HuggingFace release quant ladder (all natively runnable in llama.cpp & llm-rs).
    pub const ALL_HF: [QuantRecipe; 6] = [
        Self::Q4KS,
        Self::Q4KM,
        Self::Q5KM,
        Self::Q6K,
        Self::Q8_0,
        Self::BF16,
    ];

    pub fn parse_list(s: &str) -> Result<Vec<Self>> {
        let mut out = Vec::new();
        for tok in s.split(',') {
            let t = tok.trim();
            if t.is_empty() {
                continue;
            }
            if t.eq_ignore_ascii_case("all") {
                for r in Self::ALL_HF {
                    if !out.contains(&r) {
                        out.push(r);
                    }
                }
            } else {
                let r = Self::parse(t)?;
                if !out.contains(&r) {
                    out.push(r);
                }
            }
        }
        if out.is_empty() {
            bail!("no quantization recipes specified");
        }
        Ok(out)
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().replace('-', "_").as_str() {
            "f32" => Ok(Self::F32),
            "f16" => Ok(Self::F16),
            "bf16" => Ok(Self::BF16),
            "q8_0" => Ok(Self::Q8_0),
            "q6_k" | "q6k" => Ok(Self::Q6K),
            "q5_k_m" | "q5km" => Ok(Self::Q5KM),
            "q4_k_m" | "q4km" => Ok(Self::Q4KM),
            "q4_k_s" | "q4ks" => Ok(Self::Q4KS),
            "q4_0" => Ok(Self::Q4_0),
            "llmrq" | "llmrquant" => Ok(Self::LLMRQ),
            "llmrq3" | "llmrquant3" => Ok(Self::LLMRQ3),
            _ => bail!("unknown quant recipe '{s}' (supported: f32, f16, bf16, q8_0, q6_k, q5_k_m, q4_k_m, q4_k_s, q4_0, llmrq, llmrq3)"),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::Q8_0 => "Q8_0",
            Self::Q6K => "Q6_K",
            Self::Q5KM => "Q5_K_M",
            Self::Q4KM => "Q4_K_M",
            Self::Q4KS => "Q4_K_S",
            Self::Q4_0 => "Q4_0",
            Self::LLMRQ => "LLMRQ",
            Self::LLMRQ3 => "LLMRQ3",
        }
    }

    pub fn is_llmrq(self) -> bool { matches!(self, Self::LLMRQ | Self::LLMRQ3) }

    pub fn file_type_id(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q8_0 => 7,
            Self::Q4KS => 14,
            Self::Q4KM => 15,
            Self::Q5KM => 17,
            Self::Q6K => 18,
            Self::BF16 => 32,
            Self::LLMRQ => 100,
            Self::LLMRQ3 => 101,
        }
    }

    pub fn is_quantized(self) -> bool {
        !matches!(self, Self::F32 | Self::F16 | Self::BF16)
    }

    pub fn default_gtype(self) -> GType {
        match self {
            Self::F32 => GType::F32,
            Self::F16 => GType::F16,
            Self::BF16 => GType::BF16,
            Self::Q8_0 => GType::Q8_0,
            Self::Q6K => GType::Q6K,
            Self::Q5KM => GType::Q5K,
            Self::Q4KM | Self::Q4KS => GType::Q4K,
            Self::Q4_0 => GType::Q4_0,
            Self::LLMRQ => GType::LQ4_64,
            Self::LLMRQ3 => GType::LQ3_64,
        }
    }
}

pub struct ConvertOpts {
    pub input_dir: PathBuf,
    pub output_path: PathBuf,
    pub recipe: QuantRecipe,
    pub model_name: Option<String>,
    pub use_gpu: bool,
}

pub struct ConvertMultiOpts {
    pub input_dir: PathBuf,
    pub targets: Vec<(QuantRecipe, PathBuf)>,
    pub model_name: Option<String>,
    pub use_gpu: bool,
}

// safetensors reader

#[derive(Clone, Debug)]
pub(crate) struct StTensor {
    pub(crate) shard_idx: usize,
    pub(crate) dtype: String,
    pub(crate) shape: Vec<usize>,
    /// Absolute byte range within the shard file.
    pub(crate) start: usize,
    pub(crate) end: usize,
}

pub(crate) struct Safetensors {
    pub(crate) shard_paths: Vec<PathBuf>,
    pub(crate) shards: Vec<Mmap>,
    pub(crate) tensors: HashMap<String, StTensor>,
}

impl Safetensors {
    pub(crate) fn open(dir: &Path) -> Result<Self> {
        let index_path = dir.join("model.safetensors.index.json");
        let shard_files: Vec<PathBuf> = if index_path.exists() {
            let txt = std::fs::read_to_string(&index_path).with_context(|| format!("read {}", index_path.display()))?;
            let idx: Value = json::from_str(&txt)?;
            let wm = idx.get("weight_map").and_then(|v| v.as_object()).ok_or_else(|| anyhow!("weight_map missing in index"))?;
            let mut uniq: BTreeMap<String, ()> = BTreeMap::new();
            for v in wm.values() {
                if let Some(s) = v.as_str() {
                    uniq.insert(s.to_string(), ());
                }
            }
            uniq.into_keys().map(|f| dir.join(f)).collect()
        } else {
            let single = dir.join("model.safetensors");
            if !single.exists() {
                bail!("no model.safetensors or model.safetensors.index.json in {}", dir.display());
            }
            vec![single]
        };

        let mut shards = Vec::with_capacity(shard_files.len());
        let mut tensors = HashMap::new();
        for (si, path) in shard_files.iter().enumerate() {
            let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
            let map = unsafe { Mmap::map(&f)? };
            if map.len() < 8 {
                bail!("safetensors file too small: {}", path.display());
            }
            let hlen = u64::from_le_bytes(map[0..8].try_into().unwrap()) as usize;
            let data_base = 8 + hlen;
            if data_base > map.len() {
                bail!("safetensors header exceeds file size: {}", path.display());
            }
            let hdr: Value = json::from_slice(&map[8..data_base])
                .with_context(|| format!("parse safetensors header in {}", path.display()))?;
            let obj = hdr.as_object().ok_or_else(|| anyhow!("safetensors header not a JSON object"))?;
            for (name, meta) in obj {
                if name == "__metadata__" {
                    continue;
                }
                let dtype = meta.get("dtype").and_then(|v| v.as_str()).ok_or_else(|| anyhow!("{name}: missing dtype"))?.to_string();
                let shape: Vec<usize> = meta
                    .get("shape")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| anyhow!("{name}: missing shape"))?
                    .iter()
                    .map(|v| v.as_u64().unwrap_or(0) as usize)
                    .collect();
                let offs = meta.get("data_offsets").and_then(|v| v.as_array()).ok_or_else(|| anyhow!("{name}: missing data_offsets"))?;
                let s0 = offs[0].as_u64().unwrap() as usize;
                let s1 = offs[1].as_u64().unwrap() as usize;
                tensors.insert(name.clone(), StTensor { shard_idx: si, dtype, shape, start: data_base + s0, end: data_base + s1 });
            }
            shards.push(map);
        }
        Ok(Self { shard_paths: shard_files, shards, tensors })
    }

    pub(crate) fn has(&self, name: &str) -> bool { self.tensors.contains_key(name) }

    pub(crate) fn info(&self, name: &str) -> Result<&StTensor> {
        self.tensors.get(name).ok_or_else(|| anyhow!("missing tensor in safetensors: {name}"))
    }

    fn elem_bytes(dtype: &str) -> Result<usize> {
        match dtype {
            "F32" => Ok(4),
            "BF16" | "F16" => Ok(2),
            other => bail!("unsupported safetensors dtype '{other}'"),
        }
    }

    fn decode_slice(dtype: &str, bytes: &[u8], out: &mut [f32]) -> Result<()> {
        match dtype {
            "F32" => {
                for (o, c) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                    *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
            }
            "BF16" => {
                for (o, c) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                    *o = bf16::from_le_bytes([c[0], c[1]]).to_f32();
                }
            }
            "F16" => {
                for (o, c) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                    *o = f16::from_le_bytes([c[0], c[1]]).to_f32();
                }
            }
            other => bail!("unsupported safetensors dtype '{other}'"),
        }
        Ok(())
    }

    /// Read an entire tensor into f32.
    pub(crate) fn read_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let t = self.info(name)?;
        let n: usize = t.shape.iter().product();
        let bytes = &self.shards[t.shard_idx][t.start..t.end];
        let eb = Self::elem_bytes(&t.dtype)?;
        if bytes.len() != n * eb {
            bail!("{name}: byte length {} != {} * {eb}", bytes.len(), n);
        }
        let mut out = vec![0.0f32; n];
        Self::decode_slice(&t.dtype, bytes, &mut out)?;
        Ok((t.shape.clone(), out))
    }

    /// Read rows `[r0..r0+nr)` of a 2D tensor into `out` (`nr * cols`).
    pub(crate) fn read_rows_f32(&self, name: &str, r0: usize, nr: usize, out: &mut [f32]) -> Result<()> {
        let t = self.info(name)?;
        if t.shape.len() < 2 {
            bail!("{name}: expected a 2D+ tensor, got {:?}", t.shape);
        }
        // an N-D tensor reads as rows of its last dimension
        let cols = *t.shape.last().unwrap();
        let eb = Self::elem_bytes(&t.dtype)?;
        let b0 = t.start + r0 * cols * eb;
        let b1 = b0 + nr * cols * eb;
        if b1 > t.end {
            bail!("{name}: rows {r0}..{} past the end ({:?})", r0 + nr, t.shape);
        }
        let bytes = &self.shards[t.shard_idx][b0..b1];
        Self::decode_slice(&t.dtype, bytes, out)
    }

    /// An integer tensor (I64 / U64 / I32) as u64 values, exactly.
    pub(crate) fn read_u64s(&self, name: &str) -> Result<Vec<u64>> {
        let t = self.info(name)?;
        let b = &self.shards[t.shard_idx][t.start..t.end];
        Ok(match t.dtype.as_str() {
            "I64" | "U64" => b.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect(),
            "I32" => b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as u64).collect(),
            o => bail!("{name}: dtype {o} is not an integer"),
        })
    }
}

// gguf v3 writer

#[derive(Clone, Debug)]
pub(crate) enum KvVal {
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(String),
    ArrI32(Vec<i32>),
    ArrF32(Vec<f32>),
    ArrBool(Vec<bool>),
    ArrStr(Vec<String>),
    ArrU64(Vec<u64>),
}

impl KvVal {
    pub(crate) fn write<W: Write>(&self, w: &mut W) -> Result<()> {
        match self {
            KvVal::U32(v) => {
                w.write_all(&4u32.to_le_bytes())?;
                w.write_all(&v.to_le_bytes())?;
            }
            KvVal::F32(v) => {
                w.write_all(&6u32.to_le_bytes())?;
                w.write_all(&v.to_le_bytes())?;
            }
            KvVal::Bool(v) => {
                w.write_all(&7u32.to_le_bytes())?;
                w.write_all(&[u8::from(*v)])?;
            }
            KvVal::Str(s) => {
                w.write_all(&8u32.to_le_bytes())?;
                write_gguf_str(w, s)?;
            }
            KvVal::ArrI32(a) => {
                w.write_all(&9u32.to_le_bytes())?;
                w.write_all(&5u32.to_le_bytes())?;
                w.write_all(&(a.len() as u64).to_le_bytes())?;
                for &v in a {
                    w.write_all(&v.to_le_bytes())?;
                }
            }
            KvVal::ArrF32(a) => {
                w.write_all(&9u32.to_le_bytes())?;
                w.write_all(&6u32.to_le_bytes())?;
                w.write_all(&(a.len() as u64).to_le_bytes())?;
                for &v in a {
                    w.write_all(&v.to_le_bytes())?;
                }
            }
            KvVal::ArrBool(a) => {
                w.write_all(&9u32.to_le_bytes())?;
                w.write_all(&7u32.to_le_bytes())?;
                w.write_all(&(a.len() as u64).to_le_bytes())?;
                for &v in a {
                    w.write_all(&[u8::from(v)])?;
                }
            }
            KvVal::ArrU64(a) => {
                w.write_all(&9u32.to_le_bytes())?;
                w.write_all(&10u32.to_le_bytes())?;
                w.write_all(&(a.len() as u64).to_le_bytes())?;
                for &v in a {
                    w.write_all(&v.to_le_bytes())?;
                }
            }
            KvVal::ArrStr(a) => {
                w.write_all(&9u32.to_le_bytes())?;
                w.write_all(&8u32.to_le_bytes())?;
                w.write_all(&(a.len() as u64).to_le_bytes())?;
                for s in a {
                    write_gguf_str(w, s)?;
                }
            }
        }
        Ok(())
    }
}

pub(crate) fn write_gguf_str<W: Write>(w: &mut W, s: &str) -> Result<()> {
    let b = s.as_bytes();
    w.write_all(&(b.len() as u64).to_le_bytes())?;
    w.write_all(b)?;
    Ok(())
}

pub(crate) fn align_up(v: u64, align: u64) -> u64 {
    v.div_ceil(align) * align
}

// qwen3.5 conversion helpers

/// Reorder V heads along dim 0 of a `[num_v_heads * head_dim, row_stride]` buffer:
/// HF grouped order `(nk, nv/nk, head_dim)` -> llama.cpp tiled order `(nv/nk, nk, head_dim)`.
pub(crate) fn reorder_v_rows(src: &[f32], nk: usize, nv: usize, head_dim: usize, row_stride: usize) -> Vec<f32> {
    if nk == nv {
        return src.to_vec();
    }
    let nv_per_k = nv / nk;
    let block = head_dim * row_stride;
    assert_eq!(src.len(), nv * block);
    let mut dst = vec![0.0f32; src.len()];
    for h_out in 0..nv {
        let v_sub = h_out / nk;
        let k_grp = h_out % nk;
        let h_src = k_grp * nv_per_k + v_sub;
        dst[h_out * block..(h_out + 1) * block].copy_from_slice(&src[h_src * block..(h_src + 1) * block]);
    }
    dst
}

/// Reorder V heads along dim 1 (columns) of a `[nrows, num_v_heads * head_dim]` matrix.
pub(crate) fn reorder_v_cols(src: &[f32], nrows: usize, nk: usize, nv: usize, head_dim: usize) -> Vec<f32> {
    if nk == nv {
        return src.to_vec();
    }
    let nv_per_k = nv / nk;
    let cols = nv * head_dim;
    assert_eq!(src.len(), nrows * cols);
    let mut dst = vec![0.0f32; src.len()];
    for r in 0..nrows {
        let sr = &src[r * cols..(r + 1) * cols];
        let dr = &mut dst[r * cols..(r + 1) * cols];
        for h_out in 0..nv {
            let v_sub = h_out / nk;
            let k_grp = h_out % nk;
            let h_src = k_grp * nv_per_k + v_sub;
            dr[h_out * head_dim..(h_out + 1) * head_dim]
                .copy_from_slice(&sr[h_src * head_dim..(h_src + 1) * head_dim]);
        }
    }
    dst
}

/// Exact llama.cpp `use_more_bits(i_layer, n_layers)` from src/llama-quant.cpp.
fn use_more_bits(i_layer: usize, n_layers: usize) -> bool {
    i_layer < n_layers / 8 || i_layer >= 7 * n_layers / 8 || (i_layer - n_layers / 8) % 3 == 2
}

#[derive(Clone, Copy, Debug)]
enum TensorRole {
    NormOrSsm1D,
    SsmConv1d,
    TokenEmbd,
    Output,
    AttnQkvGate,
    SsmBetaAlpha,
    SsmOut,
    AttnQ,
    AttnK,
    AttnV { i_wv: usize, n_wv: usize },
    AttnOut,
    FfnGate,
    FfnUp,
    FfnDown { i_layer: usize, n_layer: usize },
    /// always Q8_0 (or the float type of an unquantized recipe)
    Q8,
    /// a plain matrix: LQ4_64 in llmrq (never the transposed LQ4_64T), else the recipe's type
    Mat4,
    /// a weight read for every token (qwen4 trunk): Q6_K (Q8_0 for float-default recipes or
    /// rows not a multiple of 256). Measured on Cyber-Frost-35B: all-LQ4 +5.7% perplexity on
    /// prose against Q6_K, trunk Q6_K + LQ4 experts +0.9%.
    Mat6,
}

/// Fast cache-blocked parallel transpose of `[nrows, cols]` -> `[cols, nrows]`.
fn transpose_f32_2d(src: &[f32], nrows: usize, cols: usize) -> Vec<f32> {
    assert_eq!(src.len(), nrows * cols);
    let mut dst = vec![0.0f32; nrows * cols];
    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(cols.max(1));
    let cols_per = cols.div_ceil(n_threads);
    std::thread::scope(|s| {
        for (ti, d_chunk) in dst.chunks_mut(cols_per * nrows).enumerate() {
            let c0 = ti * cols_per;
            let nc = d_chunk.len() / nrows;
            s.spawn(move || {
                const T: usize = 64;
                for r0 in (0..nrows).step_by(T) {
                    let rend = (r0 + T).min(nrows);
                    for dc0 in (0..nc).step_by(T) {
                        let dcend = (dc0 + T).min(nc);
                        for r in r0..rend {
                            let srow = &src[r * cols + c0..];
                            for dc in dc0..dcend {
                                d_chunk[dc * nrows + r] = srow[dc];
                            }
                        }
                    }
                }
            });
        }
    });
    dst
}

/// Exact llama.cpp `llama_tensor_get_type_impl` quantization assignment for Qwen3.5,
/// plus llmrquant v1 (`LQ4_64` + transposed neuron-major `LQ4_64T` for `ffn_down`).
fn pick_gtype(recipe: QuantRecipe, role: TensorRole, dims: &[u64]) -> GType {
    match role {
        TensorRole::NormOrSsm1D | TensorRole::SsmConv1d => return GType::F32,
        TensorRole::Q8 | TensorRole::Mat4 if !recipe.is_quantized() && !recipe.is_llmrq() => return recipe.default_gtype(),
        TensorRole::Q8 => return GType::Q8_0,
        TensorRole::Mat4 if recipe.is_llmrq() => {
            let q = if recipe == QuantRecipe::LLMRQ3 { GType::LQ3_64 } else { GType::LQ4_64 };
            return if dims[0] % 512 == 0 { q } else { GType::Q8_0 };
        }
        TensorRole::Mat6 if !recipe.is_quantized() && !recipe.is_llmrq() => return recipe.default_gtype(),
        TensorRole::Mat6 => return if dims[0] % 256 == 0 && recipe.default_gtype() != GType::Q8_0 { GType::Q6K } else { GType::Q8_0 },
        TensorRole::Mat4 => {
            let def = recipe.default_gtype();
            let bs = def.block().map_or(32, |b| b.0 as u64);
            return if dims[0] % bs == 0 { def } else { GType::Q8_0 };
        }
        _ => {}
    }
    if recipe.is_llmrq() {
        let q_main = if recipe == QuantRecipe::LLMRQ3 { GType::LQ3_64 } else { GType::LQ4_64 };
        let q_trans = if recipe == QuantRecipe::LLMRQ3 { GType::LQ3_64T } else { GType::LQ4_64T };
        return match role {
            TensorRole::NormOrSsm1D | TensorRole::SsmConv1d => GType::F32,
            TensorRole::SsmBetaAlpha => GType::Q8_0,
            // token_embd stays on host RAM (1 row read/tok via mmap)
            TensorRole::TokenEmbd => GType::Q4K,
            // keep output head at 4.25 bpw LQ4_64 even in LLMRQ3 for sharper logits
            TensorRole::Output => if dims[0] % 512 == 0 { GType::LQ4_64 } else { GType::Q6K },
            // ffn_down is stored transposed [ff, d] (ggml dims [d, ff]) for sparse swiglu down-proj
            TensorRole::FfnDown { .. } => {
                if dims.len() == 2 && dims[1] % 512 == 0 {
                    q_trans
                } else if dims[0] % 512 == 0 {
                    q_main
                } else {
                    GType::Q4K
                }
            }
            _ => {
                if dims[0] % 512 == 0 {
                    q_main
                } else {
                    GType::Q4K
                }
            }
        };
    }
    if !recipe.is_quantized() {
        return recipe.default_gtype();
    }
    let def = recipe.default_gtype();
    match role {
        TensorRole::Output => {
            if def == GType::Q8_0 { GType::Q8_0 } else { GType::Q6K }
        }
        TensorRole::TokenEmbd => def,
        TensorRole::AttnQkvGate => match recipe {
            QuantRecipe::Q4KM => GType::Q5K,
            QuantRecipe::Q5KM => GType::Q6K,
            _ => def,
        },
        TensorRole::SsmBetaAlpha => {
            // Tiny [5120, 96] gate projection (0.5M params/layer = ~25 MB total in Q8_0):
            // keeping at Q8_0 preserves recurrent decay precision at <0.1% size cost.
            GType::Q8_0
        }
        TensorRole::AttnV { i_wv, n_wv } => match recipe {
            QuantRecipe::Q4KM | QuantRecipe::Q5KM if use_more_bits(i_wv, n_wv) => GType::Q6K,
            QuantRecipe::Q4KS if i_wv < 4 => GType::Q5K,
            _ => def,
        },
        TensorRole::FfnDown { i_layer, n_layer } => match recipe {
            QuantRecipe::Q4KM | QuantRecipe::Q5KM if use_more_bits(i_layer, n_layer) => GType::Q6K,
            QuantRecipe::Q4KS if i_layer < n_layer / 8 => GType::Q5K,
            _ => def,
        },
        TensorRole::SsmOut
        | TensorRole::AttnQ
        | TensorRole::AttnK
        | TensorRole::AttnOut
        | TensorRole::FfnGate
        | TensorRole::FfnUp => def,
        TensorRole::NormOrSsm1D | TensorRole::SsmConv1d => GType::F32,
        TensorRole::Q8 | TensorRole::Mat4 | TensorRole::Mat6 => unreachable!(),
    }
}

enum TensorSource {
    /// Direct 2D weight streamed in row chunks (low peak RAM for huge tables like embed/lm_head).
    Stream2D { hf_name: String, nrows: usize, cols: usize },
    /// 1D norm weight with optional `+ 1.0` offset.
    Norm1D { hf_name: String, add_one: bool },
    /// `linear_attn.A_log` -> reorder V heads -> `-exp(x)`.
    SsmA { hf_name: String, nk: usize, nv: usize },
    /// `linear_attn.dt_bias` -> reorder V heads.
    SsmDt { hf_name: String, nk: usize, nv: usize },
    /// `linear_attn.conv1d.weight` [conv_dim, 1, kernel] -> squeeze -> reorder V channels.
    SsmConv { hf_name: String, nk: usize, nv: usize, hk: usize, hv: usize, kernel: usize },
    /// Merged `[in_proj_qkv (V reordered) | in_proj_z (V reordered)]`.
    MergeQkvZ { qkv_name: String, z_name: String, nk: usize, nv: usize, hk: usize, hv: usize, d: usize },
    /// Merged `[in_proj_b (V reordered) | in_proj_a (V reordered)]`.
    MergeBetaAlpha { b_name: String, a_name: String, nk: usize, nv: usize, d: usize },
    /// `linear_attn.out_proj.weight` with V-head column reordering.
    SsmOut { hf_name: String, nrows: usize, nk: usize, nv: usize, hv: usize },
    /// Row ranges `(hf_name, first_row, n_rows)` of tensors (N-D read as rows of the last dim),
    /// concatenated: expert slices, table shards, merged matrices.
    Rows { parts: Vec<(String, usize, usize)>, cols: usize },
    /// Synthesized constant 1D f32 tensor (e.g. weightless QK-norm scale).
    ConstF32(Vec<f32>),
}

struct PlannedSource {
    gguf_name: String,
    /// GGML dims: dims[0] is contiguous row length.
    dims: Vec<u64>,
    role: TensorRole,
    src: TensorSource,
}

struct TargetTensor {
    ty: GType,
    dims: Vec<u64>,
    n_bytes: u64,
    offset: u64,
}

fn tensor_byte_size(dims: &[u64], ty: GType) -> Result<u64> {
    let n: u64 = dims.iter().product();
    let (bs, bb) = ty.block().ok_or_else(|| anyhow!("unsupported GType {ty:?}"))?;
    if dims[0] % bs as u64 != 0 {
        bail!("row length {} not divisible by block size {bs} for {ty:?}", dims[0]);
    }
    Ok(n / bs as u64 * bb as u64)
}

/// Parse `README.md` YAML frontmatter for `base_model:` (if present).
pub(crate) fn parse_base_model(dir: &Path) -> Option<String> {
    let txt = std::fs::read_to_string(dir.join("README.md")).ok()?;
    let mut lines = txt.lines();
    if lines.next()?.trim() != "---" {
        return None;
    }
    for line in lines {
        let t = line.trim();
        if t == "---" {
            break;
        }
        if let Some(rest) = t.strip_prefix("base_model:") {
            let v = rest.trim().trim_matches('"').trim_matches('\'');
            if !v.is_empty() {
                return Some(v.to_string());
            }
        }
    }
    None
}

/// Convert a HuggingFace Qwen3.5 / Qwen3.8 safetensors directory into a single GGUF v3 file.
pub fn convert_hf_to_gguf(opts: &ConvertOpts) -> Result<()> {
    convert_hf_to_ggufs(&ConvertMultiOpts {
        input_dir: opts.input_dir.clone(),
        targets: vec![(opts.recipe, opts.output_path.clone())],
        model_name: opts.model_name.clone(),
        use_gpu: opts.use_gpu,
    })
}

/// Convert a HuggingFace Qwen3.5 / Qwen3.8 safetensors directory into one or more GGUF v3 files
/// in a single streaming pass over the source safetensors (GPU-accelerated when `use_gpu` is true).
pub fn convert_hf_to_ggufs(opts: &ConvertMultiOpts) -> Result<()> {
    if opts.targets.is_empty() {
        bail!("no conversion targets specified");
    }
    let t0 = Instant::now();
    let dir = &opts.input_dir;

    let mut gpu: Option<GpuQuant> = if opts.use_gpu {
        match GpuQuant::new() {
            Ok(gq) => Some(gq),
            Err(e) => {
                eprintln!("[convert] GPU quantizer unavailable ({e}); falling back to multi-threaded CPU");
                None
            }
        }
    } else {
        eprintln!("[convert] using multi-threaded CPU quantizer (--cpu)");
        None
    };

    // 1. Parse config.json
    let cfg_txt = std::fs::read_to_string(dir.join("config.json"))
        .with_context(|| format!("read {}/config.json", dir.display()))?;
    let cfg_root: Value = json::from_str(&cfg_txt)?;
    let archs: Vec<&str> = cfg_root
        .get("architectures")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str()).collect())
        .unwrap_or_default();
    let is_q4 = qwen4::is_qwen4(&archs);
    let is_mg = muse_glimmer::is_muse_glimmer(&archs);
    let is_df2 = dflash2::is_dflash2(&archs);
    if !is_q4
        && !is_mg
        && !is_df2
        && !archs.iter().any(|a| matches!(*a, "Qwen3_5ForConditionalGeneration" | "Qwen3_5ForCausalLM" | "Qwen3_5TextModel"))
    {
        bail!("unsupported HF architecture {archs:?} (currently supported: Qwen3_5, Qwen4Moe, MuseGlimmer, DFlash2)");
    }
    let tcfg = cfg_root.get("text_config").unwrap_or(&cfg_root);

    let u = |k: &str| -> Result<usize> {
        tcfg.get(k)
            .or_else(|| cfg_root.get(k))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .ok_or_else(|| anyhow!("config.json missing '{k}'"))
    };
    let f = |k: &str, def: f64| -> f64 {
        tcfg.get(k).or_else(|| cfg_root.get(k)).and_then(|v| v.as_f64()).unwrap_or(def)
    };
    let vocab_size = u("vocab_size")?;

    // 2. Open safetensors & detect key prefix
    let st = Safetensors::open(dir)?;
    let model_name = opts.model_name.clone().unwrap_or_else(|| {
        dir.file_name().unwrap_or_default().to_string_lossy().trim_end_matches("-hf").to_string()
    });
    let (base_kvs, plan) = if is_df2 {
        dflash2::plan(dir, &st, &cfg_root, model_name)?
    } else {
    let prefix = if st.has("model.language_model.embed_tokens.weight") {
        "model.language_model."
    } else if st.has("model.embed_tokens.weight") {
        "model."
    } else {
        bail!("cannot find embed_tokens.weight in safetensors");
    };

    // 3. Parse tokenizer.json, tokenizer_config.json, chat_template.jinja
    eprintln!("[convert] loading tokenizer...");
    // Qwen4 ships its tokenizer.json in tokenizer-compat/
    let tok_dir = if !dir.join("tokenizer.json").exists() && dir.join("tokenizer-compat/tokenizer.json").exists() {
        dir.join("tokenizer-compat")
    } else {
        dir.to_path_buf()
    };
    let tok_txt = std::fs::read_to_string(tok_dir.join("tokenizer.json"))
        .with_context(|| format!("read {}/tokenizer.json", tok_dir.display()))?;
    let tok_json: Value = json::from_str(&tok_txt)?;
    let tok_cfg: Value = std::fs::read_to_string(dir.join("tokenizer_config.json"))
        .ok()
        .and_then(|s| json::from_str(&s).ok())
        .unwrap_or(Value::Null);

    let vocab_obj = tok_json
        .get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(|v| v.as_object())
        .ok_or_else(|| anyhow!("tokenizer.json missing model.vocab"))?;

    let mut tokens: Vec<String> = (0..vocab_size).map(|i| format!("[PAD{i}]")).collect();
    let mut token_types: Vec<i32> = vec![5; vocab_size]; // 5 = UNUSED

    for (piece, id_val) in vocab_obj {
        let id = id_val.as_u64().ok_or_else(|| anyhow!("non-integer vocab id"))? as usize;
        if id < vocab_size {
            tokens[id] = piece.clone();
            token_types[id] = 1; // 1 = NORMAL
        }
    }
    if let Some(added) = tok_json.get("added_tokens").and_then(|v| v.as_array()) {
        for item in added {
            let id = item.get("id").and_then(|v| v.as_u64()).unwrap_or(usize::MAX as u64) as usize;
            let content = item.get("content").and_then(|v| v.as_str()).unwrap_or("");
            let special = item.get("special").and_then(|v| v.as_bool()).unwrap_or(false);
            if id < vocab_size {
                tokens[id] = content.to_string();
                token_types[id] = if special { 3 } else { 4 }; // 3 = CONTROL, 4 = USER_DEFINED
            }
        }
    }

    let merges_raw = tok_json
        .get("model")
        .and_then(|m| m.get("merges"))
        .and_then(|v| v.as_array())
        .ok_or_else(|| anyhow!("tokenizer.json missing model.merges"))?;
    let mut merges = Vec::with_capacity(merges_raw.len());
    for m in merges_raw {
        if let Some(s) = m.as_str() {
            merges.push(s.to_string());
        } else if let Some(pair) = m.as_array() {
            if pair.len() == 2 {
                let a = pair[0].as_str().unwrap_or("");
                let b = pair[1].as_str().unwrap_or("");
                merges.push(format!("{a} {b}"));
            }
        }
    }

    let token_id_by_str = |s: &str| -> Option<u32> {
        tokens.iter().position(|t| t == s).map(|i| i as u32)
    };
    let eos_id: u32 = tok_cfg
        .get("eos_token")
        .and_then(|v| v.as_str())
        .and_then(token_id_by_str)
        .or_else(|| cfg_root.get("eos_token_id").and_then(|v| v.as_u64()).map(|v| v as u32))
        .unwrap_or(248046);
    let pad_id: u32 = tok_cfg
        .get("pad_token")
        .and_then(|v| v.as_str())
        .and_then(token_id_by_str)
        .or_else(|| cfg_root.get("pad_token_id").and_then(|v| v.as_u64()).map(|v| v as u32))
        .unwrap_or(248044);
    let bos_id: Option<u32> = tok_cfg
        .get("bos_token")
        .and_then(|v| v.as_str())
        .and_then(token_id_by_str);

    let chat_template: Option<String> = std::fs::read_to_string(dir.join("chat_template.jinja"))
        .or_else(|_| std::fs::read_to_string(tok_dir.join("chat_template.jinja")))
        .ok()
        .or_else(|| tok_cfg.get("chat_template").and_then(|v| v.as_str()).map(|s| s.to_string()));

    // 4. Build base metadata KV list (per-target file_type / quantization_version added below)
    if is_q4 {
        let tok = Tok { tokens, token_types, merges, eos: eos_id, pad: pad_id, bos: bos_id, template: chat_template };
        qwen4::plan(dir, &st, &cfg_root, prefix, model_name, tok)?
    } else if is_mg {
        let tok = Tok { tokens, token_types, merges, eos: eos_id, pad: pad_id, bos: bos_id, template: chat_template };
        muse_glimmer::plan(dir, &st, &cfg_root, prefix, model_name, tok)?
    } else {
    let d = u("hidden_size")?;
    let n_layer = u("num_hidden_layers")?;
    let ff = u("intermediate_size")?;
    let nh = u("num_attention_heads")?;
    let nkv = u("num_key_value_heads")?;
    let hd = u("head_dim").unwrap_or(d / nh);
    let ctx_len = u("max_position_embeddings").unwrap_or(262144);
    let eps = f("rms_norm_eps", 1e-6) as f32;
    let full_attn_interval = u("full_attention_interval").unwrap_or(4);
    let conv_kernel = u("linear_conv_kernel_dim").unwrap_or(4);
    let hk = u("linear_key_head_dim").unwrap_or(128);
    let hv = u("linear_value_head_dim").unwrap_or(128);
    let nk = u("linear_num_key_heads")?;
    let nv = u("linear_num_value_heads")?;
    let tie_emb = tcfg
        .get("tie_word_embeddings")
        .or_else(|| cfg_root.get("tie_word_embeddings"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let rope_params = tcfg.get("rope_parameters").or_else(|| tcfg.get("rope_scaling"));
    let rope_theta = rope_params
        .and_then(|r| r.get("rope_theta"))
        .and_then(|v| v.as_f64())
        .unwrap_or_else(|| f("rope_theta", 10_000_000.0)) as f32;
    let partial_rotary = rope_params
        .and_then(|r| r.get("partial_rotary_factor"))
        .and_then(|v| v.as_f64())
        .unwrap_or_else(|| f("partial_rotary_factor", 0.25));
    let n_rot = ((hd as f64) * partial_rotary).round() as usize;
    let mut mrope_sec: Vec<i32> = rope_params
        .and_then(|r| r.get("mrope_section"))
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_i64().map(|n| n as i32)).collect())
        .unwrap_or_else(|| vec![11, 11, 10]);
    while mrope_sec.len() < 4 {
        mrope_sec.push(0);
    }

    let recurrent: Vec<bool> = if let Some(arr) = tcfg.get("layer_types").and_then(|v| v.as_array()) {
        if arr.len() != n_layer {
            bail!("layer_types len {} != num_hidden_layers {n_layer}", arr.len());
        }
        arr.iter().map(|v| v.as_str() == Some("linear_attention")).collect()
    } else {
        (0..n_layer).map(|i| (i + 1) % full_attn_interval != 0).collect()
    };

    eprintln!(
        "[convert] Qwen3.5 text: {n_layer} layers (recr {}, full {}), D={d}, FF={ff}, heads={nh}/{nkv}x{hd} rot={n_rot}, ssm={nk}/{nv}x{hk} k={conv_kernel}, vocab={vocab_size}",
        recurrent.iter().filter(|&&b| b).count(),
        recurrent.iter().filter(|&&b| !b).count(),
    );

    let mut base_kvs: Vec<(String, KvVal)> = vec![
        ("general.architecture".into(), KvVal::Str("qwen35".into())),
        ("general.type".into(), KvVal::Str("model".into())),
        ("general.name".into(), KvVal::Str(model_name)),
        ("general.alignment".into(), KvVal::U32(GGUF_ALIGN as u32)),
    ];
    if let Some(bm) = parse_base_model(dir) {
        base_kvs.push(("general.base_model.count".into(), KvVal::U32(1)));
        if let Some((org, name)) = bm.split_once('/') {
            base_kvs.push(("general.base_model.0.name".into(), KvVal::Str(name.into())));
            base_kvs.push(("general.base_model.0.organization".into(), KvVal::Str(org.into())));
            base_kvs.push(("general.base_model.0.repo_url".into(), KvVal::Str(format!("https://huggingface.co/{bm}"))));
        } else {
            base_kvs.push(("general.base_model.0.name".into(), KvVal::Str(bm)));
        }
    }
    let has_mtp = st.has("mtp.fc.weight")
        && st.has("mtp.pre_fc_norm_embedding.weight")
        && st.has("mtp.pre_fc_norm_hidden.weight")
        && st.has("mtp.norm.weight")
        && st.has("mtp.layers.0.self_attn.q_proj.weight");
    if has_mtp {
        eprintln!("[convert] detected MTP speculative head (1 next-token prediction layer)");
    }

    base_kvs.extend([
        ("qwen35.block_count".into(), KvVal::U32(n_layer as u32)),
        ("qwen35.mtp_layers".into(), KvVal::U32(if has_mtp { 1 } else { 0 })),
        ("qwen35.context_length".into(), KvVal::U32(ctx_len as u32)),
        ("qwen35.embedding_length".into(), KvVal::U32(d as u32)),
        ("qwen35.feed_forward_length".into(), KvVal::U32(ff as u32)),
        ("qwen35.attention.head_count".into(), KvVal::U32(nh as u32)),
        ("qwen35.attention.head_count_kv".into(), KvVal::U32(nkv as u32)),
        ("qwen35.attention.key_length".into(), KvVal::U32(hd as u32)),
        ("qwen35.attention.value_length".into(), KvVal::U32(hd as u32)),
        ("qwen35.attention.layer_norm_rms_epsilon".into(), KvVal::F32(eps)),
        ("qwen35.rope.dimension_count".into(), KvVal::U32(n_rot as u32)),
        ("qwen35.rope.freq_base".into(), KvVal::F32(rope_theta)),
        ("qwen35.rope.dimension_sections".into(), KvVal::ArrI32(mrope_sec)),
        ("qwen35.full_attention_interval".into(), KvVal::U32(full_attn_interval as u32)),
        ("qwen35.attention.recurrent_layers".into(), KvVal::ArrBool(recurrent.clone())),
        ("qwen35.ssm.conv_kernel".into(), KvVal::U32(conv_kernel as u32)),
        ("qwen35.ssm.inner_size".into(), KvVal::U32((nv * hv) as u32)),
        ("qwen35.ssm.state_size".into(), KvVal::U32(hk as u32)),
        ("qwen35.ssm.time_step_rank".into(), KvVal::U32(nv as u32)),
        ("qwen35.ssm.group_count".into(), KvVal::U32(nk as u32)),
        ("qwen35.vocab_size".into(), KvVal::U32(vocab_size as u32)),
        ("tokenizer.ggml.model".into(), KvVal::Str("gpt2".into())),
        ("tokenizer.ggml.pre".into(), KvVal::Str("qwen35".into())),
        ("tokenizer.ggml.tokens".into(), KvVal::ArrStr(tokens)),
        ("tokenizer.ggml.token_type".into(), KvVal::ArrI32(token_types)),
        ("tokenizer.ggml.merges".into(), KvVal::ArrStr(merges)),
        ("tokenizer.ggml.eos_token_id".into(), KvVal::U32(eos_id)),
        ("tokenizer.ggml.padding_token_id".into(), KvVal::U32(pad_id)),
        ("tokenizer.ggml.add_bos_token".into(), KvVal::Bool(false)),
    ]);
    if let Some(bos) = bos_id {
        base_kvs.push(("tokenizer.ggml.bos_token_id".into(), KvVal::U32(bos)));
    }
    if let Some(tpl) = chat_template {
        base_kvs.push(("tokenizer.chat_template".into(), KvVal::Str(tpl)));
    }

    // 5. Plan all source tensors once
    let n_wv = recurrent.iter().filter(|&&r| !r).count();
    let mut plan: Vec<PlannedSource> = Vec::new();
    let mut add = |gguf_name: String, dims: Vec<u64>, role: TensorRole, src: TensorSource| -> Result<()> {
        plan.push(PlannedSource { gguf_name, dims, role, src });
        Ok(())
    };

    // token_embd.weight
    add(
        "token_embd.weight".into(),
        vec![d as u64, vocab_size as u64],
        TensorRole::TokenEmbd,
        TensorSource::Stream2D { hf_name: format!("{prefix}embed_tokens.weight"), nrows: vocab_size, cols: d },
    )?;

    let mut i_wv = 0usize;
    let conv_dim = 2 * nk * hk + nv * hv;
    let qkv_gate_rows = conv_dim + nv * hv;

    for il in 0..n_layer {
        let lp = format!("{prefix}layers.{il}.");
        let bp = format!("blk.{il}.");

        add(
            format!("{bp}attn_norm.weight"),
            vec![d as u64],
            TensorRole::NormOrSsm1D,
            TensorSource::Norm1D { hf_name: format!("{lp}input_layernorm.weight"), add_one: true },
        )?;
        add(
            format!("{bp}post_attention_norm.weight"),
            vec![d as u64],
            TensorRole::NormOrSsm1D,
            TensorSource::Norm1D { hf_name: format!("{lp}post_attention_layernorm.weight"), add_one: true },
        )?;

        if recurrent[il] {
            add(
                format!("{bp}attn_qkv_gate.weight"),
                vec![d as u64, qkv_gate_rows as u64],
                TensorRole::AttnQkvGate,
                TensorSource::MergeQkvZ {
                    qkv_name: format!("{lp}linear_attn.in_proj_qkv.weight"),
                    z_name: format!("{lp}linear_attn.in_proj_z.weight"),
                    nk,
                    nv,
                    hk,
                    hv,
                    d,
                },
            )?;
            add(
                format!("{bp}ssm_beta_alpha.weight"),
                vec![d as u64, (2 * nv) as u64],
                TensorRole::SsmBetaAlpha,
                TensorSource::MergeBetaAlpha {
                    b_name: format!("{lp}linear_attn.in_proj_b.weight"),
                    a_name: format!("{lp}linear_attn.in_proj_a.weight"),
                    nk,
                    nv,
                    d,
                },
            )?;
            add(
                format!("{bp}ssm_conv1d.weight"),
                vec![conv_kernel as u64, conv_dim as u64],
                TensorRole::SsmConv1d,
                TensorSource::SsmConv {
                    hf_name: format!("{lp}linear_attn.conv1d.weight"),
                    nk,
                    nv,
                    hk,
                    hv,
                    kernel: conv_kernel,
                },
            )?;
            add(
                format!("{bp}ssm_dt.bias"),
                vec![nv as u64],
                TensorRole::NormOrSsm1D,
                TensorSource::SsmDt { hf_name: format!("{lp}linear_attn.dt_bias"), nk, nv },
            )?;
            add(
                format!("{bp}ssm_a"),
                vec![nv as u64],
                TensorRole::NormOrSsm1D,
                TensorSource::SsmA { hf_name: format!("{lp}linear_attn.A_log"), nk, nv },
            )?;
            add(
                format!("{bp}ssm_norm.weight"),
                vec![hv as u64],
                TensorRole::NormOrSsm1D,
                TensorSource::Norm1D { hf_name: format!("{lp}linear_attn.norm.weight"), add_one: false },
            )?;
            add(
                format!("{bp}ssm_out.weight"),
                vec![(nv * hv) as u64, d as u64],
                TensorRole::SsmOut,
                TensorSource::SsmOut { hf_name: format!("{lp}linear_attn.out_proj.weight"), nrows: d, nk, nv, hv },
            )?;
        } else {
            add(
                format!("{bp}attn_q.weight"),
                vec![d as u64, (nh * hd * 2) as u64],
                TensorRole::AttnQ,
                TensorSource::Stream2D { hf_name: format!("{lp}self_attn.q_proj.weight"), nrows: nh * hd * 2, cols: d },
            )?;
            add(
                format!("{bp}attn_k.weight"),
                vec![d as u64, (nkv * hd) as u64],
                TensorRole::AttnK,
                TensorSource::Stream2D { hf_name: format!("{lp}self_attn.k_proj.weight"), nrows: nkv * hd, cols: d },
            )?;
            add(
                format!("{bp}attn_v.weight"),
                vec![d as u64, (nkv * hd) as u64],
                TensorRole::AttnV { i_wv, n_wv },
                TensorSource::Stream2D { hf_name: format!("{lp}self_attn.v_proj.weight"), nrows: nkv * hd, cols: d },
            )?;
            i_wv += 1;
            add(
                format!("{bp}attn_output.weight"),
                vec![(nh * hd) as u64, d as u64],
                TensorRole::AttnOut,
                TensorSource::Stream2D { hf_name: format!("{lp}self_attn.o_proj.weight"), nrows: d, cols: nh * hd },
            )?;
            add(
                format!("{bp}attn_q_norm.weight"),
                vec![hd as u64],
                TensorRole::NormOrSsm1D,
                TensorSource::Norm1D { hf_name: format!("{lp}self_attn.q_norm.weight"), add_one: true },
            )?;
            add(
                format!("{bp}attn_k_norm.weight"),
                vec![hd as u64],
                TensorRole::NormOrSsm1D,
                TensorSource::Norm1D { hf_name: format!("{lp}self_attn.k_norm.weight"), add_one: true },
            )?;
        }

        add(
            format!("{bp}ffn_gate.weight"),
            vec![d as u64, ff as u64],
            TensorRole::FfnGate,
            TensorSource::Stream2D { hf_name: format!("{lp}mlp.gate_proj.weight"), nrows: ff, cols: d },
        )?;
        add(
            format!("{bp}ffn_up.weight"),
            vec![d as u64, ff as u64],
            TensorRole::FfnUp,
            TensorSource::Stream2D { hf_name: format!("{lp}mlp.up_proj.weight"), nrows: ff, cols: d },
        )?;
        add(
            format!("{bp}ffn_down.weight"),
            vec![ff as u64, d as u64],
            TensorRole::FfnDown { i_layer: il, n_layer },
            TensorSource::Stream2D { hf_name: format!("{lp}mlp.down_proj.weight"), nrows: d, cols: ff },
        )?;
    }

    add(
        "output_norm.weight".into(),
        vec![d as u64],
        TensorRole::NormOrSsm1D,
        TensorSource::Norm1D { hf_name: format!("{prefix}norm.weight"), add_one: true },
    )?;
    if !tie_emb || st.has("lm_head.weight") {
        let lm_name = if st.has("lm_head.weight") { "lm_head.weight" } else { "model.lm_head.weight" };
        add(
            "output.weight".into(),
            vec![d as u64, vocab_size as u64],
            TensorRole::Output,
            TensorSource::Stream2D { hf_name: lm_name.into(), nrows: vocab_size, cols: d },
        )?;
    }

    // Optional built-in MTP speculative head (mtp.*)
    if has_mtp {
        add(
            "mtp.pre_fc_norm_embedding.weight".into(),
            vec![d as u64],
            TensorRole::NormOrSsm1D,
            TensorSource::Norm1D { hf_name: "mtp.pre_fc_norm_embedding.weight".into(), add_one: true },
        )?;
        add(
            "mtp.pre_fc_norm_hidden.weight".into(),
            vec![d as u64],
            TensorRole::NormOrSsm1D,
            TensorSource::Norm1D { hf_name: "mtp.pre_fc_norm_hidden.weight".into(), add_one: true },
        )?;
        add(
            "mtp.fc.weight".into(),
            vec![(2 * d) as u64, d as u64],
            TensorRole::AttnQ,
            TensorSource::Stream2D { hf_name: "mtp.fc.weight".into(), nrows: d, cols: 2 * d },
        )?;
        add(
            "mtp.norm.weight".into(),
            vec![d as u64],
            TensorRole::NormOrSsm1D,
            TensorSource::Norm1D { hf_name: "mtp.norm.weight".into(), add_one: true },
        )?;
        add(
            "mtp.blk.0.attn_norm.weight".into(),
            vec![d as u64],
            TensorRole::NormOrSsm1D,
            TensorSource::Norm1D { hf_name: "mtp.layers.0.input_layernorm.weight".into(), add_one: true },
        )?;
        add(
            "mtp.blk.0.post_attention_norm.weight".into(),
            vec![d as u64],
            TensorRole::NormOrSsm1D,
            TensorSource::Norm1D { hf_name: "mtp.layers.0.post_attention_layernorm.weight".into(), add_one: true },
        )?;
        add(
            "mtp.blk.0.attn_q.weight".into(),
            vec![d as u64, (2 * nh * hd) as u64],
            TensorRole::AttnQ,
            TensorSource::Stream2D { hf_name: "mtp.layers.0.self_attn.q_proj.weight".into(), nrows: 2 * nh * hd, cols: d },
        )?;
        add(
            "mtp.blk.0.attn_k.weight".into(),
            vec![d as u64, (nkv * hd) as u64],
            TensorRole::AttnK,
            TensorSource::Stream2D { hf_name: "mtp.layers.0.self_attn.k_proj.weight".into(), nrows: nkv * hd, cols: d },
        )?;
        add(
            "mtp.blk.0.attn_v.weight".into(),
            vec![d as u64, (nkv * hd) as u64],
            TensorRole::AttnV { i_wv: 0, n_wv: 1 },
            TensorSource::Stream2D { hf_name: "mtp.layers.0.self_attn.v_proj.weight".into(), nrows: nkv * hd, cols: d },
        )?;
        add(
            "mtp.blk.0.attn_output.weight".into(),
            vec![(nh * hd) as u64, d as u64],
            TensorRole::AttnOut,
            TensorSource::Stream2D { hf_name: "mtp.layers.0.self_attn.o_proj.weight".into(), nrows: d, cols: nh * hd },
        )?;
        add(
            "mtp.blk.0.attn_q_norm.weight".into(),
            vec![hd as u64],
            TensorRole::NormOrSsm1D,
            TensorSource::Norm1D { hf_name: "mtp.layers.0.self_attn.q_norm.weight".into(), add_one: true },
        )?;
        add(
            "mtp.blk.0.attn_k_norm.weight".into(),
            vec![hd as u64],
            TensorRole::NormOrSsm1D,
            TensorSource::Norm1D { hf_name: "mtp.layers.0.self_attn.k_norm.weight".into(), add_one: true },
        )?;
        add(
            "mtp.blk.0.ffn_gate.weight".into(),
            vec![d as u64, ff as u64],
            TensorRole::FfnGate,
            TensorSource::Stream2D { hf_name: "mtp.layers.0.mlp.gate_proj.weight".into(), nrows: ff, cols: d },
        )?;
        add(
            "mtp.blk.0.ffn_up.weight".into(),
            vec![d as u64, ff as u64],
            TensorRole::FfnUp,
            TensorSource::Stream2D { hf_name: "mtp.layers.0.mlp.up_proj.weight".into(), nrows: ff, cols: d },
        )?;
        add(
            "mtp.blk.0.ffn_down.weight".into(),
            vec![ff as u64, d as u64],
            TensorRole::FfnDown { i_layer: 0, n_layer: 1 },
            TensorSource::Stream2D { hf_name: "mtp.layers.0.mlp.down_proj.weight".into(), nrows: d, cols: ff },
        )?;
    }

    (base_kvs, plan)
    }
    };

    // 6. Compute per-target tensor layouts & write GGUF headers for all targets
    struct OutTarget {
        recipe: QuantRecipe,
        final_path: PathBuf,
        tmp_path: PathBuf,
        writer: BufWriter<File>,
        tensors: Vec<TargetTensor>,
        total_data_bytes: u64,
    }

    let mut outs: Vec<OutTarget> = Vec::with_capacity(opts.targets.len());
    let mut grand_total_bytes = 0u64;

    for (recipe, final_path) in &opts.targets {
        let mut cur_off = 0u64;
        let mut t_plan = Vec::with_capacity(plan.len());
        let mut by_ty: BTreeMap<String, (usize, u64)> = BTreeMap::new();
        for ps in &plan {
            let ty = pick_gtype(*recipe, ps.role, &ps.dims);
            let is_t = matches!(ty, GType::LQ4_64T | GType::LQ3_64T);
            let dims = if is_t && ps.dims.len() == 2 {
                vec![ps.dims[1], ps.dims[0]]
            } else {
                ps.dims.clone()
            };
            let n_bytes = tensor_byte_size(&dims, ty)?;
            let offset = cur_off;
            cur_off = align_up(cur_off + n_bytes, GGUF_ALIGN as u64);
            let e = by_ty.entry(ty.name()).or_default();
            e.0 += 1;
            e.1 += n_bytes;
            t_plan.push(TargetTensor { ty, dims, n_bytes, offset });
        }
        eprintln!(
            "[convert] target {} ({}): {} tensors, {:.2} GB",
            recipe.name(),
            final_path.display(),
            plan.len(),
            cur_off as f64 / 1e9,
        );
        for (k, (cnt, bytes)) in &by_ty {
            eprintln!("  {k:6}: {cnt:4} tensors ({:.2} GB)", *bytes as f64 / 1e9);
        }

        if let Some(parent) = final_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let tmp_path = final_path.with_extension(if recipe.is_llmrq() { "llmrq.part" } else { "gguf.part" });
        let out_file = File::create(&tmp_path).with_context(|| format!("create {}", tmp_path.display()))?;
        let mut writer = BufWriter::with_capacity(8 * 1024 * 1024, out_file);

        let extra_kv_cnt = if recipe.is_llmrq() {
            5
        } else if recipe.is_quantized() {
            2
        } else {
            1
        };
        let mut hdr = Vec::with_capacity(16 * 1024 * 1024);
        hdr.write_all(if recipe.is_llmrq() { b"LLMR" } else { b"GGUF" })?;
        hdr.write_all(&3u32.to_le_bytes())?;
        hdr.write_all(&(plan.len() as u64).to_le_bytes())?;
        hdr.write_all(&((base_kvs.len() + extra_kv_cnt) as u64).to_le_bytes())?;
        for (k, v) in &base_kvs {
            write_gguf_str(&mut hdr, k)?;
            v.write(&mut hdr)?;
        }
        write_gguf_str(&mut hdr, "general.file_type")?;
        KvVal::U32(recipe.file_type_id()).write(&mut hdr)?;
        if recipe.is_quantized() {
            write_gguf_str(&mut hdr, "general.quantization_version")?;
            KvVal::U32(2).write(&mut hdr)?;
        }
        if recipe.is_llmrq() {
            let v = if *recipe == QuantRecipe::LLMRQ3 { 2 } else { 1 };
            let fmt_s = if *recipe == QuantRecipe::LLMRQ3 { "LQ3_64" } else { "LQ4_64" };
            write_gguf_str(&mut hdr, "llmrq.version")?;
            KvVal::U32(v).write(&mut hdr)?;
            write_gguf_str(&mut hdr, "llmrq.format")?;
            KvVal::Str(fmt_s.into()).write(&mut hdr)?;
            write_gguf_str(&mut hdr, "llmrq.sparse_default")?;
            KvVal::F32(0.45).write(&mut hdr)?;
        }
        for (ps, tt) in plan.iter().zip(&t_plan) {
            write_gguf_str(&mut hdr, &ps.gguf_name)?;
            hdr.write_all(&(tt.dims.len() as u32).to_le_bytes())?;
            for &dim in &tt.dims {
                hdr.write_all(&dim.to_le_bytes())?;
            }
            hdr.write_all(&tt.ty.to_id().to_le_bytes())?;
            hdr.write_all(&tt.offset.to_le_bytes())?;
        }
        let hdr_pad = align_up(hdr.len() as u64, GGUF_ALIGN as u64) as usize - hdr.len();
        hdr.resize(hdr.len() + hdr_pad, 0);
        writer.write_all(&hdr)?;
        grand_total_bytes += cur_off;
        outs.push(OutTarget {
            recipe: *recipe,
            final_path: final_path.clone(),
            tmp_path,
            writer,
            tensors: t_plan,
            total_data_bytes: cur_off,
        });
    }
    drop(base_kvs);

    // quantize once per unique gtype across active targets
    let quantize_and_write = |src_f32: &[f32],
                              nrows: usize,
                              cols: usize,
                              ti: usize,
                              gpu: &mut Option<GpuQuant>,
                              outs: &mut [OutTarget],
                              written_per_target: &mut [u64]|
     -> Result<()> {
        // deduplicate target gtypes so shared quants run once
        let mut uniq: Vec<GType> = Vec::new();
        for o in outs.iter() {
            let ty = o.tensors[ti].ty;
            if !uniq.contains(&ty) {
                uniq.push(ty);
            }
        }
        let need_gpu = gpu.is_some() && uniq.iter().any(|&ty| ty != GType::F32);
        if need_gpu {
            gpu.as_mut().unwrap().upload_f32(src_f32)?;
        }
        let mut cache: Vec<(GType, Vec<u8>)> = Vec::with_capacity(uniq.len());
        for ty in uniq {
            let bytes = if ty == GType::F32 {
                // direct little-endian copy of f32 slice
                let raw = unsafe {
                    std::slice::from_raw_parts(src_f32.as_ptr() as *const u8, std::mem::size_of_val(src_f32))
                };
                raw.to_vec()
            } else if let Some(gq) = gpu.as_mut() {
                gq.quantize_uploaded(ty)?
            } else {
                quantize_tensor(src_f32, nrows, cols, ty)
            };
            cache.push((ty, bytes));
        }
        for (oi, o) in outs.iter_mut().enumerate() {
            let ty = o.tensors[ti].ty;
            let bytes = &cache.iter().find(|(t, _)| *t == ty).unwrap().1;
            o.writer.write_all(bytes)?;
            written_per_target[oi] += bytes.len() as u64;
        }
        Ok(())
    };

    // stream source tensors once, quantize on gpu, write all targets
    let grand_total = grand_total_bytes.max(1);
    let mut grand_written = 0u64;
    let zeros = [0u8; GGUF_ALIGN];

    for (ti, ps) in plan.iter().enumerate() {
        let mut w_t = vec![0u64; outs.len()];
        match &ps.src {
            TensorSource::Stream2D { hf_name, nrows, cols } => {
                let is_t = |ty: GType| matches!(ty, GType::LQ4_64T | GType::LQ3_64T);
                let any_trans = outs.iter().any(|o| is_t(o.tensors[ti].ty));
                let any_plain = outs.iter().any(|o| !is_t(o.tensors[ti].ty));
                if any_plain {
                    // stream in 4096-row chunks (~80 mb f32) to bound ram and vram usage
                    let chunk_rows = (4096usize).min(*nrows).max(1);
                    let mut fbuf = vec![0.0f32; chunk_rows * cols];
                    let mut r = 0;
                    while r < *nrows {
                        let nr = chunk_rows.min(*nrows - r);
                        let slice = &mut fbuf[..nr * cols];
                        st.read_rows_f32(hf_name, r, nr, slice)?;
                        // Only quantize & write non-transposed targets here
                        let mut uniq: Vec<GType> = Vec::new();
                        for o in outs.iter() {
                            let ty = o.tensors[ti].ty;
                            if !is_t(ty) && !uniq.contains(&ty) {
                                uniq.push(ty);
                            }
                        }
                        if gpu.is_some() && uniq.iter().any(|&ty| ty != GType::F32) {
                            gpu.as_mut().unwrap().upload_f32(slice)?;
                        }
                        let mut cache: Vec<(GType, Vec<u8>)> = Vec::with_capacity(uniq.len());
                        for ty in uniq {
                            let bytes = if ty == GType::F32 {
                                unsafe {
                                    std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice))
                                }
                                .to_vec()
                            } else if let Some(gq) = gpu.as_mut() {
                                gq.quantize_uploaded(ty)?
                            } else {
                                quantize_tensor(slice, nr, *cols, ty)
                            };
                            cache.push((ty, bytes));
                        }
                        for (oi, o) in outs.iter_mut().enumerate() {
                            let ty = o.tensors[ti].ty;
                            if !is_t(ty) {
                                let bytes = &cache.iter().find(|(t, _)| *t == ty).unwrap().1;
                                o.writer.write_all(bytes)?;
                                w_t[oi] += bytes.len() as u64;
                            }
                        }
                        r += nr;
                    }
                }
                if any_trans {
                    // transpose [nrows, cols] -> [cols, nrows] for neuron-major sparse swiglu
                    let (_, full) = st.read_f32(hf_name)?;
                    let trans = transpose_f32_2d(&full, *nrows, *cols);
                    drop(full);
                    let t_rows = *cols;
                    let t_cols = *nrows;
                    let mut uniq_t: Vec<GType> = Vec::new();
                    for o in outs.iter() {
                        let ty = o.tensors[ti].ty;
                        if is_t(ty) && !uniq_t.contains(&ty) {
                            uniq_t.push(ty);
                        }
                    }
                    let chunk_rows = (4096usize).min(t_rows).max(1);
                    let mut r = 0;
                    while r < t_rows {
                        let nr = chunk_rows.min(t_rows - r);
                        let slice = &trans[r * t_cols..(r + nr) * t_cols];
                        if let Some(gq) = gpu.as_mut() {
                            gq.upload_f32(slice)?;
                        }
                        let mut cache: Vec<(GType, Vec<u8>)> = Vec::with_capacity(uniq_t.len());
                        for &ty in &uniq_t {
                            let bytes = if let Some(gq) = gpu.as_mut() {
                                gq.quantize_uploaded(ty)?
                            } else {
                                quantize_tensor(slice, nr, t_cols, ty)
                            };
                            cache.push((ty, bytes));
                        }
                        for (oi, o) in outs.iter_mut().enumerate() {
                            let ty = o.tensors[ti].ty;
                            if is_t(ty) {
                                let bytes = &cache.iter().find(|(t, _)| *t == ty).unwrap().1;
                                o.writer.write_all(bytes)?;
                                w_t[oi] += bytes.len() as u64;
                            }
                        }
                        r += nr;
                    }
                }
            }
            TensorSource::Norm1D { hf_name, add_one } => {
                let (_, mut v) = st.read_f32(hf_name)?;
                if *add_one {
                    for x in &mut v {
                        *x += 1.0;
                    }
                }
                quantize_and_write(&v, 1, v.len(), ti, &mut gpu, &mut outs, &mut w_t)?;
            }
            TensorSource::SsmA { hf_name, nk, nv } => {
                let (_, v) = st.read_f32(hf_name)?;
                let mut r = reorder_v_rows(&v, *nk, *nv, 1, 1);
                for x in &mut r {
                    *x = -x.exp();
                }
                quantize_and_write(&r, 1, r.len(), ti, &mut gpu, &mut outs, &mut w_t)?;
            }
            TensorSource::SsmDt { hf_name, nk, nv } => {
                let (_, v) = st.read_f32(hf_name)?;
                let r = reorder_v_rows(&v, *nk, *nv, 1, 1);
                quantize_and_write(&r, 1, r.len(), ti, &mut gpu, &mut outs, &mut w_t)?;
            }
            TensorSource::SsmConv { hf_name, nk, nv, hk, hv, kernel } => {
                let (shape, v) = st.read_f32(hf_name)?;
                let c_dim = 2 * nk * hk + nv * hv;
                if v.len() != c_dim * kernel {
                    bail!("{hf_name}: unexpected conv1d shape {shape:?}");
                }
                let qk_elems = 2 * nk * hk * kernel;
                let mut out = Vec::with_capacity(v.len());
                out.extend_from_slice(&v[..qk_elems]);
                let v_reord = reorder_v_rows(&v[qk_elems..], *nk, *nv, *hv, *kernel);
                out.extend_from_slice(&v_reord);
                quantize_and_write(&out, c_dim, *kernel, ti, &mut gpu, &mut outs, &mut w_t)?;
            }
            TensorSource::MergeQkvZ { qkv_name, z_name, nk, nv, hk, hv, d } => {
                let (_, qkv) = st.read_f32(qkv_name)?;
                let qk_elems = 2 * nk * hk * d;
                let v_reord = reorder_v_rows(&qkv[qk_elems..], *nk, *nv, *hv, *d);
                let mut merged = Vec::with_capacity(qkv.len() + nv * hv * d);
                merged.extend_from_slice(&qkv[..qk_elems]);
                merged.extend_from_slice(&v_reord);
                drop(qkv);
                drop(v_reord);
                let (_, z) = st.read_f32(z_name)?;
                let z_reord = reorder_v_rows(&z, *nk, *nv, *hv, *d);
                merged.extend_from_slice(&z_reord);
                drop(z);
                drop(z_reord);
                let nrows = merged.len() / d;
                quantize_and_write(&merged, nrows, *d, ti, &mut gpu, &mut outs, &mut w_t)?;
            }
            TensorSource::MergeBetaAlpha { b_name, a_name, nk, nv, d } => {
                let (_, b) = st.read_f32(b_name)?;
                let b_reord = reorder_v_rows(&b, *nk, *nv, 1, *d);
                let (_, a) = st.read_f32(a_name)?;
                let a_reord = reorder_v_rows(&a, *nk, *nv, 1, *d);
                let mut merged = Vec::with_capacity(b_reord.len() + a_reord.len());
                merged.extend_from_slice(&b_reord);
                merged.extend_from_slice(&a_reord);
                quantize_and_write(&merged, 2 * nv, *d, ti, &mut gpu, &mut outs, &mut w_t)?;
            }
            TensorSource::SsmOut { hf_name, nrows, nk, nv, hv } => {
                let (_, v) = st.read_f32(hf_name)?;
                let reord = reorder_v_cols(&v, *nrows, *nk, *nv, *hv);
                quantize_and_write(&reord, *nrows, nv * hv, ti, &mut gpu, &mut outs, &mut w_t)?;
            }
            TensorSource::Rows { parts, cols } => {
                // chunks of whole rows, ~16M values each, across the parts in order
                let chunk = (16usize << 20).div_ceil(*cols).max(1);
                let mut fbuf = vec![0.0f32; chunk * cols];
                let mut filled = 0usize;
                for (name, r0, nr) in parts {
                    let mut r = 0;
                    while r < *nr {
                        let take = (chunk - filled).min(nr - r);
                        st.read_rows_f32(name, r0 + r, take, &mut fbuf[filled * cols..(filled + take) * cols])?;
                        filled += take;
                        r += take;
                        if filled == chunk {
                            quantize_and_write(&fbuf, chunk, *cols, ti, &mut gpu, &mut outs, &mut w_t)?;
                            filled = 0;
                        }
                    }
                }
                if filled > 0 {
                    quantize_and_write(&fbuf[..filled * cols], filled, *cols, ti, &mut gpu, &mut outs, &mut w_t)?;
                }
            }
            TensorSource::ConstF32(v) => {
                quantize_and_write(v, 1, v.len(), ti, &mut gpu, &mut outs, &mut w_t)?;
            }
        }
        for (oi, o) in outs.iter_mut().enumerate() {
            let expected = o.tensors[ti].n_bytes;
            if w_t[oi] != expected {
                bail!("{} ({}): wrote {} bytes, planned {expected}", ps.gguf_name, o.recipe.name(), w_t[oi]);
            }
            let pad = align_up(w_t[oi], GGUF_ALIGN as u64) - w_t[oi];
            if pad > 0 {
                o.writer.write_all(&zeros[..pad as usize])?;
            }
            grand_written += w_t[oi] + pad;
        }
        if ti == 0 || (ti + 1) % 25 == 0 || ti + 1 == plan.len() {
            let frac = grand_written as f32 / grand_total as f32;
            let dt = t0.elapsed().as_secs_f64().max(0.001);
            let detail = format!(
                "{}/{}  {:.2} GB  ({:.0} MB/s)  {}",
                ti + 1,
                plan.len(),
                grand_written as f64 / 1e9,
                grand_written as f64 / 1e6 / dt,
                ps.gguf_name,
            );
            crate::ui::progress("convert", frac, &detail);
        }
    }

    crate::ui::progress_done();
    for mut o in outs {
        let _ = o.total_data_bytes;
        o.writer.flush()?;
        drop(o.writer);
        if o.final_path.exists() {
            std::fs::remove_file(&o.final_path)?;
        }
        std::fs::rename(&o.tmp_path, &o.final_path)?;
        eprintln!(
            "[convert] {:6} -> {} ({:.2} GB)",
            o.recipe.name(),
            o.final_path.display(),
            std::fs::metadata(&o.final_path)?.len() as f64 / 1e9,
        );
    }
    eprintln!("[convert] all done in {:.1}s", t0.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v_head_reorder_matches_tiled() {
        // nk=2, nv=6 (nv_per_k=3), head_dim=2
        // HF grouped: [G0_v0, G0_v1, G0_v2, G1_v0, G1_v1, G1_v2]
        let src: Vec<f32> = (0..12).map(|i| i as f32).collect();
        // Expected tiled: [G0_v0 (0,1), G1_v0 (6,7), G0_v1 (2,3), G1_v1 (8,9), G0_v2 (4,5), G1_v2 (10,11)]
        let r = reorder_v_rows(&src, 2, 6, 2, 1);
        assert_eq!(r, vec![0., 1., 6., 7., 2., 3., 8., 9., 4., 5., 10., 11.]);
        let c = reorder_v_cols(&src, 1, 2, 6, 2);
        assert_eq!(c, r);
    }
}
