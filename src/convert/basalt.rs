//! Pure-Rust + CUDA GPU exporter for Basalt v2 (`.basalt`) NVFP4 model packs.
//!
//! Converts HuggingFace Qwen3.5 / Qwen3.8 safetensors checkpoints directly into self-contained
//! `.basalt` v2 packs runnable by `basalt` (`basalt.exe`, `basalt-bench.exe`, `basalt-probe.exe`),
//! with:
//! - 25-step least-squares GPU `NVFP4_PLANES` (type 45) quantization + 128x4 tiled UE4M3 scales
//! - Configurable LM head (`--head nvfp4` for 16 GB GPUs or `--head fp8` for per-row E4M3FN)
//! - Exact Basalt `qwen35` unmerged GDN layout, V-head reordering, `+1` RMSNorm offset, `-exp(A_log)`
//! - Embedded `tokenizer/*` sections, `vision/mmproj` + `vision/text_vocab` GGUFs (when present),
//!   and per-section SHA-256 digests in the 64 KiB v2 header.
use crate::convert::{align_up, parse_base_model, reorder_v_cols, reorder_v_rows, write_gguf_str, KvVal, Safetensors};
use crate::llm::gguf::GType;
use crate::llm::quant_gpu::GpuQuant;
use crate::err::{Context, Result};
use crate::json;
use crate::json::{Map, Value};
use crate::sys::bf16;
use crate::{anyhow, bail};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const BASALT_MAGIC: &[u8; 8] = b"BASALTMF";
const BASALT_VERSION: u32 = 2;
const HEADER_BYTES: u64 = 65536;
const SECTION_ALIGN: u64 = 2 * 1024 * 1024;
const TENSOR_ALIGN: u64 = 4096;
const GGUF_ALIGN: u64 = 32;

const TYPE_F32: u32 = 0;
const TYPE_BF16: u32 = 30;
const TYPE_F8_E4M3: u32 = 44;
const TYPE_NVFP4_PLANES: u32 = 45;

/// Exact llama.cpp `LLAMA_VOCAB_PRE_TYPE_QWEN35` regex shipped in Basalt's `tokenizer/tokenizer.json`.
const QWEN35_PRE_PATTERN: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadQuant {
    /// NVFP4_PLANES (type 45) + scalar F32 `output.scale`: ~13.46 GiB VRAM for 27B (fits 16 GB GPUs cleanly).
    Nvfp4,
    /// F8_E4M3 (type 44) + per-row F32 `output.scale`: ~13.98 GiB VRAM for 27B (highest head precision).
    Fp8,
}

impl HeadQuant {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "nvfp4" | "fp4" => Ok(Self::Nvfp4),
            "fp8" | "f8" | "e4m3" => Ok(Self::Fp8),
            _ => bail!("unknown --head '{s}' (supported: nvfp4, fp8)"),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Nvfp4 => "nvfp4",
            Self::Fp8 => "fp8",
        }
    }
}

pub struct BasaltExportOpts {
    pub input_dir: PathBuf,
    pub output_path: PathBuf,
    pub head: HeadQuant,
    pub model_name: Option<String>,
    pub include_vision: bool,
}

// sha-256 (fips 180-4)

struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];

    fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    #[inline]
    fn compress(h: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([block[4 * i], block[4 * i + 1], block[4 * i + 2], block[4 * i + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(Self::K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                Self::compress(&mut self.h, &self.buf);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: &[u8; 64] = data[..64].try_into().unwrap();
            Self::compress(&mut self.h, block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bits = self.total_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            Self::compress(&mut self.h, &self.buf);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bits.to_be_bytes());
        Self::compress(&mut self.h, &self.buf);
        let mut out = [0u8; 32];
        for (i, &w) in self.h.iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&w.to_be_bytes());
        }
        out
    }

    fn digest(data: &[u8]) -> [u8; 32] {
        let mut s = Self::new();
        s.update(data);
        s.finalize()
    }

    fn hex(digest: &[u8; 32]) -> String {
        let mut s = String::with_capacity(64);
        for b in digest {
            use std::fmt::Write as _;
            let _ = write!(s, "{b:02x}");
        }
        s
    }
}

fn fingerprint_file(path: &Path) -> Result<(u64, String)> {
    const CHUNK: u64 = 64 * 1024 * 1024;
    let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let size = f.metadata()?.len();
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    let mut read_n = |f: &mut File, mut left: u64| -> Result<()> {
        while left > 0 {
            let k = left.min(buf.len() as u64) as usize;
            f.read_exact(&mut buf[..k])?;
            h.update(&buf[..k]);
            left -= k as u64;
        }
        Ok(())
    };
    if size <= 2 * CHUNK {
        read_n(&mut f, size)?;
    } else {
        read_n(&mut f, CHUNK)?;
        f.seek(SeekFrom::Start(size - CHUNK))?;
        read_n(&mut f, CHUNK)?;
    }
    h.update(&size.to_le_bytes());
    Ok((size, Sha256::hex(&h.finalize())))
}

// basalt v2 container writer

struct SectionRec {
    name: String,
    offset: u64,
    bytes: u64,
    sha256: [u8; 32],
}

struct ActiveSection {
    name: String,
    start: u64,
    hasher: Sha256,
}

struct BasaltWriter {
    part_path: PathBuf,
    final_path: PathBuf,
    w: BufWriter<File>,
    pos: u64,
    sections: Vec<SectionRec>,
    active: Option<ActiveSection>,
}

impl BasaltWriter {
    fn create(final_path: &Path) -> Result<Self> {
        if let Some(parent) = final_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let mut part_os = final_path.as_os_str().to_os_string();
        part_os.push(".part");
        let part_path = PathBuf::from(part_os);
        let f = File::create(&part_path).with_context(|| format!("create {}", part_path.display()))?;
        let mut w = BufWriter::with_capacity(8 * 1024 * 1024, f);
        w.write_all(&vec![0u8; HEADER_BYTES as usize])?;
        Ok(Self {
            part_path,
            final_path: final_path.to_path_buf(),
            w,
            pos: HEADER_BYTES,
            sections: Vec::new(),
            active: None,
        })
    }

    fn write_zeros_raw(&mut self, mut n: u64) -> Result<()> {
        static ZEROS: [u8; 65536] = [0u8; 65536];
        while n > 0 {
            let k = (n as usize).min(ZEROS.len());
            self.w.write_all(&ZEROS[..k])?;
            self.pos += k as u64;
            n -= k as u64;
        }
        Ok(())
    }

    fn begin_section(&mut self, name: &str) -> Result<()> {
        if self.active.is_some() {
            bail!("BasaltWriter: section already open");
        }
        if name.len() >= 64 {
            bail!("BasaltWriter: section name too long: {name}");
        }
        let aligned = align_up(self.pos, SECTION_ALIGN);
        if aligned > self.pos {
            self.write_zeros_raw(aligned - self.pos)?;
        }
        self.active = Some(ActiveSection {
            name: name.to_string(),
            start: self.pos,
            hasher: Sha256::new(),
        });
        Ok(())
    }

    fn sec_offset(&self) -> u64 {
        let a = self.active.as_ref().expect("no active section");
        self.pos - a.start
    }

    fn write_sec(&mut self, data: &[u8]) -> Result<()> {
        let a = self.active.as_mut().expect("no active section");
        self.w.write_all(data)?;
        a.hasher.update(data);
        self.pos += data.len() as u64;
        Ok(())
    }

    fn pad_sec_to(&mut self, align: u64) -> Result<u64> {
        static ZEROS: [u8; 4096] = [0u8; 4096];
        let rel = self.sec_offset();
        let target = align_up(rel, align);
        let mut pad = target - rel;
        while pad > 0 {
            let k = (pad as usize).min(ZEROS.len());
            self.write_sec(&ZEROS[..k])?;
            pad -= k as u64;
        }
        Ok(target)
    }

    fn end_section(&mut self) -> Result<u64> {
        let a = self.active.take().ok_or_else(|| anyhow!("no active section"))?;
        let bytes = self.pos - a.start;
        let sha256 = a.hasher.finalize();
        eprintln!(
            "[basalt] section {:<24} off={:>14}  size={:>12} ({:.2} MiB)",
            a.name,
            a.start,
            bytes,
            bytes as f64 / (1024.0 * 1024.0),
        );
        self.sections.push(SectionRec {
            name: a.name,
            offset: a.start,
            bytes,
            sha256,
        });
        Ok(bytes)
    }

    fn add_bytes(&mut self, name: &str, data: &[u8]) -> Result<()> {
        self.begin_section(name)?;
        self.write_sec(data)?;
        self.end_section()?;
        Ok(())
    }

    fn finish(mut self) -> Result<u64> {
        if self.active.is_some() {
            bail!("BasaltWriter::finish called with an open section");
        }
        self.w.flush()?;
        let file_bytes = self.pos;
        let mut head = vec![0u8; HEADER_BYTES as usize];
        // FileHeader (64 bytes): magic[8], version u32, n_sections u32, file_bytes u64, reserved[40]
        head[0..8].copy_from_slice(BASALT_MAGIC);
        head[8..12].copy_from_slice(&BASALT_VERSION.to_le_bytes());
        head[12..16].copy_from_slice(&(self.sections.len() as u32).to_le_bytes());
        head[16..24].copy_from_slice(&file_bytes.to_le_bytes());
        for (i, s) in self.sections.iter().enumerate() {
            let base = 64 + i * 128;
            if base + 128 > head.len() {
                bail!("too many sections in .basalt header ({})", self.sections.len());
            }
            let nb = s.name.as_bytes();
            head[base..base + nb.len()].copy_from_slice(nb);
            head[base + 64..base + 72].copy_from_slice(&s.offset.to_le_bytes());
            head[base + 72..base + 80].copy_from_slice(&s.bytes.to_le_bytes());
            head[base + 80..base + 112].copy_from_slice(&s.sha256);
        }
        let mut f = self.w.into_inner()?;
        f.seek(SeekFrom::Start(0))?;
        f.write_all(&head)?;
        f.sync_all()?;
        drop(f);
        if self.final_path.exists() {
            let _ = std::fs::remove_file(&self.final_path);
        }
        std::fs::rename(&self.part_path, &self.final_path)
            .with_context(|| format!("rename {} -> {}", self.part_path.display(), self.final_path.display()))?;
        Ok(file_bytes)
    }
}

// helpers

fn f32_slice_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn f32_slice_to_bf16_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&bf16::from_f32(x).to_le_bytes());
    }
    out
}

fn parse_license_frontmatter(dir: &Path) -> Option<String> {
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
        if let Some(rest) = t.strip_prefix("license:") {
            let v = rest.trim().trim_matches('"').trim_matches('\'');
            if !v.is_empty() {
                return Some(v.to_string());
            }
        }
    }
    None
}

struct TensorEntry {
    ty_name: &'static str,
    ty_id: u32,
    shape: Vec<u64>,
    bytes: u64,
    offset: u64,
}

fn record_tensor(
    map: &mut BTreeMap<String, TensorEntry>,
    name: impl Into<String>,
    ty_name: &'static str,
    ty_id: u32,
    shape: Vec<u64>,
    bytes: u64,
    offset: u64,
) {
    map.insert(
        name.into(),
        TensorEntry { ty_name, ty_id, shape, bytes, offset },
    );
}

/// Write a `[rows, cols]` f32 matrix as `NVFP4_PLANES` (type 45) + `<stem>.scale` (`F32 [1]`).
fn write_nvfp4_matrix(
    w: &mut BasaltWriter,
    gpu: &mut GpuQuant,
    tens: &mut BTreeMap<String, TensorEntry>,
    gname: &str,
    data: &[f32],
    rows: usize,
    cols: usize,
) -> Result<()> {
    if rows % 128 != 0 || cols % 64 != 0 {
        bail!("{gname}: NVFP4_PLANES requires rows%128==0 and cols%64==0, got [{rows}, {cols}]");
    }
    let amax = data.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
    let gs = if amax > 0.0 { amax / (6.0 * 448.0) } else { 1.0f32 };

    let off = w.pad_sec_to(TENSOR_ALIGN)?;
    let chunk_rows = 4096usize.min(rows);
    let mut all_scales = Vec::with_capacity(rows * cols / 16);
    let mut r0 = 0usize;
    while r0 < rows {
        let nr = chunk_rows.min(rows - r0);
        let (codes, scales) = gpu.quantize_nvfp4_chunk(&data[r0 * cols..(r0 + nr) * cols], nr, cols, gs)?;
        w.write_sec(&codes)?;
        all_scales.extend_from_slice(&scales);
        r0 += nr;
    }
    w.write_sec(&all_scales)?;
    let nbytes = (rows as u64) * (cols as u64) / 64 * 36;
    record_tensor(tens, gname, "NVFP4_PLANES", TYPE_NVFP4_PLANES, vec![cols as u64, rows as u64], nbytes, off);

    let scale_name = format!("{}.scale", gname.trim_end_matches(".weight"));
    let soff = w.pad_sec_to(TENSOR_ALIGN)?;
    w.write_sec(&gs.to_le_bytes())?;
    record_tensor(tens, scale_name, "F32", TYPE_F32, vec![1], 4, soff);
    Ok(())
}

/// Write a tiny GGUF v3 file (metadata only, 0 tensors) for `vision/text_vocab`.
fn build_text_vocab_gguf(kvs: &[(String, KvVal)]) -> Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(16 * 1024 * 1024);
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes()); // n_tensors = 0
    buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in kvs {
        write_gguf_str(&mut buf, k)?;
        v.write(&mut buf)?;
    }
    let aligned = align_up(buf.len() as u64, GGUF_ALIGN) as usize;
    buf.resize(aligned, 0);
    Ok(buf)
}

/// Stream the Qwen3-VL vision projector GGUF (`clip` / `qwen3vl_merger`) into `vision/mmproj`.
fn write_vision_mmproj(
    w: &mut BasaltWriter,
    st: &Safetensors,
    dir: &Path,
    cfg_root: &Value,
    model_name: &str,
) -> Result<()> {
    let vc = cfg_root
        .get("vision_config")
        .ok_or_else(|| anyhow!("missing vision_config"))?;
    let u = |k: &str| -> Result<u32> {
        vc.get(k)
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
            .ok_or_else(|| anyhow!("vision_config missing '{k}'"))
    };
    let depth = u("depth")? as usize;
    let out_dim = u("out_hidden_size")?;
    let patch_size = u("patch_size")?;
    let hidden = u("hidden_size")?;
    let ff = u("intermediate_size")?;
    let n_heads = u("num_heads")?;
    let merge = u("spatial_merge_size")?;

    // Read image_mean / image_std from preprocessor_config.json or processor_config.json
    let (img_mean, img_std) = {
        let mut mean = vec![0.5f32, 0.5, 0.5];
        let mut std = vec![0.5f32, 0.5, 0.5];
        let parse_vec = |v: &Value| -> Option<Vec<f32>> {
            v.as_array()
                .map(|a| a.iter().filter_map(|x| x.as_f64().map(|f| f as f32)).collect())
                .filter(|v: &Vec<f32>| v.len() == 3)
        };
        if let Ok(txt) = std::fs::read_to_string(dir.join("preprocessor_config.json")) {
            if let Ok(j) = json::from_str(&txt) {
                if let Some(m) = j.get("image_mean").and_then(parse_vec) { mean = m; }
                if let Some(s) = j.get("image_std").and_then(parse_vec) { std = s; }
            }
        } else if let Ok(txt) = std::fs::read_to_string(dir.join("processor_config.json")) {
            if let Ok(j) = json::from_str(&txt) {
                let ip = j.get("image_processor").unwrap_or(&j);
                if let Some(m) = ip.get("image_mean").and_then(parse_vec) { mean = m; }
                if let Some(s) = ip.get("image_std").and_then(parse_vec) { std = s; }
            }
        }
        (mean, std)
    };

    let kvs: Vec<(String, KvVal)> = vec![
        ("general.architecture".into(), KvVal::Str("clip".into())),
        ("general.type".into(), KvVal::Str("mmproj".into())),
        ("general.name".into(), KvVal::Str(format!("{model_name} (mmproj)"))),
        ("clip.has_vision_encoder".into(), KvVal::Bool(true)),
        ("clip.projector_type".into(), KvVal::Str("qwen3vl_merger".into())),
        ("clip.use_gelu".into(), KvVal::Bool(true)),
        ("clip.vision.projection_dim".into(), KvVal::U32(out_dim)),
        ("clip.vision.image_size".into(), KvVal::U32(768)),
        ("clip.vision.patch_size".into(), KvVal::U32(patch_size)),
        ("clip.vision.embedding_length".into(), KvVal::U32(hidden)),
        ("clip.vision.feed_forward_length".into(), KvVal::U32(ff)),
        ("clip.vision.block_count".into(), KvVal::U32(depth as u32)),
        ("clip.vision.attention.head_count".into(), KvVal::U32(n_heads)),
        ("clip.vision.attention.layer_norm_epsilon".into(), KvVal::F32(1e-6)),
        ("clip.vision.spatial_merge_size".into(), KvVal::U32(merge)),
        ("clip.vision.image_mean".into(), KvVal::ArrF32(img_mean)),
        ("clip.vision.image_std".into(), KvVal::ArrF32(img_std)),
    ];

    const VBLOCK: [(&str, &str, bool); 12] = [
        ("attn.qkv.weight", "attn_qkv.weight", true),
        ("attn.qkv.bias", "attn_qkv.bias", false),
        ("attn.proj.weight", "attn_out.weight", true),
        ("attn.proj.bias", "attn_out.bias", false),
        ("mlp.linear_fc1.weight", "ffn_up.weight", true),
        ("mlp.linear_fc1.bias", "ffn_up.bias", false),
        ("mlp.linear_fc2.weight", "ffn_down.weight", true),
        ("mlp.linear_fc2.bias", "ffn_down.bias", false),
        ("norm1.weight", "ln1.weight", false),
        ("norm1.bias", "ln1.bias", false),
        ("norm2.weight", "ln2.weight", false),
        ("norm2.bias", "ln2.bias", false),
    ];
    const VGLOBAL: [(&str, &str, bool); 8] = [
        ("model.visual.merger.norm.weight", "v.post_ln.weight", false),
        ("model.visual.merger.norm.bias", "v.post_ln.bias", false),
        ("model.visual.merger.linear_fc1.weight", "mm.0.weight", true),
        ("model.visual.merger.linear_fc1.bias", "mm.0.bias", false),
        ("model.visual.merger.linear_fc2.weight", "mm.2.weight", true),
        ("model.visual.merger.linear_fc2.bias", "mm.2.bias", false),
        ("model.visual.patch_embed.proj.bias", "v.patch_embd.bias", false),
        ("model.visual.pos_embed.weight", "v.position_embd.weight", false),
    ];

    enum VSrc {
        Direct { hf: String, as_bf16: bool },
        PatchSlice { hf: String, t_idx: usize },
    }
    struct VPlan {
        gname: String,
        dims: Vec<u64>,
        ty_id: u32,
        bytes: u64,
        offset: u64,
        src: VSrc,
    }

    let mut plan: Vec<VPlan> = Vec::new();
    let mut cur_off = 0u64;
    let mut push_direct = |gname: String, hf: String, as_bf16: bool| -> Result<()> {
        let info = st.info(&hf)?;
        let dims: Vec<u64> = info.shape.iter().rev().map(|&x| x as u64).collect();
        let elems: u64 = dims.iter().product();
        let bytes = elems * if as_bf16 { 2 } else { 4 };
        let offset = align_up(cur_off, GGUF_ALIGN);
        cur_off = offset + bytes;
        plan.push(VPlan {
            gname,
            dims,
            ty_id: if as_bf16 { TYPE_BF16 } else { TYPE_F32 },
            bytes,
            offset,
            src: VSrc::Direct { hf, as_bf16 },
        });
        Ok(())
    };

    for l in 0..depth {
        for (src_k, dst_k, as_bf16) in VBLOCK {
            push_direct(format!("v.blk.{l}.{dst_k}"), format!("model.visual.blocks.{l}.{src_k}"), as_bf16)?;
        }
    }
    for (hf, gname, as_bf16) in VGLOBAL {
        push_direct(gname.to_string(), hf.to_string(), as_bf16)?;
    }
    // Patch embed 5D [out, 3, t=2, 16, 16] -> two 4D F32 tensors [16, 16, 3, out]
    let pw_hf = "model.visual.patch_embed.proj.weight";
    let pw_shape = st.info(pw_hf)?.shape.clone();
    if pw_shape.len() != 5 || pw_shape[2] != 2 {
        bail!("{pw_hf}: unexpected shape {pw_shape:?}");
    }
    let slice_dims = vec![pw_shape[4] as u64, pw_shape[3] as u64, pw_shape[1] as u64, pw_shape[0] as u64];
    let slice_bytes: u64 = slice_dims.iter().product::<u64>() * 4;
    for (t_idx, gname) in [(0usize, "v.patch_embd.weight"), (1usize, "v.patch_embd.weight.1")] {
        let offset = align_up(cur_off, GGUF_ALIGN);
        cur_off = offset + slice_bytes;
        plan.push(VPlan {
            gname: gname.to_string(),
            dims: slice_dims.clone(),
            ty_id: TYPE_F32,
            bytes: slice_bytes,
            offset,
            src: VSrc::PatchSlice { hf: pw_hf.to_string(), t_idx },
        });
    }

    // Build GGUF v3 header
    let mut hdr = Vec::with_capacity(64 * 1024);
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(plan.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in &kvs {
        write_gguf_str(&mut hdr, k)?;
        v.write(&mut hdr)?;
    }
    for t in &plan {
        write_gguf_str(&mut hdr, &t.gname)?;
        hdr.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for &dim in &t.dims {
            hdr.extend_from_slice(&dim.to_le_bytes());
        }
        hdr.extend_from_slice(&t.ty_id.to_le_bytes());
        hdr.extend_from_slice(&t.offset.to_le_bytes());
    }
    let data_start = align_up(hdr.len() as u64, GGUF_ALIGN) as usize;
    hdr.resize(data_start, 0);

    // Stream section
    w.begin_section("vision/mmproj")?;
    w.write_sec(&hdr)?;
    let mut written = 0u64;
    let mut pw_cache: Option<(Vec<usize>, Vec<f32>)> = None;
    for t in &plan {
        if t.offset > written {
            w.write_sec(&vec![0u8; (t.offset - written) as usize])?;
            written = t.offset;
        }
        match &t.src {
            VSrc::Direct { hf, as_bf16 } => {
                let (_, vals) = st.read_f32(hf)?;
                let raw = if *as_bf16 { f32_slice_to_bf16_bytes(&vals) } else { f32_slice_to_bytes(&vals) };
                if raw.len() as u64 != t.bytes {
                    bail!("vision tensor {} byte mismatch", t.gname);
                }
                w.write_sec(&raw)?;
            }
            VSrc::PatchSlice { hf, t_idx } => {
                if pw_cache.is_none() {
                    pw_cache = Some(st.read_f32(hf)?);
                }
                let (sh, pw) = pw_cache.as_ref().unwrap();
                let (c_out, c_in, t_dim, kh, kw) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
                let spatial = kh * kw;
                let mut slice = Vec::with_capacity(c_out * c_in * spatial);
                for o in 0..c_out {
                    for ci in 0..c_in {
                        let base = ((o * c_in + ci) * t_dim + *t_idx) * spatial;
                        slice.extend_from_slice(&pw[base..base + spatial]);
                    }
                }
                let raw = f32_slice_to_bytes(&slice);
                w.write_sec(&raw)?;
            }
        }
        written += t.bytes;
    }
    w.end_section()?;
    Ok(())
}

// exporter

/// Convert a HuggingFace Qwen3.5 / Qwen3.8 safetensors directory into a `.basalt` v2 NVFP4 pack
/// on the GPU.
pub fn export_hf_to_basalt(opts: &BasaltExportOpts) -> Result<()> {
    let t0 = Instant::now();
    let dir = &opts.input_dir;
    let mut gpu = GpuQuant::new().context("Basalt NVFP4 export requires a CUDA GPU")?;

    // 1. Parse config.json
    let cfg_bytes = std::fs::read(dir.join("config.json"))
        .with_context(|| format!("read {}/config.json", dir.display()))?;
    let cfg_sha256 = Sha256::hex(&Sha256::digest(&cfg_bytes));
    let cfg_root: Value = json::from_slice(&cfg_bytes)?;
    let tcfg = cfg_root.get("text_config").unwrap_or(&cfg_root);
    let text_type = tcfg.get("model_type").and_then(|v| v.as_str()).unwrap_or("");
    if text_type != "qwen3_5_text" {
        bail!("unsupported text model_type '{text_type}' (expected 'qwen3_5_text')");
    }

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

    let d = u("hidden_size")?;
    let n_layer = u("num_hidden_layers")?;
    let ff = u("intermediate_size")?;
    let nh = u("num_attention_heads")?;
    let nkv = u("num_key_value_heads")?;
    let hd = u("head_dim").unwrap_or(d / nh);
    let vocab_size = u("vocab_size")?;
    let ctx_len = u("max_position_embeddings").unwrap_or(262144);
    let eps = f("rms_norm_eps", 1e-6) as f32;
    let full_attn_interval = u("full_attention_interval").unwrap_or(4);
    let conv_kernel = u("linear_conv_kernel_dim").unwrap_or(4);
    let hk = u("linear_key_head_dim").unwrap_or(128);
    let hv = u("linear_value_head_dim").unwrap_or(128);
    let nk = u("linear_num_key_heads")?;
    let nv = u("linear_num_value_heads")?;
    let mtp_layers = tcfg.get("mtp_num_hidden_layers").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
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
    let partial_rot = rope_params
        .and_then(|r| r.get("partial_rotary_factor"))
        .and_then(|v| v.as_f64())
        .unwrap_or_else(|| f("partial_rotary_factor", 0.25));
    let n_rot = ((hd as f64) * partial_rot).round() as usize;
    let mut mrope: Vec<i32> = rope_params
        .and_then(|r| r.get("mrope_section"))
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_i64().map(|v| v as i32)).collect())
        .unwrap_or_else(|| vec![11, 11, 10]);
    while mrope.len() < 4 {
        mrope.push(0);
    }
    mrope.truncate(4);

    let layer_types: Vec<bool> = match tcfg.get("layer_types").and_then(|v| v.as_array()) {
        Some(a) if a.len() == n_layer => a.iter().map(|v| v.as_str() == Some("linear_attention")).collect(),
        _ => (0..n_layer).map(|il| (il + 1) % full_attn_interval != 0).collect(),
    };

    let image_token_id = cfg_root.get("image_token_id").and_then(|v| v.as_u64()).unwrap_or(248056) as u32;
    let video_token_id = cfg_root.get("video_token_id").and_then(|v| v.as_u64()).unwrap_or(248057) as u32;
    let vision_start_token_id = cfg_root.get("vision_start_token_id").and_then(|v| v.as_u64()).unwrap_or(248053) as u32;

    // 2. Open safetensors
    let st = Safetensors::open(dir)?;
    let prefix = if st.has("model.language_model.embed_tokens.weight") {
        "model.language_model."
    } else if st.has("model.embed_tokens.weight") {
        "model."
    } else {
        bail!("cannot find embed_tokens.weight in safetensors");
    };
    let has_vision = opts.include_vision
        && cfg_root.get("vision_config").is_some()
        && st.has("model.visual.blocks.0.attn.qkv.weight");

    let model_name = opts.model_name.clone().unwrap_or_else(|| {
        dir.file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .trim_end_matches("-hf")
            .to_string()
            + " NVFP4"
    });

    eprintln!(
        "[basalt] exporting '{}' ({n_layer} layers, D={d}, FF={ff}, vocab={vocab_size}, head={}, vision={}) -> {}",
        model_name,
        opts.head.name(),
        has_vision,
        opts.output_path.display()
    );

    // 3. Parse tokenizer files
    let tok_txt = std::fs::read_to_string(dir.join("tokenizer.json"))
        .with_context(|| format!("read {}/tokenizer.json", dir.display()))?;
    let tok_json: Value = json::from_str(&tok_txt)?;
    let tok_cfg: Value = std::fs::read_to_string(dir.join("tokenizer_config.json"))
        .ok()
        .and_then(|s| json::from_str(&s).ok())
        .unwrap_or(Value::Null);
    let gen_cfg: Value = std::fs::read_to_string(dir.join("generation_config.json"))
        .ok()
        .and_then(|s| json::from_str(&s).ok())
        .unwrap_or(Value::Null);

    let mut rev: HashMap<usize, String> = HashMap::with_capacity(vocab_size);
    let mut added_special: HashMap<usize, bool> = HashMap::new();
    if let Some(vmap) = tok_json.get("model").and_then(|m| m.get("vocab")).and_then(|v| v.as_object()) {
        for (tok, id) in vmap {
            if let Some(i) = id.as_u64() {
                rev.insert(i as usize, tok.clone());
            }
        }
    }
    if let Some(added) = tok_json.get("added_tokens").and_then(|v| v.as_array()) {
        for a in added {
            if let (Some(id), Some(content)) = (a.get("id").and_then(|v| v.as_u64()), a.get("content").and_then(|v| v.as_str())) {
                let sp = a.get("special").and_then(|v| v.as_bool()).unwrap_or(false)
                    || (content.starts_with("<|") && content.ends_with("|>"));
                rev.insert(id as usize, content.to_string());
                added_special.insert(id as usize, sp);
            }
        }
    }
    let mut tokens = Vec::with_capacity(vocab_size);
    let mut token_types = Vec::with_capacity(vocab_size);
    let mut tok_to_id: HashMap<String, usize> = HashMap::with_capacity(vocab_size);
    for id in 0..vocab_size {
        if let Some(t) = rev.get(&id) {
            tokens.push(t.clone());
            let ty = if let Some(&sp) = added_special.get(&id) {
                if sp { 3i32 } else { 4i32 }
            } else {
                1i32
            };
            token_types.push(ty);
            tok_to_id.insert(t.clone(), id);
        } else {
            let pad = format!("[PAD{id}]");
            tok_to_id.insert(pad.clone(), id);
            tokens.push(pad);
            token_types.push(5i32);
        }
    }
    let mut merges = Vec::new();
    if let Some(arr) = tok_json.get("model").and_then(|m| m.get("merges")).and_then(|v| v.as_array()) {
        merges.reserve(arr.len());
        for m in arr {
            if let Some(s) = m.as_str() {
                merges.push(s.to_string());
            } else if let Some(pair) = m.as_array() {
                if pair.len() == 2 {
                    if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                        merges.push(format!("{a} {b}"));
                    }
                }
            }
        }
    }

    let resolve_tok_id = |key: &str| -> Option<u32> {
        let v = tok_cfg.get(key)?;
        let s = v.as_str().or_else(|| v.get("content").and_then(|c| c.as_str()))?;
        tok_to_id.get(s).map(|&id| id as u32)
    };
    let eos_id = resolve_tok_id("eos_token")
        .or_else(|| cfg_root.get("eos_token_id").and_then(|v| v.as_u64()).map(|v| v as u32));
    let pad_id = resolve_tok_id("pad_token")
        .or_else(|| cfg_root.get("pad_token_id").and_then(|v| v.as_u64()).map(|v| v as u32));
    let bos_id = resolve_tok_id("bos_token")
        .or_else(|| gen_cfg.get("bos_token_id").and_then(|v| v.as_u64()).map(|v| v as u32))
        .or_else(|| tcfg.get("bos_token_id").and_then(|v| v.as_u64()).map(|v| v as u32));
    let add_bos = tok_cfg.get("add_bos_token").and_then(|v| v.as_bool()).unwrap_or(false);
    let chat_template = std::fs::read_to_string(dir.join("chat_template.jinja"))
        .ok()
        .or_else(|| tok_cfg.get("chat_template").and_then(|v| v.as_str()).map(|s| s.to_string()))
        .map(|s| s.replace("\r\n", "\n"));

    // 4. Build `gguf_kv` (both serde_json::Map for `meta` and Vec<(String, KvVal)> for `vision/text_vocab`)
    struct KvBuilder {
        json: Map<String, Value>,
        gguf: Vec<(String, KvVal)>,
    }
    impl KvBuilder {
        fn new() -> Self { Self { json: Map::new(), gguf: Vec::new() } }
        fn str(&mut self, k: &str, v: String) {
            self.json.insert(k.to_string(), Value::String(v.clone()));
            self.gguf.push((k.to_string(), KvVal::Str(v)));
        }
        fn u32(&mut self, k: &str, v: u32) {
            self.json.insert(k.to_string(), json!(v));
            self.gguf.push((k.to_string(), KvVal::U32(v)));
        }
        fn f32(&mut self, k: &str, v: f32) {
            self.json.insert(k.to_string(), json!(v as f64));
            self.gguf.push((k.to_string(), KvVal::F32(v)));
        }
        fn bool(&mut self, k: &str, v: bool) {
            self.json.insert(k.to_string(), Value::Bool(v));
            self.gguf.push((k.to_string(), KvVal::Bool(v)));
        }
        fn arr_i32(&mut self, k: &str, v: Vec<i32>) {
            self.json.insert(k.to_string(), json!(v));
            self.gguf.push((k.to_string(), KvVal::ArrI32(v)));
        }
        fn arr_bool(&mut self, k: &str, v: Vec<bool>) {
            self.json.insert(k.to_string(), json!(v));
            self.gguf.push((k.to_string(), KvVal::ArrBool(v)));
        }
        fn arr_str(&mut self, k: &str, v: Vec<String>) {
            self.json.insert(k.to_string(), json!(v));
            self.gguf.push((k.to_string(), KvVal::ArrStr(v)));
        }
    }
    let mut kv = KvBuilder::new();

    kv.str("general.architecture", "qwen35".into());
    kv.str("general.type", "model".into());
    kv.str("general.name", model_name.clone());
    if let Some(tk) = gen_cfg.get("top_k").and_then(|v| v.as_u64()) {
        kv.u32("general.sampling.top_k", tk as u32);
    }
    if let Some(tp) = gen_cfg.get("top_p").and_then(|v| v.as_f64()) {
        kv.f32("general.sampling.top_p", tp as f32);
    }
    if let Some(temp) = gen_cfg.get("temperature").and_then(|v| v.as_f64()) {
        kv.f32("general.sampling.temp", temp as f32);
    }
    let license = parse_license_frontmatter(dir).unwrap_or_default();
    if !license.is_empty() {
        kv.str("general.license", license.clone());
    }
    if let Some(bm) = parse_base_model(dir) {
        kv.u32("general.base_model.count", 1);
        let (org, repo) = match bm.split_once('/') {
            Some((o, r)) => (Some(o), r),
            None => (None, bm.as_str()),
        };
        kv.str("general.base_model.0.name", repo.replace('-', " "));
        if let Some(o) = org {
            kv.str("general.base_model.0.organization", o.to_string());
        }
        kv.str("general.base_model.0.repo_url", format!("https://huggingface.co/{bm}"));
    }
    kv.u32("qwen35.block_count", n_layer as u32);
    kv.u32("qwen35.context_length", ctx_len as u32);
    kv.u32("qwen35.embedding_length", d as u32);
    kv.u32("qwen35.feed_forward_length", ff as u32);
    kv.u32("qwen35.attention.head_count", nh as u32);
    kv.u32("qwen35.attention.head_count_kv", nkv as u32);
    kv.u32("qwen35.attention.key_length", hd as u32);
    kv.u32("qwen35.attention.value_length", hd as u32);
    kv.f32("qwen35.attention.layer_norm_rms_epsilon", eps);
    kv.u32("qwen35.rope.dimension_count", n_rot as u32);
    kv.arr_i32("qwen35.rope.dimension_sections", mrope.clone());
    kv.f32("qwen35.rope.freq_base", rope_theta);
    kv.u32("qwen35.ssm.conv_kernel", conv_kernel as u32);
    kv.u32("qwen35.ssm.state_size", hk as u32);
    kv.u32("qwen35.ssm.group_count", nk as u32);
    kv.u32("qwen35.ssm.time_step_rank", nv as u32);
    kv.u32("qwen35.ssm.inner_size", (nv * hv) as u32);
    kv.arr_bool("qwen35.attention.recurrent_layers", layer_types.clone());
    kv.u32("qwen35.full_attention_interval", full_attn_interval as u32);
    kv.u32("qwen35.nextn_predict_layers", mtp_layers);
    kv.u32("qwen35.image_token_id", image_token_id);
    kv.u32("qwen35.video_token_id", video_token_id);
    kv.u32("qwen35.vision_start_token_id", vision_start_token_id);
    kv.u32("general.file_type", 40);
    kv.u32("general.quantization_version", 2);

    kv.str("tokenizer.ggml.model", "gpt2".into());
    kv.str("tokenizer.ggml.pre", "qwen35".into());
    kv.arr_str("tokenizer.ggml.tokens", tokens.clone());
    kv.arr_i32("tokenizer.ggml.token_type", token_types.clone());
    kv.arr_str("tokenizer.ggml.merges", merges.clone());
    let mut special_ids = Map::new();
    if let Some(id) = eos_id {
        kv.u32("tokenizer.ggml.eos_token_id", id);
        special_ids.insert("tokenizer.ggml.eos_token_id".into(), json!(id));
    }
    if let Some(id) = pad_id {
        kv.u32("tokenizer.ggml.padding_token_id", id);
        special_ids.insert("tokenizer.ggml.padding_token_id".into(), json!(id));
    }
    if let Some(id) = bos_id {
        kv.u32("tokenizer.ggml.bos_token_id", id);
        special_ids.insert("tokenizer.ggml.bos_token_id".into(), json!(id));
    }
    kv.bool("tokenizer.ggml.add_bos_token", add_bos);
    if let Some(ref tpl) = chat_template {
        kv.str("tokenizer.chat_template", tpl.clone());
    }
    let kv_json = kv.json;
    let kv_gguf = kv.gguf;

    // 5. Open .basalt v2 writer and write tokenizer/* sections
    let mut writer = BasaltWriter::create(&opts.output_path)?;
    if let Some(ref tpl) = chat_template {
        writer.add_bytes("tokenizer/chat_template.jinja", tpl.as_bytes())?;
    }
    let merges_txt = merges.join("\n");
    writer.add_bytes("tokenizer/merges.txt", merges_txt.as_bytes())?;
    let tok_types_json = json::to_vec(&Value::from(token_types))?;
    writer.add_bytes("tokenizer/token_type.json", &tok_types_json)?;
    let tok_meta = json!({
        "model": "gpt2",
        "pre": "qwen35",
        "vocab_size": tokens.len(),
        "n_merges": merges.len(),
        "special_ids": special_ids,
        "add_bos_token": add_bos,
        "pre_pattern": QWEN35_PRE_PATTERN,
        "pre_pattern_source": "llama.cpp src/llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_QWEN35)",
    });
    let tok_meta_bytes = json::to_vec_pretty(&tok_meta)?;
    writer.add_bytes("tokenizer/tokenizer.json", &tok_meta_bytes)?;
    let mut vocab_obj = Map::new();
    for (id, tok) in tokens.iter().enumerate() {
        vocab_obj.insert(tok.clone(), json!(id));
    }
    let vocab_bytes = json::to_vec(&Value::Object(vocab_obj))?;
    writer.add_bytes("tokenizer/vocab.json", &vocab_bytes)?;

    // 6. Stream `gguf` section (raw 4096-aligned tensors)
    let mut tens: BTreeMap<String, TensorEntry> = BTreeMap::new();
    writer.begin_section("gguf")?;

    // 6a. token_embd.weight -> BF16 (streamed in 4096-row chunks)
    {
        let hf_emb = format!("{prefix}embed_tokens.weight");
        let off = writer.pad_sec_to(TENSOR_ALIGN)?;
        let chunk_rows = 4096usize;
        let mut buf = vec![0.0f32; chunk_rows * d];
        let mut r0 = 0usize;
        while r0 < vocab_size {
            let nr = chunk_rows.min(vocab_size - r0);
            let slice = &mut buf[..nr * d];
            st.read_rows_f32(&hf_emb, r0, nr, slice)?;
            let bf16_bytes = gpu.quantize_tensor(slice, GType::BF16)?;
            writer.write_sec(&bf16_bytes)?;
            r0 += nr;
        }
        record_tensor(
            &mut tens,
            "token_embd.weight",
            "BF16",
            TYPE_BF16,
            vec![d as u64, vocab_size as u64],
            (vocab_size as u64) * (d as u64) * 2,
            off,
        );
    }

    // 6b. All transformer layers
    for il in 0..n_layer {
        let lp = format!("{prefix}layers.{il}.");
        let t_layer = Instant::now();

        // Layer norms (+1.0)
        for (hf_suf, gg_suf) in [
            ("input_layernorm.weight", "attn_norm.weight"),
            ("post_attention_layernorm.weight", "post_attention_norm.weight"),
        ] {
            let (_, mut v) = st.read_f32(&format!("{lp}{hf_suf}"))?;
            for x in &mut v {
                *x += 1.0;
            }
            let off = writer.pad_sec_to(TENSOR_ALIGN)?;
            let raw = f32_slice_to_bytes(&v);
            writer.write_sec(&raw)?;
            record_tensor(&mut tens, format!("blk.{il}.{gg_suf}"), "F32", TYPE_F32, vec![v.len() as u64], raw.len() as u64, off);
        }

        if layer_types[il] {
            // Linear attention (Gated DeltaNet) — UNMERGED Basalt layout
            let qk_dim = 2 * nk * hk;
            let v_dim = nv * hv;
            let conv_dim = qk_dim + v_dim;

            // attn_qkv.weight (V rows reordered) -> NVFP4_PLANES
            {
                let (_, mut qkv) = st.read_f32(&format!("{lp}linear_attn.in_proj_qkv.weight"))?;
                let v_re = reorder_v_rows(&qkv[qk_dim * d..], nk, nv, hv, d);
                qkv[qk_dim * d..].copy_from_slice(&v_re);
                write_nvfp4_matrix(&mut writer, &mut gpu, &mut tens, &format!("blk.{il}.attn_qkv.weight"), &qkv, conv_dim, d)?;
            }
            // attn_gate.weight (V rows reordered) -> NVFP4_PLANES
            {
                let (_, z) = st.read_f32(&format!("{lp}linear_attn.in_proj_z.weight"))?;
                let z_re = reorder_v_rows(&z, nk, nv, hv, d);
                write_nvfp4_matrix(&mut writer, &mut gpu, &mut tens, &format!("blk.{il}.attn_gate.weight"), &z_re, v_dim, d)?;
            }
            // ssm_out.weight (V cols reordered) -> NVFP4_PLANES
            {
                let (_, out_w) = st.read_f32(&format!("{lp}linear_attn.out_proj.weight"))?;
                let out_re = reorder_v_cols(&out_w, d, nk, nv, hv);
                write_nvfp4_matrix(&mut writer, &mut gpu, &mut tens, &format!("blk.{il}.ssm_out.weight"), &out_re, d, v_dim)?;
            }
            // ssm_alpha.weight & ssm_beta.weight (V rows reordered) -> BF16
            for (hf_suf, gg_suf) in [
                ("linear_attn.in_proj_a.weight", "ssm_alpha.weight"),
                ("linear_attn.in_proj_b.weight", "ssm_beta.weight"),
            ] {
                let (_, w_ab) = st.read_f32(&format!("{lp}{hf_suf}"))?;
                let w_re = reorder_v_rows(&w_ab, nk, nv, 1, d);
                let raw = f32_slice_to_bf16_bytes(&w_re);
                let off = writer.pad_sec_to(TENSOR_ALIGN)?;
                writer.write_sec(&raw)?;
                record_tensor(&mut tens, format!("blk.{il}.{gg_suf}"), "BF16", TYPE_BF16, vec![d as u64, nv as u64], raw.len() as u64, off);
            }
            // ssm_a (V reordered, -exp(A_log)) -> F32
            {
                let (_, a_log) = st.read_f32(&format!("{lp}linear_attn.A_log"))?;
                let mut a_re = reorder_v_rows(&a_log, nk, nv, 1, 1);
                for x in &mut a_re {
                    *x = -((*x as f64).exp()) as f32;
                }
                let raw = f32_slice_to_bytes(&a_re);
                let off = writer.pad_sec_to(TENSOR_ALIGN)?;
                writer.write_sec(&raw)?;
                record_tensor(&mut tens, format!("blk.{il}.ssm_a"), "F32", TYPE_F32, vec![nv as u64], raw.len() as u64, off);
            }
            // ssm_dt.bias (V reordered) -> F32
            {
                let (_, dt) = st.read_f32(&format!("{lp}linear_attn.dt_bias"))?;
                let dt_re = reorder_v_rows(&dt, nk, nv, 1, 1);
                let raw = f32_slice_to_bytes(&dt_re);
                let off = writer.pad_sec_to(TENSOR_ALIGN)?;
                writer.write_sec(&raw)?;
                record_tensor(&mut tens, format!("blk.{il}.ssm_dt.bias"), "F32", TYPE_F32, vec![nv as u64], raw.len() as u64, off);
            }
            // ssm_conv1d.weight ([conv_dim, 1, kernel] -> squeeze -> V channels reordered) -> F32
            {
                let (_, mut cv) = st.read_f32(&format!("{lp}linear_attn.conv1d.weight"))?;
                let v_re = reorder_v_rows(&cv[qk_dim * conv_kernel..], nk, nv, hv, conv_kernel);
                cv[qk_dim * conv_kernel..].copy_from_slice(&v_re);
                let raw = f32_slice_to_bytes(&cv);
                let off = writer.pad_sec_to(TENSOR_ALIGN)?;
                writer.write_sec(&raw)?;
                record_tensor(
                    &mut tens,
                    format!("blk.{il}.ssm_conv1d.weight"),
                    "F32",
                    TYPE_F32,
                    vec![conv_kernel as u64, conv_dim as u64],
                    raw.len() as u64,
                    off,
                );
            }
            // ssm_norm.weight (NO +1) -> F32
            {
                let (_, sn) = st.read_f32(&format!("{lp}linear_attn.norm.weight"))?;
                let raw = f32_slice_to_bytes(&sn);
                let off = writer.pad_sec_to(TENSOR_ALIGN)?;
                writer.write_sec(&raw)?;
                record_tensor(&mut tens, format!("blk.{il}.ssm_norm.weight"), "F32", TYPE_F32, vec![hv as u64], raw.len() as u64, off);
            }
        } else {
            // Full attention layer
            for (hf_suf, gg_suf, rows, cols) in [
                ("self_attn.q_proj.weight", "attn_q.weight", 2 * nh * hd, d),
                ("self_attn.k_proj.weight", "attn_k.weight", nkv * hd, d),
                ("self_attn.v_proj.weight", "attn_v.weight", nkv * hd, d),
                ("self_attn.o_proj.weight", "attn_output.weight", d, nh * hd),
            ] {
                let (_, w_mat) = st.read_f32(&format!("{lp}{hf_suf}"))?;
                write_nvfp4_matrix(&mut writer, &mut gpu, &mut tens, &format!("blk.{il}.{gg_suf}"), &w_mat, rows, cols)?;
            }
            for (hf_suf, gg_suf) in [
                ("self_attn.q_norm.weight", "attn_q_norm.weight"),
                ("self_attn.k_norm.weight", "attn_k_norm.weight"),
            ] {
                let (_, mut v) = st.read_f32(&format!("{lp}{hf_suf}"))?;
                for x in &mut v {
                    *x += 1.0;
                }
                let raw = f32_slice_to_bytes(&v);
                let off = writer.pad_sec_to(TENSOR_ALIGN)?;
                writer.write_sec(&raw)?;
                record_tensor(&mut tens, format!("blk.{il}.{gg_suf}"), "F32", TYPE_F32, vec![hd as u64], raw.len() as u64, off);
            }
        }

        // Dense SwiGLU MLP -> NVFP4_PLANES
        for (hf_suf, gg_suf, rows, cols) in [
            ("mlp.gate_proj.weight", "ffn_gate.weight", ff, d),
            ("mlp.up_proj.weight", "ffn_up.weight", ff, d),
            ("mlp.down_proj.weight", "ffn_down.weight", d, ff),
        ] {
            let (_, w_mat) = st.read_f32(&format!("{lp}{hf_suf}"))?;
            write_nvfp4_matrix(&mut writer, &mut gpu, &mut tens, &format!("blk.{il}.{gg_suf}"), &w_mat, rows, cols)?;
        }

        if il == 0 || (il + 1) % 8 == 0 || il + 1 == n_layer {
            eprintln!(
                "[basalt] layer {:2}/{n_layer} ({:<4})  {:.2}s  elapsed {:.1}s",
                il + 1,
                if layer_types[il] { "GDN" } else { "ATTN" },
                t_layer.elapsed().as_secs_f32(),
                t0.elapsed().as_secs_f32()
            );
        }
    }

    // 6c. output_norm.weight (+1.0) -> F32
    {
        let (_, mut v) = st.read_f32(&format!("{prefix}norm.weight"))?;
        for x in &mut v {
            *x += 1.0;
        }
        let raw = f32_slice_to_bytes(&v);
        let off = writer.pad_sec_to(TENSOR_ALIGN)?;
        writer.write_sec(&raw)?;
        record_tensor(&mut tens, "output_norm.weight", "F32", TYPE_F32, vec![d as u64], raw.len() as u64, off);
    }

    // 6d. output.weight (streamed in 4096-row chunks)
    {
        let hf_head = if tie_emb || !st.has("lm_head.weight") {
            format!("{prefix}embed_tokens.weight")
        } else {
            "lm_head.weight".to_string()
        };
        let chunk_rows = 4096usize;
        let mut buf = vec![0.0f32; chunk_rows * d];

        match opts.head {
            HeadQuant::Nvfp4 => {
                if vocab_size % 128 != 0 || d % 64 != 0 {
                    bail!("output.weight [{vocab_size}, {d}] not divisible by [128, 64] for NVFP4_PLANES");
                }
                // Pass 1: global amax
                let mut amax = 0.0f32;
                let mut r0 = 0usize;
                while r0 < vocab_size {
                    let nr = chunk_rows.min(vocab_size - r0);
                    let slice = &mut buf[..nr * d];
                    st.read_rows_f32(&hf_head, r0, nr, slice)?;
                    for &v in slice.iter() {
                        amax = amax.max(v.abs());
                    }
                    r0 += nr;
                }
                let gs = if amax > 0.0 { amax / (6.0 * 448.0) } else { 1.0f32 };

                // Pass 2: stream E2M1 codes, accumulate tiled scales, then write tiled scales
                let off = writer.pad_sec_to(TENSOR_ALIGN)?;
                let mut all_scales = Vec::with_capacity(vocab_size * d / 16);
                let mut r0 = 0usize;
                while r0 < vocab_size {
                    let nr = chunk_rows.min(vocab_size - r0);
                    let slice = &mut buf[..nr * d];
                    st.read_rows_f32(&hf_head, r0, nr, slice)?;
                    let (codes, scales) = gpu.quantize_nvfp4_chunk(slice, nr, d, gs)?;
                    writer.write_sec(&codes)?;
                    all_scales.extend_from_slice(&scales);
                    r0 += nr;
                }
                writer.write_sec(&all_scales)?;
                let nbytes = (vocab_size as u64) * (d as u64) / 64 * 36;
                record_tensor(
                    &mut tens,
                    "output.weight",
                    "NVFP4_PLANES",
                    TYPE_NVFP4_PLANES,
                    vec![d as u64, vocab_size as u64],
                    nbytes,
                    off,
                );
                let soff = writer.pad_sec_to(TENSOR_ALIGN)?;
                writer.write_sec(&gs.to_le_bytes())?;
                record_tensor(&mut tens, "output.scale", "F32", TYPE_F32, vec![1], 4, soff);
            }
            HeadQuant::Fp8 => {
                if d % 256 != 0 {
                    bail!("output.weight cols {d} not divisible by 256 for Basalt F8_E4M3");
                }
                // Pass 1: per-row amax -> row scales
                let mut row_scales = vec![1.0f32; vocab_size];
                let mut r0 = 0usize;
                while r0 < vocab_size {
                    let nr = chunk_rows.min(vocab_size - r0);
                    let slice = &mut buf[..nr * d];
                    st.read_rows_f32(&hf_head, r0, nr, slice)?;
                    for r in 0..nr {
                        let ra = slice[r * d..(r + 1) * d].iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                        row_scales[r0 + r] = if ra > 0.0 { ra / 448.0 } else { 1.0 };
                    }
                    r0 += nr;
                }
                // Pass 2: stream F8_E4M3 rows
                let off = writer.pad_sec_to(TENSOR_ALIGN)?;
                let mut r0 = 0usize;
                while r0 < vocab_size {
                    let nr = chunk_rows.min(vocab_size - r0);
                    let slice = &mut buf[..nr * d];
                    st.read_rows_f32(&hf_head, r0, nr, slice)?;
                    let f8 = gpu.quantize_f8_e4m3_chunk(slice, nr, d, &row_scales[r0..r0 + nr])?;
                    writer.write_sec(&f8)?;
                    r0 += nr;
                }
                record_tensor(
                    &mut tens,
                    "output.weight",
                    "F8_E4M3",
                    TYPE_F8_E4M3,
                    vec![d as u64, vocab_size as u64],
                    (vocab_size as u64) * (d as u64),
                    off,
                );
                let soff = writer.pad_sec_to(TENSOR_ALIGN)?;
                let scale_raw = f32_slice_to_bytes(&row_scales);
                writer.write_sec(&scale_raw)?;
                record_tensor(&mut tens, "output.scale", "F32", TYPE_F32, vec![vocab_size as u64], scale_raw.len() as u64, soff);
            }
        }
    }

    writer.end_section()?;

    // 7. Optional vision sections (`vision/mmproj` + `vision/text_vocab`)
    if has_vision {
        write_vision_mmproj(&mut writer, &st, dir, &cfg_root, &model_name)?;
        let tv_bytes = build_text_vocab_gguf(&kv_gguf)?;
        writer.add_bytes("vision/text_vocab", &tv_bytes)?;
    }

    // 8. Build and write `meta` section
    let mut sources = Vec::with_capacity(st.shard_paths.len());
    for p in &st.shard_paths {
        let (sz, fp) = fingerprint_file(p)?;
        sources.push(json!({
            "path": p.file_name().unwrap_or_default().to_string_lossy(),
            "size": sz,
            "fingerprint_sha256_first_last_64mib_and_size": fp,
        }));
    }
    let mut tens_json = Map::new();
    for (name, e) in &tens {
        tens_json.insert(
            name.clone(),
            json!({
                "type": e.ty_name,
                "type_id": e.ty_id,
                "shape": e.shape,
                "bytes": e.bytes,
                "offset": e.offset,
            }),
        );
    }
    let license_full = if license.eq_ignore_ascii_case("apache-2.0") {
        "Apache License 2.0".to_string()
    } else {
        license.clone()
    };
    let mut meta = Map::new();
    meta.insert("format".into(), json!("basalt"));
    meta.insert("version".into(), json!(2));
    meta.insert("name".into(), json!(model_name));
    meta.insert("arch".into(), json!("qwen35"));
    meta.insert("converter".into(), json!({"tool": "llm-rs --convert --basalt"}));
    meta.insert("sources".into(), Value::Array(sources));
    meta.insert("gguf_kv".into(), Value::Object(kv_json));
    meta.insert("tensors".into(), Value::Object(tens_json));
    meta.insert("license".into(), json!({"name": license_full}));
    if has_vision {
        meta.insert("vision".into(), json!({"projector": "qwen3vl_merger", "source": "checkpoint vision tower (BF16/F32)"}));
    }
    meta.insert("mtp".into(), json!({"layers": mtp_layers}));
    meta.insert(
        "checkpoint".into(),
        json!({
            "dir": dir.file_name().unwrap_or_default().to_string_lossy(),
            "config_sha256": cfg_sha256,
            "nvfp4": "NVFP4_PLANES: 25-step least-squares GPU quantization directly from F32 weights (tensor scale amax / (6 x 448), UE4M3 group scales in 128-row x 4-group tiles, E2M1 nibbles)",
            "head": opts.head.name(),
        }),
    );

    let meta_bytes = json::to_vec(&Value::Object(meta))?;
    writer.add_bytes("meta", &meta_bytes)?;

    let total_bytes = writer.finish()?;
    eprintln!(
        "[basalt] done: {} tensors, {:.3} GiB in {:.1}s -> {}",
        tens.len(),
        total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        t0.elapsed().as_secs_f32(),
        opts.output_path.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_nist_vectors() {
        assert_eq!(
            Sha256::hex(&Sha256::digest(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            Sha256::hex(&Sha256::digest(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            Sha256::hex(&Sha256::digest(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // Streaming update matches one-shot
        let mut s = Sha256::new();
        let big: Vec<u8> = (0..10_000usize).map(|i| (i * 37 + 13) as u8).collect();
        for chunk in big.chunks(73) {
            s.update(chunk);
        }
        assert_eq!(s.finalize(), Sha256::digest(&big));
    }
}
