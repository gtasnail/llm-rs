//! Zero-copy memory-mapped reader for Basalt v2 (`.basalt`) NVFP4 model packs.
//!
//! Layout: 64 KiB header (`BASALTMF`, v2, section directory) followed by 2 MiB-aligned sections:
//! - `meta`: JSON object with `name`, `arch`, `gguf_kv`, and `tensors`
//! - `gguf`: raw 4096-aligned tensor payload (`F32`, `BF16`, `F8_E4M3`, `NVFP4_PLANES`)
//! - `tokenizer/*`: optional standalone tokenizer artifacts (`vocab.json`, `merges.txt`,
//!   `token_type.json`, `tokenizer.json`, `chat_template.jinja`)
use crate::llm::tokenizer::Tokenizer;
use crate::err::{Context, Result};
use crate::json::{self, Value};
use crate::sys::Mmap;
use crate::{anyhow, bail};
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

const BASALT_MAGIC: &[u8; 8] = b"BASALTMF";
const HEADER_BYTES: usize = 65536;

pub const TYPE_F32: u32 = 0;
pub const TYPE_F16: u32 = 1;
pub const TYPE_BF16: u32 = 30;
pub const TYPE_F8_E4M3: u32 = 44;
pub const TYPE_NVFP4_PLANES: u32 = 45;

#[derive(Clone, Debug)]
pub struct BasaltSection {
    pub offset: u64,
    pub bytes: u64,
}

#[derive(Clone, Debug)]
pub struct BasaltTensor {
    pub ty_id: u32,
    pub shape: Vec<usize>,
    pub bytes: usize,
    pub offset: usize,
}

impl BasaltTensor {
    pub fn row_len(&self) -> usize {
        self.shape.first().copied().unwrap_or(1)
    }

    pub fn n_rows(&self) -> usize {
        self.shape.iter().skip(1).product::<usize>().max(1)
    }
}

pub struct BasaltFile {
    mmap: Mmap,
    pub sections: HashMap<String, BasaltSection>,
    pub name: String,
    pub arch: String,
    pub gguf_kv: HashMap<String, Value>,
    pub tensors: HashMap<String, BasaltTensor>,
    gguf_base: usize,
}

impl BasaltFile {
    /// Quick magic check (`BASALTMF`) without mapping the whole file.
    pub fn is_basalt(path: &Path) -> bool {
        let Ok(mut f) = File::open(path) else { return false };
        let mut mag = [0u8; 8];
        f.read_exact(&mut mag).is_ok() && &mag == BASALT_MAGIC
    }

    pub fn open(path: &Path) -> Result<Self> {
        let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&f)? };
        if mmap.len() < HEADER_BYTES || &mmap[0..8] != BASALT_MAGIC {
            bail!("{}: not a .basalt container", path.display());
        }
        let ver = u32::from_le_bytes(mmap[8..12].try_into().unwrap());
        if ver != 2 {
            bail!("{}: unsupported .basalt version {ver} (expected 2)", path.display());
        }
        let n_sec = u32::from_le_bytes(mmap[12..16].try_into().unwrap()) as usize;
        let mut sections = HashMap::with_capacity(n_sec);
        for i in 0..n_sec {
            let b = 64 + i * 128;
            if b + 128 > HEADER_BYTES {
                break;
            }
            let raw_name = &mmap[b..b + 64];
            let end = raw_name.iter().position(|&c| c == 0).unwrap_or(64);
            let name = String::from_utf8_lossy(&raw_name[..end]).into_owned();
            let offset = u64::from_le_bytes(mmap[b + 64..b + 72].try_into().unwrap());
            let bytes = u64::from_le_bytes(mmap[b + 72..b + 80].try_into().unwrap());
            if offset.saturating_add(bytes) > mmap.len() as u64 {
                bail!("{}: section '{name}' exceeds file size", path.display());
            }
            sections.insert(name, BasaltSection { offset, bytes });
        }

        let meta_sec = sections
            .get("meta")
            .ok_or_else(|| anyhow!("{}: missing 'meta' section", path.display()))?;
        let meta_slice = &mmap[meta_sec.offset as usize..(meta_sec.offset + meta_sec.bytes) as usize];
        let meta_val: Value = json::from_slice(meta_slice)
            .with_context(|| format!("{}: parse basalt meta JSON", path.display()))?;

        let name = meta_val
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("basalt-model")
            .to_string();
        let arch = meta_val
            .get("arch")
            .and_then(|v| v.as_str())
            .or_else(|| {
                meta_val
                    .get("gguf_kv")
                    .and_then(|kv| kv.get("general.architecture"))
                    .and_then(|v| v.as_str())
            })
            .unwrap_or("qwen35")
            .to_string();

        let mut gguf_kv = HashMap::new();
        if let Some(obj) = meta_val.get("gguf_kv").and_then(|v| v.as_object()) {
            for (k, v) in obj {
                gguf_kv.insert(k.clone(), v.clone());
            }
        }

        let mut tensors = HashMap::new();
        if let Some(obj) = meta_val.get("tensors").and_then(|v| v.as_object()) {
            for (k, v) in obj {
                let ty_id = v.get("type_id").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
                let shape: Vec<usize> = v
                    .get("shape")
                    .and_then(|x| x.as_array())
                    .map(|a| a.iter().filter_map(|n| n.as_u64().map(|u| u as usize)).collect())
                    .unwrap_or_default();
                let bytes = v.get("bytes").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                let offset = v.get("offset").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                tensors.insert(k.clone(), BasaltTensor { ty_id, shape, bytes, offset });
            }
        }

        let gguf_sec = sections
            .get("gguf")
            .ok_or_else(|| anyhow!("{}: missing 'gguf' tensor section", path.display()))?;
        let gguf_base = gguf_sec.offset as usize;

        Ok(Self { mmap, sections, name, arch, gguf_kv, tensors, gguf_base })
    }

    pub fn section(&self, name: &str) -> Option<&[u8]> {
        let s = self.sections.get(name)?;
        Some(&self.mmap[s.offset as usize..(s.offset + s.bytes) as usize])
    }

    pub fn tensor(&self, name: &str) -> Option<&BasaltTensor> {
        self.tensors.get(name)
    }

    pub fn need(&self, name: &str) -> Result<&BasaltTensor> {
        self.tensors.get(name).ok_or_else(|| anyhow!("basalt tensor '{name}' missing"))
    }

    pub fn data(&self, t: &BasaltTensor) -> &[u8] {
        let start = self.gguf_base + t.offset;
        &self.mmap[start..start + t.bytes]
    }

    pub fn scale_f32(&self, weight_name: &str) -> Result<f32> {
        let sname = format!("{}.scale", weight_name.trim_end_matches(".weight"));
        let t = self.need(&sname)?;
        let d = self.data(t);
        if d.len() < 4 {
            bail!("scale tensor '{sname}' too small ({} bytes)", d.len());
        }
        Ok(f32::from_le_bytes([d[0], d[1], d[2], d[3]]))
    }

    pub fn kv_s(&self, key: &str) -> Option<&str> {
        self.gguf_kv.get(key).and_then(|v| v.as_str())
    }

    pub fn kv_u(&self, key: &str) -> Option<u64> {
        self.gguf_kv.get(key).and_then(|v| v.as_u64())
    }

    pub fn kv_f(&self, key: &str) -> Option<f64> {
        self.gguf_kv.get(key).and_then(|v| v.as_f64())
    }

    pub fn au(&self, suffix: &str) -> Option<u64> {
        self.kv_u(&format!("{}.{suffix}", self.arch))
    }

    pub fn af(&self, suffix: &str) -> Option<f64> {
        self.kv_f(&format!("{}.{suffix}", self.arch))
    }

    pub fn chat_template(&self) -> Option<String> {
        if let Some(bytes) = self.section("tokenizer/chat_template.jinja") {
            if let Ok(s) = std::str::from_utf8(bytes) {
                return Some(s.to_string());
            }
        }
        self.kv_s("tokenizer.chat_template").map(|s| s.to_string())
    }

    pub fn total_params(&self) -> u64 {
        let mut total = 0u64;
        for (name, t) in &self.tensors {
            if name.ends_with(".scale") {
                continue;
            }
            let elems: u64 = t.shape.iter().map(|&x| x as u64).product();
            total += elems;
        }
        total
    }

    /// Build the pure-Rust `Tokenizer` from embedded `gguf_kv` or `tokenizer/*` sections.
    pub fn tokenizer(&self) -> Result<Tokenizer> {
        let model = self.kv_s("tokenizer.ggml.model").unwrap_or("gpt2");
        let pre = self.kv_s("tokenizer.ggml.pre").unwrap_or("qwen35");

        let tokens: Vec<String> = if let Some(arr) = self.gguf_kv.get("tokenizer.ggml.tokens").and_then(|v| v.as_array()) {
            arr.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect()
        } else if let Some(vb) = self.section("tokenizer/vocab.json") {
            let v: Value = json::from_slice(vb)?;
            let obj = v.as_object().ok_or_else(|| anyhow!("tokenizer/vocab.json not an object"))?;
            let max_id = obj.values().filter_map(|x| x.as_u64()).max().unwrap_or(0) as usize;
            let mut out = vec![String::new(); max_id + 1];
            for (tok, id) in obj {
                if let Some(i) = id.as_u64() {
                    out[i as usize] = tok.clone();
                }
            }
            out
        } else {
            bail!("basalt file has no tokenizer vocabulary");
        };

        let n = tokens.len();
        let types: Vec<i32> = if let Some(arr) = self.gguf_kv.get("tokenizer.ggml.token_type").and_then(|v| v.as_array()) {
            arr.iter().map(|v| v.as_i64().unwrap_or(1) as i32).collect()
        } else if let Some(tb) = self.section("tokenizer/token_type.json") {
            let v: Value = json::from_slice(tb)?;
            v.as_array()
                .map(|a| a.iter().map(|x| x.as_i64().unwrap_or(1) as i32).collect())
                .unwrap_or_else(|| vec![1; n])
        } else {
            vec![1; n]
        };

        let merges_owned: Vec<String> = if let Some(arr) = self.gguf_kv.get("tokenizer.ggml.merges").and_then(|v| v.as_array()) {
            arr.iter().filter_map(|v| v.as_str().map(|s| s.to_string())).collect()
        } else if let Some(mb) = self.section("tokenizer/merges.txt") {
            std::str::from_utf8(mb)
                .unwrap_or("")
                .lines()
                .filter(|l| !l.is_empty())
                .map(|s| s.to_string())
                .collect()
        } else {
            vec![]
        };
        let merges: Vec<&str> = merges_owned.iter().map(|s| s.as_str()).collect();

        let bos = self.kv_u("tokenizer.ggml.bos_token_id").map(|v| v as u32);
        let mut eos = vec![];
        for k in ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"] {
            if let Some(v) = self.kv_u(k) {
                if !eos.contains(&(v as u32)) {
                    eos.push(v as u32);
                }
            }
        }
        let add_bos = self.gguf_kv.get("tokenizer.ggml.add_bos_token").and_then(|v| v.as_bool());
        let add_space_prefix = self.gguf_kv.get("tokenizer.ggml.add_space_prefix").and_then(|v| v.as_bool());

        Tokenizer::from_parts(
            model,
            pre,
            tokens,
            vec![0.0; n],
            types,
            &merges,
            bos,
            eos,
            add_bos,
            add_space_prefix,
        )
    }
}
