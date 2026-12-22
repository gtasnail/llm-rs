//! GGUF v2/v3 reader: metadata key/values + tensor index over a memory-mapped file.
//! Spec: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
use crate::err::Result;
use crate::{anyhow, bail};
use std::collections::HashMap;
use std::path::Path;

/// ggml tensor types known by name; unknown ids are carried as `Other(id)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GType {
    F32,
    F16,
    BF16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    /// 4-bit non-linear (a 16-entry table), blocks of 32: f16 d + 16 B
    IQ4NL,
    /// llmrquant v1 4.25 bpw: 512 weights / 272 B (8x64 asymmetric WLS sub-blocks, 16 B aligned)
    LQ4_64,
    /// llmrquant v1 transposed neuron-major LQ4_64 (for dynamic online SwiGLU sparse-down)
    LQ4_64T,
    /// llmrquant v2 3.25 bpw: Hadamard-32 rotated 3-bit, 512 weights / 208 B (8x64 sub-blocks, 16 B aligned)
    LQ3_64,
    /// llmrquant v2 transposed neuron-major Hadamard-32 rotated 3-bit (for sparse-down)
    LQ3_64T,
    Other(u32),
}

impl GType {
    pub fn from_id(id: u32) -> GType {
        match id {
            0 => GType::F32,
            1 => GType::F16,
            2 => GType::Q4_0,
            3 => GType::Q4_1,
            6 => GType::Q5_0,
            7 => GType::Q5_1,
            8 => GType::Q8_0,
            10 => GType::Q2K,
            11 => GType::Q3K,
            12 => GType::Q4K,
            13 => GType::Q5K,
            14 => GType::Q6K,
            20 => GType::IQ4NL,
            30 => GType::BF16,
            100 => GType::LQ4_64,
            101 => GType::LQ4_64T,
            102 => GType::LQ3_64,
            103 => GType::LQ3_64T,
            o => GType::Other(o),
        }
    }
    pub fn to_id(self) -> u32 {
        match self {
            GType::F32 => 0,
            GType::F16 => 1,
            GType::Q4_0 => 2,
            GType::Q4_1 => 3,
            GType::Q5_0 => 6,
            GType::Q5_1 => 7,
            GType::Q8_0 => 8,
            GType::Q2K => 10,
            GType::Q3K => 11,
            GType::Q4K => 12,
            GType::Q5K => 13,
            GType::Q6K => 14,
            GType::IQ4NL => 20,
            GType::BF16 => 30,
            GType::LQ4_64 => 100,
            GType::LQ4_64T => 101,
            GType::LQ3_64 => 102,
            GType::LQ3_64T => 103,
            GType::Other(id) => id,
        }
    }
    /// (values per block, bytes per block) in the file.
    pub fn block(self) -> Option<(usize, usize)> {
        Some(match self {
            GType::F32 => (1, 4),
            GType::F16 | GType::BF16 => (1, 2),
            GType::Q4_0 => (32, 18),
            GType::Q4_1 => (32, 20),
            GType::Q5_0 => (32, 22),
            GType::Q5_1 => (32, 24),
            GType::Q8_0 => (32, 34),
            GType::Q2K => (256, 84),
            GType::Q3K => (256, 110),
            GType::Q4K => (256, 144),
            GType::Q5K => (256, 176),
            GType::Q6K => (256, 210),
            GType::IQ4NL => (32, 18),
            GType::LQ4_64 | GType::LQ4_64T => (512, 272),
            GType::LQ3_64 | GType::LQ3_64T => (512, 208),
            GType::Other(_) => return None,
        })
    }
    pub fn name(self) -> String {
        match self {
            GType::Q4K => "Q4_K".into(),
            GType::Q5K => "Q5_K".into(),
            GType::Q6K => "Q6_K".into(),
            GType::Q2K => "Q2_K".into(),
            GType::Q3K => "Q3_K".into(),
            GType::LQ4_64 => "LQ4_64".into(),
            GType::LQ4_64T => "LQ4_64T".into(),
            GType::LQ3_64 => "LQ3_64".into(),
            GType::LQ3_64T => "LQ3_64T".into(),
            GType::Other(i) => format!("type{i}"),
            o => format!("{o:?}"),
        }
    }
}

#[derive(Clone, Debug)]
pub enum Val {
    U(u64),
    I(i64),
    F(f64),
    B(bool),
    S(String),
    Arr(Vec<Val>),
}

impl Val {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Val::U(v) => Some(v),
            Val::I(v) if v >= 0 => Some(v as u64),
            Val::B(b) => Some(b as u64),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Val::U(v) => Some(v as f64),
            Val::I(v) => Some(v as f64),
            Val::F(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        if let Val::S(s) = self { Some(s) } else { None }
    }
    pub fn as_arr(&self) -> Option<&[Val]> {
        if let Val::Arr(a) = self { Some(a) } else { None }
    }
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    /// ggml order: dims[0] is the contiguous (row) length.
    pub dims: Vec<u64>,
    pub ty: GType,
    /// Absolute byte offset in the file.
    pub offset: u64,
    pub bytes: u64,
}

impl TensorInfo {
    pub fn n_elems(&self) -> u64 { self.dims.iter().product() }
    pub fn row_len(&self) -> usize { self.dims[0] as usize }
    pub fn n_rows(&self) -> usize { (self.n_elems() / self.dims[0]) as usize }
}

pub struct Gguf {
    pub version: u32,
    pub kv: HashMap<String, Val>,
    pub tensors: Vec<TensorInfo>,
    pub by_name: HashMap<String, usize>,
    pub map: Option<crate::sys::Mmap>,
    pub file_bytes: u64,
}

struct Rd<'a> {
    b: &'a [u8],
    p: usize,
    /// When true, large arrays (token lists) are skipped instead of decoded.
    lite: bool,
}

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.p + n > self.b.len() {
            bail!("GGUF truncated at byte {}", self.p);
        }
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> { Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    fn u64(&mut self) -> Result<u64> { Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap())) }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn val(&mut self, ty: u32) -> Result<Val> {
        Ok(match ty {
            0 => Val::U(self.take(1)?[0] as u64),
            1 => Val::I(self.take(1)?[0] as i8 as i64),
            2 => Val::U(u16::from_le_bytes(self.take(2)?.try_into().unwrap()) as u64),
            3 => Val::I(i16::from_le_bytes(self.take(2)?.try_into().unwrap()) as i64),
            4 => Val::U(self.u32()? as u64),
            5 => Val::I(self.u32()? as i32 as i64),
            6 => Val::F(f32::from_le_bytes(self.take(4)?.try_into().unwrap()) as f64),
            7 => Val::B(self.take(1)?[0] != 0),
            8 => Val::S(self.string()?),
            9 => {
                let et = self.u32()?;
                let n = self.u64()? as usize;
                if self.lite && n > 64 {
                    // skip quickly
                    for _ in 0..n {
                        self.skip(et)?;
                    }
                    Val::Arr(vec![])
                } else {
                    let mut v = Vec::with_capacity(n.min(1 << 20));
                    for _ in 0..n {
                        v.push(self.val(et)?);
                    }
                    Val::Arr(v)
                }
            }
            10 => Val::U(self.u64()?),
            11 => Val::I(self.u64()? as i64),
            12 => Val::F(f64::from_le_bytes(self.take(8)?.try_into().unwrap())),
            t => bail!("GGUF: unknown value type {t}"),
        })
    }
    fn skip(&mut self, ty: u32) -> Result<()> {
        let n = match ty {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4 | 5 | 6 => 4,
            10 | 11 | 12 => 8,
            8 => {
                let n = self.u64()? as usize;
                self.take(n)?;
                return Ok(());
            }
            9 => {
                let et = self.u32()?;
                let n = self.u64()? as usize;
                for _ in 0..n {
                    self.skip(et)?;
                }
                return Ok(());
            }
            t => bail!("GGUF: unknown value type {t}"),
        };
        self.take(n)?;
        Ok(())
    }
}

impl Gguf {
    /// Parse the header of `path`. `lite` skips big arrays (vocab) for fast model scans and
    /// drops the mapping afterwards.
    pub fn open(path: &Path, lite: bool) -> Result<Gguf> {
        let f = std::fs::File::open(path).map_err(|e| anyhow!("open {}: {e}", path.display()))?;
        let file_bytes = f.metadata()?.len();
        let map = unsafe { crate::sys::Mmap::map(&f)? };
        let mut r = Rd { b: &map[..], p: 0, lite };
        let magic = r.take(4)?;
        if magic != b"GGUF" && magic != b"LLMR" {
            bail!("{} is not a GGUF or LLMRQ file", path.display());
        }
        let version = r.u32()?;
        if !(2..=3).contains(&version) {
            bail!("GGUF version {version} not supported");
        }
        let n_t = r.u64()? as usize;
        let n_kv = r.u64()? as usize;
        let mut kv = HashMap::new();
        for _ in 0..n_kv {
            let k = r.string()?;
            let t = r.u32()?;
            let v = r.val(t)?;
            kv.insert(k, v);
        }
        let mut infos = Vec::with_capacity(n_t);
        for _ in 0..n_t {
            let name = r.string()?;
            let nd = r.u32()? as usize;
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(r.u64()?);
            }
            let ty = GType::from_id(r.u32()?);
            let off = r.u64()?;
            infos.push((name, dims, ty, off));
        }
        let align = kv.get("general.alignment").and_then(|v| v.as_u64()).unwrap_or(32) as usize;
        let data = r.p.div_ceil(align) * align;
        let mut tensors = Vec::with_capacity(n_t);
        let mut by_name = HashMap::new();
        for (name, dims, ty, off) in infos {
            let n: u64 = dims.iter().product();
            let bytes = match ty.block() {
                Some((bv, bb)) => n / bv as u64 * bb as u64,
                None => 0,
            };
            by_name.insert(name.clone(), tensors.len());
            tensors.push(TensorInfo { name, dims, ty, offset: data as u64 + off, bytes });
        }
        Ok(Gguf { version, kv, tensors, by_name, map: if lite { None } else { Some(map) }, file_bytes })
    }

    pub fn get(&self, k: &str) -> Option<&Val> { self.kv.get(k) }
    pub fn u(&self, k: &str) -> Option<u64> { self.kv.get(k).and_then(|v| v.as_u64()) }
    pub fn f(&self, k: &str) -> Option<f64> { self.kv.get(k).and_then(|v| v.as_f64()) }
    pub fn s(&self, k: &str) -> Option<&str> { self.kv.get(k).and_then(|v| v.as_str()) }
    pub fn arch(&self) -> String { self.s("general.architecture").unwrap_or("llama").to_string() }
    /// `{arch}.{key}` lookup.
    pub fn au(&self, key: &str) -> Option<u64> { self.u(&format!("{}.{key}", self.arch())) }
    pub fn af(&self, key: &str) -> Option<f64> { self.f(&format!("{}.{key}", self.arch())) }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> { self.by_name.get(name).map(|&i| &self.tensors[i]) }

    pub fn data(&self, t: &TensorInfo) -> &[u8] {
        let m = self.map.as_ref().expect("GGUF opened lite");
        &m[t.offset as usize..(t.offset + t.bytes) as usize]
    }

    /// Most common weight type among 2-D tensors (for display: "Q4_K").
    pub fn main_quant(&self) -> String {
        if let Some(ft) = self.u("general.file_type") {
            let n = match ft {
                0 => "F32", 1 => "F16", 2 => "Q4_0", 3 => "Q4_1", 7 => "Q8_0", 8 => "Q5_0", 9 => "Q5_1",
                10 => "Q2_K", 11 => "Q3_K_S", 12 => "Q3_K_M", 13 => "Q3_K_L", 14 => "Q4_K_S", 15 => "Q4_K_M",
                16 => "Q5_K_S", 17 => "Q5_K_M", 18 => "Q6_K", 32 => "BF16", 100 => "LLMRQ", _ => "",
            };
            if !n.is_empty() {
                return n.into();
            }
        }
        let mut c: HashMap<GType, usize> = HashMap::new();
        for t in &self.tensors {
            if t.dims.len() == 2 {
                *c.entry(t.ty).or_default() += 1;
            }
        }
        c.into_iter().max_by_key(|x| x.1).map(|x| x.0.name()).unwrap_or_default()
    }

    pub fn n_params(&self) -> u64 { self.tensors.iter().map(|t| t.n_elems()).sum() }
}
