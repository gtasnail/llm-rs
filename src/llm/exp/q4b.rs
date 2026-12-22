//! Experiment `q4batch`: batched prompt reading for the qwen4 engine (kernels and design:
//! `exp/q4b.cu`). Without it qwen4 reads a prompt one token at a time, every token paying for
//! every weight (and the 248K-row output head) again. Child module of `qwen4` (declared there
//! with `#[path]`) so it can use the model's buffers. Removing it = this file, `q4b.cu`, its
//! `concat!` entry in `kern.rs`, and the lines in `qwen4.rs` that mention `q4b`.
//!
//! Tokens per pass: LLMRS_Q4B_CHUNK (default 512). Check: perplexity (`--ppl FILE`, every
//! token's logits through the batched head) and greedy text with and without `--exp q4batch`.
use super::*;

/// Default tokens per pass.
const CHUNK: usize = 512;

pub(super) struct Bufs {
    /// tokens per pass
    pub(super) m: usize,
    res: Buf,
    /// layer-major passes: the residual rows of every chunk of a super-chunk (sup tokens), and
    /// the chunk whose rows the kernels use now (0: res)
    resx: Option<Buf>,
    sup: usize,
    cur: std::cell::Cell<u64>,
    /// n-gram rows: gather threads (LLMRS_Q4B_PLE_THREADS, default 64; the reads are random 4 KB pages of a 21.7 GB table) and, with LLMRS_Q4B_PROF,
    /// the time spent gathering during this prompt
    ple_threads: usize,
    prof: bool,
    ple_ns: std::cell::Cell<u64>,
    xn: Buf,
    xh: Buf,
    li: Buf,
    lo: Buf,
    inj_a: Buf,
    inj_f: Buf,
    gate: Buf,
    mixed: Buf,
    mh: Buf,
    mq: Buf,
    md: Buf,
    proj: Buf,
    ba: Buf,
    conv: Buf,
    gdn: Buf,
    hh: Buf,
    out: Buf,
    qrot: Buf,
    kb: Buf,
    vb: Buf,
    ids: Buf,
    wts: Buf,
    shg: Buf,
    off: Buf,
    perm: Buf,
    inv: Buf,
    xs: Buf,
    xsd: Buf,
    gu: Buf,
    fq: Buf,
    fd: Buf,
    y: Buf,
    gush: Buf,
    hsh: Buf,
    ysh: Buf,
    emb: Buf,
    embh: Buf,
    slab: Buf,
    slab_halfs: usize,
    /// routed experts on int8 tensor cores (q4b_moe_mma) when they are LQ4_64; LLMRS_Q4B_MMA=0 off
    mma: bool,
    xss: Buf,
    fss: Buf,
}

/// exp q4batch: a layer's experts in host memory are copied (DMA on the copy stream, the next
/// layer while this one computes) into one of two VRAM buffers for passes of at least `min`
/// tokens, so the tensor-core kernel runs on all of them. Zero-copy reads through the kernels
/// cost ~2x the DMA time and repeat for each 8 tokens. LLMRS_Q4B_STAGE=0 off,
/// LLMRS_Q4B_STAGE_MIN (default 64).
pub(super) struct Stage {
    pub(super) buf: [Buf; 2],
    tab: [Buf; 2],
    ev_copy: [crate::gpu::Event; 2],
    ev_free: [crate::gpu::Event; 2],
    ev_start: crate::gpu::Event,
    /// per layer: offset of its host block in the host map, and its size
    pub(super) span: Vec<(usize, usize)>,
    pub(super) min: usize,
}

impl Stage {
    pub(super) fn bytes(&self) -> usize {
        self.buf[0].bytes + self.buf[1].bytes + self.tab[0].bytes + self.tab[1].bytes
    }

    pub(super) fn wanted() -> bool { !std::env::var("LLMRS_Q4B_STAGE").is_ok_and(|v| v == "0") }
    pub(super) fn new(g: &Gpu, n_exp: usize, span: Vec<(usize, usize)>) -> Result<Stage> {
        let mx = span.iter().map(|s| s.1).max().unwrap_or(0).max(256);
        let ev = || crate::gpu::Event::sync_only();
        Ok(Stage {
            buf: [g.alloc(mx)?, g.alloc(mx)?],
            tab: [g.alloc(3 * n_exp * 8)?, g.alloc(3 * n_exp * 8)?],
            ev_copy: [ev()?, ev()?],
            ev_free: [ev()?, ev()?],
            ev_start: ev()?,
            span,
            min: std::env::var("LLMRS_Q4B_STAGE_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(64),
        })
    }
}

impl Bufs {
    /// Tokens per forward() call: one super-chunk.
    pub(super) fn chunk(&self) -> usize { self.sup }

    pub(super) fn bytes(&self) -> usize {
        [
            &self.res, &self.xn, &self.xh, &self.li, &self.lo, &self.inj_a, &self.inj_f, &self.gate, &self.mixed, &self.mh, &self.mq, &self.md,
            &self.proj, &self.ba, &self.conv, &self.gdn, &self.hh, &self.out, &self.qrot, &self.kb, &self.vb, &self.ids, &self.wts, &self.shg,
            &self.off, &self.perm, &self.inv, &self.xs, &self.xsd, &self.gu, &self.fq, &self.fd, &self.y, &self.gush, &self.hsh, &self.ysh,
            &self.emb, &self.embh, &self.slab, &self.xss, &self.fss,
        ]
        .iter()
        .map(|x| x.bytes)
        .sum::<usize>()
            + self.resx.as_ref().map_or(0, |x| x.bytes)
    }

    /// The residual rows of the chunk being run.
    fn res(&self) -> Ptr {
        match self.cur.get() {
            0 => self.res.p(),
            c => Ptr(c),
        }
    }

    pub(super) fn new(g: &Gpu, c: &Cfg, qkvz_n: usize, wq_n: usize) -> Result<Bufs> {
        let m = std::env::var("LLMRS_Q4B_CHUNK").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(CHUNK).clamp(2, 4096);
        let (d, hc) = (c.d, c.hc);
        let w = hc * d;
        // LLMRS_Q4B_SUPER: tokens run layer by layer (a multiple of the pass size; default 0 = off).
        // 4096 was correct (same perplexity, same text) but not measurably faster: callers split
        // prompts at recurrent-state checkpoints (~1000 tokens), and it costs 134 MB of VRAM.
        let sup = std::env::var("LLMRS_Q4B_SUPER").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
        let sup = if sup > m { sup / m * m } else { m };
        let r = m * c.n_used + 8;
        let ple_in = c.ple_dim * c.ple_off.len();
        let inner = (c.nv * c.s).max(c.nh * c.hd);
        let slab_halfs = 16usize << 20;
        let b = Bufs {
            m,
            res: g.alloc(m * w * 4)?,
            resx: if sup > m { Some(g.alloc(sup * w * 4)?) } else { None },
            sup,
            cur: std::cell::Cell::new(0),
            ple_threads: std::env::var("LLMRS_Q4B_PLE_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(64usize).max(1),
            prof: std::env::var_os("LLMRS_Q4B_PROF").is_some(),
            ple_ns: std::cell::Cell::new(0),
            xn: g.alloc(m * w * 4)?,
            xh: g.alloc(m * w * 2)?,
            li: g.alloc(m * (c.hc_lr + hc) * 4)?,
            lo: g.alloc(m * c.hc_lr * 2)?,
            inj_a: g.alloc(m * hc * 4)?,
            inj_f: g.alloc(m * hc * 4)?,
            gate: g.alloc(m * w * 4)?,
            mixed: g.alloc(m * d * 4)?,
            mh: g.alloc(m * d * 2)?,
            mq: g.alloc(m * d)?,
            md: g.alloc(m * d / 32 * 4)?,
            proj: g.alloc(m * qkvz_n.max(wq_n).max((hc + 1) * d) * 4)?,
            ba: g.alloc(m * 2 * c.nv * 4)?,
            conv: g.alloc(m * (2 * c.nk * c.s + c.nv * c.s) * 4)?,
            gdn: g.alloc(m * c.nv * c.s * 4)?,
            hh: g.alloc(m * inner * 2)?,
            out: g.alloc(m * d * 4)?,
            qrot: g.alloc(m * c.nh * c.hd * 4)?,
            kb: g.alloc(m * c.nkv * c.hd * 4)?,
            vb: g.alloc(m * c.nkv * c.hd * 4)?,
            ids: g.alloc(m * c.n_used * 4)?,
            wts: g.alloc(m * c.n_used * 4)?,
            shg: g.alloc(m * 4)?,
            off: g.alloc((c.n_exp + 1) * 4)?,
            perm: g.alloc(r * 4)?,
            inv: g.alloc(r * 4)?,
            xs: g.zeros(r * d)?,
            xsd: g.zeros(r * d / 32 * 4)?,
            gu: g.alloc(r * 2 * c.ff_exp * 4)?,
            fq: g.zeros(r * c.ff_exp)?,
            fd: g.zeros(r * c.ff_exp / 32 * 4)?,
            y: g.alloc(r * d * 4)?,
            gush: g.alloc(m * 2 * c.ff_sh * 2)?,
            hsh: g.alloc(m * c.ff_sh * 2)?,
            ysh: g.alloc(m * d * 4)?,
            emb: g.alloc(m * d.max(ple_in) * 4)?,
            embh: g.alloc(m * d.max(ple_in) * 2)?,
            slab: g.alloc(slab_halfs * 2)?,
            slab_halfs,
            mma: !std::env::var("LLMRS_Q4B_MMA").is_ok_and(|v| v == "0"),
            xss: g.zeros(r * d / 32 * 4)?,
            fss: g.zeros(r * c.ff_exp / 32 * 4)?,
        };
        if std::env::var_os("LLMRS_VERBOSE").is_some() {
            let lm = if sup > m { format!(", layer by layer over {sup} tokens") } else { String::new() };
            eprintln!("[exp q4batch] {m} tokens per pass{lm}, {:.0} MB of buffers", b.bytes() as f64 / 1e6);
        }
        Ok(b)
    }
}

impl Qwen4 {
    /// Queue the copy of layer il's host experts into staging slot il % 2 (after that slot's last use).
    fn stage_copy(&self, g: &Gpu, st: &Stage, il: usize) -> Result<()> {
        let (off, bytes) = st.span[il];
        let h = self._host.as_ref().unwrap();
        let sl = il % 2;
        st.ev_free[sl].wait_on(g.copy_stream)?;
        if bytes > 0 {
            crate::gpu::ck(
                unsafe { crate::ffi::cuMemcpyHtoDAsync_v2(st.buf[sl].p().0, h.ptr.add(off) as *const std::ffi::c_void, bytes, g.copy_stream) },
                "q4b stage copy",
            )?;
        }
        st.ev_copy[sl].record_on(g.copy_stream)
    }

    /// Y[M, n] (ldy, from column col_off) (+)= X[M, K] (fp16, lda) @ W^T: W dequantized to fp16
    /// strips in the slab, then cuBLAS.
    #[allow(clippy::too_many_arguments)]
    fn lin(
        &self,
        g: &Gpu,
        k: &Kern,
        b: &Bufs,
        w: Mat,
        m: usize,
        x: Ptr,
        lda: usize,
        y: Ptr,
        ldy: usize,
        col_off: usize,
        beta: f32,
        c16: bool,
    ) -> Result<()> {
        let (nn, kk) = (w.n, w.k);
        let rb = row_bytes(w.ty, kk);
        let eb = if c16 { 2 } else { 4 };
        let mut strip = (b.slab_halfs / kk).min(nn).max(1);
        if strip < nn && strip >= 128 {
            strip &= !63;
        }
        let mut r0 = 0;
        while r0 < nn {
            let nr = strip.min(nn - r0);
            let wp = Ptr(w.p.0 + (r0 * rb) as u64);
            if w.ty == 5 && kk % 512 == 0 {
                k.launch(g, "llmrq_deq_lq4_64_h", (grid(nr * (kk / 512), 4), 1, 1), 128, 0, &[A::P(wp), A::I(kk as i32), A::I(nr as i32), A::P(b.slab.p())])?;
            } else {
                k.launch(g, "llm_deq_h", (grid(nr * (kk / 8), 256), 1, 1), 256, 0, &[A::P(wp), A::I(w.ty), A::I(kk as i32), A::I(nr as i32), A::P(b.slab.p())])?;
            }
            k.gemm_h(m, nr, kk, x, lda, b.slab.p(), Ptr(y.0 + ((col_off + r0) * eb) as u64), ldy, beta, c16)?;
            r0 += nr;
        }
        Ok(())
    }

    /// The hyper-connection mixer for M tokens: b.res -> b.mixed / b.mh / b.mq, inject [M, hc].
    fn mixb(&self, g: &Gpu, k: &Kern, b: &Bufs, mx: &Mixer, m: usize, inject: Ptr) -> Result<()> {
        let c = &self.cfg;
        let (d, hc, nlo) = (c.d, c.hc, c.hc_lr);
        k.launch(g, "q4b_hc_norm", (hc as u32, m as u32, 1), 256, 0, &[A::P(b.res()), A::P(mx.norm), A::I(d as i32), A::I(hc as i32), A::F(c.eps), A::P(b.xn.p()), A::P(b.xh.p())])?;
        self.lin(g, k, b, mx.down, m, b.xh.p(), hc * d, b.li.p(), mx.down.n, 0, 0.0, false)?;
        k.launch(g, "q4b_hc_lo", (m as u32, 1, 1), 256, 0, &[
            A::P(b.li.p()), A::I(mx.down.n as i32), A::I(nlo as i32), A::I(hc as i32), A::F(1.0 / hc as f32), A::P(b.lo.p()),
            A::P(if mx.inject { inject } else { Ptr(0) }),
        ])?;
        self.lin(g, k, b, mx.up, m, b.lo.p(), nlo, b.gate.p(), hc * d, 0, 0.0, false)?;
        k.launch(g, "q4b_hc_mix", (grid(d, 256), m as u32, 1), 256, 0, &[
            A::P(b.xn.p()), A::P(b.gate.p()), A::I(d as i32), A::I(hc as i32), A::P(b.mixed.p()), A::P(b.mh.p()), A::P(b.mq.p()), A::P(b.md.p()),
        ])
    }

    /// Token rows (host) of `toks` into b.res as hc identical streams.
    fn embed_b(&self, g: &Gpu, k: &Kern, b: &Bufs, toks: &[u32]) -> Result<()> {
        let d = self.cfg.d;
        let mut rows = vec![0f32; toks.len() * d];
        for (&tok, row) in toks.iter().zip(rows.chunks_exact_mut(d)) {
            self.embed_row(tok, row)?;
        }
        g.upload_to(b.emb.p(), &rows)?;
        let m = toks.len();
        k.launch(g, "q4b_embed", (grid(d, 256), self.cfg.hc as u32, m as u32), 256, 0, &[A::P(b.emb.p()), A::I(d as i32), A::I(self.cfg.hc as i32), A::P(b.res())])
    }

    /// The n-gram rows of seq[p0..p0+m] (host; the table pages are read by several threads at
    /// once, which matters when they come from disk) -> b.embh fp16 [m, ple_in].
    fn ple_rows_b(&self, g: &Gpu, k: &Kern, b: &Bufs, seq: &[u32], p0: usize, m: usize, pre: Option<&[f32]>) -> Result<usize> {
        let n_in = self.cfg.ple_dim * self.cfg.ple_off.len();
        let all = match pre {
            Some(rows) => rows.to_vec(),
            None => {
                let t0 = std::time::Instant::now();
                let (gg, t) = self.sh.need("per_layer_token_embd.weight")?;
                let all = gather_rows(&self.cfg, t.ty, gg.data(t), seq, p0, m, b.ple_threads)?;
                b.ple_ns.set(b.ple_ns.get() + t0.elapsed().as_nanos() as u64);
                all
            }
        };
        g.upload_to(b.emb.p(), &all)?;
        let n = (m * n_in) as i64;
        k.launch(g, "llm_f2h", (grid(n as usize, 256), 1, 1), 256, 0, &[A::P(b.emb.p()), A::P(b.embh.p()), A::L(n)])?;
        Ok(n_in)
    }
}

/// The n-gram rows of tokens p0..p0+m of seq (m x ple_dim*tables, f32), read by nt threads.
fn gather_rows(cfg: &Cfg, ty: GType, data: &[u8], seq: &[u32], p0: usize, m: usize, nt: usize) -> Result<Vec<f32>> {
    // The table is memory-mapped: a fault on a missing page reads a whole cluster (tens of KB)
    // for one ~136-byte row. LLMRS_Q4B_PREFETCH=1 asks for exactly the pages of these rows
    // first (PrefetchVirtualMemory). 15.6K-token prompt, time the GPU waited for the rows: cold
    // cache 1616 -> 644 ms, but warm cache 85 -> 3043 ms, so it is off by default.
    let rb = match ty {
        GType::Q8_0 => cfg.ple_dim / 32 * 34,
        GType::IQ4NL => cfg.ple_dim / 32 * 18,
        GType::Q5_1 => cfg.ple_dim / 32 * 24,
        _ => 0,
    };
    if rb > 0 && std::env::var("LLMRS_Q4B_PREFETCH").is_ok_and(|v| v == "1") {
        let base = data.as_ptr() as usize;
        let mut pages = Vec::with_capacity(m * cfg.ple_off.len() * 2);
        for i in p0..p0 + m {
            for &r in cfg.ple_rows(seq, i).iter() {
                let a = base + r as usize * rb;
                pages.push(a & !4095);
                pages.push((a + rb - 1) & !4095);
            }
        }
        prefetch_pages(pages);
    }
    let n_in = cfg.ple_dim * cfg.ple_off.len();
    let mut all = vec![0f32; m * n_in];
    let nt = nt.min(m).max(1);
    let per = m.div_ceil(nt);
    let res: Vec<Result<()>> = std::thread::scope(|sc| {
        let hs: Vec<_> = all
            .chunks_mut(per * n_in)
            .enumerate()
            .map(|(ti, part)| {
                sc.spawn(move || -> Result<()> {
                    for (j, o) in part.chunks_exact_mut(n_in).enumerate() {
                        o.copy_from_slice(&ple_gather(cfg, ty, data, seq, p0 + ti * per + j)?);
                    }
                    Ok(())
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(anyhow!("n-gram thread panicked")))).collect()
    });
    for r in res {
        r?;
    }
    Ok(all)
}

#[cfg(windows)]
fn prefetch_pages(mut pages: Vec<usize>) {
    use std::ffi::c_void;
    #[repr(C)]
    struct Range {
        va: *mut c_void,
        n: usize,
    }
    unsafe extern "system" {
        fn PrefetchVirtualMemory(process: *mut c_void, n: usize, ranges: *const Range, flags: u32) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
    }
    pages.sort_unstable();
    pages.dedup();
    let r: Vec<Range> = pages.iter().map(|&a| Range { va: a as *mut c_void, n: 4096 }).collect();
    unsafe { PrefetchVirtualMemory(GetCurrentProcess(), r.len(), r.as_ptr(), 0) };
}

#[cfg(not(windows))]
fn prefetch_pages(_pages: Vec<usize>) {}

impl Qwen4 {
    /// Layer il for the m tokens of one chunk (from p0) whose residual rows are b.res().
    #[allow(clippy::too_many_arguments)]
    fn layer_b(&self, g: &Gpu, k: &Kern, b: &Bufs, il: usize, l: &Layer, ir: usize, ia: usize, seq: &[u32], p0: usize, m: usize, stage: Option<&Stage>, last_chunk: bool, ple_pre: Option<&[f32]>) -> Result<()> {
        let c = &self.cfg;
        let (d, hc) = (c.d, c.hc);
        let w = hc * d;
        let conv_ch = 2 * c.nk * c.s + c.nv * c.s;
        let mi = m as u32;
        if let Some(p) = &l.ple {
            let n_in = self.ple_rows_b(g, k, b, seq, p0, m, ple_pre)?;
            let ldkv = (hc + 1) * d;
            self.lin(g, k, b, p.key, m, b.embh.p(), n_in, b.proj.p(), ldkv, 0, 0.0, false)?;
            self.lin(g, k, b, p.value, m, b.embh.p(), n_in, b.proj.p(), ldkv, w, 0.0, false)?;
            k.launch(g, "q4b_ple_a", (hc as u32, mi, 1), 256, 0, &[
                A::P(b.proj.p()), A::P(b.res()), A::P(p.nk), A::P(p.nq), A::P(p.nc), A::I(d as i32), A::I(hc as i32), A::F(c.eps), A::P(b.gate.p()), A::P(b.xn.p()),
            ])?;
            let hist = self.ple_hist.as_ref().unwrap().p();
            k.launch(g, "q4b_ple_b", (grid(w, 256), mi, 1), 256, 0, &[A::P(b.gate.p()), A::P(b.xn.p()), A::P(p.cw), A::P(hist), A::P(b.res()), A::I(w as i32), A::I(p0 as i32)])?;
            k.launch(g, "q4b_ple_c", (grid(w, 256), m.min(9) as u32, 1), 256, 0, &[A::P(b.xn.p()), A::P(hist), A::I(w as i32), A::I(p0 as i32), A::I(m as i32)])?;
        }
        self.mixb(g, k, b, &l.hc_attn, m, b.inj_a.p())?;
        if l.recr {
            let qkvz = l.qkvz.unwrap();
            let ld = qkvz.n;
            self.lin(g, k, b, qkvz, m, b.mh.p(), d, b.proj.p(), ld, 0, 0.0, false)?;
            let ba = l.ba.unwrap();
            self.lin(g, k, b, ba, m, b.mh.p(), d, b.ba.p(), ba.n, 0, 0.0, false)?;
            k.launch(g, "q4b_gdn_conv", (grid(conv_ch, 128), 1, 1), 128, 0, &[
                A::P(b.proj.p()), A::I(ld as i32), A::P(self.conv_state[ir].p()), A::P(l.conv_w), A::I(conv_ch as i32), A::I(m as i32), A::P(b.conv.p()),
            ])?;
            k.launch(g, "q4b_gdn_step", (c.nv as u32, (c.s / 32) as u32, 1), 128, 0, &[
                A::P(b.conv.p()), A::I(conv_ch as i32), A::P(b.ba.p()), A::P(l.dt), A::P(l.a), A::P(self.ssm_state[ir].p()), A::P(b.gdn.p()), A::I(c.nk as i32),
                A::I(c.nv as i32), A::I(m as i32), A::F(c.eps),
            ])?;
            k.launch(g, "q4b_gated_norm", (c.nv as u32, mi, 1), c.s as u32, 0, &[
                A::P(b.gdn.p()), A::P(b.proj.p()), A::I(ld as i32), A::I(conv_ch as i32), A::P(l.ssm_norm), A::I(c.nv as i32), A::I(c.s as i32), A::F(c.eps),
                A::P(b.hh.p()),
            ])?;
            self.lin(g, k, b, l.ssm_out.unwrap(), m, b.hh.p(), c.nv * c.s, b.out.p(), d, 0, 0.0, false)?;
        } else {
            let qn = c.nh * 2 * c.hd;
            let kvw = c.nkv * c.hd;
            self.lin(g, k, b, l.wq.unwrap(), m, b.mh.p(), d, b.proj.p(), qn, 0, 0.0, false)?;
            self.lin(g, k, b, l.wk.unwrap(), m, b.mh.p(), d, b.kb.p(), kvw, 0, 0.0, false)?;
            self.lin(g, k, b, l.wv.unwrap(), m, b.mh.p(), d, b.vb.p(), kvw, 0, 0.0, false)?;
            let (kc, vc, kq, ks, vq, vs) = self.kv_ptrs(ia);
            k.launch(g, "q35_qk_rope_batch", ((c.nh + c.nkv) as u32, mi, 1), c.hd as u32, 0, &[
                A::P(b.proj.p()), A::P(b.kb.p()), A::P(b.vb.p()), A::P(l.qn), A::P(l.kn), A::I(c.nh as i32), A::I(c.nkv as i32), A::I(c.hd as i32),
                A::I(c.n_rot as i32), A::F(c.rope_base), A::F(c.eps), A::I(p0 as i32), A::P(b.qrot.p()), A::I(self.kv_mode), A::P(kc), A::P(vc),
                A::P(kq), A::P(ks), A::P(vq), A::P(vs), A::I(0), A::L(0),
            ])?;
            if c.hd == 256 && m >= 16 {
                let smem = ((64 + 32 + 32) * (256 + 8) * 2) as u32;
                let scale_log2 = (1.0 / (c.hd as f32).sqrt()) * std::f32::consts::LOG2_E;
                k.launch(g, "q35_flash256_h", (grid(m, 64), c.nh as u32, 1), 128, smem, &[
                    A::P(b.qrot.p()), A::I(self.kv_mode), A::P(kc), A::P(vc), A::P(kq), A::P(ks), A::P(vq), A::P(vs), A::I(m as i32), A::I(p0 as i32),
                    A::I(c.nh as i32), A::I(c.nkv as i32), A::I((c.nh / c.nkv) as i32), A::F(scale_log2), A::P(b.proj.p()), A::P(b.hh.p()),
                ])?;
            } else {
                k.launch(g, "q35_attn_prefill_batch", (c.nh as u32, mi, 1), c.hd as u32, 0, &[
                    A::P(b.qrot.p()), A::I(self.kv_mode), A::P(kc), A::P(vc), A::P(kq), A::P(ks), A::P(vq), A::P(vs), A::I(p0 as i32), A::I(c.nh as i32),
                    A::I(c.nkv as i32), A::I(c.hd as i32), A::I((c.nh / c.nkv) as i32), A::F(1.0 / (c.hd as f32).sqrt()), A::P(b.proj.p()), A::P(b.hh.p()),
                ])?;
            }
            self.lin(g, k, b, l.wo.unwrap(), m, b.hh.p(), c.nh * c.hd, b.out.p(), d, 0, 0.0, false)?;
        }
        k.launch(g, "q4b_hc_combine", (grid(d, 256), hc as u32, mi), 256, 0, &[A::P(b.res()), A::P(b.out.p()), A::P(b.inj_a.p()), A::I(d as i32), A::I(hc as i32)])?;

        // MoE
        self.mixb(g, k, b, &l.hc_ffn, m, b.inj_f.p())?;
        let (f, nu, ne) = (c.ff_exp, c.n_used, c.n_exp);
        let r = m * nu;
        k.launch(g, "q4b_router", (mi, 1, 1), 256, 0, &[
            A::P(b.mixed.p()), A::P(l.router), A::P(l.sh_gate_w), A::I(d as i32), A::I(ne as i32), A::I(nu as i32), A::P(b.ids.p()), A::P(b.wts.p()), A::P(b.shg.p()),
        ])?;
        self.hot_count(g, k, il, b.ids.p(), r)?;
        // shared expert (dense, Tensor Cores)
        self.lin(g, k, b, l.sh_gate, m, b.mh.p(), d, b.gush.p(), 2 * c.ff_sh, 0, 0.0, true)?;
        self.lin(g, k, b, l.sh_up, m, b.mh.p(), d, b.gush.p(), 2 * c.ff_sh, c.ff_sh, 0.0, true)?;
        k.launch(g, "llm_silu_h", (grid(m * c.ff_sh, 256), 1, 1), 256, 0, &[A::P(b.gush.p()), A::I(c.ff_sh as i32), A::I(m as i32), A::P(b.hsh.p())])?;
        self.lin(g, k, b, l.sh_down, m, b.hsh.p(), c.ff_sh, b.ysh.p(), d, 0, 0.0, false)?;
        // routed experts, by expert
        k.launch(g, "q4b_moe_sort", (1, 1, 1), 1024, 0, &[A::P(b.ids.p()), A::I(r as i32), A::I(ne as i32), A::P(b.off.p()), A::P(b.perm.p()), A::P(b.inv.p())])?;
        k.launch(g, "q4b_moe_gather", (r as u32, 1, 1), 128, 0, &[A::P(b.mq.p()), A::P(b.md.p()), A::P(b.perm.p()), A::I(d as i32), A::I(nu as i32), A::P(b.xs.p()), A::P(b.xsd.p())])?;
        let (hlo, hhi) = self._host.as_ref().map_or((0u64, 0u64), |h| (h.dev, h.dev + h.bytes as u64));
        let staged = stage.filter(|_| l.tg == 5 && l.tu == 5 && l.td == 5 && d % 512 == 0 && f % 512 == 0);
        if let Some(st) = staged {
            // all experts on tensor cores: host ones from the staging slot
            let sl = il % 2;
            st.ev_copy[sl].wait_on(g.stream)?;
            let lo = self._host.as_ref().unwrap().dev + st.span[il].0 as u64;
            let hi = lo + st.span[il].1 as u64;
            let tab = st.tab[sl].p();
            k.launch(g, "q4b_stage_tab", (grid(3 * ne, 256), 1, 1), 256, 0, &[
                A::P(l.pg.p()), A::P(l.pu.p()), A::P(l.pd.p()), A::I(ne as i32), A::L(lo as i64), A::L(hi as i64), A::L(st.buf[sl].p().0 as i64), A::P(tab),
            ])?;
            let (tg, tu, td) = (tab, Ptr(tab.0 + (ne * 8) as u64), Ptr(tab.0 + (2 * ne * 8) as u64));
            k.launch(g, "llmrq_xs", (grid(r * d, 256), 1, 1), 256, 0, &[A::P(b.xs.p()), A::P(b.xsd.p()), A::I((r * d) as i32), A::P(b.xss.p())])?;
            k.launch(g, "q4b_moe_mma", (grid(2 * f, 32), ne as u32, 1), 128, 0, &[
                A::P(tg), A::P(tu), A::I(f as i32), A::I(f as i32), A::P(b.off.p()), A::P(b.xs.p()), A::P(b.xsd.p()), A::P(b.xss.p()), A::P(b.gu.p()), A::I(d as i32),
                A::I((2 * f) as i32), A::L(0), A::L(0),
            ])?;
            k.launch(g, "llm_silu_q8", (grid(f, 256), r as u32, 1), 256, 0, &[A::P(b.gu.p()), A::I(f as i32), A::P(b.fq.p()), A::P(b.fd.p())])?;
            k.launch(g, "llmrq_xs", (grid(r * f, 256), 1, 1), 256, 0, &[A::P(b.fq.p()), A::P(b.fd.p()), A::I((r * f) as i32), A::P(b.fss.p())])?;
            k.launch(g, "q4b_moe_mma", (grid(d, 32), ne as u32, 1), 128, 0, &[
                A::P(td), A::P(td), A::I(d as i32), A::I(0), A::P(b.off.p()), A::P(b.fq.p()), A::P(b.fd.p()), A::P(b.fss.p()), A::P(b.y.p()), A::I(f as i32),
                A::I(d as i32), A::L(0), A::L(0),
            ])?;
            if last_chunk {
                st.ev_free[sl].record(g)?;
                if il + 2 < self.layers.len() {
                    self.stage_copy(g, st, il + 2)?;
                }
            }
        } else if b.mma && l.tg == 5 && l.tu == 5 && l.td == 5 && d % 512 == 0 && f % 512 == 0 {
            k.launch(g, "llmrq_xs", (grid(r * d, 256), 1, 1), 256, 0, &[A::P(b.xs.p()), A::P(b.xsd.p()), A::I((r * d) as i32), A::P(b.xss.p())])?;
            k.launch(g, "q4b_moe_mma", (grid(2 * f, 32), ne as u32, 1), 128, 0, &[
                A::P(l.pg.p()), A::P(l.pu.p()), A::I(f as i32), A::I(f as i32), A::P(b.off.p()), A::P(b.xs.p()), A::P(b.xsd.p()), A::P(b.xss.p()), A::P(b.gu.p()),
                A::I(d as i32), A::I((2 * f) as i32), A::L(hlo as i64), A::L(hhi as i64),
            ])?;
            if hhi > hlo {
                k.launch(g, "q4b_moe_gu", (grid(2 * f, 4), ne as u32, 1), 128, 0, &[
                    A::P(l.pg.p()), A::P(l.pu.p()), A::I(l.tg), A::I(l.tu), A::P(b.off.p()), A::I(f as i32), A::I(d as i32), A::P(b.xs.p()), A::P(b.xsd.p()),
                    A::P(b.gu.p()), A::L(hlo as i64), A::L(hhi as i64),
                ])?;
            }
            k.launch(g, "llm_silu_q8", (grid(f, 256), r as u32, 1), 256, 0, &[A::P(b.gu.p()), A::I(f as i32), A::P(b.fq.p()), A::P(b.fd.p())])?;
            k.launch(g, "llmrq_xs", (grid(r * f, 256), 1, 1), 256, 0, &[A::P(b.fq.p()), A::P(b.fd.p()), A::I((r * f) as i32), A::P(b.fss.p())])?;
            k.launch(g, "q4b_moe_mma", (grid(d, 32), ne as u32, 1), 128, 0, &[
                A::P(l.pd.p()), A::P(l.pd.p()), A::I(d as i32), A::I(0), A::P(b.off.p()), A::P(b.fq.p()), A::P(b.fd.p()), A::P(b.fss.p()), A::P(b.y.p()),
                A::I(f as i32), A::I(d as i32), A::L(hlo as i64), A::L(hhi as i64),
            ])?;
            if hhi > hlo {
                k.launch(g, "q4b_moe_down", (grid(d, 4), ne as u32, 1), 128, 0, &[
                    A::P(l.pd.p()), A::I(l.td), A::P(b.off.p()), A::I(d as i32), A::I(f as i32), A::P(b.fq.p()), A::P(b.fd.p()), A::P(b.y.p()), A::L(hlo as i64),
                    A::L(hhi as i64),
                ])?;
            }
        } else {
            k.launch(g, "q4b_moe_gu", (grid(2 * f, 4), ne as u32, 1), 128, 0, &[
                A::P(l.pg.p()), A::P(l.pu.p()), A::I(l.tg), A::I(l.tu), A::P(b.off.p()), A::I(f as i32), A::I(d as i32), A::P(b.xs.p()), A::P(b.xsd.p()),
                A::P(b.gu.p()), A::L(0), A::L(0),
            ])?;
            k.launch(g, "llm_silu_q8", (grid(f, 256), r as u32, 1), 256, 0, &[A::P(b.gu.p()), A::I(f as i32), A::P(b.fq.p()), A::P(b.fd.p())])?;
            k.launch(g, "q4b_moe_down", (grid(d, 4), ne as u32, 1), 128, 0, &[
                A::P(l.pd.p()), A::I(l.td), A::P(b.off.p()), A::I(d as i32), A::I(f as i32), A::P(b.fq.p()), A::P(b.fd.p()), A::P(b.y.p()), A::L(0), A::L(0),
            ])?;
        }
        k.launch(g, "q4b_moe_combine", (grid(d, 256), mi, 1), 256, 0, &[
            A::P(b.y.p()), A::P(b.wts.p()), A::P(b.inv.p()), A::I(nu as i32), A::P(b.ysh.p()), A::P(b.shg.p()), A::I(d as i32), A::P(b.out.p()),
        ])?;
        k.launch(g, "q4b_hc_combine", (grid(d, 256), hc as u32, mi), 256, 0, &[A::P(b.res()), A::P(b.out.p()), A::P(b.inj_f.p()), A::I(d as i32), A::I(hc as i32)])?;
        Ok(())
    }

    /// t tokens from p0 (at most b.sup): one chunk of up to b.m tokens through all layers, or
    /// (layer-major) every chunk through layer 0, then layer 1, ..., so each layer's staged
    /// host experts cross PCIe once for all of them.
    pub(super) fn step_batch(&self, g: &Gpu, k: &Kern, seq: &[u32], p0: usize, t: usize, all: Option<Ptr>, last: bool) -> Result<()> {
        let b = self.b.as_ref().ok_or_else(|| anyhow!("q4batch buffers missing"))?;
        let c = &self.cfg;
        let s = &self.s;
        if p0 + t > self.cap {
            bail!("context full ({} positions)", self.cap);
        }
        if t > b.sup {
            bail!("q4batch: {t} tokens > {}", b.sup);
        }
        let (d, hc) = (c.d, c.hc);
        let w = hc * d;
        let chunks: Vec<(usize, usize)> = (0..t).step_by(b.m).map(|j| (p0 + j, b.m.min(t - j))).collect();
        let rows = |j: usize| -> u64 { if chunks.len() == 1 { 0 } else { b.resx.as_ref().unwrap().p().0 + (j * b.m * w * 4) as u64 } };
        for (j, &(pj, mj)) in chunks.iter().enumerate() {
            b.cur.set(rows(j));
            self.embed_b(g, k, b, &seq[pj..pj + mj])?;
        }
        let stage = self.stage.as_ref().filter(|st| t >= st.min && b.mma);
        if let Some(st) = stage {
            // copies start after everything queued so far (expert swaps of q4hot included)
            st.ev_start.record(g)?;
            st.ev_start.wait_on(g.copy_stream)?;
            for il in 0..self.layers.len().min(2) {
                self.stage_copy(g, st, il)?;
            }
        }
        let (mut ir, mut ia) = (0usize, 0usize);
        // the n-gram rows of all t tokens are read on other threads while the GPU runs the
        // layers before the n-gram layer
        let ple_src = match self.layers.iter().any(|l| l.ple.is_some()) {
            true => {
                let (gg, tt) = self.sh.need("per_layer_token_embd.weight")?;
                Some((tt.ty, gg.data(tt)))
            }
            false => None,
        };
        let cfg = &self.cfg;
        let nt = b.ple_threads;
        let r = std::thread::scope(|sc| -> Result<()> {
            let mut job = ple_src.map(|(ty, data)| sc.spawn(move || (std::time::Instant::now(), gather_rows(cfg, ty, data, seq, p0, t, nt))));
            let mut pre: Option<Vec<f32>> = None;
            let n_in = cfg.ple_dim * cfg.ple_off.len();
            for (il, l) in self.layers.iter().enumerate() {
                if l.ple.is_some() && pre.is_none() {
                    if let Some(h) = job.take() {
                        let w0 = std::time::Instant::now();
                        let (_t0, rows) = h.join().map_err(|_| anyhow!("n-gram thread panicked"))?;
                        pre = Some(rows?);
                        // time the GPU waited for the rows
                        b.ple_ns.set(b.ple_ns.get() + w0.elapsed().as_nanos() as u64);
                    }
                }
                for (j, &(pj, mj)) in chunks.iter().enumerate() {
                    b.cur.set(rows(j));
                    let pr = pre.as_deref().filter(|_| l.ple.is_some()).map(|v| &v[(pj - p0) * n_in..(pj - p0 + mj) * n_in]);
                    self.layer_b(g, k, b, il, l, ir, ia, seq, pj, mj, stage, j + 1 == chunks.len(), pr)?;
                }
                if l.recr {
                    ir += 1;
                } else {
                    ia += 1;
                }
            }
            if let Some(a) = all {
                for (j, &(pj, mj)) in chunks.iter().enumerate() {
                    b.cur.set(rows(j));
                    self.mixb(g, k, b, &self.head, mj, Ptr(0))?;
                    self.lin(g, k, b, self.output, mj, b.mh.p(), d, a.f32((pj - p0) * self.output.n), self.output.n, 0, 0.0, false)?;
                }
            }
            if last || all.is_some() {
                // the last token through the single-token head: s.mixed and s.logits as after step()
                let (j, &(_, mj)) = chunks.iter().enumerate().last().unwrap();
                b.cur.set(rows(j));
                g.copy(s.res.p(), b.res().f32((mj - 1) * w), w * 4)?;
                self.mix(g, k, &self.head, Ptr(0))?;
                self.gemv(g, k, &[self.output], s.mq.p(), s.md.p(), s.logits.p(), false)?;
            }
            if let Some(h) = job.take() {
                let _ = h.join();
            }
            Ok(())
        });
        b.cur.set(0);
        r
    }

    /// Run seq[start..] in passes of up to b.m tokens (none straddles pos0, so logits rows for
    /// `all` start at pos0).
    pub(super) fn forward_batched(&self, g: &Gpu, k: &Kern, seq: &[u32], start: usize, pos0: usize, all: Option<Ptr>) -> Result<()> {
        let n = self.b.as_ref().map_or(1, |b| b.sup);
        let t0 = std::time::Instant::now();
        if let Some(b) = &self.b {
            b.ple_ns.set(0);
        }
        let mut p = start;
        while p < seq.len() {
            let mut end = (p + n).min(seq.len());
            if p < pos0 && end > pos0 {
                end = pos0;
            }
            let rows = all.filter(|_| p >= pos0).map(|a| a.f32((p - pos0) * self.output.n));
            if end - p == 1 && rows.is_none() {
                self.step(g, k, seq, p, None)?;
            } else {
                self.step_batch(g, k, seq, p, end - p, rows, end == seq.len())?;
            }
            p = end;
        }
        if let Some(b) = self.b.as_ref().filter(|b| b.prof && seq.len() - start > 1) {
            g.sync()?;
            eprintln!(
                "[exp q4batch] {} tokens in {:.0} ms, waited {:.0} ms for n-gram rows ({} threads)",
                seq.len() - start,
                t0.elapsed().as_secs_f64() * 1e3,
                b.ple_ns.get() as f64 / 1e6,
                b.ple_threads
            );
        }
        Ok(())
    }
}
