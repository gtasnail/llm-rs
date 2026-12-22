//! Experiment `q4graph`: the qwen4 one-token decode step as a CUDA graph (kernels: `exp/q4g.cu`).
//! The step is ~1000 small kernels; launched one by one the CPU's launch cost sets the pace. The
//! token's inputs (embedding row, n-gram rows, position) go through a pinned staging ring into
//! fixed device buffers, then one graph launch runs the step. Two decode kernels also change
//! (lossless, same math): attention over the KV cache uses fz_attn_dec (exp/fuse.cu: all query
//! heads of a kv head together, LLMRS_Q4G_NSP splits, default 128; LLMRS_Q4G_ATTN=0 for the
//! q35 split kernel) and the MoE router runs its 257 dot products in parallel
//! (LLMRS_Q4G_ROUTER=0 for the one-block q4_router).
//! Child module of `qwen4` (declared there with `#[path]`). Removing it = this file, `q4g.cu`,
//! its `concat!` entry in `kern.rs`, and the lines in `qwen4.rs` that mention `q4g`.
use crate::llm::kern::{
    cuGraphDestroy, cuGraphExecDestroy, cuGraphInstantiateWithFlags, cuGraphLaunch, cuStreamBeginCapture_v2, cuStreamEndCapture,
};
use super::*;
use crate::gpu::ck;
use std::cell::{Cell, RefCell};
use std::ffi::c_void;

/// Key/value splits of the decode attention.
/// Staging slots: the CPU fills slot i while earlier tokens may still be queued.
const SLOTS: usize = 16;

struct Exec(*mut c_void);
impl Drop for Exec {
    fn drop(&mut self) { unsafe { cuGraphExecDestroy(self.0) }; }
}

pub(super) struct G {
    emb: Buf,
    ple: Buf,
    dpos: Buf,
    pub(super) part_m: Buf,
    pub(super) part_l: Buf,
    pub(super) part_o: Buf,
    stage: HostMap,
    slot_bytes: usize,
    slot: Cell<usize>,
    exec: RefCell<Option<Exec>>,
    /// LLMRS_Q4G_PROF=1: time the host side n-gram gather
    prof: bool,
    nograph: bool,
    /// fz_attn_dec kernel name, or None for q35_attn_dec_split_d
    attn: Option<&'static str>,
    /// fz_attn_rows kernel name for q4 KV decode
    rows: Option<&'static str>,
    pub(super) nsp: usize,
    /// parallel router logits [E + 1]
    pub(super) router: Option<Buf>,
    /// mixer in 3 launches (q4g_hc_down, q4g_hc_up_mix); LLMRS_Q4G_MIX=0 off
    pub(super) mix: bool,
    /// while graph_kernels runs (and mix is on): a residual combine waiting to be fused into the
    /// next mixer's norm (its inject pointer)
    pub(super) fuse: std::cell::Cell<bool>,
    pub(super) pend: std::cell::Cell<Option<u64>>,
    ple_n: Cell<u64>,
    ple_us: Cell<f64>,
}

impl G {
    pub(super) fn bytes(&self) -> usize {
        self.emb.bytes
            + self.ple.bytes
            + self.dpos.bytes
            + self.part_m.bytes
            + self.part_l.bytes
            + self.part_o.bytes
            + self.router.as_ref().map_or(0, |b| b.bytes)
    }

    pub(super) fn new(g: &Gpu, c: &Cfg, kv_mode: i32) -> Result<G> {
        let ple_in = (c.ple_dim * c.ple_off.len()).max(1);
        let off = |n: &str| std::env::var(n).is_ok_and(|v| v == "0");
        let grp = c.nh / c.nkv.max(1);
        let attn = if off("LLMRS_Q4G_ATTN") || c.hd != 256 {
            None
        } else {
            [None, None, None, None, Some("fz_attn_dec4"), None, Some("fz_attn_dec6"), None, Some("fz_attn_dec8")].get(grp).copied().flatten()
        };
        let rows = if kv_mode == 2 && attn.is_some() && !off("LLMRS_Q4G_ROWS") {
            [None, None, None, None, Some("fz_attn_rows4"), None, Some("fz_attn_rows6"), None, Some("fz_attn_rows8")].get(grp).copied().flatten()
        } else {
            None
        };
        let nsp: usize =
            std::env::var("LLMRS_Q4G_NSP").ok().and_then(|v| v.parse().ok()).unwrap_or(if attn.is_some() { 128 } else { 32 }).clamp(1, 512);
        let router = if off("LLMRS_Q4G_ROUTER") { None } else { Some(g.alloc((c.n_exp + 1) * 4)?) };
        let mix = !off("LLMRS_Q4G_MIX");
        if std::env::var_os("LLMRS_VERBOSE").is_some() {
            eprintln!(
                "[exp q4graph] attention {} ({nsp} splits), router {}, mixer {}",
                rows.or(attn).unwrap_or("q35_attn_dec_split_d"),
                if router.is_some() { "parallel" } else { "one block" },
                if mix { "fused" } else { "generic" }
            );
        }
        let slot_bytes = (c.d + ple_in + 4) * 4;
        Ok(G {
            emb: g.alloc(c.d * 4)?,
            ple: g.alloc(ple_in * 4)?,
            dpos: g.alloc(4)?,
            part_m: g.alloc(c.nh * nsp * 4)?,
            part_l: g.alloc(c.nh * nsp * 4)?,
            part_o: g.alloc(c.nh * nsp * c.hd * 4)?,
            stage: HostMap::new(slot_bytes * SLOTS)?,
            slot_bytes,
            slot: Cell::new(0),
            exec: RefCell::new(None),
            prof: std::env::var_os("LLMRS_Q4G_PROF").is_some(),
            nograph: std::env::var_os("LLMRS_Q4G_NOGRAPH").is_some(),
            attn,
            rows,
            nsp,
            router,
            mix,
            fuse: std::cell::Cell::new(false),
            pend: std::cell::Cell::new(None),
            ple_n: Cell::new(0),
            ple_us: Cell::new(0.0),
        })
    }
}

impl Qwen4 {
    /// One token (toks[pos]) through the graph; same results as step().
    pub(super) fn step_graph(&self, g: &Gpu, k: &Kern, gr: &G, toks: &[u32], pos: usize) -> Result<()> {
        let c = &self.cfg;
        if pos >= self.cap {
            bail!("context full ({} positions)", self.cap);
        }
        // stage the inputs
        let i = gr.slot.get();
        if i == 0 {
            g.sync()?; // the copies out of every slot have run
        }
        gr.slot.set((i + 1) % SLOTS);
        let base = unsafe { gr.stage.ptr.add(i * gr.slot_bytes) };
        let d = c.d;
        {
            let row = unsafe { std::slice::from_raw_parts_mut(base as *mut f32, d) };
            self.embed_row(toks[pos], row)?;
            g.htod_raw(gr.emb.p(), base, d * 4)?;
        }
        if c.ple_layer.is_some() {
            let t0 = std::time::Instant::now();
            let e = self.ple_embed(toks, pos)?;
            if gr.prof {
                let (n, us) = (gr.ple_n.get() + 1, gr.ple_us.get() + t0.elapsed().as_secs_f64() * 1e6);
                gr.ple_n.set(n);
                gr.ple_us.set(us);
                if n % 128 == 0 {
                    eprintln!("[exp q4graph] n-gram rows: {:.0} us per token (last 128)", us / 128.0);
                    gr.ple_us.set(0.0);
                }
            }
            let p = unsafe { base.add(d * 4) };
            unsafe { std::ptr::copy_nonoverlapping(e.as_ptr() as *const u8, p, e.len() * 4) };
            g.htod_raw(gr.ple.p(), p, e.len() * 4)?;
        }
        let pp = unsafe { base.add(gr.slot_bytes - 4) };
        unsafe { *(pp as *mut i32) = pos as i32 };
        g.htod_raw(gr.dpos.p(), pp, 4)?;

        if gr.nograph {
            // LLMRS_Q4G_NOGRAPH=1: the same kernels launched one by one (LLMRS_DEBUG=2 times each)
            return self.graph_kernels(g, k, gr);
        }
        if gr.exec.borrow().is_none() {
            let mut graph = std::ptr::null_mut();
            ck(unsafe { cuStreamBeginCapture_v2(g.stream, 1) }, "cuStreamBeginCapture(q4)")?;
            let r = self.graph_kernels(g, k, gr);
            let e = unsafe { cuStreamEndCapture(g.stream, &mut graph) };
            r?;
            ck(e, "cuStreamEndCapture(q4)")?;
            let mut exec = std::ptr::null_mut();
            let e = unsafe { cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
            unsafe { cuGraphDestroy(graph) };
            ck(e, "cuGraphInstantiate(q4)")?;
            *gr.exec.borrow_mut() = Some(Exec(exec));
        }
        ck(unsafe { cuGraphLaunch(gr.exec.borrow().as_ref().unwrap().0, g.stream) }, "cuGraphLaunch(q4)")
    }

    /// step()'s kernels with the position on the device (captured once).
    fn graph_kernels(&self, g: &Gpu, k: &Kern, gr: &G) -> Result<()> {
        let c = &self.cfg;
        let s = &self.s;
        let (d, hc) = (c.d, c.hc);
        k.launch(g, "q4b_embed", (grid(d, 256), hc as u32, 1), 256, 0, &[A::P(gr.emb.p()), A::I(d as i32), A::I(hc as i32), A::P(s.res.p())])?;
        let (mut ir, mut ia) = (0usize, 0usize);
        gr.fuse.set(gr.mix);
        gr.pend.set(None);
        for (il, l) in self.layers.iter().enumerate() {
            if let Some(p) = &l.ple {
                self.flush_combine(g, k)?;
                let n = c.ple_dim * c.ple_off.len();
                k.launch(g, "q4_quant", (grid(n, 256), 1, 1), 256, 0, &[A::P(gr.ple.p()), A::I(n as i32), A::P(s.mq.p()), A::P(s.md.p())])?;
                self.gemv(g, k, &[p.key, p.value], s.mq.p(), s.md.p(), s.ple_kv.p(), false)?;
                k.launch(g, "q4g_ple", (hc as u32, 1, 1), 256, 0, &[
                    A::P(s.ple_kv.p()), A::P(s.res.p()), A::P(p.nk), A::P(p.nq), A::P(p.nc), A::P(p.cw), A::P(self.ple_hist.as_ref().unwrap().p()), A::P(gr.dpos.p()),
                    A::I(d as i32), A::I(hc as i32), A::F(c.eps),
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
                    A::P(s.proj.p()), A::P(s.kv.p()), A::P(s.kv.p().f32(kvw)), A::P(l.qn), A::P(l.kn), A::I(c.nh as i32), A::I(c.nkv as i32), A::I(c.hd as i32),
                    A::I(c.n_rot as i32), A::F(c.rope_base), A::F(c.eps), A::P(gr.dpos.p()), A::P(s.qrot.p()), A::I(self.kv_mode), A::P(kc), A::P(vc), A::P(kq),
                    A::P(ks), A::P(vq), A::P(vs),
                ])?;
                let scale = 1.0 / (c.hd as f32).sqrt();
                if let Some(name) = gr.rows {
                    let gq = c.nh / c.nkv;
                    k.launch(g, name, (c.nkv as u32, gr.nsp as u32, 1), 128, 0, &[
                        A::P(s.qrot.p()), A::P(kq), A::P(ks), A::P(vq), A::P(vs), A::P(gr.dpos.p()), A::I(0), A::L(0), A::I(0), A::I(c.nh as i32),
                        A::I(c.nkv as i32), A::I(gq as i32), A::I(1), A::I(1), A::I(0), A::F(scale), A::P(gr.part_m.p()), A::P(gr.part_l.p()),
                        A::P(gr.part_o.p()),
                    ])?;
                } else {
                    match gr.attn {
                        Some(name) => k.launch(g, name, (c.nkv as u32, gr.nsp as u32, 1), 128, 0, &[
                            A::P(s.qrot.p()), A::I(self.kv_mode), A::P(kc), A::P(vc), A::P(kq), A::P(ks), A::P(vq), A::P(vs), A::P(gr.dpos.p()),
                            A::I(c.nkv as i32), A::F(scale), A::P(gr.part_m.p()), A::P(gr.part_l.p()), A::P(gr.part_o.p()),
                        ])?,
                        None => k.launch(g, "q35_attn_dec_split_d", (c.nh as u32, gr.nsp as u32, 1), c.hd as u32, 0, &[
                            A::P(s.qrot.p()), A::I(self.kv_mode), A::P(kc), A::P(vc), A::P(kq), A::P(ks), A::P(vq), A::P(vs), A::P(gr.dpos.p()),
                            A::I(c.nkv as i32), A::I(c.hd as i32), A::I((c.nh / c.nkv) as i32), A::F(scale), A::P(gr.part_m.p()), A::P(gr.part_l.p()),
                            A::P(gr.part_o.p()),
                        ])?,
                    }
                }
                k.launch(g, "q35_attn_merge_d", (c.nh as u32, 1, 1), c.hd as u32, 0, &[
                    A::P(gr.part_m.p()), A::P(gr.part_l.p()), A::P(gr.part_o.p()), A::I(gr.nsp as i32), A::I(c.hd as i32), A::P(s.proj.p()), A::P(s.xq.p()),
                    A::P(s.xd.p()),
                ])?;
                self.gemv(g, k, &[l.wo.unwrap()], s.xq.p(), s.xd.p(), s.out.p(), false)?;
                ia += 1;
            }
            self.combine(g, k, s.inj_a.p())?;
            self.moe_kernels(g, k, il, l)?;
        }
        self.mix(g, k, &self.head, Ptr(0))?;
        self.flush_combine(g, k)?;
        gr.fuse.set(false);
        self.gemv(g, k, &[self.output], s.mq.p(), s.md.p(), s.logits.p(), false)
    }
}
