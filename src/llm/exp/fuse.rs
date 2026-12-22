//! Experiment `fuse`: the qwen35 decode step with the small kernels folded into the big ones
//! (kernels and design: `exp/fuse.cu`). Child module of `qwen35` (declared there with `#[path]`) so
//! it can use the model's buffers. Removing it = this file, `fuse.cu`, its `concat!` entry in
//! `kern.rs`, and the lines in `qwen35.rs` that mention `fuse`.
use super::*;

/// Sparse-down neuron splits per 512 columns (each split's neuron range must fit 512 slots).
const SPLITS: usize = 48;

pub(super) struct Fuse {
    /// norm sums of squares: [2 * layer] before the mixer, [2 * layer + 1] before the FFN, then
    /// [2 * n_layer + layer] for sum(h^2) of the FFN; zeroed every step
    ss: Buf,
    nss: usize,
    /// q8 of the mixer output (DeltaNet gated norm or attention), with block sums
    mq: Buf,
    md: Buf,
    ms: Buf,
    /// last-block counters of fz_down, one per 512-column slice
    cnt: Buf,
    /// fz_attn_dec partials (max, sum, output) and its split count; None = the engine's
    /// q35_attn_dec_split_d (hd != 256, more than 8 query heads per kv head, or LLMRS_FZ_ATTN=0)
    attn: Option<(Buf, Buf, Buf, usize)>,
    /// fz_attn_rows (q4 KV only) for decode (uses `attn`'s buffers) and for tree verification
    /// (its own partials and split count); off with LLMRS_FZ_ROWS=0
    rows: bool,
    tree: Option<(Buf, Buf, Buf, usize)>,
    /// tree verification on Tensor Cores (fz_attn_tc) with this split count; off with LLMRS_FZ_TC=0
    tc: Option<usize>,
    pub(super) on: bool,
}

impl Qwen35 {
    fn fuse_check(&self) -> std::result::Result<(), String> {
        let c = &self.cfg;
        if self.host_layers > 0 {
            return Err(format!("{} layers are in host memory", self.host_layers));
        }
        if c.s != 128 || c.d % 512 != 0 || c.nv * c.s != 6144 && c.nv * c.s % 512 != 0 || c.ff.div_ceil(SPLITS) > 512 {
            return Err("model shape not supported".into());
        }
        let lq4 = |m: &Mat, k: usize| m.ty == 5 && m.k == k;
        for (li, l) in self.layers.iter().enumerate() {
            if !lq4(&l.ffn_gate, c.d) || !lq4(&l.ffn_up, c.d) || l.ffn_down.ty != 6 {
                return Err(format!("layer {li}: FFN is not LQ4_64 / LQ4_64T"));
            }
            if l.recr {
                let ba = l.ba.ok_or("unfused beta/alpha")?;
                let main_ok = match (l.qkvz, l.qkv, l.z_gate) {
                    (Some(m), _, _) => lq4(&m, c.d),
                    (None, Some(a), Some(b)) => lq4(&a, c.d) && lq4(&b, c.d),
                    _ => false,
                };
                let so = l.ssm_out.ok_or("missing ssm_out")?;
                if !main_ok || !(lq4(&ba, c.d) || ba.ty == 3 && ba.k == c.d) || !lq4(&so, c.nv * c.s) || so.n % 32 != 0 {
                    return Err(format!("layer {li}: DeltaNet tensors not LQ4_64"));
                }
            } else {
                let ok = [l.wq, l.wk, l.wv].iter().all(|m| m.is_some_and(|m| lq4(&m, c.d)))
                    && l.wo.is_some_and(|m| lq4(&m, c.nh * c.hd) && m.n % 32 == 0);
                if !ok || c.nh * c.hd > 6144 {
                    return Err(format!("layer {li}: attention tensors not LQ4_64"));
                }
            }
        }
        Ok(())
    }

    pub(super) fn fuse_build(&self, g: &Gpu) -> Result<Option<Fuse>> {
        if !crate::llm::exp::on("fuse") {
            return Ok(None);
        }
        if let Err(why) = self.fuse_check() {
            if std::env::var_os("LLMRS_VERBOSE").is_some() {
                eprintln!("[exp fuse] not used: {why}");
            }
            return Ok(None);
        }
        let nl = self.layers.len();
        let nss = 3 * nl + 2;
        let k = (self.cfg.nv * self.cfg.s).max(self.cfg.nh * self.cfg.hd);
        let c = &self.cfg;
        let attn = if c.hd == 256 && c.nh % c.nkv == 0 && [4, 6, 8].contains(&(c.nh / c.nkv)) && std::env::var("LLMRS_FZ_ATTN").map_or(true, |v| v != "0") {
            let nsp: usize = std::env::var("LLMRS_FZ_NSP").ok().and_then(|v| v.parse().ok()).unwrap_or(if self.kv_mode == 2 { 32 } else { 64 }).clamp(1, 512);
            Some((g.alloc(c.nh * nsp * 4)?, g.alloc(c.nh * nsp * 4)?, g.alloc(c.nh * nsp * c.hd * 4)?, nsp))
        } else {
            None
        };
        let rows = attn.is_some() && self.kv_mode == 2 && std::env::var("LLMRS_FZ_ROWS").map_or(true, |v| v != "0");
        let env_n = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d).clamp(1, 512);
        let tc = (rows && c.nh / c.nkv * MAX_VERIFY <= 64 && std::env::var("LLMRS_FZ_TC").map_or(true, |v| v != "0"))
            .then(|| env_n("LLMRS_FZ_TCNSP", (2 * g.sms.max(1) as usize).div_ceil(c.nkv)));  // 2 blocks per SM, one wave
        let tree = if rows && crate::llm::exp::on("tree") {
            let nsp = env_n("LLMRS_FZ_TNSP", 32);
            let n = c.nh * MAX_VERIFY * nsp.max(tc.unwrap_or(0));
            Some((g.alloc(n * 4)?, g.alloc(n * 4)?, g.alloc(n * c.hd * 4)?, nsp))
        } else {
            None
        };
        Ok(Some(Fuse {
            attn,
            rows,
            tree,
            tc,
            ss: g.zeros(nss * 4)?,
            nss,
            mq: g.alloc(k)?,
            md: g.alloc(k / 32 * 4)?,
            ms: g.alloc(k / 32 * 4)?,
            cnt: g.zeros(self.cfg.d / 512 * 4)?,
            on: true,
        }))
    }

    /// Every layer of the decode step (everything before the final norm + LM head).
    pub(super) fn fuse_run(&self, g: &Gpu, k: &Kern, f: &Fuse) -> Result<()> {
        let c = &self.cfg;
        let s = &self.s;
        let nl = self.layers.len();
        let conv_ch = 2 * c.nk * c.s + c.nv * c.s;
        let kvw = c.nkv * c.hd;
        let ss = |i: usize| f.ss.p().f32(i);
        g.memset(f.ss.p(), f.nss * 4)?;
        // layer 0's input norm the ordinary way (x comes from the embedding)
        let l0 = &self.layers[0];
        k.launch(
            g,
            "llmrq_norm_q8_xs",
            (1, 1, 1),
            1024,
            0,
            &[
                A::P(s.x.p()), A::P(l0.attn_norm), A::I(c.d as i32), A::F(c.eps),
                A::P(s.xq.p()), A::P(s.xd.p()), A::P(s.xs.p()), A::P(Ptr::NULL), A::P(Ptr::NULL),
            ],
        )?;
        let (mut ir, mut ia) = (0usize, 0usize);
        for (li, l) in self.layers.iter().enumerate() {
            let pre = if li == 0 { Ptr::NULL } else { ss(2 * li) };
            if l.recr {
                let ba = l.ba.unwrap();
                let (a, b, nproj) = match l.qkvz {
                    Some(m) => (m, None, 1),
                    None => (l.qkv.unwrap(), l.z_gate, 2),
                };
                // segments: a -> proj, [b -> proj + a.n], ba (may be Q8_0) always segment 2 -> s.ba
                let s1 = b.map_or((Mat::new(Ptr::NULL, 5, 0, c.d), Ptr::NULL), |z| (z, s.proj.p().f32(a.n)));
                let s2 = (ba, s.ba.p());
                let rows = a.n + s1.0.n + s2.0.n;
                k.launch(
                    g,
                    "fz_gemv",
                    (grid(rows, 4), 1, 1),
                    128,
                    0,
                    &[
                        A::P(a.p), A::I(a.n as i32), A::P(s.proj.p()),
                        A::P(s1.0.p), A::I(s1.0.n as i32), A::P(s1.1),
                        A::P(s2.0.p), A::I(s2.0.n as i32), A::I(s2.0.ty), A::P(s2.1),
                        A::P(s.xq.p()), A::P(s.xd.p()), A::P(s.xs.p()), A::P(pre), A::F(c.eps), A::I(c.d as i32),
                        A::I(nproj), A::I(conv_ch as i32), A::P(self.conv_state[ir].p()), A::P(l.conv_w), A::P(s.conv.p()),
                    ],
                )?;
                k.launch(
                    g,
                    "fz_gdn",
                    (c.nv as u32, 1, 1),
                    512,
                    0,
                    &[
                        A::P(s.conv.p()), A::P(s.ba.p()), A::P(l.dt), A::P(l.a), A::P(self.ssm_state[ir].p()),
                        A::P(s.proj.p().f32(conv_ch)), A::P(l.ssm_norm), A::I(c.nk as i32), A::I(c.nv as i32),
                        A::I(c.s as i32), A::F(c.eps), A::P(f.mq.p()), A::P(f.md.p()), A::P(f.ms.p()),
                    ],
                )?;
                let so = l.ssm_out.unwrap();
                self.fuse_res(g, k, f, so, c.nv * c.s, l.post_norm, ss(2 * li + 1))?;
                ir += 1;
            } else {
                let (wq, wk, wv, wo) = (l.wq.unwrap(), l.wk.unwrap(), l.wv.unwrap(), l.wo.unwrap());
                k.launch(
                    g,
                    "fz_gemv",
                    (grid(wq.n + wk.n + wv.n, 4), 1, 1),
                    128,
                    0,
                    &[
                        A::P(wq.p), A::I(wq.n as i32), A::P(s.proj.p()),
                        A::P(wk.p), A::I(wk.n as i32), A::P(s.kv.p()),
                        A::P(wv.p), A::I(wv.n as i32), A::I(wv.ty), A::P(s.kv.p().f32(kvw)),
                        A::P(s.xq.p()), A::P(s.xd.p()), A::P(s.xs.p()), A::P(pre), A::F(c.eps), A::I(c.d as i32),
                        A::I(0), A::I(0), A::P(Ptr::NULL), A::P(Ptr::NULL), A::P(Ptr::NULL),
                    ],
                )?;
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
                        A::P(s.qrot.p()), A::I(self.kv_mode), A::P(kc_p), A::P(vc_p),
                        A::P(kq_p), A::P(ks_p), A::P(vq_p), A::P(vs_p),
                    ],
                )?;
                let (pm, pl, po, nsp) = match &f.attn {
                    Some((pm, pl, po, nsp)) if f.rows => {
                        let gq = c.nh / c.nkv;
                        k.launch(
                            g,
                            &format!("fz_attn_rows{gq}"),
                            (c.nkv as u32, *nsp as u32, 1),
                            128,
                            0,
                            &[
                                A::P(s.qrot.p()), A::P(kq_p), A::P(ks_p), A::P(vq_p), A::P(vs_p), A::P(s.d_pos.p()),
                                A::I(0), A::L(0), A::I(0), A::I(c.nh as i32), A::I(c.nkv as i32),
                                A::I(gq as i32), A::I(1), A::I(1), A::I(0), A::F(1.0 / (c.hd as f32).sqrt()),
                                A::P(pm.p()), A::P(pl.p()), A::P(po.p()),
                            ],
                        )?;
                        (pm.p(), pl.p(), po.p(), *nsp)
                    }
                    Some((pm, pl, po, nsp)) => {
                        k.launch(
                            g,
                            ["", "", "", "", "fz_attn_dec4", "", "fz_attn_dec6", "", "fz_attn_dec8"][c.nh / c.nkv],
                            (c.nkv as u32, *nsp as u32, 1),
                            128,
                            0,
                            &[
                                A::P(s.qrot.p()), A::I(self.kv_mode), A::P(kc_p), A::P(vc_p),
                                A::P(kq_p), A::P(ks_p), A::P(vq_p), A::P(vs_p),
                                A::P(s.d_pos.p()), A::I(c.nkv as i32),
                                A::F(1.0 / (c.hd as f32).sqrt()), A::P(pm.p()), A::P(pl.p()), A::P(po.p()),
                            ],
                        )?;
                        (pm.p(), pl.p(), po.p(), *nsp)
                    }
                    None => {
                        k.launch(
                            g,
                            "q35_attn_dec_split_d",
                            (c.nh as u32, ATTN_SPLITS as u32, 1),
                            c.hd as u32,
                            0,
                            &[
                                A::P(s.qrot.p()), A::I(self.kv_mode), A::P(kc_p), A::P(vc_p),
                                A::P(kq_p), A::P(ks_p), A::P(vq_p), A::P(vs_p),
                                A::P(s.d_pos.p()), A::I(c.nkv as i32), A::I(c.hd as i32),
                                A::I((c.nh / c.nkv) as i32), A::F(1.0 / (c.hd as f32).sqrt()),
                                A::P(s.part_m.p()), A::P(s.part_l.p()), A::P(s.part_o.p()),
                            ],
                        )?;
                        (s.part_m.p(), s.part_l.p(), s.part_o.p(), ATTN_SPLITS)
                    }
                };
                k.launch(
                    g,
                    "fz_attn_merge",
                    (c.nh as u32, 1, 1),
                    c.hd as u32,
                    0,
                    &[
                        A::P(pm), A::P(pl), A::P(po), A::I(nsp as i32),
                        A::I(c.hd as i32), A::P(s.proj.p()), A::P(f.mq.p()), A::P(f.md.p()), A::P(f.ms.p()),
                    ],
                )?;
                self.fuse_res(g, k, f, wo, c.nh * c.hd, l.post_norm, ss(2 * li + 1))?;
                ia += 1;
            }
            k.launch(
                g,
                "fz_gate_up",
                (grid(c.ff, 4), 1, 1),
                128,
                0,
                &[
                    A::P(l.ffn_gate.p), A::P(l.ffn_up.p), A::P(s.xq.p()), A::P(s.xd.p()), A::P(s.xs.p()),
                    A::P(ss(2 * li + 1)), A::F(c.eps), A::I(c.d as i32), A::I(c.ff as i32), A::P(s.h_buf.p()),
                    A::P(ss(2 * nl + li)),
                ],
            )?;
            // the next layer's input norm is produced here (none after the last layer: the head
            // norm runs the ordinary way)
            let wn = self.layers.get(li + 1).map_or(Ptr::NULL, |n| n.attn_norm);
            k.launch(
                g,
                "fz_down",
                ((c.d / 512) as u32, SPLITS as u32, 1),
                128,
                0,
                &[
                    A::P(l.ffn_down.p), A::P(s.h_buf.p()), A::I(c.ff as i32), A::P(ss(2 * nl + li)),
                    A::F(self.thresh_mul), A::I(c.d as i32), A::P(s.x.p()), A::P(wn),
                    A::P(s.xq.p()), A::P(s.xd.p()), A::P(s.xs.p()), A::P(ss(2 * (li + 1))), A::P(f.cnt.p()),
                ],
            )?;
        }
        Ok(())
    }

    /// Tree-verification attention with fz_attn_rows when the experiment is on and the KV cache is
    /// q4: launches it for the m nodes (rotated q in `q`) and returns the partials and split count
    /// for q35_attn_tree_merge; None = use the engine's kernel.
    pub(super) fn fuse_tree_attn(&self, g: &Gpu, k: &Kern, q: Ptr, pos0: usize, par: A, m: usize, kv: [Ptr; 4]) -> Result<Option<(Ptr, Ptr, Ptr, usize)>> {
        let Some(f) = self.fuse.as_ref().filter(|f| f.on) else { return Ok(None) };
        let Some((pm, pl, po, nsp)) = f.tree.as_ref() else { return Ok(None) };
        let c = &self.cfg;
        if let Some(tnsp) = f.tc {
            // query rows padded to whole 16-row mma tiles; 16-position K/V tiles keep the shared memory
            // under 50 KB (two blocks per SM; LLMRS_FZ_TCBN=32 for the larger tiles)
            let qrows = (c.nh / c.nkv * m).div_ceil(16) * 16;
            let bn: usize = if std::env::var("LLMRS_FZ_TCBN").is_ok_and(|v| v == "32") { 32 } else { 16 };
            k.launch(
                g,
                if bn == 16 { "fz_attn_tc16" } else { "fz_attn_tc32" },
                (c.nkv as u32, tnsp as u32, 1),
                128,
                ((qrows + 2 * bn) * 264 * 2) as u32,
                &[
                    A::P(q), A::P(kv[0]), A::P(kv[1]), A::P(kv[2]), A::P(kv[3]), A::I(pos0 as i32), par,
                    A::I(m as i32), A::I(c.nh as i32), A::I(c.nkv as i32), A::I((c.nh / c.nkv) as i32),
                    A::F(std::f32::consts::LOG2_E / (c.hd as f32).sqrt()), A::I(qrows as i32),
                    A::P(pm.p()), A::P(pl.p()), A::P(po.p()),
                ],
            )?;
            return Ok(Some((pm.p(), pl.p(), po.p(), tnsp)));
        }
        k.launch(
            g,
            &format!("fz_attn_rows{m}"),
            (c.nh as u32, *nsp as u32, 1),
            128,
            0,
            &[
                A::P(q), A::P(kv[0]), A::P(kv[1]), A::P(kv[2]), A::P(kv[3]), A::P(Ptr::NULL),
                A::I(pos0 as i32), par, A::I(m as i32), A::I(c.nh as i32), A::I(c.nkv as i32),
                A::I(1), A::I((c.nh / c.nkv) as i32), A::I(0), A::I(1), A::F(1.0 / (c.hd as f32).sqrt()),
                A::P(pm.p()), A::P(pl.p()), A::P(po.p()),
            ],
        )?;
        Ok(Some((pm.p(), pl.p(), po.p(), *nsp)))
    }

    /// x += W (mixer output), then the FFN input norm's q8 into s.xq / xd / xs and sum(x^2) into ss_out.
    fn fuse_res(&self, g: &Gpu, k: &Kern, f: &Fuse, w: Mat, kk: usize, norm: Ptr, ss_out: Ptr) -> Result<()> {
        let s = &self.s;
        k.launch(
            g,
            "fz_gemv_res",
            ((w.n / 32) as u32, 1, 1),
            512,
            0,
            &[
                A::P(w.p), A::P(f.mq.p()), A::P(f.md.p()), A::P(f.ms.p()), A::I(kk as i32), A::P(s.x.p()),
                A::P(norm), A::P(s.xq.p()), A::P(s.xd.p()), A::P(s.xs.p()), A::P(ss_out),
            ],
        )
    }

    /// Switch the fused path on or off at run time (for checks); drops the captured graph.
    pub fn set_fuse(&mut self, on: bool) -> bool {
        self.graph = None;
        match self.fuse.as_mut() {
            Some(f) => {
                f.on = on;
                true
            }
            None => false,
        }
    }
}
