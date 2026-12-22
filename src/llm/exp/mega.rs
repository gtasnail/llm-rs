//! Experiment `mega`: the whole qwen35 decode step (all 64 layers) as one persistent kernel.
//! Kernel and design notes: `exp/mega.cu`. This file builds the op list the kernel walks.
//! It is a child module of `qwen35` (declared there with `#[path]`) so it can read the model's
//! buffers; removing the experiment = this file, `mega.cu`, its `concat!` in `kern.rs`, and the
//! lines in `qwen35.rs` that mention `mega`.
use super::*;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Op {
    i: [i32; 24],
    f: [f32; 4],
    p: [u64; 16],
}

const GEMV: i32 = 0;
const GDN: i32 = 1;
const DOWN: i32 = 2;
const ROPE: i32 = 3;
const ATTN: i32 = 4;
const MERGE: i32 = 5;
/// MG_NST * MG_STAGE + q8 input (6144 + 2 * 192 floats), as in mega.cu
const SMEM: u32 = 2 * 16 * 2720 + 6144 + 2 * 192 * 4;

pub(super) struct Mega {
    ops: Buf,
    nops: usize,
    /// ticket[nops], done[nops], per-layer SwiGLU sum of squares (f32) [n_layer]
    cnt: Buf,
    ncnt: usize,
    pub(super) on: bool,
}

fn gemv(k: usize, pro: i32, epi: i32, segs: &[Mat], outs: &[Ptr]) -> Op {
    let mut o = Op::default();
    o.i[0] = GEMV;
    o.i[3] = pro;
    o.i[4] = epi;
    o.i[5] = k as i32;
    for (s, m) in segs.iter().enumerate() {
        o.p[s] = m.p.0;
        o.i[6 + s] = m.n as i32;
        o.i[12 + s] = m.ty;
    }
    for (s, p) in outs.iter().enumerate() {
        o.p[3 + s] = p.0;
    }
    let rows: usize = segs.iter().map(|m| m.n).sum();
    // rows per tile: 16 when they fit a stage (K = 5120), else 8
    let big = std::env::var("LLMRS_MEGA_ROWS").map_or(true, |v| v != "8");
    let r = if big && k * 16 / 512 * 272 <= 16 * 2720 { 16 } else { 8 };
    o.i[16] = r as i32;
    o.i[1] = if epi == 3 { segs[0].n / (r / 2) } else { rows / r } as i32;
    o
}

impl Mega {
    fn prof(&self) -> Ptr {
        if std::env::var_os("LLMRS_MEGA_PROF").is_some() { Ptr(self.cnt.p().0 + 4 * (self.ncnt as u64 - 32)) } else { Ptr::NULL }
    }
}

impl Qwen35 {
    /// The op list for this model, or the reason the megakernel can't run it.
    fn mega_ops(&self) -> std::result::Result<(Vec<Op>, usize), String> {
        let c = &self.cfg;
        let s = &self.s;
        if self.host_layers > 0 {
            return Err(format!("{} layers are in host memory", self.host_layers));
        }
        if c.s != 128 || c.hd != 256 || c.d % 512 != 0 || c.d > 6144 || c.nv * c.s > 6144 || c.nh * c.hd > 6144 || c.ff % 8 != 0 || c.d % 16 != 0 {
            return Err("model shape not supported".into());
        }
        let lq4 = |m: &Mat, k: usize| m.ty == 5 && m.k == k;
        let conv_ch = 2 * c.nk * c.s + c.nv * c.s;
        let kvw = c.nkv * c.hd;
        let nl = self.layers.len();
        let mut ops: Vec<Op> = vec![];
        let ss = |l: usize| Ptr(0).f32(l); // patched to the counter buffer later
        let (mut ir, mut ia) = (0usize, 0usize);
        for (li, l) in self.layers.iter().enumerate() {
            if !lq4(&l.ffn_gate, c.d) || !lq4(&l.ffn_up, c.d) || l.ffn_down.ty != 6 {
                return Err(format!("layer {li}: FFN is not LQ4_64 / LQ4_64T"));
            }
            if l.recr {
                let ba = l.ba.ok_or("unfused beta/alpha")?;
                let (segs, outs, nproj) = match (l.qkvz, l.qkv, l.z_gate) {
                    (Some(qkvz), _, _) => (vec![qkvz, ba], vec![s.proj.p(), s.ba.p()], 1),
                    (None, Some(qkv), Some(z)) => (vec![qkv, z, ba], vec![s.proj.p(), s.proj.p().f32(qkv.n), s.ba.p()], 2),
                    _ => return Err("missing DeltaNet projections".into()),
                };
                // beta/alpha (96 rows) may be Q8_0: read directly, not staged
                if !lq4(&segs[0], c.d) || segs[1..].iter().any(|m| !(lq4(m, c.d) || (m.ty == 3 && m.k == c.d))) || segs.iter().map(|m| m.n).sum::<usize>() % 16 != 0 {
                    let d: Vec<_> = segs.iter().map(|m| (m.ty, m.n, m.k)).collect();
                    return Err(format!("layer {li}: DeltaNet projections (type, rows, k) {d:?}"));
                }
                let mut a = gemv(c.d, 0, 2, &segs, &outs);
                a.p[6] = s.x.p().0;
                a.p[7] = l.attn_norm.0;
                a.f[0] = c.eps;
                a.p[9] = self.conv_state[ir].p().0;
                a.p[10] = l.conv_w.0;
                a.p[11] = s.conv.p().0;
                a.i[9] = nproj;
                a.i[10] = conv_ch as i32;
                ops.push(a);

                let mut b = Op::default();
                b.i[0] = GDN;
                b.i[1] = (c.nv * 4) as i32;
                b.p[0] = s.conv.p().0;
                b.p[1] = s.ba.p().0;
                b.p[2] = l.dt.0;
                b.p[3] = l.a.0;
                b.p[4] = self.ssm_state[ir].p().0;
                b.p[5] = s.gdn.p().0;
                b.i[9] = c.nk as i32;
                b.i[10] = c.nv as i32;
                b.i[11] = c.s as i32;
                b.f[0] = c.eps;
                ops.push(b);

                let so = l.ssm_out.ok_or("missing ssm_out")?;
                if !lq4(&so, c.nv * c.s) {
                    return Err(format!("layer {li}: ssm_out not LQ4_64"));
                }
                let mut o = gemv(c.nv * c.s, 1, 1, &[so], &[s.x.p()]);
                o.p[6] = s.gdn.p().0;
                o.p[7] = s.proj.p().f32(conv_ch).0;
                o.p[8] = l.ssm_norm.0;
                o.i[11] = c.s as i32;
                o.f[0] = c.eps;
                ops.push(o);
                ir += 1;
            } else {
                let (wq, wk, wv, wo) = (l.wq.ok_or("wq")?, l.wk.ok_or("wk")?, l.wv.ok_or("wv")?, l.wo.ok_or("wo")?);
                if ![wq, wk, wv].iter().all(|m| lq4(m, c.d)) || !lq4(&wo, c.nh * c.hd) || (wq.n + wk.n + wv.n) % 16 != 0 {
                    return Err(format!("layer {li}: attention projections not LQ4_64"));
                }
                let mut a = gemv(c.d, 0, 0, &[wq, wk, wv], &[s.proj.p(), s.kv.p(), s.kv.p().f32(kvw)]);
                a.p[6] = s.x.p().0;
                a.p[7] = l.attn_norm.0;
                a.f[0] = c.eps;
                ops.push(a);

                let (kc, vc, kq, ks, vq, vs) = if self.kv_mode > 0 {
                    (Ptr::NULL, Ptr::NULL, self.kc[ia].p(), self.ks[ia].p(), self.vc[ia].p(), self.vs[ia].p())
                } else {
                    (self.kc[ia].p(), self.vc[ia].p(), Ptr::NULL, Ptr::NULL, Ptr::NULL, Ptr::NULL)
                };
                let mut r = Op::default();
                r.i[0] = ROPE;
                r.i[1] = (c.nh + c.nkv) as i32;
                r.p[..13].copy_from_slice(&[
                    s.proj.p().0, s.kv.p().0, s.kv.p().f32(kvw).0, l.qn.0, l.kn.0, s.d_pos.p().0, s.qrot.p().0,
                    kc.0, vc.0, kq.0, ks.0, vq.0, vs.0,
                ]);
                r.i[9..14].copy_from_slice(&[c.nh as i32, c.nkv as i32, c.hd as i32, c.n_rot as i32, self.kv_mode]);
                r.f[0] = c.eps;
                r.f[1] = c.rope_base;
                ops.push(r);

                let mut t = Op::default();
                t.i[0] = ATTN;
                t.i[1] = (c.nh * ATTN_SPLITS) as i32;
                t.p[..11].copy_from_slice(&[
                    s.qrot.p().0, kc.0, vc.0, kq.0, ks.0, vq.0, vs.0, s.d_pos.p().0,
                    s.part_m.p().0, s.part_l.p().0, s.part_o.p().0,
                ]);
                t.i[9..14].copy_from_slice(&[c.nkv as i32, c.hd as i32, (c.nh / c.nkv) as i32, self.kv_mode, ATTN_SPLITS as i32]);
                t.f[1] = 1.0 / (c.hd as f32).sqrt();
                ops.push(t);

                let mut m = Op::default();
                m.i[0] = MERGE;
                m.i[1] = c.nh as i32;
                m.p[..6].copy_from_slice(&[s.part_m.p().0, s.part_l.p().0, s.part_o.p().0, s.proj.p().0, s.xq.p().0, s.xd.p().0]);
                m.i[9] = ATTN_SPLITS as i32;
                m.i[10] = c.hd as i32;
                ops.push(m);

                let mut o = gemv(c.nh * c.hd, 2, 1, &[wo], &[s.x.p()]);
                o.p[6] = s.xq.p().0;
                o.p[7] = s.xd.p().0;
                ops.push(o);
                ia += 1;
            }
            let mut gu = gemv(c.d, 0, 3, &[l.ffn_gate, l.ffn_up], &[s.h_buf.p()]);
            gu.p[6] = s.x.p().0;
            gu.p[7] = l.post_norm.0;
            gu.f[0] = c.eps;
            gu.p[9] = ss(li).0;
            ops.push(gu);

            let mut d = Op::default();
            d.i[0] = DOWN;
            d.i[1] = ((c.d / 512) * c.ff.div_ceil(512)) as i32;
            d.p[0] = l.ffn_down.p.0;
            d.p[1] = s.h_buf.p().0;
            d.p[2] = ss(li).0;
            d.p[3] = s.x.p().0;
            d.i[9] = c.ff as i32;
            d.i[10] = c.d as i32;
            d.f[1] = self.thresh_mul;
            ops.push(d);
        }
        let mut cum = 0i64;
        for (n, o) in ops.iter_mut().enumerate() {
            o.i[2] = n as i32 - 1;
            o.i[15] = (cum % 1_000_000_007) as i32;
            cum += o.i[1] as i64;
        }
        Ok((ops, nl))
    }

    /// Build the megakernel's op list if the `mega` experiment is on and the model fits it.
    pub(super) fn mega_build(&self, g: &Gpu) -> Result<Option<Mega>> {
        if !crate::llm::exp::on("mega") {
            return Ok(None);
        }
        let (mut ops, nl) = match self.mega_ops() {
            Ok(v) => v,
            Err(why) => {
                eprintln!("[exp mega] not used: {why}");
                return Ok(None);
            }
        };
        let nops = ops.len();
        let ncnt = 2 * nops + nl + 32; // + 16 u64 profile counters at the end
        let cnt = g.zeros(ncnt * 4)?;
        let ss0 = cnt.p().0 + 8 * nops as u64;
        for o in &mut ops {
            if o.i[0] == GEMV && o.i[4] == 3 {
                o.p[9] += ss0;
            }
            if o.i[0] == DOWN {
                o.p[2] += ss0;
            }
        }
        let bytes = unsafe { std::slice::from_raw_parts(ops.as_ptr() as *const u8, nops * std::mem::size_of::<Op>()) };
        let buf = g.upload(bytes)?;
        eprintln!("[exp mega] {nops} ops on {} SMs", g.sms);
        Ok(Some(Mega { ops: buf, nops, cnt, ncnt, on: true }))
    }

    /// Run every layer of the decode step (everything before the final norm + LM head).
    pub(super) fn mega_run(&self, g: &Gpu, k: &Kern, m: &Mega) -> Result<()> {
        k.launch(g, "mega_reset", (grid(m.ncnt, 256), 1, 1), 256, 0, &[A::P(m.cnt.p()), A::I(m.ncnt as i32)])?;
        k.launch(
            g,
            "mega_decode",
            (std::env::var("LLMRS_MEGA_GRID").ok().and_then(|v| v.parse().ok()).unwrap_or(g.sms as u32), 1, 1),
            288, // 8 compute warps + 1 producer warp
            SMEM,
            &[A::P(m.ops.p()), A::I(m.nops as i32), A::P(m.cnt.p()), A::P(m.cnt.p().f32(m.nops)), A::P(m.prof()), A::I(std::env::var("LLMRS_MEGA_DEPTH").ok().and_then(|v| v.parse().ok()).unwrap_or(4).clamp(0, 64))],
        )
    }

    /// LLMRS_MEGA_PROF=1: print where the last decode step's time went inside the megakernel.
    pub fn mega_prof_print(&self, g: &Gpu, k: &Kern) -> Result<()> {
        eprintln!("[mega] registers {} local bytes {} static smem {}", k.attr("mega_decode", 4), k.attr("mega_decode", 3), k.attr("mega_decode", 1));
        let Some(m) = self.mega.as_ref() else { return Ok(()) };
        if m.prof().0 == 0 {
            return Ok(());
        }
        g.sync()?;
        let v = g.download::<u64>(m.prof(), 14)?;
        eprintln!("[mega] block 0: {} cycles in {:.2} ms = {:.2} GHz", v[12], v[13] as f64 / 1e6, v[12] as f64 / v[13].max(1) as f64);
        let tot: u64 = v[..9].iter().sum();
        let names = ["-", "wait for inputs", "prologue", "wait for tile", "gemv", "gdn", "down", "rope/attn", "publish"];
        let mut line = String::new();
        for (n, c) in names.iter().zip(&v) {
            line += &format!("{n} {:.0}%  ", 100.0 * *c as f64 / tot.max(1) as f64);
        }
        eprintln!("[mega prof] {line}| tiles gemv {} gdn {} other {} | {:.1} us/tile", v[9], v[10], v[11], tot as f64 / 2.6e3 / (v[9] + v[10] + v[11]).max(1) as f64);
        Ok(())
    }

    /// Switch the megakernel on or off at run time (for checks); drops the captured graph.
    pub fn set_mega(&mut self, on: bool) -> bool {
        self.graph = None;
        match self.mega.as_mut() {
            Some(m) => {
                m.on = on;
                true
            }
            None => false,
        }
    }
}
