//! Experiment `q4hot`: keep the experts the text actually uses in VRAM. Without it qwen4 puts
//! experts 0..n-1 of every layer in VRAM and the rest in mapped host memory, read over PCIe
//! for every token routed to them. With it the routings are counted on the device
//! (`q4h_count`, exp/q4h.cu); at the first decode token after a prompt and then every
//! LLMRS_Q4H_EVERY decode tokens (default 256) each layer swaps its most used host experts with its least used VRAM experts (copies
//! VRAM <-> host through a temporary, then rewrites the pointer tables the kernels read).
//! Prints the share of routings served from VRAM with LLMRS_Q4H_STATS=1.
//! Child module of `qwen4` (declared there with `#[path]`). Removing it = this file, `q4h.cu`,
//! its `concat!` entry in `kern.rs`, and the lines in `qwen4.rs` that mention `q4h` / `hot`.
use super::*;

pub(super) struct Hot {
    /// routings per (layer, expert) since the last rebalance (device, u32)
    pub(super) counts: Buf,
    /// decayed usage per (layer, expert)
    score: Vec<f32>,
    /// pointer tables (gate, up, down) per layer, as on the device
    tabs: Vec<[Vec<u64>; 3]>,
    /// bytes per expert matrix per layer
    sizes: Vec<[usize; 3]>,
    tmp: Buf,
    /// swap with one q4h_swap launch (default) or with 3 copies per part (LLMRS_Q4H_SWAP=copy)
    swap_kernel: bool,
    host: (u64, u64, usize),
    every: usize,
    since: usize,
    pending: bool,
    stats: bool,
    // routings served from VRAM / all, since the last report
    hits: u64,
    all: u64,
}

impl Hot {
    fn in_host(&self, p: u64) -> bool { p >= self.host.1 && p < self.host.1 + self.host.2 as u64 }
}

impl Qwen4 {
    /// Called at the end of load (the tables are on the device by then).
    pub(super) fn hot_init(&mut self, g: &Gpu) -> Result<()> {
        let verbose = std::env::var_os("LLMRS_VERBOSE").is_some();
        let Some(h) = &self._host else {
            if verbose {
                eprintln!("[exp q4hot] every expert is in VRAM: nothing to do");
            }
            return Ok(());
        };
        let c = &self.cfg;
        let mut tabs = vec![];
        let mut sizes = vec![];
        for l in &self.layers {
            let t = [g.download::<u64>(l.pg.p(), c.n_exp)?, g.download::<u64>(l.pu.p(), c.n_exp)?, g.download::<u64>(l.pd.p(), c.n_exp)?];
            tabs.push(t);
            sizes.push([row_bytes(l.tg, c.d) * c.ff_exp, row_bytes(l.tu, c.d) * c.ff_exp, row_bytes(l.td, c.ff_exp) * c.d]);
        }
        let mx = sizes.iter().flat_map(|s| s.iter()).copied().max().unwrap_or(0);
        let every = std::env::var("LLMRS_Q4H_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
        self.hot = Some(Hot {
            counts: g.zeros(c.n_layer * c.n_exp * 4)?,
            score: vec![0.0; c.n_layer * c.n_exp],
            tabs,
            sizes,
            tmp: g.alloc(mx)?,
            swap_kernel: !std::env::var("LLMRS_Q4H_SWAP").is_ok_and(|v| v == "copy"),
            host: (h.ptr as u64, h.dev, h.bytes),
            every,
            since: 0,
            pending: false,
            stats: std::env::var_os("LLMRS_Q4H_STATS").is_some(),
            hits: 0,
            all: 0,
        });
        if verbose {
            eprintln!("[exp q4hot] {} of {} experts per layer in VRAM, rebalanced every {every} tokens", self.layers[0].resident, c.n_exp);
        }
        Ok(())
    }

    /// The routing counter for layer il after its router wrote `n` ids at `ids`.
    pub(super) fn hot_count(&self, g: &Gpu, k: &Kern, il: usize, ids: Ptr, n: usize) -> Result<()> {
        if let Some(h) = &self.hot {
            let p = Ptr(h.counts.p().0 + (il * self.cfg.n_exp * 4) as u64);
            k.launch(g, "q4h_count", (grid(n, 256), 1, 1), 256, 0, &[A::P(ids), A::I(n as i32), A::P(p)])?;
        }
        Ok(())
    }

    /// After `n` tokens went through: rebalance when enough have been counted.
    pub(super) fn hot_after(&mut self, g: &Gpu, k: &Kern, n: usize) -> Result<()> {
        let Some(h) = self.hot.as_mut() else {
            return Ok(());
        };
        h.since += n;
        // prompt passes (every expert is read once per pass anyway) only count; the first
        // decode token after a prompt rebalances, then every `every` tokens
        if n >= 32 {
            h.pending = true;
            return Ok(());
        }
        if !h.pending && h.since < h.every {
            return Ok(());
        }
        let win_toks = h.since;
        h.since = 0;
        h.pending = false;
        let c = &self.cfg;
        let (ne, nl) = (c.n_exp, c.n_layer);
        let counts = g.download::<u32>(h.counts.p(), nl * ne)?;
        g.memset(h.counts.p(), nl * ne * 4)?;
        let t0 = std::time::Instant::now();
        let mut moved = 0usize;
        // all swaps of this rebalance, as (VRAM pointer, host pointer, bytes) for q4h_swap;
        // LLMRS_Q4H_SWAP=copy moves them with separate copies instead
        let mut items: Vec<u64> = vec![];
        let mut changed_layers = vec![];
        for il in 0..nl {
            let res = self.layers[il].resident;
            let cnt = &counts[il * ne..(il + 1) * ne];
            for e in 0..ne {
                let hit = !h.in_host(h.tabs[il][0][e]);
                h.all += cnt[e] as u64;
                if hit {
                    h.hits += cnt[e] as u64;
                }
            }
            let sc = &mut h.score[il * ne..(il + 1) * ne];
            // normalize by window size so a 100K prompt does not drown out a 256-token decode window
            let tot: u32 = cnt.iter().sum();
            if tot > 0 {
                let w = (win_toks as f32 / 64.0).clamp(0.15, 1.0);
                let inv = ne as f32 / tot as f32;
                let decay = 1.0 - 0.5 * w;
                for e in 0..ne {
                    sc[e] = decay * sc[e] + w * (cnt[e] as f32 * inv);
                }
            }
            if res == 0 || res == ne {
                continue;
            }
            // most used host experts against least used VRAM experts
            let mut host_e: Vec<usize> = (0..ne).filter(|&e| h.tabs[il][0][e] >= h.host.1 && h.tabs[il][0][e] < h.host.1 + h.host.2 as u64).collect();
            let mut vram_e: Vec<usize> =
                (0..ne).filter(|&e| !(h.tabs[il][0][e] >= h.host.1 && h.tabs[il][0][e] < h.host.1 + h.host.2 as u64)).collect();
            host_e.sort_by(|&a, &b| sc[b].total_cmp(&sc[a]));
            vram_e.sort_by(|&a, &b| sc[a].total_cmp(&sc[b]));
            let mut changed = false;
            for (&ein, &eout) in host_e.iter().zip(vram_e.iter()) {
                // hysteresis: only clearly hotter experts move
                if sc[ein] <= sc[eout] * 1.25 + 0.15 {
                    break;
                }
                for j in 0..3 {
                    let (hp, vp, sz) = (h.tabs[il][j][ein], h.tabs[il][j][eout], h.sizes[il][j]);
                    if h.swap_kernel && sz % 64 == 0 {
                        items.extend_from_slice(&[vp, hp, sz as u64]);
                    } else {
                        let hptr = (h.host.0 + (hp - h.host.1)) as *mut u8;
                        g.copy(h.tmp.p(), Ptr(vp), sz)?;
                        g.htod_raw(Ptr(vp), hptr, sz)?;
                        g.dtoh_raw(hptr, h.tmp.p(), sz)?;
                    }
                    h.tabs[il][j][ein] = vp;
                    h.tabs[il][j][eout] = hp;
                }
                moved += 1;
                changed = true;
            }
            if changed {
                changed_layers.push(il);
            }
        }
        for part in items.chunks(3 * 60000) {
            let buf = g.alloc(part.len() * 8)?;
            g.upload_to(buf.p(), part)?;
            let n = part.len() / 3;
            k.launch(g, "q4h_swap", (16, n as u32, 1), 256, 0, &[A::P(buf.p()), A::I(n as i32)])?;
            g.sync()?;
        }
        for &il in &changed_layers {
            let l = &self.layers[il];
            g.htod_raw(l.pg.p(), h.tabs[il][0].as_ptr() as *const u8, ne * 8)?;
            g.htod_raw(l.pu.p(), h.tabs[il][1].as_ptr() as *const u8, ne * 8)?;
            g.htod_raw(l.pd.p(), h.tabs[il][2].as_ptr() as *const u8, ne * 8)?;
        }
        g.sync()?; // the host tables must outlive the copies
        if h.stats {
            eprintln!(
                "[exp q4hot] {:.1}% of routings from VRAM since the last report; moved {moved} experts in {:.0} ms",
                100.0 * h.hits as f64 / h.all.max(1) as f64,
                t0.elapsed().as_secs_f64() * 1e3
            );
            h.hits = 0;
            h.all = 0;
        }
        Ok(())
    }
}
