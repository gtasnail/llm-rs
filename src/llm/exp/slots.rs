//! `--exp slots`: keep several conversations' prompt caches at once (qwen4 only).
//!
//! The engine keeps one conversation in VRAM: its attention K/V for every position plus the
//! recurrent (DeltaNet) states at its end, and host-RAM snapshots of those states at a few earlier
//! positions (`prefix_ckpts`). A request that continues another conversation used to read its
//! whole prompt again. Agent tools such as Strix run several agents with ~66K-token prompts in
//! turn, so every switch cost ~20-35 s of prompt reading.
//!
//! Here, before a prompt is read, the conversation in VRAM is parked in host RAM when it would be
//! thrown away (its K/V for positions 0..n, ~20 KB per token, the recurrent states at its end and
//! its recent snapshots), and the parked conversation that `prompt` continues furthest is copied
//! back, when that saves more than the one in VRAM. Only the new tokens are then read.
//!
//! Switches: LLMRS_SLOTS (parked conversations, default 4), LLMRS_SLOTS_GB (host RAM for them,
//! default 8), LLMRS_SLOTS_MIN (park only conversations of at least this many tokens, default
//! 1024). Child module of `llm` (declared in mod.rs with `#[path]`) so it can reach `Llm`'s cache.

use super::Llm;
use crate::err::Result;
use crate::gpu::Gpu;
use std::time::Instant;

/// recurrent snapshot: (token prefix, serialized states at its end)
type Ckpt = (Vec<u32>, Vec<u8>);

/// A parked conversation.
struct Slot {
    /// tokens whose K/V are in `kv`
    toks: Vec<u32>,
    /// K/V of positions 0..toks.len() (Backend::kv_save layout)
    kv: Vec<u8>,
    /// recurrent states at the end of `toks`
    state: Vec<u8>,
    /// snapshots at earlier positions (prefixes of `toks`)
    ckpts: Vec<Ckpt>,
    used: u64,
}

impl Slot {
    fn bytes(&self) -> usize { self.kv.len() + self.state.len() + self.ckpts.iter().map(|c| c.0.len() * 4 + c.1.len()).sum::<usize>() }
}

pub struct Slots {
    list: Vec<Slot>,
    max: usize,
    max_bytes: usize,
    min_tokens: usize,
    tick: u64,
}

impl Slots {
    /// Some when `--exp slots` is on.
    pub fn new() -> Option<Slots> {
        if !super::exp::on("slots") {
            return None;
        }
        let env = |k: &str, d: f64| std::env::var(k).ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(d);
        Some(Slots {
            list: vec![],
            max: env("LLMRS_SLOTS", 4.0).max(0.0) as usize,
            max_bytes: (env("LLMRS_SLOTS_GB", 8.0).max(0.0) * 1e9) as usize,
            min_tokens: env("LLMRS_SLOTS_MIN", 1024.0).max(1.0) as usize,
            tick: 0,
        })
    }

    pub fn clear(&mut self) { self.list.clear(); }

    fn bytes(&self) -> usize { self.list.iter().map(Slot::bytes).sum() }

    /// Add a parked conversation, replacing older copies of it, then evict the least recently
    /// used ones over the count or byte limit.
    fn push(&mut self, s: Slot) {
        // an older, shorter copy of the same conversation is now useless
        self.list.retain(|o| !s.toks.starts_with(&o.toks));
        self.list.push(s);
        while !self.list.is_empty() && (self.list.len() > self.max || self.bytes() > self.max_bytes) {
            let i = (0..self.list.len()).min_by_key(|&i| self.list[i].used).unwrap();
            self.list.remove(i);
        }
    }
}

fn lcp(a: &[u32], b: &[u32]) -> usize { a.iter().zip(b).take_while(|(x, y)| x == y).count() }

/// The longest snapshot in `lists` that `prompt` continues, no longer than `common`.
fn best_ckpt<'a>(lists: &[&'a [Ckpt]], prompt: &[u32], common: usize) -> Option<&'a Ckpt> {
    lists
        .iter()
        .flat_map(|l| l.iter())
        .filter(|(t, _)| !t.is_empty() && t.len() <= common && t.len() < prompt.len() && prompt.starts_with(t))
        .max_by_key(|(t, _)| t.len())
}

/// Before `prompt` is read: park the conversation in VRAM if it would be lost, and bring back a
/// parked one when it saves more reading than what is in VRAM.
pub(super) fn switch(llm: &mut Llm, g: &Gpu, prompt: &[u32]) -> Result<()> {
    let Some(mut sl) = llm.slots.take() else { return Ok(()) };
    let r = run(llm, g, prompt, &mut sl);
    llm.slots = Some(sl);
    r
}

fn run(llm: &mut Llm, g: &Gpu, prompt: &[u32], sl: &mut Slots) -> Result<()> {
    if llm.model.kv_token_bytes().is_none() || prompt.len() < 2 || sl.max == 0 {
        return Ok(());
    }
    let cap = prompt.len() - 1; // the last prompt token is always read again (for its logits)
    sl.tick += 1;

    // what the conversation in VRAM saves (same rule as Llm::prefill)
    let live_common = lcp(&llm.cache, prompt).min(cap);
    let live = if live_common == llm.cache.len() {
        live_common
    } else {
        best_ckpt(&[&llm.prefix_ckpts], prompt, live_common).map_or(0, |c| c.0.len())
    };

    // what each parked one would save
    let mut best: Option<(usize, usize)> = None;
    for (i, s) in sl.list.iter().enumerate() {
        let c = lcp(&s.toks, prompt).min(cap);
        let u = if c == s.toks.len() { c } else { best_ckpt(&[&s.ckpts, &llm.prefix_ckpts], prompt, c).map_or(0, |c| c.0.len()) };
        if u > best.map_or(0, |b| b.1) {
            best = Some((i, u));
        }
    }
    // take the one to bring back out of the list first: parking may evict or replace others
    let restore = best.filter(|&(_, u)| u > live + sl.min_tokens / 4).map(|(i, u)| (sl.list.remove(i), u));

    // park the conversation in VRAM when it is about to be lost
    let kept = if restore.is_some() { 0 } else { live };
    if llm.cache.len() >= sl.min_tokens && llm.cache.len() - kept >= sl.min_tokens && !sl.list.iter().chain(restore.as_ref().map(|r| &r.0)).any(|s| s.toks.starts_with(&llm.cache)) {
        let t0 = Instant::now();
        let n = llm.cache.len();
        let kv = llm.model.kv_save(g, n)?;
        let state = llm.model.snapshot_recurrent_host(g)?;
        // the two latest snapshots inside it: where its next request will most likely continue
        let mut ck: Vec<Ckpt> = llm.prefix_ckpts.iter().filter(|(t, _)| llm.cache.starts_with(t)).cloned().collect();
        ck.sort_by_key(|c| std::cmp::Reverse(c.0.len()));
        ck.truncate(2);
        let s = Slot { toks: llm.cache.clone(), kv, state, ckpts: ck, used: sl.tick };
        let mb = s.bytes() as f64 / 1e6;
        sl.push(s);
        if std::env::var_os("LLMRS_VERBOSE").is_some() {
            crate::ui::clear_line();
            eprintln!("[exp slots] parked {n} tokens ({mb:.0} MB) in {} ms; {} parked, {:.1} GB", t0.elapsed().as_millis(), sl.list.len(), sl.bytes() as f64 / 1e9);
        }
    }

    let Some((s, u)) = restore else { return Ok(()) };
    let t0 = Instant::now();
    let total = s.toks.len();
    if u == total {
        llm.model.kv_load(g, &s.kv, total, total)?;
        llm.model.restore_recurrent_host(g, &s.state, &s.toks)?;
        llm.cache = s.toks.clone();
    } else {
        let Some((t, b)) = best_ckpt(&[&s.ckpts, &llm.prefix_ckpts], prompt, u).filter(|c| c.0.len() == u).cloned() else {
            sl.push(s); // nothing usable after all
            return Ok(());
        };
        llm.model.kv_load(g, &s.kv, total, u)?;
        llm.model.restore_recurrent_host(g, &b, &t)?;
        llm.cache = t;
    }
    // its snapshots join the live ones (oldest dropped past the usual limit)
    for c in s.ckpts {
        if !llm.prefix_ckpts.iter().any(|o| o.0 == c.0) {
            llm.prefix_ckpts.push(c);
        }
    }
    while llm.prefix_ckpt_cap > 0 && llm.prefix_ckpts.len() > llm.prefix_ckpt_cap {
        llm.prefix_ckpts.remove(0);
    }
    if std::env::var_os("LLMRS_VERBOSE").is_some() {
        crate::ui::clear_line();
        eprintln!("[exp slots] restored {u} of {total} tokens in {} ms (prompt {})", t0.elapsed().as_millis(), prompt.len());
    }
    Ok(())
}
