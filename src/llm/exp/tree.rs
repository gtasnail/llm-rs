//! Experiment `tree`: a context-mixing drafter that guesses a small token tree ahead of the model on the CPU, at no GPU cost.
//!
//! * Prediction blends context tables of orders 1, 2, 3, 4 and 6 (PPM style: the longest context
//!   that has been seen speaks first, shorter ones fill what it leaves). The tables learn from the
//!   model's own top-8 distribution at every decoded position, not only from the token that won, so
//!   the second-best continuation is already known the next time a context comes back.
//! * Guesses are kept as a tree (several continuations of the same prefix), checked in one pass by
//!   `Qwen35::verify_tree`.
//! * Raw table probabilities are optimistic. Every guess the model checks updates a 12-bin
//!   calibration of "predicted probability -> how often it was right", and each tree is cut to the
//!   width whose calibrated expected yield per millisecond is best, using measured pass times. When
//!   nothing is worth it the tree is a single node and decoding runs exactly as without the drafter.
use crate::llm::qwen35::MAX_VERIFY;
use crate::llm::{qwen35, sampler, Emitter, GenStats, Llm, SampleParams, StopReason};
use crate::bail;
use crate::err::Result;
use crate::gpu::Gpu;
use std::time::Instant;
use std::collections::{BinaryHeap, HashMap};

const ORDERS: [usize; 5] = [1, 2, 3, 4, 6];
/// Escape weight of each order: how much a context seen once still leaves to shorter contexts.
const ESC: [f32; 5] = [0.3, 0.25, 0.15, 0.1, 0.05];
/// Continuations kept per context.
const KEEP: usize = 12;
/// Branches tried per node, and the smallest path probability still expanded.
const FANOUT: usize = 6;
const MIN_P: f32 = 0.02;
/// Candidate nodes considered before the best `MAX_VERIFY` are kept.
const CANDIDATES: usize = 24;
/// Copy runs: suffix match lengths tried (longest first) and the shortest one trusted.
const COPY_MAX: usize = 12;
const COPY_MIN: usize = 4;
const BINS: usize = 12;
/// Pass time of width w relative to one token (RTX 5080, 27B llmrq), corrected online.
const WIDTH_COST: [f32; MAX_VERIFY + 1] = [0.0, 1.0, 1.34, 1.39, 1.42, 1.46, 1.49, 1.52, 1.50];

/// Guesses rooted at the token that is about to be fed (node 0). `parents[n] < n`.
#[derive(Clone, Debug, Default)]
pub struct Tree {
    pub toks: Vec<u32>,
    pub parents: Vec<usize>,
    /// calibration bins each node's guess is scored in (one per source that proposed it)
    keys: Vec<Vec<Bin>>,
}

/// Where a guess came from, for calibration: the context tables (by raw probability) or a copy of
/// earlier text (by match length and depth in the copied run).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Bin {
    Mix(usize),
    Copy(usize, usize),
}

impl Tree {
    pub fn root(t: u32) -> Tree { Tree { toks: vec![t], parents: vec![0], keys: vec![vec![]] } }
    pub fn len(&self) -> usize { self.toks.len() }
    pub fn child(&self, node: usize, tok: u32) -> Option<usize> {
        (node + 1..self.len()).find(|&n| self.parents[n] == node && self.toks[n] == tok)
    }
}

pub struct Drafter {
    tables: Vec<HashMap<u64, Vec<(u32, f32)>>>,
    hit: [f32; BINS],
    tot: [f32; BINS],
    copy_hit: [[f32; MAX_VERIFY]; 3],
    copy_tot: [[f32; MAX_VERIFY]; 3],
    /// ms of one-token pass (EMA) and per-width cost relative to it
    base_ms: f32,
    ratio: [f32; MAX_VERIFY + 1],
    /// tokens the tables have seen, in order (to feed only what is new)
    seen: Vec<u32>,
}

impl Default for Drafter {
    fn default() -> Self { Drafter::new() }
}

fn key(ctx: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ ctx.len() as u64;
    for &t in ctx {
        h = (h ^ t as u64).wrapping_mul(0x100_0000_01b3);
        h ^= h >> 29;
    }
    h
}

fn bin(p: f32) -> usize { ((p * BINS as f32) as usize).min(BINS - 1) }

impl Drafter {
    pub fn new() -> Drafter {
        Drafter {
            tables: ORDERS.iter().map(|_| HashMap::new()).collect(),
            hit: [1.0; BINS],
            tot: [2.0; BINS],
            copy_hit: [[1.2; MAX_VERIFY]; 3],
            copy_tot: [[2.0; MAX_VERIFY]; 3],
            base_ms: 0.0,
            ratio: WIDTH_COST,
            seen: vec![],
        }
    }

    /// Learn `tok` after `ctx`; `dist` = the model's top probabilities at that position, if known.
    pub fn observe(&mut self, ctx: &[u32], tok: u32, dist: Option<&[(u32, f32)]>) {
        for (oi, &o) in ORDERS.iter().enumerate() {
            if ctx.len() < o {
                break;
            }
            let d = self.tables[oi].entry(key(&ctx[ctx.len() - o..])).or_default();
            let fade = if dist.is_some() { 0.6 } else { 0.8 };
            for e in d.iter_mut() {
                e.1 *= fade;
            }
            let mut add = |t: u32, w: f32| match d.iter_mut().find(|e| e.0 == t) {
                Some(e) => e.1 += w,
                None => d.push((t, w)),
            };
            match dist {
                Some(ds) => {
                    for &(t, p) in ds {
                        add(t, 0.6 * p);
                    }
                    add(tok, 0.4);
                }
                None => add(tok, 1.0),
            }
            if d.len() > KEEP {
                d.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                d.truncate(KEEP);
            }
        }
        self.seen.push(tok);
    }

    /// Bring the tables up to `prompt` (all of it, or the part after what they already saw).
    /// A prompt that shares little with the last conversation starts the tables over.
    pub fn sync(&mut self, prompt: &[u32]) {
        let common = self.seen.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        if common * 4 < prompt.len() && !self.seen.is_empty() {
            *self = Drafter { base_ms: self.base_ms, ratio: self.ratio, ..Drafter::new() };
        }
        let common = common.min(self.seen.len());
        self.seen.truncate(common);
        for i in common..prompt.len() {
            let ctx = &prompt[i.saturating_sub(8)..i];
            self.observe(ctx, prompt[i], None);
        }
    }

    fn predict(&self, ctx: &[u32]) -> Vec<(u32, f32)> {
        let mut res: Vec<(u32, f32)> = Vec::with_capacity(16);
        let mut left = 1.0f32;
        for (oi, &o) in ORDERS.iter().enumerate().rev() {
            if ctx.len() < o {
                continue;
            }
            let Some(d) = self.tables[oi].get(&key(&ctx[ctx.len() - o..])) else { continue };
            let tot: f32 = d.iter().map(|e| e.1).sum();
            if tot <= 0.0 {
                continue;
            }
            let conf = tot / (tot + ESC[oi]);
            for &(t, w) in d {
                let p = left * conf * w / tot;
                match res.iter_mut().find(|e| e.0 == t) {
                    Some(e) => e.1 += p,
                    None => res.push((t, p)),
                }
            }
            left *= 1.0 - conf;
            if left < 0.03 {
                break;
            }
        }
        res.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        res.truncate(FANOUT);
        res
    }

    fn rate(&self, b: Bin) -> f32 {
        match b {
            Bin::Mix(i) => self.hit[i] / self.tot[i],
            Bin::Copy(l, d) => self.copy_hit[l][d] / self.copy_tot[l][d],
        }
    }

    /// Cost of a pass of `w` tokens in ms (relative units until a pass has been timed).
    fn cost(&self, w: usize) -> f32 { self.ratio[w] * if self.base_ms > 0.0 { self.base_ms } else { 1.0 } }

    /// The most recent earlier occurrence of the longest suffix of `all` (COPY_MAX..=COPY_MIN tokens)
    /// and what followed it: (continuation, match length bucket).
    fn copy_run(all: &[u32], k: usize) -> Option<(Vec<u32>, usize)> {
        let len = all.len();
        for n in (COPY_MIN..=COPY_MAX.min(len.saturating_sub(1))).rev() {
            let tail = &all[len - n..];
            for i in (0..len - n).rev() {
                if &all[i..i + n] == tail {
                    let run = all[i + n..(i + n + k).min(len)].to_vec();
                    if !run.is_empty() {
                        return Some((run, if n >= 9 { 2 } else if n >= 6 { 1 } else { 0 }));
                    }
                }
            }
        }
        None
    }

    /// The tree to check next, rooted at `all.last()`, at most `max_nodes` nodes (1 = no guesses).
    pub fn build(&self, all: &[u32], max_nodes: usize) -> Tree {
        let root = *all.last().expect("non-empty context");
        let max_nodes = max_nodes.clamp(1, MAX_VERIFY);
        if max_nodes == 1 {
            return Tree::root(root);
        }
        // candidates: a copy of earlier text as one branch, then context-mixing guesses best-first by
        // calibrated probability of being reached; a guess both sources make is one node
        let mut full = Tree::root(root);
        let mut reach = vec![1.0f32];
        let mut miss = vec![1.0f32]; // per node: probability that no source is right (for merging)
        if let Some((run, lb)) = Self::copy_run(all, MAX_VERIFY - 1) {
            for (d, &t) in run.iter().enumerate() {
                let b = Bin::Copy(lb, d);
                let q = self.rate(b);
                let parent = full.len() - 1;
                full.toks.push(t);
                full.parents.push(parent);
                full.keys.push(vec![b]);
                reach.push(reach[parent] * q);
                miss.push(1.0 - q);
            }
        }
        #[derive(PartialEq)]
        struct C(f32, usize, u32, Bin, f32);
        impl Eq for C {}
        impl PartialOrd for C {
            fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> { Some(self.cmp(o)) }
        }
        impl Ord for C {
            fn cmp(&self, o: &Self) -> std::cmp::Ordering { self.0.total_cmp(&o.0) }
        }
        let ctx_of = |full: &Tree, mut n: usize| -> Vec<u32> {
            let mut path = vec![];
            while n != 0 {
                path.push(full.toks[n]);
                n = full.parents[n];
            }
            path.reverse();
            let mut c: Vec<u32> = all[all.len().saturating_sub(8)..].to_vec();
            c.extend(path);
            let cut = c.len().saturating_sub(8);
            c.split_off(cut)
        };
        let mut heap = BinaryHeap::new();
        let mut expanded = vec![false; full.len()];
        let expand = |heap: &mut BinaryHeap<C>, me: &Self, full: &Tree, reach: &[f32], n: usize| {
            for (t, q) in me.predict(&ctx_of(full, n)) {
                let b = Bin::Mix(bin(q));
                let r = me.rate(b);
                heap.push(C(reach[n] * r, n, t, b, r));
            }
        };
        expand(&mut heap, self, &full, &reach, 0);
        expanded[0] = true;
        while let Some(C(p, parent, t, b, r)) = heap.pop() {
            if full.len() >= CANDIDATES || p < MIN_P {
                break;
            }
            let n = match full.child(parent, t) {
                Some(n) => {
                    // the copy branch proposed it too: independent chances of being right
                    miss[n] *= 1.0 - r;
                    reach[n] = reach[parent] * (1.0 - miss[n]);
                    full.keys[n].push(b);
                    n
                }
                None => {
                    full.toks.push(t);
                    full.parents.push(parent);
                    full.keys.push(vec![b]);
                    reach.push(p);
                    miss.push(1.0 - r);
                    expanded.push(false);
                    full.len() - 1
                }
            };
            if !expanded[n] {
                expanded[n] = true;
                expand(&mut heap, self, &full, &reach, n);
            }
        }
        // copy nodes under a merged node may now be reached more often
        for n in 1..full.len() {
            reach[n] = reach[full.parents[n]] * (1.0 - miss[n]);
        }
        let mut order: Vec<usize> = (1..full.len()).collect();
        order.sort_by(|&a, &b| reach[b].total_cmp(&reach[a]).then(a.cmp(&b)));
        // keep the best prefix of `order` (closed under parents) by expected tokens per ms
        let mut best = 1.0 / self.cost(1);
        let mut kept = vec![0usize];
        let mut chosen = kept.clone();
        for &n in &order {
            if kept.len() >= max_nodes {
                break;
            }
            if !kept.contains(&full.parents[n]) {
                continue;
            }
            kept.push(n);
            let gain = (1.0 + kept[1..].iter().map(|&i| reach[i]).sum::<f32>()) / self.cost(kept.len());
            if gain > best {
                best = gain;
                chosen = kept.clone();
            }
        }
        chosen.sort_unstable();
        let mut out = Tree::root(root);
        for &n in &chosen[1..] {
            out.toks.push(full.toks[n]);
            out.parents.push(chosen.iter().position(|&x| x == full.parents[n]).unwrap());
            out.keys.push(full.keys[n].clone());
        }
        out
    }

    /// The model, at node `node` of `tree`, produced `tok`: score every guess made there.
    pub fn feedback(&mut self, tree: &Tree, node: usize, tok: u32) {
        for n in node + 1..tree.len() {
            if tree.parents[n] != node {
                continue;
            }
            let ok = (tree.toks[n] == tok) as u32 as f32;
            for &b in &tree.keys[n] {
                match b {
                    Bin::Mix(i) => {
                        self.tot[i] += 1.0;
                        self.hit[i] += ok;
                    }
                    Bin::Copy(l, d) => {
                        self.copy_tot[l][d] += 1.0;
                        self.copy_hit[l][d] += ok;
                    }
                }
            }
        }
    }

    /// A pass of `w` tokens took `ms` (launch to results on the host).
    pub fn record_time(&mut self, w: usize, ms: f32) {
        if w == 1 {
            self.base_ms = if self.base_ms > 0.0 { 0.9 * self.base_ms + 0.1 * ms } else { ms };
        } else if self.base_ms > 0.0 && w <= MAX_VERIFY {
            self.ratio[w] = 0.9 * self.ratio[w] + 0.1 * (ms / self.base_ms);
        }
    }
}

impl Llm {
    /// Generation with tree speculation (`drafter`): each pass checks the token just sampled plus a
    /// tree of CPU guesses, and the walk down the tree samples every token from the model's own
    /// logits at that node. A guess is used only when it equals what was sampled, so the output is
    /// token-for-token what plain decoding with the same sampler and seed gives.
    pub(crate) fn generate_tree(&mut self, g: &Gpu, prompt: &[u32], p: &SampleParams, on_text: &mut dyn FnMut(&str) -> bool) -> Result<(String, GenStats)> {
        if prompt.is_empty() {
            bail!("empty prompt");
        }
        let ctx = self.model.ctx();
        let mut st = GenStats {
            prompt_tokens: prompt.len(), reused_tokens: 0, new_tokens: 0, prefill_tps: 0.0, decode_tps: 0.0,
            stop_reason: StopReason::MaxTokens, prefill_ms: 0.0, decode_ms: 0.0, passes: 0, drafted: 0, accepted: 0,
        };
        if prompt.len() >= ctx {
            st.stop_reason = StopReason::ContextFull;
            return Ok((String::new(), st));
        }
        let (reused, secs) = self.prefill(g, prompt, prompt.len() + p.max_tokens.min(256))?;
        st.reused_tokens = reused;
        st.prefill_ms = secs * 1e3;
        st.prefill_tps = (prompt.len() - reused) as f32 / secs.max(1e-6);

        let vocab = self.info.vocab.min(self.model.n_out());
        let ldo = self.model.n_out();
        let greedy = p.temperature <= 0.0
            && p.rep_penalty == 1.0
            && p.presence == 0.0
            && p.frequency == 0.0
            && p.dry_multiplier == 0.0
            && p.stutter == 0.0
            && p.logit_bias.is_empty();
        let mut sampler = {
            let tok = &self.tok;
            sampler::Sampler::new(p, self.info.vocab, &|id| tok.piece(id).to_vec())
        };
        let mut dr = std::mem::take(&mut self.tree_drafter);
        dr.sync(prompt);
        let top = g.alloc(qwen35::MAX_VERIFY * 16 * 4)?;
        let mut all: Vec<u32> = prompt.to_vec();
        let mut out = Emitter::new(p);
        let t0 = Instant::now();
        // rows of the pass in flight: node i of `tree` -> row i; the first comes from the prefill
        let mut tree = Tree::root(*prompt.last().unwrap());
        let mut rows_dev = self.model.logits_ptr();
        let mut committed = true; // a one-token pass commits itself; a tree waits for its path
        let mut launched = Instant::now();
        let r: Result<()> = (|| {
            'generate: loop {
                let m = tree.len();
                self.kern.launch(g, "llm_top8", (m as u32, 1, 1), 1024, 0, &[
                    crate::gpu::A::P(rows_dev), crate::gpu::A::I(vocab as i32), crate::gpu::A::I(ldo as i32), crate::gpu::A::P(top.p()),
                ])?;
                let tops = g.download::<u32>(top.p(), m * 16)?;
                if st.passes > 0 {
                    dr.record_time(m, launched.elapsed().as_secs_f32() * 1e3);
                }
                let dist = |n: usize| -> Vec<(u32, f32)> {
                    (0..8).map(|j| (tops[n * 16 + j], f32::from_bits(tops[n * 16 + 8 + j]))).filter(|e| (e.0 as usize) < vocab).collect()
                };
                let mut node = 0usize;
                let mut path = vec![0usize];
                let next = loop {
                    if st.new_tokens >= p.max_tokens {
                        st.stop_reason = StopReason::MaxTokens;
                        break None;
                    }
                    let t = if let Some(r) = &self.replay {
                        match r.get(st.new_tokens) {
                            Some(&t) => t,
                            None => {
                                st.stop_reason = StopReason::MaxTokens;
                                break None;
                            }
                        }
                    } else if greedy {
                        tops[node * 16]
                    } else {
                        // only the rows on the walked path are needed: fetch each as it is reached
                        let mut row = g.download::<f32>(rows_dev.f32(node * ldo), vocab)?;
                        sampler.sample(&mut row, &all, p)
                    };
                    dr.feedback(&tree, node, t);
                    dr.observe(&all[all.len().saturating_sub(8)..], t, Some(&dist(node)));
                    if p.stop_at_eos && self.tok.eos.contains(&t) {
                        st.stop_reason = StopReason::Eos;
                        break None;
                    }
                    all.push(t);
                    st.new_tokens += 1;
                    if let Some(r) = out.push(self.tok.piece(t), p, on_text) {
                        st.stop_reason = r;
                        break None;
                    }
                    match tree.child(node, t) {
                        Some(c) => {
                            st.accepted += 1;
                            self.cache.push(t);
                            node = c;
                            path.push(c);
                        }
                        None => break Some(t),
                    }
                };
                if !committed {
                    self.model.commit_path(g, &self.kern, &path)?;
                }
                let Some(t) = next else { break 'generate };
                let pos = self.cache.len();
                if pos + 1 >= ctx {
                    st.stop_reason = StopReason::ContextFull;
                    break;
                }
                let room = (self.model.cap() - pos).min(p.max_tokens - st.new_tokens + 1);
                tree = dr.build(&all, room);
                launched = Instant::now();
                if tree.len() == 1 {
                    self.model.decode(g, &self.kern, t, pos)?;
                    rows_dev = self.model.logits_ptr();
                    committed = true;
                } else {
                    rows_dev = self.model.verify_tree(g, &self.kern, &tree.toks, &tree.parents, pos)?;
                    st.drafted += tree.len() - 1;
                    committed = false;
                }
                self.cache.push(t);
                st.passes += 1;
            }
            Ok(())
        })();
        self.tree_drafter = dr;
        if let Err(e) = r {
            self.cache.clear();
            return Err(e);
        }
        let text = out.finish(st.stop_reason != StopReason::Cancelled, on_text);
        let ds = t0.elapsed().as_secs_f32();
        st.decode_ms = ds * 1e3;
        st.decode_tps = st.new_tokens as f32 / ds.max(1e-6);
        Ok((text, st))
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learns_repeats_and_builds_valid_trees() {
        let mut d = Drafter::new();
        let text: Vec<u32> = [1, 2, 3, 4, 5, 6, 7, 8].iter().cycle().take(64).copied().collect();
        d.sync(&text);
        d.base_ms = 20.0;
        for _ in 0..50 {
            d.feedback(&Tree { toks: vec![0, 5], parents: vec![0, 0], keys: vec![vec![], vec![Bin::Mix(BINS - 1)]] }, 0, 5);
        }
        let t = d.build(&text, 8);
        assert!(t.len() > 1, "a repeating text should be worth guessing");
        assert_eq!(t.toks[0], 8);
        assert_eq!(t.child(0, 1), Some(1));
        for n in 1..t.len() {
            assert!(t.parents[n] < n);
        }
        assert_eq!(d.build(&text, 1).len(), 1);
    }
}
