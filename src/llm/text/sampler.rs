//! CPU token sampling over the downloaded logits (vocab is small, ~32k-150k floats).
//! Order (llama.cpp style): logit bias -> repetition/presence/frequency penalties -> DRY ->
//! top-k -> typical-p -> top-p -> min-p -> temperature -> draw.
use crate::llm::SampleParams;
use std::collections::HashMap;

/// xoshiro256** seeded by splitmix64: deterministic per seed.
pub struct Rng([u64; 4]);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        let mut z = seed;
        let mut s = [0u64; 4];
        for v in &mut s {
            z = z.wrapping_add(0x9E3779B97F4A7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
            *v = x ^ (x >> 31);
        }
        Rng(s)
    }
    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.0;
        let r = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        r
    }
    pub fn f64(&mut self) -> f64 { (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64 }
}

pub struct Sampler {
    pub rng: Rng,
    /// token -> is DRY sequence breaker
    breaker: Vec<bool>,
    /// token -> has no letter or digit (left out of the repetition penalties)
    punct: Vec<bool>,
    /// token -> its group of tokens spelling the same word piece (case and a leading space
    /// aside: " tw" / "tw" / " Tw"), for the stutter guard; u32::MAX = none
    same: Vec<u32>,
    groups: Vec<Vec<u32>>,
    pub bias: HashMap<u32, f32>,
}

impl Sampler {
    /// `pieces(id)` gives each token's decoded bytes (used to find sequence breakers).
    pub fn new(p: &SampleParams, vocab: usize, pieces: &dyn Fn(u32) -> Vec<u8>) -> Sampler {
        let mut breaker = vec![false; vocab];
        if p.dry_multiplier > 0.0 && !p.dry_breakers.is_empty() {
            for (id, b) in breaker.iter_mut().enumerate() {
                let s = String::from_utf8_lossy(&pieces(id as u32)).into_owned();
                if s.is_empty() {
                    continue;
                }
                *b = p.dry_breakers.iter().any(|br| !br.is_empty() && s.contains(br.as_str()));
            }
        }
        let mut punct = vec![];
        if (p.rep_skip_punct && (p.rep_penalty != 1.0 || p.presence != 0.0 || p.frequency != 0.0)) || p.stutter > 0.0 {
            punct = (0..vocab as u32).map(|id| !String::from_utf8_lossy(&pieces(id)).chars().any(char::is_alphanumeric)).collect();
        }
        // stutter groups: word pieces equal up to case and a leading space
        let (mut same, mut groups): (Vec<u32>, Vec<Vec<u32>>) = (vec![], vec![]);
        if p.stutter > 0.0 {
            let mut by: HashMap<String, u32> = HashMap::new();
            same = vec![u32::MAX; vocab];
            for id in 0..vocab as u32 {
                let s = String::from_utf8_lossy(&pieces(id)).replace('\u{2581}', " ");
                let k = s.trim_start_matches(' ').to_lowercase();
                if !k.chars().any(char::is_alphanumeric) {
                    continue;
                }
                let g = *by.entry(k).or_insert_with(|| {
                    groups.push(vec![]);
                    (groups.len() - 1) as u32
                });
                groups[g as usize].push(id);
                same[id as usize] = g;
            }
        }
        let seed = if p.seed == u64::MAX {
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1)
        } else {
            p.seed
        };
        Sampler { rng: Rng::new(seed), breaker, punct, same, groups, bias: p.logit_bias.iter().copied().collect() }
    }

    /// Pick the next token. `ctx` = all tokens so far (prompt + generated).
    pub fn sample(&mut self, logits: &mut [f32], ctx: &[u32], p: &SampleParams) -> u32 {
        let v = logits.len();
        for (&t, &b) in &self.bias {
            if (t as usize) < v {
                logits[t as usize] += b;
            }
        }
        // ---- repetition / presence / frequency penalties over the last rep_window tokens
        if p.rep_penalty != 1.0 || p.presence != 0.0 || p.frequency != 0.0 {
            let w = if p.rep_window == 0 { ctx.len() } else { p.rep_window.min(ctx.len()) };
            let mut counts: HashMap<u32, u32> = HashMap::new();
            for &t in &ctx[ctx.len() - w..] {
                *counts.entry(t).or_default() += 1;
            }
            for (&t, &c) in &counts {
                if self.punct.get(t as usize).copied().unwrap_or(false) {
                    continue;
                }
                let l = &mut logits[t as usize];
                if p.rep_penalty != 1.0 {
                    *l = if *l > 0.0 { *l / p.rep_penalty } else { *l * p.rep_penalty };
                }
                *l -= c as f32 * p.frequency + p.presence;
            }
        }
        // ---- DRY (Don't Repeat Yourself), as in text-generation-webui / koboldcpp
        if p.dry_multiplier > 0.0 && ctx.len() >= 2 {
            self.dry(logits, ctx, p);
        }
        // ---- stutter: the token just written, again ("her eyes tw tw twinkle")
        if p.stutter > 0.0 {
            if let Some(&last) = ctx.last() {
                let word = !self.punct.get(last as usize).copied().unwrap_or(false) && !self.is_breaker(last);
                if word && (last as usize) < v {
                    match self.same.get(last as usize).copied().filter(|&g| g != u32::MAX) {
                        Some(g) => {
                            for &t in &self.groups[g as usize] {
                                if (t as usize) < v {
                                    logits[t as usize] -= p.stutter;
                                }
                            }
                        }
                        None => logits[last as usize] -= p.stutter,
                    }
                }
            }
        }
        // ---- greedy
        if p.temperature <= 0.0 {
            return argmax(logits) as u32;
        }
        // min-p keeps only tokens near the top one, and top-p keeps a prefix of the same sorted
        // order, so the kept set can be found without sorting the whole vocabulary
        let typical = p.typical_p > 0.0 && p.typical_p < 1.0;
        if p.min_p > 0.0 && !typical && (p.top_k == 0 || p.top_k >= v) {
            let m = logits.iter().copied().filter(|l| l.is_finite()).fold(f32::NEG_INFINITY, f32::max);
            if m.is_finite() {
                let thr = m + p.min_p.ln();
                let mut cand: Vec<(u32, f32)> =
                    logits.iter().enumerate().filter(|x| x.1.is_finite() && *x.1 >= thr).map(|(i, &l)| (i as u32, l)).collect();
                cand.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                if p.top_p > 0.0 && p.top_p < 1.0 {
                    let z: f64 = logits.iter().filter(|l| l.is_finite()).map(|&l| ((l - m) as f64).exp()).sum();
                    let mut cum = 0.0f64;
                    for i in 0..cand.len() {
                        cum += ((cand[i].1 - m) as f64).exp() / z;
                        if cum >= p.top_p as f64 {
                            cand.truncate(i + 1);
                            break;
                        }
                    }
                }
                return self.draw(&cand, p);
            }
        }
        // candidates sorted by logit
        let mut cand: Vec<(u32, f32)> = logits.iter().enumerate().filter(|x| x.1.is_finite()).map(|(i, &l)| (i as u32, l)).collect();
        if cand.is_empty() {
            return argmax(logits) as u32;
        }
        let k = if p.top_k == 0 { cand.len() } else { p.top_k.min(cand.len()) };
        if k < cand.len() {
            cand.select_nth_unstable_by(k - 1, |a, b| b.1.partial_cmp(&a.1).unwrap());
            cand.truncate(k);
        }
        cand.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let probs = |c: &[(u32, f32)]| -> Vec<f32> {
            let m = c[0].1;
            let e: Vec<f32> = c.iter().map(|x| (x.1 - m).exp()).collect();
            let s: f32 = e.iter().sum();
            e.into_iter().map(|x| x / s).collect()
        };
        // typical-p
        if p.typical_p > 0.0 && p.typical_p < 1.0 {
            let pr = probs(&cand);
            let ent: f32 = -pr.iter().filter(|&&x| x > 0.0).map(|&x| x * x.ln()).sum::<f32>();
            let mut idx: Vec<usize> = (0..cand.len()).collect();
            let dev = |i: usize| ((-pr[i].max(1e-30).ln()) - ent).abs();
            idx.sort_by(|&a, &b| dev(a).partial_cmp(&dev(b)).unwrap());
            let mut cum = 0.0;
            let mut keep = vec![];
            for i in idx {
                keep.push(cand[i]);
                cum += pr[i];
                if cum >= p.typical_p {
                    break;
                }
            }
            keep.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            cand = keep;
        }
        // top-p
        if p.top_p > 0.0 && p.top_p < 1.0 {
            let pr = probs(&cand);
            let mut cum = 0.0;
            let mut n = cand.len();
            for (i, &x) in pr.iter().enumerate() {
                cum += x;
                if cum >= p.top_p {
                    n = i + 1;
                    break;
                }
            }
            cand.truncate(n.max(1));
        }
        // min-p (relative to the top token)
        if p.min_p > 0.0 {
            let thr = cand[0].1 + p.min_p.ln();
            let n = cand.iter().take_while(|x| x.1 >= thr).count();
            cand.truncate(n.max(1));
        }
        self.draw(&cand, p)
    }

    /// Temperature (and smoothing) over `cand`, sorted by logit, then one random pick.
    fn draw(&mut self, cand: &[(u32, f32)], p: &SampleParams) -> u32 {
        let t = p.temperature.max(1e-4);
        let m = cand[0].1;
        let (f, kq, sq) = (p.smoothing, (3.0 - p.smoothing_curve) / 2.0, (p.smoothing_curve - 1.0) / 2.0);
        let w: Vec<f64> = cand
            .iter()
            .map(|x| {
                let d = (x.1 - m) / t;
                let d = if f > 0.0 { -(kq * f * d * d) + sq * f * d * d * d } else { d };
                (d as f64).exp()
            })
            .collect();
        let total: f64 = w.iter().sum();
        let mut r = self.rng.f64() * total;
        for (i, &x) in w.iter().enumerate() {
            r -= x;
            if r <= 0.0 {
                return cand[i].0;
            }
        }
        cand[cand.len() - 1].0
    }

    fn dry(&self, logits: &mut [f32], ctx: &[u32], p: &SampleParams) {
        let n = ctx.len();
        let range = if p.dry_range == 0 { n } else { p.dry_range.min(n) };
        let ctx = &ctx[n - range..];
        let n = ctx.len();
        let last = ctx[n - 1];
        if self.is_breaker(last) {
            return;
        }
        let mut best: HashMap<u32, usize> = HashMap::new();
        let max_match = 64usize.max(p.dry_allowed_len + 8);
        for idx in 0..n - 1 {
            if ctx[idx] != last {
                continue;
            }
            let next = ctx[idx + 1];
            if self.is_breaker(next) {
                continue;
            }
            // extend the match backwards: ctx[idx - k] == ctx[n-1-k]
            let mut len = 1;
            while len < max_match && len <= idx {
                let a = ctx[idx - len];
                let b = ctx[n - 1 - len];
                if a != b || self.is_breaker(a) {
                    break;
                }
                len += 1;
            }
            let e = best.entry(next).or_insert(0);
            *e = (*e).max(len);
        }
        for (t, len) in best {
            if len >= p.dry_allowed_len.max(1) {
                let pen = p.dry_multiplier * p.dry_base.powf((len - p.dry_allowed_len) as f32);
                logits[t as usize] -= pen;
            }
        }
    }

    fn is_breaker(&self, t: u32) -> bool { self.breaker.get(t as usize).copied().unwrap_or(false) }
}

pub fn argmax(v: &[f32]) -> usize {
    let mut b = 0;
    for i in 1..v.len() {
        if v[i] > v[b] {
            b = i;
        }
    }
    b
}

#[cfg(test)]
mod speed_tests {
    use super::*;
    /// cargo test --release --lib sampler_speed -- --ignored --nocapture
    #[test]
    #[ignore]
    fn sampler_speed() {
        let v = 248_320usize;
        let p = SampleParams::default();
        let mut s = Sampler::new(&p, v, &|i| format!("t{i}").into_bytes());
        let mut r = Rng::new(7);
        // logits shaped like a model's: most far below the top few
        let base: Vec<f32> = (0..v).map(|i| (r.f64() as f32) * 8.0 - 4.0 + if i % 9973 == 0 { 12.0 } else { 0.0 }).collect();
        let ctx: Vec<u32> = (0..6000).map(|_| (r.f64() * v as f64) as u32).collect();
        let n = 50;
        let t = std::time::Instant::now();
        let mut acc = 0u64;
        for _ in 0..n {
            let mut l = base.clone();
            acc += s.sample(&mut l, &ctx, &p) as u64;
        }
        eprintln!("sample(): {:.2} ms per token ({acc})", t.elapsed().as_secs_f64() * 1e3 / n as f64);
    }

    /// The min-p shortcut picks exactly what the full sort picks (the full path is forced with
    /// top_k = vocab - 1, which only drops the lowest token).
    #[test]
    fn min_p_shortcut_matches_full_sort() {
        let v = 5000usize;
        let mut r = Rng::new(3);
        for (top_p, min_p) in [(1.0f32, 0.05f32), (0.9, 0.05), (0.5, 0.01), (0.95, 0.2)] {
            let p = SampleParams { top_p, min_p, seed: 11, dry_multiplier: 0.0, stutter: 0.0, rep_penalty: 1.0, ..Default::default() };
            let full = SampleParams { top_k: v - 1, ..p.clone() };
            let mut a = Sampler::new(&p, v, &|i| format!("t{i}").into_bytes());
            let mut b = Sampler::new(&full, v, &|i| format!("t{i}").into_bytes());
            // the top-p cut can differ by one token when the running sum lands within float
            // rounding of top_p (the full path sums 5000 probabilities in f32, the shortcut in f64)
            let mut diff = 0;
            for _ in 0..300 {
                let l: Vec<f32> = (0..v).map(|_| (r.f64() as f32) * 10.0).collect();
                let ta = a.sample(&mut l.clone(), &[1, 2], &p);
                let tb = b.sample(&mut l.clone(), &[1, 2], &full);
                diff += (ta != tb) as usize;
            }
            assert!(diff <= if top_p < 1.0 { 3 } else { 0 }, "top_p {top_p} min_p {min_p}: {diff} of 300 differ");
            eprintln!("top_p {top_p} min_p {min_p}: {diff} of 300 differ");
        }
    }
}
