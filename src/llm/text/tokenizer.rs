//! Pure-Rust tokenizers built directly from GGUF vocabularies (zero external tokenizer crates):
//! - `llama` (SentencePiece BPE): score-ordered bigram merges, "▁" for spaces, <0xNN> byte fallback;
//! - `gpt2` (byte-level BPE with merges): hand-written Unicode pre-tokenizer (`qwen35`, `qwen2`,
//!   `llama3`, `gpt2`, `tekken`) + integer-ID BPE merger.
//! Special (control / user-defined) tokens written in the text are recognised as single tokens.
use crate::llm::gguf::Gguf;
use crate::err::Result;
use crate::{anyhow, bail};
use std::collections::{BinaryHeap, HashMap};

const SPACE: &str = "\u{2581}";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Spm,
    Bpe,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PreKind {
    Llama3,
    Qwen2,
    Qwen35,
    Gpt2,
    Tekken,
    Gpt4o,
}

pub struct Tokenizer {
    kind: Kind,
    pre_kind: PreKind,
    ignore_merges: bool,
    pub tokens: Vec<String>,
    scores: Vec<f32>,
    /// 1 normal, 2 unknown, 3 control, 4 user defined, 5 unused, 6 byte
    types: Vec<i32>,
    ids: HashMap<String, u32>,
    byte_tok: [u32; 256],
    /// byte -> single-byte vocab token id (gpt2 byte-level BPE)
    bpe_byte_id: [u32; 256],
    /// byte -> unicode char (gpt2 byte-level BPE)
    bpe_byte_ch: [char; 256],
    /// (left_id, right_id) -> (rank, merged_id)
    bpe_merges: HashMap<(u32, u32), (u32, u32)>,
    pub bos: Option<u32>,
    pub eos: Vec<u32>,
    pub add_bos: bool,
    add_space_prefix: bool,
    /// specials sorted longest first (text, id)
    specials: Vec<(String, u32)>,
    /// byte-level unicode char -> byte (gpt2)
    unbyte: HashMap<char, u8>,
    /// Decoded bytes of every token (for detokenizing / DRY breakers).
    pieces: Vec<Vec<u8>>,
}

#[derive(PartialEq)]
struct Bigram {
    score: f32,
    left: usize,
    right: usize,
    size: usize,
}
impl Eq for Bigram {}
impl PartialOrd for Bigram {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> { Some(self.cmp(o)) }
}
impl Ord for Bigram {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        // max-heap on score, ties: smaller left first
        self.score.partial_cmp(&o.score).unwrap_or(std::cmp::Ordering::Equal).then(o.left.cmp(&self.left))
    }
}

fn bytes_to_unicode() -> Vec<(u8, char)> {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    bs.into_iter().zip(cs).map(|(b, c)| (b as u8, char::from_u32(c).unwrap())).collect()
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Tokenizer> {
        let model = g.s("tokenizer.ggml.model").unwrap_or("llama").to_string();
        let tokens: Vec<String> = g
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_arr())
            .ok_or_else(|| anyhow!("GGUF has no tokenizer.ggml.tokens"))?
            .iter()
            .map(|v| v.as_str().unwrap_or("").to_string())
            .collect();
        let n = tokens.len();
        let scores: Vec<f32> = g
            .get("tokenizer.ggml.scores")
            .and_then(|v| v.as_arr())
            .map(|a| a.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect())
            .unwrap_or_else(|| vec![0.0; n]);
        let types: Vec<i32> = g
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_arr())
            .map(|a| a.iter().map(|v| v.as_f64().unwrap_or(1.0) as i32).collect())
            .unwrap_or_else(|| vec![1; n]);
        let bos = g.u("tokenizer.ggml.bos_token_id").map(|v| v as u32);
        let mut eos = vec![];
        for k in ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"] {
            if let Some(v) = g.u(k) {
                if !eos.contains(&(v as u32)) {
                    eos.push(v as u32);
                }
            }
        }
        let add_bos = g.get("tokenizer.ggml.add_bos_token").and_then(|v| v.as_u64()).map(|v| v != 0);
        let add_space_prefix = g.get("tokenizer.ggml.add_space_prefix").and_then(|v| v.as_u64()).map(|v| v != 0);
        let pre = g.s("tokenizer.ggml.pre").unwrap_or("default");
        let merges: Vec<&str> = g
            .get("tokenizer.ggml.merges")
            .and_then(|v| v.as_arr())
            .map(|a| a.iter().filter_map(|v| v.as_str()).collect())
            .unwrap_or_default();
        Self::from_parts(&model, pre, tokens, scores, types, &merges, bos, eos, add_bos, add_space_prefix)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        model: &str,
        pre: &str,
        tokens: Vec<String>,
        scores: Vec<f32>,
        types: Vec<i32>,
        merges: &[&str],
        bos: Option<u32>,
        mut eos: Vec<u32>,
        add_bos: Option<bool>,
        add_space_prefix: Option<bool>,
    ) -> Result<Tokenizer> {
        let n = tokens.len();
        let kind = match model {
            "llama" => Kind::Spm,
            "gpt2" => Kind::Bpe,
            m => bail!("tokenizer model '{m}' not supported (llama / gpt2 are)"),
        };
        let mut ids = HashMap::with_capacity(n);
        for (i, t) in tokens.iter().enumerate() {
            ids.entry(t.clone()).or_insert(i as u32);
        }
        let mut byte_tok = [u32::MAX; 256];
        for b in 0..256 {
            if let Some(&id) = ids.get(&format!("<0x{b:02X}>")) {
                byte_tok[b] = id;
            }
        }
        // common end-of-turn markers of chat models
        for s in ["<|eot_id|>", "<|eot|>", "<|im_end|>", "<|end|>", "<end_of_turn>", "<|endoftext|>"] {
            if let Some(&id) = ids.get(s) {
                if types.get(id as usize).copied().unwrap_or(1) == 3 && !eos.contains(&id) {
                    eos.push(id);
                }
            }
        }
        let add_bos = add_bos.unwrap_or(kind == Kind::Spm);
        let add_space_prefix = add_space_prefix.unwrap_or(kind == Kind::Spm);
        let mut specials: Vec<(String, u32)> = tokens
            .iter()
            .enumerate()
            .filter(|(i, t)| matches!(types.get(*i).copied().unwrap_or(1), 3 | 4) && !t.is_empty())
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        specials.sort_by_key(|s| std::cmp::Reverse(s.0.len()));

        let pre_kind = match pre {
            "llama3" | "llama-bpe" | "smaug-bpe" | "falcon3" => PreKind::Llama3,
            "tekken" | "pixtral" => PreKind::Tekken,
            "gpt-4o" | "o200k" | "llama4" | "muse-glimmer" => PreKind::Gpt4o,
            "qwen35" | "qwen4" => PreKind::Qwen35,
            "qwen2" | "deepseek-r1-qwen" => PreKind::Qwen2,
            "gpt-2" | "gpt2" | "phi-2" | "jina-es" => PreKind::Gpt2,
            _ => PreKind::Llama3,
        };
        let ignore_merges = (pre.starts_with("llama") && pre != "llama4") || pre == "qwen4"; // qwen4: tiktoken vocab, a whole pre-token in the vocab wins

        let mut unbyte = HashMap::new();
        let mut bpe_byte_id = [u32::MAX; 256];
        let mut bpe_byte_ch = ['\0'; 256];
        let mut bpe_merges = HashMap::new();
        if kind == Kind::Bpe {
            let mut ch_buf = [0u8; 4];
            for (b, c) in bytes_to_unicode() {
                unbyte.insert(c, b);
                bpe_byte_ch[b as usize] = c;
                let s = c.encode_utf8(&mut ch_buf);
                if let Some(&id) = ids.get(s) {
                    bpe_byte_id[b as usize] = id;
                }
            }
            if !merges.is_empty() {
                bpe_merges.reserve(merges.len());
                let mut joined = String::with_capacity(64);
                for (rank, line) in merges.iter().enumerate() {
                    if let Some((a, b)) = line.split_once(' ') {
                        if let (Some(&la), Some(&lb)) = (ids.get(a), ids.get(b)) {
                            joined.clear();
                            joined.push_str(a);
                            joined.push_str(b);
                            if let Some(&mid) = ids.get(&joined) {
                                bpe_merges.entry((la, lb)).or_insert((rank as u32, mid));
                            }
                        }
                    }
                }
            }
        }
        let mut t = Tokenizer {
            kind,
            pre_kind,
            ignore_merges,
            tokens,
            scores,
            types,
            ids,
            byte_tok,
            bpe_byte_id,
            bpe_byte_ch,
            bpe_merges,
            bos,
            eos,
            add_bos,
            add_space_prefix,
            specials,
            unbyte,
            pieces: vec![],
        };
        t.pieces = (0..t.tokens.len() as u32).map(|i| t.piece_bytes(i)).collect();
        Ok(t)
    }

    pub fn vocab(&self) -> usize { self.tokens.len() }

    /// Raw bytes a token stands for (control tokens decode to nothing).
    fn piece_bytes(&self, id: u32) -> Vec<u8> {
        let i = id as usize;
        let ty = self.types.get(i).copied().unwrap_or(1);
        let s = &self.tokens[i];
        match self.kind {
            Kind::Spm => {
                if ty == 6 {
                    // <0xNN>
                    if let Ok(b) = u8::from_str_radix(s.trim_start_matches("<0x").trim_end_matches('>'), 16) {
                        return vec![b];
                    }
                }
                if ty == 3 || ty == 5 {
                    return vec![];
                }
                s.replace(SPACE, " ").into_bytes()
            }
            Kind::Bpe => {
                if ty == 3 && matches!(s.as_str(), "<|start|>" | "<|message|>" | "<|eom|>") {
                    return s.as_bytes().to_vec();
                }
                if ty == 3 || ty == 5 {
                    return vec![];
                }
                if ty == 4 {
                    return s.as_bytes().to_vec();
                }
                s.chars().map(|c| self.unbyte.get(&c).copied().unwrap_or(b'?')).collect()
            }
        }
    }

    pub fn piece(&self, id: u32) -> &[u8] { self.pieces.get(id as usize).map(|v| &v[..]).unwrap_or(&[]) }

    pub fn is_control(&self, id: u32) -> bool { self.types.get(id as usize).copied() == Some(3) }

    /// Decode token ids to text (lossy UTF-8).
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut b = vec![];
        for &i in ids {
            b.extend_from_slice(self.piece(i));
        }
        String::from_utf8_lossy(&b).into_owned()
    }

    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut out = vec![];
        if add_bos {
            if let Some(b) = self.bos {
                out.push(b);
            }
        }
        // pre-filter specials that actually appear in `text` to avoid scanning all specials on every turn
        let active_specials: Vec<(&str, u32)> = self
            .specials
            .iter()
            .filter(|(s, _)| text.contains(s.as_str()))
            .map(|(s, id)| (s.as_str(), *id))
            .collect();
        // split out special tokens (longest match first at each position)
        let mut frags: Vec<Result<&str, u32>> = vec![];
        let mut rest = text;
        if active_specials.is_empty() {
            if !rest.is_empty() {
                frags.push(Ok(rest));
            }
        } else {
            'outer: while !rest.is_empty() {
                // find earliest special occurrence
                let mut best: Option<(usize, usize, u32)> = None;
                for &(s, id) in &active_specials {
                    if let Some(p) = rest.find(s) {
                        if best.map_or(true, |(bp, bl, _)| p < bp || (p == bp && s.len() > bl)) {
                            best = Some((p, s.len(), id));
                        }
                    }
                }
                match best {
                    Some((p, l, id)) => {
                        if p > 0 {
                            frags.push(Ok(&rest[..p]));
                        }
                        frags.push(Err(id));
                        rest = &rest[p + l..];
                    }
                    None => {
                        frags.push(Ok(rest));
                        break 'outer;
                    }
                }
            }
        }
        let mut prev_special = true;
        let mut scratch = Vec::with_capacity(64);
        for f in frags {
            match f {
                Err(id) => {
                    out.push(id);
                    prev_special = true;
                }
                Ok(s) => {
                    match self.kind {
                        Kind::Spm => {
                            let mut t = String::new();
                            if self.add_space_prefix && prev_special {
                                t.push(' ');
                            }
                            t.push_str(s);
                            self.spm(&t.replace(' ', SPACE), &mut out);
                        }
                        Kind::Bpe => {
                            self.bpe_encode(s, &mut scratch, &mut out);
                        }
                    }
                    prev_special = false;
                }
            }
        }
        out
    }

    fn bpe_encode(&self, text: &str, syms: &mut Vec<u32>, out: &mut Vec<u32>) {
        let mut pos = 0;
        let bytes = text.as_bytes();
        let mut enc_buf = String::new();
        while pos < bytes.len() {
            let next = next_pretok_chunk(text, pos, self.pre_kind);
            let chunk = &text[pos..next];
            pos = next;
            if chunk.is_empty() {
                continue;
            }
            if self.ignore_merges && chunk.len() <= 64 {
                enc_buf.clear();
                for &b in chunk.as_bytes() {
                    enc_buf.push(self.bpe_byte_ch[b as usize]);
                }
                if let Some(&id) = self.ids.get(&enc_buf) {
                    out.push(id);
                    continue;
                }
            }
            syms.clear();
            for &b in chunk.as_bytes() {
                let id = self.bpe_byte_id[b as usize];
                if id != u32::MAX {
                    syms.push(id);
                }
            }
            if syms.len() <= 1 {
                out.extend_from_slice(syms);
                continue;
            }
            if syms.len() <= 64 {
                while syms.len() >= 2 {
                    let mut best_rank = u32::MAX;
                    let mut best_pos = 0usize;
                    let mut best_id = 0u32;
                    for i in 0..syms.len() - 1 {
                        if let Some(&(rank, mid)) = self.bpe_merges.get(&(syms[i], syms[i + 1])) {
                            if rank < best_rank {
                                best_rank = rank;
                                best_pos = i;
                                best_id = mid;
                            }
                        }
                    }
                    if best_rank == u32::MAX {
                        break;
                    }
                    syms[best_pos] = best_id;
                    syms.remove(best_pos + 1);
                }
                out.extend_from_slice(syms);
            } else {
                self.bpe_merge_heap(syms, out);
            }
        }
    }

    fn bpe_merge_heap(&self, syms: &[u32], out: &mut Vec<u32>) {
        struct Node {
            id: u32,
            prev: isize,
            next: isize,
            alive: bool,
        }
        let n = syms.len();
        let mut nodes: Vec<Node> = syms
            .iter()
            .enumerate()
            .map(|(i, &id)| Node {
                id,
                prev: i as isize - 1,
                next: if i + 1 < n { (i + 1) as isize } else { -1 },
                alive: true,
            })
            .collect();
        let mut heap: BinaryHeap<std::cmp::Reverse<(u32, usize, u32, u32)>> = BinaryHeap::new();
        for i in 0..n - 1 {
            if let Some(&(rank, _)) = self.bpe_merges.get(&(nodes[i].id, nodes[i + 1].id)) {
                heap.push(std::cmp::Reverse((rank, i, nodes[i].id, nodes[i + 1].id)));
            }
        }
        while let Some(std::cmp::Reverse((_, l, exp_l, exp_r))) = heap.pop() {
            if !nodes[l].alive || nodes[l].id != exp_l || nodes[l].next < 0 {
                continue;
            }
            let r = nodes[l].next as usize;
            if !nodes[r].alive || nodes[r].id != exp_r {
                continue;
            }
            let Some(&(_, mid)) = self.bpe_merges.get(&(exp_l, exp_r)) else {
                continue;
            };
            nodes[l].id = mid;
            nodes[r].alive = false;
            let nr = nodes[r].next;
            nodes[l].next = nr;
            if nr >= 0 {
                nodes[nr as usize].prev = l as isize;
            }
            let pl = nodes[l].prev;
            if pl >= 0 {
                let p = pl as usize;
                if let Some(&(rk, _)) = self.bpe_merges.get(&(nodes[p].id, mid)) {
                    heap.push(std::cmp::Reverse((rk, p, nodes[p].id, mid)));
                }
            }
            if nr >= 0 {
                let nx = nr as usize;
                if let Some(&(rk, _)) = self.bpe_merges.get(&(mid, nodes[nx].id)) {
                    heap.push(std::cmp::Reverse((rk, l, mid, nodes[nx].id)));
                }
            }
        }
        let mut cur = 0isize;
        while cur >= 0 {
            let nd = &nodes[cur as usize];
            if nd.alive {
                out.push(nd.id);
            }
            cur = nd.next;
        }
    }

    fn spm(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        // symbols = utf-8 chars, as (start, len, prev, next)
        struct Sym {
            start: usize,
            len: usize,
            prev: isize,
            next: isize,
        }
        let b = text.as_bytes();
        let mut syms: Vec<Sym> = vec![];
        for (i, (p, c)) in text.char_indices().enumerate() {
            syms.push(Sym { start: p, len: c.len_utf8(), prev: i as isize - 1, next: i as isize + 1 });
        }
        let n = syms.len();
        syms[n - 1].next = -1;
        let mut heap = BinaryHeap::new();
        let try_add = |heap: &mut BinaryHeap<Bigram>, syms: &Vec<Sym>, l: isize, r: isize| {
            if l < 0 || r < 0 {
                return;
            }
            let (l, r) = (l as usize, r as usize);
            let s = &text[syms[l].start..syms[r].start + syms[r].len];
            if let Some(&id) = self.ids.get(s) {
                heap.push(Bigram { score: self.scores[id as usize], left: l, right: r, size: s.len() });
            }
        };
        for i in 1..n {
            try_add(&mut heap, &syms, i as isize - 1, i as isize);
        }
        while let Some(bg) = heap.pop() {
            let (l, r) = (bg.left, bg.right);
            if syms[l].len == 0 || syms[r].len == 0 || syms[l].len + syms[r].len != bg.size {
                continue;
            }
            syms[l].len += syms[r].len;
            syms[r].len = 0;
            syms[l].next = syms[r].next;
            if syms[r].next >= 0 {
                let nx = syms[r].next as usize;
                syms[nx].prev = l as isize;
            }
            let (pl, nl) = (syms[l].prev, syms[l].next);
            try_add(&mut heap, &syms, pl, l as isize);
            try_add(&mut heap, &syms, l as isize, nl);
        }
        let mut i = 0isize;
        while i >= 0 {
            let s = &syms[i as usize];
            let piece = &text[s.start..s.start + s.len];
            match self.ids.get(piece) {
                Some(&id) => out.push(id),
                None => {
                    for &c in &b[s.start..s.start + s.len] {
                        let t = self.byte_tok[c as usize];
                        if t != u32::MAX {
                            out.push(t);
                        } else if let Some(&u) = self.ids.get("<unk>") {
                            out.push(u);
                        }
                    }
                }
            }
            i = s.next;
        }
    }
}

#[inline]
fn is_mark(c: char) -> bool {
    let u = c as u32;
    matches!(
        u,
        0x0300..=0x036F
            | 0x0483..=0x0489
            | 0x0591..=0x05BD
            | 0x05BF
            | 0x05C1..=0x05C2
            | 0x05C4..=0x05C5
            | 0x05C7
            | 0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06DC
            | 0x06DF..=0x06E4
            | 0x06E7..=0x06E8
            | 0x06EA..=0x06ED
            | 0x0900..=0x0903
            | 0x093A..=0x094F
            | 0x0951..=0x0957
            | 0x0962..=0x0963
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0xFE00..=0xFE0F
            | 0xFE20..=0xFE2F
    )
}

#[inline]
fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

#[inline]
fn is_letter_or_mark(c: char, with_mark: bool) -> bool {
    c.is_alphabetic() || (with_mark && is_mark(c))
}

#[inline]
fn match_contraction(b: &[u8], i: usize, case_insensitive: bool) -> Option<usize> {
    if b.get(i) != Some(&b'\'') {
        return None;
    }
    let c1 = *b.get(i + 1)?;
    let l1 = if case_insensitive { c1.to_ascii_lowercase() } else { c1 };
    if matches!(l1, b's' | b't' | b'm' | b'd') {
        return Some(i + 2);
    }
    if let Some(&c2) = b.get(i + 2) {
        let l2 = if case_insensitive { c2.to_ascii_lowercase() } else { c2 };
        if matches!((l1, l2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
            return Some(i + 3);
        }
    }
    None
}

/// Deterministic Unicode pre-tokenizer matching llama.cpp / HF byte-level BPE regexes.
fn next_pretok_chunk(s: &str, start: usize, kind: PreKind) -> usize {
    let tail = &s[start..];
    let bytes = tail.as_bytes();
    let mut it = tail.char_indices();
    let Some((_, c0)) = it.next() else {
        return start;
    };
    let c0_end = c0.len_utf8();

    if kind == PreKind::Gpt2 {
        // 's|'t|'re|'ve|'m|'ll|'d |  ?\p{L}+ |  ?\p{N}+ |  ?[^\s\p{L}\p{N}]+ | \s+(?!\S) | \s+
        if let Some(end) = match_contraction(bytes, 0, false) {
            return start + end;
        }
        let has_sp = c0 == ' ';
        let (first_pos, first_ch) = if has_sp {
            match it.clone().next() {
                Some((p, c)) => (p, c),
                None => return start + c0_end,
            }
        } else {
            (0, c0)
        };
        if is_letter(first_ch) {
            let end = first_pos + first_ch.len_utf8();
            for (p, c) in tail[end..].char_indices() {
                if !is_letter(c) {
                    return start + end + p;
                }
            }
            return s.len();
        }
        if first_ch.is_numeric() {
            let end = first_pos + first_ch.len_utf8();
            for (p, c) in tail[end..].char_indices() {
                if !c.is_numeric() {
                    return start + end + p;
                }
            }
            return s.len();
        }
        if !first_ch.is_whitespace() {
            let end = first_pos + first_ch.len_utf8();
            for (p, c) in tail[end..].char_indices() {
                if c.is_whitespace() || is_letter(c) || c.is_numeric() {
                    return start + end + p;
                }
            }
            return s.len();
        }
        // whitespace run: \s+(?!\S) | \s+
        return start + scan_ws_lookahead(tail, false);
    }

    if kind == PreKind::Tekken || kind == PreKind::Gpt4o {
        // CamelCase-splitting Tekken / o200k (GPT-4o, Llama 4, Muse-Glimmer) pre-tokenizer
        let is_o200k = kind == PreKind::Gpt4o;
        let is_upper_like = |c: char| (c.is_alphabetic() && !c.is_lowercase()) || is_mark(c);
        let is_lower_like = |c: char| (c.is_alphabetic() && !c.is_uppercase()) || is_mark(c);
        let can_lead = c0 != '\r' && c0 != '\n' && !is_letter(c0) && !c0.is_numeric();
        let try_camel_word = |off: usize| -> Option<usize> {
            let sub = &tail[off..];
            let first = sub.chars().next()?;
            if !is_letter(first) && !is_mark(first) {
                return None;
            }
            // Match [Upper/Other/Mark]*[Lower/Other/Mark]+ or [Upper/Other/Mark]+[Lower/Other/Mark]*
            let mut cur = 0usize;
            let mut saw_upper = false;
            for (p, c) in sub.char_indices() {
                if is_upper_like(c) && !is_lower_like(c) {
                    saw_upper = true;
                    cur = p + c.len_utf8();
                } else {
                    break;
                }
            }
            let after_upper = cur;
            let mut saw_lower = false;
            for (p, c) in sub[cur..].char_indices() {
                if is_lower_like(c) {
                    saw_lower = true;
                    cur = after_upper + p + c.len_utf8();
                } else {
                    break;
                }
            }
            if saw_lower || saw_upper {
                let mut end = off + cur;
                if is_o200k {
                    if let Some(cend) = match_contraction(bytes, end, true) {
                        end = cend;
                    }
                }
                Some(end)
            } else {
                None
            }
        };
        if let Some(end) = try_camel_word(0) {
            return start + end;
        }
        if can_lead {
            if let Some(end) = try_camel_word(c0_end) {
                return start + end;
            }
        }
        if c0.is_numeric() {
            if !is_o200k {
                return start + c0_end;
            }
            let mut end = c0_end;
            let mut count = 1usize;
            for (_, c) in tail[end..].char_indices() {
                if count >= 3 || !c.is_numeric() {
                    break;
                }
                end += c.len_utf8();
                count += 1;
            }
            return start + end;
        }
        let punct_off = if c0 == ' ' { c0_end } else { 0 };
        if let Some(fc) = tail[punct_off..].chars().next() {
            if !fc.is_whitespace() && !is_letter(fc) && !fc.is_numeric() {
                let mut end = punct_off + fc.len_utf8();
                let mut broke = false;
                for (p, c) in tail[end..].char_indices() {
                    if c.is_whitespace() || is_letter(c) || c.is_numeric() {
                        end += p;
                        broke = true;
                        break;
                    }
                }
                if !broke {
                    end = tail.len();
                }
                while end < tail.len() && matches!(bytes[end], b'\r' | b'\n' | b'/') {
                    end += 1;
                }
                return start + end;
            }
        }
        return start + scan_ws_lookahead(tail, true);
    }

    // Llama3 / Qwen2 / Qwen35
    let with_mark = kind == PreKind::Qwen35;
    let max_digits: usize = if kind == PreKind::Llama3 { 3 } else { 1 };

    // 1. Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if let Some(end) = match_contraction(bytes, 0, true) {
        return start + end;
    }

    // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+  (or \p{L}+ without mark)
    if is_letter_or_mark(c0, with_mark) {
        let end = c0_end;
        for (p, c) in tail[end..].char_indices() {
            if !is_letter_or_mark(c, with_mark) {
                return start + end + p;
            }
        }
        return s.len();
    }
    if c0 != '\r' && c0 != '\n' && !c0.is_numeric() {
        if let Some((_, c1)) = it.clone().next() {
            if is_letter_or_mark(c1, with_mark) {
                let end = c0_end + c1.len_utf8();
                for (p, c) in tail[end..].char_indices() {
                    if !is_letter_or_mark(c, with_mark) {
                        return start + end + p;
                    }
                }
                return s.len();
            }
        }
    }

    // 3. \p{N}{1,3} (llama3) or \p{N} (qwen2/qwen35)
    if c0.is_numeric() {
        let mut end = c0_end;
        let mut count = 1usize;
        for (_, c) in tail[end..].char_indices() {
            if count >= max_digits || !c.is_numeric() {
                break;
            }
            end += c.len_utf8();
            count += 1;
        }
        return start + end;
    }

    // 4.  ?[^\s\p{L}(\p{M})\p{N}]+[\r\n]*
    let punct_off = if c0 == ' ' { c0_end } else { 0 };
    if let Some(fc) = tail[punct_off..].chars().next() {
        if !fc.is_whitespace() && !is_letter_or_mark(fc, with_mark) && !fc.is_numeric() {
            let mut end = punct_off + fc.len_utf8();
            let mut broke = false;
            for (p, c) in tail[end..].char_indices() {
                if c.is_whitespace() || is_letter_or_mark(c, with_mark) || c.is_numeric() {
                    end += p;
                    broke = true;
                    break;
                }
            }
            if !broke {
                end = tail.len();
            }
            while end < bytes.len() && (bytes[end] == b'\r' || bytes[end] == b'\n') {
                end += 1;
            }
            return start + end;
        }
    }

    // 5/6/7. \s*[\r\n]+ | \s+(?!\S) | \s+
    start + scan_ws_lookahead(tail, true)
}

#[inline]
fn scan_ws_lookahead(tail: &str, split_newlines: bool) -> usize {
    let mut ws_end = 0usize;
    let mut last_nl_end = 0usize;
    let mut prev_ws_end = 0usize;
    let mut ws_count = 0usize;
    for (p, c) in tail.char_indices() {
        if !c.is_whitespace() {
            break;
        }
        prev_ws_end = ws_end;
        ws_end = p + c.len_utf8();
        ws_count += 1;
        if c == '\r' || c == '\n' {
            last_nl_end = ws_end;
        }
    }
    if ws_end == 0 {
        return tail.chars().next().map_or(0, char::len_utf8);
    }
    if split_newlines && last_nl_end > 0 {
        return last_nl_end;
    }
    if ws_end < tail.len() && ws_count > 1 {
        return prev_ws_end;
    }
    ws_end
}

/// Incremental UTF-8 assembly for streaming: push token bytes, get the complete text so far.
#[derive(Default)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let valid = match std::str::from_utf8(&self.pending) {
            Ok(_) => self.pending.len(),
            Err(e) => {
                if e.error_len().is_some() {
                    // invalid sequence: flush lossily
                    let s = String::from_utf8_lossy(&self.pending).into_owned();
                    self.pending.clear();
                    return s;
                }
                e.valid_up_to()
            }
        };
        let s = String::from_utf8(self.pending[..valid].to_vec()).unwrap();
        self.pending.drain(..valid);
        s
    }
    pub fn flush(&mut self) -> String {
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn split_all(s: &str, kind: PreKind) -> Vec<&str> {
        let mut out = Vec::new();
        let mut pos = 0;
        while pos < s.len() {
            let next = next_pretok_chunk(s, pos, kind);
            assert!(next > pos, "pretokenizer stalled at {pos}");
            out.push(&s[pos..next]);
            pos = next;
        }
        out
    }

    #[test]
    fn pretokenizer_splits_correctly() {
        assert_eq!(split_all("I'm   foo\n\nbar123", PreKind::Qwen35), vec!["I", "'m", "  ", " foo", "\n\n", "bar", "1", "2", "3"]);
        assert_eq!(split_all("bar1234", PreKind::Llama3), vec!["bar", "123", "4"]);
        assert_eq!(split_all("bar1234", PreKind::Gpt2), vec!["bar", "1234"]);
        assert_eq!(split_all("camelCaseWord", PreKind::Tekken), vec!["camel", "Case", "Word"]);
        assert_eq!(split_all("I'm camelCase 1234", PreKind::Gpt4o), vec!["I'm", " camel", "Case", " ", "123", "4"]);
    }

    #[test]
    fn bpe_roundtrip_on_model_if_present() {
        let path = Path::new("models/Muse-Glimmer-1.5-30B-LLMRQ3.llmrq");
        if !path.exists() {
            return;
        }
        let g = Gguf::open(path, false).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();
        assert!(tok.vocab() > 100_000);
        let sample = "I'm testing 12345!\n\n    fn main() { println!(\"你好 🦀\"); }\n";
        let ids = tok.encode(sample, false);
        assert!(!ids.is_empty());
        assert_eq!(tok.decode(&ids), sample);
    }
}
