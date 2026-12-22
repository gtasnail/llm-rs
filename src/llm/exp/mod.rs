//! Experiments: speed ideas that are built and measured but not yet part of the engine.
//!
//! Each experiment is one file in this folder plus one line in `ALL`, and is off unless named in
//! `--exp a,b` (or `LLMRS_EXP=a,b`; `all` turns every one on). Code elsewhere asks `exp::on("name")`.
//! To drop an experiment: delete its file, its line here and the places that call `on("name")`.
//! To promote one: move its code into the engine and remove the `on("name")` checks.
//!
//! Compare with replayed text so every run emits the same tokens:
//!   LLMRS_SAVE_IDS=ids.txt llmrs -m M --greedy "prompt"           (record)
//!   LLMRS_REPLAY=ids.txt llmrs -m M --greedy --exp NAME "prompt"  (time each variant)
//!
//! Results so far (Qwen3.5-27B, RTX 5080, greedy, 2026-12-15):
//! * tree: 1.30x over plain decoding on replayed text (8 prompts, harmonic mean 65.4 vs 50.1 tok/s).
//! * mega: correct, but 45.0 tok/s against 51.5 for the separate kernels (see the notes at the top
//!   of exp/mega.cu). Check: `--exp mega --check-mega`; `LLMRS_MEGA_PROF=1` prints where time goes.
//! * fuse: lossless; plain decoding 54.8 vs 49.5 tok/s (+11%), with tree 66.4 vs 64.1 tok/s.
//!   Check: `--exp fuse --check-fuse`; tree nodes: `--exp fuse --kv q4 --bench-spec`.
//!   Also faster KV-cache attention (decode and tree verification) and, outside the experiment, the
//!   sampler sorts only the min-p survivors: server at 22K context, temperature 0.8, 37.7 -> 57.5 tok/s.
//!
//! qwen4 (Cyber-Frost-35B, Qwen4-35B-A3B MoE, llmrq, RTX 5080, 2026-12-16). Without experiments
//! the engine reads prompts one token at a time (~85 tok/s) and decodes ~49 tok/s. The three are
//! independent; each has an env switch for its parts. Same prompts, greedy:
//! * q4batch (exp/q4b.*): prompt passes of 512 tokens (LLMRS_Q4B_CHUNK; 1024 gave +5% prompt
//!   speed for 3 fewer experts per layer in VRAM). Perplexity unchanged (README 4.06 vs 4.08 one
//!   token at a time). 15.6K-token code prompt, all three experiments on:
//!   - 941 tok/s with the routed experts in VRAM on int8 tensor cores (q4b_moe_mma, LQ4_64 only;
//!     LLMRS_Q4B_MMA=0 for the dp4a kernels);
//!   - 1459 tok/s with the host-memory experts also staged into VRAM by DMA, one layer ahead
//!     (q4b::Stage; LLMRS_Q4B_STAGE=0 off, passes of LLMRS_Q4B_STAGE_MIN=64+ tokens). Before that,
//!     the zero-copy reads of those experts took 2.1 of 3.7 s. Two staging buffers (2 x 169 MB)
//!     take 5 experts per layer out of VRAM: decode 104.3 -> 101.5 tok/s.
//!   - The tensor-core kernel sweeps an expert's weights once for up to 32 of its routes (it read
//!     them once per 8): same perplexity to the digit, 6-bit-trunk file 1125 -> 1403 tok/s.
//!   - The n-gram rows (a 21.7 GB table on disk, random ~136-byte rows) are read on 64 threads
//!     (LLMRS_Q4B_PLE_THREADS) while the GPU runs layer 0. From a cold page cache the GPU still
//!     waits ~1.6 s per 15.6K tokens; warm, ~0.1 s. That is most of the run-to-run spread of
//!     prompt speed (1400..2200 tok/s for the same prompt). LLMRS_Q4B_PREFETCH=1 asks Windows for
//!     the exact pages first: cold 1616 -> 644 ms, but warm 85 -> 3043 ms, so it is off.
//!     LLMRS_Q4B_PROF=1 prints the wait per forward() call.
//!   - LLMRS_Q4B_SUPER=4096 runs up to 4096 tokens layer by layer, so a layer's staged host
//!     experts cross PCIe once for all of them: same perplexity and text, but no measurable gain
//!     (callers split prompts at recurrent checkpoints, ~1000 tokens) for 134 MB of VRAM. Off.
//! * q4graph (exp/q4g.*): decode as one CUDA graph (LLMRS_Q4G_NOGRAPH=1 launches the same kernels
//!   one by one, for LLMRS_DEBUG=2 timing). Each part has a switch:
//!   - parallel router, LLMRS_Q4G_ROUTER=0 (the one-block router took 31% of a step);
//!   - fz_attn_dec decode attention, LLMRS_Q4G_ATTN=0, with LLMRS_Q4G_NSP;
//!   - the hyper-connection mixer in 3 launches instead of 5, LLMRS_Q4G_MIX=0 (+7.6%), and with
//!     it each residual update (q4_hc_combine) folded into the next mixer's norm
//!     (q4g_combine_norm: same arithmetic, same perplexity, +0.8%).
//!   Decode 49 -> 64 tok/s on a short prompt from the graph alone. At 15.6K context with q4batch
//!   and q4hot: 49.4 (split attention, one-block router) -> 97.8 -> 104.4 tok/s (fused mixer).
//!   What is left is mostly routed experts in host memory: a layer whose 8 experts are all in VRAM
//!   takes 17 us in q4_moe_gu, one with a host expert 30-100 us. LLMRS_HEADROOM_GB (VRAM left free
//!   at load, default 1.3) = 0.5 gives 168 instead of 155 experts per layer: 101.5 -> 106.6 tok/s.
//! * q4hot (exp/q4h.*): counts routings, swaps the most used experts into VRAM at the first decode
//!   token after a prompt and every 256 tokens (LLMRS_Q4H_EVERY, LLMRS_Q4H_STATS=1). Code prompt:
//!   VRAM share of routings 67% -> 96-97% (rebalancing every 32..128 tokens did not raise it and
//!   cost speed). The first swap after a prompt moves ~2400 experts: 849 ms as 3 copies per expert
//!   part, 145 ms with one q4h_swap launch for all (default; LLMRS_Q4H_SWAP=copy for the old way,
//!   same text): decode over a 300-token answer 95.9 -> 124.1 tok/s.
//! Quality (perplexity, 2048 tokens, against Q6_K 3.862 prose / 1.652 code): all-LQ4 4.081 / 1.670;
//! trunk (attention, DeltaNet, shared expert, n-gram, output) in Q6_K with LQ4 experts 3.897 / 1.657,
//! so convert_qwen4.rs now writes the trunk as Q6_K (role Mat6): models/Cyber-Frost-35B-LLMRQ.llmrq,
//! 41.5 GB, measured 3.905 / 1.652 batched (+1.1% / 0%); the all-LQ4 file is kept as
//! models/Cyber-Frost-35B-LLMRQ-T4.llmrq (decode ~10% faster, prompt similar). LLMRS_Q4_ALT=FILE
//! (+ LLMRS_Q4_ALT_ONLY=a,b) loads trunk matrices from another conversion to test such mixes.
//!
//! * slots (exp/slots.rs): several conversations' prompt caches. Agent tools (Strix) run 3-5 agents
//!   with ~70K-token prompts in turn; one cache meant re-reading ~66K tokens (22-35 s) at every
//!   switch. Now the conversation in VRAM is parked in host RAM when it would be lost (K/V of its
//!   positions, 20 KB per token on Cyber-Frost, + recurrent states and its latest snapshots) and
//!   the one the prompt continues is copied back: ~70K tokens park in 170-225 ms (1.6 GB) and
//!   restore in 80-95 ms, then only the new tokens are read. Answers are identical to the cache
//!   never leaving VRAM (same resume point). LLMRS_SLOTS=4, LLMRS_SLOTS_GB=8, LLMRS_SLOTS_MIN=1024.
//!   Not an experiment but found on the way (server.rs): with tools in a request the repetition,
//!   DRY and stutter penalties start off (LLMRS_TOOL_PENALTIES=1 keeps them); they made the
//!   model drop repeated digits in tool arguments (process id 54288 -> 5428).
//!
//! Tried and dropped on qwen4 (Cyber-Frost-35B, 15.6K-token prompt, 2026-12-16):
//! * the DeltaNet decode step as q4b_gdn_step with one token (heads x 4 blocks instead of one
//!   block per head): 120.6 vs 125.6 tok/s; every block repeats the q/k norms.
//! * rebalancing q4hot every 32/64/128 tokens: VRAM share of routings stays ~96.5-97%, slower.
//!
//! Tried and dropped (so nobody repeats them; numbers on Qwen3.5-27B, 7.6k tokens, 2026-12-15):
//! * spiderweb: choose the FFN neurons before reading their weights. Measured as the error of the
//!   FFN output against the error the engine already accepts (`--sparse 0.45`, 0.03..0.18 by layer):
//!   - a learned low-rank router (rank 128 or 256, same result): 0.28..0.56 when keeping 45%;
//!   - the exact gate as signpost (skip only `up`/`down`): needs 75..85% of rows, about 3% fewer bytes;
//!   - 64 co-activation clusters chosen by an oracle: still 0.09..0.19 when keeping 75%.
//!   SwiGLU activations of this model are neither predictable from the input nor grouped, so the
//!   after-the-fact skip of `ffn_down` (which sees the exact activation) is already the useful limit.
//! * lq3: 3.25 bpw weights (208 B per 512: f16 d, sign bits, 6-bit per-32 scales, 2-bit + 1-bit
//!   planes, Lloyd-Max table [-127,-75,-43,-15,15,42,72,107] read with __byte_perm + dp4a). Kernels
//!   ran 1.30..1.35x faster than LQ4, but perplexity rose 2..4% with only FFN gate/up in 3-bit
//!   (about 1.13x decode by bytes) and 11..14% with everything, and tree verification would need
//!   new kernels. Dropped: the user wants no quality loss. Code kept in the git copy E:/AI/llmrs-lq3
//!   (commit 5baccef).
pub mod tree;

pub struct Exp {
    pub name: &'static str,
    pub about: &'static str,
}

pub const ALL: &[Exp] = &[
    Exp { name: "fuse", about: "qwen35 decode with norms, conv, SwiGLU and compaction folded into the big kernels (exp/fuse.cu, exp/fuse.rs)" },
    Exp { name: "mega", about: "whole qwen35 decode step as one persistent kernel with weight prefetch (exp/mega.cu, exp/mega.rs)" },
    Exp { name: "q4batch", about: "qwen4: read prompts in passes of many tokens (exp/q4b.cu, exp/q4b.rs)" },
    Exp { name: "q4graph", about: "qwen4: one-token decode as a CUDA graph, split-KV decode attention (exp/q4g.cu, exp/q4g.rs)" },
    Exp { name: "q4hot", about: "qwen4: count expert routings, move the most used experts into VRAM (exp/q4h.cu, exp/q4h.rs)" },
    Exp { name: "slots", about: "keep several conversations' prompt caches, parked in host RAM (exp/slots.rs; qwen4 only)" },
    Exp { name: "tree", about: "CPU context-mixing + copy drafter, guesses checked as a token tree in one pass" },
];

/// Experiments promoted to on-by-default (opt out with `--exp none`, `--exp -name`, or `LLMRS_NO_EXP`).
pub const DEFAULT_ON: &[&str] = &["fuse", "tree", "q4batch", "q4graph", "q4hot", "slots"];

static ON: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();

/// Configure experiments from a comma list (call before the model loads; later calls are ignored).
/// Starts from `DEFAULT_ON`; `none` clears all, `all` enables all, `-name` disables `name`.
pub fn enable(list: &str) {
    let _ = ON.set(parse(list));
}

fn parse(list: &str) -> Vec<String> {
    let mut set: Vec<String> = DEFAULT_ON.iter().map(|s| (*s).to_string()).collect();
    let apply = |set: &mut Vec<String>, spec: &str, force_off: bool| {
        for raw in spec.split(',').map(|s| s.trim().to_lowercase()).filter(|s| !s.is_empty()) {
            if !force_off && raw == "none" {
                set.clear();
                continue;
            }
            if !force_off && raw == "all" {
                set.clear();
                for e in ALL {
                    set.push(e.name.to_string());
                }
                continue;
            }
            let (off, name) = match raw.strip_prefix('-') {
                Some(n) => (true, n),
                None => (force_off, raw.as_str()),
            };
            if !ALL.iter().any(|e| e.name == name) {
                eprintln!("[exp] unknown experiment '{name}' (known: {})", ALL.iter().map(|e| e.name).collect::<Vec<_>>().join(", "));
                continue;
            }
            if off {
                set.retain(|x| x != name);
            } else if !set.iter().any(|x| x == name) {
                set.push(name.to_string());
            }
        }
    };
    apply(&mut set, list, false);
    if let Ok(no) = std::env::var("LLMRS_NO_EXP") {
        apply(&mut set, &no, true);
    }
    set
}

pub fn on(name: &str) -> bool {
    ON.get_or_init(|| parse(&std::env::var("LLMRS_EXP").unwrap_or_default())).iter().any(|n| n == name)
}

/// All currently active experiments.
pub fn active() -> Vec<&'static str> { ALL.iter().filter(|e| on(e.name)).map(|e| e.name).collect() }

/// Active opt-in experiments beyond `DEFAULT_ON` (for clean startup display).
pub fn active_extra() -> Vec<&'static str> {
    ALL.iter().filter(|e| on(e.name) && !DEFAULT_ON.contains(&e.name)).map(|e| e.name).collect()
}
