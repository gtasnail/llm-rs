<p align="center">
  <img src="assets/logo.png" alt="llm-rs" width="100%">
</p>

<p align="center">
  <a href="https://huggingface.co/Scotland">Hugging Face Models</a> ·
  <a href="https://discord.gg/mDRRBzGXsM">Discord</a> ·
  <a href="CONTRIBUTING.md">Contributing</a> ·
  <a href="LICENSE">MIT License</a>
</p>

Local LLM inference and GPU quantization engine for NVIDIA GPUs, written in pure Rust with runtime-compiled CUDA kernels (NVRTC) and cuBLAS — **zero external crate dependencies**.

Supports GGUF v2/v3 models (llama-family dense architectures, Qwen3.5/3.8 hybrid Gated DeltaNet + full attention, and Qwen4 MoE), our custom GPU-native format (`llmrquant` / `.llmrq`), native Basalt v2 NVFP4 packs (`.basalt`), and direct HuggingFace safetensors conversion on GPU.

## Features

- **Zero external dependencies** — `[dependencies]` in `Cargo.toml` is completely empty: 100% pure Rust with our own error handling (`err.rs`), RFC 8259 JSON parser/serializer (`json.rs`), IEEE-754 `f16`/`bf16` and Win32/POSIX `mmap` (`sys.rs`), Unicode pre-tokenizer + integer-ID BPE/SentencePiece tokenizer, JSON-schema constrained decoder, and direct FFI bindings to CUDA, NVRTC, cuBLAS, and NVML. Kernels compile once per GPU architecture (including Blackwell `sm_120a`) and cache under `%LOCALAPPDATA%\llm-rs` (Windows) or `~/.cache/llm-rs` (Linux).
- **Quantized inference & GPU conversion** — `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q4_0`, `BF16`, `F16`, `F32`, `llmrquant` (`LQ4_64` / `LQ4_64T` 4.25 bpw and Hadamard-32 `LQ3_64` / `LQ3_64T` 3.25 bpw), and native Blackwell `NVFP4_PLANES` (`cvt.rn.f16x2.e2m1x2`) / `F8_E4M3` (`.basalt` v2 export and execution).
- **`llmrquant` (`.llmrq`)** — co-designed 4.25 bpw (`LQ4`) and 3.25 bpw (`LQ3`) quantization and CUDA execution path:
  - `LQ4_64` / `LQ3_64`: 512-weight super-blocks (8x64 asymmetric weighted least-squares sub-blocks, 16-byte aligned for `uint4` loads, precomputed-sum `dp4a` GEMV, and 24 KB XOR-swizzled `cp.async16` Tensor Core verify GEMMs). `LQ3` applies an online Walsh-Hadamard-32 rotation for high accuracy at 3.25 bpw.
  - `LQ4_64T` / `LQ3_64T`: neuron-major transposed `ffn_down` layout enabling online dynamic SwiGLU neuron skipping (`--sparse`) and aliased-SMEM Tensor Core verification without breaking CUDA Graph capture.
- **Fast prefill and decode** — Tensor Core `mma.sync` FlashAttention-2 (`hd=128` and `hd=256`, F16/Q8/Q4 KV), L2-pinned activation-side Hadamard FP16 dequant + full-rate Blackwell `CUBLAS_COMPUTE_16F` prefill (auto chunk `1024`/`512`/`256`, up to **2,859 tok/s** on 30B), parallel causal conv4 + 4-way row-split register-resident batched Gated DeltaNet recurrence, zero-spill FlashDecoding split-K attention with F16/Q8/Q4 KV cache and SWA ring buffers, host-RAM recurrent prefix-state checkpointing, CUDA Graph decode + verify capture, single-block GPU argmax, and built-in **DFlash-2** block-diffusion + MTP + suffix-lookup speculative decoding (up to **203 tok/s** on 30B at 256K context).
- **Elastic VRAM placement** — weights that fit remain in VRAM; overflow layers stream from CUDA-mapped pinned host memory over PCIe.

## Pre-Quantized Models (Hugging Face)

Ready-to-run `llmrquant` (`.llmrq`), GGUF, and Basalt NVFP4 releases are published at [**huggingface.co/Scotland**](https://huggingface.co/Scotland):

| Model | Format | Disk | Min GPU | Highlight (RTX 5080) |
|---|---|---:|---:|---|
| [**`Scotland/Muse-Glimmer-1.5-30B-LLMRQ3`**](https://huggingface.co/Scotland/Muse-Glimmer-1.5-30B-LLMRQ3) | `LQ3_64` + DFlash-2 (`.llmrq`) | 11.71 GB + 1.59 GB | 16 GB | **203.1 tok/s** decode @ 256K ctx · **2,859 tok/s** prefill |

Browse all models and future quant releases at [**huggingface.co/Scotland**](https://huggingface.co/Scotland).

## Build

Requires Rust (2024 edition, 1.85+) and the NVIDIA CUDA Toolkit (12.x or 13.x).

- **Windows:** auto-detects `CUDA_PATH` (or latest under `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\`).
- **Linux:** auto-detects `CUDA_PATH`, `CUDA_HOME`, or `/usr/local/cuda` (`lib64` / `stubs`, x86_64 and ARM64 SBSA).

```sh
cargo build --release
cargo test --release
```

## Usage

### OpenAI & Anthropic-compatible server (OpenCode / Claude Code / Cursor / Cline)

```sh
# serve Muse-Glimmer-1.5-30B (3.25 bpw) with native DFlash-2 at 256K context
llm-rs serve path/to/Muse-Glimmer-1.5-30B-LLMRQ3.llmrq \
  --dflash path/to/Muse-Glimmer-1.5-30B-DFlash2-LLMRQ.llmrq \
  --port 8080 --ctx 262144 --kv q4 --alias muse-glimmer-30b
```

Exposes:
- **OpenAI API:** `/v1/models`, `/v1/chat/completions` (streaming SSE + non-streaming, tool calling, `<think>` to `reasoning_content`, structured `response_format` JSON & JSON-schema constrained decoding), `/v1/completions`, `/v1/embeddings`, `/health`.
- **Anthropic Messages API:** `/v1/messages` (streaming SSE + non-streaming, `thinking` + `tool_use` / `tool_result`) and `/v1/messages/count_tokens`.
- **Multi-model hot-swap:** pass `--models-dir DIR` to expose every `.llmrq`/`.gguf`/`.basalt` in a directory and swap models on demand by `model` name.
- **Isolated Status & Telemetry API:** binds to loopback (`127.0.0.1:<port+1>`, configurable with `--status-port`, `--status-host`, `--status-token` / `LLMRS_STATUS_TOKEN`, or `--status-port 0` to disable) with read-only JSON and plain-text endpoints: `/`, `/status`, `/status.txt`, `/health`, `/gpu`, `/model`, `/requests`, and Prometheus `/metrics`.

Example `opencode.json` provider config:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "llm-rs": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "llm-rs",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "local"
      },
      "models": {
        "muse-glimmer-30b": {
          "name": "Muse-Glimmer 1.5 30B (LLMRQ3 + DFlash-2)",
          "limit": { "context": 262144, "output": 16384 }
        }
      }
    }
  }
}
```

### Run a model

```sh
# interactive chat (/reset, /system TEXT, /exit)
llm-rs --model path/to/model.llmrq --ctx 8192

# single prompt
llm-rs --model path/to/model.llmrq --format qwen35-nothink "Explain SSRF mitigations."

# tune dynamic swiglu neuron skipping (0.0 = exact dense, 0.45 = default, 0.55 = aggressive)
llm-rs --model path/to/model.llmrq --sparse 0.45

# benchmark prefill and decode across 512 / 2K / 4K context
llm-rs --model path/to/model.llmrq --ctx 4096 --bench

# perplexity on a text file
llm-rs --model path/to/model.llmrq --ctx 4096 --ppl eval.txt

# scan a directory for .gguf and .llmrq files
llm-rs --scan path/to/models
```

### Convert HuggingFace safetensors on GPU

```sh
# export llmrquant (.llmrq) — 4.25 bpw (LQ4) or 3.25 bpw Hadamard (LQ3)
llm-rs --convert path/to/hf-model --llmrq model.llmrq --name "Model-LLMRQ"
llm-rs --convert path/to/hf-model --llmrq3 model-3b.llmrq --name "Model-LLMRQ3"

# export one or more standard GGUF quants in a single streaming pass
llm-rs --convert path/to/hf-model -o out_dir --quant q4_k_m,q5_k_m,q6_k,q8_0

# export Basalt v2 NVFP4 pack
llm-rs --convert path/to/hf-model --basalt model.basalt --head nvfp4
```

Run `llm-rs --help` for the full list of sampling, format, KV cache, and speculative decoding flags.

## Benchmarks (RTX 5080 16 GB, Muse-Glimmer-1.5-30B)

<p align="center">
  <img src="assets/benchmarks-glimmer.png" alt="llm-rs Muse-Glimmer-1.5-30B RTX 5080 Benchmarks" width="100%">
</p>

Measured on Muse-Glimmer-1.5-30B (27.9B dense/SWA-hybrid, 52 layers: 39 SWA-2048 + 13 global, GQA 16:1) quantized to `LQ3_64`/`LQ3_64T` (`3.25 bpw`, `11.71 GB` disk) with the 5-layer native DFlash-2 drafter (`1.59 GB` disk, `1.63 GB` VRAM):

| Mode | Context | KV | VRAM (Target + Draft) | Cold Prefill | Decode | Pass Time |
|---|---:|---|---:|---:|---:|---:|
| Plain 1-tok (`CUDA Graph`) | 262,144 | `q8` / `q4` | 11.2–12.4 GB | **2,489–2,859 tok/s** | 61.1–66.4 tok/s | ~16 ms |
| DFlash-2 v1 (baseline) | 262,144 | `q4` | 12.3 + 1.61 GB | 1,060 tok/s (5K) | 163.1 tok/s (`6.52` tok/pass) | 39.9 ms |
| **DFlash-2 v2 (current)** | **8,192** | `q4` | 11.2 + 1.63 GB | **2,859 tok/s** (`4K`) | **190.7 tok/s** (`6.20` tok/pass) | **32.5 ms** |
| **DFlash-2 v2 (current)** | **262,144** | `q4` | 12.4 + 1.63 GB | **2,601 tok/s** (`5K` + ingest) | **203.1 tok/s** (`6.67` tok/pass) | **32.8 ms** |

## Layout

```text
src/
  main.rs                 cli entry point
  lib.rs                  crate root & public exports
  core/                   zero-dependency runtime primitives
    err.rs                error / context types and anyhow!/bail! macros
    json.rs               pure-rust rfc 8259 json parser, serializer, and json! macro
    sys.rs                ieee-754 f16/bf16 and win32/posix mmap
  cuda/                   gpu driver & runtime layer
    ffi.rs                direct cuda, nvrtc, cublas, and nvml ffi bindings
    gpu.rs                streams, vram allocator, l2 persistence, and nvrtc cache
  convert/                safetensors -> gguf / llmrquant / basalt converters
    mod.rs                gpu streaming converter (gguf, lq4, lq3, mtp)
    basalt.rs             basalt v2 nvfp4 exporter
    dflash2.rs            dflash-2 drafter converter
    muse_glimmer.rs       muse-glimmer-1.5 architecture converter
    qwen4.rs              qwen4 moe sharded converter
  serve/                  api server, templates, and terminal ui
    server.rs             openai + anthropic http/sse server and isolated status port
    template.rs           chat prompt templates (chatml, llama, gemma, qwen35, qwen4, atem)
    ui.rs                 truecolor terminal ui, ferris banner, and progress bars
  llm/                    inference engine
    mod.rs                high-level runtime, prefix cache, speculative decoding
    formats/              model container readers
      gguf.rs             gguf v2/v3 and .llmrq container reader
      basalt.rs           zero-copy basalt v2 (.basalt) nvfp4 reader
    models/               architecture backends
      dense.rs            dense / swa-hybrid llama-family backend (lq3/lq4, qk-norm, geglu)
      dflash2.rs          native dflash-2 parallel block-diffusion drafter (cuda graphs)
      qwen35.rs           qwen3.5/3.8 hybrid deltanet + full-attention + nvfp4 + mtp
      qwen4.rs            qwen4 hybrid moe backend
    quant/                quantizers & cuda kernels
      cpu.rs              cpu reference quantizers and dequantizers
      gpu.rs              gpu quantizer driver (nvrtc)
      kern.rs             llm kernel module loader (sm_120a blackwell) and cublas wrappers
      kernels_llm.cu      inference cuda kernels (lq4/lq3, nvfp4, flashattn-2, dflash-2)
      kernels_quant.cu    quantization cuda kernels
    text/                 tokenization, sampling, and structured decoding
      tokenizer.rs        pure-rust sentencepiece and byte-level bpe tokenizers
      sampler.rs          penalties, dry, top-k/p, min-p, typical-p, smoothing
      grammar.rs          incremental json and json-schema constrained decoding
    exp/                  experimental kernels & multi-slot cache
```

## Environment Variables

- `CUDA_PATH` — path to the CUDA toolkit used by `build.rs`.
- `LLMRS_HEADROOM_GB` — VRAM reserve left free for the OS/display driver.
- `LLMRS_NO_GRAPH` — disable CUDA Graph decode capture.
- `LLMRS_NO_BATCH` — disable batched Tensor Core prefill on Qwen3.5.
- `LLMRS_SPEC` — force allocation of recurrent speculative verification buffers.
- `LLMRS_NO_MTP` — disable automatic built-in MTP speculative decoding.
- `LLMRS_PREFILL_CHUNK` — override prefill batch chunk size (`64..=1024`, default auto `1024`/`512`/`256` by free VRAM).
- `LLMRS_FP32_ACC` — force FP32 Tensor Core accumulation in prefill GEMMs (default: full-rate FP16 accumulation on Blackwell).
- `LLMRS_PREFIX_CACHE` — max host-RAM recurrent prefix-state checkpoints (default `6`).
- `LLMRS_DEBUG` — set to `2` to print per-kernel timings.
- `LLMRS_VERBOSE` — print NVRTC compiler warnings.

## Contributing

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines, build/test steps, and the zero-dependency rule.

## Author & Contact

Created by **Kyle Nimmo (Kypos)** — [kyle@llm-rs.com](mailto:kyle@llm-rs.com) · [Hugging Face](https://huggingface.co/Scotland) · [Discord](https://discord.gg/mDRRBzGXsM).

If you'd like to help out by donating GPU compute for training, quantization, or multi-GPU testing, please reach out at [kyle@llm-rs.com](mailto:kyle@llm-rs.com) or join the [Discord](https://discord.gg/mDRRBzGXsM).

## License

MIT — Copyright (c) 2026 Kyle Nimmo (Kypos). See [LICENSE](LICENSE).


<a href="https://www.star-history.com/?repos=gtasnail%2Fllm-rs&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=gtasnail/llm-rs&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=gtasnail/llm-rs&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=gtasnail/llm-rs&type=date&legend=top-left" />
 </picture>
</a>
