# Contributing to llm-rs

Thanks for your interest in contributing to **llm-rs**!

## Core Principles

Before opening a pull request, please keep these project rules in mind:

1. **Zero external crate dependencies** — `[dependencies]` in `Cargo.toml` must remain completely empty (enforced by CI). Everything is written in pure Rust (`edition = "2024"`) plus direct FFI to CUDA, NVRTC, cuBLAS, and NVML.
2. **Verify accuracy alongside speed** — any CUDA kernel or quantization change must be verified for numerical parity (`--ppl` and/or GPU parity unit tests) as well as throughput (`--bench`).
3. **Warp-uniform CUDA kernels** — every `__shfl_*_sync(0xffffffff, ...)` and `__syncthreads()` in `src/llm/quant/kernels_*.cu` and `src/llm/exp/*.cu` must be reached uniformly by all active lanes/threads.
4. **Cross-platform builds** — keep Windows (MSVC) and Linux builds working cleanly without warnings.

## Project Layout

```text
src/
  core/        Zero-dependency runtime primitives (err, json, sys)
  cuda/        Direct CUDA / NVRTC / cuBLAS / NVML bindings and GPU runtime
  convert/     Safetensors -> GGUF, .llmrq, and .basalt converters
  serve/       OpenAI + Anthropic HTTP/SSE server, chat templates, terminal UI
  llm/
    formats/   GGUF v2/v3, .llmrq, and Basalt v2 container readers
    models/    Dense / SWA-hybrid, DFlash-2 drafter, Qwen3.5, Qwen4 MoE backends
    quant/     CPU/GPU quantizers and NVRTC CUDA kernels
    text/      SentencePiece/BPE tokenizers, sampler, JSON-schema grammar
    exp/       Experimental kernels and multi-slot cache
```

## Building & Testing

Requires Rust (2024 edition, `1.85+`) and NVIDIA CUDA Toolkit (`12.x` or `13.x`).

```sh
# Release build (should compile with zero warnings)
cargo build --release

# Full unit test suite (includes GPU parity tests when an NVIDIA GPU is present)
cargo test --release --lib

# CPU-only tests (matches CI)
cargo test --release -- --skip gpu_
```

For kernel or inference changes, also run:

```sh
# Throughput benchmark (512 / 2K / 4K context)
llm-rs --model path/to/model.llmrq --ctx 8192 --kv q4 --bench

# Perplexity regression check
llm-rs --model path/to/model.llmrq --ctx 8192 --kv q4 --ppl eval.txt
```

## Pull Request Workflow

1. Fork the repository and create a focused branch from `main` (e.g. `feat/new-arch` or `perf/flash-attn`).
2. Keep changes scoped and commit messages clear.
3. Run `cargo build --release` and `cargo test --release --lib` locally.
4. Open a pull request filling out the PR template — include before/after `tok/s`, VRAM, and `--ppl` numbers for performance or quantization changes.
5. For major architectural changes, open an issue first to discuss the design.

## Contact

Maintained by **Kyle Nimmo (Kypos)** — [kyle@llm-rs.com](mailto:kyle@llm-rs.com) · [Discord](https://discord.gg/mDRRBzGXsM).

If you'd like to help out by donating GPU compute for development, benchmarking, or multi-GPU testing, please reach out by email or on [Discord](https://discord.gg/mDRRBzGXsM).
