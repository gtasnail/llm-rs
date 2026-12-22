## Summary

<!-- Briefly describe what this PR changes and why. -->

## Type of Change

- [ ] Bug fix
- [ ] New feature / model architecture
- [ ] CUDA kernel / performance optimization
- [ ] Quantization / converter improvement
- [ ] API server / CLI / docs

## Verification

<!-- Include commands run, hardware/CUDA version, and before/after benchmarks or perplexity if applicable. -->

- **OS & GPU:**
- **CUDA Toolkit:**
- **Tests run:** `cargo test --release --lib`

## Checklist

- [ ] `[dependencies]` in `Cargo.toml` remains empty (zero external crates)
- [ ] `cargo build --release` builds cleanly with zero warnings (Rust 2024 edition)
- [ ] `cargo test --release -- --skip gpu_` passes (and full GPU tests pass if touching CUDA)
- [ ] Any CUDA kernel changes preserve warp-uniform syncs and verified `--ppl` parity
- [ ] Documentation / `README.md` updated if CLI flags, env vars, or behavior changed
