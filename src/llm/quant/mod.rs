//! Quantization (CPU reference + NVRTC GPU quantizer) and inference CUDA kernel loader.
pub mod cpu;
pub mod gpu;
pub mod kern;

pub use cpu::*;
