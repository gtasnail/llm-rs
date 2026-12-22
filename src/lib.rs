//! llm-rs: local CUDA inference and quantization engine in Rust (NVRTC + cuBLAS).
//!
//! - `core`: zero-dependency error handling, RFC 8259 JSON, IEEE-754 f16/bf16, and mmap.
//! - `cuda`: CUDA driver, NVRTC, cuBLAS, and NVML bindings and GPU runtime.
//! - `llm`: container readers (`formats`), architecture backends (`models`), quantization & kernels
//!   (`quant`), tokenization/sampling/grammar (`text`), and experimental kernels (`exp`).
//! - `convert`: safetensors to GGUF, `.llmrq`, and `.basalt` v2 NVFP4 exporters.
//! - `serve`: OpenAI + Anthropic HTTP/SSE server, chat templates, and terminal UI.

pub mod convert;
pub mod core;
pub mod cuda;
pub mod llm;
pub mod serve;

pub use convert::basalt as basalt_export;
pub use core::{err, json, sys};
pub use cuda::{ffi, gpu};
pub use serve::{server, template, ui};
