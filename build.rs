// Links the CUDA driver, NVRTC, cuBLAS, and NVML libraries from the local CUDA toolkit.
// Supports both Windows (MSVC + CUDA_PATH) and Linux (CUDA_PATH / CUDA_HOME / /usr/local/cuda).
use std::path::PathBuf;

fn find_cuda_root() -> PathBuf {
    for var in ["CUDA_PATH", "CUDA_HOME", "CUDA_ROOT"] {
        if let Ok(v) = std::env::var(var) {
            if !v.is_empty() {
                return PathBuf::from(v);
            }
        }
    }
    #[cfg(windows)]
    {
        let base = PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
        if let Ok(rd) = std::fs::read_dir(&base) {
            let mut dirs: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect();
            dirs.sort();
            if let Some(latest) = dirs.pop() {
                return latest;
            }
        }
        base.join("v13.0")
    }
    #[cfg(not(windows))]
    {
        PathBuf::from("/usr/local/cuda")
    }
}

fn main() {
    let cuda = find_cuda_root();

    #[cfg(target_os = "windows")]
    {
        println!(
            "cargo:rustc-link-search=native={}",
            cuda.join("lib").join("x64").display()
        );
        println!("cargo:rustc-link-lib=static=cuda");
        // cuda.lib is a static loader stub built against the static CRT; use the DLL CRT like Rust does.
        println!("cargo:rustc-link-arg=/NODEFAULTLIB:LIBCMT");
        println!("cargo:rustc-link-lib=dylib=nvrtc");
        println!("cargo:rustc-link-lib=dylib=cublas");
        println!("cargo:rustc-link-lib=dylib=cublasLt");
        println!("cargo:rustc-link-lib=dylib=nvml");
    }

    #[cfg(not(target_os = "windows"))]
    {
        for sub in [
            "lib64",
            "lib64/stubs",
            "lib",
            "targets/x86_64-linux/lib",
            "targets/x86_64-linux/lib/stubs",
            "targets/sbsa-linux/lib",
            "targets/sbsa-linux/lib/stubs",
        ] {
            let dir = cuda.join(sub);
            if dir.is_dir() {
                println!("cargo:rustc-link-search=native={}", dir.display());
            }
        }
        println!("cargo:rustc-link-lib=dylib=cuda");
        println!("cargo:rustc-link-lib=dylib=nvrtc");
        println!("cargo:rustc-link-lib=dylib=cublas");
        println!("cargo:rustc-link-lib=dylib=cublasLt");
        println!("cargo:rustc-link-lib=dylib=nvidia-ml");
    }

    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_ROOT");
    println!("cargo:rerun-if-changed=src/llm/quant/kernels_llm.cu");
    println!("cargo:rerun-if-changed=src/llm/quant/kernels_quant.cu");
}
