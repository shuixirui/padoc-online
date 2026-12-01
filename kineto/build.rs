//! Compiles the C++ logger against the Kineto headers shipped in the PyTorch
//! wheel and links the plugin to that wheel's `libtorch_cpu.so`.
//!
//! The PyTorch install is taken from `PADOC_TORCH_DIR` (the directory that
//! contains `include/` and `lib/`), or discovered by importing `torch` with
//! `PADOC_PYTHON` (default `python3`).

use std::path::PathBuf;
use std::process::Command;

fn torch_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("PADOC_TORCH_DIR") {
        return PathBuf::from(dir);
    }
    let python = std::env::var("PADOC_PYTHON").unwrap_or_else(|_| "python3".into());
    let output = Command::new(&python)
        .args([
            "-c",
            "import os, torch; print(os.path.dirname(torch.__file__))",
        ])
        .output()
        .unwrap_or_else(|e| panic!("run {python} to locate torch: {e}"));
    if !output.status.success() {
        panic!(
            "{python} could not import torch; set PADOC_TORCH_DIR or PADOC_PYTHON\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    PathBuf::from(String::from_utf8_lossy(&output.stdout).trim())
}

fn main() {
    println!("cargo:rerun-if-env-changed=PADOC_TORCH_DIR");
    println!("cargo:rerun-if-env-changed=PADOC_PYTHON");
    println!("cargo:rerun-if-changed=src/logger.cc");
    println!("cargo:rerun-if-changed=src/op_counter.cc");
    println!("cargo:rerun-if-changed=src/padoc_kineto.h");

    let torch = torch_dir();
    let include = torch.join("include");
    let lib = torch.join("lib");
    if !include.join("kineto/libkineto.h").is_file() {
        panic!(
            "Kineto headers not found under {}; this PyTorch build cannot host the plugin",
            include.display()
        );
    }

    cc::Build::new()
        .cpp(true)
        .std("c++20")
        .file("src/logger.cc")
        .file("src/op_counter.cc")
        .include(include.join("kineto"))
        .include(&include)
        .define("KINETO_NAMESPACE", "libkineto")
        .warnings(true)
        .compile("padoc_kineto_logger");

    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=dylib=torch_cpu");
}
