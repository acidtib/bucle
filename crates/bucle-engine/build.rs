use std::{env, path::PathBuf, process::Command};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return Ok(());
    }
    let source = "kernels/inference.cu";
    println!("cargo:rerun-if-changed={source}");
    println!("cargo:rerun-if-env-changed=NVCC");
    let nvcc = env::var_os("NVCC").unwrap_or_else(|| "nvcc".into());
    let output = PathBuf::from(env::var("OUT_DIR")?).join("inference.cubin");
    let status = Command::new(&nvcc)
        .args([
            "--cubin",
            "-arch=sm_61",
            "-O3",
            "--fmad=false",
            source,
            "-o",
        ])
        .arg(output)
        .status()
        .map_err(|error| {
            format!("could not run {nvcc:?}: {error}; install CUDA 12.x nvcc for sm_61 or set NVCC")
        })?;
    if !status.success() {
        return Err(format!("{nvcc:?} failed to compile sm_61 kernels; use CUDA 12.x").into());
    }
    Ok(())
}
