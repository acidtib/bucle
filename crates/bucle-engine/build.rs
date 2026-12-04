use std::{env, ffi::OsString, path::PathBuf, process::Command};

mod min_driver {
    include!("src/cuda/min_driver.rs");
}

const DEFAULT_TARGETS: &str = "sm_60,sm_61,sm_62,compute_61";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return Ok(());
    }
    let source = "kernels/inference.cu";
    println!("cargo:rerun-if-changed={source}");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=BUCLE_CUDA_TARGETS");
    let nvcc = env::var_os("NVCC").unwrap_or_else(|| "nvcc".into());
    let (_, minor) = check_version(&nvcc)?;
    let windows = env::var("CARGO_CFG_TARGET_OS").is_ok_and(|target| target == "windows");
    let minimum = min_driver::minimum(minor, windows).ok_or_else(|| {
        format!("could not find the minimum NVIDIA driver for {nvcc:?} (CUDA 12.{minor})")
    })?;
    println!("cargo:rustc-env=BUCLE_CUDA_MIN_DRIVER={minimum}");
    let targets = env::var("BUCLE_CUDA_TARGETS").unwrap_or_else(|_| DEFAULT_TARGETS.into());
    let gencode = gencode_args(&targets)?;
    let output = PathBuf::from(env::var("OUT_DIR")?).join("inference.fatbin");
    let status = Command::new(&nvcc)
        .arg("--fatbin")
        .args(&gencode)
        .args([
            "-Wno-deprecated-gpu-targets",
            "-O3",
            "--fmad=false",
            source,
            "-o",
        ])
        .arg(output)
        .status()
        .map_err(|error| {
            format!("could not run {nvcc:?}: {error}; install CUDA 12.x or set NVCC")
        })?;
    if !status.success() {
        return Err(format!("{nvcc:?} failed to compile the kernels for {targets}").into());
    }
    Ok(())
}

fn check_version(nvcc: &OsString) -> Result<(u32, u32), Box<dyn std::error::Error>> {
    let output = Command::new(nvcc)
        .arg("--version")
        .output()
        .map_err(|error| {
            format!("could not run {nvcc:?}: {error}; install CUDA 12.x or set NVCC")
        })?;
    let text = String::from_utf8_lossy(&output.stdout);
    let version = text
        .split("release ")
        .nth(1)
        .and_then(|rest| rest.split([',', ' ']).next())
        .ok_or_else(|| format!("could not read the CUDA version from {nvcc:?} --version"))?;
    let mut parts = version.split('.');
    let major = parts
        .next()
        .and_then(|major| major.parse::<u32>().ok())
        .ok_or_else(|| format!("could not read the CUDA version from {nvcc:?} --version"))?;
    let minor = parts
        .next()
        .and_then(|minor| minor.parse::<u32>().ok())
        .ok_or_else(|| format!("could not read the CUDA minor version from {nvcc:?} --version"))?;
    if major != 12 {
        return Err(format!(
            "{nvcc:?} is CUDA {major}; Bucle needs CUDA 12.x, the last release that builds for Pascal (sm_60, sm_61, sm_62)"
        )
        .into());
    }
    Ok((major, minor))
}

fn gencode_args(targets: &str) -> Result<Vec<String>, Box<dyn std::error::Error>> {
    let mut args = Vec::new();
    for target in targets.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        let (kind, arch) = target
            .split_once('_')
            .filter(|(_, arch)| !arch.is_empty() && arch.chars().all(|c| c.is_ascii_digit()))
            .ok_or_else(|| {
                format!("BUCLE_CUDA_TARGETS entry {target:?} is not sm_NN or compute_NN")
            })?;
        match kind {
            "sm" | "compute" => {
                args.push("-gencode".to_string());
                args.push(format!("arch=compute_{arch},code={target}"));
            }
            _ => {
                return Err(format!(
                    "BUCLE_CUDA_TARGETS entry {target:?} is not sm_NN or compute_NN"
                )
                .into());
            }
        }
    }
    if args.is_empty() {
        return Err("BUCLE_CUDA_TARGETS lists no targets".into());
    }
    Ok(args)
}
