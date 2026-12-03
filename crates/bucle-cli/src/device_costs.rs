use std::{
    fs,
    io::ErrorKind,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use clap::{Args, ValueEnum};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const VERSION: u32 = 2;
const EXTENSION: &str = "json";
const KEY_DOMAIN: &[u8] = b"BUCLE-DEVICE-COSTS-1";
const PREFIX_COSTS_DOMAIN: &[u8] = b"BUCLE-PREFIX-DEVICE-COSTS-1";
pub(crate) const FREE_VRAM_TOLERANCE: u64 = 512 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub(crate) enum DeviceCostsMode {
    Auto,
    Measure,
    Estimate,
}

#[derive(Args)]
pub struct DeviceCostsArgs {
    #[arg(
        long = "device-costs",
        value_enum,
        default_value = "auto",
        help = "Where CUDA device costs come from. auto reuses a stored profile that matches \
                this build, model and GPUs, and measures otherwise; measure always measures \
                and stores; estimate derives them from device properties."
    )]
    pub(crate) mode: DeviceCostsMode,
    #[arg(
        long = "device-costs-dir",
        value_name = "DIR",
        conflicts_with = "file",
        help = "Directory for stored device cost profiles. By default \
                `$XDG_CACHE_HOME/bucle/devices` (`~/.cache/bucle/devices`), or \
                `%LOCALAPPDATA%\\bucle\\devices` on Windows."
    )]
    pub(crate) dir: Option<PathBuf>,
    #[arg(
        long = "device-costs-file",
        value_name = "FILE",
        conflicts_with = "dir",
        help = "Use FILE as this run's device cost profile, without a key or free VRAM check. \
                A valid file is reused as pinned costs; a missing or invalid one is measured and \
                written there."
    )]
    pub(crate) file: Option<PathBuf>,
}

impl DeviceCostsArgs {
    #[cfg(feature = "cuda")]
    pub fn read_before_build(&self) -> Option<Vec<DeviceReading>> {
        if self.mode == DeviceCostsMode::Estimate {
            return None;
        }
        match read_devices() {
            Ok(readings) => Some(readings),
            Err(error) => {
                eprintln!(
                    "warning: could not read the CUDA device profile: {error:#}; measuring \
                     without a saved profile"
                );
                None
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct DeviceDescriptor {
    name: String,
    pci_bus_id: String,
    total_vram: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceReading {
    descriptor: DeviceDescriptor,
    free_vram: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct StoredCosts {
    experts: Vec<StoredExpertCosts>,
    upload_ps_per_byte: u64,
    #[serde(default)]
    peer_ps_per_byte: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct StoredExpertCosts {
    format: String,
    prefill_ns_per_route: u64,
    decode_ns_per_hit: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct StoredDevice {
    #[serde(flatten)]
    costs: StoredCosts,
    free_vram: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct StoredHost {
    cpu_ns_per_route: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct StoredProfile {
    version: u32,
    devices: Vec<StoredDevice>,
    host: StoredHost,
}

impl StoredProfile {
    fn validate(&self, devices: usize) -> Result<()> {
        ensure!(
            self.version == VERSION,
            "profile format version {} is not {VERSION}",
            self.version
        );
        ensure!(
            self.devices.len() == devices,
            "profile has costs for {} CUDA devices, but {devices} are visible",
            self.devices.len()
        );
        ensure!(self.host.cpu_ns_per_route != 0, "host CPU cost is zero");
        for (ordinal, device) in self.devices.iter().enumerate() {
            let costs = &device.costs;
            ensure!(
                !costs.experts.is_empty(),
                "CUDA device {ordinal} has no expert format costs"
            );
            for (index, expert) in costs.experts.iter().enumerate() {
                ensure!(
                    expert.prefill_ns_per_route != 0 && expert.decode_ns_per_hit != 0,
                    "CUDA device {ordinal} costs for expert format {} must be nonzero",
                    expert.format
                );
                ensure!(
                    !costs
                        .experts
                        .iter()
                        .take(index)
                        .any(|known| known.format == expert.format),
                    "CUDA device {ordinal} repeats expert format {}",
                    expert.format
                );
            }
            ensure!(
                costs.upload_ps_per_byte != 0 && costs.peer_ps_per_byte != Some(0),
                "CUDA device {ordinal} copy costs must be nonzero"
            );
            ensure!(
                costs.peer_ps_per_byte.is_none() == (ordinal == 0),
                "peer copy cost must be present for every CUDA device except GPU 0"
            );
        }
        Ok(())
    }

    fn free_vram(&self) -> Vec<u64> {
        self.devices.iter().map(|device| device.free_vram).collect()
    }

    fn matches_free_vram(&self, current: &[u64]) -> bool {
        free_vram_matches(&self.free_vram(), current)
    }
}

pub(crate) fn free_vram_matches(stored: &[u64], current: &[u64]) -> bool {
    stored.len() == current.len()
        && stored
            .iter()
            .zip(current)
            .all(|(stored, current)| stored.abs_diff(*current) <= FREE_VRAM_TOLERANCE)
}

fn identity_key(
    binary: &[u8; 32],
    files: &[[u8; 32]],
    devices: &[DeviceDescriptor],
    driver: u32,
    peer_routes: &[bool],
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(KEY_DOMAIN);
    hasher.update(binary);
    hasher.update((files.len() as u64).to_le_bytes());
    for file in files {
        hasher.update(file);
    }
    hasher.update((devices.len() as u64).to_le_bytes());
    for device in devices {
        hasher.update((device.name.len() as u64).to_le_bytes());
        hasher.update(device.name.as_bytes());
        hasher.update((device.pci_bus_id.len() as u64).to_le_bytes());
        hasher.update(device.pci_bus_id.as_bytes());
        hasher.update(device.total_vram.to_le_bytes());
    }
    hasher.update(driver.to_le_bytes());
    hasher.update((peer_routes.len() as u64).to_le_bytes());
    for &direct in peer_routes {
        hasher.update([u8::from(direct)]);
    }
    hasher.finalize().into()
}

fn hex(digest: &[u8; 32]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

pub(crate) fn costs_identity(costs: &[StoredCosts]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(PREFIX_COSTS_DOMAIN);
    hasher.update((costs.len() as u64).to_le_bytes());
    for costs in costs {
        hasher.update((costs.experts.len() as u64).to_le_bytes());
        for expert in &costs.experts {
            hasher.update((expert.format.len() as u64).to_le_bytes());
            hasher.update(expert.format.as_bytes());
            hasher.update(expert.prefill_ns_per_route.to_le_bytes());
            hasher.update(expert.decode_ns_per_hit.to_le_bytes());
        }
        hasher.update(costs.upload_ps_per_byte.to_le_bytes());
        let peer = costs.peer_ps_per_byte;
        hasher.update([u8::from(peer.is_some())]);
        hasher.update(peer.unwrap_or_default().to_le_bytes());
    }
    let digest: [u8; 32] = hasher.finalize().into();
    hex(&digest)
}

fn load_profile(path: &Path, devices: usize) -> Option<StoredProfile> {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == ErrorKind::NotFound => return None,
        Err(error) => {
            eprintln!(
                "warning: could not read device costs {}: {error}; measuring again",
                path.display()
            );
            return None;
        }
    };
    let profile: StoredProfile = match serde_json::from_slice(&bytes) {
        Ok(profile) => profile,
        Err(error) => {
            eprintln!(
                "warning: ignoring device costs {}: {error}; measuring again",
                path.display()
            );
            return None;
        }
    };
    match profile.validate(devices) {
        Ok(()) => Some(profile),
        Err(error) => {
            eprintln!(
                "warning: ignoring device costs {}: {error:#}; measuring again",
                path.display()
            );
            None
        }
    }
}

fn write_profile(path: &Path, profile: &StoredProfile) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("create device costs directory {}", parent.display()))?;
    }
    let temporary = path.with_extension(format!("{}.tmp", std::process::id()));
    let bytes = serde_json::to_vec_pretty(profile).context("serialize device costs")?;
    let written = fs::write(&temporary, &bytes)
        .with_context(|| format!("write {}", temporary.display()))
        .and_then(|()| {
            fs::rename(&temporary, path).with_context(|| format!("replace {}", path.display()))
        });
    if written.is_err()
        && let Err(error) = fs::remove_file(&temporary)
        && error.kind() != ErrorKind::NotFound
    {
        eprintln!("warning: could not remove {}: {error}", temporary.display());
    }
    written
}

#[cfg(feature = "cuda")]
fn read_devices() -> Result<Vec<DeviceReading>> {
    use cudarc::driver::CudaContext;

    let count = usize::try_from(CudaContext::device_count().context("enumerate CUDA devices")?)
        .context("invalid CUDA device count")?;
    (0..count)
        .map(|ordinal| {
            let device =
                CudaContext::new(ordinal).with_context(|| format!("open CUDA device {ordinal}"))?;
            let name = device
                .name()
                .with_context(|| format!("read CUDA device {ordinal} name"))?;
            let pci_bus_id = pci_bus_id(&device)?;
            let (free, total) = device
                .mem_get_info()
                .with_context(|| format!("read VRAM on CUDA device {ordinal}"))?;
            Ok(DeviceReading {
                descriptor: DeviceDescriptor {
                    name,
                    pci_bus_id,
                    total_vram: u64::try_from(total).context("invalid CUDA device memory size")?,
                },
                free_vram: u64::try_from(free).context("invalid free CUDA memory size")?,
            })
        })
        .collect()
}

#[cfg(feature = "cuda")]
fn pci_bus_id(device: &cudarc::driver::CudaContext) -> Result<String> {
    use cudarc::driver::sys::CUdevice_attribute;

    let ordinal = device.ordinal();
    let read = |attribute, field| -> Result<u32> {
        let value = device
            .attribute(attribute)
            .with_context(|| format!("read CUDA device {ordinal} PCI {field}"))?;
        u32::try_from(value).with_context(|| format!("invalid CUDA device {ordinal} PCI {field}"))
    };
    let domain = read(
        CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID,
        "domain",
    )?;
    let bus = read(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PCI_BUS_ID, "bus")?;
    let slot = read(
        CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID,
        "slot",
    )?;
    Ok(format!("{domain:08x}:{bus:02x}:{slot:02x}.0"))
}

#[cfg(feature = "cuda")]
fn driver_version() -> Result<u32> {
    let mut version = 0;
    unsafe { cudarc::driver::sys::cuDriverGetVersion(&mut version) }
        .result()
        .context("read NVIDIA CUDA driver version")?;
    u32::try_from(version).context("invalid CUDA driver version")
}

#[cfg(feature = "cuda")]
fn profile_path(
    args: &DeviceCostsArgs,
    files: &[&Path],
    readings: &[DeviceReading],
    peer_routes: &[bool],
) -> Result<PathBuf> {
    let dir = match &args.dir {
        Some(dir) => dir.clone(),
        None => crate::prefix_cache::bucle_cache_dir()
            .context("set --device-costs-dir, XDG_CACHE_HOME or HOME for saved device costs")?
            .join("devices"),
    };
    let digest = key_from(files, readings, peer_routes)?;
    Ok(dir.join(format!("{}.{EXTENSION}", hex(&digest))))
}

#[cfg(feature = "cuda")]
fn key_from(files: &[&Path], readings: &[DeviceReading], peer_routes: &[bool]) -> Result<[u8; 32]> {
    let binary = crate::prefix_cache::binary_hash()?;
    let hashes = files
        .iter()
        .map(|file| {
            let mut hasher = Sha256::new();
            crate::prefix_cache::hash_file(&mut hasher, file)?;
            Ok(<[u8; 32]>::from(hasher.finalize()))
        })
        .collect::<Result<Vec<_>>>()?;
    let devices: Vec<_> = readings
        .iter()
        .map(|reading| reading.descriptor.clone())
        .collect();
    Ok(identity_key(
        &binary,
        &hashes,
        &devices,
        driver_version()?,
        peer_routes,
    ))
}

#[cfg(feature = "cuda")]
fn stored_costs_of(devices: &[bucle_engine::DeviceCosts]) -> Vec<StoredCosts> {
    devices
        .iter()
        .map(|costs| StoredCosts {
            experts: costs
                .experts
                .iter()
                .map(|expert| StoredExpertCosts {
                    format: expert.format.clone(),
                    prefill_ns_per_route: expert.prefill_ns_per_route,
                    decode_ns_per_hit: expert.decode_ns_per_hit,
                })
                .collect(),
            upload_ps_per_byte: costs.upload_ps_per_byte,
            peer_ps_per_byte: costs.peer_ps_per_byte,
        })
        .collect()
}

#[cfg(feature = "cuda")]
fn stored_profile(
    readings: Option<&[DeviceReading]>,
    devices: &[bucle_engine::DeviceCosts],
    host: &bucle_engine::HostCosts,
) -> Result<StoredProfile> {
    let free_vram: Vec<u64> = match readings {
        Some(readings) => {
            ensure!(
                readings.len() == devices.len(),
                "measured {} CUDA devices but read {}",
                devices.len(),
                readings.len()
            );
            readings.iter().map(|reading| reading.free_vram).collect()
        }
        None => vec![0; devices.len()],
    };
    Ok(StoredProfile {
        version: VERSION,
        devices: stored_costs_of(devices)
            .into_iter()
            .zip(free_vram)
            .map(|(costs, free_vram)| StoredDevice { costs, free_vram })
            .collect(),
        host: StoredHost {
            cpu_ns_per_route: host.cpu_ns_per_route,
        },
    })
}

#[cfg(feature = "cuda")]
fn stored_costs(profile: &StoredProfile) -> Vec<bucle_engine::DeviceCosts> {
    profile
        .devices
        .iter()
        .map(|device| bucle_engine::DeviceCosts {
            experts: device
                .costs
                .experts
                .iter()
                .map(|expert| bucle_engine::ExpertCosts {
                    format: expert.format.clone(),
                    prefill_ns_per_route: expert.prefill_ns_per_route,
                    decode_ns_per_hit: expert.decode_ns_per_hit,
                })
                .collect(),
            upload_ps_per_byte: device.costs.upload_ps_per_byte,
            peer_ps_per_byte: device.costs.peer_ps_per_byte,
        })
        .collect()
}

#[cfg(feature = "cuda")]
fn bandwidth(ps_per_byte: u64) -> String {
    let bytes_per_ns = 1_000.0 / ps_per_byte.max(1) as f64;
    format!("{bytes_per_ns:.1} GB/s")
}

#[cfg(feature = "cuda")]
fn print_line(
    source: &str,
    devices: &[bucle_engine::DeviceCosts],
    host: Option<&bucle_engine::HostCosts>,
) {
    let mut segments = Vec::with_capacity(devices.len() + 1);
    for (ordinal, costs) in devices.iter().enumerate() {
        let mut segment = format!("GPU {ordinal}");
        for expert in &costs.experts {
            segment.push_str(&format!(
                " {} prefill {} ns/route, decode {} ns/hit,",
                expert.format, expert.prefill_ns_per_route, expert.decode_ns_per_hit
            ));
        }
        segment.push_str(&format!(" upload {}", bandwidth(costs.upload_ps_per_byte)));
        if let Some(peer) = costs.peer_ps_per_byte {
            segment.push_str(&format!(", peer {}", bandwidth(peer)));
        }
        segments.push(segment);
    }
    if let Some(host) = host {
        segments.push(format!("CPU {} ns/route", host.cpu_ns_per_route));
    }
    eprintln!("Device costs ({source}): {}", segments.join("; "));
}

#[cfg(feature = "cuda")]
fn print_estimated(state: &bucle_engine::cuda::CudaState<'_>) {
    print_line("estimated", &state.estimated_costs(), None);
}

fn select_profile(
    mode: DeviceCostsMode,
    pinned: bool,
    path: &Path,
    devices: usize,
    readings: &[DeviceReading],
) -> Option<StoredProfile> {
    if mode == DeviceCostsMode::Measure {
        return None;
    }
    let profile = load_profile(path, devices)?;
    if !pinned {
        let free_vram: Vec<u64> = readings.iter().map(|reading| reading.free_vram).collect();
        if !profile.matches_free_vram(&free_vram) {
            return None;
        }
    }
    Some(profile)
}

#[cfg(feature = "cuda")]
pub fn resolve(
    args: &DeviceCostsArgs,
    state: &mut bucle_engine::cuda::CudaState<'_>,
    model: &bucle_engine::Model,
    files: &[&Path],
    readings: Option<&[DeviceReading]>,
) {
    resolve_applied(args, state, model, files, readings);
}

#[cfg(feature = "cuda")]
pub(crate) fn resolve_applied(
    args: &DeviceCostsArgs,
    state: &mut bucle_engine::cuda::CudaState<'_>,
    model: &bucle_engine::Model,
    files: &[&Path],
    readings: Option<&[DeviceReading]>,
) -> Vec<StoredCosts> {
    if args.mode == DeviceCostsMode::Estimate {
        print_estimated(state);
        return stored_costs_of(&state.estimated_costs());
    }
    let pinned = args.file.as_deref();
    let target = match pinned {
        Some(path) => Some(path.to_path_buf()),
        None => match readings {
            Some(readings) => {
                let peer_routes = state.peer_routes();
                match profile_path(args, files, readings, &peer_routes) {
                    Ok(path) => Some(path),
                    Err(error) => {
                        eprintln!(
                            "warning: could not resolve the device cost profile: {error:#}; \
                             measuring without a saved profile"
                        );
                        None
                    }
                }
            }
            None => None,
        },
    };
    let device_count = state.estimated_costs().len();
    if let Some(path) = &target {
        let readings = readings.unwrap_or_default();
        if let Some(profile) =
            select_profile(args.mode, pinned.is_some(), path, device_count, readings)
        {
            let devices = stored_costs(&profile);
            let source = if pinned.is_some() { "pinned" } else { "stored" };
            match state.apply_costs(&devices) {
                Ok(()) => {
                    let host = bucle_engine::HostCosts {
                        cpu_ns_per_route: profile.host.cpu_ns_per_route,
                    };
                    print_line(source, &devices, Some(&host));
                    return stored_costs_of(&devices);
                }
                Err(error) => {
                    eprintln!(
                        "warning: could not apply {source} device costs: {error:#}; measuring \
                         again"
                    );
                }
            }
        }
    }
    let start = std::time::Instant::now();
    match state.measure_costs(model) {
        Ok((devices, host)) => {
            let elapsed = start.elapsed().as_secs_f64();
            if let Err(error) = state.apply_costs(&devices) {
                eprintln!(
                    "warning: could not apply measured device costs: {error:#}; using estimates"
                );
                print_estimated(state);
                return stored_costs_of(&state.estimated_costs());
            }
            let saved = match &target {
                Some(path) => match stored_profile(readings, &devices, &host)
                    .and_then(|profile| write_profile(path, &profile))
                {
                    Ok(()) => true,
                    Err(error) => {
                        eprintln!(
                            "warning: could not save device costs to {}: {error:#}",
                            path.display()
                        );
                        false
                    }
                },
                None => false,
            };
            let source = if saved {
                format!("measured in {elapsed:.1} s, saved")
            } else {
                format!("measured in {elapsed:.1} s")
            };
            print_line(&source, &devices, Some(&host));
            stored_costs_of(&devices)
        }
        Err(error) => {
            eprintln!("warning: could not measure device costs: {error:#}; using estimates");
            print_estimated(state);
            stored_costs_of(&state.estimated_costs())
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        path::Path,
        sync::atomic::{AtomicU64, Ordering},
    };

    use clap::Parser;

    use super::*;

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "bucle-device-costs-{name}-{}-{}",
                std::process::id(),
                NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
            ));
            if path.exists() {
                fs::remove_dir_all(&path).expect("remove stale temp dir");
            }
            fs::create_dir_all(&path).expect("create temp dir");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            if let Err(error) = fs::remove_dir_all(&self.0) {
                eprintln!("warning: could not remove {}: {error}", self.0.display());
            }
        }
    }

    #[derive(Parser)]
    struct TestCli {
        #[command(flatten)]
        costs: DeviceCostsArgs,
    }

    fn descriptor(name: &str, pci_bus_id: &str, total_vram: u64) -> DeviceDescriptor {
        DeviceDescriptor {
            name: name.to_owned(),
            pci_bus_id: pci_bus_id.to_owned(),
            total_vram,
        }
    }

    fn reading(free_vram: u64) -> DeviceReading {
        DeviceReading {
            descriptor: descriptor("GTX 1080", "00000000:01:00.0", 8 << 30),
            free_vram,
        }
    }

    fn sample_experts(prefill: u64, decode: u64) -> Vec<StoredExpertCosts> {
        vec![
            StoredExpertCosts {
                format: "NVFP4/NVFP4".to_owned(),
                prefill_ns_per_route: prefill,
                decode_ns_per_hit: decode,
            },
            StoredExpertCosts {
                format: "Q8_0/Q8_0".to_owned(),
                prefill_ns_per_route: prefill + 100,
                decode_ns_per_hit: decode + 100,
            },
        ]
    }

    fn sample_profile(prefill: u64, free_vram: [u64; 2]) -> StoredProfile {
        StoredProfile {
            version: VERSION,
            devices: vec![
                StoredDevice {
                    costs: StoredCosts {
                        experts: sample_experts(prefill, 41_000),
                        upload_ps_per_byte: 164,
                        peer_ps_per_byte: None,
                    },
                    free_vram: free_vram[0],
                },
                StoredDevice {
                    costs: StoredCosts {
                        experts: sample_experts(prefill + 32, 40_800),
                        upload_ps_per_byte: 167,
                        peer_ps_per_byte: Some(192),
                    },
                    free_vram: free_vram[1],
                },
            ],
            host: StoredHost {
                cpu_ns_per_route: 210_000,
            },
        }
    }

    fn names(dir: &Path) -> Vec<String> {
        let mut names: Vec<_> = fs::read_dir(dir)
            .expect("read temp dir")
            .map(|entry| {
                entry
                    .expect("temp dir entry")
                    .file_name()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        names.sort();
        names
    }

    #[test]
    fn device_cost_flags_parse() {
        let default = TestCli::parse_from(["bucle"]);
        assert_eq!(default.costs.mode, DeviceCostsMode::Auto);
        assert!(default.costs.dir.is_none());
        assert!(default.costs.file.is_none());

        let measure = TestCli::parse_from([
            "bucle",
            "--device-costs",
            "measure",
            "--device-costs-dir",
            "costs",
        ]);
        assert_eq!(measure.costs.mode, DeviceCostsMode::Measure);
        assert_eq!(measure.costs.dir.as_deref(), Some(Path::new("costs")));

        let pinned = TestCli::parse_from(["bucle", "--device-costs-file", "profile.json"]);
        assert_eq!(
            pinned.costs.file.as_deref(),
            Some(Path::new("profile.json"))
        );
        assert!(pinned.costs.dir.is_none());
        assert!(
            TestCli::try_parse_from([
                "bucle",
                "--device-costs-dir",
                "costs",
                "--device-costs-file",
                "profile.json",
            ])
            .is_err()
        );

        let estimate = TestCli::parse_from([
            "bucle",
            "--device-costs",
            "estimate",
            "--device-costs-file",
            "profile.json",
        ]);
        assert_eq!(estimate.costs.mode, DeviceCostsMode::Estimate);
        assert!(TestCli::try_parse_from(["bucle", "--device-costs", "nope"]).is_err());
    }

    #[test]
    fn key_changes_with_every_input() {
        let binary = [1u8; 32];
        let files = [[2u8; 32]];
        let devices = [descriptor("GTX 1080", "00000000:01:00.0", 8 << 30)];
        let routes = [true];
        let base = identity_key(&binary, &files, &devices, 12_090, &routes);
        assert_eq!(
            base,
            identity_key(&binary, &files, &devices, 12_090, &routes)
        );
        let cases = [
            identity_key(&[9u8; 32], &files, &devices, 12_090, &routes),
            identity_key(&binary, &[[3u8; 32]], &devices, 12_090, &routes),
            identity_key(&binary, &[[2u8; 32], [4u8; 32]], &devices, 12_090, &routes),
            identity_key(
                &binary,
                &files,
                &[descriptor("GTX 1080 Ti", "00000000:01:00.0", 8 << 30)],
                12_090,
                &routes,
            ),
            identity_key(
                &binary,
                &files,
                &[descriptor("GTX 1080", "00000000:02:00.0", 8 << 30)],
                12_090,
                &routes,
            ),
            identity_key(
                &binary,
                &files,
                &[descriptor("GTX 1080", "00000000:01:00.0", 11 << 30)],
                12_090,
                &routes,
            ),
            identity_key(&binary, &files, &devices, 12_100, &routes),
            identity_key(&binary, &files, &devices, 12_090, &[false]),
            identity_key(&binary, &files, &devices, 12_090, &[true, false]),
            identity_key(&binary, &files, &devices, 12_090, &[]),
        ];
        for candidate in cases {
            assert_ne!(candidate, base);
        }
    }

    #[test]
    fn pinned_profile_is_used_when_valid_and_ignores_free_vram() {
        let dir = TempDir::new("pinned-valid");
        let path = dir.path().join("profile.json");
        let profile = sample_profile(4_870, [1 << 30, 1 << 30]);
        write_profile(&path, &profile).expect("write pinned profile");
        let readings = [reading(8 << 30), reading(8 << 30)];
        assert_eq!(
            select_profile(DeviceCostsMode::Auto, true, &path, 2, &readings),
            Some(profile.clone())
        );
        assert_eq!(
            select_profile(DeviceCostsMode::Auto, false, &path, 2, &readings),
            None
        );
        assert_eq!(
            select_profile(DeviceCostsMode::Measure, true, &path, 2, &readings),
            None
        );
    }

    #[test]
    fn missing_or_invalid_pinned_profiles_are_measured_again() {
        let dir = TempDir::new("pinned-invalid");
        let path = dir.path().join("profile.json");
        let readings = [reading(4 << 30), reading(3 << 30)];
        assert!(select_profile(DeviceCostsMode::Auto, true, &path, 2, &readings).is_none());

        fs::write(&path, b"{not json").expect("write corrupt profile");
        assert!(select_profile(DeviceCostsMode::Auto, true, &path, 2, &readings).is_none());

        let mut wrong = sample_profile(4_870, [4 << 30, 3 << 30]);
        wrong.version = 3;
        write_profile(&path, &wrong).expect("write wrong version");
        assert!(select_profile(DeviceCostsMode::Auto, true, &path, 2, &readings).is_none());

        let mut zero = sample_profile(4_870, [4 << 30, 3 << 30]);
        zero.devices[0].costs.experts[0].prefill_ns_per_route = 0;
        write_profile(&path, &zero).expect("write zero cost");
        assert!(select_profile(DeviceCostsMode::Auto, true, &path, 2, &readings).is_none());

        let valid = sample_profile(4_870, [4 << 30, 3 << 30]);
        write_profile(&path, &valid).expect("write valid profile");
        assert_eq!(
            select_profile(DeviceCostsMode::Auto, true, &path, 2, &readings),
            Some(valid)
        );
    }

    #[test]
    fn auto_profile_uses_the_free_vram_readings_it_is_given() {
        let dir = TempDir::new("auto-readings");
        let path = dir.path().join("profile.json");
        let stored = [4 << 30, 3 << 30];
        let profile = sample_profile(4_870, stored);
        write_profile(&path, &profile).expect("write profile");
        let matching = [reading(stored[0]), reading(stored[1])];
        assert_eq!(
            select_profile(DeviceCostsMode::Auto, false, &path, 2, &matching),
            Some(profile.clone())
        );
        let near = [reading(stored[0] + FREE_VRAM_TOLERANCE), reading(stored[1])];
        assert_eq!(
            select_profile(DeviceCostsMode::Auto, false, &path, 2, &near),
            Some(profile)
        );
        let moved = [
            reading(stored[0] + FREE_VRAM_TOLERANCE + 1),
            reading(stored[1]),
        ];
        assert!(select_profile(DeviceCostsMode::Auto, false, &path, 2, &moved).is_none());
    }

    #[test]
    fn free_vram_tolerance_accepts_512_mib_and_rejects_more() {
        let stored = [4 << 30, 8 << 30];
        assert!(free_vram_matches(&stored, &stored));
        assert!(free_vram_matches(
            &stored,
            &[
                stored[0] + FREE_VRAM_TOLERANCE,
                stored[1] - FREE_VRAM_TOLERANCE
            ]
        ));
        assert!(!free_vram_matches(
            &stored,
            &[stored[0] - FREE_VRAM_TOLERANCE - 1, stored[1]]
        ));
        assert!(!free_vram_matches(
            &stored,
            &[stored[0], stored[1] + FREE_VRAM_TOLERANCE + 1]
        ));
        assert!(!free_vram_matches(&stored, &stored[..1]));

        let profile = sample_profile(4_870, stored);
        assert!(profile.matches_free_vram(&stored));
        assert!(!profile.matches_free_vram(&[stored[0] + FREE_VRAM_TOLERANCE + 1, stored[1]]));
    }

    #[test]
    fn profile_json_round_trips() {
        let profile = sample_profile(4_870, [4 << 30, 3 << 30]);
        let text = serde_json::to_vec(&profile).expect("serialize profile");
        let parsed: StoredProfile = serde_json::from_slice(&text).expect("parse profile");
        assert_eq!(parsed, profile);
        parsed.validate(2).expect("valid profile");
        let value: serde_json::Value = serde_json::from_slice(&text).expect("parse JSON value");
        assert_eq!(
            value.get("version").and_then(serde_json::Value::as_u64),
            Some(2)
        );
        assert!(
            value
                .get("devices")
                .and_then(serde_json::Value::as_array)
                .is_some_and(|devices| devices.iter().all(|device| {
                    device.get("free_vram").is_some()
                        && device
                            .get("experts")
                            .and_then(serde_json::Value::as_array)
                            .is_some_and(|experts| experts.len() == 2)
                }))
        );
    }

    #[test]
    fn expert_format_lists_must_be_present_distinct_and_nonzero() {
        let valid = sample_profile(4_870, [4 << 30, 3 << 30]);
        valid.validate(2).expect("two expert formats are valid");
        assert_eq!(valid.devices[0].costs.experts.len(), 2);

        let mut empty = sample_profile(4_870, [4 << 30, 3 << 30]);
        empty.devices[0].costs.experts.clear();
        assert!(empty.validate(2).is_err());

        let mut duplicate = sample_profile(4_870, [4 << 30, 3 << 30]);
        duplicate.devices[1].costs.experts[1].format = "NVFP4/NVFP4".to_owned();
        assert!(duplicate.validate(2).is_err());

        let mut zero = sample_profile(4_870, [4 << 30, 3 << 30]);
        zero.devices[0].costs.experts[1].decode_ns_per_hit = 0;
        assert!(zero.validate(2).is_err());
    }

    #[test]
    fn corrupt_and_wrong_version_profiles_are_ignored() {
        let dir = TempDir::new("invalid");
        let path = dir.path().join("profile.json");
        assert!(load_profile(&path, 2).is_none());

        fs::write(&path, b"{not json").expect("write corrupt profile");
        assert!(load_profile(&path, 2).is_none());

        let mut wrong = sample_profile(4_870, [4 << 30, 3 << 30]);
        wrong.version = 3;
        fs::write(
            &path,
            serde_json::to_vec(&wrong).expect("serialize profile"),
        )
        .expect("write wrong version");
        assert!(load_profile(&path, 2).is_none());

        let mut zero = sample_profile(4_870, [4 << 30, 3 << 30]);
        zero.devices[1].costs.experts[1].decode_ns_per_hit = 0;
        fs::write(&path, serde_json::to_vec(&zero).expect("serialize profile"))
            .expect("write zero cost");
        assert!(load_profile(&path, 2).is_none());

        let valid = sample_profile(4_870, [4 << 30, 3 << 30]);
        fs::write(
            &path,
            serde_json::to_vec(&valid).expect("serialize profile"),
        )
        .expect("write valid profile");
        assert!(load_profile(&path, 1).is_none());
        assert_eq!(load_profile(&path, 2), Some(valid));
    }

    #[test]
    fn device_cost_profiles_change_the_prefix_identity() {
        let profile = sample_profile(4_870, [4 << 30, 3 << 30]);
        let costs = |profile: &StoredProfile| -> Vec<StoredCosts> {
            profile
                .devices
                .iter()
                .map(|device| device.costs.clone())
                .collect()
        };
        let base = costs(&profile);
        assert_eq!(
            costs_identity(&base),
            costs_identity(&costs(&profile.clone()))
        );

        let mut prefill = profile.clone();
        prefill.devices[0].costs.experts[0].prefill_ns_per_route += 1;
        let mut decode = profile.clone();
        decode.devices[1].costs.experts[1].decode_ns_per_hit += 1;
        let mut upload = profile.clone();
        upload.devices[0].costs.upload_ps_per_byte += 1;
        let mut peer = profile.clone();
        peer.devices[1].costs.peer_ps_per_byte = Some(1_000);
        let mut format = profile.clone();
        format.devices[0].costs.experts[0].format = "Q4_0/Q4_0".to_owned();
        let mut missing = profile.clone();
        missing.devices.pop();
        for variant in [prefill, decode, upload, peer, format, missing] {
            assert_ne!(costs_identity(&base), costs_identity(&costs(&variant)));
        }
    }

    #[test]
    fn atomic_write_leaves_no_temporary_file() {
        let dir = TempDir::new("atomic");
        let name = format!("{}.{EXTENSION}", hex(&[0xab; 32]));
        let path = dir.path().join(&name);
        let profile = sample_profile(4_870, [4 << 30, 3 << 30]);
        write_profile(&path, &profile).expect("write profile");
        assert_eq!(load_profile(&path, 2), Some(profile.clone()));
        assert_eq!(names(dir.path()), [name.as_str()]);

        let updated = sample_profile(5_000, [4 << 30, 2 << 30]);
        write_profile(&path, &updated).expect("overwrite profile");
        assert_eq!(load_profile(&path, 2), Some(updated));
        assert_eq!(names(dir.path()), [name.as_str()]);

        let blocked = dir.path().join("blocked.json");
        fs::create_dir(&blocked).expect("create blocking directory");
        assert!(write_profile(&blocked, &profile).is_err());
        let mut expected = ["blocked.json".to_owned(), name];
        expected.sort();
        assert_eq!(names(dir.path()), expected);
    }
}
