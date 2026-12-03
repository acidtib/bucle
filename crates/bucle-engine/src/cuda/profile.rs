use std::{fs, path::Path};

use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaContext, sys::CUdevice_attribute};

const SYSFS_PCI: &str = "/sys/bus/pci/devices";
const REFERENCE_SMS: u128 = 20;
const REFERENCE_CLOCK_KHZ: u128 = 1_835_000;
const REFERENCE_COMPUTE: u128 = REFERENCE_SMS * REFERENCE_CLOCK_KHZ;
const REFERENCE_PAIR_BUDGET: u128 = 1 << 25;
const REFERENCE_LINK_BYTES_PER_NS: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DeviceProfile {
    pub(super) sm_count: u32,
    pub(super) clock_khz: u32,
    pub(super) link: Option<PcieLink>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PcieLink {
    pub(super) mega_transfers: u32,
    pub(super) lanes: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Tuning {
    pub(super) full_prefill_pair_budget: u64,
    pub(super) gpu_ns_per_route: usize,
    pub(super) dense_ns_per_token_visit: usize,
    pub(super) attention_ns_per_token_visit: usize,
    pub(super) link_bytes_per_ns: usize,
}

impl Default for Tuning {
    fn default() -> Self {
        Self::reference()
    }
}

impl Tuning {
    pub(super) const fn reference() -> Self {
        Self {
            full_prefill_pair_budget: REFERENCE_PAIR_BUDGET as u64,
            gpu_ns_per_route: 5_000,
            dense_ns_per_token_visit: 32_000,
            attention_ns_per_token_visit: 16_000,
            link_bytes_per_ns: REFERENCE_LINK_BYTES_PER_NS,
        }
    }

    pub(super) fn derive(profile: &DeviceProfile) -> Self {
        let compute = (u128::from(profile.sm_count) * u128::from(profile.clock_khz)).max(1);
        let reference = Tuning::reference();
        Self {
            full_prefill_pair_budget: saturating_u64(
                REFERENCE_PAIR_BUDGET * compute / REFERENCE_COMPUTE,
            )
            .max(1),
            gpu_ns_per_route: scale_ns(reference.gpu_ns_per_route, compute),
            dense_ns_per_token_visit: scale_ns(reference.dense_ns_per_token_visit, compute),
            attention_ns_per_token_visit: scale_ns(reference.attention_ns_per_token_visit, compute),
            link_bytes_per_ns: link_bytes_per_ns(profile.link),
        }
    }
}

fn scale_ns(base: usize, compute: u128) -> usize {
    let scaled = (base as u128 * REFERENCE_COMPUTE).div_ceil(compute);
    saturating_usize(scaled).max(1)
}

fn link_bytes_per_ns(link: Option<PcieLink>) -> usize {
    let Some(link) = link else {
        return REFERENCE_LINK_BYTES_PER_NS;
    };
    let Some(per_lane) = link_per_lane(link.mega_transfers) else {
        return REFERENCE_LINK_BYTES_PER_NS;
    };
    saturating_usize(
        REFERENCE_LINK_BYTES_PER_NS as u128 * u128::from(link.lanes) * per_lane / (8 * 985),
    )
    .max(1)
}

fn link_per_lane(mega_transfers: u32) -> Option<u128> {
    match mega_transfers {
        2_500 => Some(250),
        5_000 => Some(500),
        8_000 => Some(985),
        16_000 => Some(1_969),
        32_000 => Some(3_938),
        _ => None,
    }
}

fn saturating_u64(value: u128) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

fn saturating_usize(value: u128) -> usize {
    usize::try_from(value).unwrap_or(usize::MAX)
}

impl DeviceProfile {
    pub(super) fn read(context: &CudaContext) -> Result<Self> {
        let ordinal = context.ordinal();
        let label = context.name().map_or_else(
            |_| format!("GPU {ordinal}"),
            |name| format!("GPU {ordinal} ({name})"),
        );
        let read = |attribute, field| -> Result<u32> {
            let value = context
                .attribute(attribute)
                .with_context(|| format!("could not read the {field} of {label}"))?;
            let value = u32::try_from(value)
                .with_context(|| format!("invalid {field} of {label}: {value}"))?;
            ensure!(value != 0, "{label} reports a zero {field}");
            Ok(value)
        };
        let sm_count = read(
            CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            "SM count",
        )?;
        let clock_khz = read(
            CUdevice_attribute::CU_DEVICE_ATTRIBUTE_CLOCK_RATE,
            "clock rate",
        )?;
        let link = (|| {
            let domain = context
                .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID)
                .ok()?;
            let bus = context
                .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PCI_BUS_ID)
                .ok()?;
            let device = context
                .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID)
                .ok()?;
            pci_link(domain, bus, device, Path::new(SYSFS_PCI))
        })();
        Ok(Self {
            sm_count,
            clock_khz,
            link,
        })
    }
}

fn pci_link(domain: i32, bus: i32, device: i32, root: &Path) -> Option<PcieLink> {
    let domain = u32::try_from(domain).ok()?;
    let bus = u32::try_from(bus).ok()?;
    let device = u32::try_from(device).ok()?;
    let path = root
        .join(format!("{domain:04x}:{bus:02x}:{device:02x}.0"))
        .canonicalize()
        .ok()?;
    let upstream = path.parent()?;
    let (speed, width) = link_capability(&path)?;
    let (upstream_speed, upstream_width) = link_capability(upstream)?;
    Some(PcieLink {
        mega_transfers: speed.min(upstream_speed),
        lanes: width.min(upstream_width),
    })
}

fn link_capability(path: &Path) -> Option<(u32, u32)> {
    let text = fs::read_to_string(path.join("max_link_speed")).ok()?;
    let mut fields = text.split_whitespace();
    let speed = fields.next()?;
    if fields.next()? != "GT/s" {
        return None;
    }
    let mega_transfers = match speed {
        "2.5" => 2_500,
        "5.0" => 5_000,
        "8.0" => 8_000,
        "16.0" => 16_000,
        "32.0" => 32_000,
        _ => return None,
    };
    let lanes = fs::read_to_string(path.join("max_link_width"))
        .ok()?
        .trim()
        .parse::<u32>()
        .ok()?;
    (lanes != 0).then_some((mega_transfers, lanes))
}

#[cfg(test)]
mod tests {
    #[cfg(unix)]
    use std::{
        env,
        path::PathBuf,
        process,
        sync::atomic::{AtomicU64, Ordering},
    };

    use super::*;

    #[cfg(unix)]
    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    #[cfg(unix)]
    struct TempDir(PathBuf);

    #[cfg(unix)]
    impl TempDir {
        fn new() -> Self {
            let path = env::temp_dir().join(format!(
                "bucle-profile-{}-{}",
                process::id(),
                NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&path).expect("create profile temp dir");
            Self(path.canonicalize().expect("canonicalize profile temp dir"))
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    #[cfg(unix)]
    impl Drop for TempDir {
        fn drop(&mut self) {
            if let Err(error) = fs::remove_dir_all(&self.0) {
                eprintln!("warning: could not remove {}: {error}", self.0.display());
            }
        }
    }

    fn profile(sm_count: u32, clock_khz: u32, link: Option<PcieLink>) -> DeviceProfile {
        DeviceProfile {
            sm_count,
            clock_khz,
            link,
        }
    }

    fn link_tuning(mega_transfers: u32, lanes: u32) -> Tuning {
        Tuning::derive(&profile(
            20,
            1_835_000,
            Some(PcieLink {
                mega_transfers,
                lanes,
            }),
        ))
    }

    #[cfg(unix)]
    fn write(path: PathBuf, text: &str) {
        fs::write(path, text).expect("write link capability");
    }

    #[test]
    fn reference_profile_derives_reference_tuning() {
        let profile = profile(
            20,
            1_835_000,
            Some(PcieLink {
                mega_transfers: 8_000,
                lanes: 8,
            }),
        );
        assert_eq!(Tuning::derive(&profile), Tuning::reference());
    }

    #[test]
    fn tuning_scales_with_compute_capacity_without_reaching_zero() {
        let reference = Tuning::reference();
        let large = Tuning::derive(&profile(56, 1_480_000, None));
        assert_eq!(large.full_prefill_pair_budget, 75_776_330);
        assert_eq!(large.gpu_ns_per_route, 2_215);
        assert_eq!(large.dense_ns_per_token_visit, 14_170);
        assert_eq!(large.attention_ns_per_token_visit, 7_085);
        assert!(large.full_prefill_pair_budget > reference.full_prefill_pair_budget);
        assert!(large.gpu_ns_per_route < reference.gpu_ns_per_route);
        assert_eq!(large.link_bytes_per_ns, reference.link_bytes_per_ns);

        let small = Tuning::derive(&profile(3, 1_468_000, None));
        assert_eq!(small.full_prefill_pair_budget, 4_026_531);
        assert_eq!(small.gpu_ns_per_route, 41_667);
        assert_eq!(small.dense_ns_per_token_visit, 266_667);
        assert_eq!(small.attention_ns_per_token_visit, 133_334);
        assert!(small.full_prefill_pair_budget < reference.full_prefill_pair_budget);
        assert!(small.gpu_ns_per_route > reference.gpu_ns_per_route);
        assert_eq!(small.link_bytes_per_ns, reference.link_bytes_per_ns);

        for tuning in [large, small, Tuning::derive(&profile(1, 1, None))] {
            assert!(tuning.full_prefill_pair_budget >= 1);
            assert!(tuning.gpu_ns_per_route >= 1);
            assert!(tuning.dense_ns_per_token_visit >= 1);
            assert!(tuning.attention_ns_per_token_visit >= 1);
            assert!(tuning.link_bytes_per_ns >= 1);
        }
    }

    #[test]
    fn link_bandwidth_scales_with_speed_and_width() {
        assert_eq!(link_tuning(8_000, 8).link_bytes_per_ns, 6);
        assert_eq!(link_tuning(8_000, 16).link_bytes_per_ns, 12);
        assert_eq!(link_tuning(2_500, 16).link_bytes_per_ns, 3);
        assert_eq!(link_tuning(16_000, 16).link_bytes_per_ns, 23);
        assert_eq!(link_tuning(7_000, 16).link_bytes_per_ns, 6);
        assert_eq!(link_tuning(8_000, 0).link_bytes_per_ns, 1);
    }

    #[cfg(unix)]
    #[test]
    fn reads_device_and_upstream_link_caps_from_sysfs() {
        let temp = TempDir::new();
        let root = temp.path();
        let device = root.join("0000:01:00.0");
        fs::create_dir_all(&device).expect("create device directory");
        write(device.join("max_link_speed"), "16.0 GT/s PCIe\n");
        write(device.join("max_link_width"), "16\n");
        write(root.join("max_link_speed"), "8.0 GT/s PCIe\n");
        write(root.join("max_link_width"), "8\n");
        assert_eq!(
            pci_link(0, 1, 0, root),
            Some(PcieLink {
                mega_transfers: 8_000,
                lanes: 8,
            })
        );
    }

    #[cfg(unix)]
    #[test]
    fn canonicalizes_the_device_path_before_reading_the_upstream_port() {
        use std::os::unix::fs::symlink;

        let temp = TempDir::new();
        let root = temp.path();
        let port = root.join("port");
        let device = port.join("0000:02:00.0");
        fs::create_dir_all(&device).expect("create device directory");
        write(device.join("max_link_speed"), "16.0 GT/s PCIe\n");
        write(device.join("max_link_width"), "16\n");
        write(port.join("max_link_speed"), "8.0 GT/s PCIe\n");
        write(port.join("max_link_width"), "8\n");
        symlink(&device, root.join("0000:02:00.0")).expect("link device into sysfs root");
        assert_eq!(
            pci_link(0, 2, 0, root),
            Some(PcieLink {
                mega_transfers: 8_000,
                lanes: 8,
            })
        );
    }

    #[cfg(unix)]
    #[test]
    fn missing_or_unknown_sysfs_caps_give_no_link() {
        let temp = TempDir::new();
        let root = temp.path();
        let device = root.join("0000:01:00.0");
        fs::create_dir_all(&device).expect("create device directory");
        assert_eq!(pci_link(0, 1, 0, root), None);

        write(device.join("max_link_speed"), "64.0 GT/s PCIe\n");
        write(device.join("max_link_width"), "16\n");
        write(root.join("max_link_speed"), "8.0 GT/s PCIe\n");
        write(root.join("max_link_width"), "8\n");
        assert_eq!(pci_link(0, 1, 0, root), None);
    }
}
