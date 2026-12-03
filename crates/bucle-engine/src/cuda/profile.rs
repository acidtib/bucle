use std::{fs, path::Path};

use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaContext, sys::CUdevice_attribute};

use super::ExpertFormat;

const SYSFS_PCI: &str = "/sys/bus/pci/devices";
const REFERENCE_SMS: u128 = 20;
const REFERENCE_LANES_PER_SM: u128 = 128;
const REFERENCE_CLOCK_KHZ: u32 = 1_835_000;
const REFERENCE_COMPUTE: u128 =
    REFERENCE_SMS * REFERENCE_LANES_PER_SM * (REFERENCE_CLOCK_KHZ as u128);
const REFERENCE_PAIR_BUDGET: u128 = 1 << 25;
const REFERENCE_LINK_BYTES_PER_NS: u64 = 6;
const REFERENCE_LINK_PS_PER_BYTE: u64 = 1_000u64.div_ceil(REFERENCE_LINK_BYTES_PER_NS);

#[derive(Clone, Debug, PartialEq)]
pub struct DeviceCosts {
    pub experts: Vec<ExpertCosts>,
    pub upload_ps_per_byte: u64,
    pub peer_ps_per_byte: Option<u64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ExpertCosts {
    pub format: String,
    pub prefill_ns_per_route: u64,
    pub decode_ns_per_hit: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HostCosts {
    pub cpu_ns_per_route: u64,
}

pub(super) fn validate_costs(
    devices: &[DeviceCosts],
    count: usize,
    formats: &[ExpertFormat],
) -> Result<()> {
    ensure!(
        devices.len() == count,
        "expected costs for {count} CUDA devices, got {}",
        devices.len()
    );
    for (ordinal, costs) in devices.iter().enumerate() {
        ensure!(
            costs.experts.len() == formats.len(),
            "CUDA device {ordinal} needs costs for {} expert formats, got {}",
            formats.len(),
            costs.experts.len()
        );
        for (expert, format) in costs.experts.iter().zip(formats) {
            ensure!(
                expert.format == format.format,
                "CUDA device {ordinal} expert format {} does not match the model's {}",
                expert.format,
                format.format
            );
            ensure!(
                expert.prefill_ns_per_route != 0 && expert.decode_ns_per_hit != 0,
                "CUDA device {ordinal} costs for expert format {} must be nonzero",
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DeviceProfile {
    pub(super) sm_count: u32,
    pub(super) compute_capability: (u32, u32),
    pub(super) clock_khz: Option<u32>,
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
    pub(super) gpu_ns_per_route: u64,
    pub(super) decode_ns_per_hit: u64,
    pub(super) dense_ns_per_token_visit: usize,
    pub(super) attention_ns_per_token_visit: usize,
    pub(super) upload_ps_per_byte: u64,
    pub(super) peer_ps_per_byte: u64,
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
            decode_ns_per_hit: 5_000,
            dense_ns_per_token_visit: 32_000,
            attention_ns_per_token_visit: 16_000,
            upload_ps_per_byte: REFERENCE_LINK_PS_PER_BYTE,
            peer_ps_per_byte: REFERENCE_LINK_PS_PER_BYTE,
        }
    }

    pub(super) fn derive(profile: &DeviceProfile) -> Self {
        let clock_khz = profile.clock_khz.unwrap_or(REFERENCE_CLOCK_KHZ);
        let lanes = u128::from(fp32_lanes_per_sm(profile.compute_capability));
        let compute = (u128::from(profile.sm_count) * lanes * u128::from(clock_khz)).max(1);
        let reference = Tuning::reference();
        let gpu_ns_per_route = scale_ns(reference.gpu_ns_per_route.into(), compute);
        let upload_ps_per_byte = 1_000u64.div_ceil(link_bytes_per_ns(profile.link));
        Self {
            full_prefill_pair_budget: saturating_u64(
                REFERENCE_PAIR_BUDGET * compute / REFERENCE_COMPUTE,
            )
            .max(1),
            gpu_ns_per_route: saturating_u64(gpu_ns_per_route),
            decode_ns_per_hit: saturating_u64(gpu_ns_per_route),
            dense_ns_per_token_visit: saturating_usize(scale_ns(
                reference.dense_ns_per_token_visit as u128,
                compute,
            )),
            attention_ns_per_token_visit: saturating_usize(scale_ns(
                reference.attention_ns_per_token_visit as u128,
                compute,
            )),
            upload_ps_per_byte,
            peer_ps_per_byte: upload_ps_per_byte,
        }
    }

    pub(super) fn costs(self, ordinal: usize, formats: &[ExpertFormat]) -> DeviceCosts {
        DeviceCosts {
            experts: formats
                .iter()
                .map(|format| ExpertCosts {
                    format: format.format.clone(),
                    prefill_ns_per_route: self.gpu_ns_per_route,
                    decode_ns_per_hit: self.decode_ns_per_hit,
                })
                .collect(),
            upload_ps_per_byte: self.upload_ps_per_byte,
            peer_ps_per_byte: (ordinal != 0).then_some(self.peer_ps_per_byte),
        }
    }

    pub(super) fn set_costs(&mut self, costs: &DeviceCosts) {
        self.upload_ps_per_byte = costs.upload_ps_per_byte;
        self.peer_ps_per_byte = costs.peer_ps_per_byte.unwrap_or_default();
    }
}

pub(super) fn fp32_lanes_per_sm(compute_capability: (u32, u32)) -> u32 {
    match compute_capability {
        (6, 0) | (7, _) | (8, 0) => 64,
        _ => 128,
    }
}

fn scale_ns(base: u128, compute: u128) -> u128 {
    (base * REFERENCE_COMPUTE).div_ceil(compute).max(1)
}

fn link_bytes_per_ns(link: Option<PcieLink>) -> u64 {
    let Some(link) = link else {
        return REFERENCE_LINK_BYTES_PER_NS;
    };
    let Some(per_lane) = link_per_lane(link.mega_transfers) else {
        return REFERENCE_LINK_BYTES_PER_NS;
    };
    saturating_u64(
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
            u32::try_from(value).with_context(|| format!("invalid {field} of {label}: {value}"))
        };
        let read_nonzero = |attribute, field| -> Result<u32> {
            let value = read(attribute, field)?;
            ensure!(value != 0, "{label} reports a zero {field}");
            Ok(value)
        };
        let sm_count = read_nonzero(
            CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            "SM count",
        )?;
        let compute_capability = (
            read_nonzero(
                CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                "compute capability major",
            )?,
            read(
                CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                "compute capability minor",
            )?,
        );
        let clock_khz = read(
            CUdevice_attribute::CU_DEVICE_ATTRIBUTE_CLOCK_RATE,
            "clock rate",
        )
        .ok()
        .filter(|&clock_khz| clock_khz != 0);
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
            compute_capability,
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

    fn profile(
        sm_count: u32,
        compute_capability: (u32, u32),
        clock_khz: Option<u32>,
        link: Option<PcieLink>,
    ) -> DeviceProfile {
        DeviceProfile {
            sm_count,
            compute_capability,
            clock_khz,
            link,
        }
    }

    fn link_tuning(mega_transfers: u32, lanes: u32) -> Tuning {
        Tuning::derive(&profile(
            20,
            (6, 1),
            Some(1_835_000),
            Some(PcieLink {
                mega_transfers,
                lanes,
            }),
        ))
    }

    fn sample_formats() -> Vec<ExpertFormat> {
        vec![
            ExpertFormat {
                format: "NVFP4/NVFP4".to_owned(),
                first_layer: 0,
            },
            ExpertFormat {
                format: "Q8_0/Q8_0".to_owned(),
                first_layer: 4,
            },
        ]
    }

    #[cfg(unix)]
    fn write(path: PathBuf, text: &str) {
        fs::write(path, text).expect("write link capability");
    }

    #[test]
    fn reference_profile_derives_reference_tuning() {
        let profile = profile(
            20,
            (6, 1),
            Some(1_835_000),
            Some(PcieLink {
                mega_transfers: 8_000,
                lanes: 8,
            }),
        );
        assert_eq!(Tuning::derive(&profile), Tuning::reference());
    }

    #[test]
    fn device_costs_export_and_replace_only_expert_and_copy_tuning() {
        let mut tuning = link_tuning(8_000, 8);
        let reference = tuning;
        let formats = sample_formats();
        assert_eq!(
            tuning.costs(0, &formats),
            DeviceCosts {
                experts: vec![
                    ExpertCosts {
                        format: "NVFP4/NVFP4".to_owned(),
                        prefill_ns_per_route: 5_000,
                        decode_ns_per_hit: 5_000,
                    },
                    ExpertCosts {
                        format: "Q8_0/Q8_0".to_owned(),
                        prefill_ns_per_route: 5_000,
                        decode_ns_per_hit: 5_000,
                    },
                ],
                upload_ps_per_byte: 167,
                peer_ps_per_byte: None,
            }
        );
        assert_eq!(tuning.costs(1, &formats).peer_ps_per_byte, Some(167));
        let updated = DeviceCosts {
            experts: vec![
                ExpertCosts {
                    format: "NVFP4/NVFP4".to_owned(),
                    prefill_ns_per_route: 123,
                    decode_ns_per_hit: 456,
                },
                ExpertCosts {
                    format: "Q8_0/Q8_0".to_owned(),
                    prefill_ns_per_route: 234,
                    decode_ns_per_hit: 567,
                },
            ],
            upload_ps_per_byte: 7,
            peer_ps_per_byte: Some(89),
        };
        tuning.set_costs(&updated);
        assert_eq!(tuning.gpu_ns_per_route, reference.gpu_ns_per_route);
        assert_eq!(tuning.decode_ns_per_hit, reference.decode_ns_per_hit);
        assert_eq!(tuning.upload_ps_per_byte, 7);
        assert_eq!(tuning.peer_ps_per_byte, 89);
        assert_eq!(
            tuning.full_prefill_pair_budget,
            reference.full_prefill_pair_budget
        );
        assert_eq!(
            tuning.dense_ns_per_token_visit,
            reference.dense_ns_per_token_visit
        );
        assert_eq!(
            tuning.attention_ns_per_token_visit,
            reference.attention_ns_per_token_visit
        );
    }

    #[test]
    fn device_cost_validation_rejects_missing_and_zero_costs() {
        let formats = sample_formats();
        let primary = Tuning::reference().costs(0, &formats);
        let peer = Tuning::reference().costs(1, &formats);
        assert!(validate_costs(&[primary.clone(), peer.clone()], 2, &formats).is_ok());
        assert!(validate_costs(std::slice::from_ref(&primary), 2, &formats).is_err());
        for costs in [
            DeviceCosts {
                experts: Vec::new(),
                ..peer.clone()
            },
            DeviceCosts {
                experts: vec![
                    ExpertCosts {
                        format: "Q8_0/Q8_0".to_owned(),
                        ..peer.experts[0].clone()
                    },
                    peer.experts[1].clone(),
                ],
                ..peer.clone()
            },
            DeviceCosts {
                experts: vec![
                    ExpertCosts {
                        prefill_ns_per_route: 0,
                        ..peer.experts[0].clone()
                    },
                    peer.experts[1].clone(),
                ],
                ..peer.clone()
            },
            DeviceCosts {
                experts: vec![
                    peer.experts[0].clone(),
                    ExpertCosts {
                        decode_ns_per_hit: 0,
                        ..peer.experts[1].clone()
                    },
                ],
                ..peer.clone()
            },
            DeviceCosts {
                upload_ps_per_byte: 0,
                ..peer.clone()
            },
            DeviceCosts {
                peer_ps_per_byte: Some(0),
                ..peer.clone()
            },
            DeviceCosts {
                peer_ps_per_byte: None,
                ..peer.clone()
            },
        ] {
            assert!(validate_costs(&[primary.clone(), costs], 2, &formats).is_err());
        }
        assert!(validate_costs(&[peer], 1, &formats).is_err());
    }

    #[test]
    fn tuning_scales_with_compute_capacity_without_reaching_zero() {
        let reference = Tuning::reference();
        let large = Tuning::derive(&profile(56, (6, 0), Some(1_480_000), None));
        assert_eq!(large.full_prefill_pair_budget, 37_888_165);
        assert_eq!(large.gpu_ns_per_route, 4_429);
        assert_eq!(large.dense_ns_per_token_visit, 28_340);
        assert_eq!(large.attention_ns_per_token_visit, 14_170);
        assert!(large.full_prefill_pair_budget > reference.full_prefill_pair_budget);
        assert!(large.full_prefill_pair_budget < 75_776_330);
        assert!(large.gpu_ns_per_route < reference.gpu_ns_per_route);
        assert!(large.gpu_ns_per_route > 2_215);
        assert!(large.dense_ns_per_token_visit > 14_170);
        assert!(large.attention_ns_per_token_visit > 7_085);
        assert_eq!(large.upload_ps_per_byte, reference.upload_ps_per_byte);

        let small = Tuning::derive(&profile(3, (6, 1), Some(1_468_000), None));
        assert_eq!(small.full_prefill_pair_budget, 4_026_531);
        assert_eq!(small.gpu_ns_per_route, 41_667);
        assert_eq!(small.dense_ns_per_token_visit, 266_667);
        assert_eq!(small.attention_ns_per_token_visit, 133_334);
        assert!(small.full_prefill_pair_budget < reference.full_prefill_pair_budget);
        assert!(small.gpu_ns_per_route > reference.gpu_ns_per_route);
        assert_eq!(small.upload_ps_per_byte, reference.upload_ps_per_byte);

        for tuning in [
            large,
            small,
            Tuning::derive(&profile(1, (6, 1), Some(1), None)),
        ] {
            assert!(tuning.full_prefill_pair_budget >= 1);
            assert!(tuning.gpu_ns_per_route >= 1);
            assert!(tuning.dense_ns_per_token_visit >= 1);
            assert!(tuning.attention_ns_per_token_visit >= 1);
            assert!(tuning.upload_ps_per_byte >= 1);
        }
    }

    #[test]
    fn fp32_lane_count_halves_sm_60_compute() {
        let sm_61 = Tuning::derive(&profile(56, (6, 1), Some(1_480_000), None));
        let sm_60 = Tuning::derive(&profile(56, (6, 0), Some(1_480_000), None));
        assert_eq!(sm_61.full_prefill_pair_budget, 75_776_330);
        assert_eq!(
            sm_60.full_prefill_pair_budget * 2,
            sm_61.full_prefill_pair_budget
        );
        assert_eq!(sm_61.gpu_ns_per_route, 2_215);
        assert_eq!(sm_60.gpu_ns_per_route, 4_429);
        assert_eq!(
            sm_60.dense_ns_per_token_visit,
            sm_61.dense_ns_per_token_visit * 2
        );
        assert_eq!(
            sm_60.attention_ns_per_token_visit,
            sm_61.attention_ns_per_token_visit * 2
        );
    }

    #[test]
    fn unknown_clock_uses_the_reference_clock() {
        assert_eq!(
            Tuning::derive(&profile(20, (6, 1), None, None)),
            Tuning::reference()
        );
        let unknown = Tuning::derive(&profile(56, (6, 0), None, None));
        let known = Tuning::derive(&profile(56, (6, 0), Some(1_835_000), None));
        assert_eq!(unknown, known);
        assert_eq!(unknown.full_prefill_pair_budget, 46_976_204);
    }

    #[test]
    fn fp32_lanes_per_sm_follows_the_compute_capability() {
        for compute_capability in [(6, 0), (7, 0), (7, 5), (8, 0)] {
            assert_eq!(fp32_lanes_per_sm(compute_capability), 64);
        }
        for compute_capability in [(6, 1), (6, 2), (8, 6), (8, 9), (9, 0), (12, 0)] {
            assert_eq!(fp32_lanes_per_sm(compute_capability), 128);
        }
    }

    #[test]
    fn link_bandwidth_scales_with_speed_and_width() {
        assert_eq!(link_tuning(8_000, 8).upload_ps_per_byte, 167);
        assert_eq!(link_tuning(8_000, 16).upload_ps_per_byte, 84);
        assert_eq!(link_tuning(2_500, 16).upload_ps_per_byte, 334);
        assert_eq!(link_tuning(16_000, 16).upload_ps_per_byte, 44);
        assert_eq!(link_tuning(7_000, 16).upload_ps_per_byte, 167);
        assert_eq!(link_tuning(8_000, 0).upload_ps_per_byte, 1_000);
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
