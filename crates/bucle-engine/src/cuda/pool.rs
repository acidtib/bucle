use std::{env, ffi::OsStr};

use anyhow::{Result, bail};
use cudarc::driver::{CudaContext, result, sys};

use super::{
    PrefillActivations,
    device::Device,
    profile::{DeviceCosts, fp32_lanes_per_sm},
};

const PEER_ACCESS_ENV: &str = "BUCLE_PEER_ACCESS";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PeerAccessMode {
    Auto,
    Host,
}

fn parse_peer_access(value: Option<&OsStr>) -> Result<PeerAccessMode> {
    match value {
        None => Ok(PeerAccessMode::Auto),
        Some(value) if value == "auto" => Ok(PeerAccessMode::Auto),
        Some(value) if value == "host" => Ok(PeerAccessMode::Host),
        Some(value) => {
            bail!("invalid {PEER_ACCESS_ENV} value {value:?}: expected \"auto\" or \"host\"")
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum PeerAccess {
    Direct,
    Host,
}

impl PeerAccess {
    fn detect(primary: &CudaContext, peer: &CudaContext) -> Self {
        if Self::can_access(primary, peer)
            && Self::can_access(peer, primary)
            && Self::enable(primary, peer).is_ok()
            && Self::enable(peer, primary).is_ok()
        {
            Self::Direct
        } else {
            Self::Host
        }
    }

    fn can_access(from: &CudaContext, to: &CudaContext) -> bool {
        let mut can_access = 0;
        // SAFETY: Both device handles are valid and the output is writable.
        let status = unsafe {
            sys::cuDeviceCanAccessPeer(&mut can_access, from.cu_device(), to.cu_device())
        };
        status == sys::CUresult::CUDA_SUCCESS && can_access != 0
    }

    fn enable(from: &CudaContext, to: &CudaContext) -> Result<(), result::DriverError> {
        from.bind_to_thread()?;
        // SAFETY: `from` is current, `to` is live, and CUDA reserves flags as zero.
        let status = unsafe { sys::cuCtxEnablePeerAccess(to.cu_ctx(), 0) };
        if status != sys::CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED {
            status.result()?;
        }
        // cudarc uses cuMemAllocAsync when supported. Its allocations need
        // access on the owner's memory pool as well as on the context.
        if to.has_async_alloc() {
            to.bind_to_thread()?;
            let access = sys::CUmemAccessDesc {
                location: sys::CUmemLocation {
                    type_: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
                    id: from.cu_device(),
                },
                flags: sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
            };
            // SAFETY: The owner device is live and the descriptor names a live
            // device with peer capability. CUDA reads exactly one descriptor.
            unsafe {
                let pool = result::device::get_mem_pool(to.cu_device())?;
                sys::cuMemPoolSetAccess(pool, &access, 1).result()?;
            }
        }
        Ok(())
    }
}

/// The CUDA devices for one state, in visible ordinal order with GPU 0 first.
/// Even an idle peer with a zero expert budget gets a context and a compute stream.
pub(super) struct Pool {
    // Keep ordinal 0 separate so primary access is infallible.
    primary: Device,
    // Index 0 here is ordinal 1.
    peers: Vec<(Device, PeerAccess)>,
}

fn report(ordinal: usize, device: &Device) {
    let profile = &device.profile;
    let tuning = &device.tuning;
    let (major, minor) = profile.compute_capability;
    let sm_count = profile.sm_count;
    let lanes = fp32_lanes_per_sm(profile.compute_capability);
    let clock = match profile.clock_khz {
        Some(clock_khz) => format!(" at {} MHz", clock_khz / 1_000),
        None => ", clock unknown".to_owned(),
    };
    let link = profile.link.map_or_else(
        || "PCIe link unknown".to_owned(),
        |link| {
            format!(
                "PCIe {}.{} GT/s x{}",
                link.mega_transfers / 1_000,
                link.mega_transfers % 1_000 / 100,
                link.lanes
            )
        },
    );
    eprintln!(
        "GPU {ordinal}: sm_{major}{minor}, {sm_count} SMs x {lanes} lanes{clock}, {link}; full-attention launch budget {} pairs, expert route {} ns, dense {} ns and attention {} ns per token visit, upload {} ps/byte",
        tuning.full_prefill_pair_budget,
        tuning.gpu_ns_per_route,
        tuning.dense_ns_per_token_visit,
        tuning.attention_ns_per_token_visit,
        tuning.upload_ps_per_byte,
    );
}

impl Pool {
    pub(super) fn new(
        device_count: usize,
        prefill_activations: PrefillActivations,
    ) -> Result<Self> {
        let mode = parse_peer_access(env::var_os(PEER_ACCESS_ENV).as_deref())?;
        let open = |ordinal| -> Result<Device> {
            let mut device = Device::new(ordinal)?;
            device.prefill_activations = prefill_activations;
            report(ordinal, &device);
            Ok(device)
        };
        // The convenience constructor can omit the budget list, but still needs GPU 0.
        let primary = open(0)?;
        let peers = (1..device_count)
            .map(|ordinal| {
                let device = open(ordinal)?;
                let (access, reason) = match mode {
                    PeerAccessMode::Auto => (
                        PeerAccess::detect(primary.stream.context(), device.stream.context()),
                        "detected",
                    ),
                    PeerAccessMode::Host => (PeerAccess::Host, "forced"),
                };
                if matches!(access, PeerAccess::Host) {
                    eprintln!("warning: GPU {ordinal} peer copies use the host route ({reason})");
                }
                Ok((device, access))
            })
            .collect::<Result<_>>()?;
        Ok(Self { primary, peers })
    }

    pub(super) fn primary(&self) -> &Device {
        &self.primary
    }

    pub(super) fn devices(&self) -> impl Iterator<Item = &Device> {
        std::iter::once(self.primary()).chain(self.peers().map(|(_, device)| device))
    }

    pub(super) fn set_costs(&mut self, costs: &[DeviceCosts]) {
        let devices = std::iter::once(&mut self.primary)
            .chain(self.peers.iter_mut().map(|(device, _)| device));
        for (device, cost) in devices.zip(costs) {
            device.tuning.set_costs(cost);
        }
    }

    pub(super) fn len(&self) -> usize {
        1 + self.peers.len()
    }

    pub(super) fn get(&self, ordinal: usize) -> Option<&Device> {
        match ordinal {
            0 => Some(self.primary()),
            peer => self.peers.get(peer - 1).map(|(device, _)| device),
        }
    }

    pub(super) fn peers(&self) -> impl ExactSizeIterator<Item = (usize, &Device)> {
        self.decode_peers()
            .map(|(ordinal, device, _)| (ordinal, device))
    }

    pub(super) fn decode_peers(
        &self,
    ) -> impl ExactSizeIterator<Item = (usize, &Device, PeerAccess)> {
        self.peers
            .iter()
            .enumerate()
            .map(|(index, (device, access))| (index + 1, device, *access))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_peer_access_mode() {
        assert_eq!(parse_peer_access(None).unwrap(), PeerAccessMode::Auto);
        assert_eq!(
            parse_peer_access(Some(OsStr::new("auto"))).unwrap(),
            PeerAccessMode::Auto
        );
        assert_eq!(
            parse_peer_access(Some(OsStr::new("host"))).unwrap(),
            PeerAccessMode::Host
        );
        assert_eq!(
            parse_peer_access(Some(OsStr::new("direct")))
                .unwrap_err()
                .to_string(),
            "invalid BUCLE_PEER_ACCESS value \"direct\": expected \"auto\" or \"host\""
        );
    }
}
