use anyhow::Result;
use cudarc::driver::{CudaContext, result, sys};

use super::{PrefillActivations, device::Device};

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

impl Pool {
    pub(super) fn new(
        device_count: usize,
        prefill_activations: PrefillActivations,
    ) -> Result<Self> {
        let open = |ordinal| -> Result<Device> {
            let mut device = Device::new(ordinal)?;
            device.prefill_activations = prefill_activations;
            Ok(device)
        };
        // The convenience constructor can omit the budget list, but still needs GPU 0.
        let primary = open(0)?;
        let peers = (1..device_count)
            .map(|ordinal| {
                let device = open(ordinal)?;
                let access = PeerAccess::detect(primary.stream.context(), device.stream.context());
                Ok((device, access))
            })
            .collect::<Result<_>>()?;
        Ok(Self { primary, peers })
    }

    pub(super) fn primary(&self) -> &Device {
        &self.primary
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
