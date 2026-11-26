use anyhow::Result;

use super::{PrefillActivations, device::Device};

/// The CUDA devices for one state, in visible ordinal order with GPU 0 first.
/// Even an idle peer with a zero expert budget gets a context and a compute stream.
pub(super) struct Pool {
    // Keep ordinal 0 separate so primary access is infallible.
    primary: Device,
    // Index 0 here is ordinal 1.
    peers: Vec<Device>,
}

impl Pool {
    pub(super) fn new(
        device_count: usize,
        prefill_activations: PrefillActivations,
    ) -> Result<Self> {
        let open = |ordinal| {
            let mut device = Device::new(ordinal)?;
            device.prefill_activations = prefill_activations;
            Ok(device)
        };
        // The convenience constructor can omit the budget list, but still needs GPU 0.
        let primary = open(0)?;
        let peers = (1..device_count).map(open).collect::<Result<_>>()?;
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
            peer => self.peers.get(peer - 1),
        }
    }

    pub(super) fn peers(&self) -> impl ExactSizeIterator<Item = (usize, &Device)> {
        self.peers
            .iter()
            .enumerate()
            .map(|(index, device)| (index + 1, device))
    }
}
