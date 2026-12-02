use anyhow::Result;
use cudarc::driver::{CudaEvent, sys::CUevent_flags};

use super::{
    DecodeHits, Device, ExpertBuffers, ExpertCache, ExpertWork, LayerWeights, PeerAttention, Pool,
    Slot,
};

#[derive(Default)]
pub(super) struct ExpertTiming {
    pub(super) download: f64,
    pub(super) download_wait: f64,
    pub(super) dispatch: f64,
    pub(super) projection_span: f64,
    pub(super) merge_workers: f64,
    pub(super) upload: f64,
    pub(super) idle: f64,
    pub(super) gpu_hits: f64,
    pub(super) hit_wait: f64,
    /// Host wait per peer device, indexed by CUDA device ordinal.
    pub(super) peer_hit_wait: Vec<f64>,
}

/// One visit's GPU timestamps, resolved after the forward pass: reading an event's
/// elapsed time waits for it, so resolving each visit at once stalled the host before
/// the next visit and slowed profiled decode by about a quarter.
pub(super) struct VisitEvents {
    pub(super) dense_begin: Option<CudaEvent>,
    pub(super) attention_begin: Option<CudaEvent>,
    pub(super) attention_end: Option<CudaEvent>,
    pub(super) transfer_begin: Option<CudaEvent>,
    pub(super) transfer_end: Option<CudaEvent>,
    pub(super) hit_begin: Option<CudaEvent>,
    pub(super) hit_end: Option<CudaEvent>,
    pub(super) upload_begin: Option<CudaEvent>,
    pub(super) upload_end: Option<CudaEvent>,
    pub(super) post_begin: Option<CudaEvent>,
    pub(super) dense_end: Option<CudaEvent>,
}

#[derive(Default)]
pub(super) struct Timing {
    pub(super) enabled: bool,
    pub(super) pending: Vec<VisitEvents>,
    pub(super) dense: f64,
    pub(super) attention: f64,
    pub(super) transfers: f64,
    pub(super) expert: f64,
    pub(super) expert_phases: ExpertTiming,
    pub(super) tokens: usize,
}

impl Timing {
    pub(super) fn event(&self, device: &Device) -> Result<Option<CudaEvent>> {
        self.enabled
            .then(|| {
                device
                    .stream
                    .record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))
            })
            .transpose()
            .map_err(Into::into)
    }

    pub(super) fn resolve(&mut self) -> Result<()> {
        for visit in std::mem::take(&mut self.pending) {
            let seconds = Self::seconds;
            self.dense += seconds(&visit.dense_begin, &visit.attention_begin)?
                + seconds(&visit.attention_end, &visit.transfer_begin)?
                + if visit.post_begin.is_some() {
                    seconds(&visit.post_begin, &visit.dense_end)?
                } else {
                    seconds(&visit.upload_end, &visit.dense_end)?
                };
            self.attention += seconds(&visit.attention_begin, &visit.attention_end)?;
            let download = seconds(&visit.transfer_begin, &visit.transfer_end)?;
            let upload = seconds(&visit.upload_begin, &visit.upload_end)?;
            self.transfers += download + upload;
            self.expert_phases.download += download;
            self.expert_phases.upload += upload;
            let hits = seconds(&visit.hit_begin, &visit.hit_end)?;
            self.expert_phases.gpu_hits += hits;
            self.expert_phases.idle +=
                (seconds(&visit.transfer_end, &visit.upload_begin)? - hits).max(0.0);
        }
        Ok(())
    }

    pub(super) fn seconds(start: &Option<CudaEvent>, end: &Option<CudaEvent>) -> Result<f64> {
        match (start, end) {
            (Some(start), Some(end)) => Ok(f64::from(start.elapsed_ms(end)?) / 1000.0),
            _ => Ok(0.0),
        }
    }

    pub(super) fn sample(&self, device: &Device, lowest_free: &mut usize) -> Result<()> {
        if self.enabled {
            let (free, _) = device.stream.context().mem_get_info()?;
            *lowest_free = (*lowest_free).min(free);
        }
        Ok(())
    }
}

pub(super) struct Stage {
    // Fields drop in order: drain decode streams before freeing the cache's slots,
    // and keep the pool's devices alive until both are gone.
    pub(super) decode_hits: Option<DecodeHits>,
    // Drain DMA before dropping the slots with mapped pages and pinned staging.
    pub(super) peer_attention: PeerAttention,
    /// Indexed by physical layer.
    pub(super) layers: Vec<LayerWeights>,
    /// Indexed by visit slot.
    pub(super) slots: Vec<Slot>,
    /// One set per prefill chunk in flight.
    pub(super) expert_buffers: [Option<ExpertBuffers>; 2],
    pub(super) expert_work: ExpertWork,
    pub(super) expert_cache: Option<ExpertCache>,
    pub(super) initial_free: usize,
    pub(super) lowest_free: usize,
    pub(super) pool: Pool,
}
