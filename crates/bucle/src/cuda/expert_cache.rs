use std::{collections::HashMap, sync::Arc};

use anyhow::{Context, Result, ensure};
use cudarc::driver::{
    CudaEvent, CudaSlice, CudaStream, PinnedHostSlice, PushKernelArg, sys::CUevent_flags,
};

use crate::{
    Model,
    model::{Config, Layer},
    tensor::Kind,
};

use super::{
    BATCH, Device, KIND_Q8_REPACKED, Matrix, THREADS, Vector,
    experts::{ExpertWork, Group},
    grid, repack_expert, repackable,
};

const MIB: usize = 1024 * 1024;
const AGE_INTERVAL: usize = 128;
const STAGING_BUFFERS: usize = 2;
type Key = (usize, usize);

struct Resident {
    key: Key,
    last_visit: usize,
}

pub(super) struct Admission {
    slot: usize,
    key: Key,
}

struct Policy {
    /// Layers whose experts fit the uniform slot size. With native experts, slots match
    /// the NVFP4 layers and the larger MXFP8 layers stay on the CPU.
    cacheable: Vec<bool>,
    resident: Vec<Option<Resident>>,
    lookup: HashMap<Key, usize>,
    frequency: Vec<Vec<usize>>,
    visit: usize,
    epoch: usize,
}

#[derive(Default)]
pub(super) struct CacheStats {
    pub hits: usize,
    pub routes: usize,
    pub uploads: usize,
    pub upload_bytes: usize,
}

impl Policy {
    fn new(
        experts_per_layer: impl IntoIterator<Item = usize>,
        cacheable: Vec<bool>,
        slots: usize,
    ) -> Self {
        Self {
            cacheable,
            resident: (0..slots).map(|_| None).collect(),
            lookup: HashMap::with_capacity(slots),
            frequency: experts_per_layer
                .into_iter()
                .map(|count| vec![0; count])
                .collect(),
            visit: 0,
            epoch: 0,
        }
    }

    fn plan(
        &mut self,
        layer: usize,
        position: usize,
        groups: &mut [Group],
    ) -> Result<Option<Admission>> {
        self.visit += 1;
        if !self.cacheable.get(layer).copied().unwrap_or(false) {
            for group in groups {
                group.cache_slot = None;
            }
            return Ok(None);
        }
        let epoch = position / AGE_INTERVAL;
        if epoch != self.epoch {
            let shift = epoch - self.epoch;
            for count in self.frequency.iter_mut().flatten() {
                *count = count.checked_shr(shift as u32).unwrap_or_default();
            }
            self.epoch = epoch;
        }
        let counts = self.frequency.get_mut(layer).context("cache layer")?;
        let mut candidate = None::<(usize, usize)>;
        for group in groups {
            let count = counts.get_mut(group.expert).context("cache expert")?;
            *count += group.routes.len();
            let slot = self.lookup.get(&(layer, group.expert)).copied();
            group.cache_slot = slot;
            if let Some(slot) = slot {
                self.resident
                    .get_mut(slot)
                    .and_then(Option::as_mut)
                    .context("cache residency")?
                    .last_visit = self.visit;
            } else if candidate.is_none_or(|(best_count, _)| *count > best_count) {
                candidate = Some((*count, group.expert));
            }
        }

        let Some((count, expert)) = candidate else {
            return Ok(None);
        };
        let key = (layer, expert);
        if self.lookup.len() < self.resident.len() {
            return Ok(Some(Admission {
                slot: self.lookup.len(),
                key,
            }));
        }
        let mut victim = None::<((usize, usize), usize)>;
        for (slot, resident) in self.resident.iter().enumerate() {
            let resident = resident.as_ref().context("empty cache slot")?;
            if resident.last_visit == self.visit {
                continue;
            }
            let frequency = self
                .frequency
                .get(resident.key.0)
                .and_then(|row| row.get(resident.key.1))
                .context("resident expert frequency")?;
            let priority = (*frequency, resident.last_visit);
            if victim.is_none_or(|(best, _)| priority < best) {
                victim = Some((priority, slot));
            }
        }
        // A strict frequency improvement avoids uploading one-off misses to
        // evict an equally useful resident. Recent residents break eviction ties.
        Ok(victim.and_then(|((frequency, _), slot)| {
            (count > frequency).then_some(Admission { slot, key })
        }))
    }

    fn install(&mut self, admission: Admission) -> Result<()> {
        let slot = self
            .resident
            .get_mut(admission.slot)
            .context("cache admission slot")?;
        if let Some(previous) = slot.replace(Resident {
            key: admission.key,
            last_visit: self.visit,
        }) {
            self.lookup.remove(&previous.key);
        }
        self.lookup.insert(admission.key, admission.slot);
        Ok(())
    }
}

/// Event tracking is off (see `Device::new`), so the two streams that touch a slot
/// are ordered by hand: hits on the compute stream wait for `ready`, and an upload on
/// the cache stream waits for `released`, the compute stream's last use.
struct Slot {
    gate_up: Matrix,
    down: Matrix,
    ready: Option<CudaEvent>,
    released: Option<Arc<CudaEvent>>,
}

struct Staging {
    gate_up: PinnedHostSlice<u8>,
    down: PinnedHostSlice<u8>,
    // Pinned buffers are untracked too: the host waits on this before rewriting
    // a staging buffer whose previous upload may still be in flight.
    uploaded: Option<CudaEvent>,
}

pub(super) struct ExpertCache {
    policy: Policy,
    slots: Vec<Slot>,
    staging: Vec<Staging>,
    next_staging: usize,
    stream: Arc<CudaStream>,
    pub stats: CacheStats,
}

impl ExpertCache {
    pub fn new(device: &Device, model: &Model, budget_mib: usize) -> Result<Self> {
        let budget = budget_mib
            .checked_mul(MIB)
            .context("expert cache budget is too large")?;
        let mut experts_per_layer = Vec::new();
        let mut sizes = Vec::new();
        let mut scratch = 0;
        for layer in &model.layers {
            let count = layer.router.rows();
            experts_per_layer.push(count);
            ensure!(
                matches!(layer.gate_up.shape().0, Kind::Q8 | Kind::Nv4 | Kind::Mx8)
                    && matches!(layer.down.shape().0, Kind::Q8 | Kind::Nv4 | Kind::Mx8),
                "the CUDA expert cache requires Q8_0, NVFP4 or MXFP8 expert weights"
            );
            ensure!(
                repackable(model.config.width) && repackable(layer.expert_width),
                "the CUDA expert cache requires expert widths divisible by 128"
            );
            sizes.push((
                layer.gate_up.range().len() / count,
                layer.down.range().len() / count,
            ));
            scratch =
                scratch.max(model.config.width * layer.experts_used * BATCH * size_of::<f32>());
        }
        // Uniform slots sized for the smallest expert format; layers with larger experts
        // are not cached.
        let (gate_bytes, down_bytes) =
            sizes.iter().copied().min().context("model has no layers")?;
        let cacheable: Vec<bool> = sizes
            .iter()
            .map(|&size| size == (gate_bytes, down_bytes))
            .collect();
        let slot_bytes = gate_bytes + down_bytes;
        let cacheable_experts: usize = experts_per_layer
            .iter()
            .zip(&cacheable)
            .filter_map(|(&count, &cacheable)| cacheable.then_some(count))
            .sum();
        let count = (budget / slot_bytes).min(cacheable_experts);
        ensure!(
            count > 0,
            "expert cache budget is too small for one expert ({slot_bytes} bytes)"
        );
        let (free, _) = device.stream.context().mem_get_info()?;
        let reserve = 256 * MIB + scratch;
        ensure!(
            count * slot_bytes <= free.saturating_sub(reserve),
            "expert cache needs {} MiB for {count} slots, with {} MiB available after reserving CUDA scratch and desktop headroom",
            (count * slot_bytes).div_ceil(MIB),
            free.saturating_sub(reserve) / MIB
        );
        let slots = (0..count)
            .map(|_| {
                Ok(Slot {
                    gate_up: Matrix {
                        data: device.buffer(gate_bytes)?,
                        kind: KIND_Q8_REPACKED,
                        width: 0,
                        rows: 0,
                    },
                    down: Matrix {
                        data: device.buffer(down_bytes)?,
                        kind: KIND_Q8_REPACKED,
                        width: 0,
                        rows: 0,
                    },
                    ready: None,
                    released: None,
                })
            })
            .collect::<Result<Vec<_>>>()
            .context("could not allocate requested CUDA expert cache")?;
        let staging = (0..STAGING_BUFFERS)
            .map(|_| {
                Ok(Staging {
                    gate_up: device.pinned(gate_bytes)?,
                    down: device.pinned(down_bytes)?,
                    uploaded: None,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            policy: Policy::new(experts_per_layer, cacheable, count),
            slots,
            staging,
            next_staging: 0,
            stream: device.stream.context().new_stream()?,
            stats: CacheStats::default(),
        })
    }

    pub fn launch_hits(
        &mut self,
        device: &Device,
        buffers: &mut HitBuffers,
        input: &Vector,
        work: &mut ExpertWork,
        config: &Config,
        visit: (usize, usize, usize),
    ) -> Result<(Option<Admission>, bool)> {
        let (layer, position, top) = visit;
        let admission = self.policy.plan(layer, position, &mut work.groups)?;
        let hits: usize = work
            .groups
            .iter()
            .filter(|group| group.cache_slot.is_some())
            .map(|group| group.routes.len())
            .sum();
        self.stats.hits += hits;
        self.stats.routes += work
            .groups
            .iter()
            .map(|group| group.routes.len())
            .sum::<usize>();
        if hits == 0 {
            return Ok((admission, false));
        }

        let ranks = buffers.ranks.as_mut_slice()?;
        for group in work
            .groups
            .iter()
            .filter(|group| group.cache_slot.is_some())
        {
            let dest = ranks
                .get_mut(group.routes.clone())
                .context("GPU expert ranks")?;
            for (dest, rank) in dest.iter_mut().zip(work.route_positions(group)?) {
                *dest = rank as u32;
            }
        }
        device
            .stream
            .memcpy_htod(&buffers.ranks, &mut buffers.device_ranks)?;
        let width = config.width as u32;
        let top = top as u32;
        let mut used = Vec::new();
        for group in &work.groups {
            let Some(index) = group.cache_slot else {
                continue;
            };
            used.push(index);
            let slot = self.slots.get(index).context("GPU expert slot")?;
            if let Some(ready) = &slot.ready {
                device.stream.wait(ready)?;
            }
            let batch = group.routes.len() as u32;
            let offset = group.routes.start as u32;
            let mut gathered = device.buffer(width as usize * batch as usize)?;
            launch!(
                device,
                expert_gather,
                grid(width.div_ceil(THREADS), batch, 0),
                input,
                &buffers.device_ranks,
                &mut gathered,
                &offset,
                &width,
                &top
            );
            let gates = device.mat(&slot.gate_up, &gathered, batch)?;
            let hidden = slot.down.width;
            let mut active = device.buffer(hidden as usize * batch as usize)?;
            launch!(
                device,
                expert_situ,
                grid(hidden.div_ceil(THREADS), batch, 0),
                &gates,
                &mut active,
                &hidden,
                &config.beta,
                &config.linear_beta
            );
            let values = device.mat(&slot.down, &active, batch)?;
            launch!(
                device,
                expert_scatter,
                grid(width.div_ceil(THREADS), batch, 0),
                &values,
                &buffers.device_ranks,
                &mut buffers.device_output,
                &offset,
                &width
            );
        }
        let released = Arc::new(device.stream.record_event(None)?);
        for index in used {
            let slot = self.slots.get_mut(index).context("GPU expert slot")?;
            slot.released = Some(Arc::clone(&released));
        }
        device
            .stream
            .memcpy_dtoh(&buffers.device_output, &mut buffers.output)?;
        buffers.downloaded = Some(
            device
                .stream
                .record_event(Some(CUevent_flags::CU_EVENT_BLOCKING_SYNC))?,
        );
        Ok((admission, true))
    }

    pub fn upload(&mut self, model: &Model, layer: &Layer, admission: Admission) -> Result<()> {
        let expert = admission.key.1;
        let gate_up =
            layer
                .gate_up
                .expert_bytes(model.expert_map(), expert, 2 * layer.expert_width)?;
        let down = layer
            .down
            .expert_bytes(model.expert_map(), expert, model.config.width)?;
        let slot = self
            .slots
            .get_mut(admission.slot)
            .context("CUDA expert upload slot")?;
        let staging = self
            .staging
            .get_mut(self.next_staging)
            .context("CUDA expert staging slot")?;
        self.next_staging = (self.next_staging + 1) % STAGING_BUFFERS;
        if let Some(uploaded) = &staging.uploaded {
            uploaded.synchronize()?;
        }
        // Repack while copying into pinned staging, so the slot holds the aligned
        // layout the projection kernels read (see `repack_q8` and friends).
        let gate_kind = repack_expert(
            layer.gate_up.shape().0,
            gate_up,
            model.config.width,
            2 * layer.expert_width,
            staging
                .gate_up
                .as_mut_slice()?
                .get_mut(..gate_up.len())
                .context("gate/up staging size")?,
        )?;
        let down_kind = repack_expert(
            layer.down.shape().0,
            down,
            layer.expert_width,
            model.config.width,
            staging
                .down
                .as_mut_slice()?
                .get_mut(..down.len())
                .context("down staging size")?,
        )?;

        // Wait for hits still reading the evicted expert, upload, then mark the slot
        // ready for the compute stream. Unrelated projections proceed meanwhile.
        if let Some(released) = &slot.released {
            self.stream.wait(released)?;
        }
        self.stream
            .memcpy_htod(&staging.gate_up, &mut slot.gate_up.data)?;
        self.stream
            .memcpy_htod(&staging.down, &mut slot.down.data)?;
        slot.ready = Some(self.stream.record_event(None)?);
        staging.uploaded = Some(
            self.stream
                .record_event(Some(CUevent_flags::CU_EVENT_BLOCKING_SYNC))?,
        );
        slot.gate_up.kind = gate_kind;
        slot.down.kind = down_kind;
        slot.gate_up.width = model.config.width as u32;
        slot.gate_up.rows = (2 * layer.expert_width) as u32;
        slot.down.width = layer.expert_width as u32;
        slot.down.rows = model.config.width as u32;
        self.stats.uploads += 1;
        self.stats.upload_bytes += staging.gate_up.len() + staging.down.len();
        self.policy.install(admission)
    }
}

impl Drop for ExpertCache {
    fn drop(&mut self) {
        // Slots are untracked, so let in-flight uploads finish before freeing them.
        if let Err(error) = self.stream.synchronize() {
            eprintln!("warning: could not synchronize the expert cache stream: {error}");
        }
    }
}

pub(super) struct HitBuffers {
    ranks: PinnedHostSlice<u32>,
    device_ranks: CudaSlice<u32>,
    device_output: Vector,
    output: PinnedHostSlice<f32>,
    downloaded: Option<CudaEvent>,
}

impl HitBuffers {
    pub fn new(device: &Device, width: usize, routes: usize) -> Result<Self> {
        Ok(Self {
            ranks: device.pinned(routes)?,
            device_ranks: device.buffer(routes)?,
            // Scatter skips CPU ranks, so initialize the holes before DMA reads them.
            device_output: device.stream.alloc_zeros::<f32>(width * routes)?,
            output: device.pinned(width * routes)?,
            downloaded: None,
        })
    }

    /// The hit outputs, once their download has finished. The pinned buffer's own
    /// event is not recorded while event tracking is off.
    pub fn output(&self) -> Result<&[f32]> {
        if let Some(downloaded) = &self.downloaded {
            downloaded.synchronize()?;
        }
        Ok(self.output.as_slice()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admission_uses_physical_layer_frequency_and_pins_current_hits() -> Result<()> {
        let mut policy = Policy::new([3, 3], vec![true, true], 1);
        let mut group = [Group {
            expert: 0,
            routes: 0..1,
            cache_slot: None,
        }];
        let admission = policy
            .plan(0, 0, &mut group)?
            .context("initial admission")?;
        policy.install(admission)?;
        assert!(policy.plan(0, 0, &mut group)?.is_none());
        assert_eq!(group[0].cache_slot, Some(0));
        assert!(policy.plan(1, 0, &mut group)?.is_none());
        assert_eq!(group[0].cache_slot, None);
        group[0].routes = 0..3;
        let admission = policy.plan(1, 1, &mut group)?.context("eviction")?;
        policy.install(admission)?;
        group[0].routes = 0..1;
        assert!(policy.plan(0, 1, &mut group)?.is_none());
        assert_eq!(group[0].cache_slot, None);
        Ok(())
    }

    #[test]
    fn mixed_experts_match_all_cpu_in_route_order() -> Result<()> {
        use crate::{cuda::experts::ExpertWeights, tensor::Tensor};
        use half::f16;

        let Some(device) = super::super::tests::device()? else {
            return Ok(());
        };
        let width = 32;
        let hidden = 32;
        let top = 3;
        let batch = 2;
        let config = Config {
            width,
            context: batch,
            vocab: 1,
            block: 1,
            window: 1,
            kernel: 1,
            rel_width: 1,
            rel_extent: 1,
            log_floor: 1.0,
            log_alpha: 0.0,
            epsilon: 1e-6,
            qk_clip: 1.0,
            rel_clip: 1.0,
            expert_scale: 1.0,
            beta: 4.0,
            linear_beta: 25.0,
            softcap: 0.0,
        };
        let gate = Tensor::new(Kind::Q8, &[width, hidden * 2, top], 0)?;
        let down = Tensor::new(Kind::Q8, &[hidden, width, top], gate.range().end)?;
        let bytes: Vec<_> = (0..gate.rows() + down.rows())
            .flat_map(|row| {
                f16::from_f32(0.03125)
                    .to_le_bytes()
                    .into_iter()
                    .chain((0..32).map(move |col| (((row * 23 + col * 13) % 64) as i8 - 32) as u8))
            })
            .collect();
        let chosen = [1, 0, 2, 2, 0, 1];
        let scales = [0.3, 0.6, 0.1, 0.15, 0.35, 0.5];
        let inputs: Vec<_> = (0..width * batch)
            .map(|column| (column as f32 / 7.0).sin())
            .collect();
        let weights = ExpertWeights {
            gate_up: gate.expert_rows(&bytes)?,
            down: down.expert_rows(&bytes)?,
            hidden,
            top,
        };
        let mut work = ExpertWork::default();
        work.group(&chosen);
        work.compute(&config, &weights, &inputs, None)?;
        let mut expected = vec![0.0; batch * width];
        work.merge(width, top, &scales, None, &mut expected)?;

        let cached = 0;
        let gate_gpu = Tensor::new(Kind::Q8, &[width, hidden * 2], cached * 34 * hidden * 2)?;
        let down_gpu = Tensor::new(
            Kind::Q8,
            &[hidden, width],
            down.range().start + cached * 34 * width,
        )?;
        let mut cache = ExpertCache {
            policy: Policy::new([top], vec![true], 1),
            slots: vec![Slot {
                gate_up: device.matrix(&bytes, gate_gpu)?,
                down: device.matrix(&bytes, down_gpu)?,
                ready: None,
                released: None,
            }],
            stream: device.stream.context().new_stream()?,
            staging: Vec::new(),
            next_staging: 0,
            stats: CacheStats::default(),
        };
        cache.policy.install(Admission {
            slot: 0,
            key: (0, cached),
        })?;
        let input = device.stream.clone_htod(&inputs)?;
        let mut hits = HitBuffers::new(&device, width, chosen.len())?;
        let (_, mixed) =
            cache.launch_hits(&device, &mut hits, &input, &mut work, &config, (0, 0, top))?;
        assert!(mixed);
        assert_eq!(cache.stats.hits, batch);
        assert_eq!(cache.stats.routes, batch * top);
        work.compute(&config, &weights, &inputs, None)?;
        let mut actual = vec![0.0; batch * width];
        work.merge(width, top, &scales, Some(hits.output()?), &mut actual)?;
        let error = actual
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            .sqrt();
        let norm = expected
            .iter()
            .map(|value| value.powi(2))
            .sum::<f32>()
            .sqrt();
        assert!(error / norm < 1e-4, "relative L2 {}", error / norm);
        Ok(())
    }
}
