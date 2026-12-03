use std::{
    collections::{HashMap, VecDeque},
    ops::Range,
    ptr::NonNull,
    sync::Arc,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaEvent, CudaSlice, CudaStream, DevicePtr, PinnedHostSlice, PushKernelArg};
use rayon::prelude::*;

use crate::{
    Model,
    gguf::Gguf,
    model::{Config, Layer},
    tensor::{Kind, Tensor},
};

use super::{
    ExpertInput, PREFILL_CHUNK, PREFILL_CHUNK_MAX, Vector,
    decode_hits::{DecodeHits, SlotTable},
    device::{Device, THREADS, grid, launch},
    experts::{ExpertWork, GpuRows, Group},
    host_memory::{GIB, HostMemory, plan_mirror},
    kv_pages::Placement,
    layer_expert_format,
    pool::{PeerAccess, Pool},
    profile::{DeviceCosts, Tuning},
    weights::{KIND_Q8_REPACKED, Matrix, repack_expert_part, repackable, repacked_len},
};

const MIB: usize = 1024 * 1024;
const AGE_INTERVAL: usize = 128;
const STAGING_BUFFERS: usize = 2;
/// Experts admitted per prefill visit (four per visit was best at 8-token chunks; at 64,
/// 16 left prose prefill about 10% slower than 32). Scaling it with the chunk was
/// slower: at 256-token chunks, 128 admissions per visit took 88.4 s for an 8,451-token
/// prompt against 82.8 s with 32, because each admission is a PCIe copy. Decode keeps
/// one: more only churns the cache there (`tools/compare/simulate_cache.py` reproduces
/// these counts exactly).
const PREFILL_ADMISSIONS: usize = 32;
/// Bounds how much refill traffic each decode token puts on the upload stream
/// after its own uploads. Opencode 4,096 + 128, tokens/s on two GTX 1080s / one:
/// returned empty 30.87 / 22.83, 4 per token 31.01 / 22.58, 8 31.15 / 21.75,
/// 16 31.56 / 22.99, 32 30.95 / 21.74, 64 30.43 / 21.52. Why one card dips at 8
/// is not known.
const REFILL_UPLOADS_PER_TOKEN: usize = 16;
const STAGED_SLOTS: usize = 32;
const STAGE_MIN_ROUTES: usize = 24;
/// Prefetch the next visit's experts once the chunk has staged at least a quarter of
/// its layer's experts, averaged over the visits already planned (#65). On opencode's
/// 8,451-token prompt, two cards stage 36% per visit, so the old half never opened and
/// GPU 1's uploads waited for each visit's routes: 408.7 -> 439.3 tokens/s at a quarter.
/// One card stages 79% and already prefetched.
const PREFILL_STAGE_FRACTION: usize = 4;
/// Do not speculate on short chunks. The prompt's 259-token tail chunk passed the old
/// floor of one 256-token chunk; prefetching it cost one card 6% (311 -> 292 tokens/s),
/// its uploads queued with the current visit's on the only link.
const PREFILL_PREFETCH_MIN_TOKENS: usize = PREFILL_CHUNK_MAX / 2;
pub(super) type Key = (usize, usize);

#[derive(Clone, Copy)]
pub(super) struct PrefillWork<'a> {
    pub(super) placement: &'a Placement,
    pub(super) page_rows: usize,
    pub(super) position: usize,
    pub(super) tokens: usize,
    pub(super) width: usize,
}

impl PrefillWork<'_> {
    fn visit_ns(self, device: usize, tuning: Tuning, sliding: bool) -> usize {
        let attention = self.tokens * tuning.attention_ns_per_token_visit;
        let dense = if device == 0 {
            self.tokens * tuning.dense_ns_per_token_visit
        } else {
            0
        };
        if sliding {
            return if device == 0 { dense + attention } else { 0 };
        }
        // Full attention splits the estimate by visible K/V rows at the end of
        // the chunk. Future rows count for nothing; host rows do not load a GPU.
        let end = self.position + self.tokens;
        let pages = self.placement.indices(device);
        let full = end / self.page_rows;
        let owned = pages.partition_point(|&page| (page as usize) < full);
        let tail = pages.get(owned).filter(|&&page| page as usize == full);
        let rows = owned * self.page_rows + tail.map_or(0, |_| end % self.page_rows);
        dense + (attention as u64 * rows as u64 / end.max(1) as u64) as usize
    }
}

#[derive(Default)]
pub(super) struct PrefillProgress {
    staged: usize,
    experts: usize,
}

impl PrefillProgress {
    pub(super) fn observe(&mut self, tokens: usize, staged: usize, experts: usize) -> bool {
        self.staged += staged;
        self.experts += experts;
        tokens >= PREFILL_PREFETCH_MIN_TOKENS
            && self.experts != 0
            && self.staged >= self.experts.div_ceil(PREFILL_STAGE_FRACTION)
    }
}

fn parity_half(slots: usize, visit: usize) -> Range<usize> {
    // The next visit can upload while this visit is still reading its weights.
    // Both chunks use the same halves because a visit has the same physical layer.
    let mid = slots.div_ceil(2);
    if visit.is_multiple_of(2) {
        0..mid
    } else {
        mid..slots
    }
}

struct StreamLoad {
    visit_ns: usize,
    bytes: usize,
    routes: usize,
    tuning: Tuning,
    route_ns: u64,
    tokens: usize,
    row_bytes: usize,
    /// Free staging positions, in reverse eviction order.
    free: Vec<usize>,
}

impl Default for StreamLoad {
    fn default() -> Self {
        let tuning = Tuning::reference();
        Self {
            visit_ns: 0,
            bytes: 0,
            routes: 0,
            tuning,
            route_ns: tuning.gpu_ns_per_route,
            tokens: 0,
            row_bytes: 0,
            free: Vec::new(),
        }
    }
}

fn copy_ns(bytes: usize, ps_per_byte: u64) -> u128 {
    (bytes as u128 * u128::from(ps_per_byte)).div_ceil(1_000)
}

impl StreamLoad {
    fn finish_ns(&self, ordinal: usize, bytes: usize, routes: usize) -> u128 {
        let routes = self.routes.saturating_add(routes);
        let upload = copy_ns(
            self.bytes.saturating_add(bytes),
            self.tuning.upload_ps_per_byte,
        );
        let peer = if ordinal != 0 && routes != 0 {
            let bytes = self
                .row_bytes
                .saturating_mul(self.tokens.saturating_add(routes));
            copy_ns(bytes, self.tuning.peer_ps_per_byte)
        } else {
            0
        };
        let compute = routes as u128 * u128::from(self.route_ns);
        (self.visit_ns as u128 + upload + peer).saturating_add(compute)
    }
}

fn stream_device(
    loads: &[StreamLoad],
    bytes: usize,
    routes: usize,
    eligible: impl Fn(usize, &StreamLoad) -> bool,
) -> Option<usize> {
    loads
        .iter()
        .enumerate()
        .filter(|&(ordinal, load)| eligible(ordinal, load))
        .min_by_key(|&(ordinal, load)| (load.finish_ns(ordinal, bytes, routes), ordinal))
        .map(|(ordinal, _)| ordinal)
}

fn staging_device_for_load(loads: &[StreamLoad], bytes: usize, routes: usize) -> Option<usize> {
    stream_device(loads, bytes, routes, |_, load| !load.free.is_empty())
}

/// Predict one parity half's share with uniform routes and a cold layer, since
/// lending can evict residents. Use the same cost and tie-break as live staging.
fn prefill_ring_shares(
    mut loads: Vec<StreamLoad>,
    active: &[bool],
    experts: usize,
    bytes: usize,
    routes: usize,
) -> Result<Vec<usize>> {
    let mut shares = vec![0; loads.len()];
    let routes = routes.div_ceil(experts);
    for _ in 0..experts {
        let device = stream_device(&loads, bytes, routes, |ordinal, _| {
            active.get(ordinal) == Some(&true)
        })
        .context("no prefill staging device")?;
        let load = loads.get_mut(device).context("prefill staging load")?;
        load.bytes += bytes;
        load.routes += routes;
        *shares.get_mut(device).context("prefill ring share")? += 1;
    }
    Ok(shares)
}

#[derive(Default)]
struct PrefillRing {
    positions: Vec<usize>,
    /// Visit and bytes speculatively queued into each half.
    prefetched: [Option<(usize, usize)>; 2],
}

struct Resident {
    key: Key,
    last_visit: usize,
}

#[derive(Clone, Copy)]
pub(super) struct Admission {
    slot: usize,
    key: Key,
}

struct Policy {
    /// Slot class of each physical layer, or `None` when the layer is not cached. Each
    /// class owns the slots sized for one expert format (native checkpoints mix NVFP4
    /// and MXFP8 layers), on every device, and evicts only among them. Slots are listed
    /// in device order, so one pool spans every card.
    classes: Vec<Option<usize>>,
    class_slots: Vec<Vec<usize>>,
    /// CUDA device of every slot. Admissions go to the device with the lowest load for
    /// the visit's layer instead of the first empty slot in device order: that order
    /// put a layer's hot experts on one card. In a decode trace on two GTX 1080s GPU 1
    /// ran 7.6 ms of expert kernels per token against 2.9 ms on GPU 0, and each visit
    /// waits for the slower card. Replaying the prose prompt's routes (2,000 tokens
    /// plus 256 decode steps, 624 + 1,352 slots), balancing the layer's load cut the
    /// per-visit maximum of experts on one device in decode from 74,833 to 64,450 (sum
    /// over visits), with hits and uploads unchanged.
    devices: Vec<usize>,
    resident: Vec<Option<Resident>>,
    lookup: HashMap<Key, usize>,
    /// Routes per expert in the current aging window, halved every `AGE_INTERVAL`
    /// positions. Decode drifts away from the prompt's experts, so decode visits rank
    /// candidates and victims by this table.
    recent: Vec<Vec<usize>>,
    /// Routes per expert since the cache was built, never aged. A prefill chunk is a
    /// slice of the whole prompt, so an expert hot in earlier chunks is likely hot in
    /// the next one, and prefill ranks by this table instead. On the first 4,096 tokens
    /// of opencode's request (caches 3,072 / 6,912 MiB, alternating builds) it cut
    /// prefill from 24.78 / 24.85 s to 22.25 / 22.29 s, while decode went from
    /// 18.94 / 18.86 to 18.45 / 18.47 tokens/s over 128 steps. At 2,048 prompt tokens
    /// with 512 decode steps, prefill went from 13.28 / 13.28 s to 12.19 / 12.19 s and
    /// decode from 26.16 / 26.07 s to 26.46 / 26.35 s: the decode cost is the one-time
    /// move from the prompt's experts to the reply's, not a steady-state loss.
    total: Vec<Vec<usize>>,
    visit: usize,
    epoch: usize,
}

#[derive(Default)]
pub(super) struct CacheStats {
    pub hits: usize,
    /// Hits per CUDA device, indexed by ordinal.
    pub device_hits: Vec<usize>,
    pub routes: usize,
    pub skipped: usize,
    /// Routes without a GPU slot for this visit, including skipped routes.
    pub missed_by_place: Vec<usize>,
    pub uploads: usize,
    pub upload_bytes: usize,
    /// Missed experts staged for one visit, and their routes.
    pub staged: usize,
    pub staged_routes: usize,
}

impl CacheStats {
    pub fn new(devices: usize, top: usize) -> Self {
        Self {
            device_hits: vec![0; devices],
            missed_by_place: vec![0; top],
            ..Self::default()
        }
    }

    pub fn record_routes(&mut self, work: &ExpertWork, top: usize) -> Result<()> {
        if self.missed_by_place.len() < top {
            self.missed_by_place.resize(top, 0);
        }
        for group in &work.groups {
            let count = group.routes.len();
            self.routes += count;
            if group.skipped {
                self.skipped += count;
            }
            if group.cache_slot.is_none() {
                for rank in work.route_positions(group)? {
                    *self
                        .missed_by_place
                        .get_mut(rank % top)
                        .context("expert route place")? += 1;
                }
            }
        }
        Ok(())
    }

    pub fn reset(&mut self) {
        *self = Self::new(self.device_hits.len(), self.missed_by_place.len());
    }
}

impl Policy {
    fn new(
        experts_per_layer: impl IntoIterator<Item = usize>,
        classes: Vec<Option<usize>>,
        class_slots: Vec<Vec<usize>>,
        devices: Vec<usize>,
    ) -> Self {
        let slots = class_slots.iter().map(Vec::len).sum();
        let (recent, total) = experts_per_layer
            .into_iter()
            .map(|count| (vec![0; count], vec![0; count]))
            .unzip();
        Self {
            classes,
            class_slots,
            devices,
            resident: (0..slots).map(|_| None).collect(),
            lookup: HashMap::with_capacity(slots),
            recent,
            total,
            visit: 0,
            epoch: 0,
        }
    }

    /// Marks this visit's hits and picks up to `limit` misses to upload, most frequent
    /// first (earliest group on ties, as for a single admission). `prefill` ranks by
    /// counts over the whole run instead of the aging window: a prefill chunk is a
    /// slice of the whole prompt, so prompt-wide counts predict the next chunk, while
    /// decode drifts away from the prompt and keeps the recent counts.
    fn plan(
        &mut self,
        layer: usize,
        position: usize,
        prefill: bool,
        groups: &mut [Group],
        limit: usize,
        skip: Option<usize>,
    ) -> Result<Vec<Admission>> {
        self.plan_reserved(layer, position, prefill, groups, (limit, &[]), skip)
    }

    fn plan_reserved(
        &mut self,
        layer: usize,
        position: usize,
        prefill: bool,
        groups: &mut [Group],
        (limit, reserved): (usize, &[bool]),
        skip: Option<usize>,
    ) -> Result<Vec<Admission>> {
        self.visit += 1;
        let Some(class) = self.classes.get(layer).copied().flatten() else {
            for group in groups {
                group.cache_slot = None;
                ExpertWork::mark_skip(group, skip);
            }
            return Ok(Vec::new());
        };
        let class_slots = self.class_slots.get(class).context("cache slot class")?;
        let epoch = position / AGE_INTERVAL;
        if let Some(shift) = epoch.checked_sub(self.epoch).filter(|&shift| shift != 0) {
            for count in self.recent.iter_mut().flatten() {
                *count = count.checked_shr(shift as u32).unwrap_or_default();
            }
            self.epoch = epoch;
        }
        let recent_counts = self.recent.get_mut(layer).context("cache layer")?;
        let total_counts = self.total.get_mut(layer).context("cache layer")?;
        let mut candidates = Vec::new();
        for group in groups {
            let routes = group.routes.len();
            let recent = recent_counts
                .get_mut(group.expert)
                .context("cache expert")?;
            *recent += routes;
            let total = total_counts.get_mut(group.expert).context("cache expert")?;
            *total += routes;
            let count = if prefill { *total } else { *recent };
            let slot = self.lookup.get(&(layer, group.expert)).copied();
            group.cache_slot = slot;
            ExpertWork::mark_skip(group, skip);
            if let Some(slot) = slot {
                self.resident
                    .get_mut(slot)
                    .and_then(Option::as_mut)
                    .context("cache residency")?
                    .last_visit = self.visit;
            } else if !group.skipped {
                candidates.push((count, group.expert));
            }
        }
        // Stable, so equal counts keep group order.
        candidates.sort_by_key(|&(count, _)| std::cmp::Reverse(count));

        let mut loads = self.device_loads(layer, class_slots, prefill)?;
        let mut admissions: Vec<Admission> = Vec::new();
        for (count, expert) in candidates.into_iter().take(limit) {
            let key = (layer, expert);
            let taken = |slot: usize| {
                reserved.get(slot) == Some(&true)
                    || admissions.iter().any(|admission| admission.slot == slot)
            };
            // Among empty slots, take one on the device whose load for this layer is
            // lowest: the sum of the ranking counts of the layer's experts resident
            // there, plus this call's admissions. Ties go to the lower ordinal, and
            // the first empty slot on that device, so a single device fills exactly as
            // before. Choosing victims by device did not help, so eviction stays by
            // frequency (the numbers are on the `devices` field).
            let mut empty = None::<((usize, usize), usize)>;
            for &slot in class_slots {
                if self.resident.get(slot).context("cache slot")?.is_some() || taken(slot) {
                    continue;
                }
                let device = *self.devices.get(slot).context("cache slot device")?;
                let load = loads
                    .iter()
                    .find(|(ordinal, _)| *ordinal == device)
                    .map(|&(_, load)| load)
                    .context("device load")?;
                let priority = (load, device);
                if empty.is_none_or(|(best, _)| priority < best) {
                    empty = Some((priority, slot));
                }
            }
            if let Some(((_, device), slot)) = empty {
                admissions.push(Admission { slot, key });
                let load = loads
                    .iter_mut()
                    .find(|(ordinal, _)| *ordinal == device)
                    .context("device load")?;
                load.1 += count;
                continue;
            }
            let mut victim = None::<((usize, usize), usize)>;
            for &slot in class_slots {
                let Some(resident) = self.resident.get(slot).context("cache slot")? else {
                    continue;
                };
                if resident.last_visit == self.visit || taken(slot) {
                    continue;
                }
                let scores = if prefill { &self.total } else { &self.recent };
                let frequency = scores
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
            if let Some(((frequency, _), slot)) = victim
                && count > frequency
            {
                admissions.push(Admission { slot, key });
            }
        }
        Ok(admissions)
    }

    /// This layer's load on every device of a slot class, sorted by device ordinal:
    /// the ranking counts of the layer's experts resident there, in the table the
    /// visit ranks by. `plan` adds the count of each admission it chooses, so later
    /// admissions in one call see the load they add.
    fn device_loads(
        &self,
        layer: usize,
        class_slots: &[usize],
        prefill: bool,
    ) -> Result<Vec<(usize, usize)>> {
        let ranking = if prefill { &self.total } else { &self.recent };
        let counts = ranking.get(layer).context("cache layer")?;
        let mut loads = Vec::<(usize, usize)>::new();
        for &slot in class_slots {
            let device = *self.devices.get(slot).context("cache slot device")?;
            if !loads.iter().any(|&(ordinal, _)| ordinal == device) {
                loads.push((device, 0));
            }
            let Some(resident) = self.resident.get(slot).context("cache slot")? else {
                continue;
            };
            if resident.key.0 != layer {
                continue;
            }
            let frequency = counts
                .get(resident.key.1)
                .context("resident expert frequency")?;
            loads
                .iter_mut()
                .find(|(ordinal, _)| *ordinal == device)
                .context("device load")?
                .1 += frequency;
        }
        loads.sort_unstable();
        Ok(loads)
    }

    /// Fills the empty slots of every slot class on every device, most useful first:
    /// expert 0 of every layer in the class, then expert 1, and so on, for as many
    /// experts as the class's layers hold. Each key goes to the device whose share of
    /// this layer's preloaded experts is lowest against that device's slot count in
    /// the class, so every layer splits across devices in proportion to their slots;
    /// ties go to the lower ordinal. Preloaded residents keep `last_visit` 0 and zero
    /// counts, so the existing eviction rule replaces them first. On two GTX 1080s,
    /// filling every device raised chat prefill (110 tokens) from 46 to 76 tokens/s,
    /// chat decode from 28.3 to 31.4 tokens/s, a 2,000-token code prompt's prefill
    /// from 170 to 196 tokens/s, and cut the first 4,096 opencode tokens' prefill
    /// from 22.08 to 20.95 s. It costs some decode speed: preloaded experts keep
    /// their slot-count split, so more decode hits land on GPU 1 (65% against 53%)
    /// and warm decode after a long prompt is 3 to 4% slower.
    fn preload(&self) -> Result<Vec<Admission>> {
        let mut admissions = Vec::new();
        for (class, class_slots) in self.class_slots.iter().enumerate() {
            // Devices of this class in ordinal order, with their slot counts.
            let mut devices = Vec::<(usize, usize)>::new();
            for &slot in class_slots {
                let device = *self.devices.get(slot).context("cache slot device")?;
                match devices.iter_mut().find(|(ordinal, _)| *ordinal == device) {
                    Some((_, count)) => *count += 1,
                    None => devices.push((device, 1)),
                }
            }
            devices.sort_unstable_by_key(|&(ordinal, _)| ordinal);
            let mut empty = vec![0usize; devices.len()];
            for &slot in class_slots {
                if self.resident.get(slot).context("cache slot")?.is_some() {
                    continue;
                }
                let device = *self.devices.get(slot).context("cache slot device")?;
                let index = devices
                    .iter()
                    .position(|&(ordinal, _)| ordinal == device)
                    .context("cache device slots")?;
                *empty.get_mut(index).context("cache device slots")? += 1;
            }
            if empty.iter().all(|&count| count == 0) {
                continue;
            }
            let layers = self
                .classes
                .iter()
                .enumerate()
                .filter(|&(_, class_of_layer)| *class_of_layer == Some(class))
                .map(|(layer, _)| layer)
                .collect::<Vec<_>>();
            let experts = layers.iter().try_fold(0, |experts, &layer| {
                Ok::<_, anyhow::Error>(
                    experts.max(self.recent.get(layer).context("cache layer")?.len()),
                )
            })?;
            // Per layer, how many of its experts this plan has placed on each device.
            let mut placed = vec![vec![0usize; devices.len()]; self.recent.len()];
            let mut taken = vec![false; self.resident.len()];
            'experts: for expert in 0..experts {
                for &layer in &layers {
                    if expert >= self.recent.get(layer).context("cache layer")?.len() {
                        continue;
                    }
                    // Lowest share among devices with an empty slot left.
                    let mut best = None::<usize>;
                    for (index, &(_, slot_count)) in devices.iter().enumerate() {
                        if *empty.get(index).context("cache device slots")? == 0 {
                            continue;
                        }
                        let better = match best {
                            None => true,
                            Some(best) => {
                                let counts = placed.get(layer).context("cache layer placements")?;
                                let here = *counts.get(index).context("cache device placements")?;
                                let there = *counts.get(best).context("cache device placements")?;
                                let best_slots = devices.get(best).context("cache device slots")?.1;
                                let share = here as u128 * best_slots as u128;
                                let best_share = there as u128 * slot_count as u128;
                                share < best_share
                            }
                        };
                        if better {
                            best = Some(index);
                        }
                    }
                    let Some(best) = best else { break 'experts };
                    let device = *devices.get(best).context("cache device slots")?;
                    let mut chosen = None;
                    for &slot in class_slots {
                        if self.resident.get(slot).context("cache slot")?.is_some()
                            || *taken.get(slot).context("cache slot")?
                        {
                            continue;
                        }
                        if *self.devices.get(slot).context("cache slot device")? == device.0 {
                            chosen = Some(slot);
                            break;
                        }
                    }
                    let slot = chosen.context("empty cache slot on the chosen device")?;
                    *taken.get_mut(slot).context("cache slot")? = true;
                    *empty.get_mut(best).context("cache device slots")? -= 1;
                    *placed
                        .get_mut(layer)
                        .context("cache layer placements")?
                        .get_mut(best)
                        .context("cache device placements")? += 1;
                    admissions.push(Admission {
                        slot,
                        key: (layer, expert),
                    });
                }
            }
        }
        Ok(admissions)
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

    fn clear_slot(&mut self, slot: usize) {
        if let Some(resident) = self.resident.get_mut(slot).and_then(Option::take)
            && self.lookup.get(&resident.key) == Some(&slot)
        {
            self.lookup.remove(&resident.key);
        }
    }

    fn forget(&mut self, admission: Admission) {
        if self
            .resident
            .get(admission.slot)
            .and_then(Option::as_ref)
            .is_some_and(|resident| resident.key == admission.key)
        {
            self.clear_slot(admission.slot);
        }
    }

    /// Takes `slot` out of its class while a long prefill borrows its VRAM, and drops
    /// what it held. Returns the class so `restore` can put it back.
    fn lend(&mut self, slot: usize) -> Result<usize> {
        let class = self
            .class_slots
            .iter()
            .position(|slots| slots.contains(&slot))
            .context("lent cache slot class")?;
        if let Some(slots) = self.class_slots.get_mut(class) {
            slots.retain(|&held| held != slot);
        }
        if let Some(resident) = self
            .resident
            .get_mut(slot)
            .context("lent cache slot")?
            .take()
        {
            self.lookup.remove(&resident.key);
        }
        Ok(class)
    }

    /// Returns a lent slot to its class, keeping the list in ascending index order.
    fn restore(&mut self, slot: usize, class: usize) -> Result<()> {
        let slots = self
            .class_slots
            .get_mut(class)
            .context("restored cache slot class")?;
        let at = slots.partition_point(|&held| held < slot);
        slots.insert(at, slot);
        Ok(())
    }

    /// Admissions that refill empty `(slot, class)` pairs with each class's most-routed
    /// experts over the whole run that are not resident, in slot order. Ties go to the
    /// lower layer, then the lower expert, so the refill is deterministic.
    fn refill(&self, slots: &[(usize, usize)]) -> Result<Vec<Admission>> {
        let mut admissions = Vec::with_capacity(slots.len());
        let mut chosen = std::collections::HashSet::new();
        for (class, _) in self.class_slots.iter().enumerate() {
            let targets: Vec<_> = slots
                .iter()
                .filter(|&&(_, slot_class)| slot_class == class)
                .map(|&(slot, _)| slot)
                .collect();
            if targets.is_empty() {
                continue;
            }
            let mut candidates = Vec::new();
            for (layer, layer_class) in self.classes.iter().enumerate() {
                if *layer_class != Some(class) {
                    continue;
                }
                let counts = self.total.get(layer).context("cache layer counts")?;
                for (expert, &count) in counts.iter().enumerate() {
                    if !self.lookup.contains_key(&(layer, expert)) {
                        candidates.push((count, layer, expert));
                    }
                }
            }
            candidates.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
            for (slot, (_, layer, expert)) in targets.into_iter().zip(candidates) {
                if chosen.insert((layer, expert)) {
                    admissions.push(Admission {
                        slot,
                        key: (layer, expert),
                    });
                }
            }
        }
        Ok(admissions)
    }

    /// Discards refill admissions superseded by normal cache admissions.
    fn next_refill(&self, queue: &mut VecDeque<Admission>) -> Option<Admission> {
        std::iter::from_fn(|| queue.pop_front()).find(|admission| {
            self.resident
                .get(admission.slot)
                .is_some_and(Option::is_none)
                && !self.lookup.contains_key(&admission.key)
        })
    }

    fn trim_device(
        &mut self,
        ordinal: usize,
        class: usize,
        keep: usize,
        removed: &mut Vec<usize>,
    ) -> Result<usize> {
        let slots = self
            .class_slots
            .get_mut(class)
            .context("cache slot class")?;
        let mut count = slots
            .iter()
            .filter(|&&slot| self.devices.get(slot) == Some(&ordinal))
            .count();
        // Class slot lists start in ascending index order. Keep the global indices
        // stable: holes avoid remapping peer slots, staging slots and residency.
        let mut cutoff = usize::MAX;
        for &slot in slots.iter().rev() {
            if count <= keep {
                break;
            }
            if self.devices.get(slot) == Some(&ordinal) {
                cutoff = slot;
                removed.push(slot);
                count -= 1;
                if let Some(resident) = self.resident.get_mut(slot).context("cache slot")?.take() {
                    self.lookup.remove(&resident.key);
                }
            }
        }
        slots.retain(|&slot| slot < cutoff || self.devices.get(slot) != Some(&ordinal));
        Ok(count)
    }
}

/// Event tracking is off (see `Device::new`), so the two streams that touch a slot
/// are ordered by hand: hits on its device's compute stream wait for `ready`, and an
/// upload on that device's cache stream waits for `released`, the last hit's use.
struct Slot {
    device: usize,
    gate_up: Matrix,
    down: Matrix,
    content: Option<Key>,
    ready: Option<CudaEvent>,
    /// `ExpertCache::decode_tokens` when `ready` was recorded.
    uploaded_token: Option<u64>,
    released: Option<Arc<CudaEvent>>,
}

fn decode_upload_eligible(uploaded_token: Option<u64>, current: u64) -> bool {
    uploaded_token.is_none_or(|token| current.saturating_sub(token) > 1)
}

struct Staging {
    gate_up: PinnedHostSlice<u8>,
    down: PinnedHostSlice<u8>,
    // Pinned buffers are untracked too: the host waits on this before rewriting
    // a staging buffer whose previous upload may still be in flight.
    uploaded: Option<CudaEvent>,
}

/// One device's upload path: its own stream, so uploads overlap that device's hits.
struct Uploader {
    stream: Arc<CudaStream>,
    staging: Vec<Staging>,
    next_staging: usize,
}

/// A physical layer's contiguous range in its format class, with a fixed stride
/// per expert. The table needs one base offset per layer, not one per expert.
#[derive(Clone, Copy)]
struct MirrorLayer {
    class: usize,
    offset: usize,
    count: usize,
    gate: usize,
    stride: usize,
}

impl MirrorLayer {
    fn ranges(self, expert: usize) -> Option<(Range<usize>, Range<usize>)> {
        if expert >= self.count {
            return None;
        }
        // The full layer range was checked when building the layout.
        let start = self.offset + expert * self.stride;
        let down = start + self.gate;
        Some((start..down, down..start + self.stride))
    }

    fn fill(
        self,
        class_bytes: &mut [u8],
        map: &[u8],
        (gate, down): (Tensor, Tensor),
        (gate_shape, down_shape): ((usize, usize), (usize, usize)),
    ) -> Result<[u32; 2]> {
        let bytes = class_bytes
            .get_mut(self.offset..self.offset + self.count * self.stride)
            .context("expert mirror layer range")?;
        let kinds = bytes
            .par_chunks_exact_mut(self.stride)
            .enumerate()
            .map(|(expert, bytes)| {
                let (gate_bytes, down_bytes) = bytes.split_at_mut(self.gate);
                Ok([
                    repack_expert_part(gate, map, expert, gate_shape, gate_bytes)?,
                    repack_expert_part(down, map, expert, down_shape, down_bytes)?,
                ])
            })
            .collect::<Result<Vec<_>>>()?;
        // Every expert in a layer has the same pair of formats.
        kinds
            .first()
            .copied()
            .context("expert mirror layer is empty")
    }
}

struct MirrorLayout {
    layers: Vec<Option<MirrorLayer>>,
    class_bytes: Vec<usize>,
    total_bytes: usize,
}

impl MirrorLayout {
    fn new(
        layers: impl IntoIterator<Item = (Option<usize>, usize, (usize, usize))>,
        classes: usize,
    ) -> Result<Self> {
        let mut class_bytes = vec![0usize; classes];
        let mut table = Vec::new();
        for (class, count, (gate, down)) in layers {
            let Some(class) = class else {
                table.push(None);
                continue;
            };
            let size = class_bytes.get_mut(class).context("expert mirror class")?;
            let stride = gate
                .checked_add(down)
                .context("expert mirror stride overflow")?;
            let bytes = stride
                .checked_mul(count)
                .context("expert mirror layer size overflow")?;
            ensure!(bytes != 0, "expert mirror layer is empty");
            let offset = *size;
            *size = offset
                .checked_add(bytes)
                .context("expert mirror class size overflow")?;
            ensure!(
                *size < isize::MAX as usize,
                "expert mirror class exceeds CUDA pinned slice capacity"
            );
            table.push(Some(MirrorLayer {
                class,
                offset,
                count,
                gate,
                stride,
            }));
        }
        let total_bytes = class_bytes.iter().try_fold(0usize, |total, &size| {
            total
                .checked_add(size)
                .context("expert mirror total size overflow")
        })?;
        Ok(Self {
            layers: table,
            class_bytes,
            total_bytes,
        })
    }
}

/// Immutable after fill. Cache the slice pointer so a mirror upload never has to
/// synchronize cudarc's unused pinned-buffer event to get a slice.
struct MirrorBuffer {
    _allocation: PinnedHostSlice<u8>,
    bytes: NonNull<[u8]>,
}

// SAFETY: The pointer borrows the stable, owned pinned allocation. The buffer
// exposes only immutable bytes, all uploads read them, and ExpertCache drains
// every upload stream before freeing the allocation.
unsafe impl Send for MirrorBuffer {}
unsafe impl Sync for MirrorBuffer {}

impl MirrorBuffer {
    fn new(allocation: PinnedHostSlice<u8>) -> Result<Self> {
        let bytes = NonNull::from(allocation.as_slice()?);
        Ok(Self {
            _allocation: allocation,
            bytes,
        })
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: The initialized allocation is live for the duration of this borrow.
        unsafe { self.bytes.as_ref() }
    }
}

struct ExpertMirror {
    layers: Vec<Option<(MirrorLayer, [u32; 2])>>,
    buffers: Vec<Option<MirrorBuffer>>,
}

type MirroredExpert<'a> = (&'a [u8], &'a [u8], [u32; 2]);

impl ExpertMirror {
    fn build(
        device: &Device,
        model: &Model,
        layout: MirrorLayout,
    ) -> Result<Option<(Self, Duration)>> {
        let allocations = layout
            .class_bytes
            .iter()
            .map(|&size| (size != 0).then(|| device.pinned(size)).transpose())
            .collect::<Result<Vec<Option<PinnedHostSlice<u8>>>>>();
        let mut allocations = match allocations {
            Ok(allocations) => allocations,
            Err(error) => {
                eprintln!(
                    "warning: could not allocate pinned expert mirror: {error}; using upload staging buffers"
                );
                return Ok(None);
            }
        };
        let start = Instant::now();
        let layers = layout
            .layers
            .into_iter()
            .zip(&model.layers)
            .map(|(entry, layer)| {
                entry
                    .map(|entry| {
                        let buffer = allocations
                            .get_mut(entry.class)
                            .and_then(Option::as_mut)
                            .context("expert mirror class")?;
                        let kinds = entry.fill(
                            buffer.as_mut_slice()?,
                            model.expert_map(),
                            (layer.gate_up, layer.down),
                            expert_shapes(model, layer),
                        )?;
                        Ok((entry, kinds))
                    })
                    .transpose()
            })
            .collect::<Result<_>>()?;
        let buffers = allocations
            .into_iter()
            .map(|allocation| allocation.map(MirrorBuffer::new).transpose())
            .collect::<Result<_>>()?;
        Ok(Some((Self { layers, buffers }, start.elapsed())))
    }

    fn has_layer(&self, layer: usize) -> bool {
        self.layers.get(layer).is_some_and(Option::is_some)
    }

    fn expert(&self, (layer, expert): Key) -> Result<Option<MirroredExpert<'_>>> {
        let &Some((entry, kinds)) = self.layers.get(layer).context("expert mirror layer")? else {
            return Ok(None);
        };
        let (gate, down) = entry.ranges(expert).context("expert mirror expert")?;
        let bytes = self
            .buffers
            .get(entry.class)
            .and_then(Option::as_ref)
            .context("expert mirror class")?
            .bytes();
        Ok(Some((
            bytes.get(gate).context("expert mirror gate/up range")?,
            bytes.get(down).context("expert mirror down range")?,
            kinds,
        )))
    }
}

pub(super) fn expert_shapes(model: &Model, layer: &Layer) -> ((usize, usize), (usize, usize)) {
    (
        (model.config.width, 2 * layer.expert_width),
        (layer.expert_width, model.config.width),
    )
}

pub(super) fn expert_part_bytes(model: &Model, layer: &Layer) -> (usize, usize) {
    let (gate_shape, down_shape) = expert_shapes(model, layer);
    let count = layer.router.rows();
    (
        repacked_len(
            layer.gate_up.shape().0,
            layer.gate_up.range().len() / count,
            gate_shape.1,
        ),
        repacked_len(
            layer.down.shape().0,
            layer.down.range().len() / count,
            down_shape.1,
        ),
    )
}

/// A peer GPU that holds expert slots and its own hit buffers.
struct Peer {
    ordinal: usize,
    device: Device,
    access: PeerAccess,
    input: Vector,
    // Keep an untracked cross-device copy's source alive even on a launch error.
    prefill_source: Option<Arc<Vector>>,
    decode: DecodeHitPacket,
    buffers: HitBuffers,
    hits: bool,
}

/// One aligned copy for a peer's decode input, ranks and projection task tables.
struct DecodeHitPacket {
    host: PinnedHostSlice<u64>,
    device: CudaSlice<u64>,
    ranks_start: usize,
    tasks_start: usize,
    // On a launch error the download event may not cover this upload.
    upload_without_download: bool,
}

impl DecodeHitPacket {
    fn new(device: &Device, width: usize, top: usize) -> Result<Self> {
        let ranks_start = width.div_ceil(2);
        let tasks_start = ranks_start + top.div_ceil(2);
        let words = tasks_start + 4 * top;
        Ok(Self {
            host: device.pinned(words)?,
            device: device.buffer(words)?,
            ranks_start,
            tasks_start,
            upload_without_download: false,
        })
    }

    fn upload(
        &mut self,
        stream: &Arc<CudaStream>,
        downloaded: Option<&CudaEvent>,
        input: &[f32],
        ranks: &[u32],
        tasks: &[u64],
    ) -> Result<()> {
        if self.upload_without_download {
            stream.synchronize()?;
        } else if let Some(downloaded) = downloaded {
            downloaded.synchronize()?;
        }
        let host = self.host.as_mut_slice()?;
        let (input_words, rest) = host.split_at_mut(self.ranks_start);
        let (rank_words, task_words) = rest.split_at_mut(self.tasks_start - self.ranks_start);
        ensure!(
            input.len() <= input_words.len() * 2 && ranks.len() <= rank_words.len() * 2,
            "peer decode packet rows"
        );
        // CUDA reads these words as the original FP32 and u32 arrays. The destination
        // ranges are separately aligned, disjoint, and large enough by the check above.
        unsafe {
            input
                .as_ptr()
                .copy_to_nonoverlapping(input_words.as_mut_ptr().cast(), input.len());
            ranks
                .as_ptr()
                .copy_to_nonoverlapping(rank_words.as_mut_ptr().cast(), ranks.len());
        }
        task_words
            .get_mut(..tasks.len())
            .context("peer decode task words")?
            .copy_from_slice(tasks);
        self.upload_without_download = true;
        stream.memcpy_htod(&self.host, &mut self.device)?;
        Ok(())
    }
}

/// One device's share of the expert pool, for startup output.
pub struct PoolDevice {
    pub ordinal: usize,
    pub slots: usize,
    pub staging_slots: usize,
    pub cache_mib: usize,
}

/// Each device keeps its base budget plus the bytes still lent by unallocated K/V.
struct KvLoan {
    base_policy_bytes: Vec<Option<usize>>,
    total_demand: usize,
    /// (model demand in bytes, bytes per slot), indexed by policy class.
    classes: Vec<(usize, usize)>,
}

impl KvLoan {
    fn trim(
        &self,
        policy: &mut Policy,
        ordinal: usize,
        base: usize,
        budget: usize,
        spare: &mut usize,
    ) -> Result<Vec<usize>> {
        let mut removed = Vec::new();
        let mut used = 0;
        for (class, &(demand, stride)) in self.classes.iter().enumerate() {
            let keep = budget_slots(budget, demand, stride, self.total_demand);
            let count = policy.trim_device(ordinal, class, keep, &mut removed)?;
            used += count * stride;
        }
        *spare = base.saturating_sub(used);
        Ok(removed)
    }
}

pub(super) struct PolicySlots {
    counts: Vec<Vec<usize>>,
    base_resident_bytes: u64,
    spare: Vec<usize>,
    pub(super) balanced: bool,
}

fn budget_slots(budget: usize, demand: usize, stride: usize, total: usize) -> usize {
    let share = (budget as u128 * demand as u128 / total as u128) as usize;
    share / stride
}

fn balanced_budgets(
    budgets: &[usize],
    total_demand: usize,
    loads: &[(u128, u128)],
) -> Option<Vec<usize>> {
    let capacity = budgets
        .iter()
        .try_fold(0usize, |total, &budget| total.checked_add(budget))?;
    if budgets.len() < 2 || budgets.len() != loads.len() || capacity < total_demand {
        return None;
    }
    let demand = total_demand as u128;
    let share = |level: u128, (&budget, &(fixed, experts)): (&usize, &(u128, u128))| {
        let share = level.saturating_sub(fixed).saturating_mul(demand) / experts.max(1);
        usize::try_from(share).map_or(budget, |share| share.min(budget))
    };
    let covers = |level: u128| {
        budgets
            .iter()
            .zip(loads)
            .try_fold(0usize, |total, device| {
                total.checked_add(share(level, device))
            })
            .is_none_or(|total| total >= total_demand)
    };
    let mut high = loads
        .iter()
        .map(|&(fixed, experts)| fixed.saturating_add(experts))
        .max()?;
    let mut low = 0;
    while low < high {
        let middle = low + (high - low) / 2;
        if covers(middle) {
            high = middle;
        } else {
            low = middle + 1;
        }
    }
    let mut shares: Vec<_> = budgets
        .iter()
        .zip(loads)
        .map(|device| share(high, device))
        .collect();
    *shares.first_mut()? = *budgets.first()?;
    Some(shares)
}

fn expert_balance_loads(
    tunings: &[Tuning],
    placement: &Placement,
    sliding_visits: u128,
    full_visits: u128,
    routes_per_token: u128,
    measured_expert_loads: &[u128],
) -> Vec<(u128, u128)> {
    let full_pages = placement.host_indices().len()
        + (0..tunings.len())
            .map(|index| placement.indices(index).len())
            .sum::<usize>();
    tunings
        .iter()
        .enumerate()
        .map(|(index, tuning)| {
            let attention = tuning.attention_ns_per_token_visit as u128;
            let mut fixed = (full_visits * attention * placement.indices(index).len() as u128)
                .checked_div(full_pages as u128)
                .unwrap_or(0);
            if index == 0 {
                fixed += (sliding_visits + full_visits) * tuning.dense_ns_per_token_visit as u128
                    + sliding_visits * attention;
            }
            let experts = measured_expert_loads
                .get(index)
                .copied()
                .unwrap_or_else(|| routes_per_token * u128::from(tuning.gpu_ns_per_route));
            (fixed, experts)
        })
        .collect()
}

fn measured_expert_load(
    costs: &DeviceCosts,
    format_demand: &HashMap<String, usize>,
    total_demand: usize,
    routes_per_token: u128,
) -> u128 {
    let weighted: u128 = costs
        .experts
        .iter()
        .filter_map(|expert| {
            format_demand
                .get(&expert.format)
                .map(|&demand| demand as u128 * u128::from(expert.decode_ns_per_hit))
        })
        .sum();
    let demand = total_demand as u128;
    match (weighted.checked_div(demand), weighted.checked_rem(demand)) {
        (Some(whole), Some(part)) => whole * routes_per_token + part * routes_per_token / demand,
        _ => 0,
    }
}

fn scaled_expert_loads(estimated: &[u128], measured: &[u128]) -> Vec<u128> {
    let estimated_total: u128 = estimated.iter().sum();
    let measured_total: u128 = measured.iter().sum();
    if measured.len() != estimated.len()
        || measured.contains(&0)
        || estimated.contains(&0)
        || measured_total == 0
    {
        return estimated.to_vec();
    }
    let scaled: Vec<_> = measured
        .iter()
        .map(|&measured| measured.saturating_mul(estimated_total) / measured_total)
        .collect();
    let close = scaled
        .iter()
        .zip(estimated)
        .all(|(&scaled, &estimated)| scaled.abs_diff(estimated).saturating_mul(20) <= estimated);
    if close { estimated.to_vec() } else { scaled }
}

fn slot_bytes(counts: &[usize], classes: &[(usize, usize)]) -> usize {
    counts
        .iter()
        .zip(classes)
        .map(|(&count, &(_, stride))| count * stride)
        .sum()
}

fn permanent_slot_counts(
    budgets: &[usize],
    classes: &[(usize, usize)],
    total_demand: usize,
    primary_last: bool,
) -> (Vec<Vec<usize>>, Vec<usize>) {
    let mut remaining: Vec<_> = classes
        .iter()
        .map(|&(demand, stride)| demand / stride)
        .collect();
    let mut counts = vec![vec![0; classes.len()]; budgets.len()];
    let split = usize::from(primary_last && !budgets.is_empty());
    let (primary, peers) = counts.split_at_mut(split);
    let (primary_budget, peer_budgets) = budgets.split_at(split);
    for (counts, &budget) in peers
        .iter_mut()
        .chain(primary)
        .zip(peer_budgets.iter().chain(primary_budget))
    {
        for ((count, &(demand, stride)), remaining) in
            counts.iter_mut().zip(classes).zip(&mut remaining)
        {
            *count = budget_slots(budget, demand, stride, total_demand).min(*remaining);
            *remaining -= *count;
        }
    }
    (counts, remaining)
}

fn policy_slot_counts(
    budgets: &[usize],
    classes: &[(usize, usize)],
    total_demand: usize,
    loans: &[usize],
    loads: &[(u128, u128)],
) -> Result<PolicySlots> {
    ensure!(budgets.len() == loans.len(), "expert K/V loan device count");
    let balanced = balanced_budgets(budgets, total_demand, loads).and_then(|shares| {
        let (mut counts, mut remaining) =
            permanent_slot_counts(&shares, classes, total_demand, true);
        let (primary, peers) = counts.split_first_mut()?;
        let (primary_budget, peer_budgets) = budgets.split_first()?;
        for (counts, &budget) in peers
            .iter_mut()
            .chain([primary])
            .zip(peer_budgets.iter().chain([primary_budget]))
        {
            let mut spare = budget.saturating_sub(slot_bytes(counts, classes));
            for ((count, &(_, stride)), remaining) in
                counts.iter_mut().zip(classes).zip(&mut remaining)
            {
                let extra = (spare / stride).min(*remaining);
                *count += extra;
                *remaining -= extra;
                spare -= extra * stride;
            }
        }
        remaining
            .iter()
            .all(|&count| count == 0)
            .then_some((counts, remaining))
    });
    let is_balanced = balanced.is_some();
    let (mut counts, mut remaining) =
        balanced.unwrap_or_else(|| permanent_slot_counts(budgets, classes, total_demand, false));
    let base_resident_bytes = counts
        .iter()
        .map(|counts| slot_bytes(counts, classes) as u64)
        .sum();
    let loans = if is_balanced { &[] } else { loans };
    // Place permanent slots before any loans, so temporary slots on one device
    // never displace permanent slots on another.
    for ((counts, &budget), &loan) in counts.iter_mut().zip(budgets).zip(loans) {
        let budget = budget
            .checked_add(loan)
            .context("expert K/V loan overflow")?;
        for ((count, &(demand, stride)), remaining) in
            counts.iter_mut().zip(classes).zip(&mut remaining)
        {
            let with_loan = budget_slots(budget, demand, stride, total_demand);
            let extra = (with_loan - *count).min(*remaining);
            *count += extra;
            *remaining -= extra;
        }
    }
    let spare = budgets
        .iter()
        .zip(&counts)
        .map(|(&budget, counts)| budget.saturating_sub(slot_bytes(counts, classes)))
        .collect();
    Ok(PolicySlots {
        counts,
        base_resident_bytes,
        spare,
        balanced: is_balanced,
    })
}

fn staging_device(budgets: &[usize]) -> Option<usize> {
    let first_budgeted_peer = budgets
        .iter()
        .enumerate()
        .skip(1)
        .find(|&(_, &budget)| budget != 0);
    match first_budgeted_peer {
        None => Some(0),
        Some((1, _)) => Some(1),
        Some(_) => None,
    }
}

/// VRAM a long prefill borrows from the expert cache (`ExpertCache::lend_for_prefill`):
/// policy slots taken out of the cache, and extra staging slots added after the
/// policy and staging slots. Prefill's own buffers grow with the chunk, and at large
/// chunks nearly every expert of a layer is routed, so a bigger staging ring streams
/// what the CPU would otherwise compute.
pub(super) struct PrefillLease {
    /// `(slot, class, device, gate_up bytes, down bytes)` of each lent policy slot.
    lent: Vec<(usize, usize, usize, usize, usize)>,
    extra_staging: usize,
}

impl PrefillLease {
    pub(super) fn lent_slots(&self) -> usize {
        self.lent.len()
    }

    pub(super) fn extra_staging(&self) -> usize {
        self.extra_staging
    }
}

struct PrefillPlan {
    lent: Vec<(usize, usize, usize, usize, usize)>,
    spare_slots: usize,
    want: Vec<usize>,
    extra: Vec<usize>,
    freed: Vec<usize>,
}

impl PrefillPlan {
    fn lent_slots(&self) -> usize {
        self.lent.len()
    }

    fn lend(
        &self,
        policy: &mut Policy,
        mut take: impl FnMut(usize) -> Result<()>,
    ) -> Result<usize> {
        let mut lent = 0;
        for &(slot, class, _, _, _) in &self.lent {
            ensure!(policy.lend(slot)? == class, "planned prefill slot class");
            take(slot)?;
            lent += 1;
        }
        Ok(lent)
    }
}

fn prefill_loan_plan(
    policy: &Policy,
    slot: impl Fn(usize) -> Option<(usize, usize, usize)>,
    staged: impl IntoIterator<Item = Option<usize>>,
    stride: usize,
    shares: &[usize],
    spare: &[usize],
    bytes: usize,
) -> Result<PrefillPlan> {
    ensure!(stride != 0, "expert staging slot size is zero");
    let mut held = vec![0usize; shares.len()];
    for device in staged {
        let device = device.context("staging slot")?;
        *held.get_mut(device).context("staging device")? += 1;
    }
    let extra: Vec<_> = shares
        .iter()
        .zip(&held)
        .map(|(&share, &held)| share.saturating_mul(2).saturating_sub(held))
        .collect();
    let want: Vec<_> = extra
        .iter()
        .enumerate()
        .map(|(ordinal, &extra)| {
            extra
                .saturating_mul(stride)
                .saturating_add(if ordinal == 0 { bytes } else { 0 })
        })
        .collect();
    let mut lent = Vec::new();
    let mut freed: Vec<_> = (0..want.len())
        .map(|device| spare.get(device).copied().unwrap_or(0))
        .collect();
    let spare_slots = freed
        .iter()
        .zip(&want)
        .map(|(&spare, &want)| spare.min(want))
        .fold(0usize, usize::saturating_add)
        / stride;
    for index in (0..policy.resident.len()).rev() {
        let Some((device, gate, down)) = slot(index) else {
            continue;
        };
        let (Some(&need), Some(have)) = (want.get(device), freed.get_mut(device)) else {
            continue;
        };
        if *have >= need {
            continue;
        }
        let class = policy
            .class_slots
            .iter()
            .position(|slots| slots.contains(&index))
            .context("lent cache slot class")?;
        *have = have.saturating_add(gate.saturating_add(down));
        lent.push((index, class, device, gate, down));
    }
    let extra: Vec<_> = extra
        .iter()
        .enumerate()
        .map(|(device, &extra)| {
            let spare = freed
                .get(device)
                .copied()
                .unwrap_or(0)
                .saturating_sub(if device == 0 { bytes } else { 0 });
            extra.min(spare / stride)
        })
        .collect();
    Ok(PrefillPlan {
        lent,
        spare_slots,
        want,
        extra,
        freed,
    })
}

pub(super) struct ExpertCache {
    spare: Vec<usize>,
    policy: Policy,
    slots: Vec<Option<Slot>>,
    kv_loan: Option<KvLoan>,
    /// Slot indices outside the policy, for prefill misses.
    staged: Vec<usize>,
    /// What each staging slot holds, `(physical layer, expert)`, and when it was last
    /// used. Weights belong to the physical layer, so a later pass over the same layer
    /// reuses a staged expert that is still held without copying it again.
    staged_keys: Vec<Option<(Key, usize)>>,
    staging_shape: (usize, usize),
    prefill_rings: Option<Vec<PrefillRing>>,
    refill_queue: VecDeque<Admission>,
    stage_clock: usize,
    /// Decode tokens snapshotted so far; tags slot uploads for `snapshot_decode`.
    decode_tokens: u64,
    mirror: Option<ExpertMirror>,
    /// Uploaders indexed by CUDA device ordinal, one per device with cache slots.
    uploaders: Vec<Option<Uploader>>,
    /// Every GPU above device 0 with policy or staging slots, in ordinal order.
    peers: Vec<Peer>,
    tunings: Vec<Tuning>,
    route_ns: Vec<Vec<u64>>,
    pub stats: CacheStats,
}

impl ExpertCache {
    pub(super) fn set_costs(&mut self, devices: &[DeviceCosts], formats: &[String]) -> Result<()> {
        ensure!(
            devices.len() == self.tunings.len(),
            "expected costs for {} CUDA devices, got {}",
            self.tunings.len(),
            devices.len()
        );
        let route_ns = devices
            .iter()
            .enumerate()
            .map(|(ordinal, costs)| {
                formats
                    .iter()
                    .map(|format| {
                        costs
                            .experts
                            .iter()
                            .find(|expert| expert.format == *format)
                            .map(|expert| expert.prefill_ns_per_route)
                            .with_context(|| {
                                format!(
                                    "CUDA device {ordinal} has no cost for expert format {format}"
                                )
                            })
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        for (tuning, costs) in self.tunings.iter_mut().zip(devices) {
            tuning.set_costs(costs);
        }
        self.route_ns = route_ns;
        Ok(())
    }

    pub(super) fn restart_at(&mut self, position: usize) {
        // The sequence continues from an earlier position, but the warm experts and
        // their counts survive.
        self.policy.epoch = position / AGE_INTERVAL;
    }
}

pub(super) struct ExpertCachePlan {
    budgets: Vec<usize>,
    loans: Vec<usize>,
    policy_budgets: Vec<usize>,
    reserved_host_kv: u64,
    experts_per_layer: Vec<usize>,
    sizes: Vec<(usize, usize)>,
    formats: Vec<(usize, usize)>,
    layer_bytes: Vec<usize>,
    class_sizes: Vec<(usize, usize)>,
    format_demand: HashMap<String, usize>,
    total_demand: usize,
    staging_device: Option<usize>,
    staging_count: usize,
    staging_shape: (usize, usize),
    scratch: usize,
    sliding_visits: u128,
    full_visits: u128,
    routes_per_token: u128,
}

impl ExpertCachePlan {
    /// Base budgets and unallocated K/V loans, in bytes and CUDA ordinal order.
    pub(super) fn new(
        model: &Model,
        budgets: &[usize],
        loans: &[usize],
        reserved_host_kv: u64,
    ) -> Result<Self> {
        let mut experts_per_layer = Vec::new();
        let mut sizes = Vec::new();
        let mut scratch = 0;
        // The model has already attached any scales to its tensors. Read the
        // names to detect their presence even when all factors equal 1.
        let gguf = model
            .experts
            .is_none()
            .then(|| Gguf::parse(&model.map))
            .transpose()?;
        for (index, layer) in model.layers.iter().enumerate() {
            let count = layer.router.rows();
            ensure!(count != 0, "model layer has no experts");
            experts_per_layer.push(count);
            if let Some(gguf) = &gguf {
                for (tensor, name) in [
                    (layer.gate_up, "ffn_gate_up_exps"),
                    (layer.down, "ffn_down_exps"),
                ] {
                    let format = match tensor.shape().0 {
                        Kind::Q8 => "Q8_0",
                        Kind::Iq4Nl => "IQ4_NL",
                        Kind::Q5K => "Q5_K",
                        _ => continue,
                    };
                    ensure!(
                        !gguf
                            .tensors
                            .contains_key(format!("blk.{index}.{name}.scale").as_str()),
                        "{format} experts with a .scale are not supported on CUDA yet"
                    );
                }
            }
            ensure!(
                repackable(model.config.width) && repackable(layer.expert_width),
                "the CUDA expert cache requires expert widths divisible by 128"
            );
            sizes.push((
                repacked_len(
                    layer.gate_up.shape().0,
                    layer.gate_up.range().len() / count,
                    2 * layer.expert_width,
                ),
                repacked_len(
                    layer.down.shape().0,
                    layer.down.range().len() / count,
                    model.config.width,
                ),
            ));
            scratch = scratch
                .max(model.config.width * layer.experts_used * PREFILL_CHUNK * size_of::<f32>());
        }

        // One slot class per expert size. Each device's budget is split in proportion
        // to each class's total expert bytes, so every cached layer keeps about the
        // same fraction of its experts resident whatever its format.
        let mut formats: Vec<(usize, usize)> = sizes.clone();
        formats.sort_unstable();
        formats.dedup();
        let layer_bytes = sizes
            .iter()
            .zip(&experts_per_layer)
            .map(|(&(gate, down), &count)| {
                gate.checked_add(down)
                    .and_then(|stride| stride.checked_mul(count))
                    .context("expert cache layer size overflow")
            })
            .collect::<Result<Vec<_>>>()?;
        let demand: Vec<usize> = formats
            .iter()
            .map(|format| {
                sizes
                    .iter()
                    .zip(&layer_bytes)
                    .filter(|(size, _)| *size == format)
                    .try_fold(0usize, |total, (_, &bytes)| {
                        total
                            .checked_add(bytes)
                            .context("expert cache format size overflow")
                    })
            })
            .collect::<Result<_>>()?;
        let total_demand = demand.iter().try_fold(0usize, |total, &size| {
            total
                .checked_add(size)
                .context("expert cache total size overflow")
        })?;
        ensure!(total_demand > 0, "model has no expert weights");

        let mut format_demand = HashMap::new();
        for (layer, &bytes) in model.layers.iter().zip(&layer_bytes) {
            *format_demand.entry(layer_expert_format(layer)).or_insert(0) += bytes;
        }
        let (largest_gate, largest_down) = formats
            .iter()
            .fold((0, 0), |(gate, down), &(g, d)| (gate.max(g), down.max(d)));
        let staging_device = staging_device(budgets);
        let staging_stride = largest_gate
            .checked_add(largest_down)
            .context("expert staging slot size overflow")?;
        // For a small single-card budget, leave room for at least one policy slot.
        // A format with N experts gets 1/N of total demand for one of its slots.
        let first_slot_budget = formats
            .iter()
            .zip(&demand)
            .map(|(&(gate, down), &bytes)| total_demand.div_ceil(bytes / (gate + down)))
            .min()
            .context("expert cache has no slot classes")?;
        let mut policy_budgets = budgets.to_vec();
        // Size staging from the base budget only: it cannot be reclaimed.
        let staging_count = if let Some(index) = staging_device {
            let budget = policy_budgets
                .get_mut(index)
                .context("expert staging budget")?;
            let keep = if index == 0 { first_slot_budget } else { 0 };
            let count = STAGED_SLOTS.min(budget.saturating_sub(keep) / staging_stride);
            *budget -= count * staging_stride;
            count
        } else {
            0
        };
        let class_sizes: Vec<_> = demand
            .iter()
            .zip(&formats)
            .map(|(&demand, &(gate, down))| (demand, gate + down))
            .collect();
        let schedule = model.schedule();
        let token_visits = schedule.visits().len() as u128;
        let (sliding_visits, routes_per_token) =
            schedule
                .visits()
                .iter()
                .try_fold((0, 0), |(sliding, routes), visit| {
                    let layer = model
                        .layers
                        .get(visit.layer)
                        .context("expert balance visit layer")?;
                    Ok::<_, anyhow::Error>((
                        sliding + u128::from(layer.sliding),
                        routes + layer.experts_used as u128,
                    ))
                })?;
        Ok(Self {
            budgets: budgets.to_vec(),
            loans: loans.to_vec(),
            policy_budgets,
            reserved_host_kv,
            experts_per_layer,
            sizes,
            formats,
            layer_bytes,
            class_sizes,
            format_demand,
            total_demand,
            staging_device,
            staging_count,
            staging_shape: (largest_gate, largest_down),
            scratch,
            sliding_visits,
            full_visits: token_visits - sliding_visits,
            routes_per_token,
        })
    }

    pub(super) fn policy(
        &self,
        pool: &Pool,
        placement: &Placement,
        devices: &[DeviceCosts],
    ) -> Result<PolicySlots> {
        let tunings: Vec<_> = pool.devices().map(|device| device.tuning).collect();
        let estimated: Vec<_> = tunings
            .iter()
            .map(|tuning| self.routes_per_token * u128::from(tuning.gpu_ns_per_route))
            .collect();
        let measured: Vec<_> = devices
            .iter()
            .map(|costs| {
                measured_expert_load(
                    costs,
                    &self.format_demand,
                    self.total_demand,
                    self.routes_per_token,
                )
            })
            .collect();
        let expert_loads = if measured.is_empty() {
            Vec::new()
        } else {
            scaled_expert_loads(&estimated, &measured)
        };
        let loads = expert_balance_loads(
            &tunings,
            placement,
            self.sliding_visits,
            self.full_visits,
            self.routes_per_token,
            &expert_loads,
        );
        policy_slot_counts(
            &self.policy_budgets,
            &self.class_sizes,
            self.total_demand,
            &self.loans,
            &loads,
        )
    }
}

impl PolicySlots {
    pub(super) fn should_replace(&self, current: Option<&Self>) -> bool {
        self.balanced && current.is_none_or(|current| self.counts != current.counts)
    }
}

impl ExpertCache {
    pub(super) fn new(
        pool: &Pool,
        model: &Model,
        plan: &ExpertCachePlan,
        policy: &PolicySlots,
    ) -> Result<Self> {
        let ExpertCachePlan {
            budgets,
            loans,
            policy_budgets,
            reserved_host_kv,
            experts_per_layer,
            sizes,
            formats,
            layer_bytes,
            class_sizes,
            total_demand,
            staging_device,
            staging_count,
            staging_shape: (largest_gate, largest_down),
            scratch,
            ..
        } = plan;
        let PolicySlots {
            counts,
            base_resident_bytes,
            spare,
            balanced,
        } = policy;
        let tunings: Vec<_> = pool.devices().map(|device| device.tuning).collect();
        ensure!(
            budgets.len() == loans.len() && budgets.len() == tunings.len(),
            "expert cache budgets and K/V loans must match the CUDA device count"
        );
        let route_ns = tunings
            .iter()
            .map(|tuning| vec![tuning.gpu_ns_per_route; model.layers.len()])
            .collect();
        let device = pool.primary();
        let mut slots = Vec::new();
        let mut staged = Vec::new();
        let mut format_slots = vec![Vec::new(); formats.len()];
        let mut uploaders = (0..budgets.len()).map(|_| None).collect::<Vec<_>>();
        let staging_stride = largest_gate + largest_down;
        for (index, counts) in counts.iter().enumerate() {
            let has_staging = Some(index) == *staging_device && *staging_count != 0;
            if !has_staging && counts.iter().all(|&count| count == 0) {
                continue;
            }
            let target = pool.get(index).context("missing expert cache device")?;
            let mut bytes: usize = counts
                .iter()
                .zip(formats)
                .map(|(count, (gate, down))| count * (gate + down))
                .sum();
            if has_staging {
                bytes += staging_count * staging_stride;
            }
            let (free, _) = target.stream.context().mem_get_info()?;
            let reserve = 256 * MIB + scratch;
            ensure!(
                bytes <= free.saturating_sub(reserve),
                "expert cache on CUDA device {index} needs {} MiB, with {} MiB available after reserving CUDA scratch and desktop headroom",
                bytes.div_ceil(MIB),
                free.saturating_sub(reserve) / MIB
            );
            for ((&count, &(gate_bytes, down_bytes)), class) in
                counts.iter().zip(formats).zip(&mut format_slots)
            {
                for _ in 0..count {
                    class.push(slots.len());
                    let matrix = |bytes| -> Result<Matrix> {
                        Ok(Matrix {
                            data: target
                                .buffer(bytes)
                                .context("could not allocate requested CUDA expert cache")?,
                            kind: KIND_Q8_REPACKED,
                            width: 0,
                            rows: 0,
                        })
                    };
                    slots.push(Some(Slot {
                        device: index,
                        gate_up: matrix(gate_bytes)?,
                        down: matrix(down_bytes)?,
                        content: None,
                        ready: None,
                        uploaded_token: None,
                        released: None,
                    }));
                }
            }
            let uploader = Uploader {
                stream: target.stream.context().new_stream()?,
                staging: Vec::new(),
                next_staging: 0,
            };
            *uploaders.get_mut(index).context("expert cache device")? = Some(uploader);
        }
        // Staging slots use the same index space, after the policy slots.
        if let Some(index) = *staging_device {
            let target = pool.get(index).context("missing expert staging device")?;
            for _ in 0..*staging_count {
                staged.push(slots.len());
                let matrix = |bytes| -> Result<Matrix> {
                    Ok(Matrix {
                        data: target
                            .buffer(bytes)
                            .context("could not allocate CUDA expert staging slots")?,
                        kind: KIND_Q8_REPACKED,
                        width: 0,
                        rows: 0,
                    })
                };
                slots.push(Some(Slot {
                    device: index,
                    gate_up: matrix(*largest_gate)?,
                    down: matrix(*largest_down)?,
                    content: None,
                    ready: None,
                    uploaded_token: None,
                    released: None,
                }));
            }
        }

        let mut class_slots = Vec::new();
        let mut class_of_format = vec![None; formats.len()];
        let mut loan_classes = Vec::new();
        for (index, (slots, size)) in format_slots.into_iter().zip(class_sizes).enumerate() {
            if !slots.is_empty() {
                *class_of_format
                    .get_mut(index)
                    .context("expert cache format")? = Some(class_slots.len());
                class_slots.push(slots);
                loan_classes.push(*size);
            }
        }
        ensure!(
            !class_slots.is_empty(),
            "expert cache budget is too small for one expert of each format"
        );
        let classes: Vec<_> = sizes
            .iter()
            .map(|size| {
                formats
                    .iter()
                    .position(|format| format == size)
                    .and_then(|index| class_of_format.get(index).copied().flatten())
            })
            .collect();
        let top = model
            .layers
            .iter()
            .map(|layer| layer.experts_used)
            .max()
            .unwrap_or(0);
        let routes = PREFILL_CHUNK_MAX * top;
        let peers = pool
            .decode_peers()
            .filter(|&(ordinal, _, _)| uploaders.get(ordinal).is_some_and(Option::is_some))
            .map(|(ordinal, device, access)| -> Result<Peer> {
                Ok(Peer {
                    ordinal,
                    access,
                    input: device.buffer(PREFILL_CHUNK_MAX * model.config.width)?,
                    prefill_source: None,
                    decode: DecodeHitPacket::new(device, model.config.width, top)?,
                    buffers: HitBuffers::new(device, model.config.width, routes, 0, 0)?,
                    device: device.clone(),
                    hits: false,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        for peer in &peers {
            peer.device.stream.synchronize()?;
        }
        let memory = HostMemory::read()?;
        let file_bytes = model.gguf_file_bytes();
        // Experts resident in a GPU cache are not read through the map.
        // Budget the mirror for the experts still resident at full context, so
        // returning the loan does not increase host RAM pressure beyond the plan.
        let mut visits = vec![0; model.layers.len()];
        for visit in model.schedule().visits() {
            *visits
                .get_mut(visit.layer)
                .context("expert mirror visit layer")? += 1;
        }
        let plan = plan_mirror(
            memory,
            file_bytes.saturating_sub(*base_resident_bytes),
            // Initial host pages are already pinned and not available.
            // Reserve the rest here so the mirror cannot claim them.
            *reserved_host_kv,
            classes
                .iter()
                .zip(layer_bytes)
                .zip(visits)
                .map(|((class, &bytes), visits)| (class.map(|_| bytes as u64), visits)),
        );
        let budget_mib = plan.budget / MIB as u64;
        let (mirror, summary) = if plan.mirrored == 0 {
            (
                None,
                format!("off, no cached layer fits the {budget_mib} MiB pin budget"),
            )
        } else {
            let layout = MirrorLayout::new(
                classes
                    .iter()
                    .zip(experts_per_layer.iter().copied())
                    .zip(sizes.iter().copied())
                    .zip(plan.layers)
                    .map(|(((&class, count), size), selected)| {
                        (class.filter(|_| selected), count, size)
                    }),
                class_slots.len(),
            )?;
            let mib = layout.total_bytes as f64 / MIB as f64;
            match ExpertMirror::build(device, model, layout)? {
                Some((mirror, elapsed)) => {
                    let layers = if plan.mirrored == plan.cached {
                        format!("all {} cached layers", plan.cached)
                    } else {
                        format!(
                            "{} of {} cached layers by visit count, {budget_mib} MiB pin budget",
                            plan.mirrored, plan.cached
                        )
                    };
                    (
                        Some(mirror),
                        format!(
                            "{mib:.0} MiB, {layers}, filled in {:.2} s",
                            elapsed.as_secs_f64()
                        ),
                    )
                }
                None => (None, format!("off, could not pin the planned {mib:.0} MiB")),
            }
        };
        let use_staging = mirror.is_none() || plan.mirrored < plan.cached;
        if use_staging {
            for (index, uploader) in uploaders.iter_mut().enumerate() {
                let Some(uploader) = uploader else { continue };
                let target = if index == 0 {
                    device
                } else {
                    &peers
                        .iter()
                        .find(|peer| peer.ordinal == index)
                        .context("missing expert upload device")?
                        .device
                };
                uploader.staging = (0..STAGING_BUFFERS)
                    .map(|_| {
                        Ok(Staging {
                            gate_up: target.pinned(*largest_gate)?,
                            down: target.pinned(*largest_down)?,
                            uploaded: None,
                        })
                    })
                    .collect::<Result<_>>()?;
            }
        }
        eprintln!(
            "Pinned expert mirror: {summary} (host RAM {:.1} GiB, {:.1} GiB available, {:.1} GiB of the model file read by the CPU){}",
            memory.total as f64 / GIB as f64,
            memory.available as f64 / GIB as f64,
            file_bytes.saturating_sub(*base_resident_bytes) as f64 / GIB as f64,
            if use_staging {
                "; using upload staging buffers"
            } else {
                ""
            }
        );
        let devices = slots
            .iter()
            .take(slots.len() - staged.len())
            .flatten()
            .map(|slot| slot.device)
            .collect();
        let mut cache = Self {
            policy: Policy::new(
                experts_per_layer.iter().copied(),
                classes,
                class_slots,
                devices,
            ),
            slots,
            kv_loan: (!*balanced && loans.iter().any(|&loan| loan != 0)).then(|| KvLoan {
                base_policy_bytes: policy_budgets
                    .iter()
                    .zip(loans)
                    .map(|(&base, &loan)| (loan != 0).then_some(base))
                    .collect(),
                total_demand: *total_demand,
                classes: loan_classes,
            }),
            staged_keys: vec![None; staged.len()],
            staged,
            staging_shape: (*largest_gate, *largest_down),
            prefill_rings: None,
            refill_queue: VecDeque::new(),
            stage_clock: 0,
            decode_tokens: 0,
            mirror,
            uploaders,
            peers,
            tunings,
            route_ns,
            stats: CacheStats::new(budgets.len(), top),
            spare: spare.clone(),
        };
        // Preload the cache at start: a chat prefill that reuses the prompt's experts
        // misses 32% of its routes on an empty cache, and those misses run on the
        // CPU. Every slot on every device is filled. On two GTX 1080s, that raised
        // chat prefill (110 tokens) from 46 to 76 tokens/s, chat decode from 28.3 to
        // 31.4 tokens/s, a 2,000-token code prompt's prefill from 170 to 196
        // tokens/s, and cut the first 4,096 opencode tokens' prefill from 22.08 to
        // 20.95 s. It costs some decode speed: preloaded experts keep their slot-count
        // split, so more decode hits land on GPU 1 (65% against 53%) and warm decode
        // after a long prompt is 3 to 4% slower. These copies are setup, not run-time
        // traffic, so they stay out of `CacheStats`.
        for admission in cache.policy.preload()? {
            let layer = model
                .layers
                .get(admission.key.0)
                .with_context(|| format!("expert cache preload layer {}", admission.key.0))?;
            cache.copy_expert(model, layer, admission.slot, admission.key, false)?;
            cache.policy.install(admission)?;
        }
        Ok(cache)
    }

    fn drain(&self, pool: &Pool, ordinal: usize) -> Result<()> {
        pool.get(ordinal)
            .context("expert cache device")?
            .stream
            .synchronize()?;
        if let Some(uploader) = self.uploaders.get(ordinal).and_then(Option::as_ref) {
            uploader.stream.synchronize()?;
        }
        Ok(())
    }

    /// Reserves `bytes` for GPU 0's chunk buffers, then borrows the rest from each
    /// cache for its share of two visits' worth of staging slots.
    /// `return_prefill` drops the extra staging slots and queues the lent slots for refill.
    /// Count-based, so the same call lends the same slots.
    pub(super) fn lendable_bytes(&self, device: usize) -> usize {
        self.slots
            .iter()
            .take(self.policy.resident.len())
            .flatten()
            .filter(|slot| slot.device == device)
            .map(|slot| slot.gate_up.data.len() + slot.down.data.len())
            .sum::<usize>()
            .saturating_add(self.spare.get(device).copied().unwrap_or(0))
    }

    fn prefill_shares(&self, model: &Model, workload: PrefillWork<'_>) -> Result<Vec<usize>> {
        let active: Vec<_> = self.uploaders.iter().map(Option::is_some).collect();
        let mut shares = vec![0; active.len()];
        if self.peers.is_empty() {
            let experts = model
                .layers
                .iter()
                .map(|layer| layer.router.rows())
                .max()
                .context("model has no layers")?;
            for (share, &active) in shares.iter_mut().zip(&active) {
                *share = if active { experts } else { 0 };
            }
        } else {
            for (layer_index, layer) in model.layers.iter().enumerate() {
                let (gate, down) = expert_part_bytes(model, layer);
                let predicted = prefill_ring_shares(
                    self.visit_loads(workload, layer_index, layer.sliding),
                    &active,
                    layer.router.rows(),
                    gate + down,
                    workload.tokens * layer.experts_used,
                )?;
                for (share, predicted) in shares.iter_mut().zip(predicted) {
                    *share = (*share).max(predicted);
                }
            }
        }
        Ok(shares)
    }

    fn prefill_plan(
        &self,
        bytes: usize,
        model: &Model,
        workload: PrefillWork<'_>,
    ) -> Result<PrefillPlan> {
        let (gate, down) = self.staging_shape;
        let stride = gate
            .checked_add(down)
            .context("expert staging slot size overflow")?;
        let shares = self.prefill_shares(model, workload)?;
        prefill_loan_plan(
            &self.policy,
            |index| {
                self.slots
                    .get(index)
                    .and_then(Option::as_ref)
                    .map(|slot| (slot.device, slot.gate_up.data.len(), slot.down.data.len()))
            },
            self.staged.iter().map(|&index| {
                self.slots
                    .get(index)
                    .and_then(Option::as_ref)
                    .map(|slot| slot.device)
            }),
            stride,
            &shares,
            &self.spare,
            bytes,
        )
    }

    pub(super) fn predicted_lent_slots(
        &self,
        bytes: usize,
        model: &Model,
        workload: PrefillWork<'_>,
    ) -> Result<(usize, usize)> {
        let plan = self.prefill_plan(bytes, model, workload)?;
        let (gate, down) = self.staging_shape;
        let spare = self
            .spare
            .iter()
            .fold(0usize, |total, &spare| total.saturating_add(spare))
            / gate.saturating_add(down).max(1);
        let lent = plan.lent_slots();
        Ok((
            lent.saturating_add(plan.spare_slots),
            lent.saturating_add(spare),
        ))
    }

    pub(super) fn lend_for_prefill(
        &mut self,
        pool: &Pool,
        bytes: usize,
        model: &Model,
        workload: PrefillWork<'_>,
    ) -> Result<PrefillLease> {
        ensure!(self.prefill_rings.is_none(), "expert cache already lent");
        self.refill_queue.clear();
        let (gate, down) = self.staging_shape;
        let stride = gate + down;
        let plan = self.prefill_plan(bytes, model, workload)?;
        for (ordinal, &bytes) in plan.want.iter().enumerate() {
            if bytes != 0 {
                self.drain(pool, ordinal)?;
            }
        }
        let mut rings: Vec<_> = self
            .uploaders
            .iter()
            .map(|_| PrefillRing::default())
            .collect();
        for (position, &index) in self.staged.iter().enumerate() {
            let slot = self
                .slots
                .get(index)
                .and_then(Option::as_ref)
                .context("staging slot")?;
            rings
                .get_mut(slot.device)
                .context("staging device")?
                .positions
                .push(position);
        }
        {
            let ExpertCache { policy, slots, .. } = self;
            plan.lend(policy, |index| {
                slots
                    .get_mut(index)
                    .and_then(Option::take)
                    .map(|_| ())
                    .context("lent expert slot")
            })?;
        }
        let extra = plan.extra;
        let freed = plan.freed;
        let mut extra_staging = 0;
        for (device, ((ring, extra), freed)) in rings.iter_mut().zip(extra).zip(freed).enumerate() {
            // A small cache might not cover the whole loan. Do not grow the
            // staging allocation past the bytes this device actually lent.
            let spare = freed.saturating_sub(if device == 0 { bytes } else { 0 });
            let extra = extra.min(spare / stride);
            if extra == 0 {
                continue;
            }
            let target = pool.get(device).context("expert staging device")?;
            for _ in 0..extra {
                let matrix = |bytes| -> Result<Matrix> {
                    Ok(Matrix {
                        data: target
                            .buffer(bytes)
                            .context("could not allocate prefill staging slots")?,
                        kind: KIND_Q8_REPACKED,
                        width: 0,
                        rows: 0,
                    })
                };
                let slot = Slot {
                    device,
                    gate_up: matrix(gate)?,
                    down: matrix(down)?,
                    content: None,
                    ready: None,
                    uploaded_token: None,
                    released: None,
                };
                ring.positions.push(self.staged.len());
                self.staged.push(self.slots.len());
                self.staged_keys.push(None);
                self.slots.push(Some(slot));
                extra_staging += 1;
            }
        }
        self.prefill_rings = Some(rings);
        Ok(PrefillLease {
            lent: plan.lent,
            extra_staging,
        })
    }

    /// Drops the extra staging slots and reallocates the lent policy slots at their
    /// original indices. Queues the refill for decode without uploading any experts.
    pub(super) fn return_prefill(&mut self, pool: &Pool, lease: PrefillLease) -> Result<()> {
        self.prefill_rings = None;
        for (device, uploader) in self.uploaders.iter().enumerate() {
            if device == 0 || uploader.is_some() {
                self.drain(pool, device)?;
            }
        }
        pool.primary().stream.context().bind_to_thread()?;
        self.release_prefill_sources();
        for _ in 0..lease.extra_staging {
            let index = self.staged.pop().context("prefill staging slot")?;
            self.staged_keys.pop();
            ensure!(
                index + 1 == self.slots.len(),
                "prefill staging slots must be the last slots"
            );
            self.slots.pop();
        }
        let mut restored = Vec::with_capacity(lease.lent.len());
        for (index, class, device, gate, down) in lease.lent {
            let target = pool.get(device).context("lent expert slot device")?;
            let matrix = |bytes| -> Result<Matrix> {
                Ok(Matrix {
                    data: target
                        .buffer(bytes)
                        .context("could not reallocate a lent expert slot")?,
                    kind: KIND_Q8_REPACKED,
                    width: 0,
                    rows: 0,
                })
            };
            let slot = self.slots.get_mut(index).context("lent expert slot")?;
            ensure!(slot.is_none(), "lent expert slot {index} is occupied");
            *slot = Some(Slot {
                device,
                gate_up: matrix(gate)?,
                down: matrix(down)?,
                content: None,
                ready: None,
                uploaded_token: None,
                released: None,
            });
            self.policy.restore(index, class)?;
            restored.push((index, class));
        }
        self.refill_queue = self.policy.refill(&restored)?.into();
        Ok(())
    }

    /// Uploads a batch from the prefill refill queue after decode's own admissions.
    pub(super) fn refill_step(&mut self, model: &Model) -> Result<usize> {
        let mut uploaded = 0;
        while uploaded < REFILL_UPLOADS_PER_TOKEN {
            let Some(admission) = self.policy.next_refill(&mut self.refill_queue) else {
                break;
            };
            let layer = model
                .layers
                .get(admission.key.0)
                .context("refilled expert layer")?;
            self.upload(model, layer, admission, true)?;
            uploaded += 1;
        }
        Ok(uploaded)
    }

    pub(super) fn return_loan(
        &mut self,
        device: &Device,
        ordinal: usize,
        remaining: usize,
    ) -> Result<usize> {
        let Some(loan) = &self.kv_loan else {
            return Ok(0);
        };
        let Some(base) = *loan
            .base_policy_bytes
            .get(ordinal)
            .context("expert K/V loan device")?
        else {
            return Ok(0);
        };
        let Some(uploader) = self.uploaders.get(ordinal).and_then(Option::as_ref) else {
            return Ok(0);
        };
        ensure!(
            device.stream.context().ordinal() == ordinal,
            "expert K/V loan device mismatch"
        );
        let budget = base
            .checked_add(remaining)
            .context("expert K/V loan overflow")?;
        // Compute and uploads use these allocations without automatic event
        // tracking. Drain the target device's streams before dropping any slots.
        device.stream.synchronize()?;
        uploader.stream.synchronize()?;
        let spare = self.spare.get_mut(ordinal).context("expert spare device")?;
        let removed = loan.trim(&mut self.policy, ordinal, base, budget, spare)?;
        for &index in &removed {
            drop(
                self.slots
                    .get_mut(index)
                    .and_then(Option::take)
                    .context("returned expert slot")?,
            );
        }
        if !removed.is_empty() {
            self.refill_queue
                .retain(|admission| self.slots.get(admission.slot).is_some_and(Option::is_some));
        }
        Ok(removed.len())
    }

    fn decode_slot_pointers(&self, pool: &Pool) -> Result<Vec<(u32, [u64; 2])>> {
        // Staging slots too: after prefill they still hold its hottest misses, and
        // decode never rewrites them, so the table serves them as extra hits.
        self.slots
            .iter()
            .map(|slot| {
                let Some(slot) = slot else {
                    return Ok((u32::MAX, [0, 0]));
                };
                let target = pool.get(slot.device).context("decode slot device")?;
                Ok((
                    u32::try_from(slot.device)?,
                    [
                        slot.gate_up.data.device_ptr(&target.stream).0,
                        slot.down.data.device_ptr(&target.stream).0,
                    ],
                ))
            })
            .collect()
    }

    pub(super) fn decode_hits(&self, pool: &Pool, model: &Model) -> Result<DecodeHits> {
        DecodeHits::new(
            pool,
            model,
            &self.policy.classes,
            &self.decode_slot_pointers(pool)?,
        )
    }

    pub(super) fn refresh_decode_slots(&self, pool: &Pool, decode: &mut DecodeHits) -> Result<()> {
        decode.refresh_slots(&self.decode_slot_pointers(pool)?)
    }

    /// A slot is a hit once a whole token has passed since its upload started.
    /// Deciding by upload progress instead let DMA timing pick GPU or CPU for a
    /// route, and the two round differently, so cached decode did not repeat from
    /// run to run. Waiting for every upload instead cost one-card decode 3.5%. An
    /// upload that is somehow still in flight is ordered before the hit kernels by
    /// `wait`.
    pub(super) fn snapshot_decode(
        &mut self,
        table: &mut SlotTable,
        mut wait: impl FnMut(usize, &CudaEvent) -> Result<()>,
    ) -> Result<()> {
        self.decode_tokens += 1;
        let current = self.decode_tokens;
        // Staging slots follow the policy's slots and hold whatever they last
        // received, so their content is their resident key.
        let residents = self
            .policy
            .resident
            .iter()
            .map(|resident| resident.as_ref().map(|resident| resident.key));
        let staged = self
            .slots
            .get(self.policy.resident.len()..)
            .context("decode staging slots")?
            .iter()
            .map(|slot| slot.as_ref().and_then(|slot| slot.content));
        table.rebuild(
            residents
                .chain(staged)
                .zip(&self.slots)
                .map(|(key, slot)| -> Result<_> {
                    let Some(slot) = slot else {
                        ensure!(key.is_none(), "returned slot is still resident");
                        return Ok((None, None, false));
                    };
                    let ready = if key.is_some() && key == slot.content {
                        match &slot.ready {
                            Some(ready) if decode_upload_eligible(slot.uploaded_token, current) => {
                                if !ready.try_is_complete()? {
                                    wait(slot.device, ready)?;
                                }
                                true
                            }
                            _ => false,
                        }
                    } else {
                        false
                    };
                    Ok((key, slot.content, ready))
                }),
        )
    }

    pub(super) fn decode_reservations(&self) -> Vec<bool> {
        vec![false; self.policy.resident.len()]
    }

    pub(super) fn plan_decode(
        &mut self,
        (layer, position, top): (usize, usize, usize),
        work: &mut ExpertWork,
        table: &SlotTable,
        reserved: &mut [bool],
        queued: &mut Vec<Admission>,
    ) -> Result<()> {
        let admissions = self.policy.plan_reserved(
            layer,
            position,
            false,
            &mut work.groups,
            (1, reserved),
            None,
        )?;
        for admission in admissions {
            *reserved
                .get_mut(admission.slot)
                .context("decode admission slot")? = true;
            self.policy.install(admission)?;
            queued.push(admission);
        }
        // The live policy may already have evicted a token hit or installed a new
        // admission. Only the frozen device table determines who actually computes.
        for group in &mut work.groups {
            group.cache_slot = table.slot((layer, group.expert))?;
            if let Some(index) = group.cache_slot {
                let slot = self
                    .slots
                    .get(index)
                    .and_then(Option::as_ref)
                    .context("decode hit slot")?;
                group.cache_device = slot.device;
                self.stats.hits += group.routes.len();
                *self
                    .stats
                    .device_hits
                    .get_mut(slot.device)
                    .context("decode hit device")? += group.routes.len();
            }
        }
        self.stats.record_routes(work, top)
    }

    pub(super) fn upload_decode(
        &mut self,
        model: &Model,
        admissions: &[Admission],
        released: Vec<(usize, CudaEvent)>,
    ) -> Result<()> {
        let uploaded = self.upload_decode_admissions(model, admissions, released);
        if uploaded.is_err() {
            self.abandon_decode(admissions);
        }
        uploaded
    }

    pub(super) fn abandon_decode(&mut self, admissions: &[Admission]) {
        for &admission in admissions {
            let uploaded = self
                .slots
                .get(admission.slot)
                .and_then(Option::as_ref)
                .is_some_and(|slot| slot.content == Some(admission.key));
            if !uploaded {
                self.policy.forget(admission);
            }
        }
    }

    fn upload_decode_admissions(
        &mut self,
        model: &Model,
        admissions: &[Admission],
        released: Vec<(usize, CudaEvent)>,
    ) -> Result<()> {
        if admissions.is_empty() {
            return Ok(());
        }
        for (ordinal, event) in released {
            self.uploaders
                .get(ordinal)
                .and_then(Option::as_ref)
                .context("decode upload device")?
                .stream
                .wait(&event)?;
        }
        for &admission in admissions {
            let layer = model
                .layers
                .get(admission.key.0)
                .context("decode admission layer")?;
            let bytes = self.copy_expert(model, layer, admission.slot, admission.key, true)?;
            self.stats.uploads += 1;
            self.stats.upload_bytes += bytes;
        }
        Ok(())
    }

    /// Assigns the visit's routes before either the CPU input gather or GPU launches.
    pub fn plan_hits(
        &mut self,
        work: &mut ExpertWork,
        staging: Option<(&Model, &Layer)>,
        stream: Option<(usize, PrefillWork<'_>)>,
        visit: (usize, usize, usize, bool, Option<usize>),
    ) -> Result<(Vec<Admission>, usize)> {
        let (layer, position, top, tiled, skip) = visit;
        let tokens = work
            .groups
            .iter()
            .map(|group| group.routes.len())
            .sum::<usize>()
            / top;
        let limit = if tokens > 1 { PREFILL_ADMISSIONS } else { 1 };
        let mut admissions =
            self.policy
                .plan(layer, position, tokens > 1, &mut work.groups, limit, skip)?;
        // Only prefill tiles can use staging, and prefill never skips routes.
        let staged = match (tiled, staging, stream) {
            (true, Some((model, weights)), Some(stream)) => {
                let staged = self.stage_prefill(model, (layer, weights), work, stream)?;
                // Do not queue a second upload of a weight that just streamed.
                admissions.retain(|admission| {
                    work.groups
                        .binary_search_by_key(&admission.key.1, |group| group.expert)
                        .ok()
                        .and_then(|index| work.groups.get(index))
                        .is_none_or(|group| group.cache_slot.is_none())
                });
                staged
            }
            (true, Some((model, weights)), None) => {
                self.stage(model, (layer, weights), work)?;
                0
            }
            _ => 0,
        };
        for group in &mut work.groups {
            let Some(index) = group.cache_slot else {
                continue;
            };
            let slot = self
                .slots
                .get(index)
                .and_then(Option::as_ref)
                .context("GPU expert slot")?;
            if slot.content == Some((layer, group.expert)) {
                group.cache_device = slot.device;
            } else {
                group.cache_slot = None;
            }
        }
        self.stats.record_routes(work, top)?;
        Ok((admissions, staged))
    }

    fn slot_device(&self, index: usize) -> Result<usize> {
        Ok(self
            .slots
            .get(index)
            .and_then(Option::as_ref)
            .context("GPU expert slot")?
            .device)
    }

    /// Launches a planned visit. Only the legacy path sends peer input through
    /// host memory; streaming prefill uses a cross-context CUDA copy instead.
    pub fn launch_hits(
        &mut self,
        device: &Device,
        buffers: &mut HitBuffers,
        (input, host_input): (&ExpertInput, Option<&[f32]>),
        work: &ExpertWork,
        config: &Config,
        (top, tiled, subtotal_scales): (usize, bool, Option<&[f32]>),
    ) -> Result<bool> {
        let mut hits = vec![0; self.device_count().max(1)];
        let mut routes = 0;
        for group in &work.groups {
            routes += group.routes.len();
            if group.cache_slot.is_some() {
                *hits
                    .get_mut(group.cache_device)
                    .context("expert cache device")? += group.routes.len();
            }
        }
        if self.stats.device_hits.len() < hits.len() {
            self.stats.device_hits.resize(hits.len(), 0);
        }
        self.stats.hits += hits.iter().sum::<usize>();
        for (total, count) in self.stats.device_hits.iter_mut().zip(&hits) {
            *total += count;
        }
        let streaming = host_input.is_none();
        // Start every peer first: their work also waits on an input copy.
        for peer in &mut self.peers {
            peer.hits = hits.get(peer.ordinal).copied().unwrap_or(0) > 0;
            if peer.hits {
                let decode = match host_input {
                    Some(input) if routes == top => Some((input, &mut peer.decode)),
                    Some(input) => {
                        peer.device.stream.memcpy_htod(input, &mut peer.input)?;
                        None
                    }
                    None => {
                        // The visit's route event has already completed. cudarc
                        // orders the copy on the peer stream before its kernels.
                        let ExpertInput::Streamed(input) = input else {
                            anyhow::bail!("missing streamed peer input");
                        };
                        peer.prefill_source = Some(Arc::clone(input));
                        peer.device
                            .stream
                            .memcpy_dtod(input.as_ref(), &mut peer.input)?;
                        None
                    }
                };
                launch_device_hits(
                    &peer.device,
                    peer.ordinal,
                    &mut self.slots,
                    work,
                    &mut peer.buffers,
                    &peer.input,
                    decode,
                    config,
                    (top, tiled, streaming),
                    subtotal_scales,
                )?;
            }
        }
        if hits.first().copied().unwrap_or(0) > 0 {
            launch_device_hits(
                device,
                0,
                &mut self.slots,
                work,
                buffers,
                input.as_ref(),
                None,
                config,
                (top, tiled, streaming),
                None,
            )?;
        }
        Ok(hits.first().copied().unwrap_or(0) > 0)
    }

    pub fn has_peers(&self) -> bool {
        !self.peers.is_empty()
    }

    pub fn direct_peers(&self) -> usize {
        if self
            .peers
            .iter()
            .all(|peer| matches!(peer.access, PeerAccess::Direct))
        {
            self.peers.len()
        } else {
            0
        }
    }

    pub fn keeps_peer_subtotals(&self) -> bool {
        self.peers.iter().any(|peer| peer.buffers.keep_subtotal)
    }

    pub fn keep_peer_subtotals(&mut self, keep: bool) {
        for peer in &mut self.peers {
            peer.buffers.keep_subtotal = keep;
        }
    }

    pub fn copy_peer_subtotals(
        &mut self,
        device: &Device,
        (tokens, width): (usize, usize),
        out: &mut Vector,
        more: &mut Vector,
    ) -> Result<u32> {
        let rows = tokens * width;
        let mut copied = 0usize;
        for peer in self.peers.iter_mut().filter(|peer| peer.hits) {
            ensure!(
                peer.buffers.keep_subtotal && peer.buffers.subtotal,
                "peer {} has no device subtotal",
                peer.ordinal
            );
            let ready = peer
                .buffers
                .downloaded
                .as_ref()
                .context("peer subtotal event")?;
            device.stream.wait(ready)?;
            let source = peer
                .buffers
                .device_output
                .try_slice(..rows)
                .context("peer subtotal size")?;
            if copied == 0 {
                let mut destination = out.try_slice_mut(..rows).context("merge output size")?;
                device.stream.memcpy_dtod(&source, &mut destination)?;
            } else {
                let start = (copied - 1) * rows;
                let mut destination = more
                    .try_slice_mut(start..start + rows)
                    .context("peer subtotal buffer")?;
                device.stream.memcpy_dtod(&source, &mut destination)?;
            }
            peer.buffers.consumed = Some(device.stream.record_event(None)?);
            copied += 1;
        }
        u32::try_from(copied).context("peer count outside u32")
    }

    pub fn peer_ordinals(&self) -> impl Iterator<Item = usize> + '_ {
        self.peers.iter().map(|peer| peer.ordinal)
    }

    pub fn device_count(&self) -> usize {
        self.uploaders.len()
    }

    /// One peer's hit outputs for this visit, once downloaded, if it had hits.
    pub fn peer_output(&self, ordinal: usize) -> Result<Option<GpuRows<'_>>> {
        match self.peers.iter().find(|peer| peer.ordinal == ordinal) {
            Some(peer) if peer.hits => Ok(Some(peer.buffers.output()?)),
            _ => Ok(None),
        }
    }

    pub(super) fn release_prefill_sources(&mut self) {
        for peer in &mut self.peers {
            peer.prefill_source = None;
        }
    }

    pub fn pool(&self) -> Vec<PoolDevice> {
        let policy_slots = self.policy.resident.len();
        (0..self.device_count())
            .filter_map(|ordinal| {
                let (slots, staging_slots, bytes) = self
                    .slots
                    .iter()
                    .enumerate()
                    .filter_map(|(index, slot)| slot.as_ref().map(|slot| (index, slot)))
                    .filter(|(_, slot)| slot.device == ordinal)
                    .fold((0, 0, 0), |(slots, staged, bytes), (index, slot)| {
                        let bytes = bytes + slot.gate_up.data.len() + slot.down.data.len();
                        if index < policy_slots {
                            (slots + 1, staged, bytes)
                        } else {
                            (slots, staged + 1, bytes)
                        }
                    });
                (slots > 0 || staging_slots > 0).then(|| PoolDevice {
                    ordinal,
                    slots,
                    staging_slots,
                    cache_mib: bytes.div_ceil(MIB),
                })
            })
            .collect()
    }

    pub fn upload_all(
        &mut self,
        model: &Model,
        layer: &Layer,
        admissions: Vec<Admission>,
    ) -> Result<()> {
        for admission in admissions {
            self.upload(model, layer, admission, false)?;
        }
        Ok(())
    }

    fn upload(
        &mut self,
        model: &Model,
        layer: &Layer,
        admission: Admission,
        during_decode: bool,
    ) -> Result<()> {
        let bytes = self.copy_expert(model, layer, admission.slot, admission.key, during_decode)?;
        self.stats.uploads += 1;
        self.stats.upload_bytes += bytes;
        self.policy.install(admission)
    }

    fn visit_loads(
        &self,
        workload: PrefillWork<'_>,
        layer: usize,
        sliding: bool,
    ) -> Vec<StreamLoad> {
        (0..self.device_count())
            .map(|device| {
                let tuning = self.tunings.get(device).copied().unwrap_or_default();
                let route_ns = self
                    .route_ns
                    .get(device)
                    .and_then(|costs| costs.get(layer))
                    .copied()
                    .unwrap_or(tuning.gpu_ns_per_route);
                StreamLoad {
                    visit_ns: if self.peers.is_empty() {
                        0
                    } else {
                        workload.visit_ns(device, tuning, sliding)
                    },
                    route_ns,
                    tuning,
                    tokens: workload.tokens,
                    row_bytes: workload.width * size_of::<f32>(),
                    ..StreamLoad::default()
                }
            })
            .collect()
    }

    fn prefill_loads(
        &self,
        (layer, weights): (usize, &Layer),
        visit: usize,
        mirrored: bool,
        workload: PrefillWork<'_>,
    ) -> Result<(Vec<StreamLoad>, Vec<Option<usize>>)> {
        let rings = self
            .prefill_rings
            .as_ref()
            .context("missing prefill rings")?;
        let mut held = vec![None; weights.router.rows()];
        let mut loads = self.visit_loads(workload, layer, weights.sliding);
        for (device, (ring, load)) in rings.iter().zip(&mut loads).enumerate() {
            if mirrored
                || self
                    .uploaders
                    .get(device)
                    .and_then(Option::as_ref)
                    .is_some_and(|uploader| !uploader.staging.is_empty())
            {
                let half = parity_half(ring.positions.len(), visit);
                load.free
                    .extend_from_slice(ring.positions.get(half).context("prefill ring half")?);
                for &position in &load.free {
                    if let Some(((physical, expert), _)) =
                        self.staged_keys.get(position).copied().flatten()
                        && physical == layer
                    {
                        *held.get_mut(expert).context("staged expert ID")? = Some(position);
                    }
                }
                // Pop the oldest slot first, with its position breaking ties.
                load.free.sort_unstable_by_key(|&position| {
                    let used = self
                        .staged_keys
                        .get(position)
                        .copied()
                        .flatten()
                        .map_or(0, |(_, used)| used);
                    std::cmp::Reverse((used, position))
                });
            }
            load.bytes = ring
                .prefetched
                .get(visit % 2)
                .copied()
                .flatten()
                .filter(|&(index, _)| index == visit)
                .map_or(0, |(_, bytes)| bytes);
        }
        Ok((loads, held))
    }

    pub(super) fn begin_prefill_pair(&mut self) -> Result<()> {
        let rings = self
            .prefill_rings
            .as_mut()
            .context("missing prefill rings")?;
        for ring in rings {
            ring.prefetched = [None; 2];
        }
        Ok(())
    }

    fn stage_prefill(
        &mut self,
        model: &Model,
        (layer_index, layer): (usize, &Layer),
        work: &mut ExpertWork,
        (visit, workload): (usize, PrefillWork<'_>),
    ) -> Result<usize> {
        let mirrored = self
            .mirror
            .as_ref()
            .is_some_and(|mirror| mirror.has_layer(layer_index));
        let (mut loads, held) =
            self.prefill_loads((layer_index, layer), visit, mirrored, workload)?;
        let (gate, down) = expert_part_bytes(model, layer);
        let bytes = gate + down;
        self.stage_clock += 1;
        let clock = self.stage_clock;
        let mut staged = 0;
        let mut candidates = Vec::new();
        for (index, group) in work.groups.iter_mut().enumerate() {
            let routes = group.routes.len();
            if let Some(slot) = group.cache_slot {
                let device = self.slot_device(slot)?;
                loads
                    .get_mut(device)
                    .context("resident expert device")?
                    .routes += routes;
            } else if !group.skipped {
                if let Some(&position) = held.get(group.expert).and_then(Option::as_ref) {
                    let slot = *self.staged.get(position).context("prefill staging slot")?;
                    let device = self.slot_device(slot)?;
                    loads
                        .get_mut(device)
                        .context("staged expert device")?
                        .routes += routes;
                    group.cache_slot = Some(slot);
                    *self
                        .staged_keys
                        .get_mut(position)
                        .context("prefill staging key")? =
                        Some(((layer_index, group.expert), clock));
                    self.stats.staged_routes += routes;
                    staged += 1;
                } else if routes >= STAGE_MIN_ROUTES {
                    candidates.push((index, routes));
                }
            }
        }
        for load in &mut loads {
            load.free.retain(|&position| {
                self.staged_keys
                    .get(position)
                    .copied()
                    .flatten()
                    .is_none_or(|(_, used)| used != clock)
            });
        }
        // Largest groups first, in expert order when their counts match.
        candidates.sort_by_key(|&(_, routes)| std::cmp::Reverse(routes));
        for (index, routes) in candidates {
            let Some(device) = staging_device_for_load(&loads, bytes, routes) else {
                break;
            };
            let load = loads.get_mut(device).context("prefill staging load")?;
            let position = load.free.pop().context("prefill staging position")?;
            let group = work.groups.get_mut(index).context("prefill expert group")?;
            let slot = self.stream_expert(model, layer, position, (layer_index, group.expert))?;
            group.cache_slot = Some(slot);
            load.bytes += bytes;
            load.routes += routes;
            self.stats.staged_routes += routes;
            staged += 1;
        }
        Ok(staged)
    }

    /// Speculate only from the pinned mirror: fallback repacking would block the
    /// host waiting for pinned transfer buffers, on the routing critical path.
    pub(super) fn prefetch(
        &mut self,
        model: &Model,
        visit: usize,
        workload: PrefillWork<'_>,
    ) -> Result<()> {
        let Some(next) = model.schedule.visits().get(visit) else {
            return Ok(());
        };
        let Some(rings) = &self.prefill_rings else {
            return Ok(());
        };
        let parity = visit % 2;
        if !self
            .mirror
            .as_ref()
            .is_some_and(|mirror| mirror.has_layer(next.layer))
            || rings.iter().any(|ring| {
                ring.prefetched
                    .get(parity)
                    .copied()
                    .flatten()
                    .is_some_and(|(index, _)| index == visit)
            })
        {
            return Ok(());
        }
        let layer = model
            .layers
            .get(next.layer)
            .context("prefetched physical layer")?;
        let experts = layer.router.rows();
        let (mut loads, held) = self.prefill_loads((next.layer, layer), visit, true, workload)?;
        let (gate, down) = expert_part_bytes(model, layer);
        let bytes = gate + down;
        let routes = workload.tokens * layer.experts_used;
        let counts = self
            .policy
            .total
            .get(next.layer)
            .context("prefetched route history")?;
        let total = counts.iter().sum::<usize>();
        // Before routing, use the physical layer's prior visits as the split
        // estimate. On its first visit each expert has the same expected load.
        let predicted = |count: usize| {
            if total == 0 {
                routes.div_ceil(experts)
            } else {
                routes.saturating_mul(count).div_ceil(total)
            }
        };
        // Keep weights already held in this half. Resident weights need no copy.
        for load in &mut loads {
            load.free.retain(|&position| {
                self.staged_keys
                    .get(position)
                    .copied()
                    .flatten()
                    .is_none_or(|(key, _)| {
                        key.0 != next.layer || self.policy.lookup.contains_key(&key)
                    })
            });
        }
        let mut candidates = Vec::new();
        for (expert, (held, &count)) in held.into_iter().zip(counts).enumerate() {
            let key = (next.layer, expert);
            let routes = predicted(count);
            let slot = self
                .policy
                .lookup
                .get(&key)
                .copied()
                .or_else(|| held.and_then(|position| self.staged.get(position).copied()));
            if let Some(slot) = slot {
                let device = self.slot_device(slot)?;
                loads
                    .get_mut(device)
                    .context("prefetch device load")?
                    .routes += routes;
            } else {
                candidates.push((key, routes));
            }
        }
        candidates.sort_by_key(|&(_, routes)| std::cmp::Reverse(routes));
        for (key, routes) in candidates {
            let Some(device) = staging_device_for_load(&loads, bytes, routes) else {
                break;
            };
            let load = loads.get_mut(device).context("prefetch device load")?;
            let position = load.free.pop().context("prefetch staging position")?;
            self.stream_expert(model, layer, position, key)?;
            load.bytes += bytes;
            load.routes += routes;
        }
        let rings = self
            .prefill_rings
            .as_mut()
            .context("missing prefill rings")?;
        for (ring, load) in rings.iter_mut().zip(loads) {
            *ring
                .prefetched
                .get_mut(parity)
                .context("prefill staging half")? = Some((visit, load.bytes));
        }
        Ok(())
    }

    fn stream_expert(
        &mut self,
        model: &Model,
        layer: &Layer,
        position: usize,
        key: Key,
    ) -> Result<usize> {
        let slot = *self.staged.get(position).context("prefill staging slot")?;
        self.copy_expert(model, layer, slot, key, false)?;
        *self
            .staged_keys
            .get_mut(position)
            .context("prefill staging key")? = Some((key, self.stage_clock));
        self.stats.staged += 1;
        Ok(slot)
    }

    /// Runs this visit's missed experts on the staging slots instead of the
    /// CPU: any already staged for this physical layer, and the most-routed others with
    /// at least `STAGE_MIN_ROUTES` routes, copied into the least recently used slots.
    fn stage(
        &mut self,
        model: &Model,
        (layer_index, layer): (usize, &Layer),
        work: &mut ExpertWork,
    ) -> Result<()> {
        let Some(&first) = self.staged.first() else {
            return Ok(());
        };
        // A layer without mirror bytes can still use the staging slots if this
        // device has pinned buffers for repacking it.
        if !self
            .mirror
            .as_ref()
            .is_some_and(|mirror| mirror.has_layer(layer_index))
        {
            let device = self
                .slots
                .get(first)
                .and_then(Option::as_ref)
                .context("staging slot")?
                .device;
            if self
                .uploaders
                .get(device)
                .and_then(Option::as_ref)
                .is_none_or(|uploader| uploader.staging.is_empty())
            {
                return Ok(());
            }
        }
        self.stage_clock += 1;
        let clock = self.stage_clock;
        let mut candidates = Vec::new();
        for (index, group) in work.groups.iter_mut().enumerate() {
            if group.cache_slot.is_some() {
                continue;
            }
            let key = (layer_index, group.expert);
            let found = self
                .staged_keys
                .iter()
                .position(|entry| entry.is_some_and(|(held, _)| held == key));
            if let Some(position) = found {
                group.cache_slot = self.staged.get(position).copied();
                if let Some(entry) = self.staged_keys.get_mut(position) {
                    *entry = Some((key, clock));
                }
                self.stats.staged_routes += group.routes.len();
            } else if group.routes.len() >= STAGE_MIN_ROUTES {
                candidates.push(index);
            }
        }
        // Stable, so equal counts keep group (expert) order and staging is deterministic.
        candidates.sort_by_key(|&index| {
            std::cmp::Reverse(work.groups.get(index).map_or(0, |group| group.routes.len()))
        });
        for index in candidates {
            // Never evict a slot this visit already uses.
            let Some(position) = (0..self.staged_keys.len())
                .filter(|&position| {
                    self.staged_keys
                        .get(position)
                        .is_some_and(|entry| entry.is_none_or(|(_, used)| used != clock))
                })
                .min_by_key(|&position| {
                    self.staged_keys
                        .get(position)
                        .copied()
                        .flatten()
                        .map_or(0, |(_, used)| used)
                })
            else {
                break;
            };
            let slot = *self.staged.get(position).context("staging slot")?;
            let group = work.groups.get_mut(index).context("staged expert group")?;
            let expert = group.expert;
            let routes = group.routes.len();
            group.cache_slot = Some(slot);
            self.copy_expert(model, layer, slot, (layer_index, expert), false)?;
            if let Some(entry) = self.staged_keys.get_mut(position) {
                *entry = Some(((layer_index, expert), clock));
            }
            self.stats.staged += 1;
            self.stats.staged_routes += routes;
        }
        Ok(())
    }

    fn upload_token(&self, during_decode: bool) -> Option<u64> {
        during_decode.then_some(self.decode_tokens)
    }

    /// Copies one expert from the pinned mirror (or the fallback staging buffers).
    /// The slot's `ready` event orders hits after the upload. Returns copied bytes.
    fn copy_expert(
        &mut self,
        model: &Model,
        layer: &Layer,
        slot_index: usize,
        key: Key,
        during_decode: bool,
    ) -> Result<usize> {
        let token = self.upload_token(during_decode);
        let copied = self.copy_expert_bytes(model, layer, slot_index, key, token);
        if copied.is_err() {
            self.forget_slot(slot_index);
        }
        copied
    }

    fn forget_slot(&mut self, slot_index: usize) {
        self.policy.clear_slot(slot_index);
        for (position, &slot) in self.staged.iter().enumerate() {
            if slot == slot_index
                && let Some(entry) = self.staged_keys.get_mut(position)
            {
                *entry = None;
            }
        }
        if let Some(slot) = self.slots.get_mut(slot_index).and_then(Option::as_mut) {
            slot.content = None;
        }
    }

    fn copy_expert_bytes(
        &mut self,
        model: &Model,
        layer: &Layer,
        slot_index: usize,
        key: Key,
        token: Option<u64>,
    ) -> Result<usize> {
        let slot = self
            .slots
            .get_mut(slot_index)
            .and_then(Option::as_mut)
            .context("CUDA expert upload slot")?;
        let uploader = self
            .uploaders
            .get_mut(slot.device)
            .and_then(Option::as_mut)
            .context("CUDA expert upload device")?;
        let (gate_shape, down_shape) = expert_shapes(model, layer);
        let mirrored = match &self.mirror {
            Some(mirror) => mirror.expert(key)?,
            None => None,
        };
        let (gate_source, down_source, [gate_kind, down_kind], uploaded) =
            if let Some((gate, down, kinds)) = mirrored {
                (gate, down, kinds, None)
            } else {
                let staging = uploader
                    .staging
                    .get_mut(uploader.next_staging)
                    .context("CUDA expert staging buffer")?;
                uploader.next_staging = (uploader.next_staging + 1) % STAGING_BUFFERS;
                if let Some(uploaded) = &staging.uploaded {
                    uploaded.synchronize()?;
                }
                // These buffers fit the largest format. Fill and copy just the
                // current expert's bytes while retaining the pinned allocation.
                let map = model.expert_map();
                let (gate_len, down_len) = expert_part_bytes(model, layer);
                let gate_kind = repack_expert_part(
                    layer.gate_up,
                    map,
                    key.1,
                    gate_shape,
                    staging
                        .gate_up
                        .as_mut_slice()?
                        .get_mut(..gate_len)
                        .context("gate/up staging size")?,
                )?;
                let down_kind = repack_expert_part(
                    layer.down,
                    map,
                    key.1,
                    down_shape,
                    staging
                        .down
                        .as_mut_slice()?
                        .get_mut(..down_len)
                        .context("down staging size")?,
                )?;
                (
                    staging
                        .gate_up
                        .as_slice()?
                        .get(..gate_len)
                        .context("gate/up staging size")?,
                    staging
                        .down
                        .as_slice()?
                        .get(..down_len)
                        .context("down staging size")?,
                    [gate_kind, down_kind],
                    Some(&mut staging.uploaded),
                )
            };

        // Wait for hits still reading the evicted expert, upload, then mark the slot
        // ready for the compute stream. Unrelated projections proceed meanwhile.
        let stream = &uploader.stream;
        if let Some(released) = &slot.released {
            stream.wait(released)?;
        }
        // The source slices point into pinned memory, so the copies stay asynchronous.
        let (gate_len, down_len) = (gate_source.len(), down_source.len());
        // Cache slots fit their class exactly; staging slots fit the largest format.
        slot.content = None;
        stream.memcpy_htod(
            gate_source,
            &mut slot
                .gate_up
                .data
                .try_slice_mut(..gate_len)
                .context("expert larger than its slot")?,
        )?;
        stream.memcpy_htod(
            down_source,
            &mut slot
                .down
                .data
                .try_slice_mut(..down_len)
                .context("expert larger than its slot")?,
        )?;
        slot.ready = Some(stream.record_event(None)?);
        slot.uploaded_token = token;
        if let Some(uploaded) = uploaded {
            // Spins instead of sleeping for the reason in `CudaState::visit_dense`.
            *uploaded = Some(stream.record_event(None)?);
        }
        slot.content = Some(key);
        slot.gate_up.kind = gate_kind;
        slot.down.kind = down_kind;
        slot.gate_up.width = gate_shape.0 as u32;
        slot.gate_up.rows = gate_shape.1 as u32;
        slot.down.width = down_shape.0 as u32;
        slot.down.rows = down_shape.1 as u32;
        Ok(gate_len + down_len)
    }
}

pub(super) struct ExpertTask {
    pub(super) gate_up: u64,
    pub(super) down: u64,
    pub(super) start: u32,
    pub(super) count: u32,
}

impl ExpertTask {
    fn run_word(&self) -> u64 {
        u64::from(self.start) | u64::from(self.count) << 32
    }
}

/// The CUDA task layout is one matrix base pointer and one packed route run.
/// Gate/up and down use separate tables, with tasks ordered by launch type.
pub(super) fn expert_task_words(tasks: &[Vec<ExpertTask>; 2]) -> Vec<u64> {
    let ordered = || tasks.iter().flatten();
    ordered()
        .flat_map(|task| [task.gate_up, task.run_word()])
        .chain(ordered().flat_map(|task| [task.down, task.run_word()]))
        .collect()
}

/// Launches one device's hits for this visit: hit routes packed expert by expert, so
/// each cached expert owns one run of gathered rows and each stage is one launch.
#[allow(clippy::too_many_arguments)]
fn launch_device_hits(
    device: &Device,
    device_index: usize,
    slots: &mut [Option<Slot>],
    work: &ExpertWork,
    buffers: &mut HitBuffers,
    input: &Vector,
    mut decode: Option<(&[f32], &mut DecodeHitPacket)>,
    config: &Config,
    (top, tiled, streaming): (usize, bool, bool),
    subtotal_scales: Option<&[f32]>,
) -> Result<()> {
    if let Some(previous) = &buffers.downloaded {
        previous.synchronize()?;
    }
    if let Some(consumed) = buffers.consumed.take() {
        device.stream.wait(&consumed)?;
    }
    let ranks = buffers.ranks.as_mut_slice()?;
    let mut packed = 0;
    let mut tiled_input_end = 0;
    // Tasks for the tiled kernels first (prefill experts with enough rows to fill a
    // tile), then the per-row ones; each set is one launch per stage.
    let mut tasks = [Vec::new(), Vec::new()];
    let mut widest = [0u32; 2];
    let mut used = Vec::new();
    let mut kind = None;
    for group in &work.groups {
        let Some(index) = group.cache_slot else {
            continue;
        };
        if group.cache_device != device_index {
            continue;
        }
        let slot = slots
            .get(index)
            .and_then(Option::as_ref)
            .context("GPU expert slot")?;
        if !streaming && let Some(ready) = &slot.ready {
            device.stream.wait(ready)?;
        }
        ensure!(
            kind.is_none_or(|kind| kind == (slot.gate_up.kind, slot.down.kind)),
            "cached experts of one visit have different formats"
        );
        kind = Some((slot.gate_up.kind, slot.down.kind));
        let count = group.routes.len();
        let dest = ranks
            .get_mut(packed..packed + count)
            .context("GPU expert ranks")?;
        for (dest, rank) in dest.iter_mut().zip(work.route_positions(group)?) {
            *dest = rank as u32;
        }
        let (gate_pointer, _) = slot.gate_up.data.device_ptr(&device.stream);
        let (down_pointer, _) = slot.down.data.device_ptr(&device.stream);
        let set = usize::from(!(tiled && count as u32 >= super::TILED_MIN_BATCH));
        if set == 0 {
            tiled_input_end = packed + count;
        }
        tasks[set].push(ExpertTask {
            gate_up: gate_pointer,
            down: down_pointer,
            start: packed as u32,
            count: count as u32,
        });
        widest[set] = widest[set].max(count as u32);
        used.push(index);
        packed += count;
    }
    let (gate_kind, down_kind) = kind.context("cache hits without a slot")?;
    let first = slots
        .get(*used.first().context("cache hits without a slot")?)
        .and_then(Option::as_ref)
        .context("GPU expert slot")?;
    let (hidden, gate_rows) = (first.down.width, first.gate_up.rows);
    let experts = used.len() as u32;
    let packed = packed as u32;
    let width = config.width as u32;
    let top = top as u32;
    let ranks = buffers
        .ranks
        .as_slice()?
        .get(..packed as usize)
        .context("GPU expert ranks")?;
    let words = expert_task_words(&tasks);
    let shared_input = decode.is_some();
    let ordinary_words;
    let gathered;
    let (input, device_ranks, words) = if let Some((host_input, packet)) = &mut decode {
        let host_input = host_input
            .get(..width as usize)
            .context("peer decode input row")?;
        packet.upload(
            &device.stream,
            buffers.downloaded.as_ref(),
            host_input,
            ranks,
            &words,
        )?;
        // SAFETY: upload wrote one FP32 row and `packed` u32 ranks into disjoint,
        // u64-aligned ranges. Both views are used only on the packet's stream.
        let input =
            unsafe { packet.device.transmute(width as usize) }.context("peer decode input view")?;
        let rank_words = packet
            .device
            .try_slice(packet.ranks_start..packet.tasks_start)
            .context("peer decode ranks range")?;
        let device_ranks =
            unsafe { rank_words.transmute(packed as usize) }.context("peer decode ranks view")?;
        let tasks = packet
            .device
            .try_slice(packet.tasks_start..packet.tasks_start + words.len())
            .context("peer decode task view")?;
        (input, device_ranks, tasks)
    } else {
        device
            .stream
            .memcpy_htod(ranks, &mut buffers.device_ranks)?;
        ordinary_words = device.stream.clone_htod(&words)?;
        let mut rows = device.buffer(width as usize * packed as usize)?;
        launch!(
            device,
            expert_gather,
            grid(width.div_ceil(THREADS), packed, 0),
            input,
            &buffers.device_ranks,
            &mut rows,
            &0u32,
            &width,
            &top
        );
        gathered = rows;
        (
            gathered.as_view(),
            buffers.device_ranks.as_view(),
            ordinary_words.as_view(),
        )
    };
    let task_words = 2 * experts as usize;
    let tiled_words = 2 * tasks[0].len();
    // (start, end) word ranges and launch shapes of the tiled and per-row sets.
    let sets = [
        (0, tiled_words, widest[0], tasks[0].len() as u32, true),
        (
            tiled_words,
            task_words,
            widest[1],
            tasks[1].len() as u32,
            false,
        ),
    ];

    let offset = 0u32;
    // Pageable metadata uploads may wait for earlier work on this compute
    // stream. Only weight reads, not metadata or the gather, need slot uploads.
    if streaming {
        for &index in &used {
            let slot = slots
                .get(index)
                .and_then(Option::as_ref)
                .context("GPU expert slot")?;
            if let Some(ready) = &slot.ready {
                device.stream.wait(ready)?;
            }
        }
    }
    let mut gates = device.buffer(gate_rows as usize * packed as usize)?;
    for (start, end, set_widest, set_experts, set_tiled) in sets {
        if set_experts == 0 {
            continue;
        }
        // Task metadata is grouped by launch, but runs still follow expert order.
        // Don't quantize or allocate scratch for rows past the last tiled run.
        let tiled_source;
        let source = if set_tiled {
            tiled_source = input
                .try_slice(..tiled_input_end * width as usize)
                .context("tiled expert input rows")?;
            &tiled_source
        } else {
            &input
        };
        device.experts(
            gate_kind,
            &words.slice(start..end),
            source,
            &mut gates,
            (width, gate_rows),
            (set_widest, set_experts),
            (set_tiled, shared_input),
        )?;
    }
    let mut active = device.buffer(hidden as usize * packed as usize)?;
    launch!(
        device,
        expert_situ,
        grid(hidden.div_ceil(THREADS), packed, 0),
        &gates,
        &mut active,
        &hidden,
        &config.beta,
        &config.linear_beta
    );
    let mut values = device.buffer(width as usize * packed as usize)?;
    for (start, end, set_widest, set_experts, set_tiled) in sets {
        if set_experts == 0 {
            continue;
        }
        let source = if set_tiled {
            active
                .try_slice(..tiled_input_end * hidden as usize)
                .context("tiled expert activation rows")?
        } else {
            active.as_view()
        };
        device.experts(
            down_kind,
            &words.slice(task_words + start..task_words + end),
            &source,
            &mut values,
            (hidden, width),
            (set_widest, set_experts),
            (set_tiled, false),
        )?;
    }
    launch!(
        device,
        expert_scatter,
        grid(width.div_ceil(THREADS), packed, 0),
        &values,
        &device_ranks,
        &mut buffers.device_output,
        &offset,
        &width
    );
    let released = Arc::new(device.stream.record_event(None)?);
    for index in used {
        let slot = slots
            .get_mut(index)
            .and_then(Option::as_mut)
            .context("GPU expert slot")?;
        slot.released = Some(Arc::clone(&released));
    }
    // Download only this visit's rows: peer buffers are sized for the
    // largest prefill chunk, and copying all of them each decode visit cost about
    // 100 us over PCIe x8.
    let rows_by_route = work
        .groups
        .iter()
        .map(|group| group.routes.len())
        .sum::<usize>()
        * width as usize;
    buffers.packed = decode.is_none();
    buffers.subtotal = false;
    if buffers.merge_on_device {
        buffers.downloaded = None;
    } else if let (true, Some(scales)) = (buffers.packed, subtotal_scales) {
        let routes = rows_by_route / width as usize;
        let tokens = routes / top as usize;
        let ranks = buffers
            .ranks
            .as_slice()?
            .get(..packed as usize)
            .context("GPU expert ranks")?;
        let rows = buffers
            .sources
            .as_mut_slice()?
            .get_mut(..routes)
            .context("GPU expert subtotal rows")?;
        rows.fill(u32::MAX);
        for (row, &rank) in ranks.iter().enumerate() {
            *rows.get_mut(rank as usize).context("GPU expert rank")? = row as u32;
        }
        let scales = scales.get(..routes).context("GPU expert subtotal scales")?;
        device
            .stream
            .memcpy_htod(&*rows, &mut buffers.device_sources)?;
        device
            .stream
            .memcpy_htod(scales, &mut buffers.device_scales)?;
        launch!(
            device,
            expert_subtotal,
            grid(width.div_ceil(THREADS), tokens as u32, 0),
            &values,
            &buffers.device_sources,
            &buffers.device_scales,
            &mut buffers.device_output,
            &width,
            &top
        );
        if !buffers.keep_subtotal {
            let rows = tokens * width as usize;
            let source = buffers
                .device_output
                .try_slice(..rows)
                .context("GPU expert subtotal size")?;
            let destination = buffers
                .output
                .as_mut_slice()?
                .get_mut(..rows)
                .context("GPU expert subtotal size")?;
            device.stream.memcpy_dtoh(&source, destination)?;
        }
        buffers.downloaded = Some(device.stream.record_event(None)?);
        buffers.subtotal = true;
    } else if buffers.packed {
        // Only this device's rows, in packed order: on two cards each device holds a
        // share of the routes, and the full layout cost GPU 1 a 144 MiB download per
        // 2,048-token visit on the merge's critical path.
        let rows = packed as usize * width as usize;
        let source = values.try_slice(..rows).context("GPU expert output size")?;
        let destination = buffers
            .output
            .as_mut_slice()?
            .get_mut(..rows)
            .context("GPU expert output size")?;
        device.stream.memcpy_dtoh(&source, destination)?;
        buffers.downloaded = Some(device.stream.record_event(None)?);
        let routes = rows_by_route / width as usize;
        let ranks = buffers
            .ranks
            .as_slice()?
            .get(..packed as usize)
            .context("GPU expert ranks")?;
        buffers.packed_rows.clear();
        buffers.packed_rows.resize(routes, u32::MAX);
        for (row, &rank) in ranks.iter().enumerate() {
            *buffers
                .packed_rows
                .get_mut(rank as usize)
                .context("GPU expert rank")? = row as u32;
        }
    } else {
        let rows = rows_by_route;
        let source = buffers
            .device_output
            .try_slice(..rows)
            .context("GPU expert output size")?;
        let destination = buffers
            .output
            .as_mut_slice()?
            .get_mut(..rows)
            .context("GPU expert output size")?;
        device.stream.memcpy_dtoh(&source, destination)?;
        // Spins instead of sleeping for the reason in `CudaState::visit_dense`.
        buffers.downloaded = Some(device.stream.record_event(None)?);
    }
    if let Some((_, packet)) = decode {
        packet.upload_without_download = false;
    }
    Ok(())
}

impl Drop for ExpertCache {
    fn drop(&mut self) {
        // Slots and pinned upload sources are untracked. Drain uploads before
        // freeing them, and let peer hits finish before freeing their slots.
        for uploader in self.uploaders.iter().flatten() {
            if let Err(error) = uploader.stream.synchronize() {
                eprintln!("warning: could not synchronize an expert cache stream: {error}");
            }
        }
        for peer in &self.peers {
            if let Err(error) = peer.device.stream.synchronize() {
                eprintln!(
                    "warning: could not synchronize CUDA device {}: {error}",
                    peer.ordinal
                );
            }
        }
    }
}

pub(super) struct HitBuffers {
    ranks: PinnedHostSlice<u32>,
    device_ranks: CudaSlice<u32>,
    device_output: Vector,
    output: PinnedHostSlice<f32>,
    downloaded: Option<CudaEvent>,
    /// Set before a primary GPU's launch when `merge` will finish the visit, so the
    /// hit rows stay on the device.
    pub merge_on_device: bool,
    /// `output` holds only this device's rows, at `packed_rows[route]`.
    packed: bool,
    subtotal: bool,
    packed_rows: Vec<u32>,
    sources: PinnedHostSlice<u32>,
    device_sources: CudaSlice<u32>,
    device_scales: Vector,
    /// The packed CPU and peer rows `merge` uploads, up to `merge_rows` of them.
    foreign: Vector,
    merge_rows: usize,
    keep_subtotal: bool,
    consumed: Option<CudaEvent>,
    more_subtotals: Vector,
}

impl HitBuffers {
    /// `merge_rows` sizes the GPU merge's buffer of CPU and peer rows: a chunk's token count
    /// on the primary GPU, zero where `merge` never runs (peers).
    pub fn new(
        device: &Device,
        width: usize,
        routes: usize,
        merge_rows: usize,
        more_peers: usize,
    ) -> Result<Self> {
        Ok(Self {
            ranks: device.pinned(routes)?,
            device_ranks: device.buffer(routes)?,
            // Scatter skips CPU ranks, so initialize the holes before DMA reads them.
            device_output: device.stream.alloc_zeros::<f32>(width * routes)?,
            output: device.pinned(width * routes)?,
            downloaded: None,
            merge_on_device: false,
            packed: false,
            subtotal: false,
            packed_rows: Vec::new(),
            sources: device.pinned(routes)?,
            device_sources: device.buffer(routes)?,
            device_scales: device.buffer(routes)?,
            foreign: device.buffer(width * merge_rows.max(1))?,
            merge_rows,
            keep_subtotal: false,
            consumed: None,
            more_subtotals: device.buffer((width * merge_rows * more_peers).max(1))?,
        })
    }

    /// Merges a chunk visit on this primary GPU into `out`, uploading only the CPU and
    /// peer rows (packed in `output`, which the hits no longer download into). Matches
    /// `ExpertWork::merge` bit for bit.
    pub fn merge(
        &mut self,
        device: &Device,
        work: &ExpertWork,
        scales: &[f32],
        peer_outputs: &[Option<GpuRows<'_>>],
        (width, top, peers): (usize, usize, u32),
        out: &mut Vector,
    ) -> Result<()> {
        let routes = scales.len();
        let sources = self
            .sources
            .as_mut_slice()?
            .get_mut(..routes)
            .context("merge source buffer")?;
        let rows = self.output.as_mut_slice()?;
        let packed = work.write_foreign_rows(width, peer_outputs, sources, rows, peers > 0)?;
        device
            .stream
            .memcpy_htod(&*sources, &mut self.device_sources)?;
        device.stream.memcpy_htod(scales, &mut self.device_scales)?;
        ensure!(
            packed <= self.merge_rows,
            "{packed} foreign expert rows exceed the merge buffer ({})",
            self.merge_rows
        );
        if packed > 0 {
            let rows = rows.get(..packed * width).context("foreign expert rows")?;
            let mut foreign = self
                .foreign
                .try_slice_mut(..packed * width)
                .context("foreign expert buffer")?;
            device.stream.memcpy_htod(rows, &mut foreign)?;
        }
        let foreign = &self.foreign;
        let tokens = (routes / top) as u32;
        let (width, top) = (width as u32, top as u32);
        launch!(
            device,
            chunk_merge,
            grid(width.div_ceil(THREADS), tokens, 0),
            &self.device_sources,
            &self.device_scales,
            &self.device_output,
            foreign,
            &self.more_subtotals,
            out,
            &width,
            &top,
            &peers,
            &tokens
        );
        Ok(())
    }

    /// The hit outputs, once their download has finished. The pinned buffer's own
    /// event is not recorded while event tracking is off.
    pub fn more_subtotals(&mut self) -> &mut Vector {
        &mut self.more_subtotals
    }

    pub fn output(&self) -> Result<GpuRows<'_>> {
        // A visit merged on the GPU downloads nothing; its rows here are another visit's.
        ensure!(
            !self.merge_on_device && !self.keep_subtotal,
            "GPU expert rows were merged on the device, not downloaded"
        );
        if let Some(downloaded) = &self.downloaded {
            downloaded.synchronize()?;
        }
        let values = self.output.as_slice()?;
        Ok(if self.subtotal {
            GpuRows::by_token(values)
        } else if self.packed {
            GpuRows::packed(values, &self.packed_rows)
        } else {
            GpuRows::by_route(values)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::{ExpertCosts, weights::repack_expert};

    use super::*;

    #[test]
    fn grouped_iq_task_words_preserve_matrix_plane_offsets() -> Result<()> {
        let (width, rows) = (512, 3);
        let blocks = rows * (width / 256);
        let base = 0x1_0000_0000u64;
        for (kind, block_bytes) in [
            (Kind::Iq2Xxs, 66),
            (Kind::Iq2Xs, 74),
            (Kind::Iq2S, 82),
            (Kind::Iq3Xxs, 98),
        ] {
            let slot_bytes = repacked_len(kind, blocks * block_bytes, rows);
            // The reordered formats keep the first grid byte at the payload
            // base; the IQ2 repack test checks the rest of their payload.
            let unchanged_payload_prefix = match kind {
                Kind::Iq2Xxs | Kind::Iq2S => 1,
                _ => block_bytes - 2,
            };
            // Two experts, each with a gate/up and a down matrix. Give each matrix
            // distinct bytes/factors so swapping any base pointers is observable.
            let mut slots = vec![0; 4 * slot_bytes];
            let mut originals = Vec::new();
            for (matrix, slot) in slots.chunks_exact_mut(slot_bytes).enumerate() {
                let raw: Vec<_> = (0..blocks * block_bytes)
                    .map(|byte| (byte + 17 * matrix) as u8)
                    .collect();
                let factor = 0.5 + matrix as f32 * 0.25;
                repack_expert(kind, &raw, (width, rows), slot, factor)?;
                originals.push((raw, factor.to_le_bytes()));
            }
            let pointer = |matrix: usize| base + (matrix * slot_bytes) as u64;
            let words = expert_task_words(&[
                vec![ExpertTask {
                    gate_up: pointer(2),
                    down: pointer(3),
                    start: 7,
                    count: 69,
                }],
                vec![ExpertTask {
                    gate_up: pointer(0),
                    down: pointer(1),
                    start: 0,
                    count: 7,
                }],
            ]);
            assert_eq!(words.len(), 8);
            for (task, (matrix, run)) in words.as_chunks::<2>().0.iter().zip([
                (2, (69u64 << 32) | 7),
                (0, 7u64 << 32),
                (3, (69u64 << 32) | 7),
                (1, 7u64 << 32),
            ]) {
                let [ptr, task_run] = *task;
                assert_eq!(task_run, run, "{kind:?}, matrix {matrix}");
                let offset = (ptr - base) as usize;
                let (raw, factor) = &originals[matrix];
                // These are the single-matrix layout offsets; none include the
                // packed route start from the grouped task's second word.
                let payload = offset + rows * 4;
                let scales = payload + blocks * (block_bytes - 2);
                assert_eq!(
                    &slots[offset..payload],
                    factor.repeat(rows),
                    "{kind:?}, matrix {matrix}"
                );
                for (block, bytes) in raw.chunks_exact(block_bytes).enumerate() {
                    let code = payload + block * (block_bytes - 2);
                    let scale = scales + block * 2;
                    assert_eq!(
                        &slots[code..code + unchanged_payload_prefix],
                        &bytes[2..2 + unchanged_payload_prefix],
                        "{kind:?}, matrix {matrix}, block {block}"
                    );
                    assert_eq!(
                        &slots[scale..scale + 2],
                        &bytes[..2],
                        "{kind:?}, matrix {matrix}, block {block}"
                    );
                }
            }
        }
        Ok(())
    }

    fn cost_cache(tunings: Vec<Tuning>, route_ns: Vec<Vec<u64>>) -> ExpertCache {
        let uploaders = tunings.iter().map(|_| None).collect();
        ExpertCache {
            spare: Vec::new(),
            policy: Policy::new(
                std::iter::empty::<usize>(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            ),
            slots: Vec::new(),
            kv_loan: None,
            staged: Vec::new(),
            staged_keys: Vec::new(),
            staging_shape: (0, 0),
            prefill_rings: None,
            refill_queue: VecDeque::new(),
            stage_clock: 0,
            decode_tokens: 0,
            mirror: None,
            uploaders,
            peers: Vec::new(),
            tunings,
            route_ns,
            stats: CacheStats::default(),
        }
    }

    #[test]
    fn preload_and_prefill_uploads_are_eligible_on_the_next_decode_snapshot() {
        let mut cache = cost_cache(Vec::new(), Vec::new());
        assert!(decode_upload_eligible(cache.upload_token(false), 1));

        cache.decode_tokens = 7;
        assert!(decode_upload_eligible(cache.upload_token(false), 8));
    }

    #[test]
    fn decode_uploads_wait_one_full_token_before_becoming_eligible() {
        let mut cache = cost_cache(Vec::new(), Vec::new());
        cache.decode_tokens = 7;
        let uploaded = cache.upload_token(true);
        assert!(!decode_upload_eligible(uploaded, 7));
        assert!(!decode_upload_eligible(uploaded, 8));
        assert!(decode_upload_eligible(uploaded, 9));
    }

    #[test]
    fn set_costs_maps_formats_to_layers() -> Result<()> {
        let mut cache = cost_cache(vec![Tuning::reference(); 2], vec![vec![0; 3]; 2]);
        let devices = vec![
            DeviceCosts {
                experts: vec![
                    ExpertCosts {
                        format: "NVFP4/NVFP4".to_owned(),
                        prefill_ns_per_route: 10,
                        decode_ns_per_hit: 1,
                    },
                    ExpertCosts {
                        format: "Q8_0/Q8_0".to_owned(),
                        prefill_ns_per_route: 20,
                        decode_ns_per_hit: 1,
                    },
                ],
                upload_ps_per_byte: 7,
                peer_ps_per_byte: None,
            },
            DeviceCosts {
                experts: vec![
                    ExpertCosts {
                        format: "NVFP4/NVFP4".to_owned(),
                        prefill_ns_per_route: 30,
                        decode_ns_per_hit: 1,
                    },
                    ExpertCosts {
                        format: "Q8_0/Q8_0".to_owned(),
                        prefill_ns_per_route: 40,
                        decode_ns_per_hit: 1,
                    },
                ],
                upload_ps_per_byte: 8,
                peer_ps_per_byte: Some(9),
            },
        ];
        cache.set_costs(
            &devices,
            &[
                "Q8_0/Q8_0".to_owned(),
                "NVFP4/NVFP4".to_owned(),
                "Q8_0/Q8_0".to_owned(),
            ],
        )?;
        assert_eq!(cache.route_ns, [[20, 10, 20], [40, 30, 40]]);
        assert_eq!(
            cache.tunings[0].gpu_ns_per_route,
            Tuning::reference().gpu_ns_per_route
        );
        assert_eq!(cache.tunings[0].upload_ps_per_byte, 7);
        assert_eq!(cache.tunings[1].peer_ps_per_byte, 9);
        assert!(
            cache
                .set_costs(&devices, &["MXFP8/MXFP8".to_owned()])
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn layer_route_costs_move_staging_and_ring_shares() -> Result<()> {
        let cache = cost_cache(
            vec![Tuning::reference(); 2],
            vec![vec![1, 100_000_000], vec![100_000_000, 1]],
        );
        let placement = Placement::new(&[super::super::KvLocation::Gpu(0)], 1, 2)?;
        let workload = PrefillWork {
            placement: &placement,
            page_rows: 8192,
            position: 0,
            tokens: 2048,
            width: 2048,
        };
        let loads = |layer| {
            let mut loads = cache.visit_loads(workload, layer, false);
            for load in &mut loads {
                load.free = vec![0];
            }
            loads
        };
        let first = loads(0);
        let second = loads(1);
        assert_eq!(staging_device_for_load(&first, 8, 64), Some(0));
        assert_eq!(staging_device_for_load(&second, 8, 64), Some(1));
        assert_eq!(
            prefill_ring_shares(first, &[true, true], 4, 8, 4 * 64)?,
            [4, 0]
        );
        assert_eq!(
            prefill_ring_shares(second, &[true, true], 4, 8, 4 * 64)?,
            [0, 4]
        );
        Ok(())
    }

    #[test]
    fn prefill_plan_lends_the_slots_it_counts_on_both_devices() -> Result<()> {
        let mut loads = vec![StreamLoad::default(), StreamLoad::default()];
        for load in &mut loads {
            load.free.extend(0..4);
        }
        let shares = prefill_ring_shares(loads, &[true, true], 2, 8, 2 * 64)?;
        assert_eq!(shares, [1, 1]);
        let devices = [0usize, 0, 0, 0, 1, 1, 1, 1];
        let mut policy = Policy::new(
            [4],
            vec![Some(0)],
            vec![(0..devices.len()).collect()],
            devices.to_vec(),
        );
        let plan = prefill_loan_plan(
            &policy,
            |index| devices.get(index).map(|&device| (device, 4, 4)),
            std::iter::empty::<Option<usize>>(),
            8,
            &shares,
            &[0, 0],
            16,
        )?;
        assert_eq!(plan.lent_slots(), 6);
        assert_eq!(plan.extra, [2, 2]);
        assert!(plan.lent.iter().any(|&(_, _, device, _, _)| device == 0));
        assert!(plan.lent.iter().any(|&(_, _, device, _, _)| device == 1));
        let mut free = vec![true; devices.len()];
        let lent = plan.lend(&mut policy, |slot| {
            let free = free.get_mut(slot).context("planned prefill slot")?;
            assert!(*free, "prefill plan lends a slot twice");
            *free = false;
            Ok(())
        })?;
        assert_eq!(lent, plan.lent_slots());
        assert_eq!(policy.class_slots[0].len(), devices.len() - lent);
        Ok(())
    }

    #[test]
    fn prefill_plan_spends_unallocated_budget_before_lending_slots() -> Result<()> {
        let devices = [0usize, 0, 0, 0, 1, 1, 1, 1];
        let policy = Policy::new(
            [4],
            vec![Some(0)],
            vec![(0..devices.len()).collect()],
            devices.to_vec(),
        );
        let slot = |index: usize| devices.get(index).map(|&device| (device, 4, 4));
        let plan = prefill_loan_plan(
            &policy,
            slot,
            std::iter::empty::<Option<usize>>(),
            8,
            &[1, 1],
            &[32, 0],
            16,
        )?;
        assert!(plan.lent.iter().all(|&(_, _, device, _, _)| device == 1));
        assert_eq!(plan.lent_slots(), 2);
        assert_eq!(plan.spare_slots, 4);
        assert_eq!(plan.extra, [2, 2]);
        let plan = prefill_loan_plan(
            &policy,
            slot,
            std::iter::empty::<Option<usize>>(),
            8,
            &[1, 1],
            &[20, 0],
            16,
        )?;
        assert_eq!(
            plan.lent
                .iter()
                .filter(|&&(_, _, device, _, _)| device == 0)
                .count(),
            2
        );
        assert_eq!(plan.extra, [2, 2]);
        Ok(())
    }

    #[test]
    fn prefetch_uses_staged_fraction_over_the_chunks_planned_visits() {
        let mut progress = PrefillProgress::default();
        assert!(!progress.observe(2048, 31, 128));
        assert!(progress.observe(2048, 33, 128));
        assert!(!progress.observe(2048, 0, 128));
        assert!(progress.observe(2048, 64, 128));
        assert!(!PrefillProgress::default().observe(PREFILL_PREFETCH_MIN_TOKENS - 1, 128, 128));
        assert!(PrefillProgress::default().observe(PREFILL_PREFETCH_MIN_TOKENS, 128, 128));
        assert!(!PrefillProgress::default().observe(2048, 0, 0));
    }

    #[test]
    fn prefill_ring_halves_are_disjoint_and_repeat_by_visit_parity() {
        for slots in [0, 1, 31, 32, 127, 128] {
            let even = parity_half(slots, 0);
            let odd = parity_half(slots, 1);
            assert_eq!(
                even.clone().chain(odd.clone()).collect::<Vec<_>>(),
                (0..slots).collect::<Vec<_>>()
            );
            assert_eq!(parity_half(slots, 4), even);
            assert_eq!(parity_half(slots, 5), odd);
            assert!(even.len().abs_diff(odd.len()) <= 1);
        }
    }

    #[test]
    fn prefill_split_balances_equal_devices_with_stable_ties() -> Result<()> {
        let legacy_device = |loads: &[StreamLoad], bytes: usize, routes: usize| {
            loads
                .iter()
                .enumerate()
                .filter(|(_, load)| !load.free.is_empty())
                .min_by_key(|&(ordinal, load)| {
                    let upload = (load.bytes + bytes).div_ceil(6) as u128;
                    let compute =
                        (load.routes + routes) as u128 * u128::from(load.tuning.gpu_ns_per_route);
                    (load.visit_ns as u128 + upload + compute, ordinal)
                })
                .map(|(ordinal, _)| ordinal)
        };
        let split = || -> Result<Vec<usize>> {
            let mut loads = [StreamLoad::default(), StreamLoad::default()];
            for load in &mut loads {
                load.free.extend(0..4);
            }
            let mut chosen = Vec::new();
            for _ in 0..8 {
                let device =
                    staging_device_for_load(&loads, 6_000_000, 64).context("streaming device")?;
                assert_eq!(Some(device), legacy_device(&loads, 6_000_000, 64));
                let load = loads.get_mut(device).context("streaming device load")?;
                load.free.pop();
                load.bytes += 6_000_000;
                load.routes += 64;
                chosen.push(device);
            }
            assert_eq!(staging_device_for_load(&loads, 6_000_000, 64), None);
            Ok(chosen)
        };
        assert_eq!(split()?, [0, 1, 0, 1, 0, 1, 0, 1]);
        assert_eq!(split()?, split()?);
        let mut loads = [
            StreamLoad {
                bytes: 6_000_000,
                free: vec![0],
                ..StreamLoad::default()
            },
            StreamLoad {
                routes: 201,
                free: vec![1],
                ..StreamLoad::default()
            },
        ];
        assert_eq!(staging_device_for_load(&loads, 6_000_000, 64), Some(0));
        assert_eq!(legacy_device(&loads, 6_000_000, 64), Some(0));
        loads.get_mut(1).context("second streaming device")?.routes = 199;
        assert_eq!(staging_device_for_load(&loads, 6_000_000, 64), Some(1));
        assert_eq!(legacy_device(&loads, 6_000_000, 64), Some(1));
        Ok(())
    }

    #[test]
    fn peer_copy_cost_moves_ring_shares_and_staging_to_primary() -> Result<()> {
        let loads = |peer_ps_per_byte| {
            (0..2)
                .map(|ordinal| StreamLoad {
                    visit_ns: if ordinal == 0 { 600_000 } else { 0 },
                    tuning: Tuning {
                        peer_ps_per_byte,
                        ..Tuning::reference()
                    },
                    tokens: 256,
                    row_bytes: 2048 * size_of::<f32>(),
                    free: (0..4).collect(),
                    ..StreamLoad::default()
                })
                .collect::<Vec<_>>()
        };
        let cheap = loads(167);
        let expensive = loads(2_000);
        assert_eq!(staging_device_for_load(&cheap, 6_000_000, 64), Some(1));
        assert_eq!(staging_device_for_load(&expensive, 6_000_000, 64), Some(0));
        assert_eq!(
            cheap[0].finish_ns(0, 6_000_000, 64),
            expensive[0].finish_ns(0, 6_000_000, 64)
        );
        assert_eq!(
            cheap[0].finish_ns(1, 6_000_000, 0),
            cheap[0].finish_ns(0, 6_000_000, 0)
        );
        assert_eq!(
            cheap[0].finish_ns(1, 6_000_000, 64) - cheap[0].finish_ns(0, 6_000_000, 64),
            437_781
        );
        let cheap = prefill_ring_shares(cheap, &[true, true], 4, 6_000_000, 4 * 64)?;
        let expensive = prefill_ring_shares(expensive, &[true, true], 4, 6_000_000, 4 * 64)?;
        assert_eq!(cheap, [2, 2]);
        assert_eq!(expensive, [4, 0]);
        Ok(())
    }

    #[test]
    fn busy_primary_gets_no_staged_experts_or_ring_loan() -> Result<()> {
        let placement = Placement::new(&[super::super::KvLocation::Gpu(0)], 1, 2)?;
        let workload = PrefillWork {
            placement: &placement,
            page_rows: 8192,
            position: 0,
            tokens: 2048,
            width: 2048,
        };
        let tuning = Tuning::reference();
        let loads = || {
            (0..2)
                .map(|device| StreamLoad {
                    visit_ns: workload.visit_ns(device, tuning, true),
                    free: (0..8).collect(),
                    ..StreamLoad::default()
                })
                .collect::<Vec<_>>()
        };
        let split = || -> Result<Vec<usize>> {
            let mut loads = loads();
            let mut chosen = Vec::new();
            for _ in 0..8 {
                let device =
                    staging_device_for_load(&loads, 6_000_000, 64).context("streaming device")?;
                let load = loads.get_mut(device).context("streaming device load")?;
                load.free.pop();
                load.bytes += 6_000_000;
                load.routes += 64;
                chosen.push(device);
            }
            Ok(chosen)
        };
        assert_eq!(split()?, vec![1; 8]);
        assert_eq!(split()?, split()?);
        let shares = || prefill_ring_shares(loads(), &[true, true], 8, 6_000_000, 8 * 64);
        assert_eq!(shares()?, [0, 8]);
        assert_eq!(shares()?, shares()?);

        let mut single = loads();
        single.pop();
        assert_eq!(staging_device_for_load(&single, 6_000_000, 64), Some(0));
        assert_eq!(
            prefill_ring_shares(single, &[true], 8, 6_000_000, 8 * 64)?,
            [8]
        );
        Ok(())
    }

    #[test]
    fn full_attention_load_counts_only_visible_rows_on_each_gpu() -> Result<()> {
        use super::super::KvLocation::{Gpu, Host};

        let placement = Placement::new(&[Gpu(0), Host, Gpu(1), Gpu(0)], 4, 2)?;
        let workload = PrefillWork {
            placement: &placement,
            page_rows: 256,
            position: 512,
            tokens: 128,
            width: 2048,
        };
        let tuning = Tuning::reference();
        let dense = workload.tokens * tuning.dense_ns_per_token_visit;
        let attention = workload.tokens * tuning.attention_ns_per_token_visit;
        assert_eq!(
            workload.visit_ns(0, tuning, false),
            dense + attention * 2 / 5
        );
        assert_eq!(workload.visit_ns(1, tuning, false), attention / 5);
        assert_eq!(workload.visit_ns(0, tuning, true), dense + attention);
        assert_eq!(workload.visit_ns(1, tuning, true), 0);
        Ok(())
    }

    #[test]
    fn expert_staging_ignores_zero_budget_peers() {
        assert_eq!(staging_device(&[128]), Some(0));
        assert_eq!(staging_device(&[128, 0, 0]), Some(0));
        assert_eq!(staging_device(&[128, 128, 0, 128]), Some(1));
        assert_eq!(staging_device(&[128, 0, 128]), None);
    }

    #[test]
    fn kv_loan_does_not_displace_peer_expert_slots() -> Result<()> {
        let classes = [(24, 4), (24, 8)];
        assert_eq!(
            policy_slot_counts(&[20, 28], &classes, 48, &[0, 0], &[])?.counts,
            [[2, 1], [3, 1]]
        );
        assert_eq!(
            policy_slot_counts(&[20, 28], &classes, 48, &[32, 0], &[])?.counts,
            [[3, 2], [3, 1]]
        );
        Ok(())
    }

    #[test]
    fn balanced_budgets_offset_primary_dense_and_attention_time() {
        assert_eq!(balanced_budgets(&[100], 50, &[(0, 10)]), None);
        assert_eq!(balanced_budgets(&[40, 40], 100, &[(0, 10), (0, 10)]), None);
        assert_eq!(
            balanced_budgets(&[20, 20], 20, &[(0, 200), (0, 200)]),
            Some(vec![20, 10])
        );
        assert_eq!(
            balanced_budgets(&[100, 100], 100, &[(100, 200), (0, 200)]),
            Some(vec![100, 75])
        );
        assert_eq!(
            balanced_budgets(&[12, 12], 15, &[(425, 354), (0, 354)]),
            Some(vec![12, 12])
        );
        assert_eq!(
            balanced_budgets(&[100, 100, 100], 120, &[(500, 300), (0, 300), (0, 600)]),
            Some(vec![100, 80, 40])
        );
    }

    #[test]
    fn balanced_slots_recover_each_class_after_rounding() -> Result<()> {
        let budgets = [10, 100];
        let classes = [(48, 3), (49, 7)];
        let loads = [(0, 100); 2];
        let slots = policy_slot_counts(&budgets, &classes, 97, &[0, 0], &loads)?;
        assert!(slots.balanced);
        assert_eq!(slots.counts, [[1, 0], [15, 7]]);
        assert_eq!(slots.base_resident_bytes, 97);
        assert_eq!(slots.spare, [7, 6]);
        Ok(())
    }

    #[test]
    fn balanced_peer_spare_funds_prefill_without_lending_slots() -> Result<()> {
        let slots = policy_slot_counts(&[16, 64], &[(32, 8)], 32, &[0, 16], &[(0, 100); 2])?;
        assert!(slots.balanced);
        assert_eq!(slots.counts, [[2], [2]]);
        assert_eq!(slots.spare, [0, 48]);
        let devices = vec![0, 0, 1, 1];
        let policy = Policy::new([4], vec![Some(0)], vec![vec![0, 1, 2, 3]], devices.clone());
        let plan = prefill_loan_plan(
            &policy,
            |index| devices.get(index).map(|&device| (device, 4, 4)),
            [],
            8,
            &[0, 1],
            &slots.spare,
            0,
        )?;
        assert_eq!(plan.lent_slots(), 0);
        assert_eq!(plan.spare_slots, 2);
        assert_eq!(plan.extra, [0, 2]);
        Ok(())
    }

    #[test]
    fn balanced_peer_with_full_attention_pages_gets_fewer_expert_bytes() -> Result<()> {
        use super::super::KvLocation::{Gpu, Host};

        let tunings = [Tuning {
            dense_ns_per_token_visit: 10,
            attention_ns_per_token_visit: 20,
            gpu_ns_per_route: 10,
            ..Tuning::reference()
        }; 2];
        let no_peer_pages = Placement::new(&[Gpu(0), Host, Host, Host], 4, 2)?;
        let peer_pages = Placement::new(&[Gpu(0), Gpu(1), Host, Host], 4, 2)?;
        let loads_without = expert_balance_loads(&tunings, &no_peer_pages, 2, 4, 20, &[]);
        let loads_with = expert_balance_loads(&tunings, &peer_pages, 2, 4, 20, &[]);
        assert_eq!(loads_without, [(120, 200), (0, 200)]);
        assert_eq!(loads_with, [(120, 200), (20, 200)]);
        let slots = |loads| policy_slot_counts(&[100, 100], &[(100, 1)], 100, &[0, 0], loads);
        assert_eq!(slots(&loads_without)?.counts, [[20], [80]]);
        assert_eq!(slots(&loads_with)?.counts, [[25], [75]]);
        Ok(())
    }

    #[test]
    fn balanced_slot_counts_follow_measured_decode_costs() -> Result<()> {
        let tunings = [Tuning::reference(); 2];
        let placement = Placement::new(&[super::super::KvLocation::Gpu(0)], 1, 2)?;
        let demand = HashMap::from([("Q8_0/Q8_0".to_owned(), 100)]);
        let formats = [super::super::ExpertFormat {
            format: "Q8_0/Q8_0".to_owned(),
            first_layer: 0,
        }];
        let mut profiles = [tunings[0].costs(0, &formats), tunings[1].costs(1, &formats)];
        let slots = |measured: &[u128]| {
            let loads = expert_balance_loads(&tunings, &placement, 0, 0, 20, measured);
            policy_slot_counts(&[100, 100], &[(100, 1)], 100, &[0, 0], &loads)
        };
        let measured = |profiles: &[DeviceCosts]| {
            profiles
                .iter()
                .map(|costs| measured_expert_load(costs, &demand, 100, 20))
                .collect::<Vec<_>>()
        };
        let estimated = slots(&[])?;
        assert_eq!(estimated.counts, [[50], [50]]);

        let identical = slots(&measured(&profiles))?;
        assert!(identical.balanced);
        assert_eq!(identical.counts, estimated.counts);
        assert!(!identical.should_replace(Some(&estimated)));
        assert!(identical.should_replace(None));

        profiles[1].experts[0].decode_ns_per_hit *= 2;
        let slower_peer = slots(&measured(&profiles))?;
        assert_eq!(slower_peer.counts, [[67], [33]]);
        assert!(slower_peer.should_replace(Some(&estimated)));
        assert!(!slower_peer.should_replace(Some(&slower_peer)));
        Ok(())
    }

    #[test]
    fn scaled_expert_loads_keep_the_estimated_scale() {
        assert_eq!(scaled_expert_loads(&[100, 100], &[700, 1400]), [66, 133]);
        assert_eq!(scaled_expert_loads(&[100, 100], &[700, 720]), [100, 100]);
        assert_eq!(scaled_expert_loads(&[100, 100], &[700, 0]), [100, 100]);
        assert_eq!(scaled_expert_loads(&[100, 100], &[700]), [100, 100]);
    }

    #[test]
    fn measured_expert_load_weights_decode_costs_by_format_demand() {
        let formats = [
            super::super::ExpertFormat {
                format: "Q8_0/Q8_0".to_owned(),
                first_layer: 0,
            },
            super::super::ExpertFormat {
                format: "Q5_K/Q8_0".to_owned(),
                first_layer: 1,
            },
        ];
        let mut costs = Tuning::reference().costs(0, &formats);
        costs.experts[0].decode_ns_per_hit = 10;
        costs.experts[1].decode_ns_per_hit = 15;
        let demand = HashMap::from([("Q5_K/Q8_0".to_owned(), 20), ("Q8_0/Q8_0".to_owned(), 60)]);
        assert_eq!(measured_expert_load(&costs, &demand, 80, 4), 45);
    }

    #[test]
    fn fragmented_base_budgets_keep_unbalanced_loan_counts() -> Result<()> {
        let loads = [(0, 100); 2];
        let slots = policy_slot_counts(&[3, 1], &[(4, 4)], 4, &[1, 0], &loads)?;
        assert!(!slots.balanced);
        assert_eq!(slots.counts, [[1], [0]]);
        assert_eq!(slots.base_resident_bytes, 0);
        assert_eq!(slots.spare, [0, 1]);
        Ok(())
    }

    #[test]
    fn primary_last_takes_the_slots_peers_leave() -> Result<()> {
        let loads = [(100, 200), (0, 200)];
        let slots = policy_slot_counts(&[30, 10], &[(28, 4)], 28, &[0, 0], &loads)?;
        assert_eq!(slots.counts, [[5], [2]]);
        assert_eq!(slots.base_resident_bytes, 28);
        let slots = policy_slot_counts(&[30, 10], &[(28, 4)], 28, &[0, 0], &[])?;
        assert_eq!(slots.counts, [[7], [0]]);
        let slots = policy_slot_counts(&[8, 12], &[(24, 4), (24, 8)], 48, &[0, 0], &loads)?;
        assert_eq!(slots.counts, [[1, 0], [1, 0]]);
        Ok(())
    }

    #[test]
    fn zero_base_device_gets_only_loan_slots_after_peers_keep_their_base() -> Result<()> {
        let slots = policy_slot_counts(&[0, 16, 0], &[(40, 4)], 40, &[24, 0, 24], &[])?;
        assert_eq!(slots.counts, [[6], [4], [0]]);
        assert_eq!(slots.base_resident_bytes, 16);
        let slots = policy_slot_counts(&[0, 16, 0], &[(40, 4)], 40, &[12, 0, 24], &[])?;
        assert_eq!(slots.counts, [[3], [4], [3]]);
        Ok(())
    }

    #[test]
    fn returning_kv_loan_restores_spare_for_prefill() -> Result<()> {
        let budgets = [22, 28];
        let classes = [(24, 4), (24, 8)];
        let counts = policy_slot_counts(&budgets, &classes, 48, &[16, 0], &[])?.counts;
        assert_eq!(counts, [[3, 2], [3, 1]]);
        let loan = KvLoan {
            base_policy_bytes: vec![Some(budgets[0]), None],
            total_demand: 48,
            classes: classes.to_vec(),
        };
        let mut slots = Vec::new();
        let mut class_slots = vec![Vec::new(); classes.len()];
        let mut spare = budgets;
        for (device, counts) in counts.iter().enumerate() {
            for ((&count, &(_, stride)), indices) in
                counts.iter().zip(&classes).zip(&mut class_slots)
            {
                for _ in 0..count {
                    indices.push(slots.len());
                    slots.push(Some((device, stride / 2, stride / 2)));
                    spare[device] = spare[device].saturating_sub(stride);
                }
            }
        }
        assert_eq!(spare, [0, 8]);
        let mut policy = Policy::new(
            [6, 3],
            vec![Some(0), Some(1)],
            class_slots,
            slots
                .iter()
                .flatten()
                .map(|&(device, _, _)| device)
                .collect(),
        );
        let base = budgets[0];
        for (remaining, expected_spare) in [(2, 2), (0, 6)] {
            let removed = loan.trim(&mut policy, 0, base, base + remaining, &mut spare[0])?;
            assert_eq!(removed.len(), 1);
            for index in removed {
                assert_eq!(slots[index].take().map(|(device, _, _)| device), Some(0));
            }
            assert_eq!(spare, [expected_spare, 8]);
        }
        let plan = prefill_loan_plan(
            &policy,
            |index| slots.get(index).copied().flatten(),
            std::iter::empty::<Option<usize>>(),
            8,
            &[0, 0],
            &spare,
            6,
        )?;
        assert_eq!(plan.lent_slots(), 0);
        assert_eq!(plan.freed, [6, 8]);
        Ok(())
    }

    #[test]
    fn returning_peer_loan_only_trims_highest_peer_policy_slots() -> Result<()> {
        let mut policy = Policy::new(
            [4, 4],
            vec![Some(0), Some(1)],
            vec![vec![0, 2, 3, 4], vec![1, 5, 6]],
            vec![0, 0, 1, 1, 1, 1, 1],
        );
        let staged = policy.resident.len();
        for (slot, key) in [
            (0, (0, 0)),
            (1, (1, 0)),
            (2, (0, 1)),
            (3, (0, 2)),
            (4, (0, 3)),
            (5, (1, 1)),
            (6, (1, 2)),
        ] {
            policy.install(Admission { slot, key })?;
        }
        // Equal byte demand, but the second format's slots cost twice as much.
        let mut removed = Vec::new();
        for (class, stride) in [4, 8].into_iter().enumerate() {
            let keep = budget_slots(16, 24, stride, 48);
            policy.trim_device(1, class, keep, &mut removed)?;
        }
        assert_eq!(removed, [4, 6]);
        assert!(!removed.contains(&staged));
        assert_eq!(policy.class_slots, [vec![0, 2, 3], vec![1, 5]]);
        assert_eq!(policy.lookup.get(&(0, 0)), Some(&0));
        assert_eq!(policy.lookup.get(&(1, 0)), Some(&1));
        assert!(!policy.lookup.contains_key(&(0, 3)));
        assert!(!policy.lookup.contains_key(&(1, 2)));
        assert!(policy.resident[4].is_none());
        assert!(policy.resident[6].is_none());
        Ok(())
    }

    #[test]
    fn mirror_offsets_are_per_class_and_skip_uncached_layers() -> Result<()> {
        let layout = MirrorLayout::new(
            [
                (Some(0), 2, (8, 4)),
                (Some(1), 3, (16, 8)),
                (None, 5, (32, 16)),
                (Some(0), 1, (8, 4)),
                (Some(1), 2, (16, 8)),
            ],
            2,
        )?;
        let ranges =
            |layer: usize, expert| layout.layers[layer].and_then(|entry| entry.ranges(expert));
        assert_eq!(layout.class_bytes, [36, 120]);
        assert_eq!(layout.total_bytes, 156);
        assert_eq!(ranges(0, 0), Some((0..8, 8..12)));
        assert_eq!(ranges(0, 1), Some((12..20, 20..24)));
        assert_eq!(ranges(0, 2), None);
        assert_eq!(ranges(1, 2), Some((48..64, 64..72)));
        assert_eq!(ranges(2, 0), None);
        assert_eq!(ranges(3, 0), Some((24..32, 32..36)));
        assert_eq!(ranges(4, 1), Some((96..112, 112..120)));
        Ok(())
    }

    #[test]
    fn mirror_rejects_total_size_overflow() {
        let part = isize::MAX as usize / 2;
        let error = MirrorLayout::new((0..3).map(|class| (Some(class), 1, (part, part))), 3)
            .err()
            .expect("three classes exceed usize");
        assert_eq!(error.to_string(), "expert mirror total size overflow");
    }

    #[test]
    fn mirror_bytes_match_staging_repack() -> Result<()> {
        let gate_shape = (128, 4);
        let down_shape = (128, 2);
        let count = 2;
        let gate = Tensor::new(Kind::Q8, &[gate_shape.0, gate_shape.1, count], 0)?;
        let down = Tensor::new(
            Kind::GgmlNv4,
            &[down_shape.0, down_shape.1, count],
            gate.range().end,
        )?;
        let factors = Tensor::new(Kind::F32, &[count], down.range().end)?;
        let down = down.with_factors(factors, count)?;
        let mut map: Vec<u8> = (0..down.range().end).map(|i| (i % 251) as u8).collect();
        map.extend(0.75f32.to_le_bytes());
        map.extend(1.25f32.to_le_bytes());
        let gate_len = gate.range().len() / count;
        let down_len = repacked_len(Kind::GgmlNv4, down.range().len() / count, down_shape.1);
        let layout = MirrorLayout::new([(Some(0), count, (gate_len, down_len))], 1)?;
        let layer = layout.layers[0].context("mirror test layer")?;
        let mut bytes = vec![0; layout.total_bytes];
        let kinds = layer.fill(&mut bytes, &map, (gate, down), (gate_shape, down_shape))?;
        let expert = 1;
        let (gate_range, down_range) = layer.ranges(expert).context("mirror test expert")?;
        let mut staged_gate = vec![0; gate_len];
        let mut staged_down = vec![0; down_len];
        let gate_kind = repack_expert(
            Kind::Q8,
            gate.expert_bytes(&map, expert, gate_shape.1)?,
            gate_shape,
            &mut staged_gate,
            1.0,
        )?;
        let down_kind = repack_expert(
            Kind::GgmlNv4,
            down.expert_bytes(&map, expert, down_shape.1)?,
            down_shape,
            &mut staged_down,
            1.25,
        )?;
        assert_eq!(kinds, [gate_kind, down_kind]);
        assert_eq!(bytes[gate_range], staged_gate);
        assert_eq!(bytes[down_range], staged_down);
        Ok(())
    }

    #[test]
    fn tail_skip_filters_admissions_but_keeps_route_counts() -> Result<()> {
        for skip in [None, Some(1)] {
            let mut policy = Policy::new([5], vec![Some(0)], vec![vec![0, 1]], vec![0, 1]);
            policy.install(Admission {
                slot: 1,
                key: (0, 4),
            })?;
            let mut work = ExpertWork::default();
            work.group(&[1, 0, 4, 2, 0, 4, 3, 0, 4], 3);
            let admissions = policy.plan(0, 0, false, &mut work.groups, 1, skip)?;

            // The busiest miss loses its admission only with skip on. Tied eligible
            // experts still keep group order. The tail expert on GPU 1 remains a hit.
            assert_eq!(admissions.len(), 1);
            assert_eq!(admissions[0].slot, 0);
            assert_eq!(admissions[0].key, (0, usize::from(skip.is_some())));
            assert_eq!(work.groups[0].skipped, skip.is_some());
            assert_eq!(work.groups[0].cache_slot, None);
            assert_eq!(work.groups[4].cache_slot, Some(1));
            assert!(!work.groups[4].skipped);
            assert_eq!(policy.recent[0], [3, 1, 1, 1, 3]);
            assert_eq!(policy.total[0], policy.recent[0]);

            let mut stats = CacheStats::default();
            stats.record_routes(&work, 3)?;
            assert_eq!(stats.routes, 9);
            assert_eq!(stats.skipped, if skip.is_some() { 3 } else { 0 });
            assert_eq!(stats.missed_by_place, [3, 3, 0]);
        }
        Ok(())
    }

    #[test]
    fn admission_uses_physical_layer_frequency_and_pins_current_hits() -> Result<()> {
        let mut policy = Policy::new([3, 3], vec![Some(0), Some(0)], vec![vec![0]], vec![0]);
        let mut group = [Group {
            expert: 0,
            routes: 0..1,
            ..Group::default()
        }];
        let admission = policy
            .plan(0, 0, false, &mut group, 1, None)?
            .pop()
            .context("initial admission")?;
        policy.install(admission)?;
        assert!(policy.plan(0, 0, false, &mut group, 1, None)?.is_empty());
        assert_eq!(group[0].cache_slot, Some(0));
        assert!(policy.plan(1, 0, false, &mut group, 1, None)?.is_empty());
        assert_eq!(group[0].cache_slot, None);
        group[0].routes = 0..3;
        let admission = policy
            .plan(1, 1, false, &mut group, 1, None)?
            .pop()
            .context("eviction")?;
        policy.install(admission)?;
        group[0].routes = 0..1;
        assert!(policy.plan(0, 1, false, &mut group, 1, None)?.is_empty());
        assert_eq!(group[0].cache_slot, None);
        Ok(())
    }

    #[test]
    fn pending_decode_admission_reserves_its_slot_for_the_token() -> Result<()> {
        let mut policy = Policy::new([2], vec![Some(0)], vec![vec![0]], vec![0]);
        let mut work = ExpertWork::default();
        work.group(&[0], 1);
        let admission = policy
            .plan_reserved(0, 0, false, &mut work.groups, (1, &[false]), None)?
            .pop()
            .context("first visit admission")?;
        policy.install(admission)?;
        work.group(&[1, 1], 2);
        assert!(
            policy
                .plan_reserved(0, 0, false, &mut work.groups, (1, &[true]), None)?
                .is_empty()
        );
        assert_eq!(policy.lookup.get(&(0, 0)), Some(&0));
        assert_eq!(
            policy.plan(0, 1, false, &mut work.groups, 1, None)?.len(),
            1
        );
        Ok(())
    }

    #[test]
    fn prefill_keeps_prompt_experts_that_decode_would_evict() -> Result<()> {
        let mut policy = Policy::new([2], vec![Some(0)], vec![vec![0]], vec![0]);
        let group = |expert, routes: Range<usize>| Group {
            expert,
            routes,
            ..Group::default()
        };
        // Expert 0 is hot across the prompt, then six aging intervals clear its recent
        // count while its total stays.
        let mut groups = [group(0, 0..32)];
        let admission = policy
            .plan(0, 0, true, &mut groups, 1, None)?
            .pop()
            .context("initial admission")?;
        policy.install(admission)?;
        let mut aging = [];
        policy.plan(0, 6 * AGE_INTERVAL, true, &mut aging, 1, None)?;
        // A newcomer with fewer total routes cannot evict it in prefill.
        let mut groups = [group(1, 0..2)];
        assert!(
            policy
                .plan(0, 6 * AGE_INTERVAL, true, &mut groups, 1, None)?
                .is_empty()
        );
        assert_eq!(groups[0].cache_slot, None);
        // In decode the same newcomer beats the resident's aged recent count.
        let admission = policy
            .plan(0, 6 * AGE_INTERVAL, false, &mut groups, 1, None)?
            .pop()
            .context("decode eviction")?;
        assert_eq!(admission.key, (0, 1));
        assert_eq!(admission.slot, 0);
        Ok(())
    }

    #[test]
    fn several_admissions_take_distinct_slots_most_frequent_first() -> Result<()> {
        let mut policy = Policy::new([4], vec![Some(0)], vec![vec![0, 1, 2]], vec![0, 0, 0]);
        let group = |expert, routes: Range<usize>| Group {
            expert,
            routes,
            ..Group::default()
        };
        let mut groups = [group(0, 0..1), group(1, 1..4), group(2, 4..6)];
        let admissions = policy.plan(0, 0, false, &mut groups, 2, None)?;
        let keys: Vec<_> = admissions.iter().map(|admission| admission.key).collect();
        assert_eq!(keys, [(0, 1), (0, 2)]);
        assert_eq!(admissions[0].slot, 0);
        assert_eq!(admissions[1].slot, 1);
        for admission in admissions {
            policy.install(admission)?;
        }
        // One empty slot left: the hotter of two new misses takes it, and the other
        // may not evict experts this visit used.
        let mut groups = [
            group(1, 0..1),
            group(2, 1..2),
            group(3, 2..6),
            group(0, 6..8),
        ];
        let admissions = policy.plan(0, 0, false, &mut groups, 4, None)?;
        let keys: Vec<_> = admissions
            .iter()
            .map(|admission| (admission.key, admission.slot))
            .collect();
        assert_eq!(keys, [((0, 3), 2)]);
        Ok(())
    }

    #[test]
    fn admissions_balance_devices_by_layer_load() -> Result<()> {
        // One class of four slots, two on each device; layers 0 and 1 share it.
        let mut policy = Policy::new(
            [4, 4],
            vec![Some(0), Some(0)],
            vec![vec![0, 1, 2, 3]],
            vec![0, 0, 1, 1],
        );
        let group = |expert, routes: Range<usize>| Group {
            expert,
            routes,
            ..Group::default()
        };
        // The first admission has no load to compare, so it takes device 0's first
        // empty slot.
        let mut groups = [group(0, 0..8)];
        let admission = policy
            .plan(0, 0, false, &mut groups, 1, None)?
            .pop()
            .context("hot layer 0 expert")?;
        assert_eq!(admission.key, (0, 0));
        assert_eq!(admission.slot, 0);
        policy.install(admission)?;
        // Layer 0 now has load 8 on device 0 and none on device 1, so its next
        // admission takes the first empty slot on device 1 although device 0 still
        // has slot 1 free.
        let mut groups = [group(1, 0..4)];
        let admission = policy
            .plan(0, 0, false, &mut groups, 1, None)?
            .pop()
            .context("second layer 0 expert")?;
        assert_eq!(admission.key, (0, 1));
        assert_eq!(admission.slot, 2);
        policy.install(admission)?;
        // Layer 1 ranks by its own residents, so layer 0's load does not push it off
        // device 0.
        let mut groups = [group(0, 0..1)];
        let admission = policy
            .plan(1, 0, false, &mut groups, 1, None)?
            .pop()
            .context("layer 1 expert")?;
        assert_eq!(admission.key, (1, 0));
        assert_eq!(admission.slot, 1);
        Ok(())
    }

    #[test]
    fn preload_fills_every_slot_on_every_device_in_expert_layer_order() -> Result<()> {
        // Class 0 (slots 0-7) holds layers 0 and 1; class 1 (slots 8-13) holds
        // layers 2 and 3. Device 0 has 2 + 2 slots, device 1 has 2 + 2 and device 2
        // has 4 + 2.
        let mut policy = Policy::new(
            [6, 6, 4, 4],
            vec![Some(0), Some(0), Some(1), Some(1)],
            vec![vec![0, 1, 2, 3, 4, 5, 6, 7], vec![8, 9, 10, 11, 12, 13]],
            vec![0, 0, 1, 1, 2, 2, 2, 2, 0, 0, 1, 1, 2, 2],
        );
        let admissions = policy.preload()?;
        let keys: Vec<_> = admissions.iter().map(|admission| admission.key).collect();
        // Expert-major, layer-minor, class by class, on every device.
        assert_eq!(
            keys,
            [
                (0, 0),
                (1, 0),
                (0, 1),
                (1, 1),
                (0, 2),
                (1, 2),
                (0, 3),
                (1, 3),
                (2, 0),
                (3, 0),
                (2, 1),
                (3, 1),
                (2, 2),
                (3, 2),
            ]
        );
        assert_eq!(
            keys.iter()
                .copied()
                .collect::<std::collections::HashSet<_>>()
                .len(),
            keys.len()
        );
        assert_eq!(admissions.len(), 14);
        for admission in admissions {
            policy.install(admission)?;
        }
        assert!(policy.resident.iter().all(Option::is_some));
        for (class, slots) in policy.class_slots.iter().enumerate() {
            for &slot in slots {
                let Some(resident) = policy.resident.get(slot).and_then(Option::as_ref) else {
                    continue;
                };
                assert_eq!(
                    policy.classes.get(resident.key.0).copied().flatten(),
                    Some(class)
                );
            }
        }
        // Class 0's devices hold 2, 2 and 4 slots, so each layer's four experts split
        // 1:1:2. Class 1's devices hold 2 each, so its three experts split 1:1:1.
        let mut split = std::collections::HashMap::<(usize, usize), usize>::new();
        for (slot, resident) in policy.resident.iter().enumerate() {
            let Some(resident) = resident else { continue };
            *split
                .entry((resident.key.0, policy.devices[slot]))
                .or_default() += 1;
        }
        let expected = [
            ((0, 0), 1),
            ((0, 1), 1),
            ((0, 2), 2),
            ((1, 0), 1),
            ((1, 1), 1),
            ((1, 2), 2),
            ((2, 0), 1),
            ((2, 1), 1),
            ((2, 2), 1),
            ((3, 0), 1),
            ((3, 1), 1),
            ((3, 2), 1),
        ];
        assert_eq!(split.len(), expected.len());
        for (key, count) in expected {
            assert_eq!(split.get(&key), Some(&count));
        }
        Ok(())
    }

    #[test]
    fn preload_leaves_slots_empty_when_experts_run_out() -> Result<()> {
        // Two layers with two experts each against seven slots: only four keys
        // exist, so three slots stay empty.
        let mut policy = Policy::new(
            [2, 2],
            vec![Some(0), Some(0)],
            vec![vec![0, 1, 2, 3, 4, 5, 6]],
            vec![0, 0, 1, 1, 1, 1, 1],
        );
        let admissions = policy.preload()?;
        let keys: Vec<_> = admissions.iter().map(|admission| admission.key).collect();
        assert_eq!(keys, [(0, 0), (1, 0), (0, 1), (1, 1)]);
        for admission in admissions {
            policy.install(admission)?;
        }
        assert!(policy.resident[..4].iter().all(Option::is_some));
        assert!(policy.resident[4..].iter().all(Option::is_none));
        Ok(())
    }

    #[test]
    fn preload_fills_every_slot_on_a_single_device() -> Result<()> {
        // One device, one layer with more experts than slots: every slot is filled.
        let mut policy = Policy::new([8], vec![Some(0)], vec![vec![0, 1, 2, 3]], vec![0; 4]);
        let admissions = policy.preload()?;
        let keys: Vec<_> = admissions.iter().map(|admission| admission.key).collect();
        assert_eq!(keys, [(0, 0), (0, 1), (0, 2), (0, 3)]);
        for admission in admissions {
            policy.install(admission)?;
        }
        assert!(policy.resident.iter().all(Option::is_some));
        Ok(())
    }

    #[test]
    fn prefill_lend_restores_slots_in_order_and_refills_hottest_missing() -> Result<()> {
        // Two layers of four experts in one class, four slots.
        let mut policy = Policy::new(
            [4, 4],
            vec![Some(0), Some(0)],
            vec![vec![0, 1, 2, 3]],
            vec![0; 4],
        );
        policy.install(Admission {
            slot: 0,
            key: (0, 0),
        })?;
        policy.install(Admission {
            slot: 3,
            key: (1, 2),
        })?;
        *policy
            .total
            .get_mut(0)
            .and_then(|row| row.get_mut(3))
            .unwrap() = 9;
        *policy
            .total
            .get_mut(1)
            .and_then(|row| row.get_mut(1))
            .unwrap() = 9;
        *policy
            .total
            .get_mut(1)
            .and_then(|row| row.get_mut(2))
            .unwrap() = 20;
        // Lending slot 3 drops (1, 2), which then counts as missing.
        assert_eq!(policy.lend(3)?, 0);
        assert_eq!(policy.lend(1)?, 0);
        assert_eq!(policy.class_slots[0], vec![0, 2]);
        assert!(!policy.lookup.contains_key(&(1, 2)));
        policy.restore(3, 0)?;
        policy.restore(1, 0)?;
        assert_eq!(policy.class_slots[0], vec![0, 1, 2, 3]);
        assert!(policy.resident[1].is_none());
        assert!(policy.resident[3].is_none());
        assert!(!policy.lookup.contains_key(&(1, 2)));
        assert_eq!(policy.lookup.get(&(0, 0)), Some(&0));
        let refill = policy.refill(&[(1, 0), (3, 0)])?;
        let keys: Vec<_> = refill.iter().map(|a| (a.slot, a.key)).collect();
        // Most routed first; the tie at 9 goes to the lower layer. (0, 0) is resident.
        assert_eq!(keys, vec![(1, (1, 2)), (3, (0, 3))]);
        assert_eq!(
            policy.refill(&[(1, 0), (3, 0)])?.len(),
            2,
            "refill is repeatable"
        );
        Ok(())
    }

    #[test]
    fn refill_queue_skips_occupied_slots_and_resident_experts() -> Result<()> {
        let mut policy = Policy::new([5], vec![Some(0)], vec![vec![0, 1, 2, 3]], vec![0; 4]);
        let mut queue = VecDeque::from(policy.refill(&[(0, 0), (1, 0), (2, 0), (3, 0)])?);
        // Decode took the first slot and installed the first remaining key elsewhere.
        policy.install(Admission {
            slot: 0,
            key: (0, 1),
        })?;
        let first = policy.next_refill(&mut queue).context("first refill")?;
        assert_eq!((first.slot, first.key), (2, (0, 2)));
        policy.install(first)?;
        assert_eq!(queue.len(), 1);
        let last = policy.next_refill(&mut queue).context("last refill")?;
        assert_eq!((last.slot, last.key), (3, (0, 3)));
        assert!(policy.next_refill(&mut queue).is_none());
        Ok(())
    }

    #[test]
    fn slot_classes_admit_and_evict_only_their_own_slots() -> Result<()> {
        // Layer 0 uses class 0 (slots 0-1), layer 1 class 1 (slot 2), layer 2 is uncached.
        let mut policy = Policy::new(
            [4, 4, 4],
            vec![Some(0), Some(1), None],
            vec![vec![0, 1], vec![2]],
            vec![0, 0, 0],
        );
        let group = |expert, routes| {
            [Group {
                expert,
                routes,
                ..Group::default()
            }]
        };
        for (layer, expert, slot) in [(0, 0, 0), (1, 0, 2), (0, 1, 1)] {
            let mut groups = group(expert, 0..1);
            let admission = policy
                .plan(layer, 0, false, &mut groups, 1, None)?
                .pop()
                .context("fill")?;
            assert_eq!(admission.slot, slot);
            policy.install(admission)?;
        }
        // Class 1 is full: a hotter layer 1 expert evicts slot 2, never a class 0 slot.
        let mut groups = group(1, 0..3);
        let admission = policy
            .plan(1, 0, false, &mut groups, 1, None)?
            .pop()
            .context("eviction")?;
        assert_eq!(admission.slot, 2);
        policy.install(admission)?;
        let mut groups = group(0, 0..1);
        policy.plan(0, 0, false, &mut groups, 1, None)?;
        assert_eq!(groups[0].cache_slot, Some(0));
        let mut groups = group(0, 0..4);
        assert!(policy.plan(2, 0, false, &mut groups, 1, None)?.is_empty());
        assert_eq!(groups[0].cache_slot, None);
        Ok(())
    }

    #[test]
    fn hits_and_rollbacks_follow_slot_contents() -> Result<()> {
        let Some(device) = super::super::tests::device()? else {
            return Ok(());
        };
        let slot = |content: Key| -> Result<Option<Slot>> {
            let matrix = || -> Result<Matrix> {
                Ok(Matrix {
                    data: device.stream.alloc_zeros::<u8>(16)?,
                    kind: 0,
                    width: 0,
                    rows: 0,
                })
            };
            Ok(Some(Slot {
                device: 0,
                gate_up: matrix()?,
                down: matrix()?,
                content: Some(content),
                ready: None,
                uploaded_token: None,
                released: None,
            }))
        };
        let mut cache = ExpertCache {
            spare: Vec::new(),
            policy: Policy::new([4], vec![Some(0)], vec![vec![0, 1]], vec![0, 0]),
            slots: vec![slot((0, 0))?, slot((0, 1))?, slot((0, 3))?],
            kv_loan: None,
            staged: vec![2],
            staged_keys: vec![Some(((0, 3), 1))],
            staging_shape: (0, 0),
            prefill_rings: None,
            refill_queue: VecDeque::new(),
            stage_clock: 1,
            decode_tokens: 0,
            uploaders: vec![None],
            peers: Vec::new(),
            tunings: vec![Tuning::reference()],
            route_ns: vec![vec![Tuning::reference().gpu_ns_per_route]],
            mirror: None,
            stats: CacheStats::default(),
        };
        let current = Admission {
            slot: 0,
            key: (0, 0),
        };
        let never_uploaded = Admission {
            slot: 1,
            key: (0, 2),
        };
        cache.policy.install(current)?;
        cache.policy.install(never_uploaded)?;

        let top = 1;
        let mut work = ExpertWork::default();
        work.group(&[0, 1, 2], top);
        cache.plan_hits(&mut work, None, None, (0, 0, top, false, None))?;
        let slots: Vec<_> = work
            .groups
            .iter()
            .map(|group| (group.expert, group.cache_slot))
            .collect();
        assert_eq!(slots, [(0, Some(0)), (1, None), (2, None)]);

        cache.abandon_decode(&[current, never_uploaded]);
        assert_eq!(cache.policy.lookup.get(&(0, 0)), Some(&0));
        assert_eq!(cache.policy.lookup.get(&(0, 2)), None);
        assert!(cache.policy.resident.get(1).is_some_and(Option::is_none));

        cache.forget_slot(0);
        assert_eq!(cache.policy.lookup.get(&(0, 0)), None);
        assert!(
            cache
                .slots
                .first()
                .and_then(Option::as_ref)
                .is_some_and(|slot| slot.content.is_none())
        );
        cache.forget_slot(2);
        assert_eq!(cache.staged_keys, [None]);
        Ok(())
    }

    #[test]
    fn mixed_experts_match_all_cpu_in_route_order() -> Result<()> {
        use crate::{cuda::experts::ExpertWeights, tensor::Tensor};
        use half::f16;

        let Some(device) = super::super::tests::device()? else {
            return Ok(());
        };
        // The cache only holds repacked experts, which need widths divisible by 128.
        let width = 128;
        let hidden = 128;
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
        // Every row has width / 32 = hidden / 32 Q8_0 blocks of 34 bytes.
        let bytes: Vec<_> = (0..(gate.rows() + down.rows()) * width / 32)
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
        work.group(&chosen, top);
        work.compute(&config, &weights, &inputs, None)?;
        let mut expected = vec![0.0; batch * width];
        work.merge(width, top, &scales, &[None, None], &mut expected)?;

        let cached = 0;
        let expert_matrix = |tensor: Tensor, (width, rows): (usize, usize)| -> Result<Matrix> {
            let raw_len = tensor.range().len() / top;
            let mut packed = vec![0; repacked_len(Kind::Q8, raw_len, rows)];
            let kind = repack_expert_part(tensor, &bytes, cached, (width, rows), &mut packed)?;
            Ok(Matrix {
                data: device.stream.clone_htod(&packed)?,
                kind,
                width: width as u32,
                rows: rows as u32,
            })
        };
        let mut cache = ExpertCache {
            spare: Vec::new(),
            policy: Policy::new([top], vec![Some(0)], vec![vec![0]], vec![0]),
            slots: vec![Some(Slot {
                device: 0,
                gate_up: expert_matrix(gate, (width, hidden * 2))?,
                down: expert_matrix(down, (hidden, width))?,
                content: Some((0, cached)),
                ready: None,
                uploaded_token: None,
                released: None,
            })],
            kv_loan: None,
            staged: Vec::new(),
            staged_keys: Vec::new(),
            staging_shape: (0, 0),
            prefill_rings: None,
            refill_queue: VecDeque::new(),
            stage_clock: 0,
            decode_tokens: 0,
            uploaders: vec![None],
            peers: Vec::new(),
            tunings: vec![Tuning::reference()],
            route_ns: vec![vec![Tuning::reference().gpu_ns_per_route]],
            mirror: None,
            stats: CacheStats::default(),
        };
        cache.policy.install(Admission {
            slot: 0,
            key: (0, cached),
        })?;
        let input = ExpertInput::Local(device.stream.clone_htod(&inputs)?);
        let mut hits = HitBuffers::new(&device, width, chosen.len(), chosen.len(), 1)?;
        cache.plan_hits(&mut work, None, None, (0, 0, top, false, None))?;
        let mixed = cache.launch_hits(
            &device,
            &mut hits,
            (&input, Some(&inputs)),
            &work,
            &config,
            (top, false, None),
        )?;
        assert!(mixed);
        assert_eq!(cache.stats.hits, batch);
        assert_eq!(cache.stats.routes, batch * top);
        work.compute(&config, &weights, &inputs, None)?;
        let mut actual = vec![0.0; batch * width];
        work.merge(
            width,
            top,
            &scales,
            &[Some(hits.output()?), None],
            &mut actual,
        )?;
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
        let first_peer: Vec<f32> = (0..batch * width)
            .map(|index| (index % 11) as f32 * 0.31 - 1.7)
            .collect();
        let second_peer: Vec<f32> = (0..batch * width)
            .map(|index| (index % 7) as f32 * -0.43 + 0.9)
            .collect();
        let mut with_peers = vec![0.0; batch * width];
        work.merge(
            width,
            top,
            &scales,
            &[
                Some(hits.output()?),
                Some(GpuRows::by_token(&first_peer)),
                Some(GpuRows::by_token(&second_peer)),
            ],
            &mut with_peers,
        )?;
        let mut merged = device.buffer(batch * width)?;
        hits.merge(
            &device,
            &work,
            &scales,
            &[None, None],
            (width, top, 0),
            &mut merged,
        )?;
        let bits = |values: &[f32]| values.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&device.stream.clone_dtoh(&merged)?), bits(&actual));
        device.stream.memcpy_htod(&first_peer, &mut merged)?;
        device
            .stream
            .memcpy_htod(&second_peer, hits.more_subtotals())?;
        hits.merge(
            &device,
            &work,
            &scales,
            &[None, None],
            (width, top, 2),
            &mut merged,
        )?;
        assert_eq!(bits(&device.stream.clone_dtoh(&merged)?), bits(&with_peers));
        Ok(())
    }
}
