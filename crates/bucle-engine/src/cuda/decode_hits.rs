//! A frozen cache view for one decode token, with a mapped host ring for misses.

use std::{
    ptr::NonNull,
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc::{Receiver, Sender},
    },
};

use anyhow::{Context, Result, ensure};
use cudarc::driver::{
    CudaEvent, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, DeviceRepr, LaunchConfig,
    PinnedHostSlice, PushKernelArg, result, sys,
};

use crate::{Model, model::Config};

use super::{
    Vector, compute_experts,
    device::{Device, THREADS, grid, launch},
    expert_cache::{Admission, ExpertCache, Key},
    experts::ExpertWork,
    pool::{PeerAccess, Pool},
    weights::expert_kind,
};

/// Layer rows can have different lengths. The layout is fixed at load and shared
/// by the CPU and all cards; only the slot indices change from token to token.
pub(super) struct SlotTable {
    offsets: Vec<usize>,
    entries: Vec<i32>,
}

impl SlotTable {
    fn new(counts: impl IntoIterator<Item = usize>) -> Result<Self> {
        let mut offsets = vec![0];
        let mut total = 0usize;
        for count in counts {
            total = total.checked_add(count).context("decode slot table size")?;
            offsets.push(total);
        }
        Ok(Self {
            offsets,
            entries: vec![-1; total],
        })
    }

    pub(super) fn rebuild(
        &mut self,
        slots: impl IntoIterator<Item = Result<(Option<Key>, Option<Key>, bool)>>,
    ) -> Result<()> {
        self.entries.fill(-1);
        for (slot, state) in slots.into_iter().enumerate() {
            let (resident, content, ready) = state?;
            if let Some(key) = resident.filter(|_| ready && resident == content) {
                let entry = self.index(key)?;
                *self.entries.get_mut(entry).context("decode table entry")? = i32::try_from(slot)?;
            }
        }
        Ok(())
    }

    fn row(&self, layer: usize) -> Result<std::ops::Range<usize>> {
        let start = *self.offsets.get(layer).context("decode table layer")?;
        let end = *self
            .offsets
            .get(layer + 1)
            .context("decode table layer end")?;
        Ok(start..end)
    }

    fn index(&self, (layer, expert): Key) -> Result<usize> {
        let row = self.row(layer)?;
        ensure!(expert < row.len(), "decode table expert outside layer");
        Ok(row.start + expert)
    }

    pub(super) fn slot(&self, key: Key) -> Result<Option<usize>> {
        Ok(usize::try_from(
            *self
                .entries
                .get(self.index(key)?)
                .context("decode table entry")?,
        )
        .ok())
    }
}

enum PeerRows {
    Host(usize),
    Device(u64),
}

impl PeerRows {
    fn host_offset(cpu: usize, rows: usize, index: usize) -> usize {
        cpu + (index + 1) * rows.div_ceil(2)
    }

    fn address(&self, mapped: u64, cpu: usize, rows: usize) -> u64 {
        match *self {
            Self::Host(index) => {
                mapped + (Self::host_offset(cpu, rows, index) * size_of::<u64>()) as u64
            }
            Self::Device(address) => address,
        }
    }
}

/// One cacheable, portable pinned allocation, split into a bell, input, chosen
/// IDs, CPU rows and output blocks for peers without direct access. Raw pointers
/// let us enqueue DMA without forming exclusive Rust slices over shared memory.
pub(super) struct VisitRing {
    _allocation: PinnedHostSlice<u64>,
    base: NonNull<u64>,
    mapped: u64,
    width: usize,
    top: usize,
    cpu: usize,
    /// Word the GPU writes with the visit's sequence once its routes are on the host.
    signal: usize,
    signal_complete: CudaEvent,
    peers: CudaSlice<u64>,
    routes_ready: Option<CudaEvent>,
    downloaded: Option<CudaEvent>,
}

// SAFETY: The pointer is stable and owned by the pinned allocation. Only the
// primary DMA writes the input/IDs; the download event orders fallback peer
// reads, and the GPU's signal orders CPU reads.
// Only the scoped miss thread writes CPU rows, before its Release bell store;
// peer DMA writes disjoint blocks, each ordered before merge by a peer event.
// The ring is not reused or freed until those streams complete.
unsafe impl Send for VisitRing {}
unsafe impl Sync for VisitRing {}

impl VisitRing {
    fn new(
        device: &Device,
        width: usize,
        top: usize,
        peers: &[Peer],
        devices: usize,
    ) -> Result<Self> {
        let cpu = 1 + width.div_ceil(2) + top.div_ceil(2);
        let rows = width.checked_mul(top).context("decode ring row count")?;
        let host_peers = peers
            .iter()
            .filter(|peer| matches!(peer.rows, PeerRows::Host(_)))
            .count();
        let words = rows
            .div_ceil(2)
            .checked_mul(host_peers + 1)
            .and_then(|words| words.checked_add(cpu + 1))
            .filter(|&words| words <= isize::MAX as usize / size_of::<u64>())
            .context("decode ring size")?;
        let stream = &device.stream;
        // SAFETY: We initialize the whole allocation before its first use. No
        // write-combined flag: the CPU reads inputs and writes an atomic bell.
        let mut allocation = unsafe {
            stream.context().alloc_pinned_with_flags::<u64>(
                words,
                sys::CU_MEMHOSTALLOC_PORTABLE | sys::CU_MEMHOSTALLOC_DEVICEMAP,
            )?
        };
        let base = NonNull::new(allocation.as_mut_ptr()?).context("null decode ring allocation")?;
        let mut mapped = 0;
        // SAFETY: Valid pinned allocation, with its CUDA context current. Only
        // device 0 performs mapped loads; peers use DMA with the host pointer.
        unsafe {
            base.as_ptr().write_bytes(0, words);
            sys::cuMemHostGetDevicePointer_v2(&mut mapped, base.as_ptr().cast(), 0).result()?;
        }
        let mut addresses = vec![0u64; devices];
        for peer in peers {
            *addresses
                .get_mut(peer.hits.ordinal as usize)
                .context("decode peer ordinal")? = peer.rows.address(mapped, cpu, rows);
        }
        Ok(Self {
            _allocation: allocation,
            base,
            mapped,
            width,
            top,
            cpu,
            signal: words - 1,
            signal_complete: stream.context().new_event(None)?,
            peers: stream.clone_htod(&addresses)?,
            routes_ready: (host_peers < peers.len())
                .then(|| stream.context().new_event(None))
                .transpose()?,
            downloaded: (host_peers != 0)
                .then(|| stream.context().new_event(None))
                .transpose()?,
        })
    }

    fn at<T>(&self, word: usize) -> *mut T {
        self.base.as_ptr().wrapping_add(word).cast()
    }

    fn chosen(&self) -> *mut u32 {
        self.at(1 + self.width.div_ceil(2))
    }

    fn bell(&self) -> &AtomicU64 {
        unsafe { AtomicU64::from_ptr(self.base.as_ptr()) }
    }

    fn ring(&self, sequence: u64) {
        // SAFETY: Word zero is aligned, initialized, and shared with no other
        // CPU accesses except atomic operations on the bell. CUDA polls it
        // through an aligned volatile 64-bit load.
        self.bell().fetch_max(sequence, Ordering::Release);
    }

    pub(super) fn download(
        &self,
        device: &Device,
        input: &Vector,
        chosen: &CudaSlice<u32>,
    ) -> Result<()> {
        let stream = &device.stream;
        if let Some(ready) = &self.routes_ready {
            ready.record(stream)?;
        }
        stream.context().bind_to_thread()?;
        // SAFETY: These disjoint ranges belong to the visit's pinned entry,
        // with exactly one input row and `top` choices. Readers wait for the
        // download event (fallback peers) or the sequence signal (CPU).
        unsafe {
            download(device, self.at(1), input, self.width)?;
            download(device, self.chosen(), chosen, self.top)?;
        }
        if let Some(downloaded) = &self.downloaded {
            downloaded.record(stream)?;
        }
        Ok(())
    }

    fn peer_input(
        &self,
        peer: &mut Peer,
        (input, chosen): (&Vector, &CudaSlice<u32>),
    ) -> Result<()> {
        let device = &peer.hits.device;
        // Both paths copy the same input bytes and IDs. Merge reads the same
        // FP32 values in the same rank order regardless of where they reside.
        match peer.rows {
            PeerRows::Device(_) => {
                device.stream.wait(
                    self.routes_ready
                        .as_ref()
                        .context("missing peer route event")?,
                )?;
                // SAFETY: The event orders reads after GPU 0's writes. The
                // destination buffers fit these slices and the caller keeps the
                // sources live until the peer finishes, even on enqueue errors.
                unsafe {
                    copy_peer(&device.stream, input, &mut peer.input)?;
                    copy_peer(&device.stream, chosen, &mut peer.chosen)?;
                }
            }
            PeerRows::Host(_) => {
                device.stream.wait(
                    self.downloaded
                        .as_ref()
                        .context("missing route download event")?,
                )?;
                // SAFETY: The wait precedes reads of the pinned input and
                // IDs, which remain live through peer completion.
                unsafe {
                    upload(device, self.at(1), &mut peer.input, self.width)?;
                    upload(device, self.chosen(), &mut peer.chosen, self.top)?;
                }
            }
        }
        Ok(())
    }

    fn peer_output(&self, peer: &Peer) -> Result<CudaEvent> {
        let hits = &peer.hits;
        if let PeerRows::Host(index) = peer.rows {
            let rows = self.width * self.top;
            let offset = PeerRows::host_offset(self.cpu, rows, index);
            hits.device.stream.context().bind_to_thread()?;
            // SAFETY: Each fallback peer has a disjoint block. The primary
            // waits on the returned event before reading it.
            unsafe { download(&hits.device, self.at(offset), &hits.values, rows)? };
        }
        // With direct access, the same volatile global load reads peer VRAM
        // after this event. The next visit's route event follows this merge,
        // so the peer cannot overwrite its values while the merge reads them.
        Ok(hits.device.stream.record_event(None)?)
    }

    fn signal_word(&self) -> &AtomicU64 {
        unsafe { AtomicU64::from_ptr(self.at(self.signal)) }
    }

    pub(super) fn check_signal(&self, sequence: u64) -> Result<()> {
        let complete = self
            .signal_complete
            .try_is_complete()
            .context("query CUDA decode signal")?;
        ensure!(
            !complete || self.signal_word().load(Ordering::Acquire) >= sequence,
            "CUDA decode signal completed without publishing sequence {sequence}"
        );
        Ok(())
    }

    fn serve(
        &self,
        sequence: u64,
        work: &mut ExpertWork,
        compute: impl FnOnce(&mut ExpertWork, &[f32]) -> Result<()>,
    ) -> Result<bool> {
        // Poll the GPU's signal word instead of an event: a driver call here can
        // queue behind a main-thread call that waits on a spinning merge, which
        // waits on this thread's doorbell (two-card decode deadlocked this way).
        // SAFETY: The word is aligned, initialized and only written by the GPU.
        let signal = self.signal_word();
        if !wait_for_signal(signal, self.bell(), sequence) {
            return Ok(false);
        }
        // SAFETY: The event covers both writes. No thread or stream rewrites
        // these fields while the worker and peers read them.
        let input = unsafe { std::slice::from_raw_parts(self.at(1), self.width) };
        let chosen = unsafe { std::slice::from_raw_parts(self.chosen(), self.top) };
        work.group(chosen, self.top);
        compute(work, input)?;
        if work.groups.iter().any(|group| group.cache_slot.is_none()) {
            // SAFETY: The worker is the sole writer. The device does not read
            // this range until after the worker has released the doorbell.
            let rows =
                unsafe { std::slice::from_raw_parts_mut(self.at(self.cpu), self.top * self.width) };
            work.write_cpu_rows(self.width, rows)?;
        }
        Ok(true)
    }
}

fn wait_for_signal(signal: &AtomicU64, bell: &AtomicU64, sequence: u64) -> bool {
    while bell.load(Ordering::Acquire) != u64::MAX {
        if signal.load(Ordering::Acquire) >= sequence {
            return true;
        }
        std::hint::spin_loop();
    }
    false
}

unsafe fn copy_peer<T: DeviceRepr>(
    dest_stream: &CudaStream,
    source: &CudaSlice<T>,
    dest: &mut CudaSlice<T>,
) -> Result<()> {
    let source_stream = source.stream();
    let bytes = source.num_bytes();
    let (source, _read) = source.device_ptr(source_stream);
    let (dest, _write) = dest.device_ptr_mut(dest_stream);
    // SAFETY: The caller ensures both allocations are live and sized for the
    // copy, peer access is enabled, and the destination stream waited on the
    // producer. Unlike cudarc's cross-context memcpy_dtod, this does not record
    // a fresh source event after the pinned downloads already in that stream.
    unsafe {
        result::memcpy_peer_async(
            dest_stream.context().cu_ctx(),
            dest,
            source_stream.context().cu_ctx(),
            source,
            bytes,
            dest_stream.cu_stream(),
        )?;
    }
    Ok(())
}

// Caller binds the stream's context, bounds `len` by both allocations and
// orders any other accesses using events (or the mapped doorbell).
unsafe fn download<T: DeviceRepr>(
    device: &Device,
    host: *mut T,
    source: &CudaSlice<T>,
    len: usize,
) -> Result<()> {
    let (source, _record) = source.device_ptr(&device.stream);
    unsafe {
        sys::cuMemcpyDtoHAsync_v2(
            host.cast(),
            source,
            len * size_of::<T>(),
            device.stream.cu_stream(),
        )
        .result()?;
    }
    Ok(())
}

unsafe fn upload<T: DeviceRepr>(
    device: &Device,
    host: *const T,
    dest: &mut CudaSlice<T>,
    len: usize,
) -> Result<()> {
    let (dest, _record) = dest.device_ptr_mut(&device.stream);
    unsafe {
        sys::cuMemcpyHtoDAsync_v2(
            dest,
            host.cast(),
            len * size_of::<T>(),
            device.stream.cu_stream(),
        )
        .result()?;
    }
    Ok(())
}

pub(super) enum Message {
    Visit(usize),
    Upload(Vec<(usize, CudaEvent)>),
}

pub(super) struct Ring {
    entries: Vec<VisitRing>,
}

pub(super) struct ReleaseOnError<'a>(Option<&'a Ring>);

impl ReleaseOnError<'_> {
    pub(super) fn disarm(mut self) {
        self.0 = None;
    }
}

impl Drop for ReleaseOnError<'_> {
    fn drop(&mut self) {
        if let Some(ring) = self.0 {
            for entry in &ring.entries {
                entry.ring(u64::MAX);
            }
        }
    }
}

impl Ring {
    pub(super) fn visit(&self, index: usize) -> Result<&VisitRing> {
        self.entries.get(index).context("decode ring visit")
    }

    pub(super) fn release_on_error(&self) -> ReleaseOnError<'_> {
        ReleaseOnError(Some(self))
    }

    pub(super) fn serve(
        &self,
        messages: Receiver<Message>,
        served: Sender<usize>,
        cache: &mut ExpertCache,
        work: &mut ExpertWork,
        (model, table): (&Model, &SlotTable),
        (position, first): (usize, u64),
    ) -> Result<()> {
        // On any error (including unwinding), release every possible spinner
        // before the main thread joins or drains the streams.
        let release = self.release_on_error();
        let mut admissions = Vec::new();
        let released = self.serve_visits(
            (&messages, &served),
            cache,
            work,
            (model, table),
            (position, first),
            &mut admissions,
        );
        match released {
            Ok(Some(released)) => {
                cache.upload_decode(model, &admissions, released)?;
                release.disarm();
                Ok(())
            }
            result => {
                cache.abandon_decode(&admissions);
                result.map(|_| ())
            }
        }
    }

    fn serve_visits(
        &self,
        (messages, served): (&Receiver<Message>, &Sender<usize>),
        cache: &mut ExpertCache,
        work: &mut ExpertWork,
        (model, table): (&Model, &SlotTable),
        (position, first): (usize, u64),
        admissions: &mut Vec<Admission>,
    ) -> Result<Option<Vec<(usize, CudaEvent)>>> {
        let mut reserved = cache.decode_reservations();
        for (index, visit) in model.schedule.visits().iter().enumerate() {
            let Message::Visit(sent) = messages.recv().context("decode visit channel")? else {
                anyhow::bail!("decode uploads arrived before last visit");
            };
            ensure!(sent == index, "decode ring visits arrived out of order");
            let entry = self.visit(index)?;
            let layer = model
                .layers
                .get(visit.layer)
                .context("decode physical layer")?;
            let ready = entry.serve(first + index as u64, work, |work, input| {
                cache.plan_decode(
                    (visit.layer, position, entry.top),
                    work,
                    table,
                    &mut reserved,
                    admissions,
                )?;
                if work.groups.iter().any(|group| group.cache_slot.is_none()) {
                    compute_experts(model, layer, work, None, Vec::new(), input, None)?;
                }
                Ok(())
            })?;
            if !ready {
                return Ok(None);
            }
            entry.ring(first + index as u64);
            if served.send(index).is_err() {
                break;
            }
        }
        let Message::Upload(released) = messages.recv().context("decode upload channel")? else {
            anyhow::bail!("unexpected decode visit after last visit");
        };
        Ok(Some(released))
    }
}

struct DecodeLayer {
    hidden: u32,
    kinds: Option<(u32, u32)>,
}

struct DecodeDevice {
    device: Device,
    ordinal: u32,
    has_slots: bool,
    table: CudaSlice<i32>,
    slot_words: CudaSlice<u64>,
    slot_device: CudaSlice<u32>,
    tasks: CudaSlice<u64>,
    sources: CudaSlice<u32>,
    gates: Vector,
    active: Vector,
    values: Vector,
}

impl DecodeDevice {
    fn slot_columns(ordinal: u32, slots: &[(u32, [u64; 2])]) -> (Vec<u64>, Vec<u32>) {
        let words = slots
            .iter()
            .flat_map(|&(target, words)| if target == ordinal { words } else { [0, 0] })
            .collect();
        let ordinals = slots.iter().map(|&(target, _)| target).collect();
        (words, ordinals)
    }

    fn new(
        device: &Device,
        ordinal: usize,
        slots: &[(u32, [u64; 2])],
        table_size: usize,
        (width, top, hidden): (usize, usize, usize),
    ) -> Result<Self> {
        let ordinal = u32::try_from(ordinal)?;
        ensure!(
            ordinal != u32::MAX,
            "decode device ordinal reserved for CPU"
        );
        let (words, ordinals) = Self::slot_columns(ordinal, slots);
        Ok(Self {
            device: device.clone(),
            ordinal,
            has_slots: ordinals.contains(&ordinal),
            table: device.buffer(table_size)?,
            slot_words: device.stream.clone_htod(&words)?,
            slot_device: device.stream.clone_htod(&ordinals)?,
            tasks: device.buffer(4 * top)?,
            sources: device.buffer(top)?,
            // SiTU reads even the masked ranks. They stay initialized but their
            // projections are skipped and merge never reads their values.
            gates: device.stream.alloc_zeros::<f32>(2 * hidden * top)?,
            active: device.buffer(hidden * top)?,
            values: device.stream.alloc_zeros::<f32>(width * top)?,
        })
    }

    fn refresh_slots(&mut self, slots: &[(u32, [u64; 2])]) -> Result<()> {
        let (words, ordinals) = Self::slot_columns(self.ordinal, slots);
        // Freed slots leave holes, so the existing GPU columns and ring can be
        // reused. A hole has no pointer or owning device.
        self.device
            .stream
            .memcpy_htod(&words, &mut self.slot_words)?;
        self.device
            .stream
            .memcpy_htod(&ordinals, &mut self.slot_device)?;
        self.has_slots = ordinals.contains(&self.ordinal);
        Ok(())
    }

    fn launch(
        &mut self,
        (input, chosen): (&Vector, &CudaSlice<u32>),
        (row, top): (std::ops::Range<usize>, u32),
        layer: &DecodeLayer,
        config: &Config,
    ) -> Result<()> {
        let device = &self.device;
        let table = self
            .table
            .try_slice(row)
            .context("device decode slot row")?;
        let plan = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (top, 1, 1),
            shared_mem_bytes: 0,
        };
        launch!(
            device,
            decode_plan,
            plan,
            chosen,
            &table,
            &self.slot_words,
            &self.slot_device,
            &mut self.tasks,
            &mut self.sources,
            &top,
            &self.ordinal
        );
        if let Some((gate, down)) = layer.kinds.filter(|_| self.has_slots) {
            let width = config.width as u32;
            let hidden = layer.hidden;
            let split = 2 * top as usize;
            let gate_tasks = self.tasks.try_slice(..split).context("decode gate tasks")?;
            let down_tasks = self
                .tasks
                .try_slice(split..2 * split)
                .context("decode down tasks")?;
            device.experts(
                gate,
                &gate_tasks,
                &input.as_view(),
                &mut self.gates,
                (width, 2 * hidden),
                (1, top),
                (false, true),
            )?;
            launch!(
                device,
                expert_situ,
                grid(hidden.div_ceil(THREADS), top, 0),
                &self.gates,
                &mut self.active,
                &hidden,
                &config.beta,
                &config.linear_beta
            );
            device.experts(
                down,
                &down_tasks,
                &self.active.as_view(),
                &mut self.values,
                (hidden, width),
                (1, top),
                (false, false),
            )?;
        }
        Ok(())
    }
}

struct Peer {
    hits: DecodeDevice,
    input: Vector,
    chosen: CudaSlice<u32>,
    rows: PeerRows,
}

pub(super) struct DecodeGpu {
    primary: DecodeDevice,
    peers: Vec<Peer>,
    layers: Vec<DecodeLayer>,
}

impl DecodeGpu {
    fn devices(&self) -> impl Iterator<Item = &DecodeDevice> {
        std::iter::once(&self.primary).chain(self.peers.iter().map(|peer| &peer.hits))
    }

    /// Orders `ordinal`'s hit kernels after a slot upload that is still in flight.
    pub(super) fn wait_upload(&self, ordinal: usize, uploaded: &CudaEvent) -> Result<()> {
        self.devices()
            .find(|gpu| gpu.ordinal as usize == ordinal)
            .context("decode upload device")?
            .device
            .stream
            .wait(uploaded)?;
        Ok(())
    }

    pub(super) fn upload_table(&mut self, table: &SlotTable) -> Result<()> {
        for gpu in
            std::iter::once(&mut self.primary).chain(self.peers.iter_mut().map(|p| &mut p.hits))
        {
            // Pageable: CUDA stages these host bytes before returning, so the
            // host can reuse the Vec; stream order makes the snapshot visible.
            gpu.device
                .stream
                .memcpy_htod(&table.entries, &mut gpu.table)?;
        }
        Ok(())
    }

    pub(super) fn launch(
        &mut self,
        entry: &VisitRing,
        (input, chosen, scales): (&Vector, &CudaSlice<u32>, &Vector),
        (table, layer, sequence): (&SlotTable, usize, u64),
        output: &mut Vector,
        config: &Config,
    ) -> Result<()> {
        let layer_shape = self.layers.get(layer).context("decode layer shape")?;
        let row = table.row(layer)?;
        let top = entry.top as u32;
        let device = &self.primary.device;
        let signal = entry.mapped + (entry.signal * size_of::<u64>()) as u64;
        launch!(
            device,
            decode_signal,
            LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (1, 1, 1),
                shared_mem_bytes: 0,
            },
            &signal,
            &sequence
        );
        entry.signal_complete.record(&device.stream)?;
        self.primary
            .launch((input, chosen), (row.clone(), top), layer_shape, config)?;
        let device = &self.primary.device;
        for peer in &mut self.peers {
            entry.peer_input(peer, (input, chosen))?;
            peer.hits.launch(
                (&peer.input, &peer.chosen),
                (row.clone(), top),
                layer_shape,
                config,
            )?;
            let ready = entry.peer_output(peer)?;
            device.stream.wait(&ready)?;
        }
        let width = entry.width as u32;
        let cpu = entry.mapped + (entry.cpu * size_of::<u64>()) as u64;
        launch!(
            device,
            decode_merge,
            grid(width.div_ceil(THREADS), 1, 0),
            &self.primary.sources,
            scales,
            &self.primary.values,
            &entry.peers,
            &cpu,
            &entry.mapped,
            output,
            &width,
            &top,
            &sequence
        );
        Ok(())
    }

    pub(super) fn release_events(&self) -> Result<Vec<(usize, CudaEvent)>> {
        self.devices()
            .filter(|gpu| gpu.has_slots)
            .map(|gpu| Ok((gpu.ordinal as usize, gpu.device.stream.record_event(None)?)))
            .collect()
    }

    fn drain(&self) {
        for gpu in self.devices() {
            if let Err(error) = gpu.device.stream.synchronize() {
                eprintln!(
                    "warning: could not drain CUDA decode device {}: {error}",
                    gpu.ordinal
                );
            }
        }
    }
}

pub(super) struct DecodeHits {
    // Dropping drains both primary and peer work before these buffers are freed.
    pub(super) gpu: DecodeGpu,
    pub(super) ring: Ring,
    pub(super) table: SlotTable,
    last: u64,
    poisoned: bool,
}

impl DecodeHits {
    pub(super) fn new(
        pool: &Pool,
        model: &Model,
        classes: &[Option<usize>],
        slots: &[(u32, [u64; 2])],
    ) -> Result<Self> {
        ensure!(
            i32::try_from(slots.len()).is_ok(),
            "too many decode cache slots"
        );
        let table = SlotTable::new(model.layers.iter().map(|layer| layer.router.rows()))?;
        let width = model.config.width;
        let top = model
            .layers
            .iter()
            .map(|layer| layer.experts_used)
            .max()
            .context("missing decode layers")?;
        let hidden = model
            .layers
            .iter()
            .map(|layer| layer.expert_width)
            .max()
            .context("missing decode layers")?;
        ensure!(
            (1..=1024).contains(&top),
            "decode plan needs 1 to 1024 route ranks"
        );
        u32::try_from(width).context("decode width outside u32")?;
        let gate_rows = hidden.checked_mul(2).context("decode gate row count")?;
        u32::try_from(gate_rows).context("decode gate rows outside u32")?;
        ensure!(
            width != 0
                && hidden != 0
                && width.max(gate_rows) <= isize::MAX as usize / size_of::<f32>() / top,
            "invalid decode scratch dimensions"
        );
        let shape = (width, top, hidden);
        let device = pool.primary();
        let primary = DecodeDevice::new(device, 0, slots, table.entries.len(), shape)?;
        let mut peers = Vec::new();
        let mut host_index = 0;
        let peer_devices = pool.decode_peers();
        let device_count = 1 + peer_devices.len();
        for (ordinal, peer, access) in peer_devices {
            if slots.iter().any(|&(target, _)| target as usize == ordinal) {
                let hits = DecodeDevice::new(peer, ordinal, slots, table.entries.len(), shape)?;
                let rows = match access {
                    PeerAccess::Direct => {
                        let (address, _read) = hits.values.device_ptr(&peer.stream);
                        PeerRows::Device(address)
                    }
                    PeerAccess::Host => {
                        let rows = PeerRows::Host(host_index);
                        host_index += 1;
                        rows
                    }
                };
                peers.push(Peer {
                    hits,
                    input: peer.buffer(width)?,
                    chosen: peer.buffer(top)?,
                    rows,
                });
            }
        }
        let kind = |kind| expert_kind(kind).context("unsupported decode cache format");
        let layers = model
            .layers
            .iter()
            .zip(classes)
            .map(|(layer, class)| {
                Ok(DecodeLayer {
                    hidden: u32::try_from(layer.expert_width)?,
                    kinds: class
                        .map(|_| {
                            Ok::<_, anyhow::Error>((
                                kind(layer.gate_up.shape().0)?,
                                kind(layer.down.shape().0)?,
                            ))
                        })
                        .transpose()?,
                })
            })
            .collect::<Result<_>>()?;
        let entries = model
            .schedule
            .visits()
            .iter()
            .map(|visit| {
                let top = model
                    .layers
                    .get(visit.layer)
                    .context("decode ring layer")?
                    .experts_used;
                VisitRing::new(device, width, top, &peers, device_count)
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            gpu: DecodeGpu {
                primary,
                peers,
                layers,
            },
            ring: Ring { entries },
            table,
            last: 0,
            poisoned: false,
        })
    }

    pub(super) fn ensure_usable(&self) -> Result<()> {
        ensure!(
            !self.poisoned,
            "CUDA state unusable after decode pipeline error"
        );
        Ok(())
    }

    pub(super) fn refresh_slots(&mut self, slots: &[(u32, [u64; 2])]) -> Result<()> {
        self.gpu.primary.refresh_slots(slots)?;
        for peer in &mut self.gpu.peers {
            peer.hits.refresh_slots(slots)?;
        }
        Ok(())
    }

    pub(super) fn next_sequence(&mut self) -> Result<u64> {
        // Reserve MAX for abort. Do not rewind the sequence on reset, rewind
        // or a fallback token; a ring entry always sees increasing values.
        let last = self
            .last
            .checked_add(self.ring.entries.len() as u64)
            .filter(|&last| last < u64::MAX)
            .context("decode doorbell sequence exhausted")?;
        let first = self.last + 1;
        self.last = last;
        Ok(first)
    }

    pub(super) fn poison(&mut self) {
        self.poisoned = true;
        self.gpu.drain();
    }
}

impl Drop for DecodeHits {
    fn drop(&mut self) {
        self.gpu.drain();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visit_signal_wait_exits_on_abort_without_signal() {
        let signal = AtomicU64::new(0);
        let bell = AtomicU64::new(0);
        std::thread::scope(|scope| {
            let (started, ready) = std::sync::mpsc::channel();
            let (send, received) = std::sync::mpsc::channel();
            let (signal, bell) = (&signal, &bell);
            let worker = scope.spawn(move || {
                started.send(()).unwrap();
                send.send(wait_for_signal(signal, bell, 1)).unwrap();
            });
            ready.recv().unwrap();
            bell.store(u64::MAX, Ordering::Release);
            let outcome = received.recv_timeout(std::time::Duration::from_secs(1));
            if outcome.is_err() {
                signal.store(1, Ordering::Release);
            }
            worker.join().unwrap();
            assert!(!outcome.expect("visit wait did not exit after abort"));
            assert_eq!(signal.load(Ordering::Acquire), 0);
        });
    }

    #[test]
    fn peer_rows_choose_pinned_block_or_device_address() {
        assert_eq!(PeerRows::Host(0).address(0x1000, 5, 9), 0x1050);
        assert_eq!(PeerRows::Host(1).address(0x1000, 5, 9), 0x1078);
        assert_eq!(PeerRows::Device(0x2000).address(0x1000, 5, 9), 0x2000);
    }

    #[test]
    fn slot_table_requires_current_ready_content() -> Result<()> {
        let mut table = SlotTable::new([3, 2])?;
        table.rebuild([
            Ok((Some((0, 0)), Some((0, 0)), true)),
            Ok((Some((0, 1)), Some((0, 2)), true)), // stale content
            Ok((Some((1, 0)), Some((1, 0)), false)), // upload pending
            Ok((None, Some((1, 1)), true)),         // evicted key
        ])?;
        assert_eq!(table.entries, [0, -1, -1, -1, -1]);
        table.rebuild([
            Ok((Some((1, 1)), Some((0, 0)), true)), // old hit invalidated
            Ok((Some((0, 1)), Some((0, 1)), true)),
            Ok((Some((1, 0)), Some((1, 0)), true)),
        ])?;
        assert_eq!(table.entries, [-1, 1, -1, 2, -1]);
        assert_eq!(table.slot((1, 0))?, Some(2));
        assert!(table.slot((1, 2)).is_err());
        Ok(())
    }
}
