use std::{ops::Range, ptr::NonNull};

use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaEvent, DevicePtr, DevicePtrMut, PinnedHostSlice, sys};

use super::{
    Chunk, ContextCapacity, Device, KvFormat, KvLocation, KvPages, Layer, Model, Vector,
    host_attention, pool::Pool,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Location {
    owner: KvLocation,
    local: u32,
}

#[derive(Debug, PartialEq, Eq)]
struct Span {
    location: Location,
    rows: Range<u32>,
}

pub(super) struct Placement {
    locations: Vec<Location>,
    by_device: Vec<Vec<u32>>,
    host: Vec<u32>,
}

impl Placement {
    pub(super) fn new(ordinals: &[KvLocation], pages: usize, devices: usize) -> Result<Self> {
        ensure!(
            ordinals.len() == pages,
            "CUDA K/V page plan needs {pages} pages, got {}",
            ordinals.len()
        );
        ensure!(
            ordinals.first() == Some(&KvLocation::Gpu(0)),
            "CUDA K/V page 0 must be on GPU 0"
        );
        let mut by_device = vec![Vec::new(); devices];
        let mut host = Vec::new();
        let mut locations = Vec::with_capacity(pages);
        for (page, &owner) in ordinals.iter().enumerate() {
            let assigned = match owner {
                KvLocation::Host => &mut host,
                KvLocation::Gpu(ordinal) => by_device.get_mut(ordinal).with_context(|| {
                    format!(
                        "CUDA K/V page {page} names GPU {ordinal}, outside the {devices}-device pool"
                    )
                })?,
            };
            locations.push(Location {
                owner,
                local: assigned.len() as u32,
            });
            assigned.push(page as u32);
        }
        Ok(Self {
            locations,
            by_device,
            host,
        })
    }

    pub(super) fn distributed(&self) -> bool {
        !self.host.is_empty() || self.by_device.iter().skip(1).any(|pages| !pages.is_empty())
    }

    pub(super) fn indices(&self, ordinal: usize) -> &[u32] {
        self.by_device.get(ordinal).map_or(&[], Vec::as_slice)
    }

    pub(super) fn host_indices(&self) -> &[u32] {
        &self.host
    }

    fn spans(&self, position: u32, batch: u32, page_rows: u32) -> Result<Vec<Span>> {
        let mut rows = 0;
        let mut spans = Vec::new();
        while rows < batch {
            let row = position + rows;
            let page = row / page_rows;
            let end = batch.min(rows + (page_rows - row % page_rows));
            let location = *self
                .locations
                .get(page as usize)
                .context("CUDA K/V append outside page plan")?;
            spans.push(Span {
                location,
                rows: rows..end,
            });
            rows = end;
        }
        Ok(spans)
    }
}

struct PeerDevice {
    ordinal: usize,
    device: Device,
    relative: Vec<Option<Vector>>,
}

/// Owns dedicated attention streams and drains their transfers before the slots'
/// pinned buffers are freed, including if an enqueue failed midway through a visit.
pub(super) struct PeerAttention {
    primary: Device,
    peers: Vec<PeerDevice>,
    host: Option<host_attention::Staging>,
    pub(super) failed: bool,
}

impl PeerAttention {
    pub(super) fn new(pool: &Pool, placement: &Placement, model: &Model) -> Result<Self> {
        let peers = pool
            .peers()
            .filter(|(ordinal, _)| !placement.indices(*ordinal).is_empty())
            .map(|(ordinal, device)| {
                let device = device.on_new_stream()?;
                let relative = model
                    .layers
                    .iter()
                    .map(|layer| {
                        (!layer.sliding)
                            .then(|| device.stream.clone_htod(&layer.relative_bias))
                            .transpose()
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(PeerDevice {
                    ordinal,
                    device,
                    relative,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            primary: pool.primary().clone(),
            peers,
            host: None,
            failed: false,
        })
    }

    pub(super) fn slots(
        &self,
        placement: &Placement,
        layer: &Layer,
        format: KvFormat,
        context: ContextCapacity,
    ) -> Result<Vec<PeerSlot>> {
        if layer.sliding {
            return Ok(Vec::new());
        }
        self.peers
            .iter()
            .map(|peer| {
                let indices = placement.indices(peer.ordinal);
                let staging = Staging::new(&self.primary, layer, 1, indices.len())?;
                let pages = KvPages::planned(
                    &peer.device,
                    format,
                    layer.kv_width(),
                    context,
                    Some(indices),
                )?;
                Ok(PeerSlot { pages, staging })
            })
            .collect()
    }

    /// Each peer slot's pages, with the device that owns them.
    pub(super) fn slot_pages<'a>(
        &'a self,
        slots: &'a [PeerSlot],
    ) -> impl Iterator<Item = (&'a KvPages, &'a Device)> {
        self.peers
            .iter()
            .zip(slots)
            .map(|(peer, slot)| (&slot.pages, &peer.device))
    }

    pub(super) fn slot_pages_mut<'a>(
        &'a self,
        slots: &'a mut [PeerSlot],
    ) -> impl Iterator<Item = (&'a mut KvPages, &'a Device)> {
        self.peers
            .iter()
            .zip(slots)
            .map(|(peer, slot)| (&mut slot.pages, &peer.device))
    }

    /// Waits for every K/V write and read on the peer attention streams.
    pub(super) fn synchronize(&self) -> Result<()> {
        for peer in &self.peers {
            peer.device.stream.synchronize()?;
        }
        Ok(())
    }

    pub(super) fn grow(&self, slots: &mut [PeerSlot], pages: usize) -> Result<()> {
        for (peer, slot) in self.peers.iter().zip(slots) {
            slot.pages.add_pages(&peer.device, pages)?;
        }
        Ok(())
    }

    pub(super) fn prepare(
        &mut self,
        slots: &mut [PeerSlot],
        host: Option<&KvPages>,
        layer: &Layer,
        batch: usize,
        end: usize,
        drained: &mut bool,
    ) -> Result<()> {
        if let Some(host) = host {
            let active = host.active(end as u32);
            if active != 0 {
                host_attention::Staging::reserve(
                    &mut self.host,
                    &self.primary,
                    layer,
                    batch,
                    active as usize,
                    drained,
                )?;
            }
        }
        for slot in slots {
            let active = slot.pages.active(end as u32);
            if active != 0 && !slot.staging.fits(layer, batch, active as usize)? {
                // Single-token decode always fits its startup reservation. Resize
                // only for batches, before enqueuing any visits. All prior peer
                // transfers are already dependencies of this primary stream.
                if !*drained {
                    self.primary.stream.synchronize()?;
                    *drained = true;
                }
                let (input, partials) = Staging::lengths(layer, batch, active as usize)?;
                slot.staging = Staging::allocate(
                    &self.primary,
                    input.max(slot.staging.input.len()),
                    partials.max(slot.staging.partials.len()),
                )?;
            }
        }
        Ok(())
    }

    pub(super) fn attend(
        &self,
        placement: &Placement,
        physical: usize,
        (primary, slots, host): (&KvPages, &[PeerSlot], Option<&KvPages>),
        [q, k, v, relative, sinks, table]: [&Vector; 6],
        (shape, host_relative): ([u32; 6], &[f32]),
        chunk: Chunk,
    ) -> Result<Vector> {
        let device = &self.primary;
        let Chunk {
            position, batch, ..
        } = chunk;
        let end = position + batch;
        let globals = end.div_ceil(primary.page_rows);
        let page_len = super::partial_page_len(shape, batch);
        let mut partials = device.buffer::<f32>(page_len * globals as usize)?;
        let spans = placement.spans(position, batch, primary.page_rows)?;
        let inputs = [q, k, v, relative, sinks];
        let mut active = Vec::new();
        for (peer, slot) in self.peers.iter().zip(slots) {
            let indices = slot.pages.active_indices(end);
            if !indices.is_empty() {
                let rows = spans
                    .iter()
                    .filter(|span| span.location.owner == KvLocation::Gpu(peer.ordinal));
                slot.staging
                    .download_inputs(device, inputs, rows, primary.width)?;
                active.push((peer, slot, indices));
            }
        }
        let ready = (!active.is_empty())
            .then(|| device.stream.record_event(None))
            .transpose()?;
        let host = host.filter(|host| host.active(end) != 0);
        let host_work = if let Some(host) = host {
            let staging = self.host.as_ref().context("missing host K/V staging")?;
            for span in spans
                .iter()
                .filter(|span| span.location.owner == KvLocation::Host)
            {
                device.append_span(k, v, host, chunk, span.rows.clone(), span.location.local)?;
            }
            // The existing append kernels write to mapped pinned pages, so all
            // formats (including rotated Q4) use the exact GPU quantizer.
            let ready = staging.download(device, [q, relative, sinks])?;
            Some((host, staging, ready))
        } else {
            None
        };
        for span in spans
            .iter()
            .filter(|span| span.location.owner == KvLocation::Gpu(0))
        {
            device.append_span(k, v, primary, chunk, span.rows.clone(), span.location.local)?;
        }
        device.attend_partials(
            [q, relative, sinks, table],
            primary,
            shape,
            (position, batch, false),
            &mut partials,
        )?;
        let mut completed = Vec::with_capacity(active.len());
        if let Some(ready) = ready {
            for (peer, slot, indices) in active {
                let rows = spans
                    .iter()
                    .filter(|span| span.location.owner == KvLocation::Gpu(peer.ordinal));
                let stream = &peer.device.stream;
                stream.wait(&ready)?;
                let [q, k, v, relative, sinks] = slot.staging.upload_inputs(
                    &peer.device,
                    inputs,
                    rows.clone(),
                    primary.width,
                )?;
                for span in rows {
                    peer.device.append_span(
                        &k,
                        &v,
                        &slot.pages,
                        chunk,
                        span.rows.clone(),
                        span.location.local,
                    )?;
                }
                let table = peer
                    .relative
                    .get(physical)
                    .and_then(Option::as_ref)
                    .context("missing peer relative-position table")?;
                let mut local = peer.device.buffer::<f32>(partials.len())?;
                peer.device.attend_partials(
                    [&q, &relative, &sinks, table],
                    &slot.pages,
                    shape,
                    (position, batch, false),
                    &mut local,
                )?;
                let done =
                    slot.staging
                        .download_partials(&peer.device, indices, page_len, &local)?;
                completed.push((&slot.staging, indices, done));
            }
        }
        if let Some((host, staging, ready)) = host_work {
            // Wait only for the primary's input DMA and mapped appends, not
            // for attention. There is no kernel waiting on this host work:
            // enqueue its upload and merge only after the workers return.
            ready.synchronize()?;
            // SAFETY: The event made the staging and mapped pages CPU-owned.
            unsafe {
                staging.compute(
                    host,
                    [q.len(), relative.len(), sinks.len()],
                    host_relative,
                    shape,
                    chunk,
                )?
            };
            staging.upload(device, host.active_indices(end), page_len, &mut partials)?;
        }
        for (staging, indices, done) in completed {
            device.stream.wait(&done)?;
            staging.upload_partials(device, indices, page_len, &mut partials)?;
        }
        device.merge_partials(q, shape, batch, globals, &partials)
    }
}

impl Drop for PeerAttention {
    fn drop(&mut self) {
        if self.peers.is_empty() && self.host.is_none() {
            return;
        }
        for (ordinal, device) in self
            .peers
            .iter()
            .map(|peer| (peer.ordinal, &peer.device))
            .chain(std::iter::once((0, &self.primary)))
        {
            if let Err(error) = device.stream.synchronize() {
                eprintln!("warning: could not drain CUDA K/V transfers on GPU {ordinal}: {error}");
            }
        }
    }
}

pub(super) struct PeerSlot {
    pages: KvPages,
    staging: Staging,
}

pub(super) struct HostBuffer {
    _memory: PinnedHostSlice<f32>,
    base: NonNull<f32>,
}

// SAFETY: The owned allocation is pinned and portable. No Rust references to
// its contents escape; DMA accesses are ordered by the streams' explicit events.
unsafe impl Send for HostBuffer {}

impl HostBuffer {
    pub(super) fn new(device: &Device, len: usize) -> Result<Self> {
        let mut memory = device.pinned(len)?;
        let base = NonNull::new(memory.as_mut_ptr()?).context("null CUDA staging buffer")?;
        Ok(Self {
            _memory: memory,
            base,
        })
    }

    pub(super) fn len(&self) -> usize {
        self._memory.len()
    }

    pub(super) fn ptr(&self, offset: usize, len: usize) -> Result<*mut f32> {
        ensure!(
            offset <= self.len() && len <= self.len() - offset,
            "CUDA K/V staging range exceeds buffer"
        );
        Ok(self.base.as_ptr().wrapping_add(offset))
    }

    // The caller orders reuse of the host range after all reads on other streams.
    pub(super) unsafe fn download(
        &self,
        device: &Device,
        offset: usize,
        len: usize,
        src: &impl DevicePtr<f32>,
    ) -> Result<()> {
        let host = self.ptr(offset, len)?;
        let (src, _record) = src.device_ptr(&device.stream);
        unsafe {
            sys::cuMemcpyDtoHAsync_v2(
                host.cast(),
                src,
                len * size_of::<f32>(),
                device.stream.cu_stream(),
            )
            .result()?
        };
        Ok(())
    }

    // The caller waits on the event covering the write to the pinned range.
    pub(super) unsafe fn upload(
        &self,
        device: &Device,
        offset: usize,
        len: usize,
        dst: &mut impl DevicePtrMut<f32>,
    ) -> Result<()> {
        let host = self.ptr(offset, len)?;
        let (dst, _record) = dst.device_ptr_mut(&device.stream);
        unsafe {
            sys::cuMemcpyHtoDAsync_v2(
                dst,
                host.cast(),
                len * size_of::<f32>(),
                device.stream.cu_stream(),
            )
            .result()?
        };
        Ok(())
    }
}

/// One transfer pair per full-attention visit and peer. GPU 0 writes inputs,
/// then the peer waits, reads them, computes and writes the output. GPU 0 waits
/// before reading output. The next reuse (even with DECODE_LEAD or two queued
/// prefill chunks) starts on GPU 0 after that read, so neither DMA can still be
/// touching the entry. The CPU never reads the bytes or waits in this chain.
struct Staging {
    input: HostBuffer,
    partials: HostBuffer,
}

impl Staging {
    fn lengths(layer: &Layer, batch: usize, pages: usize) -> Result<(usize, usize)> {
        let input = (layer.q.rows() + 2 * layer.kv_width() + layer.relative.rows() + layer.heads)
            .checked_mul(batch)
            .context("CUDA K/V inputs size overflow")?;
        let partials = (layer.heads * (layer.head_width + 2))
            .checked_mul(batch)
            .and_then(|len| len.checked_mul(pages))
            .context("CUDA K/V partials size overflow")?;
        Ok((input, partials))
    }

    fn new(primary: &Device, layer: &Layer, batch: usize, pages: usize) -> Result<Self> {
        let (input, partials) = Self::lengths(layer, batch, pages)?;
        Self::allocate(primary, input, partials)
    }

    fn allocate(primary: &Device, input: usize, partials: usize) -> Result<Self> {
        Ok(Self {
            input: HostBuffer::new(primary, input)?,
            partials: HostBuffer::new(primary, partials)?,
        })
    }

    fn fits(&self, layer: &Layer, batch: usize, pages: usize) -> Result<bool> {
        let (input, partials) = Self::lengths(layer, batch, pages)?;
        Ok(self.input.len() >= input && self.partials.len() >= partials)
    }

    fn download_inputs<'a>(
        &self,
        device: &Device,
        inputs: [&Vector; 5],
        rows: impl Iterator<Item = &'a Span> + Clone,
        width: usize,
    ) -> Result<()> {
        device.stream.context().bind_to_thread()?;
        let mut offset = 0;
        for (index, vector) in inputs.into_iter().enumerate() {
            if index == 1 || index == 2 {
                for span in rows.clone() {
                    let range = span.elements(width);
                    let count = range.len();
                    let host = offset + range.start;
                    let src = vector.try_slice(range).context("CUDA K/V source rows")?;
                    // SAFETY: The prior peer read precedes the prior primary merge.
                    unsafe { self.input.download(device, host, count, &src)? };
                }
            } else {
                // SAFETY: As above, and the full vector fits this staging region.
                unsafe { self.input.download(device, offset, vector.len(), vector)? };
            }
            offset += vector.len();
        }
        Ok(())
    }

    fn upload_inputs<'a>(
        &self,
        device: &Device,
        inputs: [&Vector; 5],
        rows: impl Iterator<Item = &'a Span> + Clone,
        width: usize,
    ) -> Result<[Vector; 5]> {
        let mut offset = 0;
        let [q, k, v, relative, sinks] = inputs;
        let mut copy = |source: &Vector, kv| -> Result<Vector> {
            let mut dest = device.buffer(source.len())?;
            if kv {
                for span in rows.clone() {
                    let range = span.elements(width);
                    let count = range.len();
                    let host = offset + range.start;
                    let mut dst = dest
                        .try_slice_mut(range)
                        .context("CUDA peer K/V destination rows")?;
                    // SAFETY: The peer stream waited for the primary download.
                    unsafe { self.input.upload(device, host, count, &mut dst)? };
                }
            } else {
                // SAFETY: The same wait covers the full input vectors.
                unsafe { self.input.upload(device, offset, source.len(), &mut dest)? };
            }
            offset += source.len();
            Ok(dest)
        };
        Ok([
            copy(q, false)?,
            copy(k, true)?,
            copy(v, true)?,
            copy(relative, false)?,
            copy(sinks, false)?,
        ])
    }

    fn download_partials(
        &self,
        device: &Device,
        indices: &[u32],
        page_len: usize,
        partials: &Vector,
    ) -> Result<CudaEvent> {
        device.stream.context().bind_to_thread()?;
        for (offset, range) in transfers(indices, page_len) {
            let len = range.len();
            let src = partials
                .try_slice(range)
                .context("CUDA peer partial source")?;
            // SAFETY: Primary input for this visit follows its previous output
            // read. Our wait on that input therefore also orders output reuse.
            unsafe { self.partials.download(device, offset, len, &src)? };
        }
        Ok(device.stream.record_event(None)?)
    }

    fn upload_partials(
        &self,
        device: &Device,
        indices: &[u32],
        page_len: usize,
        partials: &mut Vector,
    ) -> Result<()> {
        for (offset, range) in transfers(indices, page_len) {
            let len = range.len();
            let mut dst = partials
                .try_slice_mut(range)
                .context("CUDA peer partial destination")?;
            // SAFETY: The primary waited for this peer's output event.
            unsafe { self.partials.upload(device, offset, len, &mut dst)? };
        }
        Ok(())
    }
}

impl Span {
    fn elements(&self, width: usize) -> Range<usize> {
        self.rows.start as usize * width..self.rows.end as usize * width
    }
}

/// Pack contiguous runs into staging, but use global offsets on both GPUs.
pub(super) fn transfers(
    indices: &[u32],
    page_len: usize,
) -> impl Iterator<Item = (usize, Range<usize>)> {
    indices
        .chunk_by(|left, right| left + 1 == *right)
        .scan(0, move |offset, run| {
            let start = *run.first()? as usize * page_len;
            let len = run.len() * page_len;
            let here = *offset;
            *offset += len;
            Some((here, start..start + len))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_plan_validation() -> Result<()> {
        let validate = |ordinals: &[usize]| {
            let owners: Vec<_> = ordinals.iter().copied().map(KvLocation::Gpu).collect();
            Placement::new(&owners, 3, 2)
        };
        assert!(validate(&[0, 1]).is_err());
        assert!(validate(&[1, 0, 1]).is_err());
        assert!(validate(&[0, 1, 2]).is_err());
        assert!(validate(&[0, 1, 0, 1]).is_err());
        let plan = validate(&[0, 1, 0])?;
        assert_eq!(plan.indices(0), [0, 2]);
        assert_eq!(plan.indices(1), [1]);
        assert!(!validate(&[0, 0, 0])?.distributed());
        Ok(())
    }

    #[test]
    fn append_spans_follow_global_page_boundaries_and_local_indices() -> Result<()> {
        use KvLocation::{Gpu, Host};
        let plan = Placement::new(&[Gpu(0), Host, Gpu(0), Host], 4, 2)?;
        assert!(plan.distributed());
        assert_eq!(plan.host_indices(), [1, 3]);
        let spans = plan.spans(29, 71, 32)?;
        let actual = spans
            .iter()
            .map(|span| (span.location.owner, span.location.local, span.rows.clone()))
            .collect::<Vec<_>>();
        assert_eq!(
            actual,
            [
                (Gpu(0), 0, 0..3),
                (Host, 0, 3..35),
                (Gpu(0), 1, 35..67),
                (Host, 1, 67..71)
            ]
        );
        assert_eq!(
            plan.spans(64, 1, 32)?[0].location,
            Location {
                owner: Gpu(0),
                local: 1
            }
        );
        assert_eq!(
            transfers(&[1, 2, 4], 10).collect::<Vec<_>>(),
            [(0, 10..30), (20, 40..50)]
        );
        Ok(())
    }
}
