//! Host pages use GPU append, CPU attention, and the common GPU page merge.

use std::{ops::Range, ptr::NonNull, slice};

use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaEvent, PinnedHostSlice, sys};
use half::f16;

use super::{
    ATTEND_SPLIT, Chunk, Device, KvAddresses, KvBuffer, KvFormat, KvPages, Layer, THREADS, Vector,
    kv_pages::{HostBuffer, transfers},
    workers,
};

pub(super) const Q6_LEVELS: [i8; 32] = [
    1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 25, 27, 30, 32, 35, 38, 40, 43, 46, 50, 53, 56, 60, 64, 68,
    73, 78, 84, 91, 99, 110, 127,
];

pub(super) struct Buffer {
    _allocation: PinnedHostSlice<u32>,
    base: NonNull<u32>,
    addresses: KvAddresses,
    len: usize,
    data_bytes: usize,
    format: KvFormat,
}

// SAFETY: Moving the owning handle does not move the allocation. All DMA uses
// the primary stream and CPU access is confined to a completed append.
unsafe impl Send for Buffer {}

impl Buffer {
    pub(super) fn new(device: &Device, format: KvFormat, len: usize) -> Result<Self> {
        let (data_bytes, scale_bytes) = match format {
            KvFormat::F32 => (len.checked_mul(4), 0),
            KvFormat::F16 => (len.checked_mul(2), 0),
            KvFormat::Q8 => (Some(len), len / KvFormat::Q8_BLOCK * 2),
            KvFormat::Q4 => (Some(len / 2), len / KvFormat::Q4_BLOCK * 2),
            KvFormat::Q6 => (Some(len / 4 * 3), len / KvFormat::Q6_HEAD_WIDTH * 4),
        };
        let data_bytes = data_bytes.context("host K/V data size overflow")?;
        let words = data_bytes
            .checked_add(scale_bytes)
            .filter(|&bytes| bytes <= isize::MAX as usize - 4)
            .context("host K/V buffer size overflow")?
            .div_ceil(4);
        // SAFETY: Cacheable (not write-combined) mapped pinned storage. All
        // bytes are initialized before a typed slice can be exposed to workers.
        let mut allocation = unsafe {
            device.stream.context().alloc_pinned_with_flags::<u32>(
                words,
                sys::CU_MEMHOSTALLOC_PORTABLE | sys::CU_MEMHOSTALLOC_DEVICEMAP,
            )?
        };
        let base = NonNull::new(allocation.as_mut_ptr()?).context("null host K/V page")?;
        let mut data = 0;
        // SAFETY: The context is current and the pointer is a live mapped allocation.
        unsafe {
            base.as_ptr().write_bytes(0, words);
            sys::cuMemHostGetDevicePointer_v2(&mut data, base.as_ptr().cast(), 0).result()?;
        }
        Ok(Self {
            _allocation: allocation,
            base,
            addresses: KvAddresses {
                data,
                scales: if scale_bytes == 0 {
                    0
                } else {
                    data + data_bytes as u64
                },
            },
            len,
            data_bytes,
            format,
        })
    }

    pub(super) fn addresses(&self) -> KvAddresses {
        self.addresses
    }

    /// Bytes of the data array (codes or values); the scale array follows it.
    pub(super) fn data_bytes(&self) -> usize {
        self.data_bytes
    }

    fn total_bytes(&self) -> usize {
        self.format.row_bytes(self.len)
    }

    /// The data array, then the scale array, as stored.
    ///
    /// # Safety
    /// As for `rows`: every write to the buffer has completed, and none is enqueued
    /// until the borrow ends.
    pub(super) unsafe fn bytes(&self) -> &[u8] {
        // SAFETY: The allocation holds at least `total_bytes`, all initialized at creation.
        unsafe { slice::from_raw_parts(self.base.as_ptr().cast::<u8>(), self.total_bytes()) }
    }

    /// # Safety
    /// As for `bytes`, and no GPU kernel reads the buffer until the borrow ends.
    pub(super) unsafe fn bytes_mut(&mut self) -> &mut [u8] {
        let len = self.total_bytes();
        // SAFETY: As in `bytes`; `&mut self` excludes other host views.
        unsafe { slice::from_raw_parts_mut(self.base.as_ptr().cast::<u8>(), len) }
    }

    // Caller has synchronized the event covering all writes and does not
    // enqueue another append until the borrowed views are released.
    unsafe fn rows(&self) -> Rows<'_> {
        let base = self.base.as_ptr();
        // SAFETY: Allocations start aligned and the format sizes given to CUDA
        // are the same sizes used here. Scale storage starts at a block boundary.
        unsafe {
            match self.format {
                KvFormat::F32 => Rows::F32(slice::from_raw_parts(base.cast(), self.len)),
                KvFormat::F16 => Rows::F16(slice::from_raw_parts(base.cast(), self.len)),
                KvFormat::Q8 => Rows::Q8(
                    slice::from_raw_parts(base.cast(), self.len),
                    slice::from_raw_parts(
                        base.cast::<u8>().add(self.data_bytes).cast(),
                        self.len / KvFormat::Q8_BLOCK,
                    ),
                ),
                KvFormat::Q4 => Rows::Q4(
                    slice::from_raw_parts(base.cast(), self.len / 2),
                    slice::from_raw_parts(
                        base.cast::<u8>().add(self.data_bytes).cast(),
                        self.len / KvFormat::Q4_BLOCK,
                    ),
                ),
                KvFormat::Q6 => Rows::Q6(
                    slice::from_raw_parts(base.cast(), self.data_bytes),
                    slice::from_raw_parts(
                        base.cast::<u8>().add(self.data_bytes).cast(),
                        self.len / KvFormat::Q6_HEAD_WIDTH,
                    ),
                ),
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Rows<'a> {
    F32(&'a [f32]),
    F16(&'a [u16]),
    Q8(&'a [i8], &'a [u16]),
    Q4(&'a [u8], &'a [u16]),
    Q6(&'a [u8], &'a [f32]),
}

impl Rows<'_> {
    fn value(self, i: usize) -> Result<f32> {
        let half = |values: &[u16], i| {
            values
                .get(i)
                .copied()
                .map(|bits| f16::from_bits(bits).to_f32())
        };
        match self {
            Self::F32(values) => values.get(i).copied().context("host F32 K/V channel"),
            Self::F16(values) => half(values, i).context("host F16 K/V channel"),
            Self::Q8(codes, scales) => {
                let code = *codes.get(i).context("host Q8 K/V code")?;
                let scale = half(scales, i / KvFormat::Q8_BLOCK).context("host Q8 K/V scale")?;
                Ok(f32::from(code) * scale)
            }
            Self::Q4(codes, scales) => {
                let packed = *codes.get(i / 2).context("host Q4 K/V code")?;
                let code = (packed >> (i % 2 * 4)) & 15;
                let scale = half(scales, i / KvFormat::Q4_BLOCK).context("host Q4 K/V scale")?;
                Ok((f32::from(code) - 8.0) * scale)
            }
            Self::Q6(codes, scales) => {
                let &[lo, mid, hi] = codes
                    .as_chunks::<3>()
                    .0
                    .get(i / 4)
                    .context("host Q6 K/V codes")?;
                let packed = u32::from_le_bytes([lo, mid, hi, 0]);
                let code = packed >> (i % 4 * 6);
                let &magnitude = Q6_LEVELS
                    .get((code & 31) as usize)
                    .context("host Q6 K/V level")?;
                let level = if code & 32 == 0 {
                    magnitude
                } else {
                    -magnitude
                };
                let &gain = scales
                    .get(i / KvFormat::Q6_HEAD_WIDTH)
                    .context("host Q6 K/V gain")?;
                Ok(f32::from(level) * gain)
            }
        }
    }

    fn read(self, range: Range<usize>, dst: &mut [f32], _simd: Simd) -> Result<()> {
        ensure!(range.len() == dst.len(), "host K/V row width mismatch");
        #[cfg(target_arch = "x86_64")]
        if _simd.avx2 && range.start.is_multiple_of(32) && range.end.is_multiple_of(32) {
            let blocks = range.start / 32..range.end / 32;
            match self {
                Self::Q8(codes, scales) => {
                    let codes = codes.get(range).context("host Q8 K/V codes")?;
                    let scales = scales.get(blocks).context("host Q8 K/V scales")?;
                    // SAFETY: AVX2 was detected on this CPU.
                    unsafe { x86::q8_row(codes, scales, dst) };
                    return Ok(());
                }
                Self::Q4(codes, scales) => {
                    let codes = codes
                        .get(range.start / 2..range.end / 2)
                        .context("host Q4 K/V codes")?;
                    let scales = scales.get(blocks).context("host Q4 K/V scales")?;
                    // SAFETY: AVX2 was detected on this CPU.
                    unsafe { x86::q4_row(codes, scales, dst) };
                    return Ok(());
                }
                Self::F32(_) | Self::F16(_) | Self::Q6(..) => {}
            }
        }
        match self {
            Self::F32(values) => {
                dst.copy_from_slice(values.get(range).context("host F32 K/V row")?);
            }
            Self::F16(values) => {
                let src = values.get(range).context("host F16 K/V row")?;
                #[cfg(target_arch = "x86_64")]
                if _simd.f16c {
                    // SAFETY: F16C and AVX2 were detected on this CPU.
                    unsafe { x86::half_row(src, dst) };
                    return Ok(());
                }
                for (out, &bits) in dst.iter_mut().zip(src) {
                    *out = f16::from_bits(bits).to_f32();
                }
            }
            Self::Q8(..) | Self::Q4(..) | Self::Q6(..) => {
                for (out, i) in dst.iter_mut().zip(range) {
                    *out = self.value(i)?;
                }
            }
        }
        Ok(())
    }
}

/// Shared across visits. Input DMA for each visit follows the previous output
/// DMA on GPU 0. Synchronizing the input event makes both buffers CPU-owned;
/// there is no queued device wait for the CPU to signal.
pub(super) struct Staging {
    input: HostBuffer,
    output: HostBuffer,
}

impl Staging {
    pub(super) fn reserve(
        staging: &mut Option<Self>,
        device: &Device,
        layer: &Layer,
        batch: usize,
        pages: usize,
        drained: &mut bool,
    ) -> Result<()> {
        let input = (layer.q.rows() + layer.relative.rows() + layer.heads)
            .checked_mul(batch)
            .context("host K/V input size overflow")?;
        let output = (layer.heads * (layer.head_width + 2))
            .checked_mul(batch)
            .and_then(|len| len.checked_mul(pages))
            .context("host K/V partial size overflow")?;
        let (input, output) = if let Some(old) = staging {
            if old.input.len() >= input && old.output.len() >= output {
                return Ok(());
            }
            if !*drained {
                device.stream.synchronize()?;
                *drained = true;
            }
            (input.max(old.input.len()), output.max(old.output.len()))
        } else {
            (input, output)
        };
        *staging = Some(Self {
            input: HostBuffer::new(device, input)?,
            output: HostBuffer::new(device, output)?,
        });
        Ok(())
    }

    pub(super) fn download(&self, device: &Device, inputs: [&Vector; 3]) -> Result<CudaEvent> {
        device.stream.context().bind_to_thread()?;
        let mut offset = 0;
        for vector in inputs {
            // SAFETY: All accesses to this input except the CPU read itself
            // are on the same stream. The caller joins CPU work before reuse.
            unsafe { self.input.download(device, offset, vector.len(), vector)? };
            offset += vector.len();
        }
        Ok(device.stream.record_event(None)?)
    }

    /// The caller must have synchronized the input event before CPU access.
    pub(super) unsafe fn compute(
        &self,
        kv: &KvPages,
        [q_len, relative_len, sinks_len]: [usize; 3],
        table: &[f32],
        shape: [u32; 6],
        chunk: Chunk,
    ) -> Result<()> {
        let indices = kv.active_indices(chunk.position + chunk.batch);
        let [width, heads, kv_heads, rel_width, extent, _] = shape.map(|n| n as usize);
        let batch = chunk.batch as usize;
        let stride = width + 2;
        let len = indices.len() * batch * heads * stride;
        let output = self.output.ptr(0, len)?;
        let inputs = self.input.ptr(0, q_len + relative_len + sinks_len)?;
        // SAFETY: The input event completed the downloads, page writes and
        // previous output read. No device uses these buffers until upload.
        let (output, inputs) = unsafe {
            (
                slice::from_raw_parts_mut(output, len),
                slice::from_raw_parts(inputs, q_len + relative_len + sinks_len),
            )
        };
        let (q, rest) = inputs.split_at(q_len);
        let (relative, sinks) = rest.split_at(relative_len);
        let pages = kv
            .pages
            .iter()
            .zip(indices)
            .map(|(page, &index)| {
                let (KvBuffer::Mapped(keys), KvBuffer::Mapped(values)) = (&page.keys, &page.values)
                else {
                    anyhow::bail!("missing mapped host K/V page");
                };
                // SAFETY: The input event includes the append to the mapped pages.
                unsafe {
                    Ok(Page {
                        keys: keys.rows(),
                        values: values.rows(),
                        start: index as usize * kv.page_rows as usize,
                        rows: kv.page_rows as usize,
                    })
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let attention = Attention {
            width,
            heads,
            kv_heads,
            rel_width,
            extent,
            table,
            scale: 1.0 / (width as f64).sqrt(),
            simd: Simd::detect(),
        };
        // Staging is packed by page, then query, then head for GPU merge. Give
        // each worker independent output for one (page, head) across the batch.
        let output = Output::new(output, stride, heads, batch);
        workers::run(pages.len() * heads, &|task| {
            let page = *pages.get(task / heads).context("host attention page")?;
            let head = task % heads;
            let mut logits = Vec::with_capacity(page.rows);
            for token in 0..batch {
                let query = token * heads + head;
                let q = q
                    .get(query * width..(query + 1) * width)
                    .context("host query")?;
                let relative = relative
                    .get(query * rel_width..(query + 1) * rel_width)
                    .context("host relative query")?;
                let sink = *sinks.get(query).context("host sink")?;
                // SAFETY: This task owns one unique (page, head) and visits
                // its tokens once. No other task uses the same output chunk.
                unsafe {
                    output.apply(task, token, |out| {
                        attention.partial(
                            page,
                            (chunk.position as usize + token, head),
                            (q, relative, sink),
                            &mut logits,
                            out,
                        )
                    })?
                };
            }
            Ok(())
        })
    }

    pub(super) fn upload(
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
                .context("host K/V partial destination")?;
            // SAFETY: The CPU workers have joined. The next CPU write waits for
            // a later primary input event, which includes this DMA.
            unsafe { self.output.upload(device, offset, len, &mut dst)? };
        }
        Ok(())
    }
}

struct Output<'a> {
    ptr: *mut f32,
    stride: usize,
    heads: usize,
    batch: usize,
    _borrow: std::marker::PhantomData<&'a mut [f32]>,
}

// SAFETY: apply borrows only disjoint ranges, under its caller's contract.
unsafe impl Sync for Output<'_> {}

impl<'a> Output<'a> {
    fn new(data: &'a mut [f32], stride: usize, heads: usize, batch: usize) -> Self {
        Self {
            ptr: data.as_mut_ptr(),
            stride,
            heads,
            batch,
            _borrow: std::marker::PhantomData,
        }
    }

    unsafe fn apply(
        &self,
        task: usize,
        token: usize,
        compute: impl FnOnce(&mut [f32]) -> Result<()>,
    ) -> Result<()> {
        let query = (task / self.heads * self.batch + token) * self.heads + task % self.heads;
        // SAFETY: Caller guarantees both indices are in bounds and exclusive.
        compute(unsafe {
            slice::from_raw_parts_mut(self.ptr.add(query * self.stride), self.stride)
        })
    }
}

#[derive(Clone, Copy)]
struct Page<'a> {
    keys: Rows<'a>,
    values: Rows<'a>,
    start: usize,
    rows: usize,
}

struct Attention<'a> {
    width: usize,
    heads: usize,
    kv_heads: usize,
    rel_width: usize,
    extent: usize,
    table: &'a [f32],
    scale: f64,
    simd: Simd,
}

impl Attention<'_> {
    fn partial(
        &self,
        page: Page<'_>,
        (position, head): (usize, usize),
        (q, relative, sink): (&[f32], &[f32], f32),
        logits: &mut Vec<f64>,
        out: &mut [f32],
    ) -> Result<()> {
        let count = (position + 1).saturating_sub(page.start).min(page.rows);
        let (out, stats) = out
            .split_at_mut_checked(self.width)
            .context("host K/V partial width")?;
        let [maximum, total] = stats else {
            anyhow::bail!("invalid host K/V partial width")
        };
        *maximum = f32::NEG_INFINITY;
        *total = 0.0;
        out.fill(0.0);
        if count == 0 {
            return Ok(());
        }
        let kv_head = head / (self.heads / self.kv_heads);
        let channels = |row| {
            let start = (row * self.kv_heads + kv_head) * self.width;
            start..start + self.width
        };
        let mut row = [0.0; THREADS as usize];
        let row = row.get_mut(..self.width).context("host K/V head width")?;
        logits.clear();
        let mut page_max = f64::NEG_INFINITY;
        for i in 0..count {
            page.keys.read(channels(i), row, self.simd)?;
            let distance = position - (page.start + i);
            let bias = if distance < self.extent {
                let first = distance * self.rel_width;
                let table = self
                    .table
                    .get(first..first + self.rel_width)
                    .context("host relative position table")?;
                self.simd.dot(relative, table)
            } else {
                0.0
            };
            let logit = self.simd.dot(q, row) * self.scale + (bias - f64::from(sink));
            page_max = page_max.max(logit);
            logits.push(logit);
        }
        // Same fixed row blocks as attend_split and the same block-order
        // reduction as attend_page. CPU exp, dot/value reduction and wider
        // page accumulators differ from CUDA: agreement is to rounding, not bits.
        let mut page_values = [0.0f64; THREADS as usize];
        let mut page_sum = 0.0;
        let mut block = [0.0; THREADS as usize];
        let block = block.get_mut(..self.width).context("host K/V head width")?;
        for (i, logits) in logits.chunks(ATTEND_SPLIT as usize).enumerate() {
            let block_max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut block_sum = 0.0;
            block.fill(0.0);
            let first = i * ATTEND_SPLIT as usize;
            for (j, &logit) in logits.iter().enumerate() {
                let weight = (logit - block_max).exp();
                block_sum += weight;
                page.values.read(channels(first + j), row, self.simd)?;
                self.simd.add(block, row, weight);
            }
            let factor = (block_max - page_max).exp();
            page_sum += block_sum * factor;
            for (sum, &value) in page_values.iter_mut().zip(block.iter()) {
                *sum += value * factor;
            }
        }
        *maximum = page_max as f32;
        *total = page_sum as f32;
        for (out, value) in out.iter_mut().zip(page_values) {
            *out = value as f32;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Default)]
struct Simd {
    #[cfg(target_arch = "x86_64")]
    avx2: bool,
    #[cfg(target_arch = "x86_64")]
    f16c: bool,
}

impl Simd {
    fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            let avx2 = std::is_x86_feature_detected!("avx2");
            Self {
                avx2,
                f16c: avx2 && std::is_x86_feature_detected!("f16c"),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        Self::default()
    }

    fn dot(self, a: &[f32], b: &[f32]) -> f64 {
        #[cfg(target_arch = "x86_64")]
        if self.avx2 {
            // SAFETY: AVX2 was detected on this CPU.
            return unsafe { x86::dot(a, b) };
        }
        a.iter()
            .zip(b)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum()
    }

    fn add(self, dest: &mut [f64], src: &[f32], weight: f64) {
        #[cfg(target_arch = "x86_64")]
        if self.avx2 {
            // SAFETY: AVX2 was detected on this CPU.
            return unsafe { x86::add(dest, src, weight) };
        }
        for (dest, &src) in dest.iter_mut().zip(src) {
            *dest += f64::from(src) * weight;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub(super) fn q8_row(src: &[i8], scales: &[u16], dst: &mut [f32]) {
        for ((src, &scale), dst) in src
            .as_chunks::<32>()
            .0
            .iter()
            .zip(scales)
            .zip(dst.as_chunks_mut::<32>().0)
        {
            let scale = _mm256_set1_ps(half::f16::from_bits(scale).to_f32());
            for (src, dst) in src
                .as_chunks::<8>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<8>().0)
            {
                // SAFETY: The load reads 8 bytes and the store writes 8 floats.
                unsafe {
                    let codes = _mm_loadl_epi64(src.as_ptr().cast());
                    let values = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(codes));
                    _mm256_storeu_ps(dst.as_mut_ptr(), _mm256_mul_ps(values, scale));
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn q4_row(src: &[u8], scales: &[u16], dst: &mut [f32]) {
        let mask = _mm_set1_epi8(15);
        let zero_point = _mm256_set1_epi32(8);
        for ((src, &scale), dst) in src
            .as_chunks::<16>()
            .0
            .iter()
            .zip(scales)
            .zip(dst.as_chunks_mut::<32>().0)
        {
            let scale = _mm256_set1_ps(half::f16::from_bits(scale).to_f32());
            for (&src, dst) in src
                .as_chunks::<4>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<8>().0)
            {
                let packed = _mm_cvtsi32_si128(i32::from_le_bytes(src));
                let lo = _mm_and_si128(packed, mask);
                let hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask);
                let codes = _mm256_cvtepu8_epi32(_mm_unpacklo_epi8(lo, hi));
                let values = _mm256_cvtepi32_ps(_mm256_sub_epi32(codes, zero_point));
                // SAFETY: The destination has room for a full vector.
                unsafe { _mm256_storeu_ps(dst.as_mut_ptr(), _mm256_mul_ps(values, scale)) };
            }
        }
    }

    #[target_feature(enable = "avx2,f16c")]
    pub(super) fn half_row(src: &[u16], dst: &mut [f32]) {
        for (src, dst) in src.chunks(8).zip(dst.chunks_mut(8)) {
            if src.len() == 8 && dst.len() == 8 {
                // SAFETY: Each slice has at least a full vector.
                unsafe {
                    let halves = _mm_loadu_si128(src.as_ptr().cast());
                    _mm256_storeu_ps(dst.as_mut_ptr(), _mm256_cvtph_ps(halves));
                }
            } else {
                for (&bits, out) in src.iter().zip(dst) {
                    *out = half::f16::from_bits(bits).to_f32();
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn dot(a: &[f32], b: &[f32]) -> f64 {
        let mut acc = _mm256_setzero_pd();
        let mut tail = 0.0;
        for (a, b) in a.chunks(4).zip(b.chunks(4)) {
            if a.len() == 4 && b.len() == 4 {
                // SAFETY: Both slices have a full vector.
                unsafe {
                    acc = _mm256_add_pd(
                        acc,
                        _mm256_mul_pd(
                            _mm256_cvtps_pd(_mm_loadu_ps(a.as_ptr())),
                            _mm256_cvtps_pd(_mm_loadu_ps(b.as_ptr())),
                        ),
                    );
                }
            } else {
                tail += a
                    .iter()
                    .zip(b)
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum::<f64>();
            }
        }
        let mut lanes = [0.0; 4];
        // SAFETY: lanes holds one full vector.
        unsafe { _mm256_storeu_pd(lanes.as_mut_ptr(), acc) };
        lanes.into_iter().sum::<f64>() + tail
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn add(dst: &mut [f64], src: &[f32], weight: f64) {
        let w = _mm256_set1_pd(weight);
        for (dst, src) in dst.chunks_mut(4).zip(src.chunks(4)) {
            if dst.len() == 4 && src.len() == 4 {
                // SAFETY: Both slices have a full vector.
                unsafe {
                    let a = _mm256_loadu_pd(dst.as_ptr());
                    let b = _mm256_cvtps_pd(_mm_loadu_ps(src.as_ptr()));
                    _mm256_storeu_pd(dst.as_mut_ptr(), _mm256_add_pd(a, _mm256_mul_pd(b, w)));
                }
            } else {
                for (a, &b) in dst.iter_mut().zip(src) {
                    *a += f64::from(b) * weight;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q6_host_decode_reads_all_codes_and_uses_per_head_gains() -> Result<()> {
        let codes = [0x00, 0xf8, 0xfd].repeat(2 * KvFormat::Q6_HEAD_WIDTH / 4);
        let rows = Rows::Q6(&codes, &[0.5, 2.0]);
        let mut decoded = [0.0; 8];
        let start = KvFormat::Q6_HEAD_WIDTH - 4;
        rows.read(start..start + decoded.len(), &mut decoded, Simd::detect())?;
        assert_eq!(decoded, [0.5, -0.5, 63.5, -63.5, 2.0, -2.0, 254.0, -254.0]);
        Ok(())
    }

    #[test]
    fn host_partials_match_fp64_in_all_formats() -> Result<()> {
        const WIDTH: usize = 32;
        const ROWS: usize = 3 * ATTEND_SPLIT as usize;
        const START: usize = 2 * ROWS;
        const KV_HEADS: usize = 2;
        const HEADS: usize = 6;
        let data: Vec<_> = (0..ROWS * KV_HEADS * WIDTH)
            .map(|i| {
                let value = 0.125 + ((i * 29 + i / 19) % 111) as f32 / 83.0;
                if i % 7 == 3 { -value } else { value }
            })
            .collect();
        let halves: Vec<_> = data.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        let q8: Vec<_> = data.iter().map(|&v| (v * 80.0).round() as i8).collect();
        let q8_scales = vec![f16::from_f32(1.0 / 80.0).to_bits(); data.len() / 32];
        let q4: Vec<_> = data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[lo, hi]| {
                let code = |v: f32| (8.0 - v * 5.0).round() as u8;
                code(lo) | (code(hi) << 4)
            })
            .collect();
        let q4_scales = vec![f16::from_f32(-0.2).to_bits(); data.len() / 32];
        let q: Vec<_> = (0..WIDTH).map(|i| (i as f32 - 14.0) / 11.0).collect();
        let relative = [0.2, -0.3, 0.4, 0.1, -0.5, 0.6, -0.7, -0.8, 0.2];
        let table: Vec<_> = (0..43 * relative.len())
            .map(|i| ((i * 31 % 47) as f32 - 24.0) / 59.0)
            .collect();
        let sink = -0.12;
        for rows in [
            Rows::F32(&data),
            Rows::F16(&halves),
            Rows::Q8(&q8, &q8_scales),
            Rows::Q4(&q4, &q4_scales),
        ] {
            for simd in [Simd::default(), Simd::detect()] {
                let attention = Attention {
                    width: WIDTH,
                    heads: HEADS,
                    kv_heads: KV_HEADS,
                    rel_width: relative.len(),
                    extent: 43,
                    table: &table,
                    scale: 1.0 / (WIDTH as f64).sqrt(),
                    simd,
                };
                let page = Page {
                    keys: rows,
                    values: rows,
                    start: START,
                    rows: ROWS,
                };
                for position in [START - 1, START, START + 67, START + ROWS + 9] {
                    for head in [0, 4] {
                        let mut out = [0.0; WIDTH + 2];
                        attention.partial(
                            page,
                            (position, head),
                            (&q, &relative, sink),
                            &mut Vec::new(),
                            &mut out,
                        )?;
                        let count = (position + 1).saturating_sub(START).min(ROWS);
                        if count == 0 {
                            assert_eq!(out[WIDTH], f32::NEG_INFINITY);
                            assert!(
                                out[..WIDTH]
                                    .iter()
                                    .chain(&out[WIDTH + 1..])
                                    .all(|&v| v == 0.0)
                            );
                            continue;
                        }
                        let at = |row, channel| {
                            (row * KV_HEADS + head / (HEADS / KV_HEADS)) * WIDTH + channel
                        };
                        let mut logits = Vec::new();
                        for row in 0..count {
                            let distance = position - (START + row);
                            let mut logit = 0.0;
                            for (channel, &q) in q.iter().enumerate() {
                                logit += f64::from(q) * f64::from(rows.value(at(row, channel))?);
                            }
                            logit /= (WIDTH as f64).sqrt();
                            if distance < attention.extent {
                                for (channel, &r) in relative.iter().enumerate() {
                                    logit += f64::from(r)
                                        * f64::from(table[distance * relative.len() + channel]);
                                }
                            }
                            logits.push(logit - f64::from(sink));
                        }
                        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let mut expected = [0.0; WIDTH + 2];
                        for (row, logit) in logits.into_iter().enumerate() {
                            let weight = (logit - max).exp();
                            expected[WIDTH + 1] += weight;
                            for (channel, total) in expected[..WIDTH].iter_mut().enumerate() {
                                *total += weight * f64::from(rows.value(at(row, channel))?);
                            }
                        }
                        expected[WIDTH] = max;
                        for (actual, expected) in out.into_iter().map(f64::from).zip(expected) {
                            assert!(
                                (actual - expected).abs() <= 1e-6 * expected.abs(),
                                "{actual} != {expected} at position {position}, head {head}"
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
