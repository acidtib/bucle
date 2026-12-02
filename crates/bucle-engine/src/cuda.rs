//! Pascal backend with host experts and an optional device expert cache.

use std::{sync::Arc, time::Instant};

pub use crate::KvFormat;
use crate::{Model, forward::check_route_coverage, model::Layer, state::Routes};
use anyhow::{Context, Result, bail, ensure};
use cudarc::driver::{
    CudaEvent, CudaFunction, CudaSlice, CudaStream, CudaView, DevicePtr, DevicePtrMut, DeviceRepr,
    LaunchConfig, PinnedHostSlice, PushKernelArg, sys::CUevent_flags,
};
use cudarc::nvrtc::Ptx;

/// Raw bits of one IEEE half, which the kernels read as `__half`. Cudarc implements
/// `DeviceRepr` for `half::f16` only behind its `f16` feature, which would add
/// dependencies for a type the host never reads.
type Half = u16;

/// Threads per block for the AttnRes mix, which runs one block per token.
const MIX_THREADS: u32 = 1024;
/// Unquantized matrices with at most this many rows use one block per row.
const WIDE_ROWS: u32 = 512;
/// Threads per block for those rows.
const WIDE_THREADS: u32 = 512;
/// Tokens per block of `matbatch_columns` and rows per block of `matbatch_wide_tiles`
/// (`columns_tile` and `wide_rows` in `kernels/inference.cu`; both kernels trap on a grid
/// that does not cover their rows, and `matbatch_wide_tiles` on more than `wide_warps`
/// warps).
const COLUMNS_TILE: u32 = 8;
const WIDE_ROW_TILE: u32 = 4;
const _: () = assert!(WIDE_THREADS == 16 * 32);
/// Most tokens one `verify` call takes.
const VERIFY_TOKENS: usize = 64;
/// Maximum rows per full-attention page, also the stride between page starts.
pub const KV_PAGE: usize = 8192;
/// Full-attention rows reserved before a conversation starts.
pub const INITIAL_KV_TOKENS: usize = KV_PAGE;

fn page_count(rows: usize, page_rows: usize) -> usize {
    rows.div_ceil(page_rows)
}

/// Row count for an existing page. Only the last page can be short.
fn page_len(capacity: usize, page_rows: usize, page: usize) -> usize {
    (capacity - page * page_rows).min(page_rows)
}

fn prefill_loan_chunk(
    len: usize,
    per_token: usize,
    lendable: usize,
    mut lent_slots: impl FnMut(usize, usize) -> Result<usize>,
) -> Result<Option<usize>> {
    let largest = len
        .next_power_of_two()
        .clamp(PREFILL_CHUNK, PREFILL_CHUNK_MAX);
    let (min_slots, slot_units) = PREFILL_LOAN_SLOT_RATIO;
    let mut chosen = None;
    let mut previous = 0;
    let mut tokens = PREFILL_CHUNK.saturating_mul(2);
    while tokens <= largest {
        let bytes = (tokens - PREFILL_CHUNK).saturating_mul(per_token);
        if bytes <= lendable {
            let slots = lent_slots(tokens, bytes)?;
            if slots > previous
                && slots.saturating_mul(slot_units) >= tokens.saturating_mul(min_slots)
            {
                chosen = Some(tokens);
            }
            previous = slots;
        }
        tokens = tokens.saturating_mul(2);
    }
    Ok(chosen)
}

#[derive(Clone, Copy)]
struct ContextCapacity<'a> {
    limit: usize,
    page_rows: usize,
    pages: usize,
    // Set only while constructing a full-attention slot and its distributed pages.
    // Each page owner keeps its own dispatch for subsequent growth and attention.
    rotated: Option<RotatedAllocation<'a>>,
    full_prefill: &'a [(usize, CudaFunction)],
}

impl ContextCapacity<'_> {
    #[cfg(test)]
    fn new(limit: usize, pages: usize) -> Self {
        Self {
            limit,
            page_rows: KV_PAGE,
            pages,
            rotated: None,
            full_prefill: &[],
        }
    }

    fn max_pages(self) -> usize {
        page_count(self.limit, self.page_rows)
    }

    fn allocated_rows(self) -> usize {
        self.pages.saturating_mul(self.page_rows).min(self.limit)
    }

    fn for_call(self, position: usize, count: usize) -> Result<usize> {
        let needed = position
            .checked_add(count)
            .filter(|&needed| needed <= self.limit)
            .context("CUDA request context capacity exceeded")?;
        Ok(self.pages.max(page_count(needed, self.page_rows)))
    }
}
/// Tokens per prefill chunk. Larger chunks fill the tiled kernels and spread per-visit
/// host work over more tokens, but get fewer cache admissions per token, so more experts
/// run on the CPU. An 8,451-token prompt on two GTX 1080s prefilled in 96.9 s at 64,
/// 82.8 s at 256 and 89.8 s at 512; 1,024 ran out of VRAM at a 16k context.
const PREFILL_CHUNK: usize = 256;
/// Largest prefill chunk. A long prefill borrows expert-cache VRAM for chunks up to
/// this size (`CudaState::lend_for_prefill`): at large chunks nearly every expert of a
/// layer is routed, so streaming the misses to the GPU costs less per token than the
/// CPU computing them. On one GTX 1080 with every miss staged, opencode's 8,451-token
/// prompt prefilled at 141.0 tokens/s with 256-token chunks, 147.4 at 512, 152.0 at
/// 1,024 and 162.2 at 2,048 (#58).
const PREFILL_CHUNK_MAX: usize = 2048;
pub const LARGE_CHUNK_GROWTH: usize = PREFILL_CHUNK_MAX - PREFILL_CHUNK;
const PREFILL_LOAN_SLOT_RATIO: (usize, usize) = (11, 50);
/// Transient prefill VRAM per token beyond the 256-token chunk, per routed expert and
/// hidden channel, with both chunks in flight: expert gathers, gate and value scratch,
/// hit outputs, projections, the AttnRes stack and dense intermediates. Measured on
/// Inkling 2 Mini (width 2,304, top 8): peak incremental VRAM 5,054 MiB at 256-token
/// chunks and 6,718 MiB at 2,048, less the larger sliding rings, about 0.85 MiB per
/// token, which is 48 bytes per route and channel. Attention partials grow with the
/// context and are added separately.
const PREFILL_LEND_BYTES_PER_ROUTE_WIDTH: usize = 48;
/// Decode visits the main thread enqueues ahead of the CPU miss thread (`decode_chunk`).
const DECODE_LEAD: usize = 3;
const _: () = assert!(PREFILL_CHUNK >= VERIFY_TOKENS);
const MIX_EPSILON: f32 = 1e-6;
/// `max_projections` in the kernel.
const MAX_PROJECTIONS: usize = 8;

/// `Projections` in the kernel: matrices, outputs and row counts of a shared launch.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Projections {
    weights: [u64; MAX_PROJECTIONS],
    out: [u64; MAX_PROJECTIONS],
    stored: [u32; MAX_PROJECTIONS],
}

// SAFETY: plain integers with the C layout of the kernel's `Projections`.
unsafe impl DeviceRepr for Projections {}
/// Key rows per decode attention block. One block per head walked the whole context, so
/// decode used 24 blocks on 20 SMs and grew about 4 ms per token at 240 tokens.
/// `split_max` in the kernel sizes its shared tiles for this many rows.
const ATTEND_SPLIT: u32 = 32;
// Full pages hold whole decode splits and prefill tiles (both 32 rows).
const _: () = assert!(KV_PAGE.is_multiple_of(ATTEND_SPLIT as usize));
/// Most query heads per KV head `attend_split` serves, and widest relative bias it
/// handles. `split_group` in the kernel holds one softmax warp per head.
const ATTEND_GROUP: u32 = 4;
const ATTEND_RELATIVE: u32 = 32;
/// Queries per 128-thread prefill attention block (`warp_queries` times four warps).
const TILED_QUERIES: u32 = 24;
/// `tiled_relative` in the kernel: the relative-bias width the tiled kernel stages.
const TILED_RELATIVE: u32 = 16;
/// Query-token × key pairs per full-attention tiled launch. On a GTX 1080, a single
/// 2,048-token launch took 329 ms at 32,768 keys, 1,346 ms at 131,072 keys, and
/// 2,702 ms at 262,144 keys (~4.9 ns per pair). This budget targets ~165 ms,
/// leaving room below the Windows 2 s watchdog for slower or display-driving GPUs.
const FULL_PREFILL_PAIR_BUDGET: u64 = 1 << 25;
/// Chunks up to this many tokens (decode, speculative verification) split attention by
/// key range instead of tiling queries: a 4-token chunk would give the tiled kernel only
/// one block per KV head.
const SPLIT_BATCH: u32 = 8;
type Vector = CudaSlice<f32>;
type Hidden = Arc<Vector>;

/// The sources of one AttnRes mix: `blocks` completed block outputs stored oldest first
/// in `stack` (read newest first), then the current block's partial sum, if any. The
/// forward pass keeps one stack and writes each block into it once, instead of
/// re-packing every earlier block for every mix.
#[derive(Clone, Copy)]
struct Sources<'a> {
    stack: &'a Vector,
    blocks: usize,
    partial: Option<&'a Vector>,
}

#[cfg(test)]
mod attention_bench;
mod decode_hits;
mod device;
mod dspark;
pub use dspark::DRAFTER_VRAM_MIB;
mod expert_cache;
mod experts;
mod host_attention;
mod host_memory;
mod kv_pages;
mod kv_plan;
mod pool;
mod prefix;
mod weights;
mod workers;

use decode_hits::{DecodeHits, Message as DecodeMessage, VisitRing};
use device::{Device, THREADS, grid, launch};
pub use expert_cache::PoolDevice;
use expert_cache::{
    Admission, CacheStats, ExpertCache, HitBuffers, PrefillLease, PrefillProgress, PrefillWork,
};
use experts::{ExpertWeights, ExpertWork};
use kv_pages::{PeerAttention, PeerSlot, Placement};
pub use kv_plan::{KvDevice, KvLocation, KvPlan, plan_kv};
use pool::Pool;
pub use prefix::{InvalidPrefix, PrefixState};
use weights::{
    Controller, KIND_F32_COLUMNS, KIND_IQ2_S, KIND_IQ2_XS, KIND_IQ2_XXS, KIND_IQ3_XXS,
    KIND_MX8_REPACKED, KIND_NL4_REPACKED, KIND_NV4_REPACKED, KIND_Q4_K, KIND_Q5_K,
    KIND_Q5_REPACKED, KIND_Q6_K, KIND_Q8_REPACKED, LayerWeights, Matrix,
};

/// GPU storage for attention projections sourced from Q8_0. Other formats are unchanged.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AttentionFormat {
    #[default]
    Q8,
    /// Lossy Q8_0 to Q5_0 requantization at load.
    Q5,
}

impl std::str::FromStr for AttentionFormat {
    type Err = &'static str;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value {
            "q8_0" => Ok(Self::Q8),
            "q5_0" => Ok(Self::Q5),
            _ => Err("expected q8_0 or q5_0"),
        }
    }
}

impl std::fmt::Display for AttentionFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Q8 => "q8_0",
            Self::Q5 => "q5_0",
        })
    }
}

impl AttentionFormat {
    /// Bytes saved on GPU 0, which holds the dense weights once per physical layer.
    pub fn bytes_saved(self, model: &Model) -> usize {
        match self {
            Self::Q8 => 0,
            Self::Q5 => model
                .layers
                .iter()
                .map(weights::attention_bytes_saved)
                .sum(),
        }
    }
}

/// Activation precision for eligible CUDA tiled prefill projections.
///
/// Q8 is the default although it is lossy: on opencode's 8,451-token prompt it is 30%
/// faster on one GTX 1080 and 22% on two, at mean KL 0.0033 and 98.8% top-1 agreement
/// against F32 (docs/milestone-8-report.md). Reference comparisons pass F32.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PrefillActivations {
    F32,
    /// Lossy int8 activations with FP32 scales, used only with Q8 and NVFP4 weights.
    #[default]
    Q8,
}

impl std::str::FromStr for PrefillActivations {
    type Err = &'static str;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value {
            "f32" => Ok(Self::F32),
            "q8_0" => Ok(Self::Q8),
            _ => Err("expected f32 or q8_0"),
        }
    }
}

impl std::fmt::Display for PrefillActivations {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::F32 => "f32",
            Self::Q8 => "q8_0",
        })
    }
}

struct Q8Activations {
    codes: CudaSlice<i8>,
    scales: Vector,
}

/// One page's keys or values in their stored format.
enum KvBuffer {
    Mapped(host_attention::Buffer),
    F32(Vector),
    F16(CudaSlice<Half>),
    /// Q8_0 codes, and the FP16 scale of each 32 consecutive codes in a separate array
    /// so the kernels' code loads stay aligned.
    Q8 {
        codes: CudaSlice<i8>,
        scales: CudaSlice<Half>,
    },
    Q4 {
        codes: CudaSlice<u8>,
        scales: CudaSlice<Half>,
    },
    Q6 {
        codes: CudaSlice<u8>,
        scales: CudaSlice<f32>,
    },
}

struct RotatedKernels {
    append_rotated: CudaFunction,
    attend_rotated: CudaFunction,
    attend_split_rotated: CudaFunction,
    attend_tiled_rotated: CudaFunction,
    attend_tiled_full_rotated: CudaFunction,
    rotate_q4: CudaFunction,
    #[cfg(test)]
    read_rotated: CudaFunction,
}

impl RotatedKernels {
    fn load(device: &Device, format: KvFormat) -> Result<Self> {
        let suffix = match format {
            KvFormat::Q4 => "q4",
            KvFormat::Q6 => "q6",
            KvFormat::F32 | KvFormat::F16 | KvFormat::Q8 => {
                bail!("K/V format {format:?} does not use rotation")
            }
        };
        let module = device
            .stream
            .context()
            .load_module(Ptx::from_binary(
                include_bytes!(concat!(env!("OUT_DIR"), "/inference.cubin")).to_vec(),
            ))
            .context("could not load rotated K/V CUDA kernels")?;
        let function = |name| module.load_function(&format!("{name}_{suffix}"));
        Ok(Self {
            append_rotated: function("append_kv")?,
            attend_rotated: function("attend")?,
            attend_split_rotated: function("attend_split")?,
            attend_tiled_rotated: function("attend_tiled")?,
            attend_tiled_full_rotated: function("attend_tiled_full")?,
            rotate_q4: module.load_function("rotate_q4")?,
            #[cfg(test)]
            read_rotated: function("read_kv")?,
        })
    }
}

fn load_full_prefill(device: &Device, format: KvFormat) -> Result<CudaFunction> {
    let name = match format {
        KvFormat::F32 => "attend_tiled_full_f32",
        KvFormat::F16 => "attend_tiled_full_f16",
        KvFormat::Q8 => "attend_tiled_full_q8",
        KvFormat::Q4 => "attend_tiled_full_q4",
        KvFormat::Q6 => "attend_tiled_full_q6",
    };
    let module = device
        .stream
        .context()
        .load_module(Ptx::from_binary(
            include_bytes!(concat!(env!("OUT_DIR"), "/inference.cubin")).to_vec(),
        ))
        .context("could not load full-attention prefill CUDA kernels")?;
    Ok(module.load_function(name)?)
}

#[derive(Clone, Copy)]
struct RotatedAllocation<'a> {
    head_width: u32,
    kernels: &'a [(usize, Arc<RotatedKernels>)],
}

struct RotatedDispatch<'a> {
    stream: &'a CudaStream,
    kernels: &'a RotatedKernels,
}

impl std::ops::Deref for RotatedDispatch<'_> {
    type Target = RotatedKernels;

    fn deref(&self) -> &Self::Target {
        self.kernels
    }
}

/// Launches a K/V kernel with the slot's page table and row layout.
macro_rules! launch_kv {
    ($device:expr, [$f32:ident, $f16:ident, $q8:ident $(, $rotated:ident)?], $grid:expr,
     [$($before:expr),* $(,)?], $kv:expr, [$($after:expr),* $(,)?]) => {
        {
            let kv = $kv;
            macro_rules! run {
                ($dispatch:expr, $kernel:ident) => {
                    launch!($dispatch, $kernel, $grid, $($before,)* &kv.table, &kv.page_rows,
                        &kv.capacity, &kv.index_address, $($after),*)
                };
            }
            match kv.format {
                KvFormat::F32 => run!($device, $f32),
                KvFormat::F16 => run!($device, $f16),
                KvFormat::Q8 => run!($device, $q8),
                KvFormat::Q4 | KvFormat::Q6 => launch_kv!(@rotated run, $device, kv $(, $rotated)?),
            }
        }
    };
    (@rotated $run:ident, $device:expr, $kv:ident, $kernel:ident) => {{
        let dispatch = $kv.rotated_dispatch($device)?;
        $run!(dispatch, $kernel)
    }};
    (@rotated $run:ident, $device:expr, $kv:ident) => {
        bail!("missing rotated K/V kernel dispatch")
    };
}

impl KvBuffer {
    /// A cache of `len` elements in `format`. For quantized formats the caller checks that rows are
    /// whole scale blocks.
    fn new(device: &Device, format: KvFormat, len: usize) -> Result<Self> {
        Ok(match format {
            KvFormat::F32 => Self::F32(device.buffer(len)?),
            KvFormat::F16 => Self::F16(device.buffer(len)?),
            KvFormat::Q8 => Self::Q8 {
                codes: device.buffer(len)?,
                scales: device.buffer(len / KvFormat::Q8_BLOCK)?,
            },
            KvFormat::Q4 => Self::Q4 {
                codes: device.buffer(len / 2)?,
                scales: device.buffer(len / KvFormat::Q4_BLOCK)?,
            },
            KvFormat::Q6 => Self::Q6 {
                codes: device.buffer(len / 4 * 3)?,
                scales: device.buffer(len / KvFormat::Q6_HEAD_WIDTH)?,
            },
        })
    }

    fn addresses(&self, device: &Device) -> KvAddresses {
        // Page buffers and every kernel that uses them stay on this compute stream.
        let stream = &device.stream;
        let (data, scales) = match self {
            Self::Mapped(buffer) => return buffer.addresses(),
            Self::F32(buffer) => (buffer.device_ptr(stream).0, 0),
            Self::F16(buffer) => (buffer.device_ptr(stream).0, 0),
            Self::Q8 { codes, scales } => (codes.device_ptr(stream).0, scales.device_ptr(stream).0),
            Self::Q4 { codes, scales } => (codes.device_ptr(stream).0, scales.device_ptr(stream).0),
            Self::Q6 { codes, scales } => (codes.device_ptr(stream).0, scales.device_ptr(stream).0),
        };
        KvAddresses { data, scales }
    }

    fn checkpoint(&self, device: &Device) -> Result<KvHost> {
        Ok(match self {
            Self::Mapped(_) => bail!("host K/V pages do not have sliding checkpoints"),
            Self::F32(values) => KvHost::F32(device.pinned(values.len())?),
            Self::F16(values) => KvHost::F16(device.pinned(values.len())?),
            Self::Q8 { codes, scales } => KvHost::Q8 {
                codes: device.pinned(codes.len())?,
                scales: device.pinned(scales.len())?,
            },
            Self::Q4 { codes, scales } => KvHost::Q4 {
                codes: device.pinned(codes.len())?,
                scales: device.pinned(scales.len())?,
            },
            Self::Q6 { codes, scales } => KvHost::Q6 {
                codes: device.pinned(codes.len())?,
                scales: device.pinned(scales.len())?,
            },
        })
    }

    fn save(&self, host: &mut KvHost, device: &Device) -> Result<()> {
        let stream = &device.stream;
        match (self, host) {
            (Self::F32(values), KvHost::F32(saved)) => stream.memcpy_dtoh(values, saved)?,
            (Self::F16(values), KvHost::F16(saved)) => stream.memcpy_dtoh(values, saved)?,
            (
                Self::Q8 { codes, scales },
                KvHost::Q8 {
                    codes: c,
                    scales: s,
                },
            ) => {
                stream.memcpy_dtoh(codes, c)?;
                stream.memcpy_dtoh(scales, s)?;
            }
            (
                Self::Q4 { codes, scales },
                KvHost::Q4 {
                    codes: c,
                    scales: s,
                },
            ) => {
                stream.memcpy_dtoh(codes, c)?;
                stream.memcpy_dtoh(scales, s)?;
            }
            (
                Self::Q6 { codes, scales },
                KvHost::Q6 {
                    codes: c,
                    scales: s,
                },
            ) => {
                stream.memcpy_dtoh(codes, c)?;
                stream.memcpy_dtoh(scales, s)?;
            }
            _ => bail!("checkpoint K/V format mismatch"),
        }
        Ok(())
    }

    fn restore(&mut self, host: &KvHost, device: &Device) -> Result<()> {
        let stream = &device.stream;
        match (self, host) {
            (Self::F32(values), KvHost::F32(saved)) => stream.memcpy_htod(saved, values)?,
            (Self::F16(values), KvHost::F16(saved)) => stream.memcpy_htod(saved, values)?,
            (
                Self::Q8 { codes, scales },
                KvHost::Q8 {
                    codes: c,
                    scales: s,
                },
            ) => {
                stream.memcpy_htod(c, codes)?;
                stream.memcpy_htod(s, scales)?;
            }
            (
                Self::Q4 { codes, scales },
                KvHost::Q4 {
                    codes: c,
                    scales: s,
                },
            ) => {
                stream.memcpy_htod(c, codes)?;
                stream.memcpy_htod(s, scales)?;
            }
            (
                Self::Q6 { codes, scales },
                KvHost::Q6 {
                    codes: c,
                    scales: s,
                },
            ) => {
                stream.memcpy_htod(c, codes)?;
                stream.memcpy_htod(s, scales)?;
            }
            _ => bail!("checkpoint K/V format mismatch"),
        }
        Ok(())
    }
}

/// Host-side checkpoint copy of a K or V cache, in the buffer's format.
enum KvHost {
    F32(PinnedHostSlice<f32>),
    F16(PinnedHostSlice<Half>),
    Q8 {
        codes: PinnedHostSlice<i8>,
        scales: PinnedHostSlice<Half>,
    },
    Q4 {
        codes: PinnedHostSlice<u8>,
        scales: PinnedHostSlice<Half>,
    },
    Q6 {
        codes: PinnedHostSlice<u8>,
        scales: PinnedHostSlice<f32>,
    },
}

#[repr(C)]
#[derive(Clone, Copy)]
struct KvAddresses {
    data: u64,
    scales: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct KvPageEntry {
    keys: KvAddresses,
    values: KvAddresses,
}

// SAFETY: plain integers with the C layout of the kernel's `kv_page`.
unsafe impl DeviceRepr for KvPageEntry {}

struct KvPage {
    keys: KvBuffer,
    values: KvBuffer,
}

struct KvPages {
    pages: Vec<KvPage>,
    table: CudaSlice<KvPageEntry>,
    indices: Option<Vec<u32>>,
    // Tables and the immutable global-page list are used on their owning stream.
    _device_indices: Option<CudaSlice<u32>>,
    index_address: u64,
    format: KvFormat,
    page_rows: u32,
    capacity: u32,
    width: usize,
    rotated: Option<(u32, Arc<RotatedKernels>)>,
    full_prefill: Option<CudaFunction>,
    mapped: bool,
}

impl KvPages {
    #[cfg(test)]
    fn new(
        device: &Device,
        format: KvFormat,
        width: usize,
        capacity: usize,
        page_rows: usize,
        pages: usize,
    ) -> Result<Self> {
        let full_prefill = [(
            device.stream.context().ordinal(),
            load_full_prefill(device, format)?,
        )];
        Self::planned(
            device,
            format,
            width,
            ContextCapacity {
                limit: capacity,
                page_rows,
                pages,
                rotated: None,
                full_prefill: &full_prefill,
            },
            None,
        )
    }

    fn planned(
        device: &Device,
        format: KvFormat,
        width: usize,
        context: ContextCapacity<'_>,
        indices: Option<&[u32]>,
    ) -> Result<Self> {
        Self::allocate(device, format, width, context, indices, false)
    }

    fn allocate(
        device: &Device,
        format: KvFormat,
        width: usize,
        context: ContextCapacity<'_>,
        indices: Option<&[u32]>,
        mapped: bool,
    ) -> Result<Self> {
        // Reserve space for the small table up front; only its populated prefix is read.
        let device_indices = indices
            .map(|indices| device.stream.clone_htod(indices))
            .transpose()?;
        let index_address = device_indices
            .as_ref()
            .map_or(0, |indices| indices.device_ptr(&device.stream).0);
        let ordinal = device.stream.context().ordinal();
        let rotated = if format.rotated() {
            let rotated = context.rotated.context("missing rotated K/V page layout")?;
            let (_, kernels) = rotated
                .kernels
                .iter()
                .find(|(device, _)| *device == ordinal)
                .context("missing rotated K/V kernels on page device")?;
            Some((rotated.head_width, Arc::clone(kernels)))
        } else {
            None
        };
        let full_prefill = context
            .full_prefill
            .iter()
            .find(|(device, _)| *device == ordinal)
            .map(|(_, function)| function.clone());
        let mut kv = Self {
            pages: Vec::new(),
            table: device.buffer(indices.map_or_else(|| context.max_pages(), <[u32]>::len))?,
            indices: indices.map(<[u32]>::to_vec),
            _device_indices: device_indices,
            index_address,
            format,
            page_rows: u32::try_from(context.page_rows)?,
            capacity: u32::try_from(context.limit)?,
            width,
            rotated,
            full_prefill,
            mapped,
        };
        kv.add_pages(device, context.pages)?;
        Ok(kv)
    }

    fn rotated_dispatch<'a>(&'a self, device: &'a Device) -> Result<RotatedDispatch<'a>> {
        Ok(RotatedDispatch {
            stream: &device.stream,
            kernels: &self
                .rotated
                .as_ref()
                .context("missing rotated K/V page layout")?
                .1,
        })
    }

    fn active_indices(&self, end: u32) -> &[u32] {
        let indices = self.indices.as_deref().unwrap_or_default();
        let needed = end.div_ceil(self.page_rows);
        let (active, _) = indices.split_at(indices.partition_point(|&page| page < needed));
        active
    }

    fn active(&self, end: u32) -> u32 {
        self.indices.as_ref().map_or_else(
            || end.div_ceil(self.page_rows),
            |_| self.active_indices(end).len() as u32,
        )
    }

    fn add_pages(&mut self, device: &Device, pages: usize) -> Result<()> {
        let pages = self.indices.as_ref().map_or(pages, |indices| {
            indices.partition_point(|&index| (index as usize) < pages)
        });
        if pages <= self.pages.len() {
            return Ok(());
        }
        ensure!(pages <= self.table.len(), "CUDA K/V page table is full");
        // Keep any pages already installed, even if a later slot fails to grow.
        // This slot is updated only once all of its new allocations succeed.
        let new_pages = (self.pages.len()..pages)
            .map(|page| {
                let page = self
                    .indices
                    .as_ref()
                    .and_then(|indices| indices.get(page))
                    .map_or(page, |&page| page as usize);
                let len = page_len(self.capacity as usize, self.page_rows as usize, page)
                    .checked_mul(self.width)
                    .context("CUDA K/V page size overflow")?;
                let allocate = || {
                    if self.mapped {
                        Ok(KvBuffer::Mapped(host_attention::Buffer::new(
                            device,
                            self.format,
                            len,
                        )?))
                    } else {
                        KvBuffer::new(device, self.format, len)
                    }
                };
                Ok(KvPage {
                    keys: allocate()?,
                    values: allocate()?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let entries: Vec<_> = self
            .pages
            .iter()
            .chain(&new_pages)
            .map(|page| KvPageEntry {
                keys: page.keys.addresses(device),
                values: page.values.addresses(device),
            })
            .collect();
        device.stream.memcpy_htod(&entries, &mut self.table)?;
        self.pages.extend(new_pages);
        Ok(())
    }
}

struct Slot {
    kv: KvPages,
    peers: Vec<PeerSlot>,
    host: Option<KvPages>,
    sliding: bool,
    conv: [Vector; 4],
}

#[derive(Clone, Copy)]
struct Chunk {
    position: u32,
    batch: u32,
    /// False while verifying draft tokens: the convolutions leave their histories as
    /// they were, and `CudaState::commit` writes back only the accepted tokens' rows.
    keep_history: bool,
}

/// The smallest batch that uses the tiled projections. Below it a 64x64 tile wastes
/// most of its work, and decode (one token) must keep the per-row kernels.
const TILED_MIN_BATCH: u32 = 16;
const TILE_ROWS: u32 = 64;
const TILE_TOKENS: u32 = 64;
const TILE_THREADS: u32 = 256;

impl Chunk {
    /// Prefill chunks use the tiled projections. Verification chunks never do, so
    /// their rows stay bit-identical to decode and greedy speculation matches plain
    /// greedy decoding.
    fn tiled(&self) -> bool {
        self.keep_history && self.batch >= TILED_MIN_BATCH
    }
}

/// A verification chunk's convolution inputs, for `CudaState::commit`: slot, which of
/// the slot's four convolutions, and that convolution's input rows.
type PendingRows = Vec<(usize, usize, Vector)>;

fn launch_greedy_argmax(device: &Device, logits: &Vector, count: usize) -> Result<CudaSlice<u32>> {
    let count = u32::try_from(count).context("vocabulary outside u32")?;
    let mut found = device.buffer::<u32>(2)?;
    launch!(
        device,
        greedy_argmax,
        LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (1024, 1, 1),
            shared_mem_bytes: 0,
        },
        logits,
        &count,
        &mut found
    );
    Ok(found)
}

fn greedy_token(found: &[u32], count: usize) -> Result<usize> {
    let &[id, nonfinite] = found else {
        bail!("greedy argmax result size");
    };
    ensure!(nonfinite == 0, "non-finite logits");
    let id = id as usize;
    ensure!(id < count, "empty logits");
    Ok(id)
}

/// Which logit rows a run returns.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Logits {
    All,
    /// Only the last token's row. Prefill for generation needs nothing else, and the
    /// vocabulary-wide projection and copy are a large share of each prompt token.
    Last,
    /// None from this chunk (an earlier chunk of a `Last` run, or a trace).
    Skip,
    Greedy,
}

#[derive(Default)]
struct Output {
    logits: Vec<Vec<f32>>,
    trace: Vec<Vec<Vec<f32>>>,
    greedy: Option<(usize, Vector)>,
}

struct ExpertBuffers {
    input: PinnedHostSlice<f32>,
    input_downloaded: Option<CudaEvent>,
    chosen: PinnedHostSlice<u32>,
    weights: PinnedHostSlice<f32>,
    output: PinnedHostSlice<f32>,
    device_output: Vector,
    hits: Option<HitBuffers>,
}

impl ExpertBuffers {
    fn new(
        device: &Device,
        width: usize,
        top: usize,
        batch: usize,
        cache: Option<usize>,
    ) -> Result<Self> {
        Ok(Self {
            input: device.pinned(width * batch)?,
            input_downloaded: None,
            chosen: device.pinned(top * batch)?,
            weights: device.pinned(top * batch)?,
            output: device.pinned(width * batch)?,
            device_output: device.buffer(width * batch)?,
            hits: cache
                .map(|more_peers| HitBuffers::new(device, width, top * batch, batch, more_peers))
                .transpose()?,
        })
    }

    fn download_cpu_rows(
        &mut self,
        device: &Device,
        input: &Vector,
        indices: &[u32],
        width: usize,
    ) -> Result<usize> {
        if indices.is_empty() {
            return Ok(0);
        }
        let elements = indices.len() * width;
        let mut rows = device.buffer::<f32>(elements)?;
        let indices = device.stream.clone_htod(indices)?;
        // `top = 1` makes the existing gather read token indices instead of ranks.
        let width = width as u32;
        launch!(
            device,
            expert_gather,
            grid(width.div_ceil(THREADS), indices.len() as u32, 0),
            input,
            &indices,
            &mut rows,
            &0u32,
            &width,
            &1u32
        );
        let dest = self
            .input
            .as_mut_slice()?
            .get_mut(..elements)
            .context("CPU expert input buffer")?;
        device.stream.memcpy_dtoh(&rows, dest)?;
        self.input_downloaded = Some(device.stream.record_event(None)?);
        Ok(elements)
    }
}

impl Drop for ExpertBuffers {
    fn drop(&mut self) {
        // A failed visit can unwind after queuing a compact download but before
        // consuming it. The pinned prefix passed to CUDA has no tracked event.
        if let Some(event) = &self.input_downloaded
            && let Err(error) = event.synchronize()
        {
            eprintln!("warning: could not finish CPU expert input download: {error}");
        }
    }
}

/// Everything a token carries through the forward pass: completed block outputs and
/// the partial stream, plus the message bank and saved prelude during passes 1 and
/// later.
struct Carry {
    cur: Hidden,
    blocks: Vec<Hidden>,
    stack: Vector,
    prelude: Option<(Hidden, usize)>,
    bank: Vec<Hidden>,
    bank_stack: Option<Vector>,
    first_pass: Option<Vec<Hidden>>,
}

/// One prefill chunk while its visits run.
struct ChunkRun {
    chunk: Chunk,
    position: usize,
    rows: Logits,
    carry: Carry,
    /// Index into the stage's `expert_buffers`, checked out until the chunk ends.
    buffer_set: usize,
    trace: Option<Vec<Vec<Vec<f32>>>>,
    recorded: Option<Vec<Vec<usize>>>,
    taps: Vec<usize>,
    features: Option<Vector>,
    buffers: ExpertBuffers,
    handoff: Option<Handoff>,
    prefill: Option<PrefillProgress>,
}

enum ExpertInput {
    Local(Vector),
    Streamed(Arc<Vector>),
}

impl AsRef<Vector> for ExpertInput {
    fn as_ref(&self) -> &Vector {
        match self {
            Self::Local(input) => input,
            Self::Streamed(input) => input,
        }
    }
}

/// A visit between its dense phase and its post phase.
struct Handoff {
    /// The MoE input on the device, for cache hits.
    mlp: ExpertInput,
    downloaded: Option<CudaEvent>,
    /// The fast decode path keeps the chosen IDs and scales in VRAM.
    device_routes: Option<(CudaSlice<u32>, Vector)>,
    events: VisitEvents,
    admissions: Vec<Admission>,
    hits: bool,
    input_elements: usize,
    expert_begin: Instant,
}

/// Copies `rows` into the drafter's buffer if the drafter taps visit `tap`.
fn capture(
    device: &Device,
    taps: &[usize],
    tap: usize,
    rows: &Vector,
    features: &mut Option<Vector>,
    len: usize,
) -> Result<()> {
    if let (Some(features), Some(slot)) = (
        features.as_mut(),
        taps.iter().position(|&visit| visit == tap),
    ) {
        let mut view = features
            .try_slice_mut(slot * len..(slot + 1) * len)
            .context("drafter tap buffer")?;
        device.stream.memcpy_dtod(rows, &mut view)?;
    }
    Ok(())
}

/// A visit's host experts, alongside the uploads of its cache admissions.
fn compute_prefill_experts(
    model: &Model,
    layer: &Layer,
    work: &mut ExpertWork,
    cache: Option<&mut ExpertCache>,
    admissions: Vec<Admission>,
    (buffers, elements): (&ExpertBuffers, usize),
    mut timing: Option<&mut ExpertTiming>,
) -> Result<()> {
    if let Some(event) = &buffers.input_downloaded {
        let begin = Instant::now();
        event.synchronize()?;
        if let Some(timing) = &mut timing {
            timing.download_wait += begin.elapsed().as_secs_f64();
        }
    }
    let inputs = if elements == 0 {
        &[]
    } else {
        buffers
            .input
            .as_slice()?
            .get(..elements)
            .context("CPU expert input rows")?
    };
    compute_experts(model, layer, work, cache, admissions, inputs, timing)
}

fn compute_experts(
    model: &Model,
    layer: &Layer,
    work: &mut ExpertWork,
    cache: Option<&mut ExpertCache>,
    admissions: Vec<Admission>,
    inputs: &[f32],
    timing: Option<&mut ExpertTiming>,
) -> Result<()> {
    let weights = ExpertWeights {
        gate_up: layer.gate_up.expert_rows(model.expert_map())?,
        down: layer.down.expert_rows(model.expert_map())?,
        hidden: layer.expert_width,
        top: layer.experts_used,
    };
    let compute = || work.compute(&model.config, &weights, inputs, timing);
    match cache {
        Some(cache) if !admissions.is_empty() => {
            let (cpu, upload) = rayon::join(compute, || cache.upload_all(model, layer, admissions));
            cpu?;
            upload
        }
        _ => compute(),
    }
}

#[derive(Default)]
struct ExpertTiming {
    download: f64,
    download_wait: f64,
    dispatch: f64,
    projection_span: f64,
    merge_workers: f64,
    upload: f64,
    idle: f64,
    gpu_hits: f64,
    hit_wait: f64,
    /// Host wait per peer device, indexed by CUDA device ordinal.
    peer_hit_wait: Vec<f64>,
}

/// One visit's GPU timestamps, resolved after the forward pass: reading an event's
/// elapsed time waits for it, so resolving each visit at once stalled the host before
/// the next visit and slowed profiled decode by about a quarter.
struct VisitEvents {
    dense_begin: Option<CudaEvent>,
    attention_begin: Option<CudaEvent>,
    attention_end: Option<CudaEvent>,
    transfer_begin: Option<CudaEvent>,
    transfer_end: Option<CudaEvent>,
    hit_begin: Option<CudaEvent>,
    hit_end: Option<CudaEvent>,
    upload_begin: Option<CudaEvent>,
    upload_end: Option<CudaEvent>,
    post_begin: Option<CudaEvent>,
    dense_end: Option<CudaEvent>,
}

#[derive(Default)]
struct Timing {
    enabled: bool,
    pending: Vec<VisitEvents>,
    dense: f64,
    attention: f64,
    transfers: f64,
    expert: f64,
    expert_phases: ExpertTiming,
    tokens: usize,
}

impl Timing {
    fn event(&self, device: &Device) -> Result<Option<CudaEvent>> {
        self.enabled
            .then(|| {
                device
                    .stream
                    .record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))
            })
            .transpose()
            .map_err(Into::into)
    }

    fn resolve(&mut self) -> Result<()> {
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

    fn seconds(start: &Option<CudaEvent>, end: &Option<CudaEvent>) -> Result<f64> {
        match (start, end) {
            (Some(start), Some(end)) => Ok(f64::from(start.elapsed_ms(end)?) / 1000.0),
            _ => Ok(0.0),
        }
    }

    fn sample(&self, device: &Device, lowest_free: &mut usize) -> Result<()> {
        if self.enabled {
            let (free, _) = device.stream.context().mem_get_info()?;
            *lowest_free = (*lowest_free).min(free);
        }
        Ok(())
    }
}

struct Stage {
    // Fields drop in order: drain decode streams before freeing the cache's slots,
    // and keep the pool's devices alive until both are gone.
    decode_hits: Option<DecodeHits>,
    // Drain DMA before dropping the slots with mapped pages and pinned staging.
    peer_attention: PeerAttention,
    /// Indexed by physical layer.
    layers: Vec<LayerWeights>,
    /// Indexed by visit slot.
    slots: Vec<Slot>,
    /// One set per prefill chunk in flight.
    expert_buffers: [Option<ExpertBuffers>; 2],
    expert_work: ExpertWork,
    expert_cache: Option<ExpertCache>,
    initial_free: usize,
    lowest_free: usize,
    pool: Pool,
}

pub struct CudaState<'a> {
    model: &'a Model,
    stage: Stage,
    // The embedding and its norm live on the GPU.
    embedding: Matrix,
    embedding_norm: Vector,
    // The output head, norm and query live on the GPU.
    output: Matrix,
    output_norm: Vector,
    output_query: Vector,
    position: usize,
    context: ContextCapacity<'static>,
    kv_plan: KvPlan,
    placement: Placement,
    kv_bytes_per_token: usize,
    forced_routes: Option<Routes>,
    greedy_logits: Option<Vector>,
    tail_skip: Option<usize>,
    loopcd: Option<f32>,
    recorded_routes: Option<Vec<usize>>,
    cached_decode_steps: usize,
    uncached_stats: CacheStats,
    timing: Timing,
    /// While verifying: the chunk's start position and its convolution inputs.
    pending: Option<(usize, PendingRows)>,
    // The drafter shares the GPU with the dense weights.
    drafter: Option<dspark::Dspark>,
    /// The last chunk's drafter taps (tap-major) and its row count.
    features: Option<(Vector, usize)>,
    checkpoint: Option<Checkpoint>,
}

struct Checkpoint {
    /// None after `reset`: the next sequence overwrites the full-length rows.
    position: Option<usize>,
    stage: StageCheckpoint,
    drafter: Option<(usize, Vec<f32>)>,
    rings_saved: bool,
}

#[derive(Default)]
struct StageCheckpoint {
    /// (slot, keys, values) for each ring shorter than the context limit.
    rings: Vec<(usize, KvHost, KvHost)>,
    /// (slot, history index, history).
    conv: Vec<(usize, usize, PinnedHostSlice<f32>)>,
}

impl Device {
    fn slot(
        &self,
        model: &Model,
        (layer, sliding_rows): (&Layer, usize),
        context: ContextCapacity<'_>,
        format: KvFormat,
        indices: Option<&[u32]>,
        (peers, host): (Vec<PeerSlot>, Option<KvPages>),
    ) -> Result<Slot> {
        // A chunk appends all K/V before attention, so leave room for its
        // future positions without evicting keys needed by its first token.
        let context = if layer.sliding {
            let ring = context.limit.min(sliding_rows);
            ContextCapacity {
                limit: ring,
                page_rows: ring,
                pages: 1,
                rotated: None,
                full_prefill: &[],
            }
        } else {
            context
        };
        let alloc = |len| self.stream.alloc_zeros::<f32>(len);
        let kv = layer.kv_width();
        let past = model.config.kernel - 1;
        let hidden = model.config.width;
        let format = if layer.sliding && format.rotated() {
            KvFormat::F16
        } else {
            format
        };
        // Q8 scales cover 32 consecutive channels of one row.
        ensure!(
            format != KvFormat::Q8 || kv.is_multiple_of(KvFormat::Q8_BLOCK),
            "--kv-format q8_0 needs K/V widths that are multiples of {}, got {kv}",
            KvFormat::Q8_BLOCK
        );
        // Attention reads only positions already written by append_kv.
        Ok(Slot {
            kv: KvPages::planned(self, format, kv, context, indices)?,
            peers,
            host,
            sliding: layer.sliding,
            conv: [
                alloc(kv * past)?,
                alloc(kv * past)?,
                alloc(hidden * past)?,
                alloc(hidden * past)?,
            ],
        })
    }

    fn gather(&self, matrix: &Matrix, ids: &[usize]) -> Result<Vector> {
        let batch = ids.len() as u32;
        let ids = self
            .stream
            .clone_htod(&ids.iter().map(|&id| id as u32).collect::<Vec<_>>())?;
        let mut out = self.buffer(matrix.width as usize * batch as usize)?;
        launch!(
            self,
            embedding,
            grid(matrix.width.div_ceil(THREADS), batch, 0),
            &matrix.data,
            &ids,
            &mut out,
            &matrix.kind,
            &matrix.width,
            &matrix.rows
        );
        Ok(out)
    }

    fn quantize_prefill(&self, input: &CudaView<f32>) -> Result<Q8Activations> {
        const BLOCK: u32 = 32;
        let len = u32::try_from(input.len()).context("prefill activation size exceeds u32")?;
        ensure!(
            len > 0 && len.is_multiple_of(BLOCK),
            "prefill activations need complete blocks of {BLOCK} values"
        );
        let blocks = len / BLOCK;
        let mut codes = self.buffer(len as usize)?;
        let mut scales = self.buffer(blocks as usize)?;
        launch!(
            self,
            quantize_prefill_q8,
            grid(len.div_ceil(THREADS), 1, 0),
            input,
            &mut codes,
            &mut scales,
            &blocks
        );
        Ok(Q8Activations { codes, scales })
    }

    fn project(
        &self,
        matrix: &Matrix,
        input: &Vector,
        (batch, tiled): (u32, bool),
        rows: u32,
        cap: f32,
    ) -> Result<Vector> {
        let mut out = self.buffer(rows as usize * batch as usize)?;
        let blocks = rows.div_ceil(THREADS / 32);
        let tiled_kernel = match matrix.kind {
            KIND_Q8_REPACKED => Some(&self.tiled_q8r),
            KIND_Q5_REPACKED => Some(&self.tiled_q5r),
            KIND_Q4_K => Some(&self.tiled_q4k),
            KIND_Q5_K => Some(&self.tiled_q5k),
            KIND_Q6_K => Some(&self.tiled_q6k),
            KIND_NV4_REPACKED => Some(&self.tiled_nv4r),
            KIND_NL4_REPACKED => Some(&self.tiled_nl4r),
            KIND_IQ2_XXS => Some(&self.tiled_iq2xxs),
            KIND_IQ2_XS => Some(&self.tiled_iq2xs),
            KIND_IQ2_S => Some(&self.tiled_iq2s),
            KIND_IQ3_XXS => Some(&self.tiled_iq3xxs),
            KIND_MX8_REPACKED => Some(&self.tiled_mx8r),
            _ => None,
        }
        .filter(|_| tiled && batch >= TILED_MIN_BATCH && matrix.width.is_multiple_of(32));
        if let Some(kernel) = tiled_kernel {
            let config = LaunchConfig {
                grid_dim: (rows.div_ceil(TILE_ROWS), batch.div_ceil(TILE_TOKENS), 1),
                block_dim: (TILE_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            let dp4a_kernel = match matrix.kind {
                KIND_Q8_REPACKED => Some(&self.tiled_q8r_dp4a),
                KIND_Q4_K => Some(&self.tiled_q4k_dp4a),
                KIND_Q5_K => Some(&self.tiled_q5k_dp4a),
                KIND_Q6_K => Some(&self.tiled_q6k_dp4a),
                _ => None,
            };
            if let Some(kernel) =
                dp4a_kernel.filter(|_| self.prefill_activations == PrefillActivations::Q8)
            {
                let Q8Activations { codes, scales } = self.quantize_prefill(&input.as_view())?;
                let mut args = self.stream.launch_builder(kernel);
                args.arg(&matrix.data)
                    .arg(&codes)
                    .arg(&scales)
                    .arg(&mut out)
                    .arg(&matrix.width)
                    .arg(&matrix.rows)
                    .arg(&rows)
                    .arg(&batch)
                    .arg(&cap);
                // SAFETY: matches the dp4a kernels' signature. There is one code
                // per input value, one scale per 32 values, and `rows` outputs per token.
                unsafe { args.launch(config) }.context("tiled dp4a projection")?;
                return Ok(out);
            }
            let mut args = self.stream.launch_builder(kernel);
            args.arg(&matrix.data)
                .arg(input)
                .arg(&mut out)
                .arg(&matrix.width)
                .arg(&matrix.rows)
                .arg(&rows)
                .arg(&batch)
                .arg(&cap);
            // SAFETY: matches the tiled kernels' signature, with live buffers sized
            // for `rows` outputs per token and width % 32 == 0.
            unsafe { args.launch(config) }.context("tiled projection")?;
            return Ok(out);
        }
        let specialized = match matrix.kind {
            KIND_Q8_REPACKED => Some((&self.matvec_q8r, &self.matbatch_q8r)),
            KIND_Q5_REPACKED => Some((&self.matvec_q5r, &self.matbatch_q5r)),
            KIND_Q4_K => Some((&self.matvec_q4k, &self.matbatch_q4k)),
            KIND_Q5_K => Some((&self.matvec_q5k, &self.matbatch_q5k)),
            KIND_Q6_K => Some((&self.matvec_q6k, &self.matbatch_q6k)),
            KIND_NV4_REPACKED => Some((&self.matvec_nv4r, &self.matbatch_nv4r)),
            KIND_NL4_REPACKED => Some((&self.matvec_nl4r, &self.matbatch_nl4r)),
            KIND_IQ2_XXS => Some((&self.matvec_iq2xxs, &self.matbatch_iq2xxs)),
            KIND_IQ2_XS => Some((&self.matvec_iq2xs, &self.matbatch_iq2xs)),
            KIND_IQ2_S => Some((&self.matvec_iq2s, &self.matbatch_iq2s)),
            KIND_IQ3_XXS => Some((&self.matvec_iq3xxs, &self.matbatch_iq3xxs)),
            KIND_MX8_REPACKED => Some((&self.matvec_mx8r, &self.matbatch_mx8r)),
            _ => None,
        };
        if let Some((single, batched)) = specialized {
            // The batched Q8_0 kernel gives each warp two rows and reuses each input
            // load across them, so its blocks cover 8 rows instead of 4.
            let (kernel, tile, row_blocks) = if batch == 1 {
                (single, 1, blocks)
            } else if matrix.kind == KIND_Q8_REPACKED {
                (batched, 4, rows.div_ceil((THREADS / 32) * 2))
            } else {
                (batched, 4, blocks)
            };
            let mut args = self.stream.launch_builder(kernel);
            args.arg(&matrix.data)
                .arg(input)
                .arg(&mut out)
                .arg(&matrix.width)
                .arg(&matrix.rows)
                .arg(&rows)
                .arg(&batch)
                .arg(&cap);
            // SAFETY: matches the shared signature of the specialized projection kernels,
            // with live buffers sized for `rows` outputs per token.
            unsafe { args.launch(grid(row_blocks, batch.div_ceil(tile), 0)) }
                .context("specialized projection")?;
        } else if matrix.kind <= 2 && rows <= WIDE_ROWS {
            // Prefill blocks take WIDE_ROW_TILE rows (`matbatch_wide_tiles`, bit-identical).
            let (kernel, row_tile) = if batch == 1 {
                (&self.matvec_wide, 1)
            } else {
                (&self.matbatch_wide_tiles, WIDE_ROW_TILE)
            };
            let tile = if batch == 1 { 1 } else { 4 };
            let mut args = self.stream.launch_builder(kernel);
            args.arg(&matrix.data)
                .arg(input)
                .arg(&mut out)
                .arg(&matrix.kind)
                .arg(&matrix.width)
                .arg(&rows)
                .arg(&batch)
                .arg(&cap);
            // SAFETY: matches the CUDA signature of matvec_wide and matbatch_wide_tiles, with
            // live buffers sized for `rows` outputs per token.
            // 512 threads: a block reads a whole 2,304- or 4,608-column row, and with 128
            // threads too few loads were in flight (11.6 us for the controllers' 64 rows).
            let config = LaunchConfig {
                grid_dim: (rows.div_ceil(row_tile), batch.div_ceil(tile), 1),
                block_dim: (WIDE_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe { args.launch(config) }.context("matvec_wide")?;
        } else if matrix.kind == KIND_F32_COLUMNS {
            ensure!(cap == 0.0, "column-major matrices take no soft cap");
            if batch == 1 {
                launch!(
                    self,
                    matvec_columns,
                    grid(rows.div_ceil(THREADS), 1, 0),
                    &matrix.data,
                    input,
                    &mut out,
                    &matrix.width,
                    &rows
                );
            } else {
                launch!(
                    self,
                    matbatch_columns,
                    grid(rows.div_ceil(THREADS), batch.div_ceil(COLUMNS_TILE), 0),
                    &matrix.data,
                    input,
                    &mut out,
                    &matrix.width,
                    &rows,
                    &batch
                );
            }
        } else if batch == 1 {
            launch!(
                self,
                matvec,
                grid(blocks, 1, 0),
                &matrix.data,
                input,
                &mut out,
                &matrix.kind,
                &matrix.width,
                &rows,
                &batch,
                &cap
            );
        } else {
            launch!(
                self,
                matbatch,
                grid(blocks, batch.div_ceil(4), 0),
                &matrix.data,
                input,
                &mut out,
                &matrix.kind,
                &matrix.width,
                &rows,
                &batch,
                &cap
            );
        }
        Ok(out)
    }

    /// Grouped projection for all cached experts of one visit (`ExpertTask` in the
    /// kernels): `tasks` holds two words per expert, `packed` input rows in total, at
    /// most `widest` per expert. Each expert's rows match a `project` call on its slot.
    /// `tiled` selects the tiled kernels, for tasks of at least `TILED_MIN_BATCH` rows.
    #[allow(clippy::too_many_arguments)]
    fn experts(
        &self,
        kind: u32,
        tasks: &CudaView<u64>,
        input: &CudaView<f32>,
        out: &mut Vector,
        (width, rows): (u32, u32),
        (widest, experts): (u32, u32),
        (tiled, shared_input): (bool, bool),
    ) -> Result<()> {
        if experts == 0 {
            return Ok(());
        }
        let (single, batched, tiled_kernel) = match kind {
            KIND_Q8_REPACKED => (
                if shared_input {
                    &self.experts_shared_q8r
                } else {
                    &self.experts_q8r
                },
                &self.experts_batch_q8r,
                &self.experts_tiled_q8r,
            ),
            KIND_NV4_REPACKED => (
                if shared_input {
                    &self.experts_shared_nv4r
                } else {
                    &self.experts_nv4r
                },
                &self.experts_batch_nv4r,
                &self.experts_tiled_nv4r,
            ),
            KIND_NL4_REPACKED => (
                if shared_input {
                    &self.experts_shared_nl4r
                } else {
                    &self.experts_nl4r
                },
                &self.experts_batch_nl4r,
                &self.experts_tiled_nl4r,
            ),
            KIND_IQ2_XXS => (
                if shared_input {
                    &self.experts_shared_iq2xxs
                } else {
                    &self.experts_iq2xxs
                },
                &self.experts_batch_iq2xxs,
                &self.experts_tiled_iq2xxs,
            ),
            KIND_IQ2_XS => (
                if shared_input {
                    &self.experts_shared_iq2xs
                } else {
                    &self.experts_iq2xs
                },
                &self.experts_batch_iq2xs,
                &self.experts_tiled_iq2xs,
            ),
            KIND_IQ2_S => (
                if shared_input {
                    &self.experts_shared_iq2s
                } else {
                    &self.experts_iq2s
                },
                &self.experts_batch_iq2s,
                &self.experts_tiled_iq2s,
            ),
            KIND_IQ3_XXS => (
                if shared_input {
                    &self.experts_shared_iq3xxs
                } else {
                    &self.experts_iq3xxs
                },
                &self.experts_batch_iq3xxs,
                &self.experts_tiled_iq3xxs,
            ),
            KIND_Q5_K => (
                if shared_input {
                    &self.experts_shared_q5k
                } else {
                    &self.experts_q5k
                },
                &self.experts_batch_q5k,
                &self.experts_tiled_q5k,
            ),
            KIND_MX8_REPACKED => (
                if shared_input {
                    &self.experts_shared_mx8r
                } else {
                    &self.experts_mx8r
                },
                &self.experts_batch_mx8r,
                &self.experts_tiled_mx8r,
            ),
            _ => bail!("cached experts must use a repacked format"),
        };
        let (kernel, config) = if tiled {
            ensure!(
                width.is_multiple_of(32),
                "tiled experts need width % 32 == 0"
            );
            let config = LaunchConfig {
                grid_dim: (
                    rows.div_ceil(TILE_ROWS),
                    widest.div_ceil(TILE_TOKENS),
                    experts,
                ),
                block_dim: (TILE_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            (tiled_kernel, config)
        } else {
            let (kernel, tile) = if widest == 1 {
                (single, 1)
            } else {
                (batched, 4)
            };
            let config = LaunchConfig {
                grid_dim: (rows.div_ceil(THREADS / 32), widest.div_ceil(tile), experts),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            (kernel, config)
        };
        if tiled && self.prefill_activations == PrefillActivations::Q8 {
            let dp4a = match kind {
                KIND_Q8_REPACKED => Some(&self.experts_tiled_q8r_dp4a),
                KIND_NV4_REPACKED => Some(&self.experts_tiled_nv4r_dp4a),
                KIND_IQ2_XXS => Some(&self.experts_tiled_iq2xxs_dp4a),
                KIND_IQ2_XS => Some(&self.experts_tiled_iq2xs_dp4a),
                KIND_IQ2_S => Some(&self.experts_tiled_iq2s_dp4a),
                KIND_IQ3_XXS => Some(&self.experts_tiled_iq3xxs_dp4a),
                KIND_Q5_K => Some(&self.experts_tiled_q5k_dp4a),
                _ => None,
            };
            if let Some(kernel) = dp4a {
                let Q8Activations { codes, scales } = self.quantize_prefill(input)?;
                let mut args = self.stream.launch_builder(kernel);
                args.arg(tasks)
                    .arg(&codes)
                    .arg(&scales)
                    .arg(out)
                    .arg(&width)
                    .arg(&rows);
                // SAFETY: same task and output layout as the FP32 launch below. The
                // quantized input keeps the packed row order with one scale per 32 codes.
                unsafe { args.launch(config) }.context("grouped dp4a expert projection")?;
                return Ok(());
            }
        }
        let mut args = self.stream.launch_builder(kernel);
        args.arg(tasks).arg(input).arg(out).arg(&width).arg(&rows);
        // SAFETY: matches the grouped kernels' signature. Every task points at a live
        // slot of this format holding `rows` rows of `width`, and its run of packed rows
        // lies inside `out`. The input rows are packed the same way unless a one-token
        // visit supplies one shared row to all experts.
        unsafe { args.launch(config) }.context("grouped expert projection")?;
        Ok(())
    }

    fn mat(&self, matrix: &Matrix, input: &Vector, batch: (u32, bool)) -> Result<Vector> {
        self.project(matrix, input, batch, matrix.rows, 0.0)
    }

    /// Projects one input through several matrices. Repacked matrices of one format and width
    /// share a launch: about half of a decode visit's projections are small (sinks 24
    /// rows, dynamic convolution 32, relative 384), and a launch costs about 6 us however
    /// little it reads. Outputs are bit-identical to `mat`.
    fn mats(
        &self,
        matrices: &[&Matrix],
        input: &Vector,
        (batch, tiled): (u32, bool),
    ) -> Result<Vec<Vector>> {
        let shared = matrices.first().filter(|first| {
            matrices.len() <= MAX_PROJECTIONS
                && matches!(first.kind, KIND_Q8_REPACKED | KIND_Q5_REPACKED)
                && matrices
                    .iter()
                    .all(|matrix| matrix.kind == first.kind && matrix.width == first.width)
        });
        let Some(first) = shared else {
            return matrices
                .iter()
                .map(|matrix| self.mat(matrix, input, (batch, tiled)))
                .collect();
        };
        let mut outputs = matrices
            .iter()
            .map(|matrix| self.buffer(matrix.rows as usize * batch as usize))
            .collect::<Result<Vec<Vector>>>()?;
        let mut projections = Projections::default();
        let mut most_rows = 0;
        for (index, (matrix, output)) in matrices.iter().zip(&mut outputs).enumerate() {
            // Event tracking is off (`Device::new`), so the guards record nothing and
            // the stream order alone orders these buffers.
            projections.weights[index] = matrix.data.device_ptr(&self.stream).0;
            projections.out[index] = output.device_ptr_mut(&self.stream).0;
            projections.stored[index] = matrix.rows;
            most_rows = most_rows.max(matrix.rows);
        }
        let tiled = tiled
            && batch >= TILED_MIN_BATCH
            && matrices.iter().all(|m| m.width.is_multiple_of(32));
        let q5 = first.kind == KIND_Q5_REPACKED;
        let (kernel, tile) = match (q5, tiled, batch == 1) {
            (false, true, _) => (&self.tiled_multi_q8r, TILE_TOKENS),
            (true, true, _) => (&self.tiled_multi_q5r, TILE_TOKENS),
            (false, false, true) => (&self.matvec_multi_q8r, 1),
            (true, false, true) => (&self.matvec_multi_q5r, 1),
            (false, false, false) => (&self.matbatch_multi_q8r, 4),
            (true, false, false) => (&self.matbatch_multi_q5r, 4),
        };
        let width = first.width;
        let (row_blocks, threads) = if tiled {
            (most_rows.div_ceil(TILE_ROWS), TILE_THREADS)
        } else if batch == 1 || q5 {
            (most_rows.div_ceil(THREADS / 32), THREADS)
        } else {
            // `matbatch_multi_q8r` gives each warp two rows and reuses the input loads.
            (most_rows.div_ceil((THREADS / 32) * 2), THREADS)
        };
        let config = LaunchConfig {
            grid_dim: (row_blocks, batch.div_ceil(tile), matrices.len() as u32),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        if tiled && !q5 && self.prefill_activations == PrefillActivations::Q8 {
            let Q8Activations { codes, scales } = self.quantize_prefill(&input.as_view())?;
            launch!(
                self,
                tiled_multi_q8r_dp4a,
                config,
                &projections,
                &codes,
                &scales,
                &width,
                &batch
            );
            return Ok(outputs);
        }
        let mut args = self.stream.launch_builder(kernel);
        args.arg(&projections).arg(input).arg(&width).arg(&batch);
        // SAFETY: matches `Projections` and the multi-projection kernels; every pointer
        // is a live matrix or an output sized for its rows times `batch`.
        unsafe { args.launch(config) }.context("multi-matrix projection")?;
        Ok(outputs)
    }

    fn norm(
        &self,
        input: &Vector,
        weight: Option<&Vector>,
        shape: (u32, u32),
        epsilon: f32,
    ) -> Result<Vector> {
        self.normalize(input, weight, shape, (epsilon, 0.0), (1.0, 0.0, 0))
    }

    fn normalize(
        &self,
        input: &Vector,
        weight: Option<&Vector>,
        (width, batch): (u32, u32),
        (epsilon, limit): (f32, f32),
        (floor, alpha, pos): (f32, f32, u32),
    ) -> Result<Vector> {
        let mut out = self.buffer(input.len())?;
        let heads = input.len() as u32 / (width * batch);
        let has_weight = u32::from(weight.is_some());
        let clip = u32::from(limit > 0.0);
        // One block per head; a single-head row is a full hidden row, so it gets the
        // wide block. This changes that row's reduction order, within the gates.
        let config = if heads == 1 {
            LaunchConfig {
                grid_dim: (1, batch, 1),
                block_dim: (MIX_THREADS, 1, 1),
                shared_mem_bytes: 0,
            }
        } else {
            grid(heads, batch, 0)
        };
        launch!(
            self,
            normalize,
            config,
            input,
            weight.unwrap_or(input),
            &mut out,
            &width,
            &heads,
            &has_weight,
            &clip,
            &epsilon,
            &limit,
            &floor,
            &alpha,
            &pos
        );
        Ok(out)
    }

    /// Packs `blocks` oldest first, the layout `Sources` reads newest first.
    fn pack(&self, blocks: &[Hidden], len: usize) -> Result<Vector> {
        let mut packed = self.buffer(len * blocks.len().max(1))?;
        for (index, block) in blocks.iter().enumerate() {
            let mut view = packed
                .try_slice_mut(index * len..(index + 1) * len)
                .context("invalid mix source")?;
            self.stream.memcpy_dtod(block.as_ref(), &mut view)?;
        }
        Ok(packed)
    }

    fn mix(
        &self,
        sources: Sources<'_>,
        query: (&Vector, usize),
        width: u32,
        batch: u32,
    ) -> Result<Vector> {
        let len = width as usize * batch as usize;
        let blocks = sources.blocks as u32;
        let count = blocks + u32::from(sources.partial.is_some());
        ensure!(
            sources.stack.len() >= sources.blocks * len,
            "mix block stack is too small"
        );
        // Without a partial sum the kernels never read it; any live buffer will do.
        let partial = sources.partial.unwrap_or(sources.stack);
        let start = query.1 * width as usize;
        let query = query
            .0
            .try_slice(start..start + width as usize)
            .context("missing query row")?;
        let mut scores: Vector = self.buffer(2 * count as usize * batch as usize)?;
        launch!(
            self,
            mix_scores,
            LaunchConfig {
                grid_dim: (batch, count, 1),
                block_dim: (MIX_THREADS, 1, 1),
                shared_mem_bytes: 0,
            },
            sources.stack,
            partial,
            &query,
            &mut scores,
            &width,
            &batch,
            &blocks,
            &count
        );
        let mut out = self.buffer(len)?;
        launch!(
            self,
            mix_blend,
            LaunchConfig {
                grid_dim: (width.div_ceil(THREADS), batch, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 2 * count * 4,
            },
            sources.stack,
            partial,
            &scores,
            &mut out,
            &width,
            &batch,
            &blocks,
            &count
        );
        Ok(out)
    }

    fn control(
        &self,
        dest: &Vector,
        message: &Vector,
        controller: &Controller,
        batch: u32,
    ) -> Result<Vector> {
        let len = dest.len();
        let width = (len / batch as usize) as u32;
        let mut pair = self.buffer(len * 2)?;
        launch!(
            self,
            controller_pair,
            LaunchConfig {
                grid_dim: (batch, 2, 1),
                block_dim: (MIX_THREADS, 1, 1),
                shared_mem_bytes: 0,
            },
            dest,
            message,
            &mut pair,
            &width
        );
        let hidden = self.mat(&controller.down, &pair, (batch, false))?;
        let gain_forget = self.mat(&controller.gain_forget, &hidden, (batch, false))?;
        let mut out = self.buffer(len)?;
        launch!(
            self,
            blend,
            grid((len as u32).div_ceil(THREADS), 1, 0),
            dest,
            message,
            &gain_forget,
            &mut out,
            &width,
            &len
        );
        Ok(out)
    }

    fn conv(
        &self,
        input: &Vector,
        weights: &Vector,
        history: &mut Vector,
        dynamic: Option<(&Vector, u32)>,
        chunk: Chunk,
        kernel: u32,
    ) -> Result<Vector> {
        let mut out = self.buffer(input.len())?;
        let channels = (input.len() / chunk.batch as usize) as u32;
        let (taps, head_width) = dynamic.unwrap_or((input, 0));
        let keep = u32::from(chunk.keep_history);
        launch!(
            self,
            convolve,
            grid(channels.div_ceil(THREADS), 1, 0),
            input,
            weights,
            taps,
            history,
            &mut out,
            &channels,
            &kernel,
            &head_width,
            &chunk.position,
            &chunk.batch,
            &keep
        );
        Ok(out)
    }

    fn copy(&self, vector: &Vector) -> Result<Vector> {
        let mut out = self.buffer(vector.len())?;
        self.stream.memcpy_dtod(vector, &mut out)?;
        Ok(out)
    }

    /// Appends `rows` of K and V at `position`, converting to the cache's stored type.
    fn append_kv(
        &self,
        k: &Vector,
        v: &Vector,
        kv: &KvPages,
        (position, rows): (u32, u32),
    ) -> Result<()> {
        self.append_rows([k, v], kv, (position, rows), 0, u32::MAX)
    }

    fn append_span(
        &self,
        k: &Vector,
        v: &Vector,
        kv: &KvPages,
        chunk: Chunk,
        rows: std::ops::Range<u32>,
        local: u32,
    ) -> Result<()> {
        self.append_rows(
            [k, v],
            kv,
            (chunk.position + rows.start, rows.end - rows.start),
            rows.start,
            local,
        )
    }

    fn append_rows(
        &self,
        [k, v]: [&Vector; 2],
        kv: &KvPages,
        (position, rows): (u32, u32),
        source_row: u32,
        local: u32,
    ) -> Result<()> {
        let width = kv.width as u32;
        if let Some((head_width, _)) = &kv.rotated {
            let dispatch = kv.rotated_dispatch(self)?;
            let mut dims = grid(width / head_width, rows, 2 * head_width * 4);
            dims.block_dim.0 = *head_width;
            launch!(
                dispatch,
                append_rotated,
                dims,
                k,
                v,
                &kv.table,
                &kv.page_rows,
                &kv.capacity,
                &kv.index_address,
                &width,
                &position,
                &source_row,
                &local,
                head_width
            );
            return Ok(());
        }
        // THREADS is whole warps and Q8 widths are whole blocks, so each warp of
        // append_kv_q8 quantizes one block.
        launch_kv!(
            self,
            [append_kv, append_kv_f16, append_kv_q8],
            grid(width.div_ceil(THREADS), rows, 0),
            [k, v],
            kv,
            [&width, &position, &source_row, &local]
        );
        Ok(())
    }

    fn rotate_q4(&self, input: &Vector, kv: &KvPages, heads: u32, batch: u32) -> Result<Vector> {
        let (width, _) = kv
            .rotated
            .as_ref()
            .context("missing rotated K/V head width")?;
        let dispatch = kv.rotated_dispatch(self)?;
        let mut dims = grid(heads, batch, 4 * width);
        dims.block_dim.0 = *width;
        let mut out = self.buffer(input.len())?;
        launch!(dispatch, rotate_q4, dims, input, &mut out, width);
        Ok(out)
    }

    /// Attention for `batch` queries at `position`. `inputs` are q, relative, sinks and
    /// the relative bias table; `shape` is (head width, heads, KV heads, relative width,
    /// extent, window).
    fn attend(
        &self,
        inputs: [&Vector; 4],
        kv: &KvPages,
        shape: [u32; 6],
        (position, batch, sliding): (u32, u32, bool),
    ) -> Result<Vector> {
        let pages = if sliding {
            1
        } else {
            (position + batch).div_ceil(kv.page_rows)
        };
        let mut partial = self.buffer::<f32>(partial_page_len(shape, batch) * pages as usize)?;
        self.attend_partials(inputs, kv, shape, (position, batch, sliding), &mut partial)?;
        let [q, ..] = inputs;
        self.merge_partials(q, shape, batch, pages, &partial)
    }

    fn attend_partials(
        &self,
        inputs: [&Vector; 4],
        kv: &KvPages,
        shape: [u32; 6],
        (position, batch, sliding): (u32, u32, bool),
        partial: &mut Vector,
    ) -> Result<()> {
        let [q, relative, sinks, table] = inputs;
        let [width, heads, kv_heads, rel_width, extent, window] = shape;
        let group = heads / kv_heads;
        let end = position + batch;
        let pages = if sliding { 1 } else { kv.active(end) };
        if batch > SPLIT_BATCH
            && width == THREADS
            && rel_width == TILED_RELATIVE
            && group <= TILED_QUERIES
        {
            // A prefill chunk: tile queries so each key and value row is read once per
            // block instead of once per (token, head). Full-attention visits use twice
            // the warps and rows per block: their tiles start at page boundaries, so
            // every query sees the same tiles in the same order. A ring's tiles start
            // at the block's lowest key, so sliding visits keep the 128-thread shape.
            let scale = if sliding { 1 } else { 2 };
            let tokens = scale * TILED_QUERIES / group;
            let mut grid = grid(kv_heads, batch.div_ceil(tokens), 0);
            grid.grid_dim.2 = pages;
            grid.block_dim.0 = scale * THREADS;
            if sliding {
                launch_kv!(
                    self,
                    [
                        attend_tiled,
                        attend_tiled_f16,
                        attend_tiled_q8,
                        attend_tiled_rotated
                    ],
                    grid,
                    [q, relative, sinks, table],
                    kv,
                    [
                        partial, &width, &heads, &kv_heads, &rel_width, &extent, &window,
                        &position, &batch, &tokens, &1u32,
                    ]
                );
            } else {
                let kernel = kv
                    .rotated
                    .as_ref()
                    .map(|(_, kernels)| &kernels.attend_tiled_full_rotated)
                    .or(kv.full_prefill.as_ref())
                    .context("missing full-attention prefill kernel on page device")?;
                let blocks = grid.grid_dim.1;
                let mut first_block = 0;
                while first_block < blocks {
                    // Use the last query's exclusive key end for every query in this
                    // launch, even when the device owns only some of those pages.
                    let first_token = first_block * tokens;
                    let next_block = (first_block + 1..=blocks)
                        .take_while(|&block| {
                            let end_token = block.saturating_mul(tokens).min(batch);
                            u64::from(end_token - first_token) * u64::from(position + end_token)
                                <= FULL_PREFILL_PAIR_BUDGET
                        })
                        .last()
                        .context("one full-attention query block exceeds the launch budget")?;
                    grid.grid_dim.1 = next_block - first_block;
                    let mut args = self.stream.launch_builder(kernel);
                    args.arg(q)
                        .arg(relative)
                        .arg(sinks)
                        .arg(table)
                        .arg(&kv.table)
                        .arg(&kv.page_rows)
                        .arg(&kv.capacity)
                        .arg(&kv.index_address)
                        .arg(&mut *partial)
                        .arg(&width)
                        .arg(&heads)
                        .arg(&kv_heads)
                        .arg(&rel_width)
                        .arg(&extent)
                        .arg(&window)
                        .arg(&position)
                        .arg(&batch)
                        .arg(&tokens)
                        .arg(&first_block);
                    // SAFETY: Arguments match the full-attention CUDA signature. The
                    // blocks write disjoint query rows in the original partial buffer.
                    unsafe { args.launch(grid) }.context("attend_tiled_full")?;
                    first_block = next_block;
                }
            }
        } else {
            // Larger chunks already fill the GPU with query heads. Keep the fallback
            // block as wide as the window for a ring or one full page otherwise.
            let split = if batch <= SPLIT_BATCH {
                ATTEND_SPLIT
            } else if sliding {
                window
            } else {
                kv.page_rows
            };
            let gqa = width == THREADS
                && rel_width <= ATTEND_RELATIVE
                && split <= ATTEND_SPLIT
                && heads % kv_heads == 0
                && group <= ATTEND_GROUP;
            let first_block = if sliding {
                (position + 1).saturating_sub(window) / split
            } else {
                0
            };
            let total_blocks = if let Some(&last) = kv.active_indices(end).last() {
                // Every earlier local page has a full set of blocks, but the last
                // local page is short only if it is also the last global page seen.
                let last_rows = (end - last * kv.page_rows).min(kv.page_rows);
                (pages - 1) * (kv.page_rows / split) + last_rows.div_ceil(split)
            } else {
                end.div_ceil(split) - first_block
            };
            let blocks_per_page = if sliding {
                total_blocks
            } else {
                kv.page_rows / split
            };
            let mut blocks =
                self.buffer::<f32>(partial_page_len(shape, batch) * total_blocks as usize)?;
            let mut dims = grid(if gqa { kv_heads } else { heads }, batch, 0);
            dims.grid_dim.2 = total_blocks;
            if gqa {
                // One block per KV head serves the whole GQA group.
                launch_kv!(
                    self,
                    [
                        attend_split,
                        attend_split_f16,
                        attend_split_q8,
                        attend_split_rotated
                    ],
                    dims,
                    [q, relative, sinks, table],
                    kv,
                    [
                        &mut blocks,
                        &width,
                        &heads,
                        &kv_heads,
                        &rel_width,
                        &extent,
                        &window,
                        &position,
                        &split,
                        &first_block,
                    ]
                );
            } else {
                launch_kv!(
                    self,
                    [attend, attend_f16, attend_q8, attend_rotated],
                    dims,
                    [q, relative, sinks, table],
                    kv,
                    [
                        &mut blocks,
                        &width,
                        &heads,
                        &kv_heads,
                        &rel_width,
                        &extent,
                        &window,
                        &position,
                        &split,
                        &first_block,
                    ]
                );
            }
            let mut page_grid = grid(heads, batch, blocks_per_page.min(total_blocks) * 4);
            page_grid.grid_dim.2 = pages;
            launch!(
                self,
                attend_page,
                page_grid,
                &blocks,
                partial,
                &width,
                &heads,
                &total_blocks,
                &blocks_per_page,
                &kv.index_address
            );
        }
        Ok(())
    }

    fn merge_partials(
        &self,
        q: &Vector,
        shape: [u32; 6],
        batch: u32,
        pages: u32,
        partial: &Vector,
    ) -> Result<Vector> {
        let [width, heads, ..] = shape;
        let mut out = self.buffer(q.len())?;
        launch!(
            self,
            attend_merge,
            grid(heads, batch, 0),
            partial,
            &mut out,
            &width,
            &heads,
            &pages
        );
        Ok(out)
    }

    fn pointwise(&self, left: &Vector, right: &Vector, gate: bool) -> Result<Vector> {
        let len = left.len();
        let mut out = self.buffer(len)?;
        let dims = grid((len as u32).div_ceil(THREADS), 1, 0);
        if gate {
            launch!(self, gate, dims, left, right, &mut out, &len);
        } else {
            launch!(self, add, dims, left, right, &mut out, &len);
        }
        Ok(out)
    }

    fn routes(
        &self,
        logits: &Vector,
        bias: Option<&Vector>,
        forced: Option<&CudaSlice<u32>>,
        (experts, top, batch): (u32, u32, u32),
        scale: f32,
    ) -> Result<(CudaSlice<u32>, Vector)> {
        // `route_top` in the kernel.
        ensure!(
            top <= 64,
            "at most 64 experts per token are supported on CUDA"
        );
        let len = top as usize * batch as usize;
        let mut chosen = self.buffer(len)?;
        let mut weights = self.buffer(len)?;
        let unused = self.buffer::<u32>(1)?;
        let has_bias = u32::from(bias.is_some());
        let has_forced = u32::from(forced.is_some());
        launch!(
            self,
            route,
            grid(batch, 1, experts * 8),
            logits,
            bias.unwrap_or(logits),
            forced.unwrap_or(&unused),
            &mut chosen,
            &mut weights,
            &experts,
            &top,
            &has_bias,
            &has_forced,
            &scale
        );
        Ok((chosen, weights))
    }
}

fn partial_page_len([width, heads, ..]: [u32; 6], batch: u32) -> usize {
    batch as usize * heads as usize * (width as usize + 2)
}

fn validate_expert_memory(
    plan: &KvPlan,
    initial_pages: usize,
    bytes_per_token: usize,
    bases: &[usize],
    loans: &[usize],
) -> Result<bool> {
    ensure!(
        !bases.is_empty() && bases.len() == loans.len(),
        "expert cache budgets and K/V loans must match the CUDA device count"
    );
    let enabled = bases.iter().chain(loans).any(|&bytes| bytes != 0);
    if enabled {
        ensure!(
            plan.bytes_from_page(initial_pages, bases.len(), bytes_per_token)? == loans,
            "expert K/V loans must match the unallocated pages on each CUDA device"
        );
    }
    Ok(enabled)
}

impl<'a> CudaState<'a> {
    pub fn check_expert_formats(model: &Model) -> Result<()> {
        for (index, layer) in model.layers.iter().enumerate() {
            let (gate_up, down) = (layer.gate_up.shape().0, layer.down.shape().0);
            ensure!(
                weights::expert_kind(gate_up).is_some() && weights::expert_kind(down).is_some(),
                "layer {index} expert weights (gate/up {gate_up:?}, down {down:?}) are not \
                 supported by the CUDA backend"
            );
        }
        Ok(())
    }

    pub fn host_memory() -> Result<(u64, u64, u64)> {
        let memory = host_memory::HostMemory::read()?;
        Ok((memory.total, memory.available, host_memory::HEADROOM))
    }

    /// Host pages have first claim on RAM not needed for the model and headroom.
    pub fn host_kv_device(model: &Model) -> Result<KvDevice> {
        let memory = host_memory::HostMemory::read()?;
        Ok(KvDevice {
            available_bytes: usize::try_from(host_memory::pin_budget(
                memory,
                model.gguf_file_bytes(),
                0,
            ))?,
            // Effective starting estimate for CPU attention, in bytes/sec.
            bandwidth: 10_000_000_000,
        })
    }
    /// Bytes each token of context capacity adds to its page's device: K/V rows in the
    /// full-attention slots, stored in `format`. Sliding-window rings stop growing at
    /// the window and belong to the fixed cost.
    pub fn context_bytes_per_token(model: &Model, format: KvFormat) -> Result<usize> {
        model.context_bytes_per_token(format)
    }

    /// GPU 0 bytes the sliding-window rings take beyond what a 256-token chunk
    /// needs: rings hold `window + PREFILL_CHUNK_MAX - 1` rows so a 2,048-token
    /// prefill chunk fits (#58). Memory planning adds this to the fixed engine cost.
    pub fn large_chunk_ring_bytes(model: &Model, format: KvFormat) -> Result<usize> {
        let format = if format.rotated() {
            KvFormat::F16
        } else {
            format
        };
        let row: usize = model
            .schedule
            .physical_by_slot()
            .iter()
            .map(|&layer| {
                let layer = model.layers.get(layer).context("invalid slot layer")?;
                Ok(if layer.sliding {
                    2 * format.row_bytes(layer.kv_width())
                } else {
                    0
                })
            })
            .sum::<Result<usize>>()?;
        row.checked_mul(LARGE_CHUNK_GROWTH)
            .context("sliding ring size overflow")
    }

    /// Builds a CUDA state with an F32 K/V cache.
    pub fn new(model: &'a Model, capacity: usize, benchmark: bool) -> Result<Self> {
        Self::with_expert_cache(model, capacity, benchmark, &[])
    }

    /// `expert_cache_mib` holds one expert budget per CUDA device, indexed by ordinal.
    /// A zero budget leaves that device in the CUDA pool without expert slots.
    /// Preallocates all K/V pages on GPU 0 in F32.
    pub fn with_expert_cache(
        model: &'a Model,
        capacity: usize,
        benchmark: bool,
        expert_cache_mib: &[usize],
    ) -> Result<Self> {
        ensure!(
            (1..=model.context_length().min(i32::MAX as usize)).contains(&capacity),
            "invalid CUDA request context limit {capacity}"
        );
        let pages = page_count(capacity, KV_PAGE);
        let mut budgets = expert_cache_mib
            .iter()
            .map(|budget| {
                budget
                    .checked_mul(1024 * 1024)
                    .context("expert cache budget is too large")
            })
            .collect::<Result<Vec<_>>>()?;
        if budgets.is_empty() {
            budgets.push(0);
        }
        let loans = vec![0; budgets.len()];
        Self::with_page_plan(
            model,
            KvPlan::new(capacity, vec![0; pages]),
            pages,
            benchmark,
            (&budgets, &loans),
            KvFormat::F32,
            (AttentionFormat::Q8, PrefillActivations::F32),
        )
    }

    /// Builds a state with the given full-attention placement and initial page count.
    /// `expert_memory` is (base budgets at the limit, loans for unallocated pages),
    /// both in bytes and CUDA ordinal order. Include zero entries for idle devices.
    /// Two all-zero vectors disable expert caching without changing page placement.
    pub fn with_page_plan(
        model: &'a Model,
        plan: KvPlan,
        initial_pages: usize,
        benchmark: bool,
        expert_memory: (&[usize], &[usize]),
        format: KvFormat,
        (attention, prefill_activations): (AttentionFormat, PrefillActivations),
    ) -> Result<Self> {
        Self::check_expert_formats(model)?;
        // `max_past` in the convolution kernels keeps the history ring in registers.
        ensure!(
            model.config.kernel <= 9,
            "the CUDA backend supports convolution kernels of at most 9 taps"
        );
        let config = &model.config;
        let context = ContextCapacity {
            limit: plan.limit,
            page_rows: plan.page_rows,
            pages: initial_pages,
            rotated: None,
            full_prefill: &[],
        };
        ensure!(
            context.page_rows.is_multiple_of(ATTEND_SPLIT as usize)
                && (1..=i32::MAX as usize).contains(&context.page_rows),
            "CUDA K/V page size must be a positive multiple of {ATTEND_SPLIT}"
        );
        ensure!(
            (1..=config.context.min(i32::MAX as usize)).contains(&context.limit)
                && (1..=context.max_pages()).contains(&context.pages),
            "invalid CUDA request context limit {} or initial K/V page count {}",
            context.limit,
            context.pages
        );
        let kv_bytes_per_token = Self::context_bytes_per_token(model, format)?;
        let reserved_host_kv = plan.host_bytes_from_page(initial_pages, kv_bytes_per_token)?;
        // The current attention kernel owns one output channel per thread.
        ensure!(
            model
                .layers
                .iter()
                .all(|layer| layer.head_width <= THREADS as usize),
            "CUDA requires attention head width <= {THREADS}"
        );
        let max_batch_width = (i32::MAX as usize) / PREFILL_CHUNK_MAX;
        ensure!(
            config.width <= max_batch_width
                && config.vocab <= max_batch_width
                && model.layers.iter().all(|layer| [
                    layer.q.rows(),
                    layer.k.rows(),
                    layer.relative.rows(),
                    layer.gate_up.shape().1,
                    layer.down.shape().1,
                    2 * layer.expert_width
                ]
                .into_iter()
                .all(|width| width <= max_batch_width)),
            "model dimensions exceed CUDA batch limits"
        );
        ensure!(
            model.schedule.visits().len() <= 4096,
            "too many visits for CUDA AttnRes scratch"
        );
        let (budgets, loans) = expert_memory;
        let cache_enabled =
            validate_expert_memory(&plan, initial_pages, kv_bytes_per_token, budgets, loans)?;
        let placement = Placement::new(&plan.page_devices, context.max_pages(), budgets.len())?;
        let pool = Pool::new(budgets.len(), prefill_activations)?;
        let rotated_kernels = if format.rotated() {
            std::iter::once((0, pool.primary()))
                .chain(pool.peers())
                .filter(|(ordinal, _)| !placement.indices(*ordinal).is_empty())
                .map(|(ordinal, device)| {
                    Ok((ordinal, Arc::new(RotatedKernels::load(device, format)?)))
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let full_prefill = if format.rotated() {
            Vec::new()
        } else {
            // Resolve the selected format once for each GPU that owns full-attention pages.
            std::iter::once((0, pool.primary()))
                .chain(pool.peers())
                .filter(|(ordinal, _)| !placement.indices(*ordinal).is_empty())
                .map(|(ordinal, device)| Ok((ordinal, load_full_prefill(device, format)?)))
                .collect::<Result<Vec<_>>>()?
        };
        let peer_attention = PeerAttention::new(&pool, &placement, model)?;
        // Dense weights and convolution histories live on GPU 0.
        let device = pool.primary();
        let initial_free = if benchmark {
            device.stream.context().mem_get_info()?.0
        } else {
            0
        };
        let map = &model.map;
        let layers = model
            .layers
            .iter()
            .enumerate()
            .map(|(index, layer)| {
                device.layer(map, layer, attention).with_context(|| {
                    format!("could not upload CUDA weights for physical layer {index}")
                })
            })
            .collect::<Result<_>>()?;
        let embedding = device
            .matrix_raw(map, model.embedding)
            .context("could not upload CUDA token embeddings (token_embd.weight)")?;
        let output = device
            .matrix(map, model.output)
            .context("could not upload CUDA output weights (output.weight)")?;
        let embedding_norm = device.stream.clone_htod(&model.embedding_norm)?;
        let output_norm = device.stream.clone_htod(&model.output_norm)?;
        let output_query = device.stream.clone_htod(&model.output_query)?;
        let sliding_rows = plan
            .sliding_rows
            .unwrap_or(config.window + PREFILL_CHUNK_MAX - 1);
        let slots = model
            .schedule
            .physical_by_slot()
            .iter()
            .enumerate()
            .map(|(slot, &layer)| {
                let layer = model.layers.get(layer).context("invalid slot layer")?;
                let indices =
                    (!layer.sliding && placement.distributed()).then(|| placement.indices(0));
                let context = ContextCapacity {
                    rotated: (format.rotated() && !layer.sliding).then_some(RotatedAllocation {
                        head_width: layer.head_width as u32,
                        kernels: &rotated_kernels,
                    }),
                    full_prefill: &full_prefill,
                    ..context
                };
                let host = (!layer.sliding && !placement.host_indices().is_empty())
                    .then(|| {
                        KvPages::allocate(
                            device,
                            format,
                            layer.kv_width(),
                            context,
                            Some(placement.host_indices()),
                            true,
                        )
                    })
                    .transpose()?;
                device
                    .slot(
                        model,
                        (layer, sliding_rows),
                        context,
                        format,
                        indices,
                        (
                            peer_attention.slots(&placement, layer, format, context)?,
                            host,
                        ),
                    )
                    .with_context(|| {
                        format!(
                            "could not allocate CUDA cache slot {slot} for initial K/V capacity {}",
                            context.allocated_rows()
                        )
                    })
            })
            .collect::<Result<_>>()?;
        device.stream.synchronize()?;
        let expert_cache = cache_enabled
            .then(|| ExpertCache::new(&pool, model, budgets, loans, reserved_host_kv))
            .transpose()?;
        let decode_hits = expert_cache
            .as_ref()
            .map(|cache| cache.decode_hits(&pool, model))
            .transpose()?;
        device.stream.synchronize()?;
        let mut timing = Timing {
            enabled: benchmark,
            ..Timing::default()
        };
        if let Some(cache) = &expert_cache {
            timing.expert_phases.peer_hit_wait = vec![0.0; cache.device_count()];
        }
        let mut lowest_free = initial_free;
        timing.sample(device, &mut lowest_free)?;
        Ok(Self {
            model,
            stage: Stage {
                decode_hits,
                peer_attention,
                layers,
                slots,
                expert_buffers: [None, None],
                expert_work: ExpertWork::default(),
                expert_cache,
                initial_free,
                lowest_free,
                pool,
            },
            embedding,
            embedding_norm,
            output,
            output_norm,
            output_query,
            position: 0,
            context,
            kv_plan: plan,
            placement,
            kv_bytes_per_token,
            forced_routes: None,
            greedy_logits: None,
            tail_skip: None,
            loopcd: None,
            recorded_routes: None,
            cached_decode_steps: 0,
            uncached_stats: CacheStats::default(),
            timing,
            pending: None,
            drafter: None,
            features: None,
            checkpoint: None,
        })
    }

    fn grow_kv(&mut self, pages: usize) -> Result<()> {
        let stage = &mut self.stage;
        let context = ContextCapacity {
            pages,
            ..self.context
        };
        let capacity = context.allocated_rows();
        let new_devices = self
            .kv_plan
            .page_devices
            .get(self.context.pages..pages)
            .context("CUDA K/V growth outside page plan")?;
        let mut returned = 0;
        // Full-attention rows below position stay in their existing pages, including
        // the prefix saved by a checkpoint. Rings and convolution histories never move.
        let mut grow = || -> Result<()> {
            if let Some(cache) = &mut stage.expert_cache {
                let remaining = self.kv_plan.bytes_from_page(
                    pages,
                    stage.pool.len(),
                    self.kv_bytes_per_token,
                )?;
                // Give back the loan on every device about to allocate pages.
                for (ordinal, loan) in remaining.into_iter().enumerate() {
                    if new_devices.contains(&KvLocation::Gpu(ordinal)) {
                        let device = stage.pool.get(ordinal).context("CUDA K/V loan device")?;
                        let count = cache.return_loan(device, ordinal, loan)?;
                        returned += count;
                        if ordinal != 0 && count != 0 {
                            // Peer K/V pages are allocated on a different stream.
                            device.stream.synchronize()?;
                        }
                    }
                }
            }
            for slot in stage.slots.iter_mut().filter(|slot| !slot.sliding) {
                slot.kv.add_pages(stage.pool.primary(), pages)?;
                stage.peer_attention.grow(&mut slot.peers, pages)?;
                if let Some(host) = &mut slot.host {
                    host.add_pages(stage.pool.primary(), pages)?;
                }
            }
            Ok(())
        };
        let grown = grow();
        // Invalidate freed pointers even if an allocation failed. The live
        // expert-to-slot map is snapshotted as usual at the next decode token.
        if (returned != 0 || grown.is_err())
            && let (Some(cache), Some(decode)) = (&stage.expert_cache, &mut stage.decode_hits)
            && let Err(error) = cache.refresh_decode_slots(&stage.pool, decode)
        {
            decode.poison();
            return Err(error);
        }
        grown.with_context(|| format!("grow CUDA K/V to {capacity} tokens"))?;
        self.context = context;
        Ok(())
    }

    /// Starts a fresh sequence without reloading weights or evicting cached experts.
    pub fn reset(&mut self) -> Result<()> {
        self.greedy_logits = None;
        // K/V rows are overwritten before use and attention cannot read past the new position.
        // Convolution, in contrast, reads its short history even at the start of a sequence.
        for slot in &mut self.stage.slots {
            for history in &mut slot.conv {
                if !history.is_empty() {
                    self.stage.pool.primary().stream.memset_zeros(history)?;
                }
            }
        }
        self.position = 0;
        self.pending = None;
        self.features = None;
        if let Some(cache) = self.stage.expert_cache.as_mut() {
            cache.restart_at(0);
        }
        if let Some(drafter) = &mut self.drafter {
            drafter.reset();
        }
        if let Some(routes) = &mut self.recorded_routes {
            routes.clear();
        }
        if let Some(checkpoint) = &mut self.checkpoint {
            checkpoint.position = None;
        }
        Ok(())
    }

    pub fn checkpoint(&mut self) -> Result<()> {
        ensure!(self.pending.is_none(), "checkpoint while verifying");
        if self.checkpoint.is_none() {
            let stage = &self.stage;
            let mut saved = StageCheckpoint::default();
            for (index, slot) in stage.slots.iter().enumerate() {
                for (history_index, history) in slot.conv.iter().enumerate() {
                    if !history.is_empty() {
                        saved.conv.push((
                            index,
                            history_index,
                            stage.pool.primary().pinned(history.len())?,
                        ));
                    }
                }
            }
            self.checkpoint = Some(Checkpoint {
                position: None,
                stage: saved,
                drafter: None,
                rings_saved: false,
            });
        }
        let checkpoint = self.checkpoint.as_mut().context("checkpoint buffers")?;
        let stage = &self.stage;
        let stream = &stage.pool.primary().stream;
        for (index, history_index, saved) in &mut checkpoint.stage.conv {
            let history = stage
                .slots
                .get(*index)
                .and_then(|slot| slot.conv.get(*history_index))
                .context("checkpoint convolution history")?;
            stream.memcpy_dtoh(history, saved)?;
        }
        checkpoint.drafter = self.drafter.as_ref().map(dspark::Dspark::saved);
        checkpoint.position = Some(self.position);
        checkpoint.rings_saved = false;
        Ok(())
    }

    fn checkpointed_rings(&self) -> impl Iterator<Item = (usize, &Slot)> {
        let limit = self.context.limit;
        self.stage
            .slots
            .iter()
            .enumerate()
            .filter(move |(_, slot)| slot.sliding && (slot.kv.capacity as usize) < limit)
    }

    fn save_rings_before(&mut self, len: usize) -> Result<()> {
        let Some(checkpoint) = &self.checkpoint else {
            return Ok(());
        };
        let Some(position) = checkpoint.position else {
            return Ok(());
        };
        if checkpoint.rings_saved || len == 0 {
            return Ok(());
        }
        let Some(capacity) = self
            .checkpointed_rings()
            .map(|(_, slot)| slot.kv.capacity as usize)
            .min()
        else {
            return Ok(());
        };
        let last = self.position + len - 1;
        if last + self.model.config.window + 1 < position + capacity {
            return Ok(());
        }
        let device = self.stage.pool.primary();
        let allocate = checkpoint.stage.rings.is_empty();
        let mut rings = Vec::new();
        if allocate {
            for (index, slot) in self.checkpointed_rings() {
                let page = slot.kv.pages.first().context("checkpoint ring page")?;
                rings.push((
                    index,
                    page.keys.checkpoint(device)?,
                    page.values.checkpoint(device)?,
                ));
            }
        }
        let checkpoint = self.checkpoint.as_mut().context("checkpoint buffers")?;
        if allocate {
            checkpoint.stage.rings = rings;
        }
        for (index, keys, values) in &mut checkpoint.stage.rings {
            let page = self
                .stage
                .slots
                .get(*index)
                .and_then(|slot| slot.kv.pages.first())
                .context("checkpoint ring page")?;
            page.keys.save(keys, device)?;
            page.values.save(values, device)?;
        }
        checkpoint.rings_saved = true;
        Ok(())
    }

    /// The position `rewind` returns to, if a checkpoint is valid.
    pub fn checkpoint_position(&self) -> Option<usize> {
        self.checkpoint
            .as_ref()
            .and_then(|checkpoint| checkpoint.position)
    }

    /// Returns to the last checkpoint without reloading weights or evicting cached
    /// experts. The checkpoint stays valid, so the sequence can return to it again.
    pub fn rewind(&mut self) -> Result<()> {
        self.greedy_logits = None;
        let checkpoint = self
            .checkpoint
            .as_ref()
            .context("rewind without a checkpoint")?;
        let position = checkpoint.position.context("checkpoint cleared by reset")?;
        ensure!(
            self.recorded_routes.is_none(),
            "rewind while recording routes"
        );
        let stage = &mut self.stage;
        let device = stage.pool.primary();
        let stream = &device.stream;
        let rings: &[_] = if checkpoint.rings_saved {
            &checkpoint.stage.rings
        } else {
            &[]
        };
        for (index, keys, values) in rings {
            let page = stage
                .slots
                .get_mut(*index)
                .and_then(|slot| slot.kv.pages.first_mut())
                .context("checkpoint ring page")?;
            page.keys.restore(keys, device)?;
            page.values.restore(values, device)?;
        }
        for (index, history_index, saved) in &checkpoint.stage.conv {
            let history = stage
                .slots
                .get_mut(*index)
                .and_then(|slot| slot.conv.get_mut(*history_index))
                .context("checkpoint convolution history")?;
            stream.memcpy_htod(saved, history)?;
        }
        if let (Some(drafter), Some(saved)) = (&mut self.drafter, &checkpoint.drafter) {
            drafter.restore(saved);
        }
        if let Some(cache) = self.stage.expert_cache.as_mut() {
            cache.restart_at(position);
        }
        self.position = position;
        self.pending = None;
        self.features = None;
        Ok(())
    }

    /// Runs `ids` (the next token, then draft tokens) without committing the short
    /// convolution histories, and returns one logit row per token. `commit` must follow.
    /// Keys and values for rejected tokens stay in the ring past the committed position,
    /// where attention never reads them; the sliding ring keeps a chunk minus one row of slack
    /// so they never overwrite a row still in the window.
    pub fn verify(&mut self, ids: &[usize]) -> Result<Vec<Vec<f32>>> {
        ensure!(
            !ids.is_empty() && ids.len() <= VERIFY_TOKENS,
            "verify takes 1 to {VERIFY_TOKENS} tokens"
        );
        ensure!(self.pending.is_none(), "verify without commit");
        self.pending = Some((self.position, Vec::new()));
        let result = self.run(ids, false, Logits::All, true);
        if result.is_err() {
            self.pending = None;
        }
        Ok(result?.logits)
    }

    /// Speculative decoding with the DSpark drafter at `path`.
    pub fn attach_drafter(&mut self, path: &std::path::Path) -> Result<()> {
        ensure!(
            self.position == 0,
            "attach the drafter before the first token"
        );
        ensure!(
            self.model.schedule.passes() == self.model.default_passes(),
            "DSpark drafts read the default {} passes; drop the pass override",
            self.model.default_passes()
        );
        self.drafter = Some(dspark::Dspark::load(
            self.stage.pool.primary(),
            self.model,
            path,
            self.context.limit + PREFILL_CHUNK,
        )?);
        Ok(())
    }

    pub fn has_drafter(&self) -> bool {
        self.drafter.is_some()
    }

    pub fn drafter_context(&self) -> Option<usize> {
        self.drafter.as_ref().map(dspark::Dspark::usable_context)
    }

    /// Every device that holds expert slots, for startup output.
    pub fn expert_pool(&self) -> Vec<PoolDevice> {
        self.stage
            .expert_cache
            .as_ref()
            .map(ExpertCache::pool)
            .unwrap_or_default()
    }

    /// Feeds the first `rows` rows of the last chunk's taps to the drafter.
    fn extend_drafter(&mut self, rows: usize) -> Result<()> {
        let (Some(drafter), Some((features, stride))) = (&mut self.drafter, self.features.take())
        else {
            return Ok(());
        };
        let device = self.stage.pool.primary();
        drafter.extend(device, &features, (stride, rows, self.position))
    }

    /// Up to `count` DSpark drafts after `anchor`, the next token to verify.
    pub fn draft(&mut self, anchor: usize, count: usize) -> Result<Vec<usize>> {
        let Some(drafter) = &self.drafter else {
            bail!("no DSpark drafter attached");
        };
        if !drafter.can_draft() {
            return Ok(Vec::new());
        }
        let device = self.stage.pool.primary();
        let width = self.model.config.width as u32;
        let raw = device.gather(&self.embedding, &[anchor])?;
        let embedded = device.norm(
            &raw,
            Some(&self.embedding_norm),
            (width, 1),
            self.model.config.epsilon,
        )?;
        drafter.draft(device, self.model, (&embedded, &self.output), anchor, count)
    }

    /// Keeps the first `accepted` tokens of the last `verify`.
    pub fn commit(&mut self, accepted: usize) -> Result<()> {
        self.greedy_logits = None;
        let start = self
            .pending
            .as_ref()
            .map(|(start, _)| *start)
            .context("commit without verify")?;
        ensure!(
            accepted >= 1 && start + accepted <= self.position,
            "commit count outside the verified tokens"
        );
        let (start, rows) = self.pending.take().context("commit without verify")?;
        let kernel = self.model.config.kernel as u32;
        let (position, count) = (start as u32, accepted as u32);
        for (slot, index, input) in &rows {
            let history = self
                .stage
                .slots
                .get_mut(*slot)
                .and_then(|slot| slot.conv.get_mut(*index))
                .context("pending convolution history")?;
            let channels = (input.len() / (self.position - start)) as u32;
            let device = self.stage.pool.primary();
            launch!(
                device,
                conv_commit,
                grid(channels.div_ceil(THREADS), 1, 0),
                input,
                history,
                &channels,
                &kernel,
                &position,
                &count
            );
        }
        self.position = start;
        let extended = self.extend_drafter(accepted);
        self.position = start + accepted;
        extended
    }

    pub fn force_routes(&mut self, ids: &[i32]) -> Result<()> {
        self.forced_routes = Some(self.model.parse_routes(ids)?);
        Ok(())
    }

    /// Enables lossy tail-skip for decode and verification, except with forced routes.
    pub fn set_loopcd(&mut self, weight: Option<f32>) -> Result<()> {
        if let Some(weight) = weight {
            ensure!(
                weight.is_finite() && weight > 0.0 && weight <= 2.0,
                "--loopcd must be above 0 and at most 2; got {weight}"
            );
            let visits = self.model.schedule.visits();
            ensure!(
                visits.windows(2).any(
                    |pair| matches!(pair, [first, second] if first.pass > 0 && second.pass == 0)
                ),
                "--loopcd needs a second pass followed by a coda; this model runs one pass"
            );
        }
        self.loopcd = weight;
        Ok(())
    }

    fn contrast(&self, strong: &Vector, weak: &Vector, weight: f32) -> Result<Vector> {
        let device = self.stage.pool.primary();
        let len = strong.len();
        ensure!(weak.len() == len, "LoopCD states differ in size");
        let mut out = device.buffer(len)?;
        let dims = grid((len as u32).div_ceil(THREADS), 1, 0);
        launch!(
            device,
            loop_contrast,
            dims,
            strong,
            weak,
            &mut out,
            &weight,
            &len
        );
        Ok(out)
    }

    pub fn set_tail_skip(&mut self, skip: Option<usize>) -> Result<()> {
        if let Some(n) = skip {
            let top = self
                .model
                .layers
                .iter()
                .map(|layer| layer.experts_used)
                .min()
                .context("model has no layers")?;
            ensure!(
                (1..top).contains(&n),
                "--tail-skip must be at least 1 and less than experts_used ({top}); got {n}"
            );
        }
        self.tail_skip = skip;
        Ok(())
    }

    pub fn record_routes(&mut self) {
        self.recorded_routes = Some(Vec::new());
    }

    pub fn cached_decode_steps(&self) -> usize {
        self.cached_decode_steps
    }

    pub fn take_routes(&mut self) -> Vec<usize> {
        self.recorded_routes.take().unwrap_or_default()
    }

    fn ensure_resolved(&self) -> Result<()> {
        ensure!(
            self.pending.is_none(),
            "forward call during an unresolved verification; commit it first"
        );
        Ok(())
    }

    pub fn prefill(&mut self, ids: &[usize]) -> Result<Vec<Vec<f32>>> {
        self.ensure_resolved()?;
        Ok(self.run(ids, false, Logits::All, false)?.logits)
    }

    /// Like `prefill`, but returns only the last token's logits.
    pub fn prefill_last(&mut self, ids: &[usize]) -> Result<Vec<f32>> {
        self.ensure_resolved()?;
        self.run(ids, false, Logits::Last, false)?
            .logits
            .pop()
            .context("missing prefill logits")
    }

    pub fn decode(&mut self, id: usize) -> Result<Vec<f32>> {
        let mut output = self.decode_run(id, Logits::All)?;
        output.logits.pop().context("missing decoded token")
    }

    pub fn decode_greedy(&mut self, id: usize) -> Result<usize> {
        let output = self.decode_run(id, Logits::Greedy)?;
        let (next, logits) = output.greedy.context("missing greedy token")?;
        self.greedy_logits = Some(logits);
        Ok(next)
    }

    pub fn greedy_logits(&self) -> Result<Vec<f32>> {
        let logits = self
            .greedy_logits
            .as_ref()
            .context("no greedy decode since the last call")?;
        Ok(self.stage.pool.primary().stream.clone_dtoh(logits)?)
    }

    fn decode_run(&mut self, id: usize, logits: Logits) -> Result<Output> {
        self.ensure_resolved()?;
        let output = self.run(&[id], false, logits, true)?;
        // The decode worker has joined after issuing this token's uploads. The
        // per-visit decode path has also issued all its admissions by this point.
        if self.pending.is_none()
            && let Some(cache) = &mut self.stage.expert_cache
            && let Err(error) = cache.refill_step(self.model)
        {
            if let Some(decode) = &mut self.stage.decode_hits {
                decode.poison();
            }
            return Err(error);
        }
        Ok(output)
    }

    pub fn trace(&mut self, ids: &[usize]) -> Result<Vec<Vec<Vec<f32>>>> {
        self.ensure_resolved()?;
        Ok(self.run(ids, true, Logits::Skip, false)?.trace)
    }

    fn run(
        &mut self,
        ids: &[usize],
        trace: bool,
        logits: Logits,
        allow_tail_skip: bool,
    ) -> Result<Output> {
        self.greedy_logits = None;
        if let Some(decode) = &self.stage.decode_hits {
            decode.ensure_usable()?;
        }
        ensure!(
            !self.stage.peer_attention.failed,
            "distributed K/V attention is unusable after an enqueue failure"
        );
        let pages = self.context.for_call(self.position, ids.len())?;
        ensure!(
            ids.iter().all(|&id| id < self.model.config.vocab),
            "token ID outside unpadded vocabulary"
        );
        check_route_coverage(self.forced_routes.as_ref(), self.position + ids.len())?;
        self.save_rings_before(ids.len())?;
        if pages > self.context.pages {
            // Verify may request growth before it writes any rows. An already
            // written verification chunk must be committed or rewound first.
            ensure!(
                self.pending
                    .as_ref()
                    .is_none_or(|(start, rows)| *start == self.position && rows.is_empty()),
                "grow CUDA K/V with an unresolved verification chunk"
            );
            self.grow_kv(pages)?;
        }
        let lease = self.lend_for_prefill(ids.len())?;
        let chunk_tokens = lease.as_ref().map_or(PREFILL_CHUNK, |(_, tokens)| *tokens);
        let output = self.run_chunks(ids, chunk_tokens, (trace, logits, allow_tail_skip));
        let returned = match lease {
            Some((lease, _)) => self.return_prefill(lease),
            None => Ok(()),
        };
        let output = output?;
        returned?;
        Ok(output)
    }

    /// For a prefill call longer than one 256-token chunk with the expert cache on:
    /// the chunk size, and the expert-cache VRAM lent to its buffers and to the
    /// device pool's staging rings. Count-based, so the same call lends the same slots.
    fn lend_for_prefill(&mut self, len: usize) -> Result<Option<(PrefillLease, usize)>> {
        if len <= PREFILL_CHUNK || self.pending.is_some() {
            return Ok(None);
        }
        let model = self.model;
        let config = &model.config;
        let Some(cache) = self.stage.expert_cache.as_mut() else {
            return Ok(None);
        };
        let top = model
            .layers
            .iter()
            .map(|layer| layer.experts_used)
            .max()
            .context("model has no layers")?;
        let pages = (self.position + len).div_ceil(self.context.page_rows);
        let partials = model
            .layers
            .iter()
            .map(|layer| layer.heads * (layer.head_width + 2))
            .max()
            .context("model has no layers")?
            * size_of::<f32>()
            * pages;
        let per_token = PREFILL_LEND_BYTES_PER_ROUTE_WIDTH * top * config.width + 2 * partials;
        let lendable = cache.lendable_bytes(0);
        let Some(tokens) = prefill_loan_chunk(len, per_token, lendable, |tokens, bytes| {
            let batch = tokens.min(len);
            let workload = PrefillWork {
                placement: &self.placement,
                page_rows: self.context.page_rows,
                position: self.position + len - batch,
                tokens: batch,
            };
            cache.predicted_lent_slots(bytes, model, workload)
        })?
        else {
            return Ok(None);
        };
        let bytes = (tokens - PREFILL_CHUNK)
            .checked_mul(per_token)
            .context("prefill loan overflow")?;
        // Old chunk buffers are reallocated at the new size; free them first.
        self.stage.expert_buffers = [None, None];
        // Freed slots leave stale pointers in the decode slot table. Only decode reads
        // it, never during this call, and `return_prefill` refreshes it; the extra
        // staging slots would not fit the table anyway.
        // Size for a full-sized chunk against the request's final visible pages.
        // The short tail can use this ring too, but does not size it.
        let batch = tokens.min(len);
        let workload = PrefillWork {
            placement: &self.placement,
            page_rows: self.context.page_rows,
            position: self.position + len - batch,
            tokens: batch,
        };
        let lease = match cache.lend_for_prefill(&self.stage.pool, bytes, model, workload) {
            Ok(lease) => lease,
            Err(error) => {
                if let Some(decode) = &mut self.stage.decode_hits {
                    decode.poison();
                }
                return Err(error);
            }
        };
        eprintln!(
            "prefill chunk {tokens} tokens, {} expert slots lent, {} staging slots added",
            lease.lent_slots(),
            lease.extra_staging()
        );
        Ok(Some((lease, tokens)))
    }

    /// Frees the large chunk buffers, then gives the lent slots back empty.
    fn return_prefill(&mut self, lease: PrefillLease) -> Result<()> {
        self.stage.expert_buffers = [None, None];
        self.stage.pool.primary().stream.synchronize()?;
        let Some(cache) = self.stage.expert_cache.as_mut() else {
            return Ok(());
        };
        if let Err(error) = cache.return_prefill(&self.stage.pool, lease) {
            if let Some(decode) = &mut self.stage.decode_hits {
                decode.poison();
            }
            return Err(error);
        }
        if let (Some(cache), Some(decode)) = (&self.stage.expert_cache, &mut self.stage.decode_hits)
            && let Err(error) = cache.refresh_decode_slots(&self.stage.pool, decode)
        {
            decode.poison();
            return Err(error);
        }
        Ok(())
    }

    fn run_chunks(
        &mut self,
        ids: &[usize],
        chunk_tokens: usize,
        (trace, logits, allow_tail_skip): (bool, Logits, bool),
    ) -> Result<Output> {
        if !ids.is_empty()
            && self.placement.distributed()
            && (ids.len() > 1 || !self.placement.host_indices().is_empty())
        {
            let batch = ids.len().min(chunk_tokens);
            let mut drained = false;
            for (slot, &layer) in self
                .stage
                .slots
                .iter_mut()
                .zip(self.model.schedule.physical_by_slot())
            {
                let layer = self.model.layers.get(layer).context("invalid slot layer")?;
                self.stage.peer_attention.prepare(
                    &mut slot.peers,
                    slot.host.as_ref(),
                    layer,
                    batch,
                    self.position + ids.len(),
                    &mut drained,
                )?;
            }
        }
        let skip = if allow_tail_skip && self.forced_routes.is_none() {
            self.tail_skip
        } else {
            None
        };
        let mut output = Output::default();
        let chunks: Vec<&[usize]> = ids.chunks(chunk_tokens).collect();
        let rows = |index: usize| match logits {
            Logits::Last | Logits::Greedy if index + 1 < chunks.len() => Logits::Skip,
            rows => rows,
        };
        let visits = self.model.schedule.visits().len();
        let streaming = chunk_tokens > PREFILL_CHUNK;
        let mut index = 0;
        while let Some(&first) = chunks.get(index) {
            if streaming && let Some(cache) = &mut self.stage.expert_cache {
                cache.begin_prefill_pair()?;
            }
            let second = chunks.get(index + 1).filter(|_| self.pending.is_none());
            let run = self.begin_chunk(first, self.position, trace, rows(index), 0, streaming)?;
            if first.len() == 1
                && second.is_none()
                && !streaming // The lease temporarily invalidates the decode slot table.
                && allow_tail_skip // Decode (and verify, which sets `pending`).
                && self.tail_skip.is_none()
                && self.recorded_routes.is_none()
                && !trace
                && self.pending.is_none()
                && self.stage.decode_hits.is_some()
            {
                self.decode_chunk(run, &mut output)?;
                self.extend_drafter(1)?;
                self.position += 1;
                index += 1;
                continue;
            }
            let mut runs = vec![run];
            if let Some(&second) = second {
                let position = self.position + first.len();
                runs.push(self.begin_chunk(
                    second,
                    position,
                    trace,
                    rows(index + 1),
                    1,
                    streaming,
                )?);
            }
            match runs.as_mut_slice() {
                [run] => {
                    for visit in 0..visits {
                        self.visit_dense(run, visit, None)?;
                        self.visit_launch(run, visit, skip)?;
                        self.visit_experts(run, visit, None)?;
                        self.visit_post(run, visit)?;
                    }
                }
                // Two chunks in flight: one chunk's host experts run while the GPU
                // works on the other's dense phase. Each slot still sees the earlier
                // chunk first at every K/V append and convolution, since `a` finishes
                // a visit's dense phase before `b` starts it and its post phase before
                // `b`'s, so only the order of independent work changes.
                [a, b] => {
                    self.visit_dense(a, 0, None)?;
                    for visit in 0..visits {
                        self.visit_launch(a, visit, skip)?;
                        self.visit_experts(a, visit, Some((b, visit)))?;
                        self.visit_post(a, visit)?;
                        self.visit_launch(b, visit, skip)?;
                        let next = (visit + 1 < visits).then_some((&mut *a, visit + 1));
                        self.visit_experts(b, visit, next)?;
                        self.visit_post(b, visit)?;
                    }
                }
                _ => bail!("too many prefill chunks in flight"),
            }
            for run in runs {
                let rows = run.chunk.batch as usize;
                self.finish_chunk(run, &mut output)?;
                if self.pending.is_none() {
                    self.extend_drafter(rows)?;
                }
                self.position += rows;
                index += 1;
            }
        }
        Ok(output)
    }

    fn decode_chunk(&mut self, mut run: ChunkRun, output: &mut Output) -> Result<()> {
        self.cached_decode_steps += 1;
        let model = self.model;
        let position = run.position;
        let mut cache = self
            .stage
            .expert_cache
            .take()
            .context("missing decode cache")?;
        let mut decode = self
            .stage
            .decode_hits
            .take()
            .context("missing decode pipeline")?;
        let mut work = std::mem::take(&mut self.stage.expert_work);
        // If enqueueing a peer copy or its merge fails, keep the source
        // allocations alive until the miss worker exits and poison drains.
        let mut in_flight = None;
        let result = (|| {
            let first = decode.next_sequence()?;
            cache.snapshot_decode(&mut decode.table, |ordinal, uploaded| {
                decode.gpu.wait_upload(ordinal, uploaded)
            })?;
            decode.gpu.upload_table(&decode.table)?;
            let (queued, served) = std::thread::scope(|scope| {
                let (send, receive) = std::sync::mpsc::channel();
                let (served_send, served) = std::sync::mpsc::channel();
                let ring = &decode.ring;
                let table = &decode.table;
                let serve = scope.spawn(|| {
                    ring.serve(
                        receive,
                        served_send,
                        &mut cache,
                        &mut work,
                        (model, table),
                        (position, first),
                    )
                });
                let queued = (|| {
                    // Stay at most `DECODE_LEAD` visits ahead of the miss thread and sleep
                    // on the channel meanwhile. Enqueuing the whole token at once filled
                    // the launch queue, and the driver spin-waited on this thread, which
                    // took a core from the CPU expert pool: one-card decode fell from
                    // 21.4 to 16.7 tokens/s. Waiting for every doorbell before the
                    // blocking logits download also keeps this thread out of the driver
                    // while a merge spins.
                    let mut done = 0;
                    let mut wait = |until: usize| -> Result<()> {
                        while done < until {
                            served
                                .recv()
                                .map_err(|_| anyhow::anyhow!("decode miss thread exited"))?;
                            done += 1;
                        }
                        Ok(())
                    };
                    for (index, visit) in model.schedule.visits().iter().enumerate() {
                        let host_active = self
                            .stage
                            .slots
                            .get(visit.slot)
                            .and_then(|slot| slot.host.as_ref())
                            .is_some_and(|host| host.active(position as u32 + 1) != 0);
                        // A host visit synchronizes its input event. Wait for
                        // prior expert doorbells outside the driver first.
                        wait(if host_active {
                            index
                        } else {
                            index.saturating_sub(DECODE_LEAD)
                        })?;
                        let entry = ring.visit(index)?;
                        self.visit_dense(&mut run, index, Some(entry))?;
                        in_flight = run.handoff.take();
                        let handoff = in_flight.as_ref().context("decode visit without router")?;
                        let (chosen, scales) = handoff
                            .device_routes
                            .as_ref()
                            .context("missing decode routes")?;
                        // Notify the miss worker before the merge can spin.
                        // The unbounded channel never waits for the worker.
                        send.send(DecodeMessage::Visit(index))
                            .map_err(|_| anyhow::anyhow!("decode miss thread exited"))?;
                        decode.gpu.launch(
                            entry,
                            (handoff.mlp.as_ref(), chosen, scales),
                            (table, visit.layer, first + index as u64),
                            &mut run.buffers.device_output,
                            &model.config,
                        )?;
                        let Handoff { mut events, .. } =
                            in_flight.take().context("decode visit without router")?;
                        events.post_begin = self.timing.event(self.stage.pool.primary())?;
                        self.visit_finish(&mut run, index, events)?;
                    }
                    wait(model.schedule.visits().len())?;
                    send.send(DecodeMessage::Upload(decode.gpu.release_events()?))
                        .map_err(|_| anyhow::anyhow!("decode miss thread exited"))?;
                    // Queue and download logits while the worker stages admissions.
                    self.finish_chunk(run, output)
                })();
                // Early enqueue errors must close the channel before joining.
                drop(send);
                (queued, serve.join())
            });
            let served = served.map_err(|_| anyhow::anyhow!("decode miss thread panicked"))?;
            match (queued, served) {
                (Ok(()), result) | (result, Ok(())) => result,
                (Err(queued), Err(served)) => {
                    Err(queued.context(format!("decode miss thread: {served:#}")))
                }
            }
        })();
        if result.is_err() {
            decode.poison();
        }
        self.stage.expert_work = work;
        self.stage.expert_cache = Some(cache);
        self.stage.decode_hits = Some(decode);
        result
    }

    /// Embeds one chunk and sets up its residual stream.
    fn begin_chunk(
        &mut self,
        ids: &[usize],
        position: usize,
        trace: bool,
        rows: Logits,
        buffer_set: usize,
        streaming: bool,
    ) -> Result<ChunkRun> {
        let model = self.model;
        let config = &model.config;
        let stage = &mut self.stage;
        let device = stage.pool.primary();
        let batch = ids.len();
        let chunk = Chunk {
            position: position as u32,
            batch: batch as u32,
            keep_history: self.pending.is_none(),
        };
        let width = config.width as u32;
        let len = config.width * batch;
        self.timing.tokens += batch;
        let initial = self.timing.event(device)?;
        let raw = device.gather(&self.embedding, ids)?;
        let cur = Arc::new(device.norm(
            &raw,
            Some(&self.embedding_norm),
            (width, chunk.batch),
            config.epsilon,
        )?);
        self.timing.dense += Timing::seconds(&initial, &self.timing.event(device)?)?;
        // Writes go to `carry.blocks.len()`, which stays below the live block count.
        let stack = device.buffer(len * model.schedule.attn_res_blocks(config.block))?;
        let taps = self
            .drafter
            .as_ref()
            .map(|drafter| drafter.taps.clone())
            .unwrap_or_default();
        let features = (!taps.is_empty())
            .then(|| device.buffer::<f32>(taps.len() * len))
            .transpose()?;
        let top = model
            .layers
            .iter()
            .map(|layer| layer.experts_used)
            .max()
            .context("model has no layers")?;
        let slot = stage
            .expert_buffers
            .get_mut(buffer_set)
            .context("expert buffer set")?;
        let buffers = match slot.take() {
            Some(buffers) if buffers.chosen.len() == top * batch && buffers.input.len() == len => {
                buffers
            }
            _ => ExpertBuffers::new(
                device,
                config.width,
                top,
                batch,
                stage
                    .expert_cache
                    .as_ref()
                    .map(|cache| cache.direct_peers().saturating_sub(1)),
            )?,
        };
        Ok(ChunkRun {
            chunk,
            position,
            rows,
            buffer_set,
            carry: Carry {
                cur,
                blocks: Vec::new(),
                stack,
                prelude: None,
                bank: Vec::new(),
                bank_stack: None,
                first_pass: None,
            },
            trace: trace.then(|| vec![Vec::new(); batch]),
            recorded: self
                .recorded_routes
                .as_ref()
                .map(|_| vec![Vec::new(); batch]),
            taps,
            features,
            buffers,
            handoff: None,
            prefill: streaming.then(PrefillProgress::default),
        })
    }

    /// One visit up to its experts: the loop reset, the attention path, the MLP mix and
    /// the router, ending with the queued route download (and inputs on the legacy path).
    fn visit_dense(
        &mut self,
        run: &mut ChunkRun,
        visit_index: usize,
        ring: Option<&VisitRing>,
    ) -> Result<()> {
        let model = self.model;
        let config = &model.config;
        let chunk = run.chunk;
        let position = run.position;
        let batch = chunk.batch as usize;
        let width = config.width as u32;
        let kernel = config.kernel as u32;
        let len = config.width * batch;
        let visit = model
            .schedule
            .visits()
            .get(visit_index)
            .context("invalid visit")?;
        if let Some(weight) = self.loopcd
            && visit.pass == 0
            && visit_index > 0
            && model
                .schedule
                .visits()
                .get(visit_index - 1)
                .is_some_and(|previous| previous.pass > 0)
            && let Some(first) = run.carry.first_pass.take()
        {
            let (_, count) = run.carry.prelude.as_ref().context("missing prelude")?;
            let (last, blocks) = first.split_last().context("empty first-pass bank")?;
            for (offset, weak) in blocks.iter().enumerate() {
                let index = count + 1 + offset;
                let strong = run
                    .carry
                    .blocks
                    .get(index)
                    .context("missing last-pass block")?;
                let mixed = Arc::new(self.contrast(strong, weak, weight)?);
                let mut view = run
                    .carry
                    .stack
                    .try_slice_mut(index * len..(index + 1) * len)
                    .context("mix block stack is too small")?;
                self.stage
                    .pool
                    .primary()
                    .stream
                    .memcpy_dtod(mixed.as_ref(), &mut view)?;
                *run.carry
                    .blocks
                    .get_mut(index)
                    .context("missing last-pass block")? = mixed;
            }
            run.carry.cur = Arc::new(self.contrast(&run.carry.cur, last, weight)?);
        }
        let carry = &mut run.carry;
        let stage = &mut self.stage;
        let device = stage.pool.primary();
        let timing = &mut self.timing;
        let layer = model
            .layers
            .get(visit.layer)
            .context("invalid physical layer")?;
        let weights = stage
            .layers
            .get(visit.layer)
            .context("missing CUDA weights")?;
        let slot = stage
            .slots
            .get_mut(visit.slot)
            .context("invalid cache slot")?;
        let dense_begin = timing.event(device)?;
        if visit.layer == model.schedule.start {
            if visit.pass == 0 {
                carry.prelude = Some((carry.cur.clone(), carry.blocks.len()));
            } else {
                let (prelude, count) = carry.prelude.as_ref().context("missing prelude")?;
                carry.bank = carry.blocks.drain(*count..).skip(1).collect();
                carry
                    .bank
                    .push(std::mem::replace(&mut carry.cur, prelude.clone()));
                if visit.pass == 1 && self.loopcd.is_some() {
                    carry.first_pass = Some(carry.bank.clone());
                }
                // The bank is fixed for the whole pass, so pack it once.
                carry.bank_stack = Some(device.pack(&carry.bank, len)?);
            }
        }
        // Taps read the residual stream entering the visit (after the loop reset).
        capture(
            device,
            &run.taps,
            visit_index,
            &carry.cur,
            &mut run.features,
            len,
        )?;
        let messages = if visit.pass > 0 {
            weights
                .messages
                .as_ref()
                .map(|(queries, controllers)| {
                    let stack = carry.bank_stack.as_ref().context("missing message bank")?;
                    let sources = Sources {
                        stack,
                        blocks: carry.bank.len(),
                        partial: None,
                    };
                    Ok::<_, anyhow::Error>((sources, queries, controllers))
                })
                .transpose()?
        } else {
            None
        };
        let control = |input: &Vector, stream: usize| -> Result<Option<Vector>> {
            let Some((sources, queries, controllers)) = &messages else {
                return Ok(None);
            };
            let message = device.mix(*sources, (queries, stream), width, chunk.batch)?;
            let controller = controllers.get(stream).context("missing controller")?;
            Ok(Some(device.control(
                input,
                &message,
                controller,
                chunk.batch,
            )?))
        };
        let attn_sources = weights.attention_query.as_ref().map(|_| Sources {
            stack: &carry.stack,
            blocks: carry.blocks.len(),
            partial: Some(&carry.cur),
        });
        let shared = match (&weights.attention_query, &attn_sources) {
            (Some(query), Some(sources)) if layer.sliding => {
                Arc::new(device.mix(*sources, (query, 0), width, chunk.batch)?)
            }
            _ => carry.cur.clone(),
        };
        let input = |stream: usize, norm: &Vector| -> Result<Vector> {
            let base = match (&weights.attention_query, &attn_sources) {
                (Some(query), Some(sources)) if !layer.sliding => {
                    Arc::new(device.mix(*sources, (query, stream), width, chunk.batch)?)
                }
                _ => shared.clone(),
            };
            let controlled = control(&base, stream)?;
            device.norm(
                controlled.as_ref().unwrap_or(&base),
                Some(norm),
                (width, chunk.batch),
                config.epsilon,
            )
        };
        let [norm_q, norm_k, norm_v] = &weights.attention_norm;
        let in_q = input(0, norm_q)?;
        let distinct = !layer.sliding || messages.is_some();
        let in_k = distinct.then(|| input(1, norm_k)).transpose()?;
        let in_v = distinct.then(|| input(2, norm_v)).transpose()?;
        let in_k = in_k.as_ref().unwrap_or(&in_q);
        let in_v = in_v.as_ref().unwrap_or(&in_q);
        let head_width = layer.head_width as u32;
        let rel_width = config.rel_width as u32;
        let tau = (
            config.log_floor,
            if layer.sliding { 0.0 } else { config.log_alpha },
            chunk.position,
        );
        // Group the projections by input; without distinct inputs all share in_q.
        let mut groups: Vec<(&Vector, Vec<&Matrix>)> = vec![(
            &in_q,
            vec![&weights.q, &weights.relative, &weights.sink, &weights.gate],
        )];
        let k_group = if distinct {
            groups.push((in_k, Vec::new()));
            groups.len() - 1
        } else {
            0
        };
        let v_group = if distinct {
            groups.push((in_v, Vec::new()));
            groups.len() - 1
        } else {
            0
        };
        for (group, matrix) in [(k_group, &weights.k), (v_group, &weights.v)]
            .into_iter()
            .chain(
                weights
                    .dynamic
                    .iter()
                    .flat_map(|[k, v]| [(k_group, k), (v_group, v)]),
            )
        {
            groups
                .get_mut(group)
                .context("projection group")?
                .1
                .push(matrix);
        }
        let mut outputs = Vec::new();
        for (input, matrices) in &groups {
            outputs.push(
                device
                    .mats(matrices, input, (chunk.batch, chunk.tiled()))?
                    .into_iter(),
            );
        }
        let mut take = |group: usize| -> Result<Vector> {
            outputs
                .get_mut(group)
                .and_then(Iterator::next)
                .context("missing projection output")
        };
        let q = take(0)?;
        let relative = take(0)?;
        let sinks = take(0)?;
        let gating = take(0)?;
        let k = take(k_group)?;
        let v = take(v_group)?;
        let dynamic = match weights.dynamic {
            Some(_) => Some((take(k_group)?, take(v_group)?)),
            None => None,
        };
        let [conv_k, conv_v, conv_attention, _] = &weights.conv;
        let [history_k, history_v, history_attention, _] = &mut slot.conv;
        if let Some((_, rows)) = &mut self.pending {
            rows.push((visit.slot, 0, device.copy(&k)?));
        }
        let k = device.conv(
            &k,
            conv_k,
            history_k,
            dynamic.as_ref().map(|(k, _)| (k, head_width)),
            chunk,
            kernel,
        )?;
        if let Some((_, rows)) = &mut self.pending {
            rows.push((visit.slot, 1, device.copy(&v)?));
        }
        let v = device.conv(
            &v,
            conv_v,
            history_v,
            dynamic.as_ref().map(|(_, v)| (v, head_width)),
            chunk,
            kernel,
        )?;
        let shape = (head_width, chunk.batch);
        let q = device.normalize(
            &q,
            Some(&weights.q_scale),
            shape,
            (MIX_EPSILON, config.qk_clip),
            tau,
        )?;
        let k = device.normalize(
            &k,
            None,
            shape,
            (MIX_EPSILON, config.qk_clip),
            (1.0, 0.0, 0),
        )?;
        let v = device.norm(&v, None, shape, config.epsilon)?;
        let relative = device.normalize(
            &relative,
            Some(&weights.relative_scale),
            (rel_width, chunk.batch),
            (MIX_EPSILON, config.rel_clip),
            tau,
        )?;

        let attention_begin = timing.event(device)?;
        let heads = layer.heads as u32;
        let kv_heads = layer.kv_heads as u32;
        let window = if layer.sliding {
            config.window as u32
        } else {
            self.context.limit as u32
        };
        let extent = if layer.sliding {
            config.window as u32
        } else {
            config.rel_extent as u32
        };
        let shape = [head_width, heads, kv_heads, rel_width, extent, window];
        // The peers receive Q in the cache's basis. Keep K/V in their original
        // basis for transport; each page owner rotates them in its own append.
        let q = if slot.kv.format.rotated() {
            device.rotate_q4(&q, &slot.kv, heads, chunk.batch)?
        } else {
            q
        };
        let host_active = slot
            .host
            .as_ref()
            .is_some_and(|host| host.active(chunk.position + chunk.batch) != 0);
        let attention = if slot.peers.is_empty() && !host_active {
            device.append_kv(&k, &v, &slot.kv, (chunk.position, chunk.batch))?;
            device.attend(
                [&q, &relative, &sinks, &weights.relative_bias],
                &slot.kv,
                shape,
                (chunk.position, chunk.batch, slot.sliding),
            )?
        } else {
            let attention = stage.peer_attention.attend(
                &self.placement,
                visit.layer,
                (&slot.kv, &slot.peers, slot.host.as_ref()),
                [&q, &k, &v, &relative, &sinks, &weights.relative_bias],
                (shape, &layer.relative_bias),
                chunk,
            );
            if attention.is_err() {
                // A partially queued visit may have outstanding DMA without a
                // matching wait. Do not reuse its staging; Drop drains the streams.
                stage.peer_attention.failed = true;
            }
            attention?
        };
        let attention = if slot.kv.format.rotated() {
            device.rotate_q4(&attention, &slot.kv, heads, chunk.batch)?
        } else {
            attention
        };
        let attention_end = timing.event(device)?;

        let gated = device.pointwise(&attention, &gating, true)?;
        let projected = device.mat(&weights.attention_out, &gated, (chunk.batch, chunk.tiled()))?;
        let attention = device.conv(
            &projected,
            conv_attention,
            history_attention,
            None,
            chunk,
            kernel,
        )?;
        if let Some((_, rows)) = &mut self.pending {
            rows.push((visit.slot, 2, device.copy(&projected)?));
        }
        if visit.layer.is_multiple_of(config.block) {
            let index = carry.blocks.len();
            let mut view = carry
                .stack
                .try_slice_mut(index * len..(index + 1) * len)
                .context("mix block stack is too small")?;
            device.stream.memcpy_dtod(carry.cur.as_ref(), &mut view)?;
            carry
                .blocks
                .push(std::mem::replace(&mut carry.cur, Arc::new(attention)));
        } else {
            carry.cur = Arc::new(device.pointwise(&carry.cur, &attention, false)?);
        }
        let sources = Sources {
            stack: &carry.stack,
            blocks: carry.blocks.len(),
            partial: Some(&carry.cur),
        };
        let mlp = device.mix(sources, (&weights.mlp_query, 0), width, chunk.batch)?;
        let controlled = control(&mlp, 3)?;
        let mlp = device.norm(
            controlled.as_ref().unwrap_or(&mlp),
            Some(&weights.mlp_norm),
            (width, chunk.batch),
            config.epsilon,
        )?;
        let logits = device.mat(&weights.router, &mlp, (chunk.batch, chunk.tiled()))?;
        let top = layer.experts_used;
        let forced = self
            .forced_routes
            .as_ref()
            .map(|routes| {
                let mut ids = Vec::with_capacity(batch * top);
                for route in routes
                    .get(position..position + batch)
                    .context("missing forced route positions")?
                {
                    ids.extend(
                        route
                            .get(visit_index)
                            .context("missing forced route visit")?
                            .iter()
                            .map(|&id| id as u32),
                    );
                }
                Ok::<_, anyhow::Error>(device.stream.clone_htod(&ids)?)
            })
            .transpose()?;
        let scale = if config.expert_scale == 0.0 {
            1.0
        } else {
            config.expert_scale
        };
        let (chosen, mixing) = device.routes(
            &logits,
            weights.router_bias.as_ref(),
            forced.as_ref(),
            (weights.router.rows, top as u32, chunk.batch),
            scale,
        )?;
        let transfer_begin = timing.event(device)?;
        let device_routes = if let Some(ring) = ring {
            ring.download(device, &mlp, &chosen)?;
            Some((chosen, mixing))
        } else {
            let buffers = &mut run.buffers;
            let routes = top * batch;
            let chosen_rows = buffers
                .chosen
                .as_mut_slice()?
                .get_mut(..routes)
                .context("expert route buffer")?;
            if run.prefill.is_none() {
                device.stream.memcpy_dtoh(&mlp, &mut buffers.input)?;
            }
            device.stream.memcpy_dtoh(&chosen, chosen_rows)?;
            let weight_rows = buffers
                .weights
                .as_mut_slice()?
                .get_mut(..routes)
                .context("expert weight buffer")?;
            device.stream.memcpy_dtoh(&mixing, weight_rows)?;
            None
        };
        // Without event tracking cudarc no longer records the pinned buffers'
        // events, so `as_slice` would not wait for these copies. This also
        // orders the previous visit's uploads from the pinned buffers before
        // the host rewrites them.
        // The host waits on this event once per visit on the decode critical
        // path. A blocking-sync event put the thread to sleep and the driver
        // woke it 100 us or more late per visit; spinning while waiting (the
        // default event) gained about 32% decode speed (#36).
        let downloaded = if ring.is_none() {
            Some(device.stream.record_event(None)?)
        } else {
            None
        };
        let transfer_end = if ring.is_none() {
            timing.event(device)?
        } else {
            None
        };
        run.handoff = Some(Handoff {
            mlp: if run.prefill.is_some() {
                ExpertInput::Streamed(Arc::new(mlp))
            } else {
                ExpertInput::Local(mlp)
            },
            downloaded,
            device_routes,
            events: VisitEvents {
                dense_begin,
                attention_begin,
                attention_end,
                transfer_begin,
                transfer_end,
                hit_begin: None,
                hit_end: None,
                upload_begin: None,
                upload_end: None,
                post_begin: None,
                dense_end: None,
            },
            admissions: Vec::new(),
            hits: false,
            input_elements: if run.prefill.is_some() { 0 } else { len },
            expert_begin: Instant::now(),
        });
        Ok(())
    }

    /// Waits for routes, plans the visit, and queues only the CPU inputs it needs.
    fn visit_launch(
        &mut self,
        run: &mut ChunkRun,
        visit_index: usize,
        skip: Option<usize>,
    ) -> Result<()> {
        let model = self.model;
        let config = &model.config;
        let visit = model
            .schedule
            .visits()
            .get(visit_index)
            .context("invalid visit")?;
        let stage = &mut self.stage;
        let device = stage.pool.primary();
        let timing = &mut self.timing;
        let layer = model
            .layers
            .get(visit.layer)
            .context("invalid physical layer")?;
        let top = layer.experts_used;
        let routes = top * run.chunk.batch as usize;
        let handoff = run.handoff.as_mut().context("visit without dense phase")?;
        let buffers = &mut run.buffers;
        let wait_begin = Instant::now();
        handoff
            .downloaded
            .as_ref()
            .context("missing route download event")?
            .synchronize()?;
        handoff.expert_begin = Instant::now();
        let choices = buffers
            .chosen
            .as_slice()?
            .get(..routes)
            .context("expert route buffer")?;
        let work = &mut stage.expert_work;
        work.group(choices, top);
        let tiled = run.chunk.tiled();
        let stream_visit = run.prefill.as_ref().map(|_| {
            (
                visit_index,
                PrefillWork {
                    placement: &self.placement,
                    page_rows: self.context.page_rows,
                    position: run.position,
                    tokens: run.chunk.batch as usize,
                },
            )
        });
        if stream_visit.is_none() {
            handoff.events.hit_begin = timing.event(device)?;
        }
        match &mut stage.expert_cache {
            Some(cache) if buffers.hits.is_some() => {
                let (admissions, staged) = cache.plan_hits(
                    work,
                    Some((model, layer)),
                    stream_visit,
                    (visit.layer, run.position, top, tiled, skip),
                )?;
                handoff.admissions = admissions;
                if let (Some(progress), Some((_, workload))) = (&mut run.prefill, stream_visit)
                    && progress.observe(workload.tokens, staged, layer.router.rows())
                {
                    // Current weights are queued. The next visit uses the other
                    // half, so it can start uploading before its router runs.
                    cache.prefetch(model, visit_index + 1, workload)?;
                }
            }
            _ => {
                for group in &mut work.groups {
                    ExpertWork::mark_skip(group, skip);
                }
                self.uncached_stats.record_routes(work, top)?;
            }
        }
        if stream_visit.is_some() {
            let indices = work.cpu_input_rows(top)?;
            handoff.input_elements =
                buffers.download_cpu_rows(device, handoff.mlp.as_ref(), &indices, config.width)?;
            handoff.events.hit_begin = timing.event(device)?;
        }
        let mut peer_subtotals = false;
        if let Some(hit_buffers) = &mut buffers.hits {
            let split = work.primary_split();
            let batch = run.chunk.batch as usize;
            let direct = stage
                .expert_cache
                .as_ref()
                .is_some_and(|cache| cache.direct_peers() > 0);
            peer_subtotals =
                direct && split.peer > 0 && batch > VERIFY_TOKENS && split.cpu <= batch;
            let (local, foreign) = (split.local, split.cpu + split.peer);
            // A merge on GPU 0 uploads the CPU and peer rows after the last of them
            // arrives; the host merge downloads GPU 0's rows while peers still work and
            // uploads one merged row per token. Merge here when the foreign rows are few:
            // on one card about 1% of prefill routes. When a peer holds most routes the
            // late upload costs more (merging here anyway lost 2% on two cards), and the
            // foreign rows must fit the merge buffer (one row per token). A verification pass
            // has only a few rows to merge, and the extra uploads and launch cost more than
            // the host merge (prompt lookup on one card lost 7%). Both give the same bits.
            hit_buffers.merge_on_device = peer_subtotals
                || (batch > VERIFY_TOKENS && foreign <= batch && foreign < local + batch);
        }
        if let Some(cache) = &mut stage.expert_cache {
            cache.keep_peer_subtotals(peer_subtotals);
        }
        if let (Some(cache), Some(hit_buffers)) = (&mut stage.expert_cache, &mut buffers.hits) {
            let host_input = if stream_visit.is_some() {
                None
            } else {
                Some(buffers.input.as_slice()?)
            };
            let subtotal_scales = if (hit_buffers.merge_on_device && !peer_subtotals)
                || run.chunk.batch as usize <= VERIFY_TOKENS
            {
                None
            } else {
                Some(buffers.weights.as_slice()?)
            };
            handoff.hits = cache.launch_hits(
                device,
                hit_buffers,
                (&handoff.mlp, host_input),
                work,
                config,
                (top, tiled, subtotal_scales),
            )?;
            if handoff.hits {
                handoff.events.hit_end = timing.event(device)?;
            }
        }
        if timing.enabled {
            timing.expert_phases.download_wait += handoff
                .expert_begin
                .duration_since(wait_begin)
                .as_secs_f64();
        }
        Ok(())
    }

    /// Runs a visit's missed experts on the host and its cache admissions. With `next`,
    /// this thread queues that chunk's dense phase on the GPU meanwhile.
    fn visit_experts(
        &mut self,
        run: &mut ChunkRun,
        visit_index: usize,
        next: Option<(&mut ChunkRun, usize)>,
    ) -> Result<()> {
        let model = self.model;
        let visit = model
            .schedule
            .visits()
            .get(visit_index)
            .context("invalid visit")?;
        let stage = &mut self.stage;
        let layer = model
            .layers
            .get(visit.layer)
            .context("invalid physical layer")?;
        let handoff = run.handoff.as_mut().context("visit without dense phase")?;
        let admissions = std::mem::take(&mut handoff.admissions);
        let inputs = (&run.buffers, handoff.input_elements);
        let profile = self.timing.enabled;
        let Some((other, other_visit)) = next else {
            compute_prefill_experts(
                model,
                layer,
                &mut stage.expert_work,
                stage.expert_cache.as_mut(),
                admissions,
                inputs,
                profile.then_some(&mut self.timing.expert_phases),
            )?;
            run.buffers.input_downloaded = None;
            return Ok(());
        };
        // The dense phase uses none of these, so lend them to the expert thread.
        let mut work = std::mem::take(&mut stage.expert_work);
        let mut cache = stage.expert_cache.take();
        let mut phases = std::mem::take(&mut self.timing.expert_phases);
        let (computed, queued) = std::thread::scope(|scope| {
            let experts = scope.spawn(|| {
                compute_prefill_experts(
                    model,
                    layer,
                    &mut work,
                    cache.as_mut(),
                    admissions,
                    inputs,
                    profile.then_some(&mut phases),
                )
            });
            let queued = self.visit_dense(other, other_visit, None);
            (experts.join(), queued)
        });
        self.stage.expert_work = work;
        self.stage.expert_cache = cache;
        self.timing.expert_phases = phases;
        computed.map_err(|_| anyhow::anyhow!("expert thread panicked"))??;
        run.buffers.input_downloaded = None;
        queued
    }

    /// Merges a visit's expert outputs and finishes it on the GPU: the upload, the MLP
    /// convolution and the residual add.
    fn visit_post(&mut self, run: &mut ChunkRun, visit_index: usize) -> Result<()> {
        let model = self.model;
        let config = &model.config;
        let chunk = run.chunk;
        let visit = model
            .schedule
            .visits()
            .get(visit_index)
            .context("invalid visit")?;
        let stage = &mut self.stage;
        let device = stage.pool.primary();
        let timing = &mut self.timing;
        let layer = model
            .layers
            .get(visit.layer)
            .context("invalid physical layer")?;
        let top = layer.experts_used;
        let routes = top * chunk.batch as usize;
        let mut handoff = run.handoff.take().context("visit without dense phase")?;
        let buffers = &mut run.buffers;
        let hit_wait = Instant::now();
        let device_merge = buffers
            .hits
            .as_ref()
            .is_some_and(|hits| hits.merge_on_device);
        // Lent out of `buffers` so the host-merge borrow below never overlaps it.
        let mut device_hits = if device_merge {
            buffers.hits.take()
        } else {
            None
        };
        let gpu_output = buffers
            .hits
            .as_ref()
            .filter(|_| handoff.hits)
            .map(|buffers| buffers.output())
            .transpose()?;
        let device_wait = Instant::now();
        let mut gpu_outputs = vec![
            None;
            stage
                .expert_cache
                .as_ref()
                .map_or(1, ExpertCache::device_count)
        ];
        if let Some(slot) = gpu_outputs.get_mut(0) {
            *slot = gpu_output;
        }
        let peer_subtotals = device_hits.is_some()
            && stage
                .expert_cache
                .as_ref()
                .is_some_and(ExpertCache::keeps_peer_subtotals);
        let peers = match (stage.expert_cache.as_mut(), device_hits.as_mut()) {
            (Some(cache), Some(hits)) if peer_subtotals => cache.copy_peer_subtotals(
                device,
                (chunk.batch as usize, config.width),
                &mut buffers.device_output,
                hits.more_subtotals(),
            )?,
            _ => 0,
        };
        let mut peer_waits = Vec::new();
        if let Some(cache) = stage.expert_cache.as_ref().filter(|_| !peer_subtotals) {
            for ordinal in cache.peer_ordinals() {
                let peer_wait = Instant::now();
                let output = cache.peer_output(ordinal)?;
                peer_waits.push((ordinal, peer_wait.elapsed().as_secs_f64()));
                if let Some(slot) = gpu_outputs.get_mut(ordinal) {
                    *slot = output;
                }
            }
        }
        let merge_begin = Instant::now();
        let scales = buffers
            .weights
            .as_slice()?
            .get(..routes)
            .context("expert weight buffer")?;
        if let Some(hits) = &mut device_hits {
            handoff.events.upload_begin = timing.event(device)?;
            hits.merge(
                device,
                &stage.expert_work,
                scales,
                &gpu_outputs,
                (config.width, top, peers),
                &mut buffers.device_output,
            )?;
            handoff.events.upload_end = timing.event(device)?;
        } else {
            let destination = buffers.output.as_mut_slice()?;
            stage
                .expert_work
                .merge(config.width, top, scales, &gpu_outputs, destination)?;
        }
        let merge_end = Instant::now();
        if timing.enabled {
            timing.expert_phases.merge_workers +=
                merge_end.duration_since(merge_begin).as_secs_f64();
            timing.expert_phases.hit_wait += device_wait.duration_since(hit_wait).as_secs_f64();
            if timing.expert_phases.peer_hit_wait.len() < gpu_outputs.len() {
                timing
                    .expert_phases
                    .peer_hit_wait
                    .resize(gpu_outputs.len(), 0.0);
            }
            for (ordinal, wait) in peer_waits {
                if let Some(total) = timing.expert_phases.peer_hit_wait.get_mut(ordinal) {
                    *total += wait;
                }
            }
            timing.expert += merge_end.duration_since(handoff.expert_begin).as_secs_f64();
        }
        if device_hits.is_some() {
            buffers.hits = device_hits;
        }
        // All peer downloads have completed, so their input copies have too.
        // The handoff still owns the primary input.
        if run.prefill.is_some()
            && let Some(cache) = &mut stage.expert_cache
        {
            cache.release_prefill_sources();
        }
        if let Some(recorded) = &mut run.recorded {
            let choices = buffers
                .chosen
                .as_slice()?
                .get(..routes)
                .context("expert route buffer")?;
            for (dest, row) in recorded.iter_mut().zip(choices.chunks_exact(top)) {
                dest.extend(row.iter().map(|&id| id as usize));
            }
        }

        if !device_merge {
            handoff.events.upload_begin = timing.event(device)?;
            device
                .stream
                .memcpy_htod(&buffers.output, &mut buffers.device_output)?;
            handoff.events.upload_end = timing.event(device)?;
        }
        self.visit_finish(run, visit_index, handoff.events)
    }

    /// Both expert paths leave their merged row in `device_output`.
    fn visit_finish(
        &mut self,
        run: &mut ChunkRun,
        visit_index: usize,
        mut events: VisitEvents,
    ) -> Result<()> {
        let config = &self.model.config;
        let visit = self
            .model
            .schedule
            .visits()
            .get(visit_index)
            .context("invalid visit")?;
        let stage = &mut self.stage;
        let device = stage.pool.primary();
        let timing = &mut self.timing;
        let weights = stage
            .layers
            .get(visit.layer)
            .context("missing CUDA weights")?;
        let slot = stage
            .slots
            .get_mut(visit.slot)
            .context("invalid cache slot")?;
        let buffers = &run.buffers;
        let [.., conv_mlp] = &weights.conv;
        let [.., history_mlp] = &mut slot.conv;
        let mlp_out = device.conv(
            &buffers.device_output,
            conv_mlp,
            history_mlp,
            None,
            run.chunk,
            config.kernel as u32,
        )?;
        if let Some((_, rows)) = &mut self.pending {
            rows.push((visit.slot, 3, device.copy(&buffers.device_output)?));
        }
        run.carry.cur = Arc::new(device.pointwise(&run.carry.cur, &mlp_out, false)?);
        events.dense_end = timing.event(device)?;
        if timing.enabled {
            timing.pending.push(events);
        }
        if let Some(trace) = &mut run.trace {
            let rows = device.stream.clone_dtoh(&*run.carry.cur)?;
            for (dest, row) in trace.iter_mut().zip(rows.chunks_exact(config.width)) {
                dest.push(row.to_vec());
            }
        }
        timing.sample(device, &mut stage.lowest_free)
    }

    /// The output mix and logits of a chunk whose visits have all run.
    fn finish_chunk(&mut self, run: ChunkRun, output: &mut Output) -> Result<()> {
        let model = self.model;
        let config = &model.config;
        let stage = &mut self.stage;
        let device = stage.pool.primary();
        let timing = &mut self.timing;
        let ChunkRun {
            chunk,
            rows,
            buffer_set,
            carry: Carry {
                cur, blocks, stack, ..
            },
            trace,
            recorded,
            taps,
            mut features,
            buffers,
            ..
        } = run;
        let width = config.width as u32;
        let batch = chunk.batch as usize;
        let len = config.width * batch;
        if let Some(slot) = stage.expert_buffers.get_mut(buffer_set) {
            *slot = Some(buffers);
        }
        if let (Some(dest), Some(rows)) = (&mut self.recorded_routes, recorded) {
            dest.extend(rows.into_iter().flatten());
        }
        if let Some(trace) = trace {
            output.trace.extend(trace);
        } else {
            let start = timing.event(device)?;
            let sources = Sources {
                stack: &stack,
                blocks: blocks.len(),
                partial: Some(&cur),
            };
            let hidden = device.mix(sources, (&self.output_query, 0), width, chunk.batch)?;
            let hidden = device.norm(
                &hidden,
                Some(&self.output_norm),
                (width, chunk.batch),
                config.epsilon,
            )?;
            // The drafter taps every row of the normed output, so only the projection
            // below is limited to the rows the caller asked for.
            capture(
                device,
                &taps,
                model.schedule.visits().len(),
                &hidden,
                &mut features,
                len,
            )?;
            let projected = match rows {
                Logits::All => Some((hidden, chunk.batch)),
                Logits::Last | Logits::Greedy => {
                    let width = width as usize;
                    let last = hidden
                        .try_slice((batch - 1) * width..batch * width)
                        .context("last output row")?;
                    let mut row = device.buffer(width)?;
                    device.stream.memcpy_dtod(&last, &mut row)?;
                    Some((row, 1))
                }
                Logits::Skip => None,
            };
            if let Some((hidden, count)) = projected {
                let logits = device.project(
                    &self.output,
                    &hidden,
                    (count, false),
                    config.vocab as u32,
                    config.softcap,
                )?;
                if rows == Logits::Greedy {
                    let found = launch_greedy_argmax(device, &logits, config.vocab)?;
                    let transfer = timing.event(device)?;
                    let host = device.stream.clone_dtoh(&found)?;
                    let end = timing.event(device)?;
                    timing.dense += Timing::seconds(&start, &transfer)?;
                    timing.transfers += Timing::seconds(&transfer, &end)?;
                    output.greedy = Some((greedy_token(&host, config.vocab)?, logits));
                } else {
                    let transfer = timing.event(device)?;
                    let host = device.stream.clone_dtoh(&logits)?;
                    let end = timing.event(device)?;
                    timing.dense += Timing::seconds(&start, &transfer)?;
                    timing.transfers += Timing::seconds(&transfer, &end)?;
                    output
                        .logits
                        .extend(host.chunks_exact(config.vocab).map(<[f32]>::to_vec));
                }
            } else {
                let end = timing.event(device)?;
                timing.dense += Timing::seconds(&start, &end)?;
            }
            timing.sample(device, &mut stage.lowest_free)?;
        }
        self.features = features.map(|features| (features, batch));
        timing.resolve()
    }

    pub fn report(&self) -> Result<()> {
        self.write_report("inference")
    }

    fn write_report(&self, phase: &str) -> Result<()> {
        use std::io::Write;

        let mut output = std::io::stdout().lock();
        let incremental_vram = self
            .stage
            .initial_free
            .saturating_sub(self.stage.lowest_free);
        writeln!(
            output,
            "peak incremental VRAM (sampled): {:.1} MiB",
            incremental_vram as f64 / (1024.0 * 1024.0)
        )?;
        writeln!(output, "{phase} profile ({} tokens):", self.timing.tokens)?;
        let phases = &self.timing.expert_phases;
        writeln!(
            output,
            "expert download GPU interval: {:.3} s",
            phases.download
        )?;
        writeln!(
            output,
            "expert download host wait: {:.3} s",
            phases.download_wait
        )?;
        writeln!(
            output,
            "expert dispatch to first worker: {:.3} s",
            phases.dispatch
        )?;
        writeln!(
            output,
            "expert dequantization and projection span: {:.3} s",
            phases.projection_span
        )?;
        writeln!(
            output,
            "expert merge worker time: {:.3} s",
            phases.merge_workers
        )?;
        writeln!(output, "expert upload GPU interval: {:.3} s", phases.upload)?;
        writeln!(
            output,
            "GPU expert idle interval: {:.3} s ({:.3} ms/token)",
            phases.idle,
            phases.idle * 1000.0 / self.timing.tokens.max(1) as f64
        )?;
        writeln!(output, "dense GPU: {:.3} s", self.timing.dense)?;
        writeln!(output, "attention GPU: {:.3} s", self.timing.attention)?;
        writeln!(output, "expert wall: {:.3} s", self.timing.expert)?;
        let cache = self.stage.expert_cache.as_ref();
        let stats = cache.map_or(&self.uncached_stats, |cache| &cache.stats);
        writeln!(
            output,
            "expert cache: {:.2}% hits ({}/{}), {} uploads ({:.2} GiB), {} staged ({} routes), {} skipped routes",
            100.0 * stats.hits as f64 / stats.routes.max(1) as f64,
            stats.hits,
            stats.routes,
            stats.uploads,
            stats.upload_bytes as f64 / (1u64 << 30) as f64,
            stats.staged,
            stats.staged_routes,
            stats.skipped
        )?;
        writeln!(output, "misses by place: {:?}", stats.missed_by_place)?;
        if let Some(cache) = cache {
            if cache.has_peers() {
                for ordinal in cache.peer_ordinals() {
                    let hits = stats.device_hits.get(ordinal).copied().unwrap_or(0);
                    writeln!(output, "GPU {ordinal} hits: {hits}")?;
                }
            }
            writeln!(
                output,
                "GPU expert hit window: {:.3} s, host wait: {:.3} s",
                phases.gpu_hits, phases.hit_wait
            )?;
            if cache.has_peers() {
                for ordinal in cache.peer_ordinals() {
                    let wait = phases.peer_hit_wait.get(ordinal).copied().unwrap_or(0.0);
                    writeln!(output, "GPU {ordinal} host wait: {wait:.3} s")?;
                }
            }
        }
        writeln!(output, "transfers: {:.3} s", self.timing.transfers)?;
        Ok(())
    }

    pub fn report_phase(&mut self, phase: &str) -> Result<()> {
        self.write_report(phase)?;
        let devices = self
            .stage
            .expert_cache
            .as_ref()
            .map_or(0, ExpertCache::device_count);
        if let Some(cache) = self.stage.expert_cache.as_mut() {
            cache.stats.reset();
        }
        self.uncached_stats.reset();
        self.timing = Timing {
            enabled: self.timing.enabled,
            ..Timing::default()
        };
        self.timing.expert_phases.peer_hit_wait = vec![0.0; devices];
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::weights::{
        repack_expert, repack_expert_part, repack_q8, repacked_len, tests::ggml_q5_values,
    };
    use super::*;
    use crate::prefill_reference::{E2M1_INT8, quantize_block};
    use crate::tensor::{Kind, Tensor};
    use cudarc::driver::CudaContext;
    use half::{bf16, f16};

    #[test]
    fn prefill_loan_chunk_matches_the_measured_cache_table() {
        let per_token = 1 << 20;
        let slot_bytes = 4 << 20;
        let staging = 1024 << 20;
        let cases = [
            (512usize, 67usize, None),
            (768, 123, Some(512)),
            (1024, 178, Some(512)),
            (1536, 290, Some(512)),
            (2048, 402, Some(1024)),
            (3072, 624, Some(2048)),
        ];
        for (cache_mib, slots, expected) in cases {
            let lendable = slots * slot_bytes;
            let chosen = prefill_loan_chunk(8451, per_token, lendable, |_, bytes| {
                Ok(bytes
                    .saturating_add(staging)
                    .div_ceil(slot_bytes)
                    .min(slots))
            })
            .unwrap();
            assert_eq!(chosen, expected, "cache {cache_mib} MiB");
        }
    }

    #[test]
    fn prefill_loan_chunk_needs_more_slots_for_a_larger_chunk() {
        let slots = [300usize; 3];
        let mut next = slots.iter();
        let chosen = prefill_loan_chunk(8451, 1 << 20, usize::MAX, |_, _| {
            Ok(next.next().copied().unwrap_or(usize::MAX))
        })
        .unwrap();
        assert_eq!(chosen, Some(512));
    }

    #[test]
    fn prefill_loan_chunk_enforces_the_slot_ratio() {
        let lendable = 1 << 30;
        assert_eq!(
            prefill_loan_chunk(8451, 1, lendable, |_, _| Ok(112)).unwrap(),
            None
        );
        assert_eq!(
            prefill_loan_chunk(8451, 1, lendable, |_, _| Ok(113)).unwrap(),
            Some(512)
        );
    }

    #[test]
    fn prefill_loan_chunk_uses_the_largest_fitting_chunk_with_enough_slots() {
        let per_token = 1 << 20;
        let slot_bytes = 4 << 20;
        let staging = 1024 << 20;
        let lendable = 2048 << 20;
        let chosen = prefill_loan_chunk(8451, per_token, lendable, |_, bytes| {
            Ok(bytes.saturating_add(staging).div_ceil(slot_bytes).min(402))
        })
        .unwrap();
        assert_eq!(chosen, Some(1024));
        assert_eq!(
            prefill_loan_chunk(8451, per_token, slot_bytes, |_, _| Ok(402)).unwrap(),
            None
        );
        assert_eq!(
            prefill_loan_chunk(PREFILL_CHUNK, per_token, lendable, |_, _| Ok(402)).unwrap(),
            None
        );
    }

    /// CPU-only throughput of the decode miss path: one token, `misses` experts on the
    /// CPU per visit, cycling through every expert of every layer so weights come from
    /// RAM rather than the last-level cache. Prints ms per visit and weight GB/s.
    #[test]
    #[ignore = "benchmark; requires BUCLE_TEST_MODEL"]
    fn cpu_decode_miss_throughput() -> Result<()> {
        let path =
            std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
        let model = Model::load(path)?;
        let width = model.config.width;
        let input = vec![0.01f32; width];
        for misses in [1, 2, 4, 8] {
            let mut work = ExpertWork::default();
            let (mut visits, mut bytes) = (0usize, 0usize);
            let start = Instant::now();
            for round in 0..4 {
                for layer in &model.layers {
                    let top = layer.experts_used;
                    let experts = layer.router.rows();
                    // Each format's bytes per expert, from the tensors themselves.
                    let expert_bytes =
                        (layer.gate_up.range().len() + layer.down.range().len()) / experts;
                    for visit in 0..experts / misses {
                        let chosen = (0..top)
                            .map(|rank| ((visit * misses + rank + round) % experts) as u32)
                            .collect::<Vec<_>>();
                        work.group(&chosen, top);
                        for group in &mut work.groups {
                            let rank = chosen
                                .iter()
                                .position(|&id| id as usize == group.expert)
                                .context("chosen expert")?;
                            group.cache_slot = (rank >= misses).then_some(0);
                        }
                        compute_experts(&model, layer, &mut work, None, Vec::new(), &input, None)?;
                        visits += 1;
                        bytes += misses * expert_bytes;
                    }
                }
            }
            let seconds = start.elapsed().as_secs_f64();
            eprintln!(
                "{misses} CPU experts per visit: {:.3} ms per visit, {:.1} GB/s of weights",
                1000.0 * seconds / visits as f64,
                bytes as f64 / seconds / 1e9
            );
        }
        Ok(())
    }

    pub(super) fn device() -> Result<Option<Device>> {
        // SAFETY: This only probes for a loadable system CUDA driver.
        let count = if unsafe { cudarc::driver::sys::is_culib_present() } {
            match CudaContext::device_count() {
                Err(cudarc::driver::DriverError(
                    cudarc::driver::sys::CUresult::CUDA_ERROR_NO_DEVICE,
                )) => 0,
                count => count?,
            }
        } else {
            0
        };
        if count == 0 {
            eprintln!("skipping GPU kernel test: CUDA device unavailable");
            return Ok(None);
        }
        Device::new(0).map(Some)
    }

    #[test]
    #[ignore = "requires the Inkling 2 Mini GGUF and a CUDA device"]
    fn cached_decode_is_bit_deterministic() -> Result<()> {
        let path =
            std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
        let model = Model::load(path)?;
        let decode = || -> Result<Vec<u32>> {
            let mut state = CudaState::with_expert_cache(&model, 16, false, &[512])?;
            state.prefill_last(&[13225, 11, 2375])?;
            let prefill_hits = state
                .stage
                .expert_cache
                .as_ref()
                .context("missing test cache")?
                .stats
                .hits;
            let mut bits = Vec::new();
            for token in [0, 198, 47] {
                bits.extend(state.decode(token)?.into_iter().map(f32::to_bits));
            }
            assert!(
                state
                    .stage
                    .expert_cache
                    .as_ref()
                    .context("missing test cache")?
                    .stats
                    .hits
                    > prefill_hits
            );
            Ok(bits)
        };
        assert!(
            decode()? == decode()?,
            "cache-on decode logits differ between runs"
        );
        Ok(())
    }

    fn peer_page_logits(
        model: &Model,
        ordinals: Vec<usize>,
        budgets: &[usize],
    ) -> Result<Vec<u32>> {
        placed_page_logits(
            model,
            ordinals.into_iter().map(KvLocation::Gpu).collect(),
            budgets,
        )
    }

    fn placed_page_logits(
        model: &Model,
        locations: Vec<KvLocation>,
        budgets: &[usize],
    ) -> Result<Vec<u32>> {
        Ok(placed_page_run(model, locations, budgets, None)?.0)
    }

    /// Expert IDs per token, flattened as `force_routes` takes them: the first pass
    /// up to the rewind, then the replay after it.
    type PageRoutes = (Vec<usize>, Vec<usize>);

    /// Runs the page placement sequence. Without `pinned`, it records the routes it
    /// chose; with them, it forces those routes, so a rounding-level difference cannot
    /// flip a near-tie expert choice and the logits compare like the oracle gates.
    fn placed_page_run(
        model: &Model,
        locations: Vec<KvLocation>,
        budgets: &[usize],
        pinned: Option<&PageRoutes>,
    ) -> Result<(Vec<u32>, PageRoutes)> {
        let page_rows = 2 * ATTEND_SPLIT as usize;
        let mut plan = KvPlan::with_locations(3 * page_rows + 5, locations);
        plan.page_rows = page_rows;
        let loans = if budgets.iter().any(|&budget| budget != 0) {
            plan.bytes_from_page(
                1,
                budgets.len(),
                model.context_bytes_per_token(KvFormat::F16)?,
            )?
        } else {
            vec![0; budgets.len()]
        };
        let mut state = CudaState::with_page_plan(
            model,
            plan,
            1,
            false,
            (budgets, &loans),
            KvFormat::F16,
            (AttentionFormat::Q8, PrefillActivations::F32),
        )?;
        let force = |state: &mut CudaState, routes: &[usize]| -> Result<()> {
            let ids = routes
                .iter()
                .map(|&id| i32::try_from(id))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            state.force_routes(&ids)
        };
        let checkpoint = page_rows - 1;
        match pinned {
            Some((first, _)) => force(&mut state, first)?,
            None => state.record_routes(),
        }
        let mut bits = Vec::new();
        let mut record = |row: Vec<f32>| bits.extend(row.into_iter().map(f32::to_bits));
        record(state.prefill_last(&vec![13225; checkpoint])?);
        assert_eq!(state.context.pages, 1);
        state.checkpoint()?;
        for row in state.prefill(&vec![2375; 2 * page_rows])? {
            record(row);
        }
        assert_eq!(state.context.pages, 3);
        for token in [0, 198, 47] {
            record(state.decode(token)?);
        }
        assert_eq!(state.context.pages, 4);
        let first = state.take_routes();
        state.rewind()?;
        match pinned {
            Some((first, replay)) => {
                // Routes are per position; keep the first pass's up to the checkpoint.
                let per_token = first.len() / (checkpoint + 2 * page_rows + 3);
                let mut routes = first[..checkpoint * per_token].to_vec();
                routes.extend_from_slice(replay);
                force(&mut state, &routes)?;
            }
            None => state.record_routes(),
        }
        record(state.prefill_last(&[2375, 198])?);
        record(state.decode(47)?);
        let replay = state.take_routes();
        Ok((bits, (first, replay)))
    }

    fn peer_page_test_model() -> Result<Option<Model>> {
        if !unsafe { cudarc::driver::sys::is_culib_present() } {
            return Ok(None);
        }
        let count = match CudaContext::device_count() {
            Err(cudarc::driver::DriverError(
                cudarc::driver::sys::CUresult::CUDA_ERROR_NO_DEVICE,
            )) => 0,
            count => count?,
        };
        if count < 2 {
            return Ok(None);
        }
        let path =
            std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
        Ok(Some(Model::load(path)?))
    }

    #[test]
    #[ignore = "requires the Inkling 2 Mini GGUF and two CUDA devices"]
    fn peer_page_placement_preserves_logits() -> Result<()> {
        let Some(model) = peer_page_test_model()? else {
            return Ok(());
        };
        let baseline = peer_page_logits(&model, vec![0, 0, 0, 0], &[0, 0])?;
        for plan in [vec![0, 1, 0, 1], vec![0, 1, 1, 1]] {
            assert!(
                baseline == peer_page_logits(&model, plan.clone(), &[0, 0])?,
                "K/V placement {plan:?} changed logit bits"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the Inkling 2 Mini GGUF and two CUDA devices"]
    fn peer_page_placement_repeats_with_cached_experts() -> Result<()> {
        let Some(model) = peer_page_test_model()? else {
            return Ok(());
        };
        for plan in [vec![0, 0, 0, 0], vec![0, 1, 0, 1], vec![0, 1, 1, 1]] {
            let run = || peer_page_logits(&model, plan.clone(), &[512 << 20, 512 << 20]);
            assert!(run()? == run()?, "cached logit bits differ for {plan:?}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires BUCLE_TEST_MODEL and one CUDA device"]
    fn host_page_placement_matches_gpu_logits_and_repeats() -> Result<()> {
        use KvLocation::{Gpu, Host};
        let path =
            std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
        let model = Model::load(path)?;
        let (baseline, routes) = placed_page_run(&model, vec![Gpu(0); 4], &[0], None)?;
        let run = || {
            placed_page_run(
                &model,
                vec![Gpu(0), Host, Gpu(0), Host],
                &[0],
                Some(&routes),
            )
            .map(|(bits, _)| bits)
        };
        let actual = run()?;
        assert!(
            actual == run()?,
            "host placement changed logit bits between runs"
        );
        assert_eq!(baseline.len(), actual.len());
        let vocab = model.config.vocab;
        assert_eq!(baseline.len() % vocab, 0);
        for (row, (baseline, actual)) in
            baseline.chunks(vocab).zip(actual.chunks(vocab)).enumerate()
        {
            let floats =
                |bits: &[u32]| bits.iter().copied().map(f32::from_bits).collect::<Vec<_>>();
            let baseline = floats(baseline);
            let actual = floats(actual);
            let argmax = |logits: &[f32]| {
                logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i)
            };
            assert_eq!(argmax(&baseline), argmax(&actual), "row {row}");
            // Host partials use the CPU's exp and summation order, so they match the GPU
            // to rounding. Same bound as the CPU oracle gates (tools/compare/README.md).
            let norm = baseline.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>();
            let error = baseline
                .iter()
                .zip(&actual)
                .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
                .sum::<f64>();
            let relative = (error / norm.max(1e-24)).sqrt();
            assert!(relative < 1e-4, "row {row}: relative L2 {relative}");
        }
        Ok(())
    }

    #[test]
    fn loop_contrast_matches_the_formula_bit_for_bit() -> Result<()> {
        let Some(device) = device()? else {
            return Ok(());
        };
        let strong: Vec<f32> = (0..1000)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.173)
            .collect();
        let weak: Vec<f32> = (0..1000)
            .map(|i| ((i * 53 % 97) as f32 - 48.0) * 0.119)
            .collect();
        let weight = 0.3f32;
        let (a, b) = (
            device.stream.clone_htod(&strong)?,
            device.stream.clone_htod(&weak)?,
        );
        let mut out = device.buffer::<f32>(strong.len())?;
        let len = strong.len();
        launch!(
            device,
            loop_contrast,
            grid((len as u32).div_ceil(THREADS), 1, 0),
            &a,
            &b,
            &mut out,
            &weight,
            &len
        );
        let gpu = device.stream.clone_dtoh(&out)?;
        for ((g, s), w) in gpu.iter().zip(&strong).zip(&weak) {
            assert_eq!(g.to_bits(), (s + weight * (s - w)).to_bits());
        }
        Ok(())
    }

    #[test]
    fn context_capacity_grows_by_whole_pages_without_doubling() -> Result<()> {
        let limit = 43_008;
        let initial = ContextCapacity::new(limit, 1);
        assert_eq!(initial.max_pages(), 6);
        assert_eq!(initial.for_call(0, 1024)?, 1);
        assert_eq!(initial.for_call(KV_PAGE - 1, 1)?, 1);
        assert_eq!(initial.for_call(KV_PAGE, 1)?, 2);
        assert_eq!(initial.for_call(0, 20_000)?, 3);
        let later = ContextCapacity::new(limit, 3);
        assert_eq!(later.for_call(3 * KV_PAGE, 1)?, 4);
        assert_eq!(later.for_call(limit - 1, 1)?, 6);
        assert_eq!(later.for_call(1, 1)?, 3);
        assert!(later.for_call(limit, 1).is_err());
        assert!(later.for_call(usize::MAX, 1).is_err());
        assert_eq!(ContextCapacity::new(limit, 6).allocated_rows(), limit);
        let short = ContextCapacity::new(13, 1);
        assert_eq!(short.max_pages(), 1);
        assert_eq!(short.allocated_rows(), 13);
        assert_eq!(short.for_call(12, 1)?, 1);
        assert!(short.for_call(12, 2).is_err());
        Ok(())
    }

    #[test]
    fn context_capacity_stops_at_the_limit_and_lends_only_unallocated_rows() -> Result<()> {
        let token_bytes = 32 * 1024;
        for (limit, expected_page_rows) in [
            (4, &[4][..]),
            (KV_PAGE, &[KV_PAGE][..]),
            (KV_PAGE + 275, &[KV_PAGE, 275][..]),
            (3 * KV_PAGE + 1024, &[KV_PAGE, KV_PAGE, KV_PAGE, 1024][..]),
        ] {
            let plan = KvPlan::new(limit, vec![0; expected_page_rows.len()]);
            assert_eq!(
                ContextCapacity::new(limit, 1).max_pages(),
                expected_page_rows.len()
            );
            let mut allocated = 0;
            for (page, &rows) in expected_page_rows.iter().enumerate() {
                assert_eq!(page_len(limit, KV_PAGE, page), rows);
                allocated += rows;
                let context = ContextCapacity::new(limit, page + 1);
                assert_eq!(context.allocated_rows(), allocated);
                assert_eq!(
                    plan.bytes_from_page(context.pages, 1, token_bytes)?,
                    [(limit - allocated) * token_bytes]
                );
            }
        }
        Ok(())
    }

    #[test]
    fn state_requires_per_device_loans_for_unallocated_pages() -> Result<()> {
        let page_rows = 256;
        let token_bytes = 32 * 1024;
        let plan = KvPlan::with_page_rows(3 * page_rows + 5, vec![0, 1, 1, 0], page_rows);
        let bases = [0, 512 << 20, 0];
        let loans = [5 * token_bytes, page_rows * token_bytes, 0];
        assert!(validate_expert_memory(
            &plan,
            2,
            token_bytes,
            &bases,
            &loans
        )?);
        // The same total on the wrong devices must not be accepted.
        let incorrect = [loans[1], loans[0], 0];
        assert!(validate_expert_memory(&plan, 2, token_bytes, &bases, &incorrect).is_err());
        assert!(!validate_expert_memory(
            &plan,
            2,
            token_bytes,
            &[0; 3],
            &[0; 3]
        )?);
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn greedy_argmax_breaks_ties_low_and_rejects_nonfinite() -> Result<()> {
        let device = Device::new(0)?;
        let pick = |values: &[f32]| -> Result<Result<usize>> {
            let logits = device.stream.clone_htod(values)?;
            let found = launch_greedy_argmax(&device, &logits, values.len())?;
            Ok(greedy_token(
                &device.stream.clone_dtoh(&found)?,
                values.len(),
            ))
        };
        let host = |values: &[f32]| {
            values
                .iter()
                .enumerate()
                .max_by(|(left_id, left), (right_id, right)| {
                    left.total_cmp(right).then(right_id.cmp(left_id))
                })
                .map(|(id, _)| id)
        };
        let mut wide: Vec<f32> = (0..200_058)
            .map(|i| ((i * 7919) % 1000) as f32 * 0.01)
            .collect();
        wide[150_000] = 12.5;
        wide[199_999] = 12.5;
        let cases: [&[f32]; 5] = [
            &[1.0, 3.0, -0.0, 3.0, 0.0],
            &[-0.0, 0.0],
            &[0.0, -0.0],
            &[-5.0, -5.0, -7.0],
            &wide,
        ];
        for values in cases {
            assert_eq!(Some(pick(values)??), host(values));
        }
        assert!(pick(&[1.0, f32::NAN, 2.0])?.is_err());
        assert!(pick(&[1.0, f32::INFINITY])?.is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires the Inkling 2 Mini GGUF and a CUDA device"]
    fn greedy_decode_matches_host_argmax_of_the_same_row() -> Result<()> {
        let path =
            std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
        let model = Model::load(path)?;
        let mut plain = CudaState::with_expert_cache(&model, 16, false, &[512])?;
        let mut greedy = CudaState::with_expert_cache(&model, 16, false, &[512])?;
        let prompt = [13225, 11, 2375];
        let first = plain.prefill_last(&prompt)?;
        greedy.prefill_last(&prompt)?;
        let argmax = |row: &[f32]| {
            row.iter()
                .enumerate()
                .max_by(|(left_id, left), (right_id, right)| {
                    left.total_cmp(right).then(right_id.cmp(left_id))
                })
                .map(|(id, _)| id)
                .context("empty row")
        };
        let mut next = argmax(&first)?;
        for _ in 0..6 {
            let row = plain.decode(next)?;
            let picked = greedy.decode_greedy(next)?;
            let kept = greedy.greedy_logits()?;
            let bits = |values: &[f32]| values.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&kept), bits(&row));
            assert_eq!(picked, argmax(&row)?);
            next = picked;
        }
        greedy.reset()?;
        assert!(greedy.greedy_logits().is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires the Inkling 2 Mini GGUF and a CUDA device"]
    fn wrapped_sliding_ring_matches_unwrapped_ring() -> Result<()> {
        let path =
            std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
        let model = Model::load(path)?;
        let ring = model.config.window + PREFILL_CHUNK_MAX - 1;
        let pattern = [13225, 11, 2375, 0, 198, 47, 787, 4328];
        let tokens: Vec<usize> = pattern.iter().copied().cycle().take(ring + 700).collect();
        let (prompt, tail) = tokens.split_at(ring + 100);
        let long: Vec<usize> = pattern.iter().copied().cycle().skip(3).take(ring).collect();
        let limit = prompt.len() + long.len() + 16;
        let page_rows = ATTEND_SPLIT as usize;
        for format in [KvFormat::F32, KvFormat::F16] {
            let run = |sliding_rows: Option<usize>| -> Result<(Vec<u32>, bool)> {
                let mut plan =
                    KvPlan::with_page_rows(limit, vec![0; page_count(limit, page_rows)], page_rows);
                plan.sliding_rows = sliding_rows;
                let mut state = CudaState::with_page_plan(
                    &model,
                    plan,
                    page_count(limit, page_rows),
                    false,
                    (&[0], &[0]),
                    format,
                    (AttentionFormat::Q8, PrefillActivations::F32),
                )?;
                let wraps = state
                    .stage
                    .slots
                    .iter()
                    .any(|slot| slot.sliding && (slot.kv.capacity as usize) < tokens.len());
                let mut bits = Vec::new();
                let mut record = |row: Vec<f32>| bits.extend(row.into_iter().map(f32::to_bits));
                for piece in prompt.chunks(500) {
                    record(state.prefill_last(piece)?);
                }
                state.checkpoint()?;
                for replay in [false, true] {
                    record(state.decode(47)?);
                    for row in state.verify(&[787, 4328, 13225, 11])? {
                        record(row);
                    }
                    state.commit(2)?;
                    record(state.decode(2375)?);
                    if !replay {
                        state.rewind()?;
                        assert_eq!(state.position, prompt.len());
                    }
                }
                let saved = |state: &CudaState| {
                    state
                        .checkpoint
                        .as_ref()
                        .is_some_and(|checkpoint| checkpoint.rings_saved)
                };
                assert!(!saved(&state));
                state.rewind()?;
                for piece in long.chunks(500) {
                    record(state.prefill_last(piece)?);
                }
                assert_eq!(saved(&state), wraps);
                state.rewind()?;
                assert_eq!(state.position, prompt.len());
                for piece in tail.chunks(300) {
                    record(state.prefill_last(piece)?);
                }
                record(state.decode(198)?);
                Ok((bits, wraps))
            };
            let (wrapped, wraps) = run(None)?;
            assert!(wraps, "{format:?} default sliding ring did not wrap");
            let (reference, reference_wraps) = run(Some(limit))?;
            assert!(
                !reference_wraps,
                "{format:?} reference sliding ring wrapped"
            );
            assert!(
                wrapped == reference,
                "{format:?} physical sliding ring wrap changed logit bits"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the Inkling 2 Mini GGUF and a CUDA device"]
    fn growing_kv_matches_full_kv_without_expert_cache() -> Result<()> {
        let path =
            std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
        let model = Model::load(path)?;
        let limit = model.config.window + PREFILL_CHUNK_MAX + 1;
        let page_rows = ATTEND_SPLIT as usize;
        for format in [KvFormat::F32, KvFormat::F16, KvFormat::Q8] {
            let run = |pages| -> Result<Vec<u32>> {
                let plan =
                    KvPlan::with_page_rows(limit, vec![0; page_count(limit, page_rows)], page_rows);
                let mut state = CudaState::with_page_plan(
                    &model,
                    plan,
                    pages,
                    false,
                    (&[0], &[0]),
                    format,
                    (AttentionFormat::Q8, PrefillActivations::F32),
                )?;
                let mut bits = Vec::new();
                let mut record = |row: Vec<f32>| bits.extend(row.into_iter().map(f32::to_bits));
                record(state.prefill_last(&[13225; ATTEND_SPLIT as usize - 1])?);
                state.checkpoint()?;
                let saved = state.checkpoint.as_ref().context("test checkpoint")?;
                assert!(saved.stage.rings.is_empty() && !saved.rings_saved);
                for replay in [false, true] {
                    record(state.prefill_last(&[2375, 198])?);
                    assert_eq!(state.context.pages, pages.max(if replay { 3 } else { 2 }));
                    record(state.decode(47)?);
                    assert_eq!(state.context.pages, pages.max(if replay { 3 } else { 2 }));
                    // Verify requests the third page before writing any rows.
                    for row in state.verify(&[198; ATTEND_SPLIT as usize - 1])? {
                        record(row);
                    }
                    assert_eq!(state.context.pages, pages.max(3));
                    if pages == 1 {
                        assert!(
                            state
                                .prefill_last(&[11; VERIFY_TOKENS])
                                .expect_err("pending verify must block growth")
                                .to_string()
                                .contains("unresolved verification")
                        );
                    }
                    state.commit(1)?;
                    assert_eq!(state.position, page_rows + 3);
                    record(state.decode(11)?);
                    state.rewind()?;
                    assert_eq!(state.position, page_rows - 1);
                }
                Ok(bits)
            };
            let growing = run(1)?;
            assert!(
                growing == run(page_count(limit, page_rows))?,
                "{format:?} K/V growth changed logit bits"
            );
            let first_row = model.config.vocab;
            let replay = growing.get(first_row..).context("missing growth logits")?;
            let (first, second) = replay.split_at(replay.len() / 2);
            assert!(
                first == second,
                "{format:?} rewind changed logit bits after growth"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the Inkling 2 Mini GGUF and a CUDA device"]
    fn cached_decode_repeats_after_kv_growth() -> Result<()> {
        let path =
            std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
        let model = Model::load(path)?;
        let run = || -> Result<Vec<u32>> {
            let plan = KvPlan::with_page_rows(768, vec![0; 3], 256);
            let loans =
                plan.bytes_from_page(1, 1, model.context_bytes_per_token(KvFormat::F32)?)?;
            let mut state = CudaState::with_page_plan(
                &model,
                plan,
                1,
                false,
                (&[512 << 20], &loans),
                KvFormat::F32,
                (AttentionFormat::Q8, PrefillActivations::F32),
            )?;
            let slots = |state: &CudaState<'_>| {
                state
                    .expert_pool()
                    .into_iter()
                    .find(|device| device.ordinal == 0)
                    .map(|device| (device.slots, device.staging_slots))
                    .context("missing GPU 0 expert pool")
            };
            let (initial, staged) = slots(&state)?;
            let mut bits = Vec::new();
            let mut record = |row: Vec<f32>| bits.extend(row.into_iter().map(f32::to_bits));
            for prompt in [[13225; 256], [2375; 256]] {
                record(state.prefill_last(&prompt)?);
            }
            assert_eq!(state.context.pages, 2);
            let (after_prefill, staged_after_prefill) = slots(&state)?;
            assert!(after_prefill < initial);
            assert_eq!(staged_after_prefill, staged);
            for token in [0, 198, 47] {
                record(state.decode(token)?);
            }
            assert_eq!(state.context.pages, 3);
            let (after_decode, staged_after_decode) = slots(&state)?;
            assert!(after_decode < after_prefill);
            assert_eq!(staged_after_decode, staged);
            Ok(bits)
        };
        assert!(
            run()? == run()?,
            "cache-on K/V growth changed logit bits between runs"
        );
        Ok(())
    }

    fn assert_streamed_prefill_repeats(model: &Model, devices: usize) -> Result<()> {
        const TOKENS: usize = 3000;
        let prompt: Vec<_> = [13225, 11, 2375, 198, 47, 0]
            .into_iter()
            .cycle()
            .take(TOKENS)
            .collect();
        let run = || -> Result<Vec<u32>> {
            let pages = page_count(TOKENS, KV_PAGE);
            let mut state = CudaState::with_page_plan(
                model,
                KvPlan::new(TOKENS, vec![0; pages]),
                pages,
                false,
                (&vec![3072 << 20; devices], &vec![0; devices]),
                KvFormat::F16,
                (AttentionFormat::Q8, PrefillActivations::F32),
            )?;
            let row = state.prefill_last(&prompt)?;
            let cache = state
                .stage
                .expert_cache
                .as_ref()
                .context("missing expert cache")?;
            assert!(cache.stats.staged_routes > 0, "prefill did not use staging");
            Ok(row.into_iter().map(f32::to_bits).collect())
        };
        assert!(
            run()? == run()?,
            "streamed prefill logit bits differ on {devices} device(s)"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires the Inkling 2 Mini GGUF and a CUDA device"]
    fn streamed_prefill_is_bit_deterministic_on_one_device() -> Result<()> {
        let path =
            std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
        assert_streamed_prefill_repeats(&Model::load(path)?, 1)
    }

    #[test]
    #[ignore = "requires the Inkling 2 Mini GGUF and two CUDA devices"]
    fn streamed_prefill_is_bit_deterministic_on_two_devices() -> Result<()> {
        let Some(model) = peer_page_test_model()? else {
            return Ok(());
        };
        assert_streamed_prefill_repeats(&model, 2)
    }

    /// The prefill kernels for small F32 matrices (`matbatch_wide_tiles`, `matbatch_columns`)
    /// must give decode's bits for every row.
    #[test]
    fn small_f32_projections_match_single_rows_bit_for_bit() -> Result<()> {
        let Some(device) = device()? else {
            return Ok(());
        };
        let bits = |values: &[f32]| values.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let batch = 37;
        for (width, rows) in [(2304, 64), (4608, 37), (64, 300)] {
            let bytes: Vec<u8> = samples((width + rows) as u32, width * rows)
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            let matrix = if width <= 128 {
                let first = rows / 3;
                device.stacked(
                    &bytes,
                    Tensor::new(Kind::F32, &[width, first], 0)?,
                    Tensor::new(Kind::F32, &[width, rows - first], width * first * 4)?,
                )?
            } else {
                device.matrix(&bytes, Tensor::new(Kind::F32, &[width, rows], 0)?)?
            };
            let input = samples(7, width * batch);
            let all = device.stream.clone_htod(&input)?;
            let batched =
                device
                    .stream
                    .clone_dtoh(&device.mat(&matrix, &all, (batch as u32, false))?)?;
            for (token, row) in input.chunks_exact(width).zip(batched.chunks_exact(rows)) {
                let single = device.stream.clone_htod(token)?;
                let decoded =
                    device
                        .stream
                        .clone_dtoh(&device.mat(&matrix, &single, (1, false))?)?;
                assert_eq!(bits(&decoded), bits(row), "width {width}, rows {rows}");
            }
        }
        Ok(())
    }

    pub(super) fn samples(seed: u32, count: usize) -> Vec<f32> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                ((state >> 16) as f32 - 32768.0) / 32768.0
            })
            .collect()
    }

    fn near(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() < 8e-6 * (1.0 + expected.abs()),
                "{index}: {actual} vs {expected}"
            );
        }
    }

    /// Half's epsilon (2^-10) bounds each stored K/V element's relative error. A
    /// 128-wide dot, its softmax and the value sum can accumulate a few dozen of them,
    /// so allow 32 epsilons (3.1%) against the F32 result. The kernels convert on load
    /// and never compute in half, so a larger difference is a bug, not storage rounding.
    fn near_half(actual: &[f32], expected: &[f32]) {
        let tolerance = 32.0 * f32::from(f16::EPSILON);
        assert_eq!(actual.len(), expected.len());
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() < tolerance * (1.0 + expected.abs()),
                "{index}: {actual} vs {expected}"
            );
        }
    }

    /// `values` through llama.cpp's quantize_row_q8_0 and back: per 32 values, scale =
    /// max |x| / 127 rounded to FP16, code = round(x / scale) with the FP32 scale.
    fn q8_round_trip(values: &[f32]) -> Vec<f32> {
        values
            .chunks(KvFormat::Q8_BLOCK)
            .flat_map(|block| {
                let scale = block.iter().fold(0.0f32, |a, x| a.max(x.abs())) / 127.0;
                let inverse = if scale != 0.0 { 1.0 / scale } else { 0.0 };
                let stored = f32::from(f16::from_f32(scale));
                block.iter().map(move |x| (x * inverse).round() * stored)
            })
            .collect()
    }

    fn rotated_reference(values: &[f32], width: usize) -> Vec<f32> {
        let mut rotated = values.to_vec();
        for head in rotated.chunks_exact_mut(width) {
            let mut step = 1;
            while step < width {
                for group in head.chunks_exact_mut(2 * step) {
                    let (lo, hi) = group.split_at_mut(step);
                    for (a, b) in lo.iter_mut().zip(hi) {
                        (*a, *b) = (*a + *b, *a - *b);
                    }
                }
                step *= 2;
            }
            let scale = 1.0 / (width as f32).sqrt();
            for x in head {
                *x *= scale;
            }
        }
        rotated
    }

    fn q4_reference(values: &[f32], width: usize) -> (Vec<u8>, Vec<u16>, Vec<f32>) {
        let rotated = rotated_reference(values, width);
        let mut packed = Vec::new();
        let mut scales = Vec::new();
        let mut decoded = Vec::new();
        for block in rotated.as_chunks::<{ KvFormat::Q4_BLOCK }>().0 {
            let mut peak = 0.0_f32;
            for &x in block {
                if x.abs() > peak.abs() {
                    peak = x;
                }
            }
            let d = peak / -8.0;
            let id = if d == 0.0 { 0.0 } else { 1.0 / d };
            let half = f16::from_f32(d);
            scales.push(half.to_bits());
            let code = |x| 15.min((x * id + 8.5) as u8);
            for &[lo, hi] in block.as_chunks::<2>().0 {
                let (lo, hi) = (code(lo), code(hi));
                packed.push(lo | (hi << 4));
                decoded.extend([lo, hi].map(|c| (f32::from(c) - 8.0) * f32::from(half)));
            }
        }
        (packed, scales, decoded)
    }

    fn q6_reference(values: &[f32]) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
        const WIDTH: usize = KvFormat::Q6_HEAD_WIDTH;
        let rotated = rotated_reference(values, WIDTH);
        let sum = |values: [f32; WIDTH]| {
            values.as_chunks::<32>().0.iter().fold(0.0, |total, warp| {
                let mut warp = *warp;
                for offset in [16, 8, 4, 2, 1] {
                    let (lo, hi) = warp.split_at_mut(offset);
                    for (a, b) in lo.iter_mut().zip(hi) {
                        *a += *b;
                    }
                }
                total + warp[0]
            })
        };
        let mut packed = Vec::new();
        let mut gains = Vec::new();
        let mut decoded = Vec::new();
        for &head in rotated.as_chunks::<WIDTH>().0 {
            let rms = (sum(head.map(|x| x * x)) / WIDTH as f32).sqrt();
            let codes = head.map(|x| {
                let target = if rms > 0.0 {
                    x.abs() / rms * 127.0 / 3.7463
                } else {
                    0.0
                };
                let best = host_attention::Q6_LEVELS
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| {
                        (f32::from(**a) - target)
                            .abs()
                            .total_cmp(&(f32::from(**b) - target).abs())
                    })
                    .unwrap()
                    .0 as u32;
                best | if x < 0.0 { 32 } else { 0 }
            });
            let levels = codes.map(|code| {
                let level = f32::from(host_attention::Q6_LEVELS[(code & 31) as usize]);
                if code & 32 == 0 { level } else { -level }
            });
            let numerator = sum(std::array::from_fn(|i| head[i] * levels[i]));
            let denominator = sum(levels.map(|level| level * level));
            let gain = if denominator > 0.0 {
                numerator / denominator
            } else {
                0.0
            };
            gains.push(gain);
            for &[a, b, c, d] in codes.as_chunks::<4>().0 {
                let bytes = (a | (b << 6) | (c << 12) | (d << 18)).to_le_bytes();
                packed.extend_from_slice(&bytes[..3]);
            }
            decoded.extend(levels.map(|level| gain * level));
        }
        (packed, gains, decoded)
    }

    fn rotated_pages(
        device: &Device,
        format: KvFormat,
        width: usize,
        heads: usize,
        capacity: usize,
        page_rows: usize,
        pages: usize,
    ) -> Result<KvPages> {
        format.validate_head_width(width)?;
        let kernels = [(
            device.stream.context().ordinal(),
            Arc::new(RotatedKernels::load(device, format)?),
        )];
        KvPages::planned(
            device,
            format,
            width * heads,
            ContextCapacity {
                limit: capacity,
                page_rows,
                pages,
                rotated: Some(RotatedAllocation {
                    head_width: width as u32,
                    kernels: &kernels,
                }),
                full_prefill: &[],
            },
            None,
        )
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn q4_append_and_load_match_cpu_bits() -> Result<()> {
        let device = Device::new(0)?;
        let stream = &device.stream;
        let (width, heads, page_rows, rows) = (128, 2, 32, 35);
        let kv_width = width * heads;
        let mut kv = rotated_pages(&device, KvFormat::Q4, width, heads, rows, page_rows, 1)?;
        // Grow into a short second page; include a zero head and both signs of
        // tied absolute maxima in the first row of that page.
        kv.add_pages(&device, 2)?;
        let mut keys = samples(70, kv_width * rows);
        let mut values = samples(71, kv_width * rows);
        let start = kv_width * page_rows;
        keys[start..start + kv_width].fill(0.0);
        keys[start + width + 1] = 1.0;
        values[start..start + width].fill(0.0);
        values[start + 1] = -1.0;
        let kg = stream.clone_htod(&keys)?;
        let vg = stream.clone_htod(&values)?;
        device.append_kv(&kg, &vg, &kv, (0, rows as u32))?;

        let page = &mut kv.pages[1];
        let mut ckpt = page.keys.checkpoint(&device)?;
        page.keys.save(&mut ckpt, &device)?;
        let KvBuffer::Q4 { codes, scales } = &mut page.keys else {
            bail!("expected Q4 page")
        };
        stream.memset_zeros(codes)?;
        stream.memset_zeros(scales)?;
        page.keys.restore(&ckpt, &device)?;
        let check = |data: &KvBuffer, input: &[f32]| -> Result<Vec<f32>> {
            let KvBuffer::Q4 { codes, scales } = data else {
                bail!("expected Q4 page")
            };
            let (packed, half, decoded) = q4_reference(input, width);
            assert_eq!(stream.clone_dtoh(codes)?, packed);
            assert_eq!(stream.clone_dtoh(scales)?, half);
            Ok(decoded)
        };
        let keys = check(&page.keys, &keys[start..])?;
        let values = check(&page.values, &values[start..])?;
        let entry = stream.clone_htod(&[KvPageEntry {
            keys: page.keys.addresses(&device),
            values: page.values.addresses(&device),
        }])?;
        let len = keys.len() as u32;
        let mut loaded_k = device.buffer::<f32>(keys.len())?;
        let mut loaded_v = device.buffer::<f32>(values.len())?;
        let dispatch = kv.rotated_dispatch(&device)?;
        launch!(
            dispatch,
            read_rotated,
            grid((len / 4).div_ceil(THREADS), 1, 0),
            &entry,
            &mut loaded_k,
            &mut loaded_v,
            &len
        );
        for (actual, expected) in [(loaded_k, keys), (loaded_v, values)] {
            assert_eq!(
                stream
                    .clone_dtoh(&actual)?
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn q6_append_and_load_match_cpu_bits() -> Result<()> {
        let device = Device::new(0)?;
        let stream = &device.stream;
        let (width, heads, page_rows, rows) = (KvFormat::Q6_HEAD_WIDTH, 2, 32, 35);
        let kv_width = width * heads;
        let mut kv = rotated_pages(&device, KvFormat::Q6, width, heads, rows, page_rows, 1)?;
        kv.add_pages(&device, 2)?;
        let mut keys = samples(70, kv_width * rows);
        let mut values = samples(71, kv_width * rows);
        let start = kv_width * page_rows;
        keys[start..start + kv_width].fill(0.0);
        keys[start + width + 1] = 1.0;
        values[start..start + width].fill(0.0);
        values[start + 1] = -1.0;
        let kg = stream.clone_htod(&keys)?;
        let vg = stream.clone_htod(&values)?;
        device.append_kv(&kg, &vg, &kv, (0, rows as u32))?;

        let page = &mut kv.pages[1];
        let mut ckpt = page.keys.checkpoint(&device)?;
        page.keys.save(&mut ckpt, &device)?;
        let KvBuffer::Q6 { codes, scales } = &mut page.keys else {
            bail!("expected Q6 page")
        };
        stream.memset_zeros(codes)?;
        stream.memset_zeros(scales)?;
        page.keys.restore(&ckpt, &device)?;
        let assert_close = |actual: f32, expected: f32| {
            assert!(
                (actual - expected).abs() <= 1e-6 * expected.abs(),
                "got {actual}, expected {expected}"
            );
        };
        let check = |data: &KvBuffer, input: &[f32]| -> Result<Vec<f32>> {
            let KvBuffer::Q6 { codes, scales } = data else {
                bail!("expected Q6 page")
            };
            let (packed, gains, decoded) = q6_reference(input);
            assert_eq!(stream.clone_dtoh(codes)?, packed);
            let actual = stream.clone_dtoh(scales)?;
            assert_eq!(actual.len(), gains.len());
            for (actual, expected) in actual.into_iter().zip(gains) {
                assert_close(actual, expected);
            }
            Ok(decoded)
        };
        let keys = check(&page.keys, &keys[start..])?;
        let values = check(&page.values, &values[start..])?;
        let entry = stream.clone_htod(&[KvPageEntry {
            keys: page.keys.addresses(&device),
            values: page.values.addresses(&device),
        }])?;
        let len = keys.len() as u32;
        let mut loaded_k = device.buffer::<f32>(keys.len())?;
        let mut loaded_v = device.buffer::<f32>(values.len())?;
        let dispatch = kv.rotated_dispatch(&device)?;
        launch!(
            dispatch,
            read_rotated,
            grid((len / 4).div_ceil(THREADS), 1, 0),
            &entry,
            &mut loaded_k,
            &mut loaded_v,
            &len
        );
        for (actual, expected) in [(loaded_k, keys), (loaded_v, values)] {
            for (actual, expected) in stream.clone_dtoh(&actual)?.into_iter().zip(expected) {
                assert_close(actual, expected);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn q4_rotation_is_its_own_inverse() -> Result<()> {
        check_kv_rotation(KvFormat::Q4, &[32, 64, 128])
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn q6_rotation_is_its_own_inverse() -> Result<()> {
        check_kv_rotation(KvFormat::Q6, &[KvFormat::Q6_HEAD_WIDTH])
    }

    fn check_kv_rotation(format: KvFormat, widths: &[usize]) -> Result<()> {
        let device = Device::new(0)?;
        for &width in widths {
            let kv = rotated_pages(&device, format, width, 2, 1, 32, 1)?;
            let input = samples(72, width * 3 * 5);
            let gpu = device.stream.clone_htod(&input)?;
            let rotated = device.rotate_q4(&gpu, &kv, 3, 5)?;
            let restored = device.rotate_q4(&rotated, &kv, 3, 5)?;
            for (actual, expected) in device.stream.clone_dtoh(&restored)?.into_iter().zip(input) {
                assert!((actual - expected).abs() <= 1e-6);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn q4_attention_matches_f32_within_quantization_error() -> Result<()> {
        let device = Device::new(0)?;
        let stream = &device.stream;
        // Cross a page boundary in the generic, split and tiled paths.
        for (width, batch) in [(64, 5), (128, 5), (128, 13)] {
            let (heads, kv_heads, position, page_rows, rel_width, extent) = (6, 2, 30, 32, 16, 17);
            let rows = position + batch;
            let shape = [width, heads, kv_heads, rel_width, extent, rows].map(|x| x as u32);
            let range = (position as u32, batch as u32, false);
            let q = stream.clone_htod(&samples(73, width * heads * batch))?;
            let k = stream.clone_htod(&samples(74, width * kv_heads * rows))?;
            let v = stream.clone_htod(&samples(75, width * kv_heads * rows))?;
            let rel = stream.clone_htod(&samples(76, rel_width * heads * batch))?;
            let sinks = stream.clone_htod(&samples(77, heads * batch))?;
            let table = stream.clone_htod(&samples(78, rel_width * extent))?;
            let fp32 = KvPages::new(&device, KvFormat::F32, width * kv_heads, rows, page_rows, 2)?;
            let q4 = rotated_pages(&device, KvFormat::Q4, width, kv_heads, rows, page_rows, 2)?;
            for pages in [&fp32, &q4] {
                device.append_kv(&k, &v, pages, (0, rows as u32))?;
            }
            let q_rotated = device.rotate_q4(&q, &q4, heads as u32, batch as u32)?;
            let expected = device.attend([&q, &rel, &sinks, &table], &fp32, shape, range)?;
            let rotated = device.attend([&q_rotated, &rel, &sinks, &table], &q4, shape, range)?;
            let actual = device.rotate_q4(&rotated, &q4, heads as u32, batch as u32)?;
            let expected = stream.clone_dtoh(&expected)?;
            let actual = stream.clone_dtoh(&actual)?;
            // Unit-range inputs, 30+ causal keys: absolute RMS error <= 0.04
            // and no single output channel can deviate by more than 0.12.
            let mut squared = 0.0;
            for (&a, &b) in actual.iter().zip(&expected) {
                let error = (a - b).abs();
                assert!(error <= 0.12, "{a} vs {b}");
                squared += error * error;
            }
            let rms = (squared / actual.len() as f32).sqrt();
            assert!(rms <= 0.04, "Q4 attention RMS error {rms}");
        }
        Ok(())
    }

    fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(a, b)| a * b).sum()
    }

    fn rms(values: &[f32]) -> Vec<f32> {
        let scale = (dot(values, values) / values.len() as f32 + MIX_EPSILON)
            .sqrt()
            .recip();
        values.iter().map(|x| x * scale).collect()
    }

    fn sigmoid(value: f32) -> f32 {
        1.0 / (1.0 + (-value).exp())
    }

    #[test]
    fn repacked_q8_matches_cpu_and_decode_matches_prefill() -> Result<()> {
        // 37 rows is not a multiple of the four rows per block, and a batch of 9 leaves a
        // partial tile of four tokens.
        let width = 384;
        let rows = 37;
        let batch = 9;
        let bytes: Vec<_> = samples(23, rows * width)
            .as_chunks::<32>()
            .0
            .iter()
            .flat_map(|block| {
                let scale = f16::from_f32(block[0] * 0.01);
                scale
                    .to_le_bytes()
                    .into_iter()
                    .chain(block.iter().map(|x| (x * 127.0) as i8 as u8))
            })
            .collect();
        let tensor = Tensor::new(Kind::Q8, &[width, rows], 0)?;
        let mut packed = vec![0; bytes.len()];
        repack_q8(&bytes, width, rows, &mut packed)?;
        assert_eq!(packed[..32], bytes[2..34]);
        assert_eq!(packed[rows * width..rows * width + 2], bytes[..2]);

        let input = samples(29, batch * width);
        let expected = input
            .chunks_exact(width)
            .map(|token| tensor.matvec(&bytes, token))
            .collect::<Result<Vec<_>>>()?;
        let Some(device) = device()? else {
            return Ok(());
        };
        let matrix = device.matrix(&bytes, tensor)?;
        assert_eq!(matrix.kind, KIND_Q8_REPACKED);
        let all = device.stream.clone_htod(&input)?;
        let batched =
            device
                .stream
                .clone_dtoh(&device.mat(&matrix, &all, (batch as u32, false))?)?;
        near(&batched, &expected.concat());
        for (token, row) in input.chunks_exact(width).zip(batched.chunks_exact(rows)) {
            let single = device.stream.clone_htod(token)?;
            let decoded = device
                .stream
                .clone_dtoh(&device.mat(&matrix, &single, (1, false))?)?;
            assert_eq!(
                decoded.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                row.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "decode and prefill rows must match bit for bit"
            );
        }
        // Projecting fewer rows than are stored, as the LM head does for padded vocabulary.
        let first = device.stream.clone_htod(&input[..width])?;
        let partial = device.project(&matrix, &first, (1, false), rows as u32 - 5, 0.0)?;
        near(
            &device.stream.clone_dtoh(&partial)?,
            &expected[0][..rows - 5],
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn batched_q8_rows_match_single_token_bits() -> Result<()> {
        // 1,000 rows leave 62 full 16-row blocks and 8 rows; 1,003 also leaves the last
        // warp partly out of range.
        let width = 2304;
        let Some(device) = device()? else {
            return Ok(());
        };
        let matrix = |seed: u32, rows: usize| -> Result<Matrix> {
            let bytes: Vec<u8> = samples(seed, rows * width)
                .as_chunks::<32>()
                .0
                .iter()
                .flat_map(|block| {
                    let scale = f16::from_f32(block[0] * 0.01);
                    scale
                        .to_le_bytes()
                        .into_iter()
                        .chain(block.iter().map(|x| (x * 127.0) as i8 as u8))
                })
                .collect();
            let tensor = Tensor::new(Kind::Q8, &[width, rows], 0)?;
            let matrix = device.matrix(&bytes, tensor)?;
            assert_eq!(matrix.kind, KIND_Q8_REPACKED);
            Ok(matrix)
        };
        let first = matrix(23, 1000)?;
        let second = matrix(29, 1003)?;
        let bits = |values: &[f32]| values.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for batch in [2u32, 3, 4, 5, 8] {
            let input = samples(31 + batch, batch as usize * width);
            let all = device.stream.clone_htod(&input)?;
            let batched = device
                .stream
                .clone_dtoh(&device.mat(&first, &all, (batch, false))?)?;
            for (token, row) in input
                .chunks_exact(width)
                .zip(batched.chunks_exact(first.rows as usize))
            {
                let single = device.stream.clone_htod(token)?;
                let expected =
                    device
                        .stream
                        .clone_dtoh(&device.mat(&first, &single, (1, false))?)?;
                assert_eq!(
                    bits(row),
                    bits(&expected),
                    "batch {batch}: single and batched Q8_0 rows differ"
                );
            }
            let batched = device.mats(&[&first, &second], &all, (batch, false))?;
            for (token, values) in input.chunks_exact(width).enumerate() {
                let single = device.stream.clone_htod(values)?;
                let expected = device.mats(&[&first, &second], &single, (1, false))?;
                for (index, (output, expected)) in batched.iter().zip(&expected).enumerate() {
                    let rows = [first.rows, second.rows][index] as usize;
                    let output = device.stream.clone_dtoh(output)?;
                    let expected = device.stream.clone_dtoh(expected)?;
                    assert_eq!(
                        bits(&output[token * rows..(token + 1) * rows]),
                        bits(&expected),
                        "batch {batch}: single and batched multi-projection rows differ \
                         for matrix {index}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn q5_matvec_and_matbatch_match_cpu_and_each_other() -> Result<()> {
        let (width, rows, batch) = (1184, 37, 9);
        let bytes: Vec<u8> = samples(61, width * rows)
            .as_chunks::<32>()
            .0
            .iter()
            .flat_map(|block| {
                f16::from_f32(block[0] * 0.01)
                    .to_le_bytes()
                    .into_iter()
                    .chain(block.iter().map(|x| (x * 127.0) as i8 as u8))
            })
            .collect();
        let weights = ggml_q5_values(&bytes);
        let tensor = Tensor::new(Kind::Q8, &[width, rows], 0)?;
        let Some(device) = device()? else {
            return Ok(());
        };
        let matrix = device.attention_matrix(&bytes, tensor, AttentionFormat::Q5)?;
        assert_eq!(matrix.kind, KIND_Q5_REPACKED);
        let input = samples(67, width * batch);
        let all = device.stream.clone_htod(&input)?;
        let batched =
            device
                .stream
                .clone_dtoh(&device.mat(&matrix, &all, (batch as u32, false))?)?;
        let grouped = device.mats(&[&matrix, &matrix], &all, (batch as u32, false))?;
        let bits = |values: &[f32]| values.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for output in &grouped {
            assert_eq!(bits(&device.stream.clone_dtoh(output)?), bits(&batched));
        }
        for (token, row) in input.chunks_exact(width).zip(batched.chunks_exact(rows)) {
            let single = device.stream.clone_htod(token)?;
            let decoded = device
                .stream
                .clone_dtoh(&device.mat(&matrix, &single, (1, false))?)?;
            // The kernel scales each 32-value block dot, the reference each weight, so
            // bound the rounding by the dot's absolute magnitude rather than its value.
            for (w, &actual) in weights.chunks_exact(width).zip(&decoded) {
                let magnitude: f32 = w.iter().zip(token).map(|(w, x)| (w * x).abs()).sum();
                let expected = dot(w, token);
                assert!(
                    (actual - expected).abs() < 1e-6 * (1.0 + magnitude),
                    "{actual} vs {expected}, magnitude {magnitude}"
                );
            }
            assert_eq!(bits(&decoded), bits(row));
            for output in device.mats(&[&matrix, &matrix], &single, (1, false))? {
                assert_eq!(bits(&device.stream.clone_dtoh(&output)?), bits(row));
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn prefill_quantizer_matches_cpu_bits() -> Result<()> {
        let Some(device) = device()? else {
            return Ok(());
        };
        // Include incomplete launch blocks, a zero scale, exact half ties, and
        // values small enough that their scales would underflow in FP16.
        let mut input = samples(67, 11 * 32);
        input[..32].fill(-0.0);
        input[32..37].copy_from_slice(&[127.0, -0.5, 0.5, -2.5, 2.5]);
        input[64..96].iter_mut().for_each(|x| *x *= 1e-8);
        let gpu = device.stream.clone_htod(&input)?;
        let Q8Activations { codes, scales } = device.quantize_prefill(&gpu.as_view())?;
        let codes = device.stream.clone_dtoh(&codes)?;
        let scales = device.stream.clone_dtoh(&scales)?;
        for ((input, codes), scale) in input
            .as_chunks::<32>()
            .0
            .iter()
            .zip(codes.as_chunks::<32>().0)
            .zip(scales)
        {
            let (expected_scale, expected_codes) = quantize_block(input);
            assert_eq!(scale.to_bits(), expected_scale.to_bits());
            assert_eq!(*codes, expected_codes);
        }
        Ok(())
    }

    fn prefill_dot(kind: Kind, row: &[u8], activations: &[(f32, [i8; 32])]) -> f64 {
        let (factor, groups, columns, bytes) = if matches!(kind, Kind::Nv4) {
            let (factor, groups) = row.split_first_chunk::<4>().unwrap();
            (f64::from(f32::from_le_bytes(*factor)), groups, 16, 9)
        } else {
            (1.0, row, 32, 34)
        };
        let mut result = 0.0;
        for (group, weights) in groups.chunks_exact(bytes).enumerate() {
            let (x_scale, x_codes) = &activations[group * columns / 32];
            let x_codes = &x_codes[group * columns % 32..][..columns];
            let scale = if matches!(kind, Kind::Nv4) {
                f64::from(crate::tensor::e4m3(weights[0])) * 0.5
            } else {
                f64::from(f16::from_le_bytes([weights[0], weights[1]]).to_f32())
            };
            let dot: i32 = x_codes
                .iter()
                .enumerate()
                .map(|(k, &x)| {
                    let w = if matches!(kind, Kind::Nv4) {
                        E2M1_INT8[usize::from((weights[1 + k / 2] >> (4 * (k % 2))) & 15)]
                    } else {
                        weights[2 + k] as i8
                    };
                    i32::from(w) * i32::from(x)
                })
                .sum();
            result += f64::from(dot) * (scale * f64::from(*x_scale));
        }
        result * factor
    }

    fn assert_prefill_dot(actual: &[f32], expected: &[f64], rows: usize, kind: Kind, kernel: &str) {
        assert_eq!(actual.len(), expected.len(), "{kind:?} {kernel}");
        for (actual, expected) in actual.chunks_exact(rows).zip(expected.chunks_exact(rows)) {
            let squared_error: f64 = actual
                .iter()
                .zip(expected)
                .map(|(&a, e)| (f64::from(a) - e).powi(2))
                .sum();
            let squared_norm: f64 = expected.iter().map(|e| e * e).sum();
            assert!(
                squared_error.sqrt() <= 1e-5 * squared_norm.sqrt(),
                "{kind:?} {kernel}: relative L2 error {}",
                (squared_error / squared_norm).sqrt()
            );
        }
    }

    fn dequantized_prefill_dot(weights: &[f32], activations: &[(f32, [i8; 32])]) -> f64 {
        weights
            .as_chunks::<32>()
            .0
            .iter()
            .zip(activations)
            .map(|(weights, (scale, codes))| {
                let dot: f64 = weights
                    .iter()
                    .zip(codes)
                    .map(|(&w, &x)| f64::from(w) * f64::from(x))
                    .sum();
                dot * f64::from(*scale)
            })
            .sum()
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn tiled_dp4a_projections_match_fp64_quantized_dots() -> Result<()> {
        let Some(mut device) = device()? else {
            return Ok(());
        };
        device.prefill_activations = PrefillActivations::Q8;
        let (first, second, rows) = (69u32, 17u32, 67usize);
        let batch = first + second;
        for (kind, width) in [(Kind::Q8, 1152), (Kind::Nv4, 96), (Kind::Q5K, 512)]
            .into_iter()
            .chain(SMALL_IQ.map(|kind| (kind, 512)))
        {
            let values = samples(71, width * rows);
            let k_quant =
                matches!(kind, Kind::Q5K).then(|| k_dense_bytes(width, rows, 176, &[0, 2]));
            let raw = k_quant
                .or_else(|| small_iq_bytes(kind, &values))
                .unwrap_or_else(|| {
                    let mut raw = Vec::new();
                    for (r, values) in values.chunks_exact(width).enumerate() {
                        if matches!(kind, Kind::Q8) {
                            for block in values.as_chunks::<32>().0 {
                                raw.extend(f16::from_f32(block[0] * 0.01).to_le_bytes());
                                raw.extend(block.iter().map(|x| (x * 128.0) as i8 as u8));
                            }
                        } else {
                            raw.extend((0.5_f32 + r as f32 * 0.03).to_le_bytes());
                            for block in values.as_chunks::<16>().0 {
                                raw.push(((block[0].abs() * 128.0) as u8).min(126));
                                let nibble = |x: f32| ((x + 1.0) * 8.0) as u8 & 15;
                                raw.extend(
                                    block
                                        .as_chunks::<2>()
                                        .0
                                        .iter()
                                        .map(|&[a, b]| nibble(a) | (nibble(b) << 4)),
                                );
                            }
                        }
                    }
                    raw
                });
            let raw_len = raw.len();
            let (tensor, raw, matrix) = expert_fixture(&device, kind, (width, rows), raw)?;
            // The independent CPU decoder includes the expert factor and the
            // sub-block scales. Dequantized IQ weights differ only by FP32 rounding.
            let iq_weights = (is_small_iq(kind) || matches!(kind, Kind::Q5K))
                .then(|| tensor.values(&raw))
                .transpose()?;
            let raw = &raw[..raw_len];
            let input = samples(73, batch as usize * width);
            let expected: Vec<f64> = input
                .chunks_exact(width)
                .flat_map(|input| {
                    let activations: Vec<_> = input
                        .as_chunks::<32>()
                        .0
                        .iter()
                        .map(quantize_block)
                        .collect();
                    let iq_weights = iq_weights.as_deref();
                    raw.chunks_exact(raw.len() / rows)
                        .enumerate()
                        .map(move |(row, bytes)| match iq_weights {
                            Some(weights) => dequantized_prefill_dot(
                                &weights[row * width..][..width],
                                &activations,
                            ),
                            None => prefill_dot(kind, bytes, &activations),
                        })
                })
                .collect();
            let input = device.stream.clone_htod(&input)?;
            if matches!(kind, Kind::Q8) {
                let single = device.mat(&matrix, &input, (batch, true))?;
                let single = device.stream.clone_dtoh(&single)?;
                assert_prefill_dot(&single, &expected, rows, kind, "tiled_q8r_dp4a");
                for output in device.mats(&[&matrix, &matrix], &input, (batch, true))? {
                    let actual = device.stream.clone_dtoh(&output)?;
                    assert!(
                        actual
                            .iter()
                            .zip(&single)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{kind:?} tiled_multi_q8r_dp4a differs from tiled_q8r_dp4a"
                    );
                }
            }
            // The second run reads codes and scales at a nonzero offset, and
            // its blockIdx.y == 1 tile must skip the short task.
            let ptr = matrix.data.device_ptr(&device.stream).0;
            let tasks = device.stream.clone_htod(&[
                ptr,
                u64::from(first) << 32,
                0,
                0,
                ptr,
                (u64::from(second) << 32) | u64::from(first),
            ])?;
            let mut out = device.buffer(expected.len())?;
            device.experts(
                matrix.kind,
                &tasks.as_view(),
                &input.as_view(),
                &mut out,
                (matrix.width, matrix.rows),
                (first, 3),
                (true, false),
            )?;
            let kernel = match kind {
                Kind::Q8 => "experts_tiled_q8r_dp4a",
                Kind::Nv4 => "experts_tiled_nv4r_dp4a",
                Kind::Iq2Xxs => "experts_tiled_iq2xxs_dp4a",
                Kind::Iq2Xs => "experts_tiled_iq2xs_dp4a",
                Kind::Iq2S => "experts_tiled_iq2s_dp4a",
                Kind::Iq3Xxs => "experts_tiled_iq3xxs_dp4a",
                Kind::Q5K => "experts_tiled_q5k_dp4a",
                _ => unreachable!(),
            };
            assert_prefill_dot(
                &device.stream.clone_dtoh(&out)?,
                &expected,
                rows,
                kind,
                kernel,
            );
        }
        let width = 768;
        let input = samples(73, batch as usize * width);
        let gpu = device.stream.clone_htod(&input)?;
        for (kind, kernel, block_bytes, scale_offsets) in [
            (Kind::Q4K, "tiled_q4k_dp4a", 144, &[0, 2][..]),
            (Kind::Q5K, "tiled_q5k_dp4a", 176, &[0, 2][..]),
            (Kind::Q6K, "tiled_q6k_dp4a", 210, &[208][..]),
        ] {
            let raw = k_dense_bytes(width, rows, block_bytes, scale_offsets);
            let tensor = Tensor::new(kind, &[width, rows], 0)?;
            let matrix = device.matrix(&raw, tensor)?;
            let weights = tensor.values(&raw)?;
            let expected: Vec<_> = input
                .chunks_exact(width)
                .flat_map(|token| {
                    let activations: Vec<_> = token
                        .as_chunks::<32>()
                        .0
                        .iter()
                        .map(quantize_block)
                        .collect();
                    weights
                        .chunks_exact(width)
                        .map(move |row| dequantized_prefill_dot(row, &activations))
                })
                .collect();
            let actual = device.mat(&matrix, &gpu, (batch, true))?;
            assert_prefill_dot(
                &device.stream.clone_dtoh(&actual)?,
                &expected,
                rows,
                kind,
                kernel,
            );
        }
        Ok(())
    }

    fn iq4_nl_bytes(values: &[f32]) -> Vec<u8> {
        values
            .as_chunks::<32>()
            .0
            .iter()
            .flat_map(|block| {
                let code = |x: f32| ((x + 1.0) * 8.0) as u8 & 15;
                f16::from_f32(block[0] * 0.01)
                    .to_le_bytes()
                    .into_iter()
                    .chain((0..16).map(move |j| code(block[j]) | (code(block[j + 16]) << 4)))
            })
            .collect()
    }

    const SMALL_IQ: [Kind; 4] = [Kind::Iq2Xxs, Kind::Iq2Xs, Kind::Iq2S, Kind::Iq3Xxs];
    const EXPERT_FACTOR: f32 = 0.8123;

    fn is_small_iq(kind: Kind) -> bool {
        matches!(kind, Kind::Iq2Xxs | Kind::Iq2Xs | Kind::Iq2S | Kind::Iq3Xxs)
    }

    fn small_iq_bytes(kind: Kind, values: &[f32]) -> Option<Vec<u8>> {
        let bytes = match kind {
            Kind::Iq2Xxs => 66,
            Kind::Iq2Xs => 74,
            Kind::Iq2S => 82,
            Kind::Iq3Xxs => 98,
            _ => return None,
        };
        Some(
            values
                .as_chunks::<256>()
                .0
                .iter()
                .flat_map(|block| {
                    f16::from_f32(block[0] * 0.01)
                        .to_le_bytes()
                        .into_iter()
                        .chain(block[1..bytes - 1].iter().map(|x| (x * 127.0) as i8 as u8))
                })
                .collect(),
        )
    }

    fn q8_expert_bytes(values: &[f32]) -> Vec<u8> {
        values
            .as_chunks::<32>()
            .0
            .iter()
            .flat_map(|block| {
                f16::from_f32(block[0] * 0.01)
                    .to_le_bytes()
                    .into_iter()
                    .chain(block.iter().map(|x| (x * 127.0) as i8 as u8))
            })
            .collect()
    }

    fn expert_fixture(
        device: &Device,
        kind: Kind,
        (width, rows): (usize, usize),
        mut map: Vec<u8>,
    ) -> Result<(Tensor, Vec<u8>, Matrix)> {
        let mut tensor = Tensor::new(kind, &[width, rows, 1], 0)?;
        let raw_len = map.len();
        if is_small_iq(kind) {
            tensor = tensor.with_factors(Tensor::new(Kind::F32, &[1], raw_len)?, 1)?;
            map.extend(EXPERT_FACTOR.to_le_bytes());
        }
        let mut packed = vec![0; repacked_len(kind, raw_len, rows)];
        let matrix = Matrix {
            kind: repack_expert_part(tensor, &map, 0, (width, rows), &mut packed)?,
            data: device.stream.clone_htod(&packed)?,
            width: width as u32,
            rows: rows as u32,
        };
        Ok((tensor, map, matrix))
    }

    // Two tasks with nonzero second output offset and an empty task like the decode
    // planner emits for misses. Each hit should match the single-matrix launch.
    fn check_grouped_expert(
        device: &Device,
        kind: Kind,
        matrix: &Matrix,
        (batch, tiled, shared_input): (u32, bool, bool),
        input: &[f32],
        expected: &[f32],
    ) -> Result<()> {
        let (pointer, _) = matrix.data.device_ptr(&device.stream);
        let run = u64::from(batch) << 32;
        let tasks =
            device
                .stream
                .clone_htod(&[pointer, run, 0, 0, pointer, run | u64::from(batch)])?;
        let input = if shared_input {
            input.to_vec()
        } else {
            input.repeat(2)
        };
        let input = device.stream.clone_htod(&input)?;
        let mut out = device.buffer(2 * expected.len())?;
        device.experts(
            matrix.kind,
            &tasks.as_view(),
            &input.as_view(),
            &mut out,
            (matrix.width, matrix.rows),
            (batch, 3),
            (tiled, shared_input),
        )?;
        let actual = device.stream.clone_dtoh(&out)?;
        for output in actual.chunks_exact(expected.len()) {
            assert!(
                output
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "grouped {kind:?} expert (tiled={tiled}, shared_input={shared_input}, activations={:?}) differs from its single-matrix reference",
                device.prefill_activations
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn native_expert_kernels_match_cpu_and_decode_matches_prefill() -> Result<()> {
        let rows = 7;
        let batch = 6;
        let bytes_of = |kind: Kind, width: usize, values: &[f32]| -> Vec<u8> {
            values
                .chunks_exact(width)
                .enumerate()
                .flat_map(|(row, row_values)| {
                    let mut out = Vec::new();
                    if matches!(kind, Kind::Nv4) {
                        out.extend((0.5f32 + row as f32 * 0.1).to_le_bytes());
                        for block in row_values.as_chunks::<16>().0 {
                            out.push(0x30 + (block[0].abs() * 15.0) as u8 % 16);
                            out.extend(block.as_chunks::<2>().0.iter().map(|pair| {
                                let code = |x: f32| {
                                    ((x.abs() * 7.0) as u8 & 7) | if x < 0.0 { 8 } else { 0 }
                                };
                                code(pair[0]) | (code(pair[1]) << 4)
                            }));
                        }
                    } else {
                        for block in row_values.as_chunks::<32>().0 {
                            out.push(124 + (block[0].abs() * 6.0) as u8);
                            out.extend(block.iter().map(|x| {
                                ((x.abs() * 120.0) as u8 & 0x7E) | if *x < 0.0 { 0x80 } else { 0 }
                            }));
                        }
                    }
                    out
                })
                .collect()
        };
        let Some(device) = device()? else {
            return Ok(());
        };
        for kind in [Kind::Q8, Kind::Nv4, Kind::Mx8, Kind::Iq4Nl, Kind::Q5K]
            .into_iter()
            .chain(SMALL_IQ)
        {
            // The small IQ formats require full 256-value blocks. Keep the
            // partial final warp step at the model's down width for the others.
            let width = if is_small_iq(kind) || matches!(kind, Kind::Q5K) {
                1280
            } else {
                1152
            };
            let values = samples(31, rows * width);
            let input = samples(37, batch * width);
            let raw = match kind {
                Kind::Q8 => q8_expert_bytes(&values),
                Kind::Iq4Nl => iq4_nl_bytes(&values),
                Kind::Q5K => k_dense_bytes(width, rows, 176, &[0, 2]),
                _ => {
                    small_iq_bytes(kind, &values).unwrap_or_else(|| bytes_of(kind, width, &values))
                }
            };
            let (tensor, bytes, matrix) = expert_fixture(&device, kind, (width, rows), raw)?;
            let expected = input
                .chunks_exact(width)
                .map(|token| tensor.matvec(&bytes, token))
                .collect::<Result<Vec<_>>>()?;
            let all = device.stream.clone_htod(&input)?;
            let batched =
                device
                    .stream
                    .clone_dtoh(&device.mat(&matrix, &all, (batch as u32, false))?)?;
            // Reordered FP32 sums: bound the error by each row's sum of absolute products.
            let weights = tensor.values(&bytes)?;
            for (token, (row, expected)) in input
                .chunks_exact(width)
                .zip(batched.chunks_exact(rows).zip(&expected))
            {
                for ((&actual, &expected), weights) in
                    row.iter().zip(expected).zip(weights.chunks_exact(width))
                {
                    let scale: f32 = weights.iter().zip(token).map(|(w, x)| (w * x).abs()).sum();
                    assert!(
                        (actual - expected).abs() <= 1e-6 * scale.max(1.0),
                        "{kind:?}: {actual} vs {expected} (sum of |terms| {scale})"
                    );
                }
            }
            for (token, row) in input.chunks_exact(width).zip(batched.chunks_exact(rows)) {
                let single = device.stream.clone_htod(token)?;
                let decoded =
                    device
                        .stream
                        .clone_dtoh(&device.mat(&matrix, &single, (1, false))?)?;
                assert_eq!(
                    decoded.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    row.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "{kind:?}: decode and prefill rows must match bit for bit"
                );
            }
            for shared_input in [false, true] {
                check_grouped_expert(
                    &device,
                    kind,
                    &matrix,
                    (1, false, shared_input),
                    &input[..width],
                    &batched[..rows],
                )?;
            }
            check_grouped_expert(
                &device,
                kind,
                &matrix,
                (batch as u32, false, false),
                &input,
                &batched,
            )?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn tiled_projections_match_cpu() -> Result<()> {
        // 70 rows and 70 tokens leave partial 64-row and 64-token tiles; 1,152 is the
        // expert width, a multiple of the 32-column tile depth but not of 64.
        let width = 1152;
        let rows = 70;
        let batch = 70;
        let values = samples(41, rows * width);
        let q8 = q8_expert_bytes(&values);
        let native = |kind: Kind, width: usize, values: &[f32]| -> Vec<u8> {
            values
                .chunks_exact(width)
                .enumerate()
                .flat_map(|(row, row_values)| {
                    let mut out = Vec::new();
                    if matches!(kind, Kind::Nv4) {
                        out.extend((0.5f32 + row as f32 * 0.1).to_le_bytes());
                        for block in row_values.as_chunks::<16>().0 {
                            out.push(0x30 + (block[0].abs() * 15.0) as u8 % 16);
                            out.extend(block.as_chunks::<2>().0.iter().map(|pair| {
                                let code = |x: f32| {
                                    ((x.abs() * 7.0) as u8 & 7) | if x < 0.0 { 8 } else { 0 }
                                };
                                code(pair[0]) | (code(pair[1]) << 4)
                            }));
                        }
                    } else {
                        for block in row_values.as_chunks::<32>().0 {
                            out.push(124 + (block[0].abs() * 6.0) as u8);
                            out.extend(block.iter().map(|x| {
                                ((x.abs() * 120.0) as u8 & 0x7E) | if *x < 0.0 { 0x80 } else { 0 }
                            }));
                        }
                    }
                    out
                })
                .collect()
        };
        let input = samples(43, batch * width);
        let Some(mut device) = device()? else {
            return Ok(());
        };
        device.prefill_activations = PrefillActivations::F32;
        let all = device.stream.clone_htod(&input)?;
        for kind in [Kind::Q8, Kind::Nv4, Kind::Mx8, Kind::Iq4Nl, Kind::Q5K]
            .into_iter()
            .chain(SMALL_IQ)
        {
            let (width, values, input) = if is_small_iq(kind) || matches!(kind, Kind::Q5K) {
                let width = 1280;
                (width, samples(41, rows * width), samples(43, batch * width))
            } else {
                (width, values.clone(), input.clone())
            };
            let raw = match kind {
                Kind::Q8 => q8.clone(),
                Kind::Iq4Nl => iq4_nl_bytes(&values),
                Kind::Q5K => k_dense_bytes(width, rows, 176, &[0, 2]),
                _ => small_iq_bytes(kind, &values).unwrap_or_else(|| native(kind, width, &values)),
            };
            let (tensor, bytes, matrix) = expert_fixture(&device, kind, (width, rows), raw)?;
            let all = device.stream.clone_htod(&input)?;
            let tiled =
                device
                    .stream
                    .clone_dtoh(&device.mat(&matrix, &all, (batch as u32, true))?)?;
            if matches!(kind, Kind::Q8) {
                // The grouped launch runs the same tiled body.
                let grouped = device.mats(&[&matrix, &matrix], &all, (batch as u32, true))?;
                for output in &grouped {
                    let output = device.stream.clone_dtoh(output)?;
                    assert!(
                        output
                            .iter()
                            .zip(&tiled)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{kind:?}: grouped and single tiled launches must match"
                    );
                }
            }
            let weights = tensor.values(&bytes)?;
            for (token, row) in input.chunks_exact(width).zip(tiled.chunks_exact(rows)) {
                let expected = tensor.matvec(&bytes, token)?;
                for ((&actual, &expected), weights) in
                    row.iter().zip(&expected).zip(weights.chunks_exact(width))
                {
                    let scale: f32 = weights.iter().zip(token).map(|(w, x)| (w * x).abs()).sum();
                    assert!(
                        (actual - expected).abs() <= 1e-6 * scale.max(1.0),
                        "{kind:?}: {actual} vs {expected} (sum of |terms| {scale})"
                    );
                }
            }
            check_grouped_expert(
                &device,
                kind,
                &matrix,
                (batch as u32, true, false),
                &input,
                &tiled,
            )?;
            if is_small_iq(kind) || matches!(kind, Kind::Iq4Nl | Kind::Q5K) {
                device.prefill_activations = PrefillActivations::Q8;
                let reference = if is_small_iq(kind) || matches!(kind, Kind::Q5K) {
                    // The compact IQ dp4a kernels round the input to Q8.
                    // Compare against one task in the same mode for bit identity;
                    // the FP64 quantized-dot test checks its arithmetic separately.
                    let (pointer, _) = matrix.data.device_ptr(&device.stream);
                    let tasks = device.stream.clone_htod(&[pointer, (batch as u64) << 32])?;
                    let mut out = device.buffer(tiled.len())?;
                    device.experts(
                        matrix.kind,
                        &tasks.as_view(),
                        &all.as_view(),
                        &mut out,
                        (matrix.width, matrix.rows),
                        (batch as u32, 1),
                        (true, false),
                    )?;
                    device.stream.clone_dtoh(&out)?
                } else {
                    // IQ4_NL still uses FP32 activations.
                    tiled
                };
                check_grouped_expert(
                    &device,
                    kind,
                    &matrix,
                    (batch as u32, true, false),
                    &input,
                    &reference,
                )?;
                device.prefill_activations = PrefillActivations::F32;
            }
        }
        let tensor = Tensor::new(Kind::Q8, &[width, rows], 0)?;
        let matrix = device.attention_matrix(&q8, tensor, AttentionFormat::Q5)?;
        assert_eq!(matrix.kind, KIND_Q5_REPACKED);
        let tiled =
            device
                .stream
                .clone_dtoh(&device.mat(&matrix, &all, (batch as u32, true))?)?;
        let weights = ggml_q5_values(&q8);
        for (token, row) in input.chunks_exact(width).zip(tiled.chunks_exact(rows)) {
            for (&actual, weights) in row.iter().zip(weights.chunks_exact(width)) {
                let expected = dot(weights, token);
                let scale: f32 = weights.iter().zip(token).map(|(w, x)| (w * x).abs()).sum();
                assert!(
                    (actual - expected).abs() <= 1e-6 * scale.max(1.0),
                    "Q5_0: {actual} vs {expected} (sum of |terms| {scale})"
                );
            }
        }
        for output in device.mats(&[&matrix, &matrix], &all, (batch as u32, true))? {
            let output = device.stream.clone_dtoh(&output)?;
            assert!(
                output
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(tiled.iter().map(|x| x.to_bits()))
            );
        }
        Ok(())
    }

    #[test]
    fn ggml_nvfp4_repacks_like_checkpoint_nvfp4() -> Result<()> {
        let (width, rows, factor) = (128, 5, 0.61f32);
        let mut nv4 = Vec::new();
        for row in 0..rows {
            nv4.extend(factor.to_le_bytes());
            for block in 0..width / 16 {
                nv4.push(0x30 + ((row + block) % 16) as u8);
                nv4.extend((0..8).map(|byte| ((row * 37 + block * 11 + byte * 5) % 256) as u8));
            }
        }
        let ggml = crate::tensor::nv4_rows_to_ggml(&nv4, width);
        let mut expected = vec![0; nv4.len()];
        repack_expert(Kind::Nv4, &nv4, (width, rows), &mut expected, 1.0)?;
        let mut actual = vec![0; repacked_len(Kind::GgmlNv4, ggml.len(), rows)];
        repack_expert(Kind::GgmlNv4, &ggml, (width, rows), &mut actual, factor)?;
        assert_eq!(actual, expected);
        Ok(())
    }

    fn k_dense_bytes(
        width: usize,
        rows: usize,
        block_bytes: usize,
        scale_offsets: &[usize],
    ) -> Vec<u8> {
        let mut bytes: Vec<_> = samples(49, rows * (width / 256) * block_bytes)
            .into_iter()
            .map(|x| ((x + 1.0) * 128.0) as u8)
            .collect();
        for block in bytes.chunks_exact_mut(block_bytes) {
            for &offset in scale_offsets {
                // Keep the random signs, but make the half scales finite and small.
                // This exercises both normal and subnormal scales.
                let sample = i16::from_le_bytes([block[offset], block[offset + 1]]);
                let scale = f16::from_f32(f32::from(sample) * 2.0f32.powi(-28));
                block[offset..offset + 2].copy_from_slice(&scale.to_le_bytes());
            }
        }
        bytes
    }

    fn check_k_dense(kind: Kind, block_bytes: usize, scale_offsets: &[usize]) -> Result<()> {
        let Some(mut device) = device()? else {
            return Ok(());
        };
        // Two super-blocks per row, with partial row and token tiles.
        let (width, rows, batch) = (512, 69, 67);
        let bytes = k_dense_bytes(width, rows, block_bytes, scale_offsets);
        let tensor = Tensor::new(kind, &[width, rows], 0)?;
        let matrix = device.matrix(&bytes, tensor)?;
        assert_eq!(matrix.data.len(), bytes.len());
        let input = samples(51, batch * width);
        let gpu = device.stream.clone_htod(&input)?;
        let expected = input
            .chunks_exact(width)
            .map(|token| tensor.matvec(&bytes, token))
            .collect::<Result<Vec<_>>>()?
            .concat();

        let single = device.stream.clone_htod(&input[..width])?;
        let projected = device.mat(&matrix, &single, (1, false))?;
        near(&device.stream.clone_dtoh(&projected)?, &expected[..rows]);
        let projected = device.mat(&matrix, &gpu, (batch as u32, false))?;
        near(&device.stream.clone_dtoh(&projected)?, &expected);

        // The output head can project only the vocabulary prefix, with a soft cap.
        let cap = 0.75;
        let prefix = rows - 5;
        let projected = device.project(&matrix, &gpu, (batch as u32, false), prefix as u32, cap)?;
        let capped: Vec<_> = expected
            .chunks_exact(rows)
            .flat_map(|row| row[..prefix].iter().map(|x| cap * (x / cap).tanh()))
            .collect();
        near(&device.stream.clone_dtoh(&projected)?, &capped);

        let split = 31;
        let first = Tensor::new(kind, &[width, split], 0)?;
        let second = Tensor::new(kind, &[width, rows - split], split * bytes.len() / rows)?;
        let stacked = device.stacked(&bytes, first, second)?;
        device.prefill_activations = PrefillActivations::F32;
        let projected = device.mat(&stacked, &gpu, (batch as u32, true))?;
        near(&device.stream.clone_dtoh(&projected)?, &expected);

        // Gather checks the decoded weights before multiplications or reductions.
        let embedding = device.matrix_raw(&bytes, tensor)?;
        let ids: Vec<_> = (0..rows).rev().collect();
        let gathered = device.gather(&embedding, &ids)?;
        let gathered = device.stream.clone_dtoh(&gathered)?;
        for (&id, actual) in ids.iter().zip(gathered.chunks_exact(width)) {
            let expected = tensor.row(&bytes, id)?;
            assert!(
                actual
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(expected.iter().map(|x| x.to_bits())),
                "{kind:?} embedding row {id} differs from CPU decoding"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn q4_k_dense_projections_and_embedding_match_cpu() -> Result<()> {
        check_k_dense(Kind::Q4K, 144, &[0, 2])
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn q5_k_dense_projections_and_embedding_match_cpu() -> Result<()> {
        check_k_dense(Kind::Q5K, 176, &[0, 2])
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn q6_k_dense_projections_and_embedding_match_cpu() -> Result<()> {
        check_k_dense(Kind::Q6K, 210, &[208])
    }

    #[test]
    fn q8_embedding_matvec_matbatch_and_avx2() -> Result<()> {
        let width = 96;
        let rows = 11;
        let bytes: Vec<_> = samples(17, rows * width)
            .as_chunks::<32>()
            .0
            .iter()
            .flat_map(|block| {
                let scale = f16::from_f32(block[0] * 0.01);
                scale
                    .to_le_bytes()
                    .into_iter()
                    .chain(block.iter().map(|x| (x * 127.0) as i8 as u8))
            })
            .collect();
        let tensor = Tensor::new(Kind::Q8, &[width, rows], 0)?;
        let input = samples(19, 5 * width);
        let expected = input
            .chunks_exact(width)
            .map(|token| tensor.matvec(&bytes, token))
            .collect::<Result<Vec<_>>>()?;
        for (token, expected) in input.chunks_exact(width).zip(&expected) {
            let projector = tensor.expert_rows(&bytes)?;
            let actual = projector
                .rows(0..rows)?
                .map(|row| {
                    let mut value = [0.0];
                    projector.dot(row, &[token], &mut value, 1.0);
                    value[0]
                })
                .collect::<Vec<_>>();
            near(&actual, expected);
        }
        let Some(device) = device()? else {
            return Ok(());
        };
        let matrix = device.matrix(&bytes, tensor)?;
        let embedding = device.gather(&matrix, &[4, 0, 10])?;
        let gathered = [4, 0, 10]
            .into_iter()
            .map(|id| tensor.row(&bytes, id))
            .collect::<Result<Vec<_>>>()?
            .concat();
        near(&device.stream.clone_dtoh(&embedding)?, &gathered);
        let single = device.stream.clone_htod(&input[..width])?;
        near(
            &device
                .stream
                .clone_dtoh(&device.mat(&matrix, &single, (1, false))?)?,
            &expected[0],
        );
        let batch = device.stream.clone_htod(&input)?;
        let cap = 3.0;
        let actual = device.project(&matrix, &batch, (5, false), rows as u32, cap)?;
        let capped: Vec<_> = expected
            .into_iter()
            .flatten()
            .map(|x| cap * (x / cap).tanh())
            .collect();
        near(&device.stream.clone_dtoh(&actual)?, &capped);
        for (kind, bytes) in [
            (
                Kind::F16,
                samples(20, 37 * rows)
                    .into_iter()
                    .flat_map(|x| f16::from_f32(x).to_le_bytes())
                    .collect::<Vec<_>>(),
            ),
            (
                Kind::BF16,
                samples(20, 37 * rows)
                    .into_iter()
                    .flat_map(|x| bf16::from_f32(x).to_le_bytes())
                    .collect(),
            ),
        ] {
            let tensor = Tensor::new(kind, &[37, rows], 0)?;
            let matrix = device.matrix(&bytes, tensor)?;
            let token = &input[..37];
            let gpu = device.stream.clone_htod(token)?;
            near(
                &device
                    .stream
                    .clone_dtoh(&device.mat(&matrix, &gpu, (1, false))?)?,
                &tensor.matvec(&bytes, token)?,
            );
        }
        Ok(())
    }

    #[test]
    fn normalization_attnres_controller_and_pointwise() -> Result<()> {
        let Some(device) = device()? else {
            return Ok(());
        };
        let width = 37;
        let batch = 3;
        let dest = samples(21, width * batch);
        let message = samples(22, width * batch);
        let weight = samples(23, width);
        let dest_gpu = Arc::new(device.stream.clone_htod(&dest)?);
        let message_gpu = Arc::new(device.stream.clone_htod(&message)?);
        let weight_gpu = device.stream.clone_htod(&weight)?;
        let shape = (width as u32, batch as u32);
        let normalize = device.norm(&dest_gpu, Some(&weight_gpu), shape, MIX_EPSILON)?;
        let expected: Vec<_> = dest
            .chunks_exact(width)
            .flat_map(|token| rms(token).into_iter().zip(&weight).map(|(x, w)| x * w))
            .collect();
        near(&device.stream.clone_dtoh(&normalize)?, &expected);
        let limit = 1.2;
        let clipped = device.normalize(
            &dest_gpu,
            Some(&weight_gpu),
            shape,
            (MIX_EPSILON, limit),
            (2.0, 0.5, 2),
        )?;
        let expected: Vec<_> = dest
            .chunks_exact(width)
            .enumerate()
            .flat_map(|(index, token)| {
                let scaled: Vec<_> = token.iter().zip(&weight).map(|(x, w)| x * w).collect();
                let factor = (limit / (dot(&scaled, &scaled).sqrt() + MIX_EPSILON)).min(1.0);
                let tau = 1.0 + 0.5 * ((3 + index) as f32 / 2.0).ln();
                scaled.into_iter().map(move |x| x * factor * tau)
            })
            .collect();
        near(&device.stream.clone_dtoh(&clipped)?, &expected);
        let packed = device.pack(std::slice::from_ref(&message_gpu), dest.len())?;
        let sources = Sources {
            stack: &packed,
            blocks: 1,
            partial: Some(&dest_gpu),
        };
        let mix = device.mix(sources, (&weight_gpu, 0), shape.0, shape.1)?;
        let expected: Vec<_> = dest
            .chunks_exact(width)
            .zip(message.chunks_exact(width))
            .flat_map(|(d, m)| {
                let d = rms(d);
                let m = rms(m);
                let left = dot(&weight, &m) / (width as f32).sqrt();
                let right = dot(&weight, &d) / (width as f32).sqrt();
                let w = sigmoid(left - right);
                m.into_iter()
                    .zip(d)
                    .map(move |(m, d)| w * m + (1.0 - w) * d)
            })
            .collect();
        near(&device.stream.clone_dtoh(&mix)?, &expected);
        let matrices = [
            samples(24, width * 2 * 5),
            samples(25, 5 * width),
            samples(26, 5 * width),
        ];
        let matrix = |values: &[f32], dimensions: [usize; 2]| {
            let bytes: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
            device.matrix(&bytes, Tensor::new(Kind::F32, &dimensions, 0)?)
        };
        let [down, gain, forget] = &matrices;
        let bytes: Vec<_> = [gain.as_slice(), forget.as_slice()]
            .concat()
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let tensor = |offset| Tensor::new(Kind::F32, &[5, width], offset);
        let controller = Controller {
            down: matrix(down, [2 * width, 5])?,
            gain_forget: device.stacked(&bytes, tensor(0)?, tensor(5 * width * 4)?)?,
        };
        let blended = device.control(&dest_gpu, &message_gpu, &controller, shape.1)?;
        let mut expected = Vec::new();
        for (d, m) in dest.chunks_exact(width).zip(message.chunks_exact(width)) {
            let pair = [rms(d), rms(m)].concat();
            let hidden: Vec<_> = down
                .chunks_exact(width * 2)
                .map(|row| dot(row, &pair))
                .collect();
            for (((d, m), g), f) in d
                .iter()
                .zip(m)
                .zip(gain.as_chunks::<5>().0)
                .zip(forget.as_chunks::<5>().0)
            {
                expected.push(d - dot(f, &hidden).tanh() * d + dot(g, &hidden).tanh() * m);
            }
        }
        near(&device.stream.clone_dtoh(&blended)?, &expected);
        for gate in [false, true] {
            let result = device.pointwise(&dest_gpu, &message_gpu, gate)?;
            let expected: Vec<_> = dest
                .iter()
                .zip(&message)
                .map(|(d, m)| if gate { d * sigmoid(*m) } else { d + m })
                .collect();
            near(&device.stream.clone_dtoh(&result)?, &expected);
        }
        Ok(())
    }

    #[test]
    fn convolution_state_wraps_across_chunks() -> Result<()> {
        let Some(device) = device()? else {
            return Ok(());
        };
        let channels = 12;
        let kernel = 4;
        let head = 6;
        let count = 11;
        let input = samples(30, channels * count);
        let taps = samples(31, channels * kernel);
        let dynamic = samples(32, channels / head * kernel * count);
        let taps_gpu = device.stream.clone_htod(&taps)?;
        for dynamic_enabled in [true, false] {
            let mut history = device.stream.alloc_zeros::<f32>((kernel - 1) * channels)?;
            let scale = (((if dynamic_enabled { 2 } else { 1 }) * kernel + 1) as f32)
                .sqrt()
                .recip();
            let mut position = 0;
            for batch in [2, 8, 1] {
                let rows = position..position + batch;
                let input_gpu = device
                    .stream
                    .clone_htod(&input[rows.start * channels..rows.end * channels])?;
                let stride = channels / head * kernel;
                let dynamic_gpu = device
                    .stream
                    .clone_htod(&dynamic[rows.start * stride..rows.end * stride])?;
                let result = device.conv(
                    &input_gpu,
                    &taps_gpu,
                    &mut history,
                    dynamic_enabled.then_some((&dynamic_gpu, head as u32)),
                    Chunk {
                        position: position as u32,
                        batch: batch as u32,
                        keep_history: true,
                    },
                    kernel as u32,
                )?;
                let mut expected = Vec::new();
                for token in rows {
                    for channel in 0..channels {
                        let at = |lag| {
                            token
                                .checked_sub(lag)
                                .map(|pos| input[pos * channels + channel])
                                .unwrap_or(0.0)
                        };
                        let mut sum = 0.0;
                        for tap in 0..kernel {
                            sum += at(kernel - 1 - tap) * taps[channel * kernel + tap];
                        }
                        if dynamic_enabled {
                            for lag in 0..kernel {
                                sum += at(lag)
                                    * dynamic[token * stride + (channel / head) * kernel + lag];
                            }
                        }
                        expected.push((at(0) + sum) * scale);
                    }
                }
                near(&device.stream.clone_dtoh(&result)?, &expected);
                position += batch;
            }
        }
        Ok(())
    }

    #[test]
    fn attention_has_gqa_sinks_bias_extent_and_causal_ring() -> Result<()> {
        let Some(device) = device()? else {
            return Ok(());
        };
        // Narrow heads use the block-per-head fallback. The other short chunks
        // use GQA splits.
        check_attention(&device, (12, 6, 2, 9, 13, 39, 37), 3, 42, KV_PAGE, false)?;
        check_attention(&device, (128, 6, 2, 9, 13, 43, 37), 7, 42, KV_PAGE, false)?;
        check_attention(&device, (128, 6, 2, 9, 13, 64, 64), 5, 3, KV_PAGE, false)?;
        // The tiled prefill kernel: two blocks of eight tokens (the second partial) over
        // a wrapped ring, one at the start of the sequence, and a GQA 3:1 window of
        // several key tiles whose distances pass the bias extent.
        check_attention(&device, (128, 6, 2, 16, 13, 43, 31), 13, 42, KV_PAGE, false)?;
        check_attention(&device, (128, 6, 2, 16, 13, 64, 64), 11, 3, KV_PAGE, false)?;
        check_attention(
            &device,
            (128, 24, 8, 16, 40, 140, 120),
            21,
            150,
            KV_PAGE,
            false,
        )
    }

    #[test]
    fn paged_attention_matches_fp64_across_page_boundary() -> Result<()> {
        let Some(device) = device()? else {
            return Ok(());
        };
        for (page_rows, boundary) in [(KV_PAGE, KV_PAGE), (32, 3 * 32)] {
            let capacity = boundary + 16;
            let shape = (128, 3, 1, 16, 40, capacity, capacity);
            check_attention(&device, shape, 1, boundary + 2, page_rows, false)?;
            // Verification and tiled prefill include queries with no keys on the last page.
            check_attention(&device, shape, 7, boundary - 3, page_rows, false)?;
            check_attention(&device, shape, 13, boundary - 9, page_rows, false)?;
            check_attention(
                &device,
                (32, 3, 1, 9, 40, capacity, capacity),
                9,
                boundary - 3,
                page_rows,
                false,
            )?;
        }
        Ok(())
    }

    #[test]
    fn paged_attention_repeats_bit_for_bit() -> Result<()> {
        let Some(device) = device()? else {
            return Ok(());
        };
        let boundary = KV_PAGE;
        let capacity = boundary + 4;
        check_attention(
            &device,
            (128, 3, 1, 16, 40, capacity, capacity),
            1,
            boundary + 2,
            KV_PAGE,
            true,
        )
    }

    fn check_attention(
        device: &Device,
        (width, heads, kv_heads, rel_width, extent, capacity, window): (
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
        ),
        batch: usize,
        position: usize,
        page_rows: usize,
        repeat: bool,
    ) -> Result<()> {
        let width_kv = width * kv_heads;
        let query = samples(40, width * heads * batch);
        let relative = samples(41, rel_width * heads * batch);
        let sinks = samples(42, heads * batch);
        let table = samples(43, rel_width * extent);
        let keys = samples(44, width_kv * (position + batch));
        let values = samples(45, width_kv * (position + batch));
        let stream = &device.stream;
        let total = position + batch;
        let chunks = [
            (0, total.min(capacity)),
            (capacity, total.saturating_sub(capacity)),
        ];
        let q = stream.clone_htod(&query)?;
        let relative_gpu = stream.clone_htod(&relative)?;
        let sinks_gpu = stream.clone_htod(&sinks)?;
        let table_gpu = stream.clone_htod(&table)?;
        let [
            channel_count,
            head_count,
            kv_count,
            bias_width,
            bias_extent,
            win,
            pos,
        ] = [width, heads, kv_heads, rel_width, extent, window, position].map(|x| x as u32);
        let mut outputs = Vec::new();
        // Q8 blocks need whole multiples of 32 channels per row.
        let q8 = width_kv % KvFormat::Q8_BLOCK == 0;
        let formats = [KvFormat::F32, KvFormat::F16, KvFormat::Q8];
        let sliding = capacity != window;
        let page_rows = if sliding { capacity } else { page_rows };
        for format in &formats[..if q8 { 3 } else { 2 }] {
            let kv = KvPages::new(
                device,
                *format,
                width_kv,
                capacity,
                page_rows,
                page_count(total.min(capacity), page_rows),
            )?;
            for &(offset, batch) in chunks.iter().filter(|&&(_, batch)| batch > 0) {
                let range = offset * width_kv..(offset + batch) * width_kv;
                let k = stream.clone_htod(&keys[range.clone()])?;
                let v = stream.clone_htod(&values[range])?;
                device.append_kv(&k, &v, &kv, (offset as u32, batch as u32))?;
            }
            let run = || -> Result<Vec<f32>> {
                let out = device.attend(
                    [&q, &relative_gpu, &sinks_gpu, &table_gpu],
                    &kv,
                    [
                        channel_count,
                        head_count,
                        kv_count,
                        bias_width,
                        bias_extent,
                        win,
                    ],
                    (pos, batch as u32, sliding),
                )?;
                Ok(stream.clone_dtoh(&out)?)
            };
            let out = run()?;
            if repeat {
                let again = run()?;
                assert!(
                    out.iter()
                        .zip(&again)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
            outputs.push(out);
        }
        let dot64 = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum::<f64>()
        };
        let reference = |keys: &[f32], values: &[f32]| {
            let mut expected = Vec::new();
            for token in 0..batch {
                for head in 0..heads {
                    let row = token * heads + head;
                    let q = &query[row * width..(row + 1) * width];
                    let rel = &relative[row * rel_width..(row + 1) * rel_width];
                    let kv_at = |distance| {
                        (position + token - distance) * width_kv
                            + (head / (heads / kv_heads)) * width
                    };
                    let scores: Vec<_> = (0..window.min(position + token + 1))
                        .map(|distance| {
                            let kv = kv_at(distance);
                            let bias = if distance < extent {
                                dot64(
                                    rel,
                                    &table[distance * rel_width..(distance + 1) * rel_width],
                                )
                            } else {
                                0.0
                            };
                            dot64(q, &keys[kv..kv + width]) / (width as f64).sqrt() + bias
                                - f64::from(sinks[row])
                        })
                        .collect();
                    let max = scores.iter().copied().fold(0.0, f64::max);
                    let weights: Vec<_> = scores.iter().map(|x| (x - max).exp()).collect();
                    let total = (-max).exp() + weights.iter().sum::<f64>();
                    for channel in 0..width {
                        expected.push(
                            weights
                                .iter()
                                .enumerate()
                                .map(|(distance, weight)| {
                                    weight / total * f64::from(values[kv_at(distance) + channel])
                                })
                                .sum(),
                        );
                    }
                }
            }
            expected
        };
        let assert_relative = |actual: &[f32], expected: &[f64]| {
            assert_eq!(actual.len(), expected.len());
            for (row, (actual, expected)) in actual
                .chunks_exact(width)
                .zip(expected.chunks_exact(width))
                .enumerate()
            {
                let error = actual
                    .iter()
                    .zip(expected)
                    .map(|(&actual, &expected)| (f64::from(actual) - expected).powi(2))
                    .sum::<f64>();
                let norm = expected.iter().map(|value| value.powi(2)).sum::<f64>();
                let relative_l2 = (error / norm).sqrt();
                assert!(relative_l2 < 1e-5, "{row}: relative L2 error {relative_l2}");
            }
        };
        assert_relative(&outputs[0], &reference(&keys, &values));
        near_half(&outputs[1], &outputs[0]);
        // Q8 is exact against attention over the round-tripped rows: the kernels compute
        // in FP32 on the same dequantized values.
        if q8 {
            assert_relative(
                &outputs[2],
                &reference(&q8_round_trip(&keys), &q8_round_trip(&values)),
            );
        }
        Ok(())
    }

    #[test]
    fn split_attention_matches_attend_across_gqa_group() -> Result<()> {
        let Some(device) = device()? else {
            return Ok(());
        };
        // GQA 3:1 over a wrapped ring with the window below the position, split 3 with a
        // partial last split.
        check_split_attention(&device, (128, 6, 2, 16, 13, 40, 31), 1, 42, 3)?;
        // A four-token chunk where split 3 leaves a partial last split and earlier
        // tokens have splits past their context.
        check_split_attention(&device, (128, 12, 4, 16, 20, 64, 64), 4, 60, 3)?;
        // Split 7 over a ring wrapped by one position, with many distances past the
        // bias extent.
        check_split_attention(&device, (128, 24, 8, 16, 40, 140, 120), 4, 137, 7)?;
        Ok(())
    }

    fn check_split_attention(
        device: &Device,
        (width, heads, kv_heads, rel_width, extent, capacity, window): (
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
        ),
        batch: usize,
        position: usize,
        split: usize,
    ) -> Result<()> {
        assert_eq!(heads % kv_heads, 0);
        let width_kv = width * kv_heads;
        let query = samples(50, width * heads * batch);
        let relative = samples(51, rel_width * heads * batch);
        let sinks = samples(52, heads * batch);
        let table = samples(53, rel_width * extent);
        let keys = samples(54, width_kv * (position + batch));
        let values = samples(55, width_kv * (position + batch));
        let stream = &device.stream;
        let total = position + batch;
        let chunks = [
            (0, total.min(capacity)),
            (capacity, total.saturating_sub(capacity)),
        ];
        let q_gpu = stream.clone_htod(&query)?;
        let relative_gpu = stream.clone_htod(&relative)?;
        let sinks_gpu = stream.clone_htod(&sinks)?;
        let table_gpu = stream.clone_htod(&table)?;
        let [
            channel_width,
            head_count,
            kv_count,
            bias_width,
            bias_extent,
            win,
            pos,
        ] = [width, heads, kv_heads, rel_width, extent, window, position].map(|x| x as u32);
        let first_block = (position + 1).saturating_sub(window) / split;
        let splits = total.div_ceil(split) - first_block;
        let state_len = batch * heads * splits * (width + 2);
        let split = split as u32;
        let splits = splits as u32;
        let first_block = first_block as u32;
        let pages = 1u32;
        let block = LaunchConfig {
            grid_dim: (head_count, batch as u32, splits),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let split_block = LaunchConfig {
            grid_dim: (kv_count, batch as u32, splits),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut plain = Vec::new();
        let mut split_out = Vec::new();
        for format in [KvFormat::F32, KvFormat::F16, KvFormat::Q8] {
            let kv = KvPages::new(device, format, width_kv, capacity, capacity, 1)?;
            for &(offset, batch) in chunks.iter().filter(|&&(_, batch)| batch > 0) {
                let range = offset * width_kv..(offset + batch) * width_kv;
                let k = stream.clone_htod(&keys[range.clone()])?;
                let v = stream.clone_htod(&values[range])?;
                device.append_kv(&k, &v, &kv, (offset as u32, batch as u32))?;
            }
            let mut reference = device.buffer::<f32>(state_len)?;
            let mut candidate = device.buffer::<f32>(state_len)?;
            let mut reference_page = device.buffer::<f32>(batch * heads * (width + 2))?;
            let mut candidate_page = device.buffer::<f32>(batch * heads * (width + 2))?;
            let mut reference_out = device.buffer::<f32>(width * heads * batch)?;
            let mut candidate_out = device.buffer::<f32>(width * heads * batch)?;
            launch_kv!(
                device,
                [attend, attend_f16, attend_q8],
                block,
                [&q_gpu, &relative_gpu, &sinks_gpu, &table_gpu],
                &kv,
                [
                    &mut reference,
                    &channel_width,
                    &head_count,
                    &kv_count,
                    &bias_width,
                    &bias_extent,
                    &win,
                    &pos,
                    &split,
                    &first_block,
                ]
            );
            launch_kv!(
                device,
                [attend_split, attend_split_f16, attend_split_q8],
                split_block,
                [&q_gpu, &relative_gpu, &sinks_gpu, &table_gpu],
                &kv,
                [
                    &mut candidate,
                    &channel_width,
                    &head_count,
                    &kv_count,
                    &bias_width,
                    &bias_extent,
                    &win,
                    &pos,
                    &split,
                    &first_block,
                ]
            );
            let page_grid = grid(head_count, batch as u32, splits * 4);
            launch!(
                device,
                attend_page,
                page_grid,
                &reference,
                &mut reference_page,
                &channel_width,
                &head_count,
                &splits,
                &splits,
                &kv.index_address
            );
            launch!(
                device,
                attend_page,
                page_grid,
                &candidate,
                &mut candidate_page,
                &channel_width,
                &head_count,
                &splits,
                &splits,
                &kv.index_address
            );
            launch!(
                device,
                attend_merge,
                grid(head_count, batch as u32, 0),
                &reference_page,
                &mut reference_out,
                &channel_width,
                &head_count,
                &pages
            );
            launch!(
                device,
                attend_merge,
                grid(head_count, batch as u32, 0),
                &candidate_page,
                &mut candidate_out,
                &channel_width,
                &head_count,
                &pages
            );
            plain.push(stream.clone_dtoh(&reference_out)?);
            split_out.push(stream.clone_dtoh(&candidate_out)?);
        }
        // F32 and Q8 keep the exact split-against-plain check; F16 is allowed only the
        // rounding in its stored rows.
        near(&split_out[0], &plain[0]);
        near_half(&plain[1], &plain[0]);
        near_half(&split_out[1], &plain[0]);
        near(&split_out[2], &plain[2]);
        Ok(())
    }

    #[test]
    fn router_uses_forced_rank_order_and_unbiased_weights() -> Result<()> {
        let Some(device) = device()? else {
            return Ok(());
        };
        let (experts, top, batch) = (19, 8, 3);
        let mut logits = samples(47, experts * batch);
        let mut bias = samples(48, experts);
        // Force a tie at the top to check stable expert ID order.
        logits[0] = 0.0;
        logits[1] = 0.0;
        bias[0] = 2.0;
        bias[1] = 2.0;
        let forced: Vec<_> = (0..batch * top)
            .map(|i| (experts - 1 - i % top) as u32)
            .collect();
        let stream = &device.stream;
        let logits_gpu = stream.clone_htod(&logits)?;
        let bias_gpu = stream.clone_htod(&bias)?;
        let forced_gpu = stream.clone_htod(&forced)?;
        for pin in [true, false] {
            let (ids, weights) = device.routes(
                &logits_gpu,
                Some(&bias_gpu),
                pin.then_some(&forced_gpu),
                (experts as u32, top as u32, batch as u32),
                8.0,
            )?;
            let probabilities = stream.clone_dtoh(&weights)?;
            let ids = stream.clone_dtoh(&ids)?;
            let mut expected_ids = Vec::new();
            let mut expected_weights = Vec::new();
            for (token, logits) in logits.chunks_exact(experts).enumerate() {
                let probs: Vec<_> = logits.iter().copied().map(sigmoid).collect();
                let scores: Vec<_> = probs.iter().zip(&bias).map(|(p, bias)| p + bias).collect();
                let mut rank: Vec<_> = (0..experts).collect();
                rank.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
                if pin {
                    rank = forced[token * top..(token + 1) * top]
                        .iter()
                        .map(|&id| id as usize)
                        .collect();
                }
                rank.truncate(top);
                let sum = rank.iter().map(|&id| probs[id]).sum::<f32>() + 1e-20;
                expected_weights.extend(rank.iter().map(|&id| probs[id] / sum * 8.0));
                expected_ids.extend(rank.into_iter().map(|id| id as u32));
            }
            assert_eq!(ids, expected_ids);
            near(&probabilities, &expected_weights);
        }
        Ok(())
    }
}
