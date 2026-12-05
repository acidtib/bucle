//! Pascal backend with host experts and an optional device expert cache.

use std::{
    sync::{Arc, mpsc::RecvTimeoutError},
    time::{Duration, Instant},
};

pub use crate::KvFormat;
use crate::{
    Model,
    forward::check_route_coverage,
    model::Layer,
    state::Routes,
    vision::{ImageRows, check_image_rows},
};
use anyhow::{Context, Result, bail, ensure};
#[cfg(test)]
pub(in crate::cuda) use cudarc::driver::sys::CUevent_flags;
use cudarc::driver::{
    CudaContext, CudaEvent, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, DeviceRepr,
    DriverError, LaunchConfig, PinnedHostSlice, PushKernelArg,
};
use cudarc::nvrtc::Ptx;

#[cfg(test)]
mod min_driver;

const MIN_DRIVER: &str = env!("BUCLE_CUDA_MIN_DRIVER");

#[derive(Debug)]
pub struct DriverTooOld;

impl std::fmt::Display for DriverTooOld {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "the NVIDIA driver is too old for this GPU; update the NVIDIA driver to {MIN_DRIVER} or \
             newer"
        )
    }
}

impl std::error::Error for DriverTooOld {}

pub fn is_driver_too_old(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| cause.is::<DriverTooOld>())
}

fn kernel_load_error(error: DriverError) -> anyhow::Error {
    match error.0 {
        cudarc::driver::sys::CUresult::CUDA_ERROR_UNSUPPORTED_PTX_VERSION
        | cudarc::driver::sys::CUresult::CUDA_ERROR_NO_BINARY_FOR_GPU => {
            anyhow::Error::new(DriverTooOld)
        }
        _ => anyhow::Error::new(error),
    }
}

fn load_kernels(context: &Arc<CudaContext>) -> Result<Arc<CudaModule>> {
    context
        .load_module(Ptx::from_binary(device::KERNELS.to_vec()))
        .map_err(kernel_load_error)
        .context("could not load the CUDA kernels for this GPU")
}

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
    mut lent_slots: impl FnMut(usize, usize) -> Result<(usize, usize)>,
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
            let (slots, capacity) = lent_slots(tokens, bytes)?;
            if slots > previous
                && capacity.saturating_mul(slot_units) >= tokens.saturating_mul(min_slots)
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
mod launches;
mod measure;
mod pool;
mod prefix;
mod profile;
mod timing;
pub mod vision;
mod weights;
mod workers;

use decode_hits::{DecodeHits, Message as DecodeMessage, VisitRing};
use device::{Device, THREADS, grid, launch};
pub use expert_cache::PoolDevice;
use expert_cache::{
    Admission, CacheStats, ExpertCache, ExpertCachePlan, HitBuffers, PolicySlots, PrefillLease,
    PrefillProgress, PrefillWork,
};
use experts::{ExpertWeights, ExpertWork};
use kv_pages::{PeerAttention, PeerSlot, Placement};
pub use kv_plan::{KvDevice, KvLocation, KvPlan, plan_kv};
use pool::{PeerAccess, Pool};
pub use prefix::{InvalidPrefix, PrefixSize, PrefixState};
pub use profile::{DeviceCosts, ExpertCosts, HostCosts};
use timing::{ExpertTiming, Stage, Timing, VisitEvents};
use weights::{
    Controller, KIND_F32_COLUMNS, KIND_IQ2_S, KIND_IQ2_XS, KIND_IQ2_XXS, KIND_IQ3_XXS,
    KIND_MX8_REPACKED, KIND_NL4_REPACKED, KIND_NV4_REPACKED, KIND_Q4_K, KIND_Q5_K,
    KIND_Q5_REPACKED, KIND_Q6_K, KIND_Q8_REPACKED, LayerWeights, Matrix,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertFormat {
    pub format: String,
    pub first_layer: usize,
}

pub fn expert_formats(model: &Model) -> Vec<ExpertFormat> {
    let mut formats = Vec::<ExpertFormat>::new();
    for (index, layer) in model.layers.iter().enumerate() {
        if layer.experts_used == 0 {
            continue;
        }
        let format = layer_expert_format(layer);
        if !formats.iter().any(|known| known.format == format) {
            formats.push(ExpertFormat {
                format,
                first_layer: index,
            });
        }
    }
    formats
}

pub(crate) fn layer_expert_format(layer: &Layer) -> String {
    format!(
        "{}/{}",
        layer.gate_up.kind().name(),
        layer.down.kind().name()
    )
}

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
        let module = load_kernels(device.stream.context())?;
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
    let module = load_kernels(device.stream.context())?;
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
pub(in crate::cuda) use launch_kv;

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

fn needs_output_hidden(tracing: bool, has_drafter_taps: bool) -> bool {
    !tracing || has_drafter_taps
}

fn validate_token_ids(ids: &[usize], vocab: usize) -> Result<()> {
    ensure!(
        ids.iter().all(|&id| id < vocab),
        "token ID outside unpadded vocabulary"
    );
    Ok(())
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
    sequence_health: SequenceHealth,
    context: ContextCapacity<'static>,
    kv_plan: KvPlan,
    placement: Placement,
    balanced_experts: Option<(ExpertCachePlan, PolicySlots)>,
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

#[derive(Default)]
struct SequenceHealth {
    poisoned: bool,
}

impl SequenceHealth {
    fn ensure_usable(&self) -> Result<()> {
        ensure!(
            !self.poisoned,
            "CUDA sequence unusable after a forward error; reset or rewind it"
        );
        Ok(())
    }

    fn finish<T>(&mut self, result: Result<T>) -> Result<T> {
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }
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
    pub fn measure_costs(&mut self, model: &Model) -> Result<(Vec<DeviceCosts>, HostCosts)> {
        ensure!(
            std::ptr::eq(self.model, model),
            "device costs must be measured with the state's loaded model"
        );
        measure::costs(&self.stage.pool, model)
    }

    pub fn apply_costs(&mut self, devices: &[DeviceCosts]) -> Result<()> {
        let formats = expert_formats(self.model);
        profile::validate_costs(devices, self.stage.pool.len(), &formats)?;
        let layers = self
            .model
            .layers
            .iter()
            .map(layer_expert_format)
            .collect::<Vec<_>>();
        if let Some(cache) = &mut self.stage.expert_cache {
            cache.set_costs(devices, &layers)?;
        }
        if let Some((plan, current)) = &mut self.balanced_experts {
            let pool = &self.stage.pool;
            let policy = plan.policy(pool, &self.placement, devices)?;
            if policy.should_replace(self.stage.expert_cache.as_ref().map(|_| &*current)) {
                for device in pool.devices() {
                    device.stream.synchronize()?;
                }
                drop(self.stage.decode_hits.take());
                self.stage.expert_buffers = [None, None];
                drop(self.stage.expert_cache.take());
                for device in pool.devices() {
                    device.stream.synchronize()?;
                }
                let model = self.model;
                let position = self.position;
                let build = |slots: &PolicySlots| -> Result<(ExpertCache, DecodeHits)> {
                    let mut cache = ExpertCache::new(pool, model, plan, slots)
                        .context("rebuild balanced CUDA expert cache")?;
                    cache.set_costs(devices, &layers)?;
                    cache.restart_at(position);
                    let decode_hits = cache
                        .decode_hits(pool, model)
                        .context("rebuild balanced CUDA decode hits")?;
                    pool.primary().stream.synchronize()?;
                    Ok((cache, decode_hits))
                };
                let (cache, decode_hits) = match build(&policy) {
                    Ok(built) => {
                        *current = policy;
                        built
                    }
                    Err(error) => {
                        for device in pool.devices() {
                            device.stream.synchronize()?;
                        }
                        build(current).with_context(|| {
                            format!("restore the previous CUDA expert cache after: {error:#}")
                        })?
                    }
                };
                self.stage.expert_cache = Some(cache);
                self.stage.decode_hits = Some(decode_hits);
            }
        }
        self.stage.pool.set_costs(devices);
        Ok(())
    }

    pub fn peer_routes(&self) -> Vec<bool> {
        self.stage
            .pool
            .decode_peers()
            .map(|(_, _, access)| matches!(access, PeerAccess::Direct))
            .collect()
    }

    pub fn estimated_costs(&self) -> Vec<DeviceCosts> {
        let formats = expert_formats(self.model);
        self.stage
            .pool
            .devices()
            .enumerate()
            .map(|(ordinal, device)| device.tuning.costs(ordinal, &formats))
            .collect()
    }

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

    pub fn host_kv_device(model: &Model) -> Result<KvDevice> {
        let memory = host_memory::HostMemory::read()?;
        Ok(KvDevice {
            available_bytes: usize::try_from(host_memory::pin_budget(
                memory,
                model.gguf_file_bytes(),
                0,
            ))?,
            bandwidth: 10_000_000_000,
        })
    }
    pub fn context_bytes_per_token(model: &Model, format: KvFormat) -> Result<usize> {
        model.context_bytes_per_token(format)
    }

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

    pub fn new(model: &'a Model, capacity: usize, benchmark: bool) -> Result<Self> {
        Self::with_expert_cache(model, capacity, benchmark, &[])
    }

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
        let (expert_cache, balanced_experts) = if cache_enabled {
            let plan = ExpertCachePlan::new(model, budgets, loans, reserved_host_kv)?;
            let policy = plan.policy(&pool, &placement, &[])?;
            let cache = ExpertCache::new(&pool, model, &plan, &policy)?;
            (Some(cache), policy.balanced.then_some((plan, policy)))
        } else {
            (None, None)
        };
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
            sequence_health: SequenceHealth::default(),
            context,
            kv_plan: plan,
            placement,
            balanced_experts,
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
        self.sequence_health = SequenceHealth::default();
        Ok(())
    }

    pub fn checkpoint(&mut self) -> Result<()> {
        self.sequence_health.ensure_usable()?;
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
        if let Some(drafter) = &mut self.drafter {
            match &checkpoint.drafter {
                Some(saved) => drafter.restore(saved),
                None => drafter.reset(),
            }
        }
        if let Some(cache) = self.stage.expert_cache.as_mut() {
            cache.restart_at(position);
        }
        self.position = position;
        self.pending = None;
        self.features = None;
        self.sequence_health = SequenceHealth::default();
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
        let result = self.run(ids, &[], false, Logits::All, true);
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
        self.sequence_health.ensure_usable()?;
        let Some(drafter) = &self.drafter else {
            bail!("no DSpark drafter attached");
        };
        validate_token_ids(&[anchor], self.model.config.vocab)?;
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
        self.prefill_with_images(ids, &[])
    }

    pub fn prefill_with_images(
        &mut self,
        ids: &[usize],
        images: &[ImageRows],
    ) -> Result<Vec<Vec<f32>>> {
        self.ensure_resolved()?;
        Ok(self.run(ids, images, false, Logits::All, false)?.logits)
    }

    /// Like `prefill`, but returns only the last token's logits.
    pub fn prefill_last(&mut self, ids: &[usize]) -> Result<Vec<f32>> {
        self.prefill_last_with_images(ids, &[])
    }

    pub fn prefill_last_with_images(
        &mut self,
        ids: &[usize],
        images: &[ImageRows],
    ) -> Result<Vec<f32>> {
        self.ensure_resolved()?;
        self.run(ids, images, false, Logits::Last, false)?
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
        let output = self.run(&[id], &[], false, logits, true)?;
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
        Ok(self.run(ids, &[], true, Logits::Skip, false)?.trace)
    }

    fn run(
        &mut self,
        ids: &[usize],
        images: &[ImageRows],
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
        self.sequence_health.ensure_usable()?;
        let pages = self.context.for_call(self.position, ids.len())?;
        validate_token_ids(ids, self.model.config.vocab)?;
        check_image_rows(ids.len(), self.model.config.width, images)?;
        let images: Vec<_> = images
            .iter()
            .map(|image| image.shifted(self.position))
            .collect();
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
        let output = self.run_chunks(ids, &images, chunk_tokens, (trace, logits, allow_tail_skip));
        let returned = match lease {
            Some((lease, _)) => self.return_prefill(lease),
            None => Ok(()),
        };
        self.sequence_health
            .finish(output.and_then(|output| returned.map(|()| output)))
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
                width: config.width,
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
            width: config.width,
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
        images: &[ImageRows],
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
            let run = self.begin_chunk(
                (first, images),
                self.position,
                trace,
                rows(index),
                0,
                streaming,
            )?;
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
                    (second, images),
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
                    let release = ring.release_on_error();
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
                            match served.recv_timeout(Duration::from_millis(10)) {
                                Ok(_) => done += 1,
                                Err(RecvTimeoutError::Timeout) => {
                                    ring.visit(done)?.check_signal(first + done as u64)?;
                                }
                                Err(RecvTimeoutError::Disconnected) => {
                                    bail!("decode miss thread exited");
                                }
                            }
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
                    self.finish_chunk(run, output)?;
                    release.disarm();
                    Ok(())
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
        (ids, images): (&[usize], &[ImageRows]),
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
        let mut cur = device.norm(
            &raw,
            Some(&self.embedding_norm),
            (width, chunk.batch),
            config.epsilon,
        )?;
        for (offset, rows) in images
            .iter()
            .filter_map(|image| image.within(position, batch, config.width))
        {
            let start = offset * config.width;
            let mut target = cur
                .try_slice_mut(start..start + rows.len())
                .context("image rows outside the prefill chunk")?;
            device.stream.memcpy_htod(rows, &mut target)?;
        }
        let cur = Arc::new(cur);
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
                    width: config.width,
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
        let needs_output = needs_output_hidden(trace.is_some(), !taps.is_empty());
        if let Some(trace) = trace {
            output.trace.extend(trace);
        }
        if needs_output {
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
mod tests;
