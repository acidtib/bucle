//! Pascal backend with host experts and an optional device expert cache.

use std::{sync::Arc, time::Instant};

use anyhow::{Context, Result, bail, ensure};
use cudarc::{
    driver::{
        CudaContext, CudaEvent, CudaFunction, CudaSlice, CudaStream, CudaView, DevicePtr,
        DevicePtrMut, DeviceRepr, LaunchConfig, PinnedHostSlice, PushKernelArg, ValidAsZeroBits,
        sys::CUevent_flags,
    },
    nvrtc::Ptx,
};

use crate::{
    Model,
    forward::check_route_coverage,
    model::Layer,
    state::Routes,
    tensor::{Kind, Tensor},
};

const THREADS: u32 = 128;
/// Threads per block for the AttnRes mix, which runs one block per token.
const MIX_THREADS: u32 = 1024;
/// Unquantized matrices with at most this many rows use one block per row.
const WIDE_ROWS: u32 = 512;
/// Threads per block for those rows.
const WIDE_THREADS: u32 = 512;
/// Prefill chunk. Each visit reads every routed expert once per chunk, so wider chunks
/// cut CPU miss reads; 64 was fastest on two cards (8: 40.0, 32: 46.7, 64: 48.3,
/// 128: 47.7 Q8_0 prose tokens/s).
const BATCH: usize = 64;
pub static PROBE: [std::sync::atomic::AtomicU64; 8] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 8];
fn probe(i: usize, since: Instant) {
    PROBE[i].fetch_add(
        since.elapsed().as_nanos() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
}
thread_local! { static LAST: std::cell::Cell<Option<Instant>> = const { std::cell::Cell::new(None) }; }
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
/// Key distances per attention block. One block per head walked the whole context, so
/// decode used 24 blocks on 20 SMs and grew about 4 ms per token at 240 tokens.
const ATTEND_SPLIT: u32 = 32;
/// `tiled_queries` in the kernel: queries per prefill attention block.
const TILED_QUERIES: u32 = 12;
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

fn grid(x: u32, y: u32, shared_mem_bytes: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (x, y, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes,
    }
}

macro_rules! launch {
    ($device:expr, $kernel:ident, $grid:expr, $($arg:expr),+ $(,)?) => {{
        let mut args = $device.stream.launch_builder(&$device.$kernel);
        $(args.arg($arg);)+
        // SAFETY: Each call matches the CUDA signature and supplies live,
        // correctly sized buffers. Cudarc tracks reads and writes across streams.
        unsafe { args.launch($grid) }.context(stringify!($kernel))?;
    }};
}

mod dspark;
mod expert_cache;
mod experts;
use expert_cache::{ExpertCache, HitBuffers};
use experts::{ExpertWeights, ExpertWork};

macro_rules! kernels {
    ($($name:ident),+ $(,)?) => {
        struct Device {
            stream: Arc<CudaStream>,
            $($name: CudaFunction,)+
        }

        impl Device {
            fn new(ordinal: usize) -> Result<Self> {
                // SAFETY: This only probes for a loadable system CUDA driver.
                ensure!(unsafe { cudarc::driver::sys::is_culib_present() },
                    "could not find the CUDA driver library");
                let context = CudaContext::new(ordinal)
                    .with_context(|| format!("could not open CUDA device {ordinal}"))?;
                // Automatic event tracking recorded and awaited events on every buffer
                // argument, about 17,000 driver calls per decode token. Work runs on one
                // compute stream; the expert cache's upload stream is the only other one,
                // and `expert_cache.rs` orders it against compute with explicit events.
                // cudarc then also stops recording pinned host buffers' events, so
                // every host read or rewrite of a pinned buffer waits on an explicit
                // event (expert downloads here, hit outputs and staging in the cache).
                // SAFETY: No buffer has been allocated yet, so every buffer is untracked,
                // the cache synchronizes every cross-stream use of its slots, and every
                // pinned buffer access waits on an explicit event as described above.
                unsafe { context.disable_event_tracking() };
                let module = context.load_module(Ptx::from_binary(
                    include_bytes!(concat!(env!("OUT_DIR"), "/inference.cubin")).to_vec()
                )).context("could not load sm_61 cubin")?;
                Ok(Self {
                    stream: context.new_stream()?,
                    $($name: module.load_function(stringify!($name))?,)+
                })
            }
        }
    };
}

kernels!(
    embedding,
    matvec,
    matbatch,
    matvec_q8r,
    matbatch_q8r,
    matvec_multi_q8r,
    matbatch_multi_q8r,
    matvec_nv4r,
    matbatch_nv4r,
    matvec_mx8r,
    matbatch_mx8r,
    experts_q8r,
    experts_batch_q8r,
    experts_nv4r,
    experts_batch_nv4r,
    experts_mx8r,
    experts_batch_mx8r,
    matvec_wide,
    matbatch_wide,
    matvec_columns,
    normalize,
    mix_scores,
    mix_blend,
    controller_pair,
    blend,
    convolve,
    conv_commit,
    feature_mix,
    rope,
    draft_attend,
    swiglu,
    append_kv,
    attend,
    attend_tiled,
    attend_combine,
    gate,
    add,
    route,
    expert_gather,
    expert_situ,
    expert_scatter,
);

struct Matrix {
    data: CudaSlice<u8>,
    kind: u32,
    width: u32,
    rows: u32,
}

/// Device layout code for Q8_0 repacked by [`repack_q8`].
const KIND_Q8_REPACKED: u32 = 4;
/// Device layout code for native NVFP4 repacked by [`repack_nv4`].
const KIND_NV4_REPACKED: u32 = 5;
/// Device layout code for native MXFP8 repacked by [`repack_mx8`].
const KIND_MX8_REPACKED: u32 = 6;
/// Device layout code for an F32 matrix stored column-major (`Device::stacked`).
const KIND_F32_COLUMNS: u32 = 7;
/// Widest F32 matrix that `Device::stacked` stores column-major.
const NARROW_WIDTH: usize = 128;
const Q8_BLOCK: usize = 32;
const Q8_BLOCK_BYTES: usize = 34;

/// Whether a Q8_0 matrix of this width can use the repacked projection kernels,
/// where each warp step covers 128 values.
fn repackable(width: usize) -> bool {
    width.is_multiple_of(128)
}

/// Rewrite GGUF Q8_0 rows (34-byte blocks: fp16 scale, 32 int8 values) as all int8
/// values row-major followed by all fp16 scales, so the device kernels can use
/// aligned 4-byte loads. The output has the same size as the input.
/// Rewrite sidecar NVFP4 rows (FP32 factor, then 9-byte blocks of one E4M3 scale and
/// eight packed bytes) as all packed values row-major, then all scale bytes, then one
/// FP32 factor per row, for the `nv4r` kernels. The output has the same size.
fn repack_nv4(raw: &[u8], width: usize, rows: usize, out: &mut [u8]) -> Result<()> {
    let blocks = width / 16;
    let row_bytes = 4 + blocks * 9;
    ensure!(
        width.is_multiple_of(16) && raw.len() == rows * row_bytes && out.len() == raw.len(),
        "NVFP4 repack shape mismatch"
    );
    let (values, rest) = out.split_at_mut(rows * width / 2);
    let (scales, factors) = rest.split_at_mut(rows * blocks);
    for (((row, values), scales), factor) in raw
        .chunks_exact(row_bytes)
        .zip(values.chunks_exact_mut(width / 2))
        .zip(scales.chunks_exact_mut(blocks))
        .zip(factors.as_chunks_mut::<4>().0)
    {
        let (head, row) = row.split_at(4);
        factor.copy_from_slice(head);
        for ((block, value), scale) in row
            .as_chunks::<9>()
            .0
            .iter()
            .zip(values.as_chunks_mut::<8>().0)
            .zip(scales.iter_mut())
        {
            let [first, rest @ ..] = block;
            *scale = *first;
            value.copy_from_slice(rest);
        }
    }
    Ok(())
}

/// Rewrite sidecar MXFP8 rows (33-byte blocks of one E8M0 scale and 32 values) as all
/// values row-major, then all scale bytes, for the `mx8r` kernels.
fn repack_mx8(raw: &[u8], width: usize, rows: usize, out: &mut [u8]) -> Result<()> {
    let blocks = width / 32;
    ensure!(
        width.is_multiple_of(32) && raw.len() == rows * blocks * 33 && out.len() == raw.len(),
        "MXFP8 repack shape mismatch"
    );
    let (values, scales) = out.split_at_mut(rows * width);
    for ((block, value), scale) in raw
        .as_chunks::<33>()
        .0
        .iter()
        .zip(values.as_chunks_mut::<32>().0)
        .zip(scales.iter_mut())
    {
        let [first, rest @ ..] = block;
        *scale = *first;
        value.copy_from_slice(rest);
    }
    Ok(())
}

/// Bytes of an expert matrix once repacked: `GgmlNv4` gains the per-row factor that
/// `Nv4` rows carry and the device layout expects.
fn repacked_len(kind: Kind, raw_len: usize, rows: usize) -> usize {
    match kind {
        Kind::GgmlNv4 => raw_len + 4 * rows,
        _ => raw_len,
    }
}

/// Rewrite GGML NVFP4 rows (`Kind::GgmlNv4`) in the `nv4r` layout of `repack_nv4`:
/// values row-major with value `2k` in the low nibble of byte `k`, then one E4M3 scale
/// byte per 16 values, then `factor` once per row. The codes and scales are the same
/// bytes, so the device decodes the same weights as for the checkpoint's `Nv4` rows.
fn repack_ggml_nv4(
    raw: &[u8],
    width: usize,
    rows: usize,
    out: &mut [u8],
    factor: f32,
) -> Result<()> {
    ensure!(
        width.is_multiple_of(64)
            && raw.len() == rows * width / 64 * 36
            && out.len() == repacked_len(Kind::GgmlNv4, raw.len(), rows),
        "GGML NVFP4 repack shape mismatch"
    );
    let (values, rest) = out.split_at_mut(rows * width / 2);
    let (scales, factors) = rest.split_at_mut(rows * width / 16);
    for (block, (values, scales)) in raw.as_chunks::<36>().0.iter().zip(
        values
            .as_chunks_mut::<32>()
            .0
            .iter_mut()
            .zip(scales.as_chunks_mut::<4>().0),
    ) {
        let (block_scales, packed) = block.split_at(4);
        scales.copy_from_slice(block_scales);
        for (sub, packed) in packed.as_chunks::<8>().0.iter().enumerate() {
            let nibble = |value: usize| {
                let byte = packed[value % 8];
                if value < 8 { byte & 15 } else { byte >> 4 }
            };
            for pair in 0..8 {
                values[sub * 8 + pair] = nibble(2 * pair) | nibble(2 * pair + 1) << 4;
            }
        }
    }
    for row in factors.as_chunks_mut::<4>().0 {
        row.copy_from_slice(&factor.to_le_bytes());
    }
    Ok(())
}

/// Repack an expert matrix for the device kernels, returning the device layout code.
/// `factor` is the expert's factor for `GgmlNv4` and unused otherwise.
fn repack_expert(
    kind: Kind,
    raw: &[u8],
    (width, rows): (usize, usize),
    out: &mut [u8],
    factor: f32,
) -> Result<u32> {
    match kind {
        Kind::Q8 => repack_q8(raw, width, rows, out).map(|()| KIND_Q8_REPACKED),
        Kind::Nv4 => repack_nv4(raw, width, rows, out).map(|()| KIND_NV4_REPACKED),
        Kind::GgmlNv4 => repack_ggml_nv4(raw, width, rows, out, factor).map(|()| KIND_NV4_REPACKED),
        Kind::Mx8 => repack_mx8(raw, width, rows, out).map(|()| KIND_MX8_REPACKED),
        _ => anyhow::bail!("unsupported expert format {kind:?}"),
    }
}

fn repack_q8(raw: &[u8], width: usize, rows: usize, out: &mut [u8]) -> Result<()> {
    let blocks = width / Q8_BLOCK;
    ensure!(
        width.is_multiple_of(Q8_BLOCK)
            && raw.len() == rows * blocks * Q8_BLOCK_BYTES
            && out.len() == raw.len(),
        "Q8_0 repack shape mismatch"
    );
    let (values, scales) = out.split_at_mut(rows * width);
    for ((block, value), scale) in raw
        .as_chunks::<Q8_BLOCK_BYTES>()
        .0
        .iter()
        .zip(values.as_chunks_mut::<Q8_BLOCK>().0)
        .zip(scales.as_chunks_mut::<2>().0)
    {
        let (head, tail) = block.split_at(2);
        scale.copy_from_slice(head);
        value.copy_from_slice(tail);
    }
    Ok(())
}

struct Controller {
    down: Matrix,
    /// Gain rows, then forget rows: both read the same hidden vector, so one launch
    /// computes both, each row exactly as on its own.
    gain_forget: Matrix,
}

struct LayerWeights {
    q: Matrix,
    k: Matrix,
    v: Matrix,
    attention_out: Matrix,
    gate: Matrix,
    sink: Matrix,
    relative: Matrix,
    relative_bias: Vector,
    q_scale: Vector,
    relative_scale: Vector,
    conv: [Vector; 4],
    dynamic: Option<[Matrix; 2]>,
    attention_norm: [Vector; 3],
    attention_query: Option<Vector>,
    mlp_query: Vector,
    mlp_norm: Vector,
    router: Matrix,
    router_bias: Option<Vector>,
    messages: Option<(Vector, [Controller; 4])>,
}

struct Slot {
    keys: Vector,
    values: Vector,
    capacity: usize,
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

/// A verification chunk's convolution inputs, for `CudaState::commit`: slot, which of
/// the slot's four convolutions, and that convolution's input rows.
type PendingRows = Vec<(usize, usize, Vector)>;

#[derive(Default)]
struct Output {
    logits: Vec<Vec<f32>>,
    trace: Vec<Vec<Vec<f32>>>,
}

struct ExpertBuffers {
    input: PinnedHostSlice<f32>,
    chosen: PinnedHostSlice<u32>,
    weights: PinnedHostSlice<f32>,
    output: PinnedHostSlice<f32>,
    device_output: Vector,
    hits: Option<HitBuffers>,
}

impl ExpertBuffers {
    fn new(device: &Device, width: usize, top: usize, batch: usize, cache: bool) -> Result<Self> {
        Ok(Self {
            input: device.pinned(width * batch)?,
            chosen: device.pinned(top * batch)?,
            weights: device.pinned(top * batch)?,
            output: device.pinned(width * batch)?,
            device_output: device.buffer(width * batch)?,
            hits: cache
                .then(|| HitBuffers::new(device, width, top * batch))
                .transpose()?,
        })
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
    initial_free: usize,
    lowest_free: usize,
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
                + seconds(&visit.upload_end, &visit.dense_end)?;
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

    fn sample(&mut self, device: &Device) -> Result<()> {
        if self.enabled {
            let (free, _) = device.stream.context().mem_get_info()?;
            self.lowest_free = self.lowest_free.min(free);
        }
        Ok(())
    }
}

pub struct CudaState<'a> {
    model: &'a Model,
    device: Device,
    layers: Vec<LayerWeights>,
    embedding: Matrix,
    embedding_norm: Vector,
    output: Matrix,
    output_norm: Vector,
    output_query: Vector,
    slots: Vec<Slot>,
    position: usize,
    capacity: usize,
    forced_routes: Option<Routes>,
    recorded_routes: Option<Vec<usize>>,
    timing: Timing,
    expert_buffers: Option<ExpertBuffers>,
    expert_work: ExpertWork,
    expert_cache: Option<ExpertCache>,
    /// While verifying: the chunk's start position and its convolution inputs.
    pending: Option<(usize, PendingRows)>,
    drafter: Option<dspark::Dspark>,
    /// The last chunk's drafter taps (tap-major) and its row count.
    features: Option<(Vector, usize)>,
}

impl Device {
    /// Upload a projection matrix, repacking Q8_0 for the aligned kernels when the
    /// width allows it.
    fn matrix(&self, map: &[u8], tensor: Tensor) -> Result<Matrix> {
        let (kind, width, rows) = tensor.shape();
        if !(matches!(kind, Kind::Q8) && repackable(width)) {
            return self.matrix_raw(map, tensor);
        }
        let raw = map.get(tensor.range()).context("invalid tensor range")?;
        let mut packed = vec![0; raw.len()];
        repack_q8(raw, width, rows, &mut packed)?;
        Ok(Matrix {
            data: self.stream.clone_htod(&packed)?,
            kind: KIND_Q8_REPACKED,
            width: u32::try_from(width).context("CUDA matrix is too wide")?,
            rows: u32::try_from(rows).context("CUDA matrix has too many rows")?,
        })
    }

    /// Uploads `first` with `second`'s rows appended. Both take the same input.
    fn stacked(&self, map: &[u8], first: Tensor, second: Tensor) -> Result<Matrix> {
        let (kind, width, rows) = first.shape();
        let (second_kind, second_width, second_rows) = second.shape();
        ensure!(
            std::mem::discriminant(&kind) == std::mem::discriminant(&second_kind)
                && width == second_width,
            "stacked matrices need one format and width"
        );
        let mut bytes = map
            .get(first.range())
            .context("invalid tensor range")?
            .to_vec();
        bytes.extend_from_slice(map.get(second.range()).context("invalid tensor range")?);
        let rows = rows + second_rows;
        if !(matches!(kind, Kind::F32) && width <= NARROW_WIDTH) {
            return self.matrix(&bytes, Tensor::new(kind, &[width, rows], 0)?);
        }
        // Narrow rows (the controllers' gain and forget, 64 columns) left a warp per row
        // reading 256 bytes; column-major lets one thread per row read coalesced.
        let mut columns = vec![0u8; bytes.len()];
        for (row, values) in bytes.chunks_exact(width * 4).enumerate() {
            for (column, value) in values.as_chunks::<4>().0.iter().enumerate() {
                let start = (column * rows + row) * 4;
                columns
                    .get_mut(start..start + 4)
                    .context("column-major matrix size")?
                    .copy_from_slice(value);
            }
        }
        Ok(Matrix {
            data: self.stream.clone_htod(&columns)?,
            kind: KIND_F32_COLUMNS,
            width: u32::try_from(width).context("CUDA matrix is too wide")?,
            rows: u32::try_from(rows).context("CUDA matrix has too many rows")?,
        })
    }

    /// Upload a matrix in its GGUF layout, as the row-gather kernel expects.
    fn matrix_raw(&self, map: &[u8], tensor: Tensor) -> Result<Matrix> {
        let (kind, width, rows) = tensor.shape();
        Ok(Matrix {
            data: self
                .stream
                .clone_htod(map.get(tensor.range()).context("invalid tensor range")?)?,
            kind: match kind {
                Kind::F32 => 0,
                Kind::F16 => 1,
                Kind::BF16 => 2,
                Kind::Q8 => 3,
                Kind::Nv4 | Kind::Mx8 | Kind::GgmlNv4 => {
                    anyhow::bail!("native expert formats are not dense CUDA matrices")
                }
            },
            width: u32::try_from(width).context("CUDA matrix is too wide")?,
            rows: u32::try_from(rows).context("CUDA matrix has too many rows")?,
        })
    }

    fn layer(&self, map: &[u8], layer: &Layer) -> Result<LayerWeights> {
        let matrix = |tensor| self.matrix(map, tensor);
        let vector = |values: &[f32]| Ok::<_, anyhow::Error>(self.stream.clone_htod(values)?);
        let [conv_k, conv_v, conv_attention, conv_mlp] = &layer.conv;
        let [norm_q, norm_k, norm_v] = &layer.attention_norm;
        Ok(LayerWeights {
            q: matrix(layer.q)?,
            k: matrix(layer.k)?,
            v: matrix(layer.v)?,
            attention_out: matrix(layer.attention_out)?,
            gate: matrix(layer.gate)?,
            sink: matrix(layer.sink)?,
            relative: matrix(layer.relative)?,
            relative_bias: vector(&layer.relative_bias)?,
            q_scale: vector(&layer.q_scale)?,
            relative_scale: vector(&layer.relative_scale)?,
            conv: [
                vector(conv_k)?,
                vector(conv_v)?,
                vector(conv_attention)?,
                vector(conv_mlp)?,
            ],
            dynamic: layer
                .dynamic
                .map(|[k, v]| Ok::<_, anyhow::Error>([matrix(k)?, matrix(v)?]))
                .transpose()?,
            attention_norm: [vector(norm_q)?, vector(norm_k)?, vector(norm_v)?],
            attention_query: layer
                .attention_query
                .map(|tensor| vector(&tensor.values(map)?))
                .transpose()?,
            mlp_query: vector(&layer.mlp_query)?,
            mlp_norm: vector(&layer.mlp_norm)?,
            router: matrix(layer.router)?,
            router_bias: layer.router_bias.as_deref().map(vector).transpose()?,
            messages: layer
                .loop_weights
                .as_ref()
                .map(|weights| -> Result<_> {
                    let controller = |(down, gain, forget)| {
                        Ok::<_, anyhow::Error>(Controller {
                            down: matrix(down)?,
                            gain_forget: self.stacked(map, gain, forget)?,
                        })
                    };
                    let [q, k, v, mlp] = weights.controllers;
                    Ok((
                        vector(&weights.queries.values(map)?)?,
                        [
                            controller(q)?,
                            controller(k)?,
                            controller(v)?,
                            controller(mlp)?,
                        ],
                    ))
                })
                .transpose()?,
        })
    }

    fn slot(&self, model: &Model, layer: &Layer, capacity: usize) -> Result<Slot> {
        // A chunk appends all K/V before attention, so leave room for its
        // future positions without evicting keys needed by its first token.
        let capacity = if layer.sliding {
            capacity.min(model.config.window + BATCH - 1)
        } else {
            capacity
        };
        let alloc = |len| self.stream.alloc_zeros::<f32>(len);
        let kv = layer.kv_width();
        let cache = capacity
            .checked_mul(kv)
            .context("CUDA KV cache size overflow")?;
        let past = model.config.kernel - 1;
        let hidden = model.config.width;
        // Attention reads only positions already written by append_kv.
        let keys = self.buffer(cache)?;
        let values = self.buffer(cache)?;
        Ok(Slot {
            keys,
            values,
            capacity,
            conv: [
                alloc(kv * past)?,
                alloc(kv * past)?,
                alloc(hidden * past)?,
                alloc(hidden * past)?,
            ],
        })
    }

    fn buffer<T: DeviceRepr>(&self, len: usize) -> Result<CudaSlice<T>> {
        // SAFETY: Private scratch buffers are initialized by a kernel or a
        // copy before any kernel or host transfer reads them.
        Ok(unsafe { self.stream.alloc(len)? })
    }

    fn pinned<T: DeviceRepr + ValidAsZeroBits>(&self, len: usize) -> Result<PinnedHostSlice<T>> {
        // Portable, so the second card can copy from it too (`docs/two-gpu-plan.md`).
        // SAFETY: Use cacheable host memory for CPU reads and initialize it
        // before exposing typed slices.
        let mut buffer = unsafe {
            self.stream
                .context()
                .alloc_pinned_with_flags::<T>(len, cudarc::driver::sys::CU_MEMHOSTALLOC_PORTABLE)?
        };
        unsafe { buffer.as_mut_ptr()?.write_bytes(0, len) };
        Ok(buffer)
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
            &matrix.width
        );
        Ok(out)
    }

    fn project(
        &self,
        matrix: &Matrix,
        input: &Vector,
        batch: u32,
        rows: u32,
        cap: f32,
    ) -> Result<Vector> {
        let mut out = self.buffer(rows as usize * batch as usize)?;
        let blocks = rows.div_ceil(THREADS / 32);
        let repacked = match matrix.kind {
            KIND_Q8_REPACKED => Some((&self.matvec_q8r, &self.matbatch_q8r)),
            KIND_NV4_REPACKED => Some((&self.matvec_nv4r, &self.matbatch_nv4r)),
            KIND_MX8_REPACKED => Some((&self.matvec_mx8r, &self.matbatch_mx8r)),
            _ => None,
        };
        if let Some((single, batched)) = repacked {
            let (kernel, tile) = if batch == 1 {
                (single, 1)
            } else {
                (batched, 4)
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
            // SAFETY: matches the shared signature of the repacked projection kernels,
            // with live buffers sized for `rows` outputs per token.
            unsafe { args.launch(grid(blocks, batch.div_ceil(tile), 0)) }
                .context("repacked projection")?;
        } else if matrix.kind <= 2 && rows <= WIDE_ROWS {
            let kernel = if batch == 1 {
                &self.matvec_wide
            } else {
                &self.matbatch_wide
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
            // SAFETY: matches the CUDA signature of matvec_wide and matbatch_wide, with
            // live buffers sized for `rows` outputs per token.
            // 512 threads: a block reads a whole 2,304- or 4,608-column row, and with 128
            // threads too few loads were in flight (11.6 us for the controllers' 64 rows).
            let config = LaunchConfig {
                grid_dim: (rows, batch.div_ceil(tile), 1),
                block_dim: (WIDE_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe { args.launch(config) }.context("matvec_wide")?;
        } else if matrix.kind == KIND_F32_COLUMNS {
            ensure!(cap == 0.0, "column-major matrices take no soft cap");
            launch!(
                self,
                matvec_columns,
                grid(rows.div_ceil(THREADS), batch, 0),
                &matrix.data,
                input,
                &mut out,
                &matrix.width,
                &rows
            );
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
    fn experts(
        &self,
        kind: u32,
        tasks: &CudaView<u64>,
        input: &Vector,
        (width, rows): (u32, u32),
        (widest, experts): (u32, u32),
        packed: u32,
    ) -> Result<Vector> {
        let mut out = self.buffer(rows as usize * packed as usize)?;
        let (single, batched) = match kind {
            KIND_Q8_REPACKED => (&self.experts_q8r, &self.experts_batch_q8r),
            KIND_NV4_REPACKED => (&self.experts_nv4r, &self.experts_batch_nv4r),
            KIND_MX8_REPACKED => (&self.experts_mx8r, &self.experts_batch_mx8r),
            _ => bail!("cached experts must use a repacked format"),
        };
        let (kernel, tile) = if widest == 1 {
            (single, 1)
        } else {
            (batched, 4)
        };
        let mut args = self.stream.launch_builder(kernel);
        args.arg(tasks)
            .arg(input)
            .arg(&mut out)
            .arg(&width)
            .arg(&rows);
        let config = LaunchConfig {
            grid_dim: (rows.div_ceil(THREADS / 32), widest.div_ceil(tile), experts),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: matches the grouped kernels' signature. Every task points at a live
        // slot of this format holding `rows` rows of `width`, and its run of packed rows
        // lies inside `input` and `out`.
        unsafe { args.launch(config) }.context("grouped expert projection")?;
        Ok(out)
    }

    fn mat(&self, matrix: &Matrix, input: &Vector, batch: u32) -> Result<Vector> {
        self.project(matrix, input, batch, matrix.rows, 0.0)
    }

    /// Projects one input through several matrices. Repacked Q8_0 matrices of one width
    /// share a launch: about half of a decode visit's projections are small (sinks 24
    /// rows, dynamic convolution 32, relative 384), and a launch costs about 6 us however
    /// little it reads. Outputs are bit-identical to `mat`.
    fn mats(&self, matrices: &[&Matrix], input: &Vector, batch: u32) -> Result<Vec<Vector>> {
        let shared = matrices.first().is_some_and(|first| {
            matrices.len() <= MAX_PROJECTIONS
                && matrices
                    .iter()
                    .all(|matrix| matrix.kind == KIND_Q8_REPACKED && matrix.width == first.width)
        });
        if !shared {
            return matrices
                .iter()
                .map(|matrix| self.mat(matrix, input, batch))
                .collect();
        }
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
        let (kernel, tile) = if batch == 1 {
            (&self.matvec_multi_q8r, 1)
        } else {
            (&self.matbatch_multi_q8r, 4)
        };
        let width = matrices.first().map_or(0, |matrix| matrix.width);
        let mut args = self.stream.launch_builder(kernel);
        args.arg(&projections).arg(input).arg(&width).arg(&batch);
        let config = LaunchConfig {
            grid_dim: (
                most_rows.div_ceil(THREADS / 32),
                batch.div_ceil(tile),
                matrices.len() as u32,
            ),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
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
        let hidden = self.mat(&controller.down, &pair, batch)?;
        let gain_forget = self.mat(&controller.gain_forget, &hidden, batch)?;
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

    /// Attention for `batch` queries at `position`. `inputs` are q, relative, sinks, the
    /// relative bias table, keys and values; `shape` is (head width, heads, KV heads,
    /// relative width, extent, KV capacity, window).
    fn attend(
        &self,
        inputs: [&Vector; 6],
        shape: [u32; 7],
        (position, batch, split): (u32, u32, u32),
    ) -> Result<Vector> {
        let [q, relative, sinks, table, keys, values] = inputs;
        let [width, heads, kv_heads, rel_width, extent, capacity, window] = shape;
        let group = heads / kv_heads;
        if batch > SPLIT_BATCH && width == THREADS && group <= TILED_QUERIES {
            // A prefill chunk: tile queries so each key and value row is read once per
            // block instead of once per (token, head).
            let tokens = TILED_QUERIES / group;
            let mut out = self.buffer(q.len())?;
            launch!(
                self,
                attend_tiled,
                grid(kv_heads, batch.div_ceil(tokens), 0),
                q,
                relative,
                sinks,
                table,
                keys,
                values,
                &mut out,
                &width,
                &heads,
                &kv_heads,
                &rel_width,
                &extent,
                &capacity,
                &window,
                &position,
                &batch,
                &tokens
            );
            return Ok(out);
        }
        let splits = (position + batch).min(window).div_ceil(split);
        let mut partial =
            self.buffer::<f32>((batch * heads * splits) as usize * (width as usize + 2))?;
        launch!(
            self,
            attend,
            LaunchConfig {
                grid_dim: (heads, batch, splits),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            },
            q,
            relative,
            sinks,
            table,
            keys,
            values,
            &mut partial,
            &width,
            &heads,
            &kv_heads,
            &rel_width,
            &extent,
            &capacity,
            &window,
            &position,
            &split
        );
        let mut out = self.buffer(q.len())?;
        launch!(
            self,
            attend_combine,
            grid(heads, batch, 0),
            &partial,
            &mut out,
            &width,
            &heads,
            &splits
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

impl<'a> CudaState<'a> {
    pub fn new(model: &'a Model, capacity: usize, benchmark: bool) -> Result<Self> {
        Self::with_expert_cache(model, capacity, benchmark, (0, 0))
    }

    pub fn with_expert_cache(
        model: &'a Model,
        capacity: usize,
        benchmark: bool,
        expert_cache_mib: (usize, usize),
    ) -> Result<Self> {
        // `max_past` in the convolution kernels keeps the history ring in registers.
        ensure!(
            model.config.kernel <= 9,
            "the CUDA backend supports convolution kernels of at most 9 taps"
        );
        let config = &model.config;
        ensure!(
            expert_cache_mib.0 != 0 || expert_cache_mib.1 == 0,
            "a second-GPU expert cache also needs a cache on the first GPU"
        );
        ensure!(
            (1..=config.context.min(i32::MAX as usize)).contains(&capacity),
            "invalid CUDA request context capacity {capacity}"
        );
        // The current attention kernel owns one output channel per thread.
        ensure!(
            model
                .layers
                .iter()
                .all(|layer| layer.head_width <= THREADS as usize),
            "CUDA requires attention head width <= {THREADS}"
        );
        let max_batch_width = (i32::MAX as usize) / BATCH;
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
        let device = Device::new(0)?;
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
                device.layer(map, layer).with_context(|| {
                    format!("could not upload CUDA weights for physical layer {index}")
                })
            })
            .collect::<Result<_>>()?;
        let embedding = device
            .matrix_raw(map, model.embedding)
            .context("could not upload CUDA token embeddings")?;
        let output = device
            .matrix(map, model.output)
            .context("could not upload CUDA output weights")?;
        let embedding_norm = device.stream.clone_htod(&model.embedding_norm)?;
        let output_norm = device.stream.clone_htod(&model.output_norm)?;
        let output_query = device.stream.clone_htod(&model.output_query)?;
        let slots = model
            .schedule
            .physical_by_slot()
            .iter()
            .enumerate()
            .map(|(slot, &layer)| {
                device
                    .slot(
                        model,
                        model.layers.get(layer).context("invalid slot layer")?,
                        capacity,
                    )
                    .with_context(|| {
                        format!("could not allocate CUDA cache slot {slot} for context {capacity}")
                    })
            })
            .collect::<Result<_>>()?;
        device.stream.synchronize()?;
        let expert_cache = (expert_cache_mib.0 != 0)
            .then(|| ExpertCache::new(&device, model, expert_cache_mib))
            .transpose()?;
        device.stream.synchronize()?;
        let mut timing = Timing {
            enabled: benchmark,
            initial_free,
            lowest_free: initial_free,
            ..Timing::default()
        };
        timing.sample(&device)?;
        Ok(Self {
            model,
            device,
            layers,
            embedding,
            embedding_norm,
            output,
            output_norm,
            output_query,
            slots,
            position: 0,
            capacity,
            forced_routes: None,
            recorded_routes: None,
            timing,
            expert_buffers: None,
            expert_work: ExpertWork::default(),
            expert_cache,
            pending: None,
            drafter: None,
            features: None,
        })
    }

    /// Starts a fresh sequence without reloading weights or evicting cached experts.
    pub fn reset(&mut self) -> Result<()> {
        // K/V rows are overwritten before use and attention cannot read past the new position.
        // Convolution, in contrast, reads its short history even at the start of a sequence.
        for slot in &mut self.slots {
            for history in &mut slot.conv {
                if !history.is_empty() {
                    self.device.stream.memset_zeros(history)?;
                }
            }
        }
        self.position = 0;
        self.pending = None;
        self.features = None;
        if let Some(cache) = &mut self.expert_cache {
            cache.reset_sequence();
        }
        if let Some(drafter) = &mut self.drafter {
            drafter.context = 0;
        }
        if let Some(routes) = &mut self.recorded_routes {
            routes.clear();
        }
        Ok(())
    }

    /// Runs `ids` (the next token, then draft tokens) without committing the short
    /// convolution histories, and returns one logit row per token. `commit` must follow.
    /// Keys and values for rejected tokens stay in the ring past the committed position,
    /// where attention never reads them; the sliding ring keeps `BATCH - 1` rows of slack
    /// so they never overwrite a row still in the window.
    pub fn verify(&mut self, ids: &[usize]) -> Result<Vec<Vec<f32>>> {
        ensure!(
            !ids.is_empty() && ids.len() <= BATCH,
            "verify takes 1 to {BATCH} tokens"
        );
        ensure!(self.pending.is_none(), "verify without commit");
        self.pending = Some((self.position, Vec::new()));
        let result = self.run(ids, false);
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
        self.drafter = Some(dspark::Dspark::load(
            &self.device,
            self.model,
            path,
            self.capacity + BATCH,
        )?);
        Ok(())
    }

    pub fn has_drafter(&self) -> bool {
        self.drafter.is_some()
    }

    /// Feeds the first `rows` rows of the last chunk's taps to the drafter.
    fn extend_drafter(&mut self, rows: usize) -> Result<()> {
        let (Some(drafter), Some((features, stride))) = (&mut self.drafter, self.features.take())
        else {
            return Ok(());
        };
        drafter.extend(&self.device, &features, (stride, rows, self.position))
    }

    /// Up to `count` DSpark drafts after `anchor`, the next token to verify.
    pub fn draft(&mut self, anchor: usize, count: usize) -> Result<Vec<usize>> {
        let Some(drafter) = &self.drafter else {
            bail!("no DSpark drafter attached");
        };
        let width = self.model.config.width as u32;
        let raw = self.device.gather(&self.embedding, &[anchor])?;
        let embedded = self.device.norm(
            &raw,
            Some(&self.embedding_norm),
            (width, 1),
            self.model.config.epsilon,
        )?;
        drafter.draft(
            &self.device,
            self.model,
            (&embedded, &self.output),
            anchor,
            count,
        )
    }

    /// Keeps the first `accepted` tokens of the last `verify`.
    pub fn commit(&mut self, accepted: usize) -> Result<()> {
        let (start, rows) = self.pending.take().context("commit without verify")?;
        ensure!(
            accepted >= 1 && start + accepted <= self.position,
            "commit count outside the verified tokens"
        );
        let kernel = self.model.config.kernel as u32;
        let (position, count) = (start as u32, accepted as u32);
        for (slot, index, input) in &rows {
            let history = self
                .slots
                .get_mut(*slot)
                .and_then(|slot| slot.conv.get_mut(*index))
                .context("pending convolution history")?;
            let channels = (input.len() / (self.position - start)) as u32;
            let device = &self.device;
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
        self.extend_drafter(accepted)?;
        self.position = start + accepted;
        Ok(())
    }

    pub fn force_routes(&mut self, ids: &[i32]) -> Result<()> {
        self.forced_routes = Some(self.model.parse_routes(ids)?);
        Ok(())
    }

    pub fn record_routes(&mut self) {
        self.recorded_routes = Some(Vec::new());
    }

    pub fn take_routes(&mut self) -> Vec<usize> {
        self.recorded_routes.take().unwrap_or_default()
    }

    pub fn prefill(&mut self, ids: &[usize]) -> Result<Vec<Vec<f32>>> {
        Ok(self.run(ids, false)?.logits)
    }

    pub fn decode(&mut self, id: usize) -> Result<Vec<f32>> {
        self.prefill(&[id])?.pop().context("missing decoded token")
    }

    pub fn trace(&mut self, ids: &[usize]) -> Result<Vec<Vec<Vec<f32>>>> {
        Ok(self.run(ids, true)?.trace)
    }

    fn run(&mut self, ids: &[usize], trace: bool) -> Result<Output> {
        ensure!(
            ids.len() <= self.capacity - self.position,
            "CUDA request context capacity exceeded"
        );
        ensure!(
            ids.iter().all(|&id| id < self.model.config.vocab),
            "token ID outside unpadded vocabulary"
        );
        check_route_coverage(self.forced_routes.as_ref(), self.position + ids.len())?;
        let mut output = Output::default();
        for ids in ids.chunks(BATCH) {
            self.run_chunk(ids, trace, &mut output)?;
            if self.pending.is_none() {
                self.extend_drafter(ids.len())?;
            }
            self.position += ids.len();
        }
        Ok(output)
    }

    fn run_chunk(&mut self, ids: &[usize], trace: bool, output: &mut Output) -> Result<()> {
        let model = self.model;
        let config = &model.config;
        let device = &self.device;
        let timing = &mut self.timing;
        let position = self.position;
        let batch = ids.len();
        let chunk = Chunk {
            position: position as u32,
            batch: batch as u32,
            keep_history: self.pending.is_none(),
        };
        let width = config.width as u32;
        let kernel = config.kernel as u32;
        let len = config.width * batch;
        timing.tokens += batch;
        let initial = timing.event(device)?;
        let raw = device.gather(&self.embedding, ids)?;
        let mut cur = Arc::new(device.norm(
            &raw,
            Some(&self.embedding_norm),
            (width, chunk.batch),
            config.epsilon,
        )?);
        timing.dense += Timing::seconds(&initial, &timing.event(device)?)?;
        let mut blocks = Vec::new();
        let mut stack = device.buffer(len * (model.schedule.visits().len() + 1))?;
        let mut prelude: Option<(Hidden, usize)> = None;
        let mut bank = Vec::new();
        let mut bank_stack = None;
        let mut trace = trace.then(|| vec![Vec::new(); batch]);
        let mut recorded = self
            .recorded_routes
            .as_ref()
            .map(|_| vec![Vec::new(); batch]);
        let taps = self
            .drafter
            .as_ref()
            .map(|drafter| drafter.taps.clone())
            .unwrap_or_default();
        let mut features = (!taps.is_empty())
            .then(|| device.buffer::<f32>(taps.len() * len))
            .transpose()?;
        let capture = |tap: usize, rows: &Vector, features: &mut Option<Vector>| -> Result<()> {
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
        };
        for (visit_index, visit) in model.schedule.visits().iter().enumerate() {
            let layer = model
                .layers
                .get(visit.layer)
                .context("invalid physical layer")?;
            let weights = self
                .layers
                .get(visit.layer)
                .context("missing CUDA weights")?;
            let slot = self
                .slots
                .get_mut(visit.slot)
                .context("invalid cache slot")?;
            let dense_begin = timing.event(device)?;
            if visit.layer == model.schedule.start {
                if visit.pass == 0 {
                    prelude = Some((cur.clone(), blocks.len()));
                } else {
                    let (prelude, count) = prelude.as_ref().context("missing prelude")?;
                    bank = blocks.drain(*count..).skip(1).collect();
                    bank.push(std::mem::replace(&mut cur, prelude.clone()));
                    // The bank is fixed for the whole pass, so pack it once.
                    bank_stack = Some(device.pack(&bank, len)?);
                }
            }
            // Taps read the residual stream entering the visit (after the loop reset).
            capture(visit_index, &cur, &mut features)?;
            let messages = if visit.pass > 0 {
                weights
                    .messages
                    .as_ref()
                    .map(|(queries, controllers)| {
                        let stack = bank_stack.as_ref().context("missing message bank")?;
                        let sources = Sources {
                            stack,
                            blocks: bank.len(),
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
                stack: &stack,
                blocks: blocks.len(),
                partial: Some(&cur),
            });
            let shared = match (&weights.attention_query, &attn_sources) {
                (Some(query), Some(sources)) if layer.sliding => {
                    Arc::new(device.mix(*sources, (query, 0), width, chunk.batch)?)
                }
                _ => cur.clone(),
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
                outputs.push(device.mats(matrices, input, chunk.batch)?.into_iter());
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
            let [conv_k, conv_v, conv_attention, conv_mlp] = &weights.conv;
            let [history_k, history_v, history_attention, history_mlp] = &mut slot.conv;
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
                self.capacity as u32
            };
            let extent = if layer.sliding {
                config.window as u32
            } else {
                config.rel_extent as u32
            };
            let kv_width = head_width * kv_heads;
            let capacity = slot.capacity as u32;
            launch!(
                device,
                append_kv,
                grid(kv_width.div_ceil(THREADS), chunk.batch, 0),
                &k,
                &v,
                &mut slot.keys,
                &mut slot.values,
                &kv_width,
                &capacity,
                &chunk.position
            );
            let attention = device.attend(
                [
                    &q,
                    &relative,
                    &sinks,
                    &weights.relative_bias,
                    &slot.keys,
                    &slot.values,
                ],
                [
                    head_width, heads, kv_heads, rel_width, extent, capacity, window,
                ],
                // A long prefill chunk already fills the GPU with heads x tokens blocks.
                (
                    chunk.position,
                    chunk.batch,
                    if chunk.batch <= SPLIT_BATCH {
                        ATTEND_SPLIT
                    } else {
                        window
                    },
                ),
            )?;
            let attention_end = timing.event(device)?;

            let gated = device.pointwise(&attention, &gating, true)?;
            let projected = device.mat(&weights.attention_out, &gated, chunk.batch)?;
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
                let index = blocks.len();
                let mut view = stack
                    .try_slice_mut(index * len..(index + 1) * len)
                    .context("mix block stack is too small")?;
                device.stream.memcpy_dtod(cur.as_ref(), &mut view)?;
                blocks.push(std::mem::replace(&mut cur, Arc::new(attention)));
            } else {
                cur = Arc::new(device.pointwise(&cur, &attention, false)?);
            }
            let sources = Sources {
                stack: &stack,
                blocks: blocks.len(),
                partial: Some(&cur),
            };
            let mlp = device.mix(sources, (&weights.mlp_query, 0), width, chunk.batch)?;
            let controlled = control(&mlp, 3)?;
            let mlp = device.norm(
                controlled.as_ref().unwrap_or(&mlp),
                Some(&weights.mlp_norm),
                (width, chunk.batch),
                config.epsilon,
            )?;
            let logits = device.mat(&weights.router, &mlp, chunk.batch)?;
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

            if !self.expert_buffers.as_ref().is_some_and(|buffers| {
                buffers.chosen.len() == chosen.len() && buffers.input.len() == mlp.len()
            }) {
                self.expert_buffers = Some(ExpertBuffers::new(
                    device,
                    config.width,
                    top,
                    batch,
                    self.expert_cache.is_some(),
                )?);
            }
            let buffers = self
                .expert_buffers
                .as_mut()
                .context("missing CUDA expert buffers")?;
            device.stream.memcpy_dtoh(&mlp, &mut buffers.input)?;
            device.stream.memcpy_dtoh(&chosen, &mut buffers.chosen)?;
            device.stream.memcpy_dtoh(&mixing, &mut buffers.weights)?;
            // Without event tracking cudarc no longer records the pinned buffers'
            // events, so `as_slice` would not wait for these copies. This also
            // orders the previous visit's uploads from the pinned buffers before
            // the host rewrites them.
            let downloaded = device
                .stream
                .record_event(Some(CUevent_flags::CU_EVENT_BLOCKING_SYNC))?;
            let transfer_end = timing.event(device)?;
            let wait_begin = Instant::now();
            if let Some(last) = LAST.with(|c| c.get()) {
                probe(0, last);
            }
            downloaded.synchronize()?;
            let inputs = buffers.input.as_slice()?;
            let choices = buffers.chosen.as_slice()?;
            let scales = buffers.weights.as_slice()?;
            let destination = buffers.output.as_mut_slice()?;
            let expert_begin = Instant::now();
            let work = &mut self.expert_work;
            work.group(choices);
            let hit_begin = timing.event(device)?;
            let (admissions, hits) = match (&mut self.expert_cache, &mut buffers.hits) {
                (Some(cache), Some(buffers)) => cache.launch_hits(
                    device,
                    buffers,
                    (&mlp, inputs),
                    work,
                    config,
                    (visit.layer, position, top),
                )?,
                _ => (Vec::new(), false),
            };
            let hit_end = if hits { timing.event(device)? } else { None };
            probe(1, expert_begin);
            let compute_begin = Instant::now();
            let weights = ExpertWeights {
                gate_up: layer.gate_up.expert_rows(model.expert_map())?,
                down: layer.down.expert_rows(model.expert_map())?,
                hidden: layer.expert_width,
                top,
            };
            let mut compute = || {
                work.compute(
                    config,
                    &weights,
                    inputs,
                    timing.enabled.then_some(&mut timing.expert_phases),
                )
            };
            if let (Some(cache), false) = (&mut self.expert_cache, admissions.is_empty()) {
                let (cpu, upload) =
                    rayon::join(compute, || cache.upload_all(model, layer, admissions));
                cpu?;
                upload?;
            } else {
                compute()?;
            }

            let hit_wait = Instant::now();
            probe(2, compute_begin);
            let gpu_output = buffers
                .hits
                .as_ref()
                .filter(|_| hits)
                .map(|buffers| buffers.output())
                .transpose()?;
            let merge_begin = Instant::now();
            let second_output = self
                .expert_cache
                .as_ref()
                .map(ExpertCache::second_output)
                .transpose()?
                .flatten();
            work.merge(
                config.width,
                top,
                scales,
                [gpu_output, second_output],
                destination,
            )?;
            let merge_end = Instant::now();
            probe(3, hit_wait);
            probe(4, wait_begin);
            if timing.enabled {
                timing.expert_phases.download_wait +=
                    expert_begin.duration_since(wait_begin).as_secs_f64();
                timing.expert_phases.merge_workers +=
                    merge_end.duration_since(merge_begin).as_secs_f64();
                timing.expert_phases.hit_wait += merge_begin.duration_since(hit_wait).as_secs_f64();
                timing.expert += merge_end.duration_since(expert_begin).as_secs_f64();
            }
            if let Some(recorded) = &mut recorded {
                for (dest, row) in recorded.iter_mut().zip(choices.chunks_exact(top)) {
                    dest.extend(row.iter().map(|&id| id as usize));
                }
            }

            let upload_begin = timing.event(device)?;
            let tail = Instant::now();
            device
                .stream
                .memcpy_htod(&buffers.output, &mut buffers.device_output)?;
            let upload_end = timing.event(device)?;
            let mlp_out = device.conv(
                &buffers.device_output,
                conv_mlp,
                history_mlp,
                None,
                chunk,
                kernel,
            )?;
            if let Some((_, rows)) = &mut self.pending {
                rows.push((visit.slot, 3, device.copy(&buffers.device_output)?));
            }
            cur = Arc::new(device.pointwise(&cur, &mlp_out, false)?);
            let dense_end = timing.event(device)?;
            if timing.enabled {
                timing.pending.push(VisitEvents {
                    dense_begin,
                    attention_begin,
                    attention_end,
                    transfer_begin,
                    transfer_end,
                    hit_begin,
                    hit_end,
                    upload_begin,
                    upload_end,
                    dense_end,
                });
            }
            if let Some(trace) = &mut trace {
                let rows = device.stream.clone_dtoh(&*cur)?;
                for (dest, row) in trace.iter_mut().zip(rows.chunks_exact(config.width)) {
                    dest.push(row.to_vec());
                }
            }
            timing.sample(device)?;
            probe(5, tail);
            LAST.with(|c| c.set(Some(Instant::now())));
        }
        LAST.with(|c| c.set(None));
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
            capture(model.schedule.visits().len(), &hidden, &mut features)?;
            let logits = device.project(
                &self.output,
                &hidden,
                chunk.batch,
                config.vocab as u32,
                config.softcap,
            )?;
            let transfer = timing.event(device)?;
            let rows = device.stream.clone_dtoh(&logits)?;
            let end = timing.event(device)?;
            timing.dense += Timing::seconds(&start, &transfer)?;
            timing.transfers += Timing::seconds(&transfer, &end)?;
            output
                .logits
                .extend(rows.chunks_exact(config.vocab).map(<[f32]>::to_vec));
            timing.sample(device)?;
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
        writeln!(
            output,
            "peak incremental VRAM (sampled): {:.1} MiB",
            self.timing
                .initial_free
                .saturating_sub(self.timing.lowest_free) as f64
                / (1024.0 * 1024.0)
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
        if let Some(cache) = &self.expert_cache {
            let stats = &cache.stats;
            writeln!(
                output,
                "expert cache: {:.2}% hits ({}/{}), {} uploads ({:.2} GiB)",
                100.0 * stats.hits as f64 / stats.routes.max(1) as f64,
                stats.hits,
                stats.routes,
                stats.uploads,
                stats.upload_bytes as f64 / (1u64 << 30) as f64
            )?;
            if cache.has_second() {
                writeln!(output, "second GPU hits: {}", stats.second_hits)?;
            }
            writeln!(
                output,
                "GPU expert hit window: {:.3} s, host wait: {:.3} s",
                phases.gpu_hits, phases.hit_wait
            )?;
        }
        writeln!(output, "transfers: {:.3} s", self.timing.transfers)?;
        Ok(())
    }

    pub fn report_phase(&mut self, phase: &str) -> Result<()> {
        for (i, p) in PROBE.iter().enumerate() {
            eprintln!(
                "probe {i}: {:.3} s",
                p.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9
            );
        }
        self.write_report(phase)?;
        if let Some(cache) = &mut self.expert_cache {
            cache.stats = Default::default();
        }
        self.timing = Timing {
            enabled: self.timing.enabled,
            initial_free: self.timing.initial_free,
            lowest_free: self.timing.lowest_free,
            ..Timing::default()
        };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::{bf16, f16};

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

    fn samples(seed: u32, count: usize) -> Vec<f32> {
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
        let batched = device
            .stream
            .clone_dtoh(&device.mat(&matrix, &all, batch as u32)?)?;
        near(&batched, &expected.concat());
        for (token, row) in input.chunks_exact(width).zip(batched.chunks_exact(rows)) {
            let single = device.stream.clone_htod(token)?;
            let decoded = device
                .stream
                .clone_dtoh(&device.mat(&matrix, &single, 1)?)?;
            assert_eq!(
                decoded.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                row.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "decode and prefill rows must match bit for bit"
            );
        }
        // Projecting fewer rows than are stored, as the LM head does for padded vocabulary.
        let first = device.stream.clone_htod(&input[..width])?;
        let partial = device.project(&matrix, &first, 1, rows as u32 - 5, 0.0)?;
        near(
            &device.stream.clone_dtoh(&partial)?,
            &expected[0][..rows - 5],
        );
        Ok(())
    }

    #[test]
    fn native_expert_kernels_match_cpu_and_decode_matches_prefill() -> Result<()> {
        // 1152 is the expert width that is not a multiple of 256, which leaves the NVFP4
        // kernel a partial final step.
        let width = 1152;
        let rows = 7;
        let batch = 6;
        let values = samples(31, rows * width);
        let bytes_of = |kind: Kind| -> Vec<u8> {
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
        let input = samples(37, batch * width);
        let Some(device) = device()? else {
            return Ok(());
        };
        for kind in [Kind::Nv4, Kind::Mx8] {
            let bytes = bytes_of(kind);
            let tensor = Tensor::new(kind, &[width, rows], 0)?;
            let expected = input
                .chunks_exact(width)
                .map(|token| tensor.matvec(&bytes, token))
                .collect::<Result<Vec<_>>>()?;
            let mut packed = vec![0; bytes.len()];
            let code = repack_expert(kind, &bytes, (width, rows), &mut packed, 1.0)?;
            let matrix = Matrix {
                data: device.stream.clone_htod(&packed)?,
                kind: code,
                width: width as u32,
                rows: rows as u32,
            };
            let all = device.stream.clone_htod(&input)?;
            let batched = device
                .stream
                .clone_dtoh(&device.mat(&matrix, &all, batch as u32)?)?;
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
                let decoded = device
                    .stream
                    .clone_dtoh(&device.mat(&matrix, &single, 1)?)?;
                assert_eq!(
                    decoded.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    row.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "{kind:?}: decode and prefill rows must match bit for bit"
                );
            }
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
                .clone_dtoh(&device.mat(&matrix, &single, 1)?)?,
            &expected[0],
        );
        let batch = device.stream.clone_htod(&input)?;
        let cap = 3.0;
        let actual = device.project(&matrix, &batch, 5, rows as u32, cap)?;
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
                &device.stream.clone_dtoh(&device.mat(&matrix, &gpu, 1)?)?,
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
        // Narrow heads take the split kernel; 128-wide heads with several tokens take
        // the tiled prefill kernel (two tiles of four tokens, the second partial).
        check_attention(&device, (12, 6, 2, 9, 13, 39, 37), 3, 42)?;
        check_attention(&device, (128, 6, 2, 9, 13, 43, 37), 7, 42)?;
        check_attention(&device, (128, 6, 2, 9, 13, 64, 64), 5, 3)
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
    ) -> Result<()> {
        let width_kv = width * kv_heads;
        let query = samples(40, width * heads * batch);
        let relative = samples(41, rel_width * heads * batch);
        let sinks = samples(42, heads * batch);
        let table = samples(43, rel_width * extent);
        let keys = samples(44, width_kv * (position + batch));
        let values = samples(45, width_kv * (position + batch));
        let stream = &device.stream;
        let mut keys_gpu = device.buffer::<f32>(width_kv * capacity)?;
        let mut values_gpu = device.buffer::<f32>(width_kv * capacity)?;
        let total = position + batch;
        let chunks = [
            (0, total.min(capacity)),
            (capacity, total.saturating_sub(capacity)),
        ];
        for (offset, batch) in chunks.into_iter().filter(|&(_, batch)| batch > 0) {
            let range = offset * width_kv..(offset + batch) * width_kv;
            let k = stream.clone_htod(&keys[range.clone()])?;
            let v = stream.clone_htod(&values[range])?;
            let width = width_kv as u32;
            let cap = capacity as u32;
            let pos = offset as u32;
            launch!(
                device,
                append_kv,
                grid(width.div_ceil(THREADS), batch as u32, 0),
                &k,
                &v,
                &mut keys_gpu,
                &mut values_gpu,
                &width,
                &cap,
                &pos
            );
        }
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
            cap,
            win,
            pos,
        ] = [
            width, heads, kv_heads, rel_width, extent, capacity, window, position,
        ]
        .map(|x| x as u32);
        // A split of 3 distances exercises several splits, a partial last split and
        // splits past a token's context.
        let out = device.attend(
            [
                &q,
                &relative_gpu,
                &sinks_gpu,
                &table_gpu,
                &keys_gpu,
                &values_gpu,
            ],
            [
                channel_count,
                head_count,
                kv_count,
                bias_width,
                bias_extent,
                cap,
                win,
            ],
            (pos, batch as u32, 3),
        )?;
        let mut expected = Vec::new();
        for token in 0..batch {
            for head in 0..heads {
                let row = token * heads + head;
                let q = &query[row * width..(row + 1) * width];
                let rel = &relative[row * rel_width..(row + 1) * rel_width];
                let kv_at = |distance| {
                    (position + token - distance) * width_kv + (head / (heads / kv_heads)) * width
                };
                let scores: Vec<_> = (0..window.min(position + token + 1))
                    .map(|distance| {
                        let kv = kv_at(distance);
                        let bias = if distance < extent {
                            dot(
                                rel,
                                &table[distance * rel_width..(distance + 1) * rel_width],
                            )
                        } else {
                            0.0
                        };
                        dot(q, &keys[kv..kv + width]) / (width as f32).sqrt() + bias - sinks[row]
                    })
                    .collect();
                let max = scores.iter().copied().fold(0.0, f32::max);
                let weights: Vec<_> = scores.iter().map(|x| (x - max).exp()).collect();
                let total = (-max).exp() + weights.iter().sum::<f32>();
                for channel in 0..width {
                    expected.push(
                        weights
                            .iter()
                            .enumerate()
                            .map(|(distance, weight)| {
                                weight / total * values[kv_at(distance) + channel]
                            })
                            .sum(),
                    );
                }
            }
        }
        near(&stream.clone_dtoh(&out)?, &expected);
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
