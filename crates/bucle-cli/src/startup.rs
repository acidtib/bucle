use std::{
    ffi::OsString,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use bucle_engine::{
    Model,
    cuda::{
        AttentionFormat, CudaState, DRAFTER_VRAM_MIB, INITIAL_KV_TOKENS, KvDevice, KvFormat,
        KvLocation, KvPlan, PrefillActivations, is_driver_too_old, plan_kv,
        vision::{VisionEncoder, planned_vram_bytes},
    },
    layout::ExpertLayout,
    vision::Projector,
};
use bucle_tokens::{ChatTemplate, Tokenizer};
use clap::Args;
use cudarc::driver::{CudaContext, sys::CUdevice_attribute};

use crate::{
    device_costs::{self, DeviceCostsArgs},
    hub::{self, Role},
    prefix_cache::{self, PrefixCache},
    session::{Session, Vision},
};

#[derive(Clone, Copy, Default)]
pub struct Reserve {
    pub draft: bool,
    pub vision_bytes: usize,
}

#[derive(Args)]
pub(crate) struct VisionArgs {
    #[arg(
        long,
        value_name = "PATH",
        conflicts_with = "no_vision",
        help = "Vision projector GGUF for image input; by default an mmproj GGUF next to the model"
    )]
    mmproj: Option<PathBuf>,
    #[arg(
        long,
        help = "Load no vision projector; images in requests become a text note"
    )]
    no_vision: bool,
}

impl VisionArgs {
    fn projector(&self, model: &Path) -> Result<Option<PathBuf>> {
        if self.no_vision {
            return Ok(None);
        }
        if let Some(path) = &self.mmproj {
            ensure!(path.is_file(), "missing projector GGUF: {}", path.display());
            return Ok(Some(path.clone()));
        }
        let Some(dir) = model.parent() else {
            return Ok(None);
        };
        let dir = if dir.as_os_str().is_empty() {
            Path::new(".")
        } else {
            dir
        };
        let Ok(entries) = std::fs::read_dir(dir) else {
            return Ok(None);
        };
        let names: Vec<String> = entries
            .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
            .filter(|name| dir.join(name).is_file())
            .collect();
        Ok(hub::pick_projector(&names).map(|name| dir.join(name)))
    }
}

/// K/V cache storage format selected by `--kv-format`.
#[derive(Clone, Copy, Debug, clap::ValueEnum)]
pub enum KvFormatArg {
    F32,
    F16,
    #[value(name = "q8_0")]
    Q8,
    #[value(name = "q4_0")]
    Q4,
    #[value(name = "q6_g")]
    Q6,
}

impl From<KvFormatArg> for KvFormat {
    fn from(format: KvFormatArg) -> Self {
        match format {
            KvFormatArg::F32 => Self::F32,
            KvFormatArg::F16 => Self::F16,
            KvFormatArg::Q8 => Self::Q8,
            KvFormatArg::Q4 => Self::Q4,
            KvFormatArg::Q6 => Self::Q6,
        }
    }
}

#[derive(Args)]
pub(crate) struct ModelArgs {
    /// A GGUF path, or a Hugging Face model (owner/repo, owner/repo:QUANT or
    /// owner/repo/file.gguf) downloaded into the cache first.
    model: OsString,
    /// Optional native expert sidecar.
    #[arg(long)]
    experts: Option<PathBuf>,
    /// Optional DSpark drafter for greedy generation: a GGUF path, or a Hugging Face
    /// repository (its dspark Q8_0 file), repository:QUANT or file.
    #[arg(long)]
    pub(crate) draft: Option<OsString>,
    /// Total context capacity in tokens, including generated tokens. By default, sized
    /// from available VRAM across the visible GPUs.
    #[arg(long)]
    context: Option<usize>,
    /// Expert weight cache budget at the context limit, in MiB on CUDA device 0.
    /// Zero keeps every expert on the CPU. By default, every visible GPU takes a
    /// budget from its free VRAM.
    #[arg(long)]
    expert_cache_mib: Option<usize>,
    #[arg(
        long,
        value_enum,
        default_value = "f16",
        help = "K/V cache storage format. F16 halves K/V VRAM, q8_0 stores 8-bit codes, \
                q4_0 and q6_g use rotated 4-bit and Gaussian 6-bit codes for full attention \
                with F16 for sliding windows, and F32 keeps full precision. All compute attention in FP32."
    )]
    kv_format: KvFormatArg,
    /// Attention weight storage. q8_0 keeps checkpoint precision; q5_0 is lossy and opt-in.
    #[arg(long, value_name = "q8_0|q5_0", default_value = "q8_0")]
    attn_format: AttentionFormat,
    /// Activation precision for tiled CUDA prefill. q8_0 (the default) is lossy and faster;
    /// f32 keeps full precision.
    #[arg(long, value_name = "f32|q8_0", default_value = "q8_0")]
    prefill_activations: PrefillActivations,
    /// Lossy, opt-in: in decode and verification, skip a routed expert that is resident on
    /// no GPU and that every token ranks below place N. Prefill and --routes runs use exact routing.
    #[arg(long, value_name = "N")]
    tail_skip: Option<usize>,
    #[arg(
        long,
        value_name = "N",
        help = "Loop passes for a variable-loop checkpoint (loop.varying); others reject it. \
                Defaults to the GGUF's loop.count."
    )]
    passes: Option<usize>,
    #[arg(
        long,
        value_name = "W",
        help = "Opt-in LoopCD-Hidden (arXiv 2610.02185): the coda reads the last pass's states \
                contrasted with the first pass's, x + W (x - x_first). 0.3 is the paper's value \
                for generation."
    )]
    loopcd: Option<f32>,
    #[command(flatten)]
    pub(crate) device_costs: DeviceCostsArgs,
}

/// Saved system and tools prefixes (#71).
#[derive(Args)]
pub(crate) struct PrefixCacheArgs {
    /// Keep no saved prefixes: every new conversation prefills its system prompt and tools.
    #[arg(long)]
    no_prefix_cache: bool,
    /// Directory for saved prefix states. By default `$XDG_CACHE_HOME/bucle/prefix`
    /// (`~/.cache/bucle/prefix`), or `%LOCALAPPDATA%\bucle\prefix` on Windows.
    #[arg(long, value_name = "DIR")]
    prefix_cache_dir: Option<PathBuf>,
    /// Disk space for saved prefixes, in MiB; the least recently used go first.
    #[arg(long, value_name = "MIB", default_value_t = 8192)]
    prefix_cache_mib: u64,
}

fn default_prefix_dir() -> Result<PathBuf> {
    prefix_cache::bucle_cache_dir()
        .context("set --prefix-cache-dir, XDG_CACHE_HOME or HOME for saved prefixes")
        .map(|root| root.join("prefix"))
}

pub(crate) fn with_session(
    args: &ModelArgs,
    prefix_args: &PrefixCacheArgs,
    vision: Option<&VisionArgs>,
    run: impl FnOnce(&mut Session<'_>, &[usize]) -> Result<()>,
) -> Result<()> {
    crate::gpus::report_startup()?;
    let model_path = crate::plan::resolve_model(&args.model, false)?;
    let draft = args
        .draft
        .as_deref()
        .map(|draft| hub::local_or_pull(draft, Role::Drafter))
        .transpose()?;
    let mut model = Model::load(&model_path)?;
    if let Some(passes) = args.passes {
        model.set_passes(passes)?;
    }
    if let Some(experts) = &args.experts {
        model.attach_experts(experts)?;
    }
    if let Some(draft) = &draft {
        ensure!(draft.is_file(), "missing DSpark GGUF: {}", draft.display());
    }
    let files: Vec<&std::path::Path> = std::iter::once(model_path.as_path())
        .chain(args.experts.as_deref())
        .chain(draft.as_deref())
        .collect();
    let projector = match vision {
        Some(vision) => vision.projector(&model_path)?,
        None => None,
    };
    let projector = projector
        .map(|path| -> Result<_> {
            let projector = Projector::load(&path)
                .with_context(|| format!("load vision projector {}", path.display()))?;
            projector.check_output_width(model.width())?;
            Ok((path, projector))
        })
        .transpose()?;
    let tokenizer = Tokenizer::load(&model_path)?;
    let template = ChatTemplate::new(tokenizer.chat_template())?;
    let format = args.kv_format.into();
    let layout = hub::read_file_header(&model_path, ExpertLayout::read)
        .context("read the model layout for VRAM planning")?;
    let plan = plan_memory(
        &model,
        layout.dense_bytes(),
        Reserve {
            draft: draft.is_some(),
            vision_bytes: if projector.is_some() {
                planned_vram_bytes()
            } else {
                0
            },
        },
        args.context,
        args.expert_cache_mib,
        format,
        args.attn_format,
    )?;
    let readings = args.device_costs.read_before_build();
    let context = plan.kv.limit;
    let placement = format!(
        "experts {:?} loan {:?}",
        plan.expert_base_bytes, plan.expert_loan_bytes
    );
    let budgets: Vec<_> = plan
        .expert_base_bytes
        .iter()
        .map(|bytes| bytes / MIB)
        .collect();
    let mut state = plan.build(
        &model,
        false,
        format,
        args.attn_format,
        args.prefill_activations,
    )?;
    state.set_tail_skip(args.tail_skip)?;
    state.set_loopcd(args.loopcd)?;
    if let Some(draft) = &draft {
        state
            .attach_drafter(draft)
            .context("load DSpark drafter; reduce the first GPU cache if VRAM is low")?;
        if let Some(drafter) = state.drafter_context() {
            eprintln!(
                "DSpark drafter: drafts up to position {drafter} of {context}{}",
                if drafter < context {
                    "; later tokens decode without drafts"
                } else {
                    ""
                }
            );
        }
    }
    let costs = device_costs::resolve_applied(
        &args.device_costs,
        &mut state,
        &model,
        &files,
        readings.as_deref(),
    );
    print_expert_pool(&state, &model, args.attn_format, args.prefill_activations)?;
    let mut session = Session::new(state, tokenizer, template, context, draft.is_some());
    match projector {
        Some((path, projector)) => {
            let encoder = VisionEncoder::new(&projector, 0)
                .context("load the vision encoder on GPU 0; --no-vision skips it")?;
            drop(projector);
            eprintln!(
                "Vision encoder: {} ({} MiB on GPU 0, up to {} MiB while encoding)",
                path.display(),
                encoder.vram_bytes() / MIB,
                planned_vram_bytes() / MIB
            );
            session.set_vision(Vision::new(encoder, model.width()));
        }
        None => eprintln!("Vision encoder: off; images in requests become a text note"),
    }
    if !prefix_args.no_prefix_cache && prefix_args.prefix_cache_mib == 0 {
        eprintln!("Prefix cache: off (--prefix-cache-mib 0)");
    }
    if !prefix_args.no_prefix_cache && prefix_args.prefix_cache_mib > 0 {
        let dir = match &prefix_args.prefix_cache_dir {
            Some(dir) => dir.clone(),
            None => default_prefix_dir()?,
        };
        // Everything else the stored rows depend on. Tail skip is decode-only and the
        // engine checks the context-dependent ring sizes itself.
        let settings = format!(
            "kv {format:?} attention {:?} prefill {:?} loopcd {:?} passes {} {placement} costs {}",
            args.attn_format,
            args.prefill_activations,
            args.loopcd,
            model.schedule().passes(),
            device_costs::costs_identity(&costs)
        );
        let cache = PrefixCache::new(dir.clone(), prefix_args.prefix_cache_mib, &files, &settings)
            .context("open the prefix cache; --no-prefix-cache turns it off")?;
        eprintln!(
            "Prefix cache: {} (up to {} MiB)",
            dir.display(),
            prefix_args.prefix_cache_mib
        );
        session.set_prefix_cache(cache);
    }
    run(&mut session, &budgets)
}

// Engine VRAM on the first GPU besides the full-attention K/V rows and the expert
// cache: dense weights, sliding-window rings, work buffers and the CUDA context. A
// 15,754-token request peaked at 2.1 GB of it on a GTX 1080 with 64-token prefill
// chunks; 256-token chunks add about 290 MiB and two chunks in flight (#31) about 130 MiB.
// This leaves about 370 MiB spare. Measured with F32 sliding-window rings.
// The DSpark drafter adds its own (`DRAFTER_VRAM_MIB`), and rings sized for large
// prefill chunks add `CudaState::large_chunk_ring_bytes`.
pub(crate) fn fixed_bytes(
    dense_bytes: u64,
    draft: bool,
    large_chunk_ring_bytes: usize,
    attention_bytes_saved: usize,
    vision_bytes: usize,
) -> Result<usize> {
    let dense = usize::try_from(dense_bytes).context("dense model too large for this platform")?;
    let work = ENGINE_WORK_MIB
        .checked_mul(MIB)
        .context("engine VRAM reserve overflow")?;
    let drafter = usize::from(draft)
        .checked_mul(DRAFTER_VRAM_MIB)
        .and_then(|mib| mib.checked_mul(MIB))
        .context("drafter VRAM reserve overflow")?;
    dense
        .checked_add(work)
        .and_then(|bytes| bytes.checked_add(drafter))
        .and_then(|bytes| bytes.checked_add(large_chunk_ring_bytes))
        .and_then(|bytes| bytes.checked_add(vision_bytes))
        .and_then(|bytes| bytes.checked_sub(attention_bytes_saved))
        .context("GPU 0 fixed VRAM reserve overflow")
}

pub(crate) const ENGINE_WORK_MIB: usize = 1166;

pub fn model_dense_bytes(path: &std::path::Path) -> Result<u64> {
    Ok(hub::read_file_header(path, ExpertLayout::read)
        .context("read the model layout for VRAM planning")?
        .dense_bytes())
}
// Keep room for desktop use on GPU 0 even if the current usage is low.
const DESKTOP_RESERVE_MIB: usize = 768;
// Peer GPUs keep this much VRAM for their desktop, CUDA context and work buffers.
const PEER_RESERVE_MIB: usize = 1024;
pub(crate) const MIB: usize = 1024 * 1024;
const BUDGET_STEP_MIB: usize = 64;

fn round_down_to_step(bytes: usize) -> usize {
    let step = BUDGET_STEP_MIB * MIB;
    bytes / step * step
}

pub(crate) fn available_bytes(
    ordinal: usize,
    free: usize,
    total: usize,
    fixed: usize,
    display: bool,
) -> usize {
    let desktop = if display {
        DESKTOP_RESERVE_MIB * MIB
    } else {
        0
    };
    if ordinal == 0 {
        total
            .saturating_sub(fixed.saturating_add(desktop))
            .min(round_down_to_step(free.saturating_sub(fixed)))
    } else {
        round_down_to_step(free.saturating_sub(PEER_RESERVE_MIB * MIB + desktop))
    }
}

pub(crate) fn minimum_primary_bytes(fixed: usize, display: bool, page: usize) -> Result<usize> {
    let desktop = if display {
        DESKTOP_RESERVE_MIB * MIB
    } else {
        0
    };
    fixed
        .checked_add(desktop)
        .and_then(|bytes| bytes.checked_add(page))
        .context("GPU 0 minimum VRAM overflow")
}

pub(crate) fn first_page_bytes(
    context: Option<usize>,
    model_context: usize,
    available: usize,
    bytes_per_token: usize,
) -> Result<usize> {
    let page_tokens = match context {
        Some(tokens) => tokens.clamp(1, INITIAL_KV_TOKENS),
        None => {
            let model_context = model_context.min(INITIAL_KV_TOKENS);
            plan_kv(
                &[KvDevice {
                    available_bytes: available,
                    bandwidth: 1,
                }],
                None,
                bytes_per_token,
                model_context,
                None,
            )?
            .limit
            .min(INITIAL_KV_TOKENS)
        }
    };
    page_tokens
        .checked_mul(bytes_per_token)
        .context("first K/V page too large")
}

pub(crate) fn check_primary_vram(
    name: &str,
    total_bytes: u64,
    fixed: usize,
    display: bool,
    first_page_bytes: usize,
) -> Result<()> {
    let minimum = minimum_primary_bytes(fixed, display, first_page_bytes)?;
    let total = usize::try_from(total_bytes).context("GPU 0 VRAM size too large")?;
    ensure!(
        total >= minimum,
        "GPU 0 {name} has {} MiB of VRAM, but this model needs at least {} MiB on the first \
         GPU; smaller cards can only help as expert or K/V peers, for example by listing a \
         larger card first in CUDA_VISIBLE_DEVICES",
        total / MIB,
        minimum / MIB
    );
    Ok(())
}

pub(crate) fn memory_bandwidth(device: &CudaContext) -> Option<u64> {
    use CUdevice_attribute::{
        CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE,
    };
    let clock = u64::try_from(
        device
            .attribute(CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE)
            .ok()?,
    )
    .ok()?;
    let width = u64::try_from(
        device
            .attribute(CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH)
            .ok()?,
    )
    .ok()?;
    // CUDA reports kHz and bits; DDR transfers twice per clock.
    let bandwidth = clock * width * 250;
    (bandwidth > 0).then_some(bandwidth)
}

fn kv_devices(
    probes: &[crate::gpus::GpuProbe],
    model: &Model,
    dense_bytes: u64,
    reserve: Reserve,
    attention: AttentionFormat,
    format: KvFormat,
    context: Option<usize>,
) -> Result<Vec<KvDevice>> {
    let fixed = fixed_bytes(
        dense_bytes,
        reserve.draft,
        CudaState::large_chunk_ring_bytes(model, format)?,
        attention.bytes_saved(model),
        reserve.vision_bytes,
    )?;
    let bytes_per_token = CudaState::context_bytes_per_token(model, format)?;
    let mut readings = Vec::with_capacity(probes.len());
    for probe in probes {
        let device = CudaContext::new(probe.ordinal)
            .with_context(|| format!("open CUDA device {} for memory planning", probe.ordinal))?;
        let (free, total) = device
            .mem_get_info()
            .with_context(|| format!("read VRAM on CUDA device {}", probe.ordinal))?;
        let available = available_bytes(probe.ordinal, free, total, fixed, probe.display);
        if probe.ordinal == 0 {
            let page =
                first_page_bytes(context, model.context_length(), available, bytes_per_token)?;
            check_primary_vram(&probe.name, probe.total_bytes, fixed, probe.display, page)?;
        }
        readings.push(KvDevice {
            available_bytes: available,
            bandwidth: probe.bandwidth.unwrap_or(0),
        });
    }
    if readings.iter().any(|device| device.bandwidth == 0) {
        for device in &mut readings {
            device.bandwidth = 100_000_000_000;
        }
    }
    Ok(readings)
}

pub struct MemoryPlan {
    kv: KvPlan,
    initial_pages: usize,
    expert_base_bytes: Vec<usize>,
    expert_loan_bytes: Vec<usize>,
}

impl MemoryPlan {
    pub fn build<'a>(
        self,
        model: &'a Model,
        benchmark: bool,
        format: KvFormat,
        attention: AttentionFormat,
        prefill_activations: PrefillActivations,
    ) -> Result<CudaState<'a>> {
        let context = self.kv.limit;
        CudaState::with_page_plan(
            model,
            self.kv,
            self.initial_pages,
            benchmark,
            (&self.expert_base_bytes, &self.expert_loan_bytes),
            format,
            (attention, prefill_activations),
        )
        .map_err(|error| allocate_context(error, context))
    }
}

fn allocate_context(error: anyhow::Error, context: usize) -> anyhow::Error {
    if is_driver_too_old(&error) {
        return error;
    }
    error.context(format!(
        "allocate CUDA state for {context} tokens; reduce the requested context or \
         --expert-cache-mib if VRAM is low"
    ))
}

fn plan_pool_memory(
    devices: &[KvDevice],
    host: Option<KvDevice>,
    bytes_per_token: usize,
    model_context: usize,
    context: Option<usize>,
    expert_cache_mib: Option<usize>,
) -> Result<MemoryPlan> {
    let mut available = devices.to_vec();
    let primary = available.first_mut().context("no CUDA devices available")?;
    // A nonzero override reserves permanent slots on GPU 0 before placing pages.
    // It cannot overlap the bytes allocated for the full context.
    let override_bytes = expert_cache_mib
        .unwrap_or(0)
        .checked_mul(MIB)
        .context("GPU 0 expert cache budget is too large")?;
    primary.available_bytes = primary
        .available_bytes
        .checked_sub(override_bytes)
        .context("--expert-cache-mib exceeds the available budget on GPU 0")?;
    let kv = plan_kv(&available, host, bytes_per_token, model_context, context)?;
    // Every command starts with one page and grows, so bench measures what chat
    // and serve run.
    let initial_pages = 1;
    // Only an explicit zero disables the cache on all devices. A computed zero
    // base still allows slots on peers and on any device with unallocated pages.
    let (expert_base_bytes, expert_loan_bytes) = if expert_cache_mib == Some(0) {
        (vec![0; devices.len()], vec![0; devices.len()])
    } else {
        let mut bases: Vec<_> = devices
            .iter()
            .zip(kv.bytes_from_page(0, devices.len(), bytes_per_token)?)
            .map(|(device, page_bytes)| device.available_bytes - page_bytes)
            .collect();
        if expert_cache_mib.is_some() {
            *bases.first_mut().context("GPU 0 expert budget")? = override_bytes;
        }
        let loans = kv.bytes_from_page(initial_pages, devices.len(), bytes_per_token)?;
        (bases, loans)
    };
    Ok(MemoryPlan {
        kv,
        initial_pages,
        expert_base_bytes,
        expert_loan_bytes,
    })
}

fn page_counts(pages: &[KvLocation], devices: usize) -> Result<String> {
    let mut counts = vec![0; devices];
    let mut host = 0;
    for &location in pages {
        match location {
            KvLocation::Gpu(ordinal) => {
                *counts.get_mut(ordinal).context("invalid K/V page device")? += 1;
            }
            KvLocation::Host => host += 1,
        }
    }
    Ok(counts
        .iter()
        .enumerate()
        .map(|(ordinal, pages)| format!("GPU {ordinal} {pages}"))
        .chain(std::iter::once(format!("host {host}")))
        .collect::<Vec<_>>()
        .join(", "))
}

/// Plan memory across the visible GPUs. K/V starts with one page and lends the
/// rest of every device's planned pages to its expert cache until they are needed.
pub fn plan_memory(
    model: &Model,
    dense_bytes: u64,
    reserve: Reserve,
    context: Option<usize>,
    expert_cache_mib: Option<usize>,
    format: KvFormat,
    attention: AttentionFormat,
) -> Result<MemoryPlan> {
    CudaState::check_expert_formats(model)?;
    let bytes_per_token = CudaState::context_bytes_per_token(model, format)?;
    let probes = crate::gpus::probe_all()?;
    crate::gpus::ensure_devices(probes.len())?;
    crate::gpus::announce_kernels(probes);
    let devices = kv_devices(
        probes,
        model,
        dense_bytes,
        reserve,
        attention,
        format,
        context,
    )?;
    let plan = plan_pool_memory(
        &devices,
        Some(CudaState::host_kv_device(model)?),
        bytes_per_token,
        model.context_length().min(i32::MAX as usize),
        context,
        expert_cache_mib,
    )?;
    let page_counts = page_counts(&plan.kv.page_devices, devices.len())?;
    eprintln!(
        "Context limit {} tokens{}, K/V pages: {page_counts}; initial K/V {initial} tokens",
        plan.kv.limit,
        if context.is_none() { " (auto)" } else { "" },
        initial = plan.kv.limit.min(INITIAL_KV_TOKENS)
    );
    Ok(plan)
}

/// Prints the expert pool once, at startup: every device that holds slots and the CPU,
/// which keeps every expert memory-mapped.
pub fn print_expert_pool(
    state: &CudaState<'_>,
    model: &Model,
    attention: AttentionFormat,
    prefill_activations: PrefillActivations,
) -> Result<()> {
    let saved_mib = attention.bytes_saved(model) as f64 / (1024.0 * 1024.0);
    eprintln!("Attention weights: {attention}, {saved_mib:.1} MiB VRAM saved on GPU 0");
    if prefill_activations != PrefillActivations::F32 {
        eprintln!("Prefill activations: {prefill_activations} (lossy tiled projections)");
    }
    let pool = state.expert_pool();
    if pool.is_empty() {
        let name = CudaContext::new(0)?.name()?;
        eprintln!("Expert pool: GPU 0 {name}, 0 expert slots, 0 MiB");
    }
    for device in pool {
        let name = CudaContext::new(device.ordinal)?.name()?;
        let staging = if device.staging_slots == 0 {
            String::new()
        } else {
            format!(", {} staging slots", device.staging_slots)
        };
        eprintln!(
            "Expert pool: GPU {} {name}, {} expert slots, {} MiB{staging}",
            device.ordinal, device.slots, device.cache_mib
        );
    }
    eprintln!(
        "Expert pool: CPU holds every expert through the memory-mapped model and computes the rest"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use bucle_engine::cuda::KV_PAGE;

    const TOKEN_BYTES: usize = 8 * 2 * 8 * 128 * size_of::<u16>();
    const MODEL_CONTEXT: usize = 262_144;
    const Q8_DENSE_MIB: usize = 1734;
    const Q8_RING_MIB: usize = 280;
    const FIRST_PAGE: usize = INITIAL_KV_TOKENS * TOKEN_BYTES;

    fn q8_fixed() -> usize {
        fixed_bytes((Q8_DENSE_MIB * MIB) as u64, false, 0, 0, 0).expect("Q8 fixed size")
    }

    fn q8_fixed_with_ring() -> usize {
        fixed_bytes((Q8_DENSE_MIB * MIB) as u64, false, Q8_RING_MIB * MIB, 0, 0)
            .expect("Q8 fixed size")
    }

    fn devices<const N: usize>(available: [usize; N]) -> [KvDevice; N] {
        available.map(|available_bytes| KvDevice {
            available_bytes,
            bandwidth: 1,
        })
    }

    #[test]
    fn driver_errors_do_not_get_the_vram_allocation_hint() {
        let error = anyhow::Error::new(bucle_engine::cuda::DriverTooOld);
        let message = format!("{:#}", allocate_context(error, 4096));
        assert!(message.contains("driver is too old for this GPU"));
        assert!(message.contains(" or newer"));
        assert!(!message.contains("reduce the requested context"));
    }

    #[test]
    fn other_allocation_errors_keep_the_vram_hint() {
        let error = anyhow::anyhow!("allocation failed");
        let message = format!("{:#}", allocate_context(error, 4096));
        assert!(message.contains("allocate CUDA state for 4096 tokens"));
        assert!(message.contains("reduce the requested context or --expert-cache-mib"));
    }

    #[test]
    fn primary_available_is_bounded_by_desktop_reserve_and_free_vram() {
        let total = 8192 * MIB;
        let fixed = q8_fixed();
        assert_eq!(available_bytes(0, total, total, fixed, true), 4524 * MIB);
        assert_eq!(
            available_bytes(0, 6600 * MIB, total, fixed, true),
            3648 * MIB
        );
        assert_eq!(
            available_bytes(1, 6400 * MIB, total, fixed, false),
            5376 * MIB
        );
    }

    #[test]
    fn free_vram_inside_one_step_gives_the_same_budget() {
        let total = 8192 * MIB;
        let fixed = q8_fixed();
        let primary = available_bytes(0, 6600 * MIB, total, fixed, true);
        assert_eq!(primary, 3648 * MIB);
        assert_eq!(primary, available_bytes(0, 6603 * MIB, total, fixed, true));
        let peer = available_bytes(1, 6600 * MIB, total, fixed, false);
        assert_eq!(peer, 5568 * MIB);
        assert_eq!(peer, available_bytes(1, 6603 * MIB, total, fixed, false));
    }

    #[test]
    fn free_term_binds_in_steps_and_never_exceeds_the_unrounded_value() {
        let total = 8192 * MIB;
        let fixed = q8_fixed();
        let step = BUDGET_STEP_MIB * MIB;
        for mib in (0..7424).step_by(3) {
            let free = mib * MIB;
            let primary = available_bytes(0, free, total, fixed, true);
            assert_eq!(primary % step, 0);
            assert!(primary <= free.saturating_sub(fixed));
            let peer = available_bytes(1, free, total, fixed, false);
            assert_eq!(peer % step, 0);
            assert!(peer <= free.saturating_sub(PEER_RESERVE_MIB * MIB));
        }
    }

    #[test]
    fn fixed_bytes_covers_dense_weights_engine_work_ring_and_drafter() -> Result<()> {
        let dense = (Q8_DENSE_MIB * MIB) as u64;
        let ring = Q8_RING_MIB * MIB;
        let fixed = fixed_bytes(dense, false, ring, 0, 0)?;
        assert_eq!(fixed, (Q8_DENSE_MIB + ENGINE_WORK_MIB) * MIB + ring);
        assert_eq!(
            fixed_bytes(dense, true, ring, 0, 0)?,
            fixed + DRAFTER_VRAM_MIB * MIB
        );
        assert_eq!(
            fixed_bytes(dense, false, ring, 100 * MIB, 0)?,
            fixed - 100 * MIB
        );
        assert_eq!(
            fixed_bytes(dense, false, ring, 0, 300 * MIB)?,
            fixed + 300 * MIB
        );
        Ok(())
    }

    #[test]
    fn eight_gib_with_a_display_keeps_todays_budget() -> Result<()> {
        let total = 8192 * MIB;
        let fixed = q8_fixed();
        assert_eq!(
            available_bytes(0, total, total, fixed, true),
            total - 2900 * MIB - DESKTOP_RESERVE_MIB * MIB
        );
        let ring = Q8_RING_MIB * MIB;
        let real = q8_fixed_with_ring();
        let budget = available_bytes(0, total, total, real, true);
        let today = total - 2900 * MIB - ring - DESKTOP_RESERVE_MIB * MIB;
        assert!(
            (budget as f64 - today as f64).abs() / today as f64 <= 0.01,
            "budget {budget} against {today}"
        );
        Ok(())
    }

    #[test]
    fn primary_minimum_adds_the_first_kv_page_and_desktop() -> Result<()> {
        let fixed = q8_fixed();
        let page = INITIAL_KV_TOKENS * TOKEN_BYTES;
        assert_eq!(page, 256 * MIB);
        assert_eq!(minimum_primary_bytes(fixed, false, page)?, fixed + page);
        assert_eq!(
            minimum_primary_bytes(fixed, true, page)?,
            fixed + page + DESKTOP_RESERVE_MIB * MIB
        );
        Ok(())
    }

    #[test]
    fn cards_from_two_to_twenty_four_gib_plan_as_primary_and_peer() -> Result<()> {
        let fixed = q8_fixed_with_ring();
        for card_gib in [2, 3, 4, 6, 8, 16, 24] {
            let total = card_gib * 1024 * MIB;
            for display in [false, true] {
                let desktop = if display {
                    DESKTOP_RESERVE_MIB * MIB
                } else {
                    0
                };
                let primary = available_bytes(0, total, total, fixed, display);
                let peer = available_bytes(1, total, total, fixed, display);
                let first_page = first_page_bytes(None, MODEL_CONTEXT, primary, TOKEN_BYTES);
                if card_gib < 4 {
                    let error = first_page.expect_err("a card below one K/V page must be refused");
                    let message = format!("{error:#}");
                    assert!(message.contains("GPU 0"));
                } else {
                    let first_page = first_page?;
                    check_primary_vram("test card", total as u64, fixed, display, first_page)?;
                    assert_eq!(
                        minimum_primary_bytes(fixed, display, first_page)?,
                        fixed + desktop + first_page
                    );
                    assert_eq!(
                        primary,
                        total
                            .saturating_sub(fixed.saturating_add(desktop))
                            .min(round_down_to_step(total.saturating_sub(fixed)))
                    );
                    if card_gib == 4 && display {
                        assert_eq!(first_page, FIRST_PAGE / 2);
                    }
                }
                assert_eq!(
                    peer,
                    round_down_to_step(total.saturating_sub(PEER_RESERVE_MIB * MIB + desktop))
                );
                if card_gib == 2 {
                    assert_eq!(peer, if display { 256 * MIB } else { 1024 * MIB });
                }
            }
        }
        Ok(())
    }

    #[test]
    fn small_cards_get_a_first_page_they_can_hold() -> Result<()> {
        let fixed = q8_fixed_with_ring();
        for card_gib in [2, 3] {
            let total = card_gib * 1024 * MIB;
            for display in [false, true] {
                let available = available_bytes(0, total, total, fixed, display);
                let error = first_page_bytes(None, MODEL_CONTEXT, available, TOKEN_BYTES)
                    .expect_err("a card below one K/V page must be refused");
                assert!(format!("{error:#}").contains("GPU 0"));
            }
        }
        let total = 4096 * MIB;
        let available = available_bytes(0, total, total, fixed, true);
        let first_page = first_page_bytes(None, MODEL_CONTEXT, available, TOKEN_BYTES)?;
        assert_eq!(first_page, 4096 * TOKEN_BYTES);
        assert_eq!(first_page, FIRST_PAGE / 2);
        check_primary_vram("test card", total as u64, fixed, true, first_page)?;
        assert_eq!(
            minimum_primary_bytes(fixed, true, first_page)?,
            fixed + DESKTOP_RESERVE_MIB * MIB + first_page
        );
        let error = check_primary_vram("test card", total as u64, fixed, true, FIRST_PAGE)
            .expect_err("the full first page does not fit a 4 GiB card with a display");
        let message = format!("{error:#}");
        assert!(message.contains("GPU 0"));
        assert!(message.contains(&format!("{} MiB", total / MIB)));
        assert!(message.contains("CUDA_VISIBLE_DEVICES"));
        Ok(())
    }

    #[test]
    fn a_short_context_lowers_the_primary_minimum() -> Result<()> {
        let fixed = q8_fixed_with_ring();
        let short = 24 * TOKEN_BYTES;
        let total = 4096 * MIB;
        assert!(check_primary_vram("test card", total as u64, fixed, true, FIRST_PAGE).is_err());
        check_primary_vram("test card", total as u64, fixed, true, short)?;
        assert_eq!(
            minimum_primary_bytes(fixed, true, FIRST_PAGE)?
                - minimum_primary_bytes(fixed, true, short)?,
            FIRST_PAGE - short
        );
        Ok(())
    }

    #[test]
    fn peer_below_its_reserve_contributes_zero_bytes() {
        let fixed = q8_fixed();
        for display in [false, true] {
            let total = 512 * MIB;
            assert_eq!(available_bytes(1, total, total, fixed, display), 0);
        }
    }

    #[test]
    fn rotated_formats_plan_full_context_with_expert_budget_on_one_card() -> Result<()> {
        let total = 8192 * MIB;
        let available = available_bytes(0, total, total, q8_fixed(), true);
        for (format, expert_mib) in [(KvFormat::Q4, 2220), (KvFormat::Q6, 1324)] {
            let bytes_per_token = 8 * 2 * format.row_bytes(8 * 128);
            let plan = plan_pool_memory(
                &devices([available]),
                None,
                bytes_per_token,
                MODEL_CONTEXT,
                None,
                None,
            )?;
            assert_eq!(plan.kv.limit, MODEL_CONTEXT);
            assert_eq!(plan.kv.page_devices, [KvLocation::Gpu(0); 32]);
            assert_eq!(plan.expert_base_bytes, [expert_mib * MIB]);
        }
        Ok(())
    }

    #[test]
    fn zero_primary_base_keeps_peer_budgets_and_loans() -> Result<()> {
        let page = KV_PAGE * TOKEN_BYTES;
        let devices = devices([page, page * 4, 0]);
        let plan = plan_pool_memory(
            &devices,
            None,
            TOKEN_BYTES,
            MODEL_CONTEXT,
            Some(2 * KV_PAGE),
            None,
        )?;
        assert_eq!(plan.kv.page_devices, [0, 1].map(KvLocation::Gpu));
        assert_eq!(plan.expert_base_bytes, [0, page * 3, 0]);
        assert_eq!(plan.expert_loan_bytes, [0, page, 0]);
        assert_eq!(
            page_counts(&plan.kv.page_devices, devices.len())?,
            "GPU 0 1, GPU 1 1, GPU 2 0, host 0"
        );
        Ok(())
    }

    #[test]
    fn explicit_zero_disables_peer_budgets_but_not_kv_pages() -> Result<()> {
        let page = KV_PAGE * TOKEN_BYTES;
        let devices = devices([page * 2, page * 2]);
        let plan = plan_pool_memory(&devices, None, TOKEN_BYTES, MODEL_CONTEXT, None, Some(0))?;
        assert_eq!(plan.kv.page_devices, [0, 1, 0, 1].map(KvLocation::Gpu));
        assert_eq!(plan.expert_base_bytes, [0, 0]);
        assert_eq!(plan.expert_loan_bytes, [0, 0]);
        Ok(())
    }

    #[test]
    fn explicit_gpu_zero_budget_does_not_overlap_planned_kv() -> Result<()> {
        let page = KV_PAGE * TOKEN_BYTES;
        let devices = devices([page * 2, page * 3]);
        let plan = plan_pool_memory(
            &devices,
            None,
            TOKEN_BYTES,
            MODEL_CONTEXT,
            None,
            Some(page / MIB),
        )?;
        assert_eq!(plan.kv.page_devices, [0, 1, 1, 1].map(KvLocation::Gpu));
        assert_eq!(plan.expert_base_bytes, [page, 0]);
        assert_eq!(plan.expert_loan_bytes, [0, page * 3]);
        Ok(())
    }

    #[test]
    fn startup_budget_reserves_the_context_limit_before_the_loan() -> Result<()> {
        let page = KV_PAGE * TOKEN_BYTES;
        let devices = devices([page * 6, page * 6]);
        let partial_page = 5 * INITIAL_KV_TOKENS + 1;
        let plan = plan_pool_memory(
            &devices,
            None,
            TOKEN_BYTES,
            MODEL_CONTEXT,
            Some(partial_page),
            None,
        )?;
        assert_eq!(plan.expert_base_bytes, [3 * page, 4 * page - TOKEN_BYTES]);
        assert_eq!(plan.expert_loan_bytes, [2 * page, 2 * page + TOKEN_BYTES]);
        let small = plan_pool_memory(
            &devices,
            None,
            TOKEN_BYTES,
            MODEL_CONTEXT,
            Some(INITIAL_KV_TOKENS),
            None,
        )?;
        assert_eq!(small.expert_base_bytes, [5 * page, 6 * page]);
        assert_eq!(small.expert_loan_bytes, [0, 0]);
        Ok(())
    }
}
