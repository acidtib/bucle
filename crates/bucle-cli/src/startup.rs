use std::path::PathBuf;

use anyhow::{Context, Result, ensure};
use bucle_engine::{Model, cuda::CudaState};
use bucle_tokens::{ChatTemplate, Tokenizer};
use clap::Args;
use cudarc::driver::CudaContext;

use crate::session::Session;

#[derive(Args)]
pub(crate) struct ModelArgs {
    model: PathBuf,
    /// Optional native expert sidecar.
    #[arg(long)]
    experts: Option<PathBuf>,
    /// Optional DSpark drafter for greedy generation.
    #[arg(long)]
    pub(crate) draft: Option<PathBuf>,
    /// Total context capacity in tokens, including generated tokens. By default, sized
    /// from free VRAM on the first GPU after keeping a minimum expert cache.
    #[arg(long)]
    context: Option<usize>,
    /// Expert weight cache budget in MiB. Zero disables it.
    #[arg(long)]
    expert_cache_mib: Option<usize>,
    /// Second GPU expert weight cache budget in MiB. Zero leaves it unused.
    #[arg(long)]
    second_gpu_cache_mib: Option<usize>,
}

pub(crate) fn with_session(
    args: &ModelArgs,
    run: impl FnOnce(&mut Session<'_>, (usize, usize)) -> Result<()>,
) -> Result<()> {
    let mut model = Model::load(&args.model)?;
    if let Some(experts) = &args.experts {
        model.attach_experts(experts)?;
    }
    if let Some(draft) = &args.draft {
        ensure!(draft.is_file(), "missing DSpark GGUF: {}", draft.display());
    }
    let tokenizer = Tokenizer::load(&args.model)?;
    let template = ChatTemplate::new(tokenizer.chat_template())?;
    let (context, budget) = plan_memory(args, &model)?;
    eprintln!(
        "Context {context} tokens{}; expert caches {} and {} MiB",
        if args.context.is_none() {
            " (auto)"
        } else {
            ""
        },
        budget.0,
        budget.1
    );
    let mut state =
        CudaState::with_expert_cache(&model, context, false, budget).with_context(|| {
            format!(
                "allocate CUDA state for {context} tokens with expert caches of {} and {} MiB; \
             reduce --context or the expert cache budgets if VRAM is low",
                budget.0, budget.1
            )
        })?;
    if let Some(draft) = &args.draft {
        state
            .attach_drafter(draft)
            .context("load DSpark drafter; reduce the first GPU cache if VRAM is low")?;
    }
    run(
        &mut Session::new(state, tokenizer, template, context, args.draft.is_some()),
        budget,
    )
}

// Engine VRAM on the first GPU besides the full-attention K/V rows and the expert
// cache: dense weights, sliding-window rings, work buffers and the CUDA context. A
// 15,754-token request peaked at 2.1 GB of it on a GTX 1080 with 64-token prefill
// chunks; 256-token chunks add about 290 MiB and two chunks in flight (#31) about 130 MiB.
// This leaves about 370 MiB spare.
// The DSpark drafter adds its own.
const FIXED_MIB: usize = 2900;
const DRAFTER_MIB: usize = 600;
// Automatic context keeps at least this much first-GPU expert cache. On two GTX 1080s,
// 2k-token decode ran 21.0 tokens/s with 4,096 MiB, 20.2 with 3,200 and 19.2 with 2,176
// (docs/milestone-5-report.md), so 3 GiB trades about 4% for a longer context.
const MIN_AUTO_CACHE_MIB: usize = 3072;
const MIN_AUTO_CONTEXT: usize = 2048;

/// Picks the context capacity and the expert cache budgets on both GPUs. Explicit
/// flags win; automatic values come from free VRAM.
fn plan_memory(args: &ModelArgs, model: &Model) -> Result<(usize, (usize, usize))> {
    if let (Some(context), Some(first), Some(second)) = (
        args.context,
        args.expert_cache_mib,
        args.second_gpu_cache_mib,
    ) {
        return Ok((context, (first, second)));
    }
    // SAFETY: This only probes for a loadable CUDA driver.
    ensure!(
        unsafe { cudarc::driver::sys::is_culib_present() },
        "could not find the CUDA driver library"
    );
    let devices = CudaContext::device_count().context("enumerate CUDA devices")?;
    ensure!(devices > 0, "no CUDA devices available");
    let free = |ordinal| -> Result<usize> {
        Ok(CudaContext::new(ordinal)?.mem_get_info()?.0 / (1024 * 1024))
    };
    let available = free(0)?;
    let fixed = FIXED_MIB + usize::from(args.draft.is_some()) * DRAFTER_MIB;
    let per_token = CudaState::context_bytes_per_token(model)?;
    let context_mib = |tokens: usize| (tokens * per_token).div_ceil(1024 * 1024);
    let context = match args.context {
        Some(context) => context,
        None => {
            let keep = args.expert_cache_mib.unwrap_or(MIN_AUTO_CACHE_MIB);
            let spare = available.saturating_sub(fixed + keep);
            let tokens = (spare * 1024 * 1024 / per_token.max(1)) / 1024 * 1024;
            let context = tokens.min(model.context_length());
            ensure!(
                context >= MIN_AUTO_CONTEXT,
                "too little free VRAM on CUDA device 0 ({available} MiB) for a \
                 {MIN_AUTO_CONTEXT}-token context; set --context and --expert-cache-mib"
            );
            context
        }
    };
    let first = match args.expert_cache_mib {
        Some(budget) => budget,
        None => {
            let reserve = fixed + context_mib(context);
            ensure!(
                available >= reserve,
                "too little free VRAM on CUDA device 0: {available} MiB; \
                estimated requirement is {reserve} MiB, try reducing --context"
            );
            (available - reserve) / 128 * 128
        }
    };
    let second = match args.second_gpu_cache_mib {
        Some(budget) => budget,
        None if first == 0 || devices < 2 => 0,
        None => free(1)?.saturating_sub(1024) / 128 * 128,
    };
    Ok((context, (first, second)))
}
