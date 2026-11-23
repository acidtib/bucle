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
    /// Total context capacity in tokens, including generated tokens.
    #[arg(long, default_value_t = 2048)]
    pub(crate) context: usize,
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
    let budget = cache_budgets(args)?;
    let mut state = CudaState::with_expert_cache(&model, args.context, false, budget)
        .with_context(|| {
            format!(
                "allocate CUDA state for {} tokens with expert caches of {} and {} MiB; \
             reduce --context or the expert cache budgets if VRAM is low",
                args.context, budget.0, budget.1
            )
        })?;
    if let Some(draft) = &args.draft {
        state
            .attach_drafter(draft)
            .context("load DSpark drafter; reduce the first GPU cache if VRAM is low")?;
    }
    run(
        &mut Session::new(
            state,
            tokenizer,
            template,
            args.context,
            args.draft.is_some(),
        ),
        budget,
    )
}

fn cache_budgets(args: &ModelArgs) -> Result<(usize, usize)> {
    if let (Some(first), Some(second)) = (args.expert_cache_mib, args.second_gpu_cache_mib) {
        return Ok((first, second));
    }
    if args.expert_cache_mib == Some(0) && args.second_gpu_cache_mib.is_none() {
        return Ok((0, 0));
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
    let first = if let Some(budget) = args.expert_cache_mib {
        budget
    } else {
        // Leave space for Inkling's dense weights, sliding windows, full-attention
        // cache (~64 KiB/token), work buffers and the optional drafter.
        let reserve = 3400 + args.context.div_ceil(16) + usize::from(args.draft.is_some()) * 600;
        let available = free(0)?;
        ensure!(
            available >= reserve,
            "too little free VRAM on CUDA device 0: {available} MiB; \
            estimated requirement is {reserve} MiB, try reducing --context"
        );
        (available - reserve) / 128 * 128
    };
    let second = if let Some(budget) = args.second_gpu_cache_mib {
        budget
    } else if first == 0 || devices < 2 {
        0
    } else {
        free(1)?.saturating_sub(1024) / 128 * 128
    };
    Ok((first, second))
}
