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
    /// from free VRAM on the used GPUs after keeping a minimum expert cache.
    #[arg(long)]
    context: Option<usize>,
    /// Expert weight cache budget in MiB on the first GPU (CUDA device 0). Zero keeps
    /// every expert on the CPU. By default, every visible GPU takes a budget from its
    /// free VRAM.
    #[arg(long)]
    expert_cache_mib: Option<usize>,
}

pub(crate) fn with_session(
    args: &ModelArgs,
    run: impl FnOnce(&mut Session<'_>, &[usize]) -> Result<()>,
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
    let (context, budgets) = plan_memory(
        &model,
        args.draft.is_some(),
        args.context,
        args.expert_cache_mib,
    )?;
    eprintln!(
        "Context {context} tokens{}",
        if args.context.is_none() {
            " (auto)"
        } else {
            ""
        }
    );
    let mut state = CudaState::with_expert_cache(&model, context, false, &budgets)
        .with_context(|| {
            format!(
                "allocate CUDA state for {context} tokens with expert cache budgets {budgets:?} MiB; \
                 reduce --context or --expert-cache-mib if VRAM is low"
            )
        })?;
    if let Some(draft) = &args.draft {
        state
            .attach_drafter(draft)
            .context("load DSpark drafter; reduce the first GPU cache if VRAM is low")?;
    }
    print_expert_pool(&state)?;
    run(
        &mut Session::new(state, tokenizer, template, context, args.draft.is_some()),
        &budgets,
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
// Automatic context keeps at least this much expert cache on GPU 0. On two GTX
// 1080s, 2k-token decode ran 21.0 tokens/s with 4,096 MiB, 20.2 with 3,200 and 19.2
// with 2,176 (docs/milestone-5-report.md), so 3 GiB trades about 4% for a longer context.
const MIN_AUTO_CACHE_MIB: usize = 3072;
const MIN_AUTO_CONTEXT: usize = 2048;
// Peer GPUs keep this much VRAM for their desktop, CUDA context and work buffers.
const PEER_RESERVE_MIB: usize = 1024;

/// Free VRAM on a CUDA device, in MiB.
fn free_mib(ordinal: usize) -> Result<usize> {
    Ok(CudaContext::new(ordinal)?.mem_get_info()?.0 / (1024 * 1024))
}

/// Picks the context capacity and one expert cache budget per visible CUDA device.
/// `context` fixes the capacity when given (the input subcommands know their run);
/// otherwise it is sized from free VRAM on device 0. Explicit flags win; automatic
/// values come from free VRAM.
pub fn plan_memory(
    model: &Model,
    draft: bool,
    context: Option<usize>,
    expert_cache_mib: Option<usize>,
) -> Result<(usize, Vec<usize>)> {
    // SAFETY: This only probes for a loadable CUDA driver.
    ensure!(
        unsafe { cudarc::driver::sys::is_culib_present() },
        "could not find the CUDA driver library"
    );
    let devices = usize::try_from(CudaContext::device_count().context("enumerate CUDA devices")?)
        .context("invalid CUDA device count")?;
    ensure!(devices > 0, "no CUDA devices available");
    let free: Vec<usize> = (0..devices).map(free_mib).collect::<Result<_>>()?;
    let available = free.first().copied().context("CUDA device 0")?;
    let fixed = FIXED_MIB + usize::from(draft) * DRAFTER_MIB;
    let per_token = CudaState::context_bytes_per_token(model)?;
    let context_mib = |tokens: usize| (tokens * per_token).div_ceil(1024 * 1024);
    let context = match context {
        Some(context) => context,
        None => {
            let keep = expert_cache_mib.unwrap_or(MIN_AUTO_CACHE_MIB);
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
    let budgets = plan_budgets(&free, expert_cache_mib, fixed, context_mib(context))?;
    Ok((context, budgets))
}

/// Chooses the expert budget on every visible device. Device 0 keeps `fixed_mib` plus
/// its context rows free and takes the rest, rounded down to 128 MiB, unless
/// `expert_cache_mib` overrides it. When device 0 holds a cache, every peer takes its
/// free VRAM minus a fixed reserve, rounded down the same way; a zero budget leaves
/// that device out of the pool.
fn plan_budgets(
    free: &[usize],
    expert_cache_mib: Option<usize>,
    fixed_mib: usize,
    context_mib: usize,
) -> Result<Vec<usize>> {
    let available = free.first().copied().context("no CUDA devices available")?;
    let first = match expert_cache_mib {
        Some(budget) => budget,
        None => {
            let reserve = fixed_mib.saturating_add(context_mib);
            ensure!(
                available >= reserve,
                "too little free VRAM on CUDA device 0: {available} MiB; \
                estimated requirement is {reserve} MiB, try reducing --context"
            );
            (available - reserve) / 128 * 128
        }
    };
    let mut budgets = vec![0; free.len()];
    if let Some(budget) = budgets.first_mut() {
        *budget = first;
    }
    if first != 0 {
        for (ordinal, &device_free) in free.iter().enumerate().skip(1) {
            let budget = device_free.saturating_sub(PEER_RESERVE_MIB) / 128 * 128;
            if let Some(slot) = budgets.get_mut(ordinal) {
                *slot = budget;
            }
        }
    }
    Ok(budgets)
}

/// Prints the expert pool once, at startup: every device that holds slots and the CPU,
/// which keeps every expert memory-mapped.
pub fn print_expert_pool(state: &CudaState<'_>) -> Result<()> {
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

    #[test]
    fn expert_budgets_cover_three_devices() -> Result<()> {
        // Device 0 keeps 2,900 MiB of engine VRAM and 1,000 MiB of context rows; its
        // 6,100 MiB of spare rounds down to 6,016. Peers keep 1,024 MiB each.
        let budgets = plan_budgets(&[10000, 8192, 4000], None, 2900, 1000)?;
        assert_eq!(budgets, [6016, 7168, 2944]);
        Ok(())
    }

    #[test]
    fn a_zero_first_budget_leaves_every_expert_on_the_cpu() -> Result<()> {
        let budgets = plan_budgets(&[10000, 8192, 4000], Some(0), 2900, 1000)?;
        assert_eq!(budgets, [0, 0, 0]);
        Ok(())
    }

    #[test]
    fn an_explicit_first_budget_still_sizes_every_peer() -> Result<()> {
        let budgets = plan_budgets(&[10000, 8192, 1000], Some(2048), 2900, 1000)?;
        // Device 2 has no VRAM left after its reserve, so it stays out of the pool.
        assert_eq!(budgets, [2048, 7168, 0]);
        Ok(())
    }
}
