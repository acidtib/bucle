use std::path::PathBuf;

use anyhow::{Context, Result, ensure};
use bucle_engine::{
    Model,
    cuda::{CudaState, StagePlan},
};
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
    /// Number of CUDA stages: 1 runs everything on GPU 0; 2 runs the prelude, coda,
    /// embedding, output head and drafter on GPU 0 and the repeated core on GPU 1.
    #[arg(long, default_value_t = 1, value_parser = parse_stages)]
    stages: usize,
    /// Total context capacity in tokens, including generated tokens. By default, sized
    /// from free VRAM on the used GPUs after keeping a minimum expert cache.
    #[arg(long)]
    context: Option<usize>,
    /// Expert weight cache budget in MiB on the first GPU (CUDA device 0). Zero disables
    /// it. With --stages 2 this is stage 0's cache, which holds the prelude and coda.
    #[arg(long)]
    expert_cache_mib: Option<usize>,
    /// Expert weight cache budget in MiB on the second GPU (CUDA device 1). Zero leaves
    /// it unused. With --stages 2 this is stage 1's cache, the repeated core layers.
    #[arg(long)]
    second_gpu_cache_mib: Option<usize>,
}

/// Parses `--stages`: the engine supports one stage, or the prelude/coda and core split
/// across two.
fn parse_stages(value: &str) -> std::result::Result<usize, String> {
    match value.parse() {
        Ok(stages @ (1 | 2)) => Ok(stages),
        Ok(_) => Err("--stages must be 1 or 2".to_owned()),
        Err(_) => Err(format!("invalid --stages value {value:?}: expected 1 or 2")),
    }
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
        "Context {context} tokens{}{}; expert caches {} and {} MiB",
        if args.context.is_none() {
            " (auto)"
        } else {
            ""
        },
        if args.stages == 2 { ", 2 stages" } else { "" },
        budget.0,
        budget.1
    );
    let mut state = if args.stages == 2 {
        let plans = [
            StagePlan {
                ordinal: 0,
                expert_cache_mib: budget.0,
            },
            StagePlan {
                ordinal: 1,
                expert_cache_mib: budget.1,
            },
        ];
        CudaState::with_stages(&model, context, false, &plans)
    } else {
        CudaState::with_expert_cache(&model, context, false, budget)
    }
    .with_context(|| {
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
// Engine VRAM on the second GPU besides the K/V rows and the expert cache: the repeated
// core layers' dense weights, sliding-window rings, work buffers and the CUDA context.
// Stage 1 (core layers) peaked at 7,671 MiB on a GTX 1080 with a 5,504 MiB expert cache
// at a 16,384-token context during the 8,451-token request, so about 2,167 MiB besides
// the cache, of which about 768 MiB is its full-attention K/V share at that context
// (counted separately per token); 1,900 leaves about 500 MiB spare.
const STAGE_FIXED_MIB: usize = 1900;
const DRAFTER_MIB: usize = 600;
// Automatic context keeps at least this much expert cache on each card. On two GTX
// 1080s, 2k-token decode ran 21.0 tokens/s with 4,096 MiB, 20.2 with 3,200 and 19.2
// with 2,176 (docs/milestone-5-report.md), so 3 GiB trades about 4% for a longer context.
const MIN_AUTO_CACHE_MIB: usize = 3072;
const MIN_AUTO_CONTEXT: usize = 2048;

/// Free VRAM on a CUDA device, in MiB.
fn free_mib(ordinal: usize) -> Result<usize> {
    Ok(CudaContext::new(ordinal)?.mem_get_info()?.0 / (1024 * 1024))
}

/// Picks the context capacity and the expert cache budgets on both GPUs. Explicit
/// flags win; automatic values come from free VRAM.
fn plan_memory(args: &ModelArgs, model: &Model) -> Result<(usize, (usize, usize))> {
    ensure!(matches!(args.stages, 1 | 2), "--stages must be 1 or 2");
    if args.stages == 2 {
        return plan_two_stage_memory(args, model);
    }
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
    let available = free_mib(0)?;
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
        None => free_mib(1)?.saturating_sub(1024) / 128 * 128,
    };
    Ok((context, (first, second)))
}

/// Two-stage memory plan: stage 0 (prelude, coda, embedding, output head and drafter)
/// on CUDA device 0, stage 1 (repeated core) on device 1.
fn plan_two_stage_memory(args: &ModelArgs, model: &Model) -> Result<(usize, (usize, usize))> {
    // SAFETY: This only probes for a loadable CUDA driver.
    ensure!(
        unsafe { cudarc::driver::sys::is_culib_present() },
        "could not find the CUDA driver library"
    );
    let devices = CudaContext::device_count().context("enumerate CUDA devices")?;
    ensure!(
        devices >= 2,
        "two CUDA stages need two CUDA devices; found {devices}"
    );
    let per_token = CudaState::stage_context_bytes_per_token(model, 2)?;
    let per_token = [
        *per_token.first().context("missing stage 0 K/V bytes")?,
        *per_token.get(1).context("missing stage 1 K/V bytes")?,
    ];
    let stages = [
        StageVram {
            free_mib: free_mib(0)?,
            fixed_mib: FIXED_MIB + usize::from(args.draft.is_some()) * DRAFTER_MIB,
            kv_bytes_per_token: per_token[0],
        },
        StageVram {
            free_mib: free_mib(1)?,
            fixed_mib: STAGE_FIXED_MIB,
            kv_bytes_per_token: per_token[1],
        },
    ];
    plan_two_stages(
        stages,
        [args.expert_cache_mib, args.second_gpu_cache_mib],
        args.context,
        model.context_length(),
    )
}

/// Free VRAM and per-token cost for one stage, in MiB and bytes.
#[derive(Clone, Copy)]
struct StageVram {
    free_mib: usize,
    fixed_mib: usize,
    kv_bytes_per_token: usize,
}

/// Chooses the context capacity and expert cache budgets for two stages from VRAM.
/// Explicit values win. An automatic context is the largest multiple of 1,024 tokens
/// that leaves the explicit cache budget (or `MIN_AUTO_CACHE_MIB`) free on every stage
/// after fixed VRAM and that stage's K/V rows. An automatic cache takes what remains on
/// its stage, rounded down to 128 MiB.
fn plan_two_stages(
    stages: [StageVram; 2],
    explicit: [Option<usize>; 2],
    context: Option<usize>,
    max_context: usize,
) -> Result<(usize, (usize, usize))> {
    let keep = explicit.map(|budget| budget.unwrap_or(MIN_AUTO_CACHE_MIB));
    let context = match context {
        Some(context) => context,
        None => {
            let mut context = max_context;
            for (stage, &keep) in stages.iter().zip(&keep) {
                let spare = stage
                    .free_mib
                    .saturating_sub(stage.fixed_mib.saturating_add(keep));
                let tokens = spare
                    .saturating_mul(1024 * 1024)
                    .checked_div(stage.kv_bytes_per_token)
                    .unwrap_or(usize::MAX);
                context = context.min(tokens / 1024 * 1024);
            }
            ensure!(
                context >= MIN_AUTO_CONTEXT,
                "too little free VRAM for a {MIN_AUTO_CONTEXT}-token two-stage context \
                 (CUDA devices have {} and {} MiB free); set --context, --expert-cache-mib \
                 and --second-gpu-cache-mib",
                stages[0].free_mib,
                stages[1].free_mib
            );
            context
        }
    };
    let context_mib = |stage: &StageVram| {
        context
            .saturating_mul(stage.kv_bytes_per_token)
            .div_ceil(1024 * 1024)
    };
    let mut caches = [0usize; 2];
    for (ordinal, ((stage, budget), cache)) in
        stages.iter().zip(&explicit).zip(&mut caches).enumerate()
    {
        *cache = match budget {
            Some(budget) => *budget,
            None => {
                let reserve = stage.fixed_mib.saturating_add(context_mib(stage));
                ensure!(
                    stage.free_mib >= reserve,
                    "too little free VRAM on CUDA device {ordinal}: {} MiB; estimated \
                     requirement is {reserve} MiB, try reducing --context",
                    stage.free_mib
                );
                (stage.free_mib - reserve) / 128 * 128
            }
        };
    }
    Ok((context, (caches[0], caches[1])))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stage(free_mib: usize, fixed_mib: usize, kv_bytes_per_token: usize) -> StageVram {
        StageVram {
            free_mib,
            fixed_mib,
            kv_bytes_per_token,
        }
    }

    #[test]
    fn two_stage_plan_limits_context_by_card_1() -> Result<()> {
        // Card 0 has room for over 32k tokens; card 1's 80 MiB of spare VRAM at 4 KiB per
        // token leaves exactly 20,480. The plan must use the smaller card.
        let stages = [stage(16384, 2900, 2048), stage(6052, 2900, 4096)];
        let (context, caches) = plan_two_stages(stages, [None, None], None, 32768)?;
        assert_eq!(context, 20480);
        assert_eq!(caches, (13440, 3072));
        Ok(())
    }

    #[test]
    fn two_stage_plan_prefers_explicit_flags() -> Result<()> {
        let stages = [stage(4096, 2900, 4096), stage(4096, 2900, 4096)];
        let (context, caches) =
            plan_two_stages(stages, [Some(1024), Some(2048)], Some(4096), 32768)?;
        assert_eq!(context, 4096);
        assert_eq!(caches, (1024, 2048));
        Ok(())
    }

    #[test]
    fn two_stage_plan_rejects_a_context_below_the_minimum() {
        let stages = [stage(16384, 2900, 2048), stage(4000, 2900, 4096)];
        let error = plan_two_stages(stages, [None, None], None, 32768)
            .expect_err("card 1 has no room for the minimum cache and context");
        assert!(error.to_string().contains("two-stage context"));
    }

    #[test]
    fn two_stage_plan_errors_on_the_card_that_lacks_room() {
        let stages = [stage(8192, 2900, 1024), stage(2900, 2900, 1024)];
        let error = plan_two_stages(stages, [None, None], Some(4096), 32768)
            .expect_err("card 1 cannot hold the explicit context");
        assert!(error.to_string().contains("CUDA device 1"));
    }
}
