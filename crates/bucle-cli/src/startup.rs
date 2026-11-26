use std::path::PathBuf;

use anyhow::{Context, Result, ensure};
use bucle_engine::{
    Model,
    cuda::{AttentionFormat, CudaState, INITIAL_KV_TOKENS, KvFormat},
};
use bucle_tokens::{ChatTemplate, Tokenizer};
use clap::Args;
use cudarc::driver::CudaContext;

use crate::session::Session;

/// K/V cache storage format selected by `--kv-format`.
#[derive(Clone, Copy, Debug, clap::ValueEnum)]
pub enum KvFormatArg {
    F32,
    F16,
    #[value(name = "q8_0")]
    Q8,
}

impl From<KvFormatArg> for KvFormat {
    fn from(format: KvFormatArg) -> Self {
        match format {
            KvFormatArg::F32 => Self::F32,
            KvFormatArg::F16 => Self::F16,
            KvFormatArg::Q8 => Self::Q8,
        }
    }
}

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
    /// from total VRAM on the first GPU after keeping a desktop reserve and a minimum
    /// expert cache.
    #[arg(long)]
    context: Option<usize>,
    /// Expert weight cache budget at the context limit, in MiB on CUDA device 0.
    /// Zero keeps every expert on the CPU. By default, every visible GPU takes a
    /// budget from its free VRAM.
    #[arg(long)]
    expert_cache_mib: Option<usize>,
    /// K/V cache storage format. F16 (the default) halves K/V VRAM, q8_0 stores 8-bit
    /// codes with a scale per 32 (about a quarter of F32), F32 keeps full precision. All
    /// compute attention in FP32.
    #[arg(long, value_enum, default_value = "f16")]
    kv_format: KvFormatArg,
    /// Attention weight storage. q8_0 keeps checkpoint precision; q5_0 is lossy and opt-in.
    #[arg(long, value_name = "q8_0|q5_0", default_value = "q8_0")]
    attn_format: AttentionFormat,
    /// Lossy, opt-in: in decode and verification, skip a routed expert that is resident on
    /// no GPU and that every token ranks below place N. Prefill and --routes runs use exact routing.
    #[arg(long, value_name = "N")]
    tail_skip: Option<usize>,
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
    let format = args.kv_format.into();
    let (context, budgets) = plan_memory(
        &model,
        args.draft.is_some(),
        args.context,
        args.expert_cache_mib,
        format,
        args.attn_format,
    )?;
    eprintln!(
        "Context limit {context} tokens{}, initial K/V {initial} tokens",
        if args.context.is_none() {
            " (auto)"
        } else {
            ""
        },
        initial = context.min(INITIAL_KV_TOKENS)
    );
    let state =
        CudaState::with_growing_context(&model, context, &budgets, format, args.attn_format);
    let mut state = state.with_context(|| {
        format!(
            "allocate CUDA state for {context} tokens with expert cache budgets {budgets:?} MiB; \
             reduce --context or --expert-cache-mib if VRAM is low"
        )
    })?;
    state.set_tail_skip(args.tail_skip)?;
    if let Some(draft) = &args.draft {
        state
            .attach_drafter(draft)
            .context("load DSpark drafter; reduce the first GPU cache if VRAM is low")?;
    }
    print_expert_pool(&state, &model, args.attn_format)?;
    run(
        &mut Session::new(state, tokenizer, template, context, args.draft.is_some()),
        &budgets,
    )
}

// Engine VRAM on the first GPU besides the full-attention K/V rows and the expert
// cache: dense weights, sliding-window rings, work buffers and the CUDA context. A
// 15,754-token request peaked at 2.1 GB of it on a GTX 1080 with 64-token prefill
// chunks; 256-token chunks add about 290 MiB and two chunks in flight (#31) about 130 MiB.
// This leaves about 370 MiB spare. Measured with F32 sliding-window rings.
// The DSpark drafter adds its own.
const FIXED_MIB: usize = 2900;
const DRAFTER_MIB: usize = 600;
// Automatic context keeps at least this much expert cache on GPU 0. On two GTX
// 1080s, 2k-token decode ran 21.0 tokens/s with 4,096 MiB, 20.2 with 3,200 and 19.2
// with 2,176 (docs/milestone-5-report.md), so 3 GiB trades about 4% for a longer context.
const MIN_AUTO_CACHE_MIB: usize = 3072;
// VRAM on GPU 0 assumed taken by the desktop and other processes. The automatic context
// sizes from total VRAM, not free VRAM, because desktop use moved free VRAM by hundreds
// of MiB between launches and with it the context (14,336, 10,240 and 9,216 tokens).
// This machine measured about 630-970 MiB in use; 768 MiB is a round middle value, and
// the expert cache absorbs any error at run time.
const DESKTOP_RESERVE_MIB: usize = 768;
const MIN_AUTO_CONTEXT: usize = 2048;
// Peer GPUs keep this much VRAM for their desktop, CUDA context and work buffers.
const PEER_RESERVE_MIB: usize = 1024;

/// Free and total VRAM on a CUDA device, in MiB.
fn vram_mib(ordinal: usize) -> Result<(usize, usize)> {
    let (free, total) = CudaContext::new(ordinal)?.mem_get_info()?;
    Ok((free / (1024 * 1024), total / (1024 * 1024)))
}

/// Automatic context capacity in tokens: what device 0's total VRAM leaves after the
/// fixed engine cost, the desktop reserve and `keep_mib` of expert cache, rounded down
/// to 1,024 tokens and capped at the model context. Total VRAM, so free VRAM churn from
/// the desktop changes the expert cache instead of the context.
fn auto_context_tokens(
    total_mib: usize,
    fixed_mib: usize,
    keep_mib: usize,
    bytes_per_token: usize,
    model_context: usize,
) -> Result<usize> {
    let reserve = fixed_mib
        .saturating_add(DESKTOP_RESERVE_MIB)
        .saturating_add(keep_mib);
    let spare = total_mib.saturating_sub(reserve);
    let tokens = (spare * 1024 * 1024 / bytes_per_token.max(1)) / 1024 * 1024;
    let context = tokens.min(model_context);
    ensure!(
        context >= MIN_AUTO_CONTEXT,
        "too little VRAM on CUDA device 0 ({total_mib} MiB total) for a \
         {MIN_AUTO_CONTEXT}-token context; set --context and --expert-cache-mib"
    );
    Ok(context)
}

/// Picks the context capacity and one expert cache budget per visible CUDA device.
/// `context` fixes the capacity when given (the input subcommands know their run);
/// otherwise it is sized from total VRAM on device 0. Explicit flags win; automatic
/// values come from free VRAM for the budgets.
pub fn plan_memory(
    model: &Model,
    draft: bool,
    context: Option<usize>,
    expert_cache_mib: Option<usize>,
    format: KvFormat,
    attention: AttentionFormat,
) -> Result<(usize, Vec<usize>)> {
    // SAFETY: This only probes for a loadable CUDA driver.
    ensure!(
        unsafe { cudarc::driver::sys::is_culib_present() },
        "could not find the CUDA driver library"
    );
    let devices = usize::try_from(CudaContext::device_count().context("enumerate CUDA devices")?)
        .context("invalid CUDA device count")?;
    ensure!(devices > 0, "no CUDA devices available");
    let readings: Vec<(usize, usize)> = (0..devices).map(vram_mib).collect::<Result<_>>()?;
    let free: Vec<usize> = readings.iter().map(|&(free, _)| free).collect();
    let (_, total) = readings.first().copied().context("CUDA device 0")?;
    let fixed = FIXED_MIB + usize::from(draft) * DRAFTER_MIB;
    let per_token = CudaState::context_bytes_per_token(model, format)?;
    let context = match context {
        Some(context) => context,
        None => {
            let keep = expert_cache_mib.unwrap_or(MIN_AUTO_CACHE_MIB);
            auto_context_tokens(total, fixed, keep, per_token, model.context_length())?
        }
    };
    // Keep the automatic context unchanged so the savings go to the expert cache on GPU 0.
    let saved_mib = attention.bytes_saved(model) / (1024 * 1024);
    let budgets = plan_budgets(
        &free,
        expert_cache_mib,
        fixed.saturating_sub(saved_mib),
        (context, per_token),
    )?;
    Ok((context, budgets))
}

/// Chooses the base expert budget on every visible device. Device 0 keeps `fixed_mib`
/// plus its full context rows free and takes the rest, rounded down to 128 MiB, unless
/// `expert_cache_mib` overrides it. When device 0 holds a cache, every peer takes its
/// free VRAM minus a fixed reserve, rounded down the same way; a zero budget leaves
/// that device out of the pool. Conversation states borrow the exact difference
/// between the full and initial K/V allocations on top of this base budget.
fn plan_budgets(
    free: &[usize],
    expert_cache_mib: Option<usize>,
    fixed_mib: usize,
    (context, bytes_per_token): (usize, usize),
) -> Result<Vec<usize>> {
    let available = free.first().copied().context("no CUDA devices available")?;
    let first = match expert_cache_mib {
        Some(budget) => budget,
        None => {
            let context_mib = context
                .checked_mul(bytes_per_token)
                .context("CUDA K/V budget overflow")?
                .div_ceil(1024 * 1024);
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
pub fn print_expert_pool(
    state: &CudaState<'_>,
    model: &Model,
    attention: AttentionFormat,
) -> Result<()> {
    let saved_mib = attention.bytes_saved(model) as f64 / (1024.0 * 1024.0);
    eprintln!("Attention weights: {attention}, {saved_mib:.1} MiB VRAM saved on GPU 0");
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

    const TOKEN_BYTES: usize = 64 * 1024;
    const MODEL_CONTEXT: usize = 24_576;

    /// The context a launch picks from the two device 0 readings `plan_memory` takes.
    /// Free VRAM feeds only the expert budget; total VRAM sizes the context.
    fn launch_context(free_mib: usize, total_mib: usize) -> Result<usize> {
        assert!(free_mib <= total_mib, "free VRAM cannot exceed total");
        auto_context_tokens(
            total_mib,
            FIXED_MIB,
            MIN_AUTO_CACHE_MIB,
            TOKEN_BYTES,
            MODEL_CONTEXT,
        )
    }

    #[test]
    fn free_vram_churn_does_not_move_the_automatic_context() -> Result<()> {
        // Two launches on the same 8 GiB card: the desktop left 6,600 MiB free, then
        // 6,280 MiB. Both launches see 8,192 MiB total and pick 8,192 - 2,900 - 768 -
        // 3,072 = 1,452 MiB, which is 23,232 tokens floored to 1,024.
        let calm = launch_context(6600, 8192)?;
        let busy = launch_context(6280, 8192)?;
        assert_eq!(calm, 22_528);
        assert_eq!(busy, 22_528);
        Ok(())
    }

    #[test]
    fn a_total_below_the_reserve_errors() {
        // 6,000 MiB cannot hold 2,900 fixed, 768 desktop and 3,072 cache.
        let result = auto_context_tokens(
            6000,
            FIXED_MIB,
            MIN_AUTO_CACHE_MIB,
            TOKEN_BYTES,
            MODEL_CONTEXT,
        );
        let error = result.expect_err("a 6,000 MiB total cannot hold the reserve");
        assert!(error.to_string().contains("too little VRAM"));
    }

    #[test]
    fn a_large_card_caps_at_the_model_context() -> Result<()> {
        let context = auto_context_tokens(24_576, 0, 0, TOKEN_BYTES, MODEL_CONTEXT)?;
        assert_eq!(context, MODEL_CONTEXT);
        Ok(())
    }

    #[test]
    fn expert_budgets_cover_three_devices() -> Result<()> {
        // Device 0 keeps 2,900 MiB of engine VRAM and 1,000 MiB of context rows; its
        // 6,100 MiB of spare rounds down to 6,016. Peers keep 1,024 MiB each.
        let budgets = plan_budgets(&[10000, 8192, 4000], None, 2900, (16_000, TOKEN_BYTES))?;
        assert_eq!(budgets, [6016, 7168, 2944]);
        Ok(())
    }

    #[test]
    fn a_zero_first_budget_leaves_every_expert_on_the_cpu() -> Result<()> {
        let budgets = plan_budgets(&[10000, 8192, 4000], Some(0), 2900, (16_000, TOKEN_BYTES))?;
        assert_eq!(budgets, [0, 0, 0]);
        Ok(())
    }

    #[test]
    fn an_explicit_first_budget_still_sizes_every_peer() -> Result<()> {
        let budgets = plan_budgets(
            &[10000, 8192, 1000],
            Some(2048),
            2900,
            (16_000, TOKEN_BYTES),
        )?;
        // Device 2 has no VRAM left after its reserve, so it stays out of the pool.
        assert_eq!(budgets, [2048, 7168, 0]);
        Ok(())
    }

    #[test]
    fn startup_budget_reserves_the_context_limit_before_the_loan() -> Result<()> {
        let free = [7_424, 8_192];
        let row_bytes = 32 * 1024;
        let limit = auto_context_tokens(8_100, FIXED_MIB, MIN_AUTO_CACHE_MIB, row_bytes, 65_536)?;
        assert_eq!(limit, 43_008);
        let base = plan_budgets(&free, None, FIXED_MIB, (limit, row_bytes))?;
        let partial_page = plan_budgets(
            &free,
            None,
            FIXED_MIB,
            (5 * INITIAL_KV_TOKENS + 1, row_bytes),
        )?;
        let small = plan_budgets(&free, None, FIXED_MIB, (INITIAL_KV_TOKENS, row_bytes))?;
        assert_eq!(base, [3_072, 7_168]);
        assert_eq!(partial_page, [3_200, 7_168]);
        assert_eq!(small, [4_224, 7_168]);
        Ok(())
    }
}
