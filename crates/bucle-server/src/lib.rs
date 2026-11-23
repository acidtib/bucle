#![cfg(feature = "cuda")]

mod generate;
mod http;
mod tui;

use std::{
    io::{self, BufRead, IsTerminal, Write},
    path::PathBuf,
};

use anyhow::{Context, Result, ensure};
use bucle::{Model, cuda::CudaState};
use bucle_text::{ChatTemplate, Sampling, Tokenizer};
use clap::Args;
use cudarc::driver::CudaContext;
use serde_json::json;

use generate::{Channel, Options, Session};

#[derive(Args)]
struct ModelArgs {
    model: PathBuf,
    /// Optional native expert sidecar.
    #[arg(long)]
    experts: Option<PathBuf>,
    /// Optional DSpark drafter for greedy generation.
    #[arg(long)]
    draft: Option<PathBuf>,
    /// Total context capacity in tokens, including generated tokens.
    #[arg(long, default_value_t = 2048)]
    context: usize,
    /// Expert weight cache budget in MiB. Zero disables it.
    #[arg(long)]
    expert_cache_mib: Option<usize>,
    /// Second GPU expert weight cache budget in MiB. Zero leaves it unused.
    #[arg(long)]
    second_gpu_cache_mib: Option<usize>,
}

#[derive(Args)]
pub struct ChatArgs {
    #[command(flatten)]
    model: ModelArgs,
    #[arg(long, default_value = "high")]
    reasoning_effort: String,
    #[arg(long, default_value_t = 512)]
    max_tokens: usize,
    #[arg(long, default_value_t = 0.0)]
    temperature: f64,
    #[arg(long, default_value_t = 0)]
    top_k: usize,
    #[arg(long, default_value_t = 1.0)]
    top_p: f64,
    #[arg(long, default_value_t = 0.0)]
    min_p: f64,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Use the line-based interface even on an interactive terminal.
    #[arg(long)]
    plain: bool,
}

#[derive(Args)]
pub struct ServeArgs {
    #[command(flatten)]
    model: ModelArgs,
    #[arg(long, default_value_t = 8080)]
    port: u16,
}

pub fn chat(args: &ChatArgs) -> Result<()> {
    with_session(&args.model, |session, budget| {
        let options = Options {
            max_tokens: args.max_tokens,
            sampling: Sampling {
                temperature: args.temperature,
                top_k: args.top_k,
                top_p: args.top_p,
                min_p: args.min_p,
                seed: args.seed,
            },
            stops: Vec::new(),
        };
        let effort = args
            .reasoning_effort
            .parse::<f64>()
            .ok()
            .filter(|value| value.is_finite())
            .map_or_else(|| json!(args.reasoning_effort), |value| json!(value));
        if !args.plain
            && io::stdin().is_terminal()
            && io::stdout().is_terminal()
            && std::env::var("TERM").is_ok_and(|term| term != "dumb")
        {
            let name = |ordinal| -> Result<String> {
                let name = CudaContext::new(ordinal)?.name()?;
                Ok(name
                    .strip_prefix("NVIDIA GeForce ")
                    .unwrap_or(&name)
                    .to_owned())
            };
            let first = name(0)?;
            let gpu = if budget.1 != 0 {
                let second = name(1)?;
                if first == second {
                    format!("2 x {first}")
                } else {
                    format!("{first} + {second}")
                }
            } else {
                first
            };
            return tui::chat(
                session,
                &effort,
                &options,
                tui::SessionInfo {
                    capacity: args.model.context,
                    gpu,
                    draft: args.model.draft.is_some() && args.temperature == 0.0,
                },
            );
        }
        let mut close_previous = false;
        let mut input = io::stdin().lock();
        let mut output = io::stdout().lock();
        loop {
            write!(output, "You: ")?;
            output.flush()?;
            let mut text = String::new();
            if input.read_line(&mut text)? == 0 {
                break;
            }
            let text = text.trim_end_matches(['\r', '\n']);
            if text.is_empty() {
                continue;
            }
            let prepared =
                session.prepare_terminal_turn(text, &effort, close_previous, &options)?;
            write!(output, "Assistant: ")?;
            output.flush()?;
            let completion = session.generate(prepared, |channel, text| {
                if channel == Channel::Answer {
                    write!(output, "{text}")?;
                    output.flush()?;
                }
                Ok(())
            })?;
            writeln!(output)?;
            close_previous = completion.length_limited;
        }
        Ok(())
    })
}

pub fn serve(args: &ServeArgs) -> Result<()> {
    with_session(&args.model, |session, _| http::serve(session, args.port))
}

fn with_session(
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
