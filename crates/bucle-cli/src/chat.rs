use std::io::{self, BufRead, IsTerminal, Write};

use anyhow::Result;
use bucle_engine::cuda::PoolDevice;
use bucle_tokens::Sampling;
use clap::Args;
use cudarc::driver::CudaContext;
use serde_json::json;

use crate::{
    session::{Channel, Options, Session},
    startup::{ModelArgs, with_session},
    tui,
};

#[derive(Args)]
pub struct ChatArgs {
    #[command(flatten)]
    model: ModelArgs,
    #[arg(long, default_value = "high")]
    reasoning_effort: String,
    /// Output token limit; defaults to the context left after the prompt.
    #[arg(long)]
    max_tokens: Option<usize>,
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
pub fn chat(args: &ChatArgs) -> Result<()> {
    with_session(&args.model, |session, _| {
        let options = Options {
            max_tokens: args.max_tokens.unwrap_or(usize::MAX),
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
            let pool = sidebar_pool(session)?;
            return tui::chat(
                session,
                &effort,
                &options,
                tui::SessionInfo {
                    capacity: session.capacity(),
                    pool,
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

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// The sidebar's fixed device list, built once the session has allocated its VRAM.
/// Route shares are read from the session later; this only describes the hardware.
fn sidebar_pool(session: &Session<'_>) -> Result<Vec<tui::DeviceInfo>> {
    let mut pool = session.expert_pool();
    if !pool.iter().any(|device| device.ordinal == 0) {
        // GPU 0 always holds the dense weights, K/V and context, even with no slots.
        pool.insert(
            0,
            PoolDevice {
                ordinal: 0,
                slots: 0,
                staging_slots: 0,
                cache_mib: 0,
            },
        );
    }
    pool.sort_by_key(|device| device.ordinal);
    let mut devices = Vec::with_capacity(pool.len() + 1);
    for device in pool {
        let context = CudaContext::new(device.ordinal)?;
        let name = context.name()?;
        let name = name.strip_prefix("NVIDIA GeForce ").unwrap_or(&name);
        let (free, total) = context.mem_get_info()?;
        let mut details = vec![format!(
            "{} experts, {}",
            device.slots,
            cache_size(device.cache_mib)
        )];
        if device.ordinal == 0 {
            details.push("dense, KV".to_owned());
        }
        details.push(format!(
            "{:.1} / {:.1} GiB VRAM",
            total.saturating_sub(free) as f64 / GIB,
            total as f64 / GIB
        ));
        devices.push(tui::DeviceInfo {
            name: format!("GPU {}  {name}", device.ordinal),
            details,
            ordinal: Some(device.ordinal),
        });
    }
    let threads = std::thread::available_parallelism().map_or(1, |count| count.get());
    devices.push(tui::DeviceInfo {
        name: format!("CPU  {threads} threads"),
        details: vec![format!("{} experts mapped", session.routed_experts())],
        ordinal: None,
    });
    Ok(devices)
}

/// Cache budgets are chosen in MiB; show small ones there and larger ones in GiB.
fn cache_size(mib: usize) -> String {
    if mib < 1024 {
        format!("{mib} MiB")
    } else {
        format!("{:.1} GiB", mib as f64 / 1024.0)
    }
}
