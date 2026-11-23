use std::io::{self, BufRead, IsTerminal, Write};

use anyhow::Result;
use bucle_tokens::Sampling;
use clap::Args;
use cudarc::driver::CudaContext;
use serde_json::json;

use crate::{
    session::{Channel, Options},
    startup::{ModelArgs, with_session},
    tui,
};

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
            let mut ordinals = vec![0];
            ordinals.extend(
                budget
                    .iter()
                    .enumerate()
                    .skip(1)
                    .filter_map(|(ordinal, &mib)| (mib != 0).then_some(ordinal)),
            );
            let mut names = Vec::new();
            for ordinal in ordinals {
                names.push(name(ordinal)?);
            }
            let gpu = match names.as_slice() {
                [name] => name.clone(),
                [first, rest @ ..] if rest.iter().all(|name| name == first) => {
                    format!("{} x {first}", names.len())
                }
                _ => names.join(" + "),
            };
            return tui::chat(
                session,
                &effort,
                &options,
                tui::SessionInfo {
                    capacity: session.capacity(),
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
