use std::{
    io::{self, BufWriter, Write},
    path::PathBuf,
};

use anyhow::{Context, Result, ensure};
use bucle::Model;
use clap::{Args, Parser, Subcommand};

#[derive(Parser)]
#[command(about = "Inkling 2 Mini CPU reference")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Dump one logit row per input token.
    Logits(Input),
    /// Prefill and append one logit row per greedy decode step.
    Decode {
        #[command(flatten)]
        input: Input,
        #[arg(long)]
        steps: usize,
    },
    /// Dump hidden-state rows in token order, then visit order.
    Trace(Input),
}

#[derive(Args)]
struct Input {
    model: PathBuf,
    #[arg(long, required = true, num_args = 1.., value_delimiter = ',')]
    tokens: Vec<usize>,
    /// Write contiguous little-endian F32 rows without a header.
    #[arg(long)]
    binary: bool,
    /// Test only: use these expert IDs instead of the router's top-k. Little-endian
    /// I32 `[token][visit][expert]`, as written by `tools/compare/llama_route.cpp`.
    #[arg(long)]
    routes: Option<PathBuf>,
}

fn write_row(output: &mut impl Write, row: &[f32], binary: bool) -> Result<()> {
    if binary {
        let bytes: Vec<_> = row.iter().flat_map(|value| value.to_le_bytes()).collect();
        output.write_all(&bytes)?;
    } else {
        for (index, value) in row.iter().enumerate() {
            if index != 0 {
                write!(output, " ")?;
            }
            write!(output, "{value}")?;
        }
        writeln!(output)?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let command = Cli::parse().command;
    let input = match &command {
        Command::Logits(input) | Command::Decode { input, .. } | Command::Trace(input) => input,
    };
    let model = Model::load(&input.model)?;
    let mut state = model.state();
    if let Some(path) = &input.routes {
        let bytes = std::fs::read(path)
            .with_context(|| format!("could not read route file {}", path.display()))?;
        ensure!(
            bytes.len().is_multiple_of(4),
            "route file is not a whole number of I32 values"
        );
        let ids: Vec<_> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&chunk| i32::from_le_bytes(chunk))
            .collect();
        state.force_routes(&ids)?;
    }
    let mut output = BufWriter::new(io::stdout().lock());
    if matches!(command, Command::Trace(_)) {
        for token in state.trace(&input.tokens)? {
            for visit in token {
                write_row(&mut output, &visit, input.binary)?;
            }
        }
    } else {
        let mut rows = state.prefill(&input.tokens)?;
        for row in &rows {
            write_row(&mut output, row, input.binary)?;
        }
        if let Command::Decode { steps, .. } = command {
            let mut logits = rows.pop().context("empty prefill")?;
            for _ in 0..steps {
                ensure!(
                    logits.iter().all(|value| value.is_finite()),
                    "non-finite logits"
                );
                let (id, _) = logits
                    .iter()
                    .enumerate()
                    .max_by(|(left_id, left), (right_id, right)| {
                        left.total_cmp(right).then(right_id.cmp(left_id))
                    })
                    .context("empty logits")?;
                logits = state.decode(id)?;
                write_row(&mut output, &logits, input.binary)?;
            }
        }
    }
    output.flush()?;
    Ok(())
}
