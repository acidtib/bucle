use std::{
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail, ensure};
use bucle_cli::DraftDepth;
#[cfg(feature = "cuda")]
use bucle_cli::ServeArgs;
use bucle_engine::{Model, RingLoopModel, RingLoopState, State, gguf_architecture};
use bucle_tokens::Sampler;
use clap::{Args, Parser, Subcommand};

#[derive(Parser)]
#[command(about = "Inkling 2 Mini inference", version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Manage membership of a Bucle device pool.
    #[command(subcommand)]
    Pool(bucle_cli::pool::PoolCommand),
    /// Serve the OpenAI and Anthropic chat APIs on localhost (CUDA).
    #[cfg(feature = "cuda")]
    Serve(ServeArgs),
    #[cfg(feature = "cuda")]
    #[command(about = "Recommend a GGUF of a repository for this machine's GPUs and RAM")]
    Plan(bucle_cli::plan::PlanArgs),
    /// Dump one logit row per input token.
    Logits(Input),
    /// Prefill and append one logit row per decode step.
    Decode {
        #[command(flatten)]
        input: Input,
        #[arg(long)]
        steps: usize,
        #[command(flatten)]
        decode_tokens: DecodeTokens,
    },
    /// Dump hidden-state rows in token order, then visit order.
    Trace(Input),
    /// Measure prefill and greedy decode without writing logits.
    Bench {
        #[command(flatten)]
        input: Input,
        #[arg(long, default_value_t = 32)]
        steps: usize,
        #[command(flatten)]
        decode_tokens: DecodeTokens,
        /// Greedy speculative decoding: draft up to this many tokens per step by prompt
        /// lookup and verify them in one pass (CUDA only). With exact routing and the
        /// expert cache off, output equals plain greedy. With the cache on, speculation
        /// changes which device computes an expert, which can break near-ties differently.
        #[arg(long, default_value_t = 0)]
        speculate: usize,
        /// DSpark drafter GGUF for --speculate (prompt lookup without it).
        #[arg(long)]
        draft: Option<PathBuf>,
        /// Print a per-phase breakdown and cache statistics. Profiling records GPU
        /// events at every visit and slows the run, so throughput is measured
        /// without it by default.
        #[arg(long)]
        profile: bool,
    },
    /// Download a Hugging Face model into the Hugging Face cache and print its path. MODEL
    /// is owner/repo (the UD-Q4_K_XL file), owner/repo:QUANT or owner/repo/file.gguf. Set
    /// HF_TOKEN (or run `hf auth login`) for gated repositories; HF_HUB_CACHE or HF_HOME
    /// move the cache.
    Pull {
        model: String,
        /// Pick a DSpark drafter (dspark files, Q8_0 by default) instead of a model.
        #[arg(long)]
        draft: bool,
    },
    /// Convert the native checkpoint's NVFP4/MXFP8 experts into a sidecar for --experts.
    ConvertExperts {
        model: PathBuf,
        /// Directory holding model-00001-of-00001.safetensors.
        checkpoint: PathBuf,
        out: PathBuf,
    },
    /// Dump decoded expert weight rows as little-endian F32, for verifying a conversion.
    ExpertRows {
        model: PathBuf,
        #[arg(long)]
        experts: Option<PathBuf>,
        #[arg(long)]
        layer: usize,
        #[arg(long)]
        expert: usize,
        /// `gate-up` or `down`.
        #[arg(long)]
        matrix: String,
        #[arg(long, default_value_t = 16)]
        rows: usize,
    },
}

#[derive(Args)]
struct DecodeTokens {
    /// Write the IDs supplied to the decode steps, one per line.
    #[arg(long)]
    dump_decode_tokens: Option<PathBuf>,
    /// Replay whitespace-separated token IDs for the decode steps.
    #[arg(long)]
    replay_decode_tokens: Option<PathBuf>,
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum Device {
    Cpu,
    #[cfg(feature = "cuda")]
    Cuda,
}

#[derive(Args)]
#[command(group(clap::ArgGroup::new("prompt").required(true).args(["tokens", "tokens_file"])))]
struct Input {
    model: PathBuf,
    #[arg(long, num_args = 1.., value_delimiter = ',')]
    tokens: Vec<usize>,
    /// Read prompt token IDs (comma or whitespace separated) to avoid the Windows command-line limit.
    #[arg(long, value_name = "PATH")]
    tokens_file: Option<PathBuf>,
    /// Write contiguous little-endian F32 rows without a header.
    #[arg(long)]
    binary: bool,
    /// Test only: use these expert IDs instead of the router's top-k. Little-endian
    /// I32 `[token][visit][expert]`, as written by `tools/compare/llama_route.cpp`.
    #[arg(long)]
    routes: Option<PathBuf>,
    /// Write the selected expert IDs as little-endian I32 [token][visit][expert].
    #[arg(long)]
    dump_routes: Option<PathBuf>,
    /// Routed experts from a sidecar written by `convert-experts` (native NVFP4/MXFP8).
    #[arg(long)]
    experts: Option<PathBuf>,
    #[arg(
        long,
        value_name = "N",
        help = "Loop passes for a variable-loop checkpoint (loop.varying); others reject it. \
                Defaults to the GGUF's loop.count."
    )]
    passes: Option<usize>,
    #[arg(long, value_enum, default_value = "cpu")]
    device: Device,
    /// Expert weight budget in MiB on GPU 0 at the context limit. Zero disables the GPU
    /// expert cache on all devices. By default, each GPU shares its budget with K/V.
    #[cfg(feature = "cuda")]
    #[arg(long)]
    expert_cache_mib: Option<usize>,
    #[cfg(feature = "cuda")]
    #[arg(
        long,
        value_enum,
        help = "K/V cache storage format for --device cuda (default: f16). F16 halves K/V VRAM, \
                q8_0 stores 8-bit codes, q4_0 and q6_g use rotated 4-bit and Gaussian 6-bit codes \
                for full attention with F16 for sliding windows, and F32 keeps full precision. \
                All compute attention in FP32."
    )]
    kv_format: Option<bucle_cli::KvFormatArg>,
    /// CUDA attention weight storage (default: q8_0). q5_0 is lossy and opt-in.
    #[cfg(feature = "cuda")]
    #[arg(long, value_name = "q8_0|q5_0")]
    attn_format: Option<bucle_engine::cuda::AttentionFormat>,
    /// Activation precision for tiled CUDA prefill (default: q8_0, lossy and faster). f32 keeps
    /// full precision for reference comparisons.
    #[cfg(feature = "cuda")]
    #[arg(long, value_name = "f32|q8_0")]
    prefill_activations: Option<bucle_engine::cuda::PrefillActivations>,
    /// Lossy, opt-in: in decode and verification, skip a routed expert that is resident on
    /// no GPU and that every token ranks below place N. Prefill and --routes runs use exact routing.
    #[cfg(feature = "cuda")]
    #[arg(long, value_name = "N")]
    tail_skip: Option<usize>,
    #[cfg(feature = "cuda")]
    #[arg(
        long,
        value_name = "W",
        help = "Opt-in LoopCD-Hidden (arXiv 2610.02185): the coda reads the last pass's states \
                contrasted with the first pass's, x + W (x - x_first). 0.3 is the paper's value \
                for generation."
    )]
    loopcd: Option<f32>,
}

trait Inference {
    fn force_routes(&mut self, ids: &[i32]) -> Result<()>;
    fn record_routes(&mut self);
    fn take_routes(&mut self) -> Vec<usize>;
    fn trace(&mut self, ids: &[usize]) -> Result<Vec<Vec<Vec<f32>>>>;
    fn prefill(&mut self, ids: &[usize]) -> Result<Vec<Vec<f32>>>;
    fn prefill_last(&mut self, ids: &[usize]) -> Result<Vec<f32>>;
    fn decode(&mut self, id: usize) -> Result<Vec<f32>>;
    fn decode_greedy(&mut self, id: usize) -> Result<usize>;
    fn report_phase(&mut self, phase: &str) -> Result<()>;
    fn verify(&mut self, ids: &[usize]) -> Result<Vec<Vec<f32>>>;
    fn commit(&mut self, accepted: usize) -> Result<()>;
    fn draft(&mut self, anchor: usize, count: usize) -> Result<Option<Vec<usize>>>;
    fn cached_decode_steps(&self) -> usize;
    fn is_stop(&self, _id: usize) -> bool {
        false
    }
}

macro_rules! inference {
    ($state:ty, $prefill_last:expr, $greedy:expr, $profile:expr, $verify:expr, $commit:expr, $draft:expr, $cached:expr) => {
        impl Inference for $state {
            fn force_routes(&mut self, ids: &[i32]) -> Result<()> {
                self.force_routes(ids)
            }
            fn record_routes(&mut self) {
                self.record_routes()
            }
            fn take_routes(&mut self) -> Vec<usize> {
                self.take_routes()
            }
            fn trace(&mut self, ids: &[usize]) -> Result<Vec<Vec<Vec<f32>>>> {
                self.trace(ids)
            }
            fn prefill(&mut self, ids: &[usize]) -> Result<Vec<Vec<f32>>> {
                self.prefill(ids)
            }
            fn prefill_last(&mut self, ids: &[usize]) -> Result<Vec<f32>> {
                ($prefill_last)(self, ids)
            }
            fn decode(&mut self, id: usize) -> Result<Vec<f32>> {
                self.decode(id)
            }
            fn decode_greedy(&mut self, id: usize) -> Result<usize> {
                ($greedy)(self, id)
            }
            fn report_phase(&mut self, phase: &str) -> Result<()> {
                ($profile)(self, phase)
            }
            fn verify(&mut self, ids: &[usize]) -> Result<Vec<Vec<f32>>> {
                ($verify)(self, ids)
            }
            fn commit(&mut self, accepted: usize) -> Result<()> {
                ($commit)(self, accepted)
            }
            fn draft(&mut self, anchor: usize, count: usize) -> Result<Option<Vec<usize>>> {
                ($draft)(self, anchor, count)
            }
            fn cached_decode_steps(&self) -> usize {
                ($cached)(self)
            }
        }
    };
}

inference!(
    State<'_>,
    // The CPU state projects every row anyway; keep the last one for bench.
    |state: &mut State<'_>, ids: &[usize]| { state.prefill(ids)?.pop().context("empty prefill") },
    |state: &mut State<'_>, id| Sampler::argmax(&state.decode(id)?),
    |_: &mut State<'_>, _| Ok(()),
    |_: &mut State<'_>, _: &[usize]| bail!("--speculate requires --device cuda"),
    |_: &mut State<'_>, _| bail!("--speculate requires --device cuda"),
    |_: &mut State<'_>, _, _| Ok(None),
    |_: &State<'_>| 0
);
#[cfg(feature = "cuda")]
inference!(
    bucle_engine::cuda::CudaState<'_>,
    bucle_engine::cuda::CudaState::prefill_last,
    bucle_engine::cuda::CudaState::decode_greedy,
    bucle_engine::cuda::CudaState::report_phase,
    bucle_engine::cuda::CudaState::verify,
    bucle_engine::cuda::CudaState::commit,
    |state: &mut bucle_engine::cuda::CudaState<'_>, anchor, count| {
        if state.has_drafter() {
            state.draft(anchor, count).map(Some)
        } else {
            Ok(None)
        }
    },
    bucle_engine::cuda::CudaState::cached_decode_steps
);

impl Inference for RingLoopState<'_> {
    fn force_routes(&mut self, _: &[i32]) -> Result<()> {
        bail!("RingLoop does not support --routes")
    }

    fn record_routes(&mut self) {}

    fn take_routes(&mut self) -> Vec<usize> {
        Vec::new()
    }

    fn trace(&mut self, ids: &[usize]) -> Result<Vec<Vec<Vec<f32>>>> {
        self.trace(ids)
    }

    fn prefill(&mut self, ids: &[usize]) -> Result<Vec<Vec<f32>>> {
        self.prefill(ids)
    }

    fn prefill_last(&mut self, ids: &[usize]) -> Result<Vec<f32>> {
        self.prefill_last(ids)
    }

    fn decode(&mut self, id: usize) -> Result<Vec<f32>> {
        self.decode(id)
    }

    fn decode_greedy(&mut self, id: usize) -> Result<usize> {
        Sampler::argmax(&self.decode(id)?)
    }

    fn report_phase(&mut self, _: &str) -> Result<()> {
        bail!("RingLoop does not support --profile")
    }

    fn verify(&mut self, _: &[usize]) -> Result<Vec<Vec<f32>>> {
        bail!("RingLoop does not support --speculate")
    }

    fn commit(&mut self, _: usize) -> Result<()> {
        bail!("RingLoop does not support --speculate")
    }

    fn draft(&mut self, _: usize, _: usize) -> Result<Option<Vec<usize>>> {
        bail!("RingLoop does not support --speculate")
    }

    fn cached_decode_steps(&self) -> usize {
        0
    }

    fn is_stop(&self, id: usize) -> bool {
        matches!(id, 156892 | 156895)
    }
}

/// Prompt-lookup drafts: the tokens that followed the latest earlier occurrence of the
/// context's last 3 (else 2, else 1) tokens, at most `count` of them.
fn lookup_drafts(context: &[usize], count: usize) -> Vec<usize> {
    for length in (1..=3).rev() {
        let Some(suffix) = context
            .len()
            .checked_sub(length)
            .map(|start| &context[start..])
        else {
            continue;
        };
        let found = (0..context.len() - length)
            .rev()
            .find(|&start| context.get(start..start + length) == Some(suffix));
        if let Some(start) = found {
            let from = start + length;
            return context[from..(from + count).min(context.len())].to_vec();
        }
    }
    Vec::new()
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

fn read_prompt_tokens(path: &Path) -> Result<Vec<usize>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("could not read prompt tokens from {}", path.display()))?;
    let tokens = text
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter(|id| !id.is_empty())
        .map(|id| {
            id.parse::<usize>().with_context(|| {
                format!(
                    "invalid token ID {id:?} in {}: expected a non-negative integer",
                    path.display()
                )
            })
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        !tokens.is_empty(),
        "prompt token file {} is empty",
        path.display()
    );
    Ok(tokens)
}

fn main() -> Result<()> {
    let mut command = Cli::parse().command;
    if let Command::Logits(input)
    | Command::Decode { input, .. }
    | Command::Trace(input)
    | Command::Bench { input, .. } = &mut command
        && let Some(path) = &input.tokens_file
    {
        input.tokens = read_prompt_tokens(path)?;
    }
    let input = match &command {
        Command::Logits(input)
        | Command::Decode { input, .. }
        | Command::Trace(input)
        | Command::Bench { input, .. } => input,
        Command::Pool(args) => return args.run(),
        #[cfg(feature = "cuda")]
        Command::Serve(args) => return bucle_cli::serve(args),
        #[cfg(feature = "cuda")]
        Command::Plan(args) => return bucle_cli::plan::plan(args),
        Command::Pull { model, draft } => {
            let role = if *draft {
                bucle_cli::hub::Role::Drafter
            } else {
                bucle_cli::hub::Role::Model
            };
            #[cfg(feature = "cuda")]
            if !*draft {
                let path = bucle_cli::plan::resolve_model(std::ffi::OsStr::new(model), true)?;
                println!("{}", path.display());
                return Ok(());
            }
            println!("{}", bucle_cli::hub::pull(model, role)?.display());
            return Ok(());
        }
        Command::ConvertExperts {
            model,
            checkpoint,
            out,
        } => return Model::load(model)?.convert_experts(checkpoint, out),
        Command::ExpertRows {
            model,
            experts,
            layer,
            expert,
            matrix,
            rows,
        } => {
            let mut model = Model::load(model)?;
            if let Some(path) = experts {
                model.attach_experts(path)?;
            }
            let mut output = BufWriter::new(io::stdout().lock());
            for row in model.expert_rows(*layer, *expert, matrix == "down", *rows)? {
                write_row(&mut output, &row, true)?;
            }
            output.flush()?;
            return Ok(());
        }
    };
    if gguf_architecture(&input.model)? == "bailingmoe2_loop" {
        return run_ringloop(&command, input);
    }
    #[cfg(feature = "cuda")]
    ensure!(
        input.tail_skip.is_none() || matches!(input.device, Device::Cuda),
        "--tail-skip requires --device cuda"
    );
    #[cfg(feature = "cuda")]
    ensure!(
        input.loopcd.is_none() || matches!(input.device, Device::Cuda),
        "--loopcd requires --device cuda"
    );
    #[cfg(feature = "cuda")]
    ensure!(
        input.attn_format.is_none() || matches!(input.device, Device::Cuda),
        "--attn-format requires --device cuda"
    );
    #[cfg(feature = "cuda")]
    ensure!(
        input.prefill_activations.is_none() || matches!(input.device, Device::Cuda),
        "--prefill-activations requires --device cuda"
    );
    let mut model = Model::load(&input.model)?;
    if let Some(passes) = input.passes {
        model.set_passes(passes)?;
    }
    if let Some(path) = &input.experts {
        model.attach_experts(path)?;
    }
    #[cfg(feature = "cuda")]
    if matches!(input.device, Device::Cuda) {
        let steps = match &command {
            Command::Decode { steps, .. } => *steps,
            // Verification runs up to `speculate` draft tokens past the last step.
            Command::Bench {
                steps, speculate, ..
            } => steps + speculate,
            _ => 0,
        };
        let capacity = input
            .tokens
            .len()
            .checked_add(steps)
            .context("too many tokens")?;
        let benchmark = matches!(command, Command::Bench { profile: true, .. });
        let draft = matches!(&command, Command::Bench { draft: Some(_), .. });
        let format = input
            .kv_format
            .unwrap_or(bucle_cli::KvFormatArg::F16)
            .into();
        let attention = input.attn_format.unwrap_or_default();
        let prefill_activations = input.prefill_activations.unwrap_or_default();
        let plan = bucle_cli::plan_memory(
            &model,
            draft,
            Some(capacity),
            input.expert_cache_mib,
            format,
            attention,
        )?;
        let mut state = plan.build(&model, benchmark, format, attention, prefill_activations)?;
        state.set_tail_skip(input.tail_skip)?;
        state.set_loopcd(input.loopcd)?;
        if let Command::Bench {
            draft: Some(path), ..
        } = &command
        {
            state.attach_drafter(path)?;
        }
        bucle_cli::print_expert_pool(&state, &model, attention, prefill_activations)?;
        return run(&command, input, &mut state);
    }
    #[cfg(feature = "cuda")]
    ensure!(
        input.expert_cache_mib.is_none_or(|budget| budget == 0),
        "--expert-cache-mib requires --device cuda"
    );
    #[cfg(feature = "cuda")]
    ensure!(
        input.kv_format.is_none(),
        "--kv-format requires --device cuda"
    );
    run(&command, input, &mut model.state())
}

fn run_ringloop(command: &Command, input: &Input) -> Result<()> {
    ensure!(
        matches!(
            command,
            Command::Logits(_) | Command::Trace(_) | Command::Decode { .. }
        ),
        "RingLoop supports logits, trace and decode"
    );
    ensure!(
        matches!(input.device, Device::Cpu),
        "RingLoop requires --device cpu"
    );
    for (flag, used) in [
        ("--routes", input.routes.is_some()),
        ("--dump-routes", input.dump_routes.is_some()),
        ("--experts", input.experts.is_some()),
        ("--passes", input.passes.is_some()),
        #[cfg(feature = "cuda")]
        ("--expert-cache-mib", input.expert_cache_mib.is_some()),
        #[cfg(feature = "cuda")]
        ("--kv-format", input.kv_format.is_some()),
        #[cfg(feature = "cuda")]
        ("--attn-format", input.attn_format.is_some()),
        #[cfg(feature = "cuda")]
        ("--prefill-activations", input.prefill_activations.is_some()),
        #[cfg(feature = "cuda")]
        ("--tail-skip", input.tail_skip.is_some()),
        #[cfg(feature = "cuda")]
        ("--loopcd", input.loopcd.is_some()),
    ] {
        ensure!(!used, "RingLoop does not support {flag}");
    }
    let model = RingLoopModel::load(&input.model)?;
    run(command, input, &mut model.state())
}

fn run(command: &Command, input: &Input, state: &mut impl Inference) -> Result<()> {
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
    if input.dump_routes.is_some() {
        state.record_routes();
    }
    let mut output = BufWriter::new(io::stdout());
    if matches!(command, Command::Trace(_)) {
        for token in state.trace(&input.tokens)? {
            for visit in token {
                write_row(&mut output, &visit, input.binary)?;
            }
        }
    } else {
        let bench = matches!(command, Command::Bench { .. });
        let profile = matches!(command, Command::Bench { profile: true, .. });
        let start = std::time::Instant::now();
        // Bench only needs the row that starts decode. Asking for the last row lets
        // the CUDA prefill skip the output head for the other rows, as serve does.
        let mut rows = if bench {
            vec![state.prefill_last(&input.tokens)?]
        } else {
            state.prefill(&input.tokens)?
        };
        let prefill = start.elapsed().as_secs_f64();
        if !bench {
            for row in &rows {
                write_row(&mut output, row, input.binary)?;
            }
        }
        if let Command::Decode {
            steps,
            decode_tokens,
            ..
        }
        | Command::Bench {
            steps,
            decode_tokens,
            ..
        } = command
        {
            let mut logits = rows.pop().context("empty prefill")?;
            if bench {
                writeln!(
                    output,
                    "prefill: {:.3} tokens/s ({prefill:.3} s, {} tokens)",
                    input.tokens.len() as f64 / prefill,
                    input.tokens.len()
                )?;
                output.flush()?;
                if profile {
                    state.report_phase("prefill")?;
                }
            }
            let replay = if let Some(path) = &decode_tokens.replay_decode_tokens {
                let text = std::fs::read_to_string(path).with_context(|| {
                    format!("could not read decode tokens from {}", path.display())
                })?;
                let tokens: Vec<usize> = text
                    .split_whitespace()
                    .map(str::parse)
                    .collect::<std::result::Result<_, _>>()?;
                ensure!(
                    tokens.len() == *steps,
                    "decode token file must have {steps} IDs"
                );
                tokens
            } else {
                Vec::new()
            };
            let mut decoded_ids = Vec::new();
            let start = std::time::Instant::now();
            let speculate = match command {
                Command::Bench { speculate, .. } => *speculate,
                _ => 0,
            };
            ensure!(
                speculate == 0 || replay.is_empty(),
                "--speculate and --replay-decode-tokens cannot be combined"
            );
            if speculate > 0 && *steps > 0 {
                let mut context = input.tokens.clone();
                let mut next = Sampler::argmax(&logits)?;
                let (mut passes, mut drafted, mut accepted_drafts) = (0, 0, 0);
                let mut depth = DraftDepth::new(speculate);
                while decoded_ids.len() < *steps {
                    context.push(next);
                    let room = *steps - decoded_ids.len() - 1;
                    let want = depth.want(room);
                    let drafts = if want == 0 {
                        Vec::new()
                    } else {
                        match state.draft(next, want)? {
                            Some(drafts) => drafts,
                            None => lookup_drafts(&context, want),
                        }
                    };
                    context.pop();
                    if drafts.is_empty() {
                        decoded_ids.push(next);
                        context.push(next);
                        next = state.decode_greedy(next)?;
                        passes += 1;
                        depth.record(0, 0);
                        continue;
                    }
                    let mut ids = vec![next];
                    ids.extend(&drafts);
                    let rows = state.verify(&ids)?;
                    let mut accepted = 1;
                    while accepted < ids.len()
                        && Sampler::argmax(rows.get(accepted - 1).context("verify rows")?)?
                            == ids[accepted]
                    {
                        accepted += 1;
                    }
                    state.commit(accepted)?;
                    decoded_ids.extend(&ids[..accepted]);
                    context.extend(&ids[..accepted]);
                    next = Sampler::argmax(rows.get(accepted - 1).context("verify rows")?)?;
                    passes += 1;
                    drafted += drafts.len();
                    accepted_drafts += accepted - 1;
                    depth.record(drafts.len(), accepted - 1);
                }
                eprintln!(
                    "speculation: {passes} passes, {drafted} drafted, {accepted_drafts} accepted"
                );
            }
            let mut greedy = None;
            for step in 0..if speculate > 0 { 0 } else { *steps } {
                if greedy.is_none() {
                    ensure!(
                        logits.iter().all(|value| value.is_finite()),
                        "non-finite logits"
                    );
                }
                let id = if let Some(&id) = replay.get(step) {
                    id
                } else if let Some(id) = greedy.take() {
                    id
                } else {
                    logits
                        .iter()
                        .enumerate()
                        .max_by(|(left_id, left), (right_id, right)| {
                            left.total_cmp(right).then(right_id.cmp(left_id))
                        })
                        .context("empty logits")?
                        .0
                };
                if replay.is_empty() && state.is_stop(id) {
                    break;
                }
                decoded_ids.push(id);
                if bench {
                    greedy = Some(state.decode_greedy(id)?);
                } else {
                    logits = state.decode(id)?;
                    write_row(&mut output, &logits, input.binary)?;
                }
            }
            if bench && *steps > 0 {
                let decode = start.elapsed().as_secs_f64();
                writeln!(
                    output,
                    "decode: {:.3} tokens/s ({decode:.3} s, {steps} tokens)",
                    *steps as f64 / decode
                )?;
                output.flush()?;
                if profile {
                    state.report_phase("decode")?;
                }
            }
            eprintln!(
                "cached decode path: {} of {} steps",
                state.cached_decode_steps(),
                decoded_ids.len()
            );
            if let Some(path) = &decode_tokens.dump_decode_tokens {
                let ids = decoded_ids
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join("\n");
                std::fs::write(path, ids + "\n")?;
            }
        }
    }
    if let Some(path) = &input.dump_routes {
        let bytes: Vec<_> = state
            .take_routes()
            .into_iter()
            .flat_map(|id| (id as i32).to_le_bytes())
            .collect();
        std::fs::write(path, bytes)
            .with_context(|| format!("could not write route file {}", path.display()))?;
    }
    output.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_prompt_token_file() {
        let path = std::env::temp_dir().join(format!("bucle-prompt-{}.ids", std::process::id()));
        std::fs::write(&path, " 13225\t11,\r\n2375,0\n").unwrap();
        let valid = read_prompt_tokens(&path);
        std::fs::write(&path, " ,\r\n\t").unwrap();
        let empty = read_prompt_tokens(&path);
        std::fs::write(&path, "13225 nope 0\n").unwrap();
        let invalid = read_prompt_tokens(&path);
        std::fs::remove_file(&path).unwrap();

        assert_eq!(valid.unwrap(), [13225, 11, 2375, 0]);
        assert!(empty.unwrap_err().to_string().contains("is empty"));
        assert!(
            invalid
                .unwrap_err()
                .to_string()
                .contains("invalid token ID \"nope\"")
        );
    }
}
