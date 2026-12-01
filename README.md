# Bucle

Bucle runs looped transformers on Pascal and other GPUs without tensor cores. It is written in Rust. The first model it
supports is Inkling 2 Mini.

It targets Pascal (GTX 10-series) cards and other older or lower-end GPUs, with 8 GB of VRAM
and plenty of system RAM. Those cards have no tensor cores and no fast FP16, FP8 or FP4 math,
so Bucle computes in FP32. A second GPU joins automatically. The numbers below were measured
on two GTX 1080s with 64 GB of RAM.

## How it works

Inkling 2 Mini has 24 physical layers. The middle 12 run three times, so each token makes
48 layer visits. Bucle stores weights once per physical layer and keeps K/V and other
state once per visit. The loop shape comes from the model config.

The dense weights live on GPU 0. The routed experts are too big for VRAM, so they stay
memory-mapped from the GGUF. Each GPU caches the experts used most and computes them.
The CPU computes the rest straight from RAM.

## Supported files

- Unsloth's UD-Q4_K_XL GGUF (17.6 GB): `unsloth/Inkling-2-Mini-GGUF`. This is the one to use.
  The root `Inkling-2-Mini-UD-Q4_K_XL.gguf` is the same file as the one under `Mainline_Support/`.
- ggml-org's IQ4_NL GGUF (17.6 GB): `ggml-org/Inkling-2-Mini-GGUF:IQ4_NL`. It runs at the same
  speed as UD-Q4_K_XL.
- ggml-org's Q8_0 GGUF (27.8 GB): `ggml-org/Inkling-2-Mini-GGUF:Q8_0`.
- Unsloth's UD-Q4_K_M GGUF (16.6 GB): `unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M`. Same quality as
  UD-Q4_K_XL and 1 GB smaller, at the same speed.
- Unsloth's UD-IQ3_XXS GGUF (11.7 GB): `unsloth/Inkling-2-Mini-GGUF:UD-IQ3_XXS`. More of its experts
  fit on an 8 GB card. It decodes as fast as UD-Q4_K_XL and agrees with the full model less often
  (86.7% top-1 against 93.1% on an agent prompt).

## Speed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/bench-dark.png">
  <img alt="Bucle against llama.cpp on one and two GTX 1080s: prompt processing 227 against 44.4 and 382 against 50.7 tokens/s, generation 16.6 against 10.4 and 26.8 against 6.0 tokens/s" src="docs/images/bench.png">
</picture>

Bucle 4ea878f on an i7-9700K with 64 GB of RAM, opencode's first 4,096 prompt tokens, then 128 greedy tokens,
mean of three runs, in tokens per second:

| GGUF | GPUs | Bucle prefill | Bucle decode | llama.cpp prefill | llama.cpp decode |
|---|---:|---:|---:|---:|---:|
| UD-Q4_K_XL | One GTX 1080 | 331 | 18.0 | | |
| UD-Q4_K_XL | Two GTX 1080s | 494 | 29.3 | | |
| IQ4_NL | One GTX 1080 | 227 | 16.6 | 44.4 | 10.4 |
| IQ4_NL | Two GTX 1080s | 382 | 26.8 | 50.7 | 6.0 |

llama.cpp is 07ba74b built for sm_61, driven through `llama-server` with the same token IDs, F16
K/V and flash attention, in each card count's fastest placement found (`--n-cpu-moe 20` on one
card; on two, the experts of layers 0-4 on GPU 0 and of 6 and 18-23 on GPU 1). It gets slower with
the second card. GPU 0 also drives the desktop (about 750 MiB here), which leaves fewer expert
slots: one-card decode was 21.9 tokens/s on IQ4_NL in the v0.1.3 runs, and the v0.1.3 build gives
the same 15 to 17 tokens/s as this one with today's desktop. The chart comes from `tools/compare/bench_chart.py`; details are in
`docs/milestone-5-report.md` and `docs/milestone-8-report.md`.

One chat request through each server, both on two GTX 1080s with the IQ4_NL GGUF: the first
8,331 characters of `docs/inkling-2-mini.md` (2,670 prompt tokens) and a question about them,
greedy, a cold prompt cache on both, reasoning effort `none`:

| | First token | Generation | Whole reply |
|---|---:|---:|---:|
| Bucle | 8.4 s | 33.2 tokens/s | 20.1 s (387 tokens) |
| llama.cpp | 56.4 s | 5.2 tokens/s | 117.8 s (321 tokens) |

## Install

Download a build from the [releases](https://github.com/acidtib/bucle/releases) page and unpack
it. The `x86_64-linux` build runs on any x86-64 CPU and picks its AVX2 kernels at run time. It
needs Linux with glibc 2.31 or newer and an NVIDIA driver for CUDA 12 (525 or
newer), and targets Pascal (GTX 10-series) and newer GPUs.

```sh
tar xzf bucle-v0.1.3-x86_64-linux.tar.gz
./bucle-v0.1.3-x86_64-linux/bucle serve unsloth/Inkling-2-Mini-GGUF
```

`serve` takes a GGUF path or a Hugging Face model, and downloads the model on first use:
`owner/repo` (the file `bucle plan` picks for this machine), `owner/repo:QUANT` (the root GGUF
ending in that quantization) or `owner/repo/path/file.gguf`. `--draft` takes the same forms and picks only
DSpark files (`--draft unsloth/Inkling-2-Mini-GGUF` is its Q8_0 drafter). `bucle pull MODEL`
(`bucle pull --draft MODEL` for a drafter) only downloads and prints the path.

`bucle plan owner/repo` reads only the header of each root GGUF in the repository and prints,
for the GPUs and RAM of this machine, how many experts each file keeps on each GPU, the expected
decode hit rate and speed, and the measured quality where we have it, then picks the file with
the lowest measured KL against Q8_0 among those within 20% of the fastest. Files whose expert
formats have no CUDA kernel, or that do not fit in RAM next to the GPU caches, are listed with
the reason. `bucle pull owner/repo` plans again and records the pick in the cache; `serve
owner/repo` uses the recorded pick, and plans when there is none. `--ram-gib` and `--gpu-mib`
plan for another machine. On two GTX 1080s and 64 GB it picks UD-Q4_K_M.

Models go into the standard Hugging Face cache (`~/.cache/huggingface/hub`; `HF_HUB_CACHE` or
`HF_HOME` move it), the one the `hf` CLI and llama.cpp's `-hf` use, so a model either of them
already fetched is not downloaded again. A download resumes where it stopped and is checked
against Hugging Face's SHA-256. With no connection, a cached model still starts. For a gated or
private repository, set `HF_TOKEN` or run `hf auth login`; `HF_ENDPOINT` points at a mirror.

A pushed `v*` tag builds and publishes a release (`.github/workflows/release.yml`).

## Build

With Rust and CUDA 12.x `nvcc`:

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release --features cuda
```

## Server

```sh
target/release/bucle serve Inkling-2-Mini-UD-Q4_K_XL.gguf --port 8080
```

The server speaks the OpenAI and Anthropic chat APIs on `127.0.0.1` with no
authentication. The model name is `inkling-2-mini`. OpenAI clients use
`http://127.0.0.1:8080/v1` and Anthropic clients use `http://127.0.0.1:8080`. Any API
key works. Tool calls come back as structured calls for the client to run. It handles
one request at a time. Earlier turns stay cached on the GPU, so a follow-up only
processes the new text. Use it from opencode or any other OpenAI or Anthropic client.

For opencode, add this to `opencode.json`:

```json
{
  "provider": {
    "bucle": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Bucle",
      "options": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "local" },
      "models": { "inkling-2-mini": { "name": "Inkling 2 Mini", "limit": { "context": 131072, "output": 32768 } } }
    }
  },
  "model": "bucle/inkling-2-mini"
}
```

`limit.context` is when opencode compacts the conversation. Keep it at or below the context limit
`bucle serve` prints at startup. Longer conversations work, but attention and expert cache room
cost more per token as they grow. `limit.output` caps each reply, reasoning included; a low cap
can cut a tool call short.

opencode 2.4's system prompt and tools are about 11,800 tokens. Bucle processes them in about
25 s on two GTX 1080s the first time. Later turns reuse the cache and take a few seconds. The
first time a system prompt and tool list are processed, their state is saved to disk, so a new
conversation, another client or a restarted server loads it in about 0.3 s instead. opencode
puts the working directory in its system prompt, so each project folder is saved once.

## Options

The server plans the context limit from available VRAM and host RAM, up to
the model's limit of 1,048,576 tokens. 262,144 tokens fit in VRAM on two GTX 1080s with the
default F16 K/V (decode at 13.4 tokens/s with the context full), or on one card with
`--kv-format q4_0` or `q6_g`. With 64 GB of RAM, two cards plan the full 1,048,576 tokens with
85 of 128 pages in host RAM. Full-attention K/V starts with at most 8,192 tokens on GPU 0.
As the conversation grows, GPUs give back expert slots for new pages, with
placement balanced by GPU memory bandwidth. Once no GPU can fit the next page,
it goes into pinned host RAM. Host pages take priority over the optional pinned
expert mirror, but leave room for the model mapping and other buffers. The CPU
computes attention over its pages, which is slower than GPU attention and can
change logits by rounding. Sliding-window rings stay fixed on GPU 0. Startup
prints the context limit, planned GPU and host page counts, initial K/V capacity,
and expert pool. One-shot commands such as `bench`, `logits`, and `decode` use the
same pool planner.

- `--context N` sets the context limit, including generated tokens.
- `--expert-cache-mib N` sets GPU 0's expert budget at the context limit. 0 disables
  expert caching on every GPU without changing K/V placement.
- `--draft dspark.gguf` turns on DSpark speculative decoding.
- `--kv-format q8_0` stores K/V in 8 bits for about 1.9 times the context. Opt-in `--kv-format q4_0` uses rotated 4-bit K/V for full attention (9 KiB per token, 2.25 GiB at 262,144 tokens for Inkling 2 Mini) and keeps sliding windows in F16.
- Opt-in `--kv-format q6_g` uses rotated 6-bit Gaussian K/V for full attention (12.5 KiB per token, 3.125 GiB at 262,144 tokens for Inkling 2 Mini, about 74% of Q8_0 full-attention K/V bytes) and keeps sliding windows in F16.
- `--attn-format q5_0` stores attention weights in 5 bits. It frees 230 MiB for experts and
  decodes 4% faster on one card, but it changes the output and is slower on two cards.
- `--prefill-activations` sets the activation precision for prompt processing. The default
  `q8_0` uses 8-bit activations: 30% faster on one card and 22% on two, at 98.8% top-1
  agreement with full precision. `f32` keeps full precision.
- `--tail-skip N` skips some low-ranked experts for faster decode. It changes the output
  slightly.
- `--loopcd W` turns on LoopCD-Hidden (arXiv 2610.02185): the coda reads the last loop pass's
  states contrasted with the first pass's. The paper uses 0.3 for generation. It costs no measurable
  speed and changes the output; its effect on task quality is not measured yet.
- `--prefix-cache-dir DIR` moves the saved system and tools prefixes from
  `~/.cache/bucle/prefix` (`$XDG_CACHE_HOME/bucle/prefix`, `%LOCALAPPDATA%\bucle\prefix` on
  Windows). `--prefix-cache-mib N` caps their disk space (8192 by default; opencode's prompt
  takes 747 MiB with F16 K/V), removing the least recently used first. `--no-prefix-cache`
  turns them off. A saved prefix is used only with the same model, drafter, bucle build and
  formats, and gives the same logits as prefilling it.

Generation is greedy by default.

## Pools

On the owner machine, run `bucle pool create` (or pass `--addr HOST:PORT` to
advertise a specific LAN address), then keep `bucle pool serve` running. In
another shell, use `bucle pool token` to issue a one-use token valid for one hour
by default. On the second machine, run `bucle pool join TOKEN`.

`bucle pool status` lists the members and their devices. On the owner machine,
use `bucle pool rename NODE NAME` or `bucle pool revoke NODE`, with a member
name or a unique node ID prefix. A revoked node's next status request is refused.
The pool connection carries only enrollment and membership. Every message is
authenticated, but nothing is encrypted yet (#67), so use it on a trusted LAN.

## Layout

- `crates/bucle-engine` loads the model, runs the CPU reference and the CUDA backend.
- `crates/bucle-tokens` renders prompts, tokenizes, samples and streams text.
- `crates/bucle-cli` builds the `bucle` command and the server.
- `crates/bucle-pool` holds node identity, the owner-signed pool membership and join tokens.

## Docs

- `AGENTS.md` has the rules for contributors and coding agents.
- `docs/mission.md` has the goals and the current status.
- `docs/inkling-2-mini.md` is the architecture spec.
- `docs/milestone-*-report.md` records what each milestone changed and measured.
- `tools/compare/README.md` has the correctness checks and benchmarks.
- Open work is in GitHub issues on `acidtib/bucle`.

## License

MIT. See `LICENSE`.
