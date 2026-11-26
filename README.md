# Bucle

Bucle is an inference engine for looped transformers, written in Rust. The first
supported model is Inkling 2 Mini.

## Goal

Run looped transformers well on old and cheap hardware, so people without new GPUs
are not left out. Concretely:

- Run as fast as possible on Pascal GTX 1080s (8 GB, no tensor cores, no fast FP16 or
  FP8/FP4 math) plus ordinary system RAM. The reference machine is one GTX 1080 with
  64 GB of RAM; every additional GPU is used as expert cache automatically.
- Check every change against a reference: llama.cpp on the same GGUF, or Bucle's own
  CPU oracle. Plausible text is not verification.
- Beat llama.cpp on the same hardware and the same weights.

The core design rule: store weights by physical layer, store inference state by layer
visit. The loop shape comes from the model config, never hard-coded.

## How it runs Inkling 2 Mini

The dense weights (attention, AttnRes mix, routers) live on GPU 0. The routed experts
(128 per layer, 8 chosen per token) are too big for VRAM, so they stay memory-mapped
from the model file in RAM (they appear as page cache, not process memory). Hot
experts are cached in VRAM on every visible GPU and computed there; the rest are
computed on the CPU from RAM by a pool of spinning worker threads. Results merge in
route order. With the expert cache off, outputs are bit-identical however the work is
split; with it on, a route computed on the GPU instead of the CPU can round differently.

Cache uploads come from a pinned copy of the cached experts, already repacked for the
GPU kernels (about 15 GB for UD-Q4_K_XL). K/V is stored in FP16 by default.

Supported files:

- **Unsloth's 4-bit GGUFs** (`unsloth/Inkling-2-Mini-GGUF`, the files under
  `Mainline_Support/`, for example `UD-Q4_K_XL`, 17.6 GB): Q8_0 dense weights, the
  official NVFP4 experts in layers 0-19 and Q8_0 experts in layers 20-23. Bucle reads
  them directly; the NVFP4 experts decode bit for bit like the official checkpoint.
- **ggml-org's Q8_0 GGUF** (27.8 GB), optionally with the official checkpoint's native
  NVFP4/MXFP8 experts in place of its Q8_0 experts (`convert-experts`, see
  `tools/compare/README.md`).

Other GGUF quantizations are not supported yet. ggml-org's IQ4_NL GGUF is in progress
([#42](https://github.com/acidtib/bucle/issues/42)).

## Where it stands

Reference machine: i7-9700K, 64 GB of RAM, GTX 1080s on PCIe 3.0 x8. UD-Q4_K_XL,
opencode's first 4,096 prompt tokens then 128 greedy decode steps, tokens per second,
default settings (`docs/milestone-8-report.md`):

| GPUs | Prefill | Decode |
|---:|---:|---:|
| 1 GTX 1080 | 142 | 22.0 |
| 2 GTX 1080 | 199 | 31.8 |

On one card the automatic context is 43,008 tokens. The last head-to-head with
llama.cpp's best placement on the same file and two cards (`docs/milestone-4-report.md`)
measured chat decode at 31.9 tokens/s against 15.3, and prose prefill at 205 against
76.4. That comparison used a different workload from the table above.

Chat, serve, prefix reuse across turns and DSpark were checked end to end against
plain greedy decode, and tool calls against llama-server, on one and two cards
(`docs/milestone-5-report.md`).

## Build and run

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release --features cuda
target/release/bucle bench MODEL.gguf --device cuda --tokens 1,2,3 --steps 32
```

`bucle --help` lists the commands. Correctness gates and benchmarks are in
`tools/compare/README.md`.

## Chat and API server

Use the CUDA build above and the `Inkling-2-Mini-UD-Q4_K_XL.gguf` from
Unsloth's `Mainline_Support` directory:

```sh
target/release/bucle chat MODEL.gguf --reasoning-effort low
target/release/bucle serve MODEL.gguf --port 8080
```

Chat opens a TUI on an interactive terminal, with session totals on the right
and token rate, token count, and time to first visible text under each reply.
Session input counts newly processed prompt tokens, not cached tokens counted
again. Output includes reasoning and control tokens.
When the model emits reasoning, click its `Thinking` row to expand or collapse
it, or press Ctrl+T to toggle the most recent thinking block.
Press Shift+Enter to insert a newline (or Ctrl+J if your terminal does not
distinguish it), Esc to stop decoding, and Ctrl+C to exit. Scroll the transcript
with the mouse wheel or Page Up and Page Down. Use `--plain` for the line-based interface, which
is also used automatically with pipes. The right column hides automatically
below 78 columns. Chat keeps the previous turns on the GPU.

Both commands default to greedy generation. Add `--draft FILE.gguf` to use
DSpark with greedy generation. The context is sized from the first GPU's total VRAM
after a desktop reserve, the engine and a minimum expert cache: 43,008 tokens on a GTX 1080 with FP16 K/V, the same at
every launch. GPU 0's expert cache then takes the free VRAM left after the engine and
the context rows, so desktop use shrinks the cache rather than the context; every
other visible GPU joins with the VRAM it has free. Startup prints the chosen context
and pool. Override them with `--context` and `--expert-cache-mib` (GPU 0's budget; 0
keeps every expert on the CPU).

Opt-in trade-offs, measured in `docs/milestone-8-report.md`: `--kv-format q8_0` stores
K/V as Q8_0 for about 1.9x the context, and `--tail-skip N` skips low-ranked experts
that missed every GPU (faster decode, slightly lossy).

The server listens on `127.0.0.1` only, without authentication. Use model
`inkling-2-mini`. For OpenAI clients, set the base URL to
`http://127.0.0.1:8080/v1`; for Anthropic clients, use `http://127.0.0.1:8080`.
An SDK that requires an API key can use `local`. Both chat APIs support
streaming and non-streaming replies. This is a text-only server and processes
one request at a time. Declared tools come back as structured calls (OpenAI
`tool_calls`, Anthropic `tool_use`); the client runs them and sends the
results back.

Agent clients need a long context: opencode's system prompt and tool schemas
take about 8,500 tokens before the first message. The automatic context covers
that on a GTX 1080; check the size printed at startup. To use it from opencode, add a
provider to the project's `opencode.json`:

```json
{
  "provider": {
    "bucle": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Bucle",
      "options": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "local" },
      "models": { "inkling-2-mini": { "name": "Inkling 2 Mini", "limit": { "context": 16384, "output": 2048 } } }
    }
  },
  "model": "bucle/inkling-2-mini"
}
```

Keep `limit.context` at or below the context the server prints at startup
(also reported as `max_model_len` by `/v1/models`). The first turn
prefills the whole prompt (about 67 s on one GTX 1080 and 43 s on two); later
turns reuse it and take a few seconds.

## Workspace layout

- [`bucle-engine`](crates/bucle-engine): model weights, the visit schedule, and
  per-visit inference state. It provides the CPU reference and optional CUDA backend.
- [`bucle-tokens`](crates/bucle-tokens): prompt rendering, tokenization, sampling,
  and streaming decode. It does not depend on the engine or CUDA.
- [`bucle-cli`](crates/bucle-cli): builds the `bucle` command and owns startup,
  generation sessions, terminal chat, and the HTTP API.

Use `bucle-<role>` for Cargo packages and matching directories, and
`bucle_<role>` for Rust imports. Add a package only when it needs an independent
consumer, build configuration, or release artifact. Otherwise use a module.

## Docs

- `AGENTS.md`: rules for contributors and coding agents.
- `docs/mission.md`: goals and where the project stands.
- `docs/inkling-2-mini.md`: the architecture spec.
- `tools/compare/README.md`: correctness gates and benchmarks.
- `docs/milestone-*-report.md`: what each milestone changed and measured.
- GitHub issues on `acidtib/bucle`: planned and open work, grouped by milestone.
