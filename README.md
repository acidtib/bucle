<div align="center">

# Bucle

**Run looped transformers on old GPUs.**

[![CI](https://github.com/acidtib/bucle/actions/workflows/ci.yml/badge.svg)](https://github.com/acidtib/bucle/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/acidtib/bucle)](https://github.com/acidtib/bucle/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

[Quick start](#quick-start) · [Speed](#speed) · [Models](#models) · [Commands](#commands) · [Build](#build) · [Report your GPU](https://github.com/acidtib/bucle/issues/new?template=12_gpu_report.yml)

</div>

Bucle is an inference engine for looped models, written in Rust and CUDA. Right now it runs
Inkling 2 Mini, a 24-layer MoE whose middle 12 layers run three times per token. It's built for
Pascal cards with no tensor cores and no fast FP16, like the GTX 1080 and Tesla P40.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/bench-dark.png">
  <img alt="Bucle against llama.cpp on one and two GTX 1080s: prompt processing 227 against 44.4 and 382 against 50.7 tokens/s, generation 16.6 against 10.4 and 26.8 against 6.0 tokens/s" src=".github/bench.png">
</picture>

- Weights are stored once per layer and K/V once per layer visit, so the 48 visits per token only
  cost 24 layers of weights.
- Experts go where they fit: hot ones on every GPU, the rest from RAM, all computing at once.
- Context goes up to the model's 1M tokens. K/V spills to host RAM when VRAM runs out.
- OpenAI and Anthropic APIs, so opencode and other agents work out of the box.
- Every forward-pass change is checked against an FP32 CPU reference and llama.cpp on the same
  GGUF.

> [!NOTE]
> Builds have kernels for all Pascal GPUs (compute capability 6.0, 6.1 and 6.2) and PTX for newer
> cards, but only GTX 1080s have run it so far. If you try another card,
> [tell us how it went](https://github.com/acidtib/bucle/issues/new?template=12_gpu_report.yml).

## Quick start

Linux, glibc 2.31 or newer, NVIDIA driver 525 or newer. Grab a build from
[releases](https://github.com/acidtib/bucle/releases):

```sh
tar xzf bucle-*-x86_64-linux.tar.gz
cd bucle-*-x86_64-linux
./bucle serve unsloth/Inkling-2-Mini-GGUF
```

The first run picks a GGUF for your GPUs and RAM and downloads it into the Hugging Face cache. The
server listens on `127.0.0.1:8080`.

If anything looks off, run `./bucle doctor unsloth/Inkling-2-Mini-GGUF` and paste the output into
an issue.

## Speed

Same 2,670-token question to both servers, two GTX 1080s, IQ4_NL, greedy:

| | Bucle | llama.cpp |
|---|---:|---:|
| First token | 8.4 s | 56.4 s |
| Generation | 33.2 tok/s | 5.2 tok/s |
| Done | 20 s | 1 min 58 s |

Opencode's first 4,096 prompt tokens, then 128 greedy tokens, same IQ4_NL file on both:

| GPUs | Bucle prefill | Bucle decode | llama.cpp prefill | llama.cpp decode |
|---|---:|---:|---:|---:|
| 1x GTX 1080 | 227 | 16.6 | 44.4 | 10.4 |
| 2x GTX 1080 | 382 | 26.8 | 50.7 | 6.0 |

llama.cpp 07ba74b built for sm_61, through `llama-server` with F16 K/V, flash attention and its
fastest expert placement for each card count. i7-9700K, 64 GB RAM.

Long context works but gets slower. At 262,144 tokens on two cards it still decodes at 13.4 tok/s.

## Models

`serve` and `pull` pick a file for you when you give them a repo. `bucle plan` shows the pick.
Decode is opencode's 8,451-token prompt then 128 tokens. Quality is against Q8_0 over prose, code
and agent text.

| File | Size | Decode 1x 1080 | Decode 2x 1080 | Top-1 vs Q8_0 | Mean KL | |
|---|---:|---:|---:|---:|---:|---|
| `unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M` | 16.6 GB | 19.0 | 29.7 | 96.8% | 0.041 | best overall |
| `unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_XL` | 17.6 GB | 18.1 | 27.4 | 96.7% | 0.045 | |
| `ggml-org/Inkling-2-Mini-GGUF:IQ4_NL` | 17.6 GB | 19.1 | 29.0 | 95.2% | 0.070 | |
| `unsloth/Inkling-2-Mini-GGUF:UD-IQ3_XXS` | 11.7 GB | 20.9 | 28.4 | 92.0% | 0.104 | less RAM |
| `ggml-org/Inkling-2-Mini-GGUF:Q8_0` | 27.8 GB | 4.7 | 18.5 | reference | | needs lots of RAM |

You can also pass a local path or `owner/repo/path/file.gguf`.

## Commands

| Command | What it does |
|---|---|
| `bucle serve MODEL` | OpenAI and Anthropic chat API on `127.0.0.1:8080` |
| `bucle doctor MODEL` | lists your GPUs and memory plan, checks every GPU against the CPU |
| `bucle plan REPO` | picks the GGUF that fits your GPUs and RAM best |
| `bucle pull MODEL` | downloads a GGUF into the Hugging Face cache |
| `bucle bench MODEL --tokens-file FILE` | prefill and decode speed on a prompt |
| `bucle pool ...` | sets up a pool of machines (early, see below) |

`MODEL` is a repo (`unsloth/Inkling-2-Mini-GGUF`), a repo and quant
(`unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M`), a file in a repo or a local path. `bucle COMMAND --help`
lists every flag.

<details>
<summary><code>serve</code> flags</summary>

Context is planned from your VRAM and RAM. Generation is greedy by default.

| Flag | |
|---|---|
| `--context N` | context limit, including generated tokens |
| `--expert-cache-mib N` | GPU 0 expert budget, 0 turns the GPU expert cache off |
| `--kv-format q8_0\|q4_0\|q6_g` | smaller K/V for longer context, lossy |
| `--attn-format q5_0` | 5-bit attention weights, lossy, a little faster on one card |
| `--prefill-activations f32` | full precision prompt processing, the default `q8_0` is faster (98.8% top-1 against f32) |
| `--draft MODEL` | DSpark speculative decoding |
| `--tail-skip N` | skip low-ranked experts in decode, lossy |
| `--no-prefix-cache`, `--prefix-cache-dir DIR`, `--prefix-cache-mib N` | saved prompt prefixes |

</details>

<details>
<summary><code>pool</code> commands</summary>

Pools join several machines into one. Right now a pool only handles membership and links. Remote
expert compute is [#69](https://github.com/acidtib/bucle/issues/69).

Set it up once, then run `bucle serve` on every machine as usual. On the owner, `serve` also
answers joins, and on every member it keeps the links to the others up.

| Command | Run on | What it does |
|---|---|---|
| `bucle pool create` | owner | makes a pool with this machine as owner |
| `bucle pool token` | owner | prints a one-use join token |
| `bucle pool join TOKEN` | other machine | joins the pool, while `serve` runs on the owner |
| `bucle pool status` | any | members and their devices |
| `bucle pool rename NODE NAME`, `bucle pool revoke NODE` | owner | rename or remove a member or token |

`serve` takes `--pool-listen ADDR` (default `0.0.0.0:7741`), `--pool-advertise IP` and
`--no-mdns` for the links.

Links are QUIC, encrypted and checked against each node's key. The join itself is authenticated but
not encrypted, so join on a LAN you trust.

</details>

<details>
<summary>Developer commands</summary>

| Command | What it does |
|---|---|
| `bucle logits MODEL --tokens ...` | one logit row per input token |
| `bucle decode MODEL --tokens ... --steps N` | prefill, then one logit row per decode step |
| `bucle trace MODEL --tokens ...` | hidden state per token and per layer visit |
| `bucle convert-experts MODEL CHECKPOINT OUT` | converts the native checkpoint's NVFP4/MXFP8 experts into a sidecar for `--experts` |
| `bucle expert-rows MODEL --layer L --expert E --matrix M` | dumps decoded expert rows to check a conversion |

These feed the comparison scripts in [tools/compare](tools/compare/README.md).

</details>

## Use it with opencode

<details>
<summary><code>opencode.json</code></summary>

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

</details>

Keep `limit.context` at or below the context limit `bucle serve` prints when it starts. The system
prompt and tools are saved to disk the first time, so a new session loads them in about 0.3 s
instead of reprocessing around 11,800 tokens.

> [!IMPORTANT]
> The server handles one request at a time and has no authentication. Any API key works. Keep it
> on localhost or a network you trust.

## Build

Rust and CUDA 12.x. CUDA 13 dropped Pascal, so it won't work.

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release --features cuda
```

Set `BUCLE_CUDA_TARGETS` to build fewer targets, like only your own card. The default is
`sm_60,sm_61,sm_62,compute_61`.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md). Open work is in the
[issues](https://github.com/acidtib/bucle/issues).

## License

MIT
