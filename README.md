# Bucle

Bucle is an inference engine for looped transformers, written in Rust. It is made for Pascal
GPUs and other older or lower-end cards. The first model it supports is Inkling 2 Mini.

One 8 GB card is enough: experts that do not fit on the GPU run from system RAM, and a second
GPU joins automatically. Pascal has no tensor cores and no fast FP16, so Bucle computes in FP32.

So far it has only been run on GTX 1080s (sm_61). Builds carry kernels for every Pascal GPU
(sm_60, sm_61, sm_62) plus PTX that newer cards compile at startup; those cards are untested. All
numbers below are from two GTX 1080s and 64 GB of RAM.

## Quick start

Download a build from [releases](https://github.com/acidtib/bucle/releases). It needs Linux
with glibc 2.31 or newer and an NVIDIA driver for CUDA 12 (525 or newer).

```sh
tar xzf bucle-v0.1.3-x86_64-linux.tar.gz
./bucle-v0.1.3-x86_64-linux/bucle serve unsloth/Inkling-2-Mini-GGUF
```

`serve` downloads the model on first use into the Hugging Face cache (`~/.cache/huggingface/hub`)
and then serves the OpenAI and Anthropic chat APIs on `127.0.0.1:8080`.

### Check your GPU

Run `bucle doctor MODEL 2>&1` with the same model you use for `serve`. It reports the CUDA
driver, detected GPUs, kernel choices and server memory plan, then checks logits against the CPU
and tests repeatable decode on each visible GPU and the full pool. Paste the report into an issue
if a check fails; the command exits nonzero on failure.

## Which GGUF

`bucle plan unsloth/Inkling-2-Mini-GGUF` reads each file's header and picks one for your GPUs and
RAM: the lowest measured KL against Q8_0 among files within 20% of the fastest. `serve owner/repo`
and `pull owner/repo` use that pick. On two GTX 1080s and 64 GB it picks UD-Q4_K_M.

| File | Size | Notes |
|---|---:|---|
| `unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M` | 16.6 GB | Planner's pick here |
| `unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_XL` | 17.6 GB | Slightly slower, slightly higher KL |
| `ggml-org/Inkling-2-Mini-GGUF:IQ4_NL` | 17.6 GB | |
| `unsloth/Inkling-2-Mini-GGUF:UD-IQ3_XXS` | 11.7 GB | More experts fit on 8 GB, lower quality |
| `ggml-org/Inkling-2-Mini-GGUF:Q8_0` | 27.8 GB | Reference quality, slow on one card |

You can also pass a local path or `owner/repo/path/file.gguf`.

## Speed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/bench-dark.png">
  <img alt="Bucle against llama.cpp on one and two GTX 1080s: prompt processing 227 against 44.4 and 382 against 50.7 tokens/s, generation 16.6 against 10.4 and 26.8 against 6.0 tokens/s" src=".github/bench.png">
</picture>

Opencode's first 4,096 prompt tokens, then 128 greedy tokens, tokens/s (Bucle 4ea878f, i7-9700K):

| GGUF | GPUs | Bucle prefill | Bucle decode | llama.cpp prefill | llama.cpp decode |
|---|---|---:|---:|---:|---:|
| UD-Q4_K_XL | One GTX 1080 | 331 | 18.0 | | |
| UD-Q4_K_XL | Two GTX 1080s | 494 | 29.3 | | |
| IQ4_NL | One GTX 1080 | 227 | 16.6 | 44.4 | 10.4 |
| IQ4_NL | Two GTX 1080s | 382 | 26.8 | 50.7 | 6.0 |

llama.cpp 07ba74b, built for sm_61, run through `llama-server` with the same tokens, F16 K/V and
flash attention, in its fastest expert placement for each card count.

## Using it from opencode

Add to `opencode.json`:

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

Keep `limit.context` at or below the context limit `bucle serve` prints at startup. The server
handles one request at a time, has no authentication, and any API key works. Earlier turns stay
cached, and a system prompt and tool list are saved to disk the first time, so a new conversation
loads them in about 0.3 s instead of reprocessing about 11,800 tokens.

## Options

The context limit is planned from VRAM and RAM, up to the model's 1,048,576 tokens. When GPU
memory runs out, K/V pages move to pinned host RAM.

- `--context N`: context limit, including generated tokens.
- `--expert-cache-mib N`: GPU 0's expert budget. 0 turns the GPU expert cache off.
- `--kv-format q8_0 | q4_0 | q6_g`: smaller K/V for longer context. Lossy and opt-in.
- `--attn-format q5_0`: 5-bit attention weights. Lossy, a little faster on one card.
- `--prefill-activations f32`: full-precision prompt processing. The default `q8_0` is faster
  (98.8% top-1 agreement with f32).
- `--draft MODEL`: DSpark speculative decoding.
- `--tail-skip N`: skip low-ranked experts in decode. Lossy.
- `--no-prefix-cache`, `--prefix-cache-dir DIR`, `--prefix-cache-mib N`: saved prompt prefixes.

Generation is greedy by default.

## Pools

Pools join several machines into one. Remote expert compute is not done yet (#69); today a pool
handles membership and links.

- Owner: `bucle pool create`, then keep `bucle pool serve` running. `bucle pool token` issues a
  one-use join token.
- Other machines: `bucle pool join TOKEN`, then `bucle pool node` to keep links up.
- `bucle pool status`, `bucle pool rename`, `bucle pool revoke` on the owner.

Links between nodes are QUIC, encrypted and authenticated by each node's key against the signed
membership. The join exchange is authenticated but not encrypted, so join on a trusted LAN.

## Build

With Rust and CUDA 12.x `nvcc` (CUDA 13 cannot build for Pascal):

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release --features cuda
```

The build fails on any CUDA other than 12.x. To build fewer targets, for example only your own
card, set `BUCLE_CUDA_TARGETS` (default `sm_60,sm_61,sm_62,compute_61`).

## Docs

- `AGENTS.md`: rules for contributors and coding agents.
- [CONTRIBUTING.md](CONTRIBUTING.md): how to build and what a pull request must pass.
- `tools/compare/README.md`: correctness checks and benchmarks.
- Open work: GitHub issues on `acidtib/bucle`.

## License

MIT. See `LICENSE`.
