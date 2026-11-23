# Bucle

Bucle is an inference engine for looped transformers, written in Rust. The first
supported model is Inkling 2 Mini.

## Goal

Run looped transformers well on old and cheap hardware, so people without new GPUs
are not left out. Concretely:

- Run as fast as possible on Pascal GTX 1080s (8 GB, no tensor cores, no fast FP16 or
  FP8/FP4 math) plus ordinary system RAM. The reference machine is one GTX 1080 with
  64 GB of RAM; a second GTX 1080 can be added as expert cache.
- Check every change against a reference: llama.cpp on the same GGUF, or Bucle's own
  CPU oracle. Plausible text is not verification.
- Beat llama.cpp on the same hardware and the same weights.

The core design rule: store weights by physical layer, store inference state by layer
visit. The loop shape comes from the model config, never hard-coded.

## How it runs Inkling 2 Mini

The dense weights (attention, AttnRes mix, routers) live on GPU 0. The routed experts
(128 per layer, 8 chosen per token) are too big for VRAM, so they stay memory-mapped
from the model files in RAM (they appear as page cache, not process memory). Hot
experts are cached in VRAM on one or two GPUs and computed there; the rest are
computed on the CPU from RAM. Results merge in route order, so outputs do not depend
on which device computed a route.

Supported files:

- **Unsloth's 4-bit GGUFs** (`unsloth/Inkling-2-Mini-GGUF`, the files under
  `Mainline_Support/`, for example `UD-Q4_K_XL`, 17.6 GB): Q8_0 dense weights, the
  official NVFP4 experts in layers 0-19 and Q8_0 experts in layers 20-23. Bucle reads
  them directly; the NVFP4 experts decode bit for bit like the official checkpoint.
- **ggml-org's Q8_0 GGUF** (27.8 GB), optionally with the official checkpoint's native
  NVFP4/MXFP8 experts in place of its Q8_0 experts (`convert-experts`, see
  `tools/compare/README.md`).

Other GGUF quantizations (IQ4_NL, k-quants) are not supported yet
([#9](https://github.com/acidtib/bucle/issues/9)).

## Where it stands

Two GTX 1080s (PCIe 3.0 x8 each), i7-9700K, 4 GiB of expert cache on GPU 0 and 7 GiB
on GPU 1, tokens per second, against llama.cpp's best placement on the same file
(`docs/milestone-4-report.md`):

| File | Workload | Bucle | llama.cpp |
|---|---|---:|---:|
| Unsloth UD-Q4_K_XL (17.6 GB) | Chat decode | 23.26 | 15.54 |
| | Prose prefill (2,000 tokens) | 62.65 | 77.53 |
| ggml-org Q8_0 (27.8 GB) | Chat decode | 16.6 | 8.63 |
| | Prose prefill | 50.40 | 41.14 |
| | Decode after 2,000 tokens | 11.94 | 7.46 |

## Build and run

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release --features cuda
target/release/bucle bench MODEL.gguf --device cuda --expert-cache-mib 4096 \
  --second-gpu-cache-mib 7168 --tokens 1 2 3
```

`bucle --help` lists the commands (`logits`, `decode`, `trace`, `bench`,
`convert-experts`). Correctness gates and benchmarks are in `tools/compare/README.md`.

## Docs

- `AGENTS.md`: rules for contributors and coding agents.
- `docs/inkling-2-mini.md`: the architecture spec.
- `docs/milestone-*-report.md`: what each milestone changed and measured.
- `docs/two-gpu-plan.md`: the second-GPU expert cache.
