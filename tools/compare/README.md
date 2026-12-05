# Compare and measure

## Everyday checks

Run these from the workspace root after
`RUSTFLAGS="-C target-cpu=native" cargo build --release --features cuda`.

- `tools/compare/gates.sh MODEL ORACLE_DIR OUT [CASE ...]`: pinned CUDA gates against the FP32 CPU
  oracle with the expert cache off, on with two cards and on with one card. Default cases are
  short, second, trace and decode. Oracle dumps are reused only when their manifest matches the
  binary, model, experts and command; otherwise they are regenerated (about four minutes). With
  `wrap`, it also runs a CUDA test whose sliding ring physically wraps through prefill, decode,
  verify and rewind, compared bit for bit with a ring that never wraps (about ten minutes on one
  card). Exits nonzero on a failed gate.
- `tools/compare/bench.sh ROUNDS MODEL [BUCLE ...]`: the opencode prompt (8,451 tokens) with 128
  decode steps, one card then two, alternating the binaries given. Each invocation gives every
  binary that supports `--device-costs-file` one shared temporary cost profile, removed on exit,
  so all builds in a run plan with the same costs. Exits nonzero when a run fails
  or prints no prefill or decode line. The prompt IDs default to
  `compare-output/bench/opencode.ids` (a local recording, not committed because it holds local
  paths); set `BENCH_IDS` to use another file.
- `tools/compare/quality.sh REFERENCE_GGUF OUT GGUF ...`: mean KL and top-1 agreement of each GGUF
  against the reference on 2,000 teacher-forced tokens of prose, code and agent text, with F32
  prefill activations so only the weights differ. The agent text defaults to
  `compare-output/m78/agent.txt` (local); set `AGENT_TEXT` to use another file. Exits nonzero
  when any run or comparison fails, and never prints a result left over from an earlier run.
- `tools/compare/run_tasks.py MODEL OUT [--config NAME=FLAGS ...] [--set code|agent|all]`: pass
  rates on tasks, for options that change the output (`--loopcd`, `--tail-skip`, K/V formats,
  quants), where KL cannot say whether answers got better or worse. Each config starts its own
  `bucle serve` with those flags. The code set (`tasks/code_tasks.py`, 41 problems written for
  Bucle, no download) asks for one function or class at temperature 0 and runs hidden tests on
  the reply. The agent set (`tasks/agent_tasks.py`, 16 tasks) writes each small repository into a
  fixed directory named `bucle-task-<id>` under the system temp directory, recreated before every
  run so the path in the agent prompt stays the same, runs `opencode run` against the server, and
  checks the end state, failing a task whose protected files changed. Replies and transcripts land
  in `OUT/NAME.jsonl`. Greedy
  replies from `serve` vary between runs ([#108](https://github.com/acidtib/bucle/issues/108)),
  so run the baseline twice and read differences smaller than its run-to-run spread as noise.

- `tools/compare/route_table.py ROUTES --visits 48 --top 8 --experts 128 --decode N OUT`: turns a
  `--dump-routes` file into the per-visit expert histogram `bucle plan` reads
  (`crates/bucle-cli/src/plan_routes.txt`, recorded from the opencode prompt plus 128 decode steps
  on the Q8_0 GGUF).

When a change should not alter numerics, compare the new dumps with `cmp` against the previous
build's instead of rerunning the oracle.

## Compare the CPU reference

Build Bucle and the external llama.cpp checkout, then run the harness from the
workspace root:

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release
cmake -S /path/to/llama.cpp -B /path/to/llama-build \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build /path/to/llama-build --target llama -j8
python3 tools/compare/compare.py compare-output/Inkling-2-Mini-Q8_0.gguf \
  --llama-source /path/to/llama.cpp --llama-build /path/to/llama-build
```

Use `ggml-org/Inkling-2-Mini-GGUF:Q8_0`, Python 3 with NumPy, and a C++20
compiler. The pinned llama.cpp revision used for the report is
`225a5345bbb0e0c70859af5441ba922beb666fcf`. Only the independent dump helper
links to llama.cpp. It requests FP32 K/V and disables flash attention.
The GGUF is 27.8 GB; store it under `compare-output/` along with the dumps.

The default cases are two short prompts, a 1,104-token prompt, 16 greedy
steps, and a 48-visit trace. Run `--cases short trace` for a faster check.
The long case writes about 1.8 GB of logits and runs the full CPU forward
pass at every position. The two engines run sequentially for that case, so
expect several minutes per engine on a desktop CPU. Output and subprocess
logs go under `compare-output/` by default.

The Q8_0 CPU kernels in llama.cpp can round the activation operand to Q8_0
even with FP32 K/V and FP32 accumulation. Bucle does not round that operand.
The harness reports observed differences and still fails on any argmax
mismatch; it does not treat quantization as an exemption.

For a separate diagnostic, apply `llama-fp32-activations.patch` to a second
checkout of the pinned revision. Build it with `-DGGML_LLAMAFILE=OFF` in
addition to the flags above, and run the same harness against that second
build with `GGML_CPU_TILED_MM=0`. The patch keeps llama.cpp's graph and
cache code intact and changes its Q8_0 dot products to take FP32 inputs.
It also routes NVFP4 and BF16 weights through FP32 dot products: stock llama.cpp
rounds their activations to Q8_0 and BF16, which matters for Unsloth's GGUFs (NVFP4
experts, BF16 small projections). This diagnostic does not replace the stock
comparison.

For decode, Bucle chooses the generated tokens. The harness passes those
same IDs to llama.cpp one at a time after prefill. It checks the next-token
argmax at each position and compares cached Bucle logits with a fresh causal
prefill of the full sequence. The trace harness maps llama.cpp's `l_out-<slot>`
tensors into execution order before comparing. Logit relative error uses
`max(abs(reference), 1e-6)` as denominator; trace relative error uses the L2 norm
of the reference activations, across all prompt positions at each visit.

`llama_route_probs.cpp` dumps llama.cpp's MoE selection scores
(`ffn_moe_probs_biased`, 128 FP32 values) for every token and visit, in
execution order, as `[tokens, 48, 128]` little-endian FP32. Build it like the
dump helper and run it with the `trace` command. A small gap between the 8th
and 9th score marks a routing near-tie, where a tiny numeric difference can
change the selected experts.

## GGML CPU dequantization fixtures

`ggml_dequant.c` uses the reference `to_float` functions in `libggml-base`.
Use the llama.cpp checkout at `671b25ad2d9df945af67d59d0131d5ad65bfd0ff`
with the CPU shared-library build. From the workspace root:

```sh
cc -std=c11 -O2 -Wall -Wextra -Werror -Icompare-output/llama.cpp/ggml/include \
  tools/compare/ggml_dequant.c -Lcompare-output/llama-cpu-build/bin \
  -Wl,-rpath,"$PWD/compare-output/llama-cpu-build/bin" -lggml-base \
  -o compare-output/ggml_dequant
compare-output/ggml_dequant crates/bucle-engine/tests/fixtures/ggml-dequant
cargo test -p bucle-engine ggml_dequant
```

Each fixture stores 1,024 deterministic values as packed blocks: four 256-value
blocks for the K-quant and IQ formats, 16 Q2_0 blocks and 32 MXFP4 blocks,
followed by their 1,024 little-endian FP32 outputs. The FP16 scales include
finite normals, subnormals and signed zero; the MXFP4 E8M0 scales include the
minimum exponent. The Rust tests use the checked-in fixtures without linking
ggml.

## Forced routing

A router near-tie (two expert scores a few `1e-7` apart) can flip one expert
between engines. The difference then spreads through attention to every later
token, so end-to-end logit tolerances stop meaning anything on long prompts.
To compare without ties, run Bucle with the reference engine's expert choices:

```sh
c++ -std=c++20 -O2 -I/path/to/llama.cpp/include -I/path/to/llama.cpp/ggml/include \
  tools/compare/llama_route.cpp -L/path/to/llama-build/bin \
  -Wl,-rpath,/path/to/llama-build/bin -lllama -lggml-base -o compare-output/llama_route
compare-output/llama_route trace MODEL TOKEN_FILE PREFILL_COUNT THREADS UBATCH > routes.i32
bucle logits MODEL --binary --routes routes.i32 --tokens ...
```

For `logits`, `trace`, `decode`, and `bench`, use `--tokens-file PATH` instead of `--tokens` to read comma- or whitespace-separated IDs without hitting the Windows command-line limit.

`llama_route.cpp` writes the top-8 expert IDs (`ffn_moe_argsort`) as
little-endian I32 `[token][visit in execution order][8]`. `--routes` replaces
only Bucle's top-k choice: the mixture weights still come from Bucle's own
router scores for those experts. It works with `logits`, `decode` and `trace`,
and indexes by absolute position, so the file must cover every position the
command runs. This mode is for testing only.

For the FP32-activation diagnostic, run the helpers built against the stock
build with `LD_LIBRARY_PATH` pointing at the FP32 build's `bin`, which holds
only the patched `libggml-base` and `libggml-cpu`.

## Logit quality for 8-bit activations

`compare_logits_quality.py` is the measurement for issue #29, the decision on
8-bit prefill activations for `dp4a`. It compares two `--binary` logit dumps of
the same shape and reports mean and maximum KL divergence
(`KL(softmax(reference) || softmax(candidate))`, nats), top-1 agreement, mean
top-5 overlap, and maximum relative L2 per row. Rows are read in blocks, so a
dump of several GB does not need to fit in memory.

```sh
python3 tools/compare/compare_logits_quality.py reference.f32 candidate.f32 \
  --vocab 200058 --rows 0:128 --json compare-output/logit-quality.json
```

`--rows START:END` limits the comparison to a row range (END exclusive), and
`--json` also writes the numbers.

## Tail-skip quality

Dump the tokens from an exact CUDA run, then replay those same IDs with
`--tail-skip N`. Keep the model, prompt, cache budget and K/V format the same.
Do not use `--routes`: forcing expert choices bypasses tail-skip.

```sh
MODEL=compare-output/Inkling-2-Mini-Q8_0.gguf
target/release/bucle decode "$MODEL" --device cuda --expert-cache-mib 0 \
  --tokens 13225 11 2375 0 --steps 32 --binary \
  --dump-decode-tokens compare-output/exact.txt > compare-output/exact.f32
target/release/bucle decode "$MODEL" --device cuda --expert-cache-mib 0 \
  --tokens 13225 11 2375 0 --steps 32 --binary --tail-skip 4 \
  --replay-decode-tokens compare-output/exact.txt > compare-output/tail-skip.f32
python3 tools/compare/compare_logits_quality.py compare-output/exact.f32 \
  compare-output/tail-skip.f32 --vocab 200058 --rows 4:36
```

The row range excludes the four exact prefill rows. The remaining 32 rows
score the same text, even if the candidate's argmax changes.

## Pascal CUDA acceptance

Build with CUDA 12.x (`nvcc` on `PATH`, or set `NVCC` to its path).
The feature embeds an `sm_61` cubin. The default build needs no CUDA toolkit
or driver. The CLI defaults to CPU even with the feature enabled.

```sh
cargo build --release --features cuda
OPENBLAS_NUM_THREADS=1 python3 tools/compare/compare_cuda.py \
  compare-output/Inkling-2-Mini-Q8_0.gguf
```

By default the script runs both short prompts, a 67-token per-visit trace and
a 32-step greedy continuation, about four minutes of CPU oracle. Add `wrap`
(the 1,104-token sliding-window wrap, about an hour on the CPU) and `chat`
to `--cases` only when attention, the K/V rings or positions change, or at a
milestone end. For each case,
the CPU oracle dumps its own expert IDs with `--dump-routes`. The CUDA run
pins those IDs with `--routes` and writes back its selected IDs to check
their order exactly. The gates use maximum relative L2 per row
(`||cuda - cpu|| / max(||cpu||, 1e-12)`) below `1e-4` and identical logit
argmax. The `logits` command sizes the ring to the prompt, so the wrap case
crosses the attention window but never reuses a ring row; the CUDA ring test in
`gates.sh` covers the physical wrap. The per-visit trace and the wrap case,
including its post-eviction rows, allow `2e-4`: prefill runs many expert routes
in GPU summation order, which drifts from the CPU oracle on a few sensitive rows
(issue #30). Decode also compares GPU cached logits to GPU full recompute
on the same token IDs. Route recording disables the cached decode path that
`serve` uses, so decode also runs pinned without recording and must match the
oracle and the recorded run; with the expert cache on, the run must report
every step on the cached path and a repeated cached run must match its f32 dump
bit for bit. Unpinned logit and routing differences are diagnostic
only. Each route difference reports both rank-order and expert-set changes.

The gates run `--kv-format f32`, the exact path with the same templated kernels.
The script also accepts `--kv-format f16` and `q8_0`, but then the 1e-4 and 2e-4
rows are diagnostic only and quality is judged with `compare_logits_quality.py`.
Unpinned `decode` is free-running greedy decode, so after the first top-1 flip its
rows compare logits for different text; judge it only up to that row. F16
KV quality against the saved FP32 oracle on 2026-11-25 (UD-Q4_K_XL, cache off)
measured with that tool: pinned mean KL 3e-8 to 6e-8 nats and 100% top-1;
unpinned chat mean KL 2.4e-3, top-1 97.3%; wrap 1.4e-3, 100%; decode 1.4e-4,
100%.

To run a subset, use `--cases short second trace decode`, for example.
`--reuse-cpu` reuses a CPU dump only when the manifest written after its
successful run matches the SHA-256 of the binary, model and experts and the
exact command; any change regenerates it. `--accept-cpu-oracle` instead accepts
existing CPU dumps copied from another machine. Each dump is accepted only when
its manifest model and expert hashes and its non-path command arguments match
and the logit and route files have the expected lengths; the binary hash and
path arguments may differ. A mismatch is an error, so this option never
regenerates the oracle. The Windows check uses it for the oracle generated on
Linux. The full run uses about 2.7 GB for dumps.

To check sequence reset, decode a short prompt, abandon an uncommitted
verification chunk, reset, and decode the same prompt again on the same state.
Every logit must have the same FP32 bits. The gate disables expert caching
so a warmer cache cannot change which device computes a route. Set
`BUCLE_TEST_DRAFT` to a DSpark GGUF to check that draft tokens also match
after resetting.

```sh
BUCLE_TEST_MODEL="$PWD/compare-output/Inkling-2-Mini-UD-Q4_K_XL.gguf" \
BUCLE_TEST_DRAFT="$PWD/compare-output/dspark-Inkling-2-Mini-Q8_0.gguf" \
RUSTFLAGS="-C target-cpu=native" cargo test --release --features cuda \
  --test cuda_reset -- --ignored --test-threads=1
```

The same test binary checks that a warm expert cache works after resetting
a sequence that crossed its first aging interval.

## Tokenizer parity

```sh
cargo build --release -p bucle-tokens --example tokenize
python3 tools/compare/compare_tokenizer.py compare-output/Inkling-2-Mini-UD-Q4_K_XL.gguf
```

The check uses the pinned `llama-tokenize` and compares IDs and text round
trips on the prompt fixtures, Unicode and whitespace edge cases, and every
special token. Set `--llama` if the reference binary is elsewhere.

## Chat parity

Build the independent template renderer against the pinned llama.cpp
checkout and its `libllama-common`:

```sh
SOURCE="$PWD/compare-output/llama.cpp"
BUILD="$PWD/compare-output/llama-cuda-build"
c++ -std=c++20 -O2 -I"$SOURCE/common" -I"$SOURCE/include" -I"$SOURCE/ggml/include" \
  -I"$SOURCE/vendor" tools/compare/llama_render_chat.cpp -L"$BUILD/bin" \
  -Wl,-rpath,"$BUILD/bin" -lllama-common -lllama -o compare-output/llama_render_chat
cargo build --release -p bucle-tokens --examples
python3 tools/compare/compare_template.py compare-output/Inkling-2-Mini-UD-Q4_K_XL.gguf
```

The script checks rendered text and IDs for a system message, multiple
turns, thinking effort, and tool declarations, calls and results.

For GPU generation and client parity:

```sh
export BUCLE_TEST_MODEL="$PWD/compare-output/Inkling-2-Mini-UD-Q4_K_XL.gguf"
RUSTFLAGS="-C target-cpu=native" cargo test --release --features cuda -p bucle-cli \
  --lib -- --ignored --nocapture --test-threads 1
RUSTFLAGS="-C target-cpu=native" cargo build --release --features cuda
python3 tools/compare/check_chat_api.py "$BUCLE_TEST_MODEL"
```

The Rust test checks generated IDs against plain `CudaState::decode`, checks
that all three turns can reuse their cached prefix, and compares logits
against fresh prefill. Set `BUCLE_TEST_DRAFT` to also verify speculative
generation. The Python check needs the `openai` and `anthropic` SDKs and
checks that both SDKs return the same text, streamed and non-streamed. It
starts its own localhost server; use `--draft` to exercise DSpark there.

For an agent session through `serve`, replay a recorded opencode request and a
follow-up turn after its tool call, then run `bench` on the same rendered prompt
IDs. Reasoning, text and tool calls must equal bench's greedy tokens, and prompt
token counts must match. With `--draft`, keep the expert cache in mind: with the
cache on, speculation changes which device computes an expert, and FP32 rounding
can break a near-tie differently from plain decode.

```sh
compare-output/pyenv/bin/python tools/compare/check_serve_bench.py target/release/bucle \
  "$BUCLE_TEST_MODEL" compare-output/bench/exchanges.jsonl compare-output/serve-bench
```

Speculation must not change greedy output. With the expert cache off, compare plain and
speculative decode tokens with `cmp` (#72): decode and verification rows (up to 8) use the same
fixed 32-row key blocks at absolute positions, so they agree bit for bit, also past the 1,024-token
sliding window. Prompt chunks use the tiled kernels and a different order, which nothing compares.

```sh
T=$(tr -s ' \n' ',' < tools/compare/prompts/prose.txt | sed 's/,$//')
for s in 0 4; do target/release/bucle bench "$BUCLE_TEST_MODEL" --device cuda --expert-cache-mib 0 \
  --steps 96 --tokens $T --speculate $s --draft compare-output/dspark-Inkling-2-Mini-Q8_0.gguf \
  --dump-decode-tokens compare-output/spec-$s.txt; done
cmp compare-output/spec-0.txt compare-output/spec-4.txt
```

For saved prefixes (#71), the engine tests save a prefix, load it into a fresh state and
require identical logit bits for F16, Q8_0 and Q4_0 K/V, host pages, and two GPUs to one (set
`BUCLE_TEST_DRAFTER` to include DSpark's state). Then time to first token on the same recorded
request from a fresh server, without the cache, with an empty one, and after a restart; greedy
replies must match:

```sh
cargo test --release --features cuda -p bucle-engine prefix -- --ignored --test-threads 1
python3 tools/compare/check_prefix_cache.py target/release/bucle "$BUCLE_TEST_MODEL" \
  compare-output/bench/exchanges.jsonl compare-output/prefix-cache
```

For tool calls, build `llama-server` from the pinned checkout and compare
parsed calls on the same GGUF. The script starts each server in turn, sends
greedy requests with tools (one call, parallel calls, a tool result, no call,
and an agent-style `bash` tool), and compares prompt token counts, text,
calls and finish reasons, streamed and plain:

```sh
cmake -S compare-output/llama.cpp -B compare-output/llama-server-build \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build compare-output/llama-server-build --target llama-server -j8
python3 tools/compare/compare_tool_calls.py compare-output/Inkling-2-Mini-UD-Q4_K_XL.gguf
```

## Vision encoder

`llama_mtmd_dump` dumps llama.cpp's projected image embeddings for comparison with the
Bucle encoder. It runs on the CPU only and writes the preprocessed pixels next to the
embeddings. The default comparison uses a pure FP32 reference: a patched copy of the
pinned llama.cpp checkout whose patch convolution keeps the im2col operand in F32, and a
dump tool that asks mtmd to disable flash attention so the encoder uses F32 K/V. Stock
llama.cpp uses an F16 im2col and lets mtmd's warmup resolve flash attention to enabled
with F16 K/V. The patch is `llama-fp32-vision.patch`; it changes only the im2col
destination type for 2D convolution, and the dump tool differs only in `flash_attn_type`.

Build the FP32 reference from a copy, so the stock checkout stays untouched. The link
flags put the build's own libraries first, ahead of any system ggml, and `realpath` keeps
the library path valid when `compare-output` is a symlink in a worktree:

```sh
cp -a --reflink=auto compare-output/llama.cpp compare-output/llama.cpp-fp32-vision
patch -p1 -d compare-output/llama.cpp-fp32-vision < tools/compare/llama-fp32-vision.patch
cmake -S compare-output/llama.cpp-fp32-vision -B compare-output/llama-mtmd-fp32-build \
  -DGGML_CUDA=OFF -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_TOOLS=ON
cmake --build compare-output/llama-mtmd-fp32-build --target mtmd -j8
SOURCE="$(realpath compare-output/llama.cpp-fp32-vision)"
BUILD="$(realpath compare-output/llama-mtmd-fp32-build)"
LINK=(-L"$BUILD/bin" -Wl,--disable-new-dtags,-rpath,"$BUILD/bin",--no-as-needed
  -lmtmd -lllama -lggml -lggml-cpu -lggml-base)
c++ -std=c++17 -O2 -I"$SOURCE/tools/mtmd" -I"$SOURCE/common" -I"$SOURCE/include" \
  -I"$SOURCE/ggml/include" tools/compare/llama_mtmd_dump.cpp "${LINK[@]}" \
  -o compare-output/llama_mtmd_dump_fp32
```

Generate the fixed test images and dump each one with the F32 projector:

```sh
python3 tools/compare/make_vision_images.py
mkdir -p compare-output/vision/llama-fp32
for stem in tiny40 odd41x37 odd123x77 size640x480 size1000x640 over3000x2400 rgba320x240 gray240x160; do
  compare-output/llama_mtmd_dump_fp32 compare-output/Inkling-2-Mini-Q8_0.gguf \
    compare-output/mmproj/mmproj-F32.gguf compare-output/vision/images/$stem.png \
    compare-output/vision/llama-fp32/$stem
done
```

Each run writes `<prefix>.embd.f32` (row-major `[n_tokens, n_embd]`),
`<prefix>.pixels.f32` (row-major `[ny, nx, 3]` RGB after normalization) and
`<prefix>.json` with the decoded size, preprocessed size, token grid, counts and timings.
The text model is loaded on the CPU with `n_gpu_layers` 0; `vocab_only` is not enough
because it leaves the input embedding width unset. Images go through stb_image as
3-channel RGB, so PNG alpha is dropped and grayscale is replicated, matching
`llama-mtmd-cli`.

Build the Bucle dumper and compare it with the FP32 dumps:

```sh
cargo build --release -p bucle-engine --example vision_dump
python3 tools/compare/compare_vision.py
```

The script runs the example for every stem into `compare-output/vision/bucle/` and reads
the matching files in `compare-output/vision/llama-fp32/`. It prints one row per stem with
the token grid, whether the preprocessed pixels are bit-identical, the maximum absolute
embedding difference, the maximum and mean per-token relative L2, the minimum per-token
cosine, and the encode time for both engines. It exits nonzero when the pixels differ or
when the maximum per-token relative L2 exceeds `--max-rel-l2` (default `5e-4`). The F32
projector is used for the parity stems. Use `--stems` to run a subset; the quality report
runs only for base images selected in that run.

The 4047-token `over3000x2400` stem has a maximum per-token relative L2 of `6.9e-5` and
encodes in 109 s on an i7-9700K, against 450 s for llama.cpp. Attention sums the softmax
denominator in double, as llama.cpp does.

`--cuda` runs the CUDA encoder instead, writes to `compare-output/vision/bucle-cuda/` and
skips the quality report. Build the example with `--features cuda`. The CUDA encoder keeps
its weights in F16 and does the math in FP32. The JSON also records its resident and peak
VRAM. On a GTX 1080 the 4047-token stem has a maximum per-token relative L2 of `2.2e-4` and
encodes in 15 s:

```sh
cargo build --release -p bucle-engine --features cuda --example vision_dump
python3 tools/compare/compare_vision.py --cuda
```

The stock comparison is still available with `--stock`, which reads
`compare-output/vision/llama/`. Those dumps use F16 im2col and F16 flash attention, so
they need a wider tolerance:

```sh
python3 tools/compare/compare_vision.py --stock --max-rel-l2 1e-2
```

A quality report follows the parity table. It encodes `size640x480` and `size1000x640`
with `mmproj-F16.gguf` and the Q8_0 projector and compares each result with the Bucle F32
embedding for the same image, then prints the maximum absolute difference, the maximum and
mean per-token relative L2, and the minimum per-token cosine. It never fails the run.
`--no-quality` skips it. The projector is chosen from the stem suffix: `.f16` uses the F16
file and `.q8_0` uses the Q8_0 file, everything else uses `mmproj-F32.gguf`.

## Image prompts

`compare_image_prompt.py` checks the logits after a prompt with an image against
llama.cpp on the same GGUF, mmproj and image. Build the reference tool against the FP32
vision build above:

```sh
c++ -std=c++17 -O2 -Wno-deprecated-declarations -I"$SOURCE/tools/mtmd" -I"$SOURCE/common" \
  -I"$SOURCE/include" -I"$SOURCE/ggml/include" tools/compare/llama_mtmd_logits.cpp \
  "${LINK[@]}" -o compare-output/llama_mtmd_logits
RUSTFLAGS="-C target-cpu=native" cargo build --release --features cuda
cargo build --release -p bucle-tokens --examples
python3 tools/compare/compare_image_prompt.py compare-output/Inkling-2-Mini-Q8_0.gguf
```

The script renders one user turn with an image part and a question through Bucle's chat
template. For llama.cpp it replaces `<|content_image|><|unused_200054|>` with mtmd's
media marker, which is what llama-server's Inkling parser does (`inkling_split_media` in
`common/parsers/inkling.cpp`); mtmd then writes `<|content_image|>` before the embeddings.
It fails unless llama.cpp's token layout, with the image run collapsed to one
placeholder, equals Bucle's token IDs. llama.cpp runs on the CPU with the F32 mmproj and
writes the logits after the prompt and after each of `--steps` greedy tokens. Bucle runs
`bucle decode` on CUDA with F32 K/V and F32 prefill activations, encodes the image on
the CPU, and replays llama.cpp's greedy tokens, so every row compares logits for the
same text. A text-only turn with the same question runs first as the baseline. The
table shows per-row relative L2, mean KL(llama.cpp || Bucle) and top-1 agreement. The
script fails if the first row's top-1 differs in either case or the image case's mean KL
exceeds `--max-kl` (default `1e-2`). `--no-text` skips the baseline, and
`--expert-cache-mib` is passed to `bucle decode`.

## Pascal benchmarks

Use the same GGUF and only one benchmark at a time. The Bucle benchmark below
prefills a repeated 128-token prompt and generates 32 tokens. The llama.cpp
baseline uses its synthetic prompt generator and separately times prefill
and generation with the same prefix length. `llama-bench` does not request
every prefill logit row, while Bucle `bench` times its normal prefill API,
including copying every row back to the host. The pinned `llama-bench`
uses its default FP16 K/V (it rejects `-ctk f32`), and its kernels may
quantize the activation operand. These runs measure throughput, not parity.

```sh
MODEL=compare-output/Inkling-2-Mini-Q8_0.gguf
RAYON_NUM_THREADS=8 target/release/bucle bench "$MODEL" --device cuda \
  --tokens $(python3 -c 'print("13225 11 2375 0 198 47 787 4328 " * 16)') --steps 32

CC=gcc-14 CXX=g++-14 CUDAHOSTCXX=g++-14 \
cmake -S /path/to/llama.cpp -B /path/to/llama-cuda-build \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DLLAMA_BUILD_TESTS=OFF
cmake --build /path/to/llama-cuda-build --target llama-bench -j8
BENCH=/path/to/llama-cuda-build/bin/llama-bench
"$BENCH" -m "$MODEL" -p 128 -n 0 -b 128 -ub 32 -t 8 -fa off -nopo 1 -r 3 \
  -ngl 99 -ot 'exps=CPU'
"$BENCH" -m "$MODEL" -p 0 -n 32 -d 128 -b 128 -ub 32 -t 8 -fa off -nopo 1 -r 3 \
  -ngl 99 -ot 'exps=CPU'
```

For automatic placement with the interactive CLI's default fitter targets
and default operation offload, use `-ub 8` instead of `-ub 32`, omit
`-nopo 1`, and replace `-ngl 99 -ot 'exps=CPU'` with `-fitt 1024 -fitc 4096`
on both commands. `llama-bench` does not enable the fitter by default.
At `-ub 32` or higher, the default operation-offload policy can schedule
expert operations on CUDA even when their weights are assigned to CPU,
and the CUDA compute buffer exceeds the card's VRAM. To test the fitter
with the larger microbatch, keep `-nopo 1` and use `-fitt 1024 -fitc 160`.

Bucle reports wall-clock throughput after loading, CUDA event timings for
dense work, attention and transfers, and host time for CPU experts.
Incremental VRAM is the largest drop in free device memory sampled during the
run, relative to the initialized CUDA context before uploading weights.

## Expert benchmarks

The [token fixtures](prompts/README.md) cover prose, source code, and a
110-token chat prompt followed by 128 decode steps. Use a warm file cache
and run inference jobs one at a time. The chat benchmark replays one
continuation on both engines to keep the expert workload comparable.

```sh
MODEL=compare-output/Inkling-2-Mini-Q8_0.gguf
RUSTFLAGS="-C target-cpu=native" cargo build --release --features cuda
tools/compare/bench_experts.sh target/release/bucle "$MODEL" compare-output/expert-bench
```

Pass a list of budgets in MiB after the output directory to choose a subset.
The default is 0, 1024, 2048, 3072 and 4096 MiB. The cache is off by
default for normal inference. When enabled, the requested weight budget
must fit beside the CUDA context, dense weights, KV and convolution state
for the request's configured capacity. Each hit counts one token/expert
assignment, so several tokens can hit one resident expert in a visit.

Apply `llama-bench-token-file.patch` to the pinned llama.cpp checkout and
rebuild `llama-bench` with the CUDA configuration above. Then run:

```sh
tools/compare/bench_llama.sh /path/to/llama-cuda-build/bin/llama-bench "$MODEL" \
  tools/compare/prompts/chat-continuation.txt compare-output/llama-expert-bench
```

The patch supplies prompt and decode IDs to the existing timing loops. The
script runs the CPU expert placement and both automatic placement settings,
at eight threads each. It uses one timed repetition by default. Set
`LLAMA_BENCH_REPEATS=3` for a three-run average. As in milestone 2,
`llama-bench` requests fewer prefill logit rows than Bucle.

### Host bandwidth and routing

Use the pinned llama.cpp checkout's `gguf-py` package to locate the mapped
expert tensor payloads. The benchmark uses equal byte counts and reads the
buffers with one through eight threads after a warm-up pass. It reports
actual anonymous huge page backing from `smaps`.

```sh
PYTHONPATH=/path/to/llama.cpp/gguf-py python3 - "$MODEL" > compare-output/expert-ranges.tsv <<'PY'
import sys
from gguf import GGUFReader

for tensor in GGUFReader(sys.argv[1]).tensors:
    if tensor.name.endswith((".ffn_gate_up_exps.weight", ".ffn_down_exps.weight")):
        print(tensor.data_offset, tensor.n_bytes)
PY
c++ -O3 -march=native -std=c++20 -pthread tools/compare/memory_bandwidth.cpp \
  -o compare-output/memory_bandwidth
compare-output/memory_bandwidth "$MODEL" < compare-output/expert-ranges.tsv

RAYON_NUM_THREADS=8 target/release/bucle bench "$MODEL" --device cuda \
  --tokens $(cat tools/compare/prompts/chat.txt) --steps 128 \
  --replay-decode-tokens tools/compare/prompts/chat-continuation.txt \
  --dump-routes compare-output/chat.i32
python3 tools/compare/expert_stats.py compare-output/chat.i32 --decode 128
```

`bench` reports throughput without profiling. Add `--profile` for the per-phase
profile and cache statistics; it records GPU events at every visit, which slows the
run (by about a quarter in decode), so do not compare its tokens/s with unprofiled
runs. The per-phase profile includes expert DMA intervals, host waits, CPU
projection and merge, and the idle interval on the compute stream between
expert input and output transfers. The GPU hit window includes output DMA
and any stream waits for admitted weights, and is removed from this idle
interval. Upload DMA is on a separate stream. Host waits can overlap the
reported GPU intervals, so the phase measurements are not additive.

### Correctness with the expert cache

Use one directory for shared CPU dumps and a different output directory for
each cache budget. The cache-off decode gate compares cached and recomputed
logits against the CPU oracle and against each other with the 1e-4 relative L2
limit and the same argmax rule as the other gates. Cache-on decode and recompute
are compared within tolerance, and the cached run is repeated and must match its
f32 dump bit for bit.

```sh
for budget in 0 4096; do
  OPENBLAS_NUM_THREADS=1 python3 tools/compare/compare_cuda.py "$MODEL" \
    --cases short second trace decode wrap chat prose code \
    --cpu-dir compare-output/expert-oracle --reuse-cpu \
    --out "compare-output/expert-check-${budget}" --expert-cache-mib "$budget"
done
```

## Native NVFP4/MXFP8 experts

The GGUF's Q8_0 experts are a re-quantization of an FP32 decode of the native
weights. Bucle can instead read the routed experts in their native formats (NVFP4
in layers 0-19, MXFP8 in layers 20-23), which are both exact and about half the
size. Dense weights still come from the GGUF.

1. Download the official checkpoint (`thinkingmachines/Inkling-2-Mini`, about
   20 GB). Only `model-00001-of-00001.safetensors` is read. Check its SHA-256
   against the Hugging Face file listing.
2. Convert once (about 30 seconds, writes a 15.7 GB sidecar):

   ```sh
   target/release/bucle convert-experts compare-output/Inkling-2-Mini-Q8_0.gguf \
     path/to/Inkling-2-Mini compare-output/inkling-2-mini-experts.bxp
   ```
3. Verify the decode bit for bit against the reference converter's formula:

   ```sh
   python3 tools/compare/verify_native_experts.py compare-output/Inkling-2-Mini-Q8_0.gguf \
     compare-output/inkling-2-mini-experts.bxp path/to/Inkling-2-Mini
   ```
4. Pass `--experts compare-output/inkling-2-mini-experts.bxp` to any `bucle`
   inference command, or to `compare_cuda.py`, which then uses the native CPU
   oracle as the reference.

The CPU oracle decodes each native weight exactly as the reference converter does
and then takes the same sequential FP32 dot as for F32 rows. The AVX2 and CUDA
paths apply block scales after each block dot and the NVFP4 expert factor once
per row, which rounds differently but within the usual tolerance. The GPU expert
cache keeps one slot class per expert format (NVFP4 and MXFP8) and splits its
budget between them by each format's share of expert bytes.

## Cache simulator

`simulate_cache.py` replays a route dump through a copy of the GPU expert cache
policy (`crates/bucle-engine/src/cuda/expert_cache.rs`) and predicts hits and uploads for
any budget, including budgets that do not fit on one card. Record routes with the run
you want to model, then check that the simulator reproduces the `expert cache:` lines
`bench --profile` printed before trusting other budgets:

```bash
target/release/bucle bench MODEL --device cuda --expert-cache-mib 4096 --experts EXPERTS \
  --profile --steps 128 --replay-decode-tokens tools/compare/prompts/chat-continuation.txt \
  --dump-routes compare-output/chat-routes.i32 --tokens ...
python3 tools/compare/simulate_cache.py compare-output/chat-routes.i32 --prefill 110 \
  --budgets 4096 8192 11264
```

Keep the simulator in step with the policy when either changes.
