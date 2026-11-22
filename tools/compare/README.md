# Compare the CPU reference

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
This diagnostic does not replace the stock comparison.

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

`llama_route.cpp` writes the top-8 expert IDs (`ffn_moe_argsort`) as
little-endian I32 `[token][visit in execution order][8]`. `--routes` replaces
only Bucle's top-k choice: the mixture weights still come from Bucle's own
router scores for those experts. It works with `logits`, `decode` and `trace`,
and indexes by absolute position, so the file must cover every position the
command runs. This mode is for testing only.

For the FP32-activation diagnostic, run the helpers built against the stock
build with `LD_LIBRARY_PATH` pointing at the FP32 build's `bin`, which holds
only the patched `libggml-base` and `libggml-cpu`.
