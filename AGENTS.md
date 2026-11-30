# AGENTS.md

Project facts for agents working on Bucle. How to work (planning, delegation, verification, PRs,
writing) comes from the pstack plugin enabled in `.claude/settings.json`: start rigorous work with
`/pstack:poteto-mode`.

## What Bucle is

Bucle is an inference engine dedicated to looped transformers, written in Rust. The first supported
model is Inkling 2 Mini. It exists to run these models well on older and lower-end hardware. The
reference machine is 1x GTX 1080 (Pascal, sm_61, 8 GB) with 64 GB of RAM. Do not assume tensor cores,
FP8/FP4 units, fast FP16 math, NVLink or large VRAM.

The core design rule: **store weights by physical layer, store inference state by layer visit.**

Read before working:
- `docs/mission.md`: goals, including the device pool, and where the project stands.
- `docs/inkling-2-mini.md`: the architecture spec and the source of truth. Fix it in the same change
  when it is wrong.
- The latest `docs/milestone-N-report.md`: what was measured and why.
- `docs/papers/`: background papers. Attention Residuals (`2603.15031v1.pdf`) matters most.

## Engine invariants

- Name things with the spec's vocabulary: prelude, core, coda, pass, visit, slot, bank, message,
  controller, block.
- Do not hard-code the loop shape (6, 18, 3). Derive the visit list and slot map from the model
  config, so the variable-loop checkpoint keeps working.
- Validate untrusted input (GGUF metadata, tensor shapes, config values) once, at load time, with a
  clear error. Inside the engine, pass typed values.
- No `unwrap()`, `expect()` or panicking indexing in library code, and no `let _ =` on a fallible
  call. Panics are fine in tests.
- Use `src/module.rs`, never `src/module/mod.rs`.
- Do not link ggml or llama.cpp into Bucle. They are external references to compare against.
- Supporting non-looped models is a non-goal.

## Comments

Agents read a comment instead of the code it describes, and a comment that no longer matches the
code misleads them. Read the code.

- Do not write comments in code: no block comments and no line comments.
- Do not replace an existing comment with a shorter one.

## Proof for forward-pass changes

"The output text looks fine" is not verification: looped models produce plausible text with broken
caches. Every forward-pass change is checked against a reference, llama.cpp on the same GGUF or the
FP32 CPU oracle, with the scripts in `tools/compare/` (see its README). When numerics differ from the
reference on purpose (precision, fusion, reduction order), say why in the commit message and
the milestone report.

- The CPU oracle is slow (about a second per token). When a change should not alter numerics, use
  byte-identity checks (`cmp` against the previous build's dumps). Reuse saved oracle dumps
  (`compare_cuda.py --reuse-cpu`). Run long cases (wrap, prose, code) in the background, only for
  risky numerics changes or at milestone ends.
- Base checks: `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`.

## Benchmarks

- `cargo test` does not rebuild the `bucle` binary, and `cargo build --release` without
  `--features cuda` replaces it with a CPU-only build. Benchmark after
  `RUSTFLAGS="-C target-cpu=native" cargo build --release --features cuda`.
- Compare builds back to back, unprofiled (`bench --profile` slows runs).
- Do not share a GPU between a benchmark and a gate run. Subagents never touch the GPUs.

## Repository

- Never commit model weights, GGUF or safetensors files, or tensor dumps (`compare-output/`).
- No `Co-Authored-By`, "Generated with" or other agent attribution lines in commits or PRs.
- Commit and push gated work to main without asking.
- Make quality trade-offs (a lower KV or dense precision, skipping experts) on your own judgment
  when they serve the mission of running these models well on old GPUs. Measure the quality cost
  against the reference, record it in the report, and keep lossy options opt-in until the numbers
  justify a default.
- Ask the human before downloads, system settings and hardware changes.
