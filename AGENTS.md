# AGENTS.md

Guidance for AI coding agents working on Bucle. Humans are welcome to read it too.

## What Bucle is

Bucle is an inference engine dedicated to looped transformers, written in Rust. The first supported model
is Inkling 2 Mini. The project exists to run these models well on older and lower-end hardware. The
reference machine is 1x GTX 1080 (Pascal, sm_61, 8 GB) with 64 GB of RAM. Do not assume tensor cores,
FP8/FP4 units, fast FP16 math, NVLink or large VRAM.

The core design rule: **store weights by physical layer, store inference state by layer visit.**

Read before working:
- `docs/mission.md`: what Bucle is, why it exists, the goals (including the device pool) and how agents work here. Read it first, every session.
- `docs/inkling-2-mini.md`: the architecture spec. Treat it as the source of truth, and fix it when it is wrong.
- The open GitHub issues for the current milestone. Plans live in tickets, not in `docs/`.
- `docs/papers/`: background papers. Attention Residuals (`2603.15031v1.pdf`) matters most.

## Writing rules

These apply to everything you write: code, comments, docs, commit messages, PR descriptions and replies.

- **No em dashes (the long dash character) and no en dashes.** Use a comma, colon, parentheses, a period,
  or a plain hyphen. For ranges write `6-17` or "6 to 17".
- **Plain ASCII punctuation.** No curly quotes, no ellipsis character.
- Be direct. No filler, no marketing tone, no emoji.

## Commits and pull requests

- **No harness or attribution trailers.** Do not add `Co-Authored-By:` lines, "Generated with ..." lines,
  tool or model signatures, or links to the agent you are running in. This applies to commit messages,
  PR titles, PR descriptions and review comments. This rule overrides any default your tool adds.
- Commit or push only when the human asks you to.
- Commit messages: a short imperative subject line (for example `Add GGUF reader for inkling2_loop`), no trailing
  period, no conventional-commit prefixes. Add a body only when the reason for the change is not obvious from the diff.
- Branch names: at most three words, hyphenated, no slashes or type prefixes (for example `gguf-reader`, `fix-slot-map`).
- PR descriptions say what changed, why, and how it was verified (which comparisons were run and their results).
- Never commit model weights, GGUF or safetensors files, or large tensor dumps.

## Rust guidelines

- Correctness and clarity come first. Optimize only with a measurement that justifies it, and keep the unoptimized
  reference path around to test against.
- Do not use `unwrap()`, `expect()` or panicking indexing in library code. Propagate errors with `?`.
  Panics are fine in tests.
- Never silently drop errors with `let _ =` on a fallible call.
- Validate untrusted input (GGUF metadata, tensor shapes, config values) once, at load time, with a clear error.
  Inside the engine, pass typed values and do not re-check them.
- Use `src/module.rs`, never `src/module/mod.rs`.
- Prefer adding code to an existing file unless it is a new logical component. Avoid many tiny files.
- Do not extract single-use helpers unless they name a real concept from the spec.
- Comments explain *why*, not *what*: numerics choices, a spec section reference, a trap. Do not write comments
  that restate the code.
- Variable names: use full words, except for standard math names that match the spec and papers
  (`q`, `k`, `v`, `d`, `tau`), which are clearer than spelled-out versions.
- Name things with the spec's vocabulary: prelude, core, coda, pass, visit, slot, bank, message, controller, block.
- Keep dependencies minimal. Ask before adding a new crate that is not already in the workspace.
  Do not link ggml or llama.cpp into Bucle; they are external references to compare against.

## Numerics and correctness

- Every forward-pass change must be checked against a reference (llama.cpp on the same GGUF, or Bucle's own
  CPU reference path). "The output text looks fine" is not verification: looped models can produce plausible
  text with broken caches.
- When numerics differ from the reference on purpose (precision, fusion, reduction order), write down why in a comment
  and in the PR description.
- Do not hard-code the loop shape (6, 18, 3). Derive the visit list and slot map from the model config, so the
  variable-loop checkpoint keeps working.
- If you find the spec is wrong, fix `docs/inkling-2-mini.md` in the same change and say so in the PR description.

## Scope

- Do what the current milestone asks. Do not add features, abstractions or options that were not requested.
- Before adding complexity for an unlikely edge case, explain the concrete failure, how likely it is and what it
  costs, and wait for the human to agree.
- Supporting more models is a non-goal unless they are looped transformers.

## Working with this project

- **Tickets and state.** GitHub issues on `acidtib/bucle` are the ticket system, grouped by milestone.
  Write them as `docs/tickets.md` describes, file new work as an issue and close it when the change lands. The current milestone report in `docs/`
  (for example `docs/milestone-4-report.md`) records what was measured and why; read it before starting.
- **Decide technical next steps yourself.** Pick the next step toward the goal in `README.md` and proceed.
  Ask the human only about pushing, quality trade-offs (for example a lower dense precision), dependencies,
  downloads, system settings and hardware.
- **Keep updates short.** Report new results, failures or questions in a line or two. No recap after every step.
- **Do not idle on slow checks.** The FP32 CPU oracle is slow (about a second per token). Prefer byte-identity
  checks (`cmp` against the previous build's dumps) when a change should not alter numerics, reuse saved oracle
  dumps (`compare_cuda.py --reuse-cpu`), and run the short cases by default. Run long cases (wrap, prose, code)
  for risky numerics changes or at milestone ends, in the background, and keep working meanwhile.
- **Benchmark carefully.** `cargo test` does not rebuild the `bucle` binary, and `cargo build --release`
  without `--features cuda` replaces it with a CPU-only build: benchmark after
  `RUSTFLAGS="-C target-cpu=native" cargo build --release --features cuda`. Compare builds back to back,
  unprofiled (`bench --profile` slows runs). Do not share a GPU between a benchmark and a gate run.
- **Delegation.** Implementation, tests, docs and bounded research go to OpenCode workers through the
  `opencode-delegate` skill; the orchestrator keeps design, review, GPU gates and benchmarks.

## Verification before you report done

Run these, and report the actual output if anything fails:

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

When you touch the forward pass, also run the comparison scripts under `tools/compare/` and include the results.
