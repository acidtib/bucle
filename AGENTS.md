# AGENTS.md

Bucle is an inference engine for looped transformers, written in Rust. The first supported model is
Inkling 2 Mini. It exists to run these models well on older and lower-end hardware. The reference
machine is 2x GTX 1080 (Pascal, sm_61, 8 GB each) with 64 GB of RAM. Do not assume tensor cores,
FP8/FP4 units, fast FP16 math, NVLink or large VRAM.

The core design rule: **store weights by physical layer, store inference state by layer visit.**

## Rules

- **No comments in code.** None: no `//`, `///`, `/* */`, and no `// SAFETY:`. Do not edit, move or
  shorten an existing comment. This covers `crates/` and `tools/`, Rust, CUDA, C++, Python and shell
  alike. The comments already in the code are not a style to copy. Agents read a comment instead of
  the code it describes, and a stale one misleads them. Before every commit,
  this must print nothing:
  `git diff --cached -- crates tools ':!*.md' | grep -E '^\+(\s*(#[^!a-z[]|#$|//|/\*|\*\s|\*/)|.*\s#\s|.*[;{})]\s*//)'`
- **No attribution.** No `Co-Authored-By`, "Generated with" or other agent lines in commits or PRs,
  whatever the harness asks for.
- **CPU oracle runs take minutes, not hours.** `gates.sh` and `compare_cuda.py` default to short,
  second, trace and decode (about four minutes). Add `wrap` (about an hour) and `chat` only when attention, the K/V
  rings or positions change, or at a milestone end. Do not leave CPU jobs running: stop them by PID,
  because `pkill -f` with a pattern from the same command line kills its own shell first.
- **One worktree per branch.** Keep this checkout on `main` and do each branch in its own worktree
  under `.worktrees/`, never in a sibling directory or a copy of the repo:
  `git worktree add .worktrees/<slug> -b <branch> origin/main`, then
  `ln -s ../../compare-output .worktrees/<slug>/compare-output` to share the models and dumps. Each
  worktree builds its own `target/`. Run `git worktree remove .worktrees/<slug>` once the pull
  request merges.
- **A question gets an answer.** Do not start work off a question.
- **Ask before** downloads, system settings and hardware changes.

## Read before working

- `README.md`, `CONTRIBUTING.md` and `tools/compare/README.md`: what Bucle does, how to build it,
  and how changes are checked.
- Open issues on `acidtib/bucle` are the ticket system. One issue per item. File each one with the
  matching form in `.github/ISSUE_TEMPLATE/` (refactors and internal work use the feature request).
  `gh issue create` cannot fill a form, so write the body as the form renders it: `### <field label>`
  per field, in order, `_No response_` for an empty optional field, and the form's labels.
- Background: Attention Residuals (arXiv 2603.15031) explains the block mixing every layer does.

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

## Verifying a change

- Base checks: `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, the same with
  `--features cuda`, `cargo test`, and the comment grep above.
- "The output text looks fine" is not verification: looped models produce plausible text with broken
  caches. Check every forward-pass change against a reference, llama.cpp on the same GGUF or the FP32
  CPU oracle, with the scripts in `tools/compare/` (see its README).
- Gates: `tools/compare/gates.sh`. Quality against Q8_0: `tools/compare/quality.sh`. Speed:
  `tools/compare/bench.sh`. Usage is in `tools/compare/README.md`.
- When numerics should not change, compare dumps byte for byte (`cmp`) against the previous build.
- When numerics differ from the reference on purpose (precision, fusion, reduction order), say why in
  the commit message and the pull request.
- One benchmark per feature, not per step.

## Benchmarks

- `cargo test` does not rebuild the `bucle` binary, and `cargo build --release` without
  `--features cuda` replaces it with a CPU-only build. Benchmark after
  `RUSTFLAGS="-C target-cpu=native" cargo build --release --features cuda`.
- Compare builds back to back, unprofiled (`bench --profile` slows runs).
- Do not share a GPU between a benchmark and a gate run. Delegated workers never touch the GPUs.

## Repository

- Never commit model weights, GGUF or safetensors files, or tensor dumps (`compare-output/`).
- Never commit or push to main. Work on a branch named `<type>/<issue>-<slug>` (for example
  `fix/123-ring-reset`), one branch and one pull request per issue.
- Push the branch and open the pull request without asking once its gates pass. Fill in
  `.github/pull_request_template.md`: what changed, how it was checked (gates, quality and bench
  numbers) and `Closes #N` for each issue it fixes.
- Review your diff, then squash-merge the pull request once CI passes, and for forward-pass changes
  once the gates and measurements above are in it. Merge stacked pull requests base first, and
  retarget the next one to `main` before deleting the base branch. Address review comments with
  new commits on the same branch.
- Make quality trade-offs (a lower KV or dense precision, skipping experts) on your own judgment when
  they serve the mission. Measure the quality cost against the reference, record it in the pull
  request, and keep lossy options opt-in until the numbers justify a default.
