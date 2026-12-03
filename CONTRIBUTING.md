# Contributing

Open an issue before large changes. Small fixes can go straight to a pull request.

## Build

Bucle needs Rust and CUDA 12.x `nvcc`. CUDA 13 cannot build for Pascal.

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release --features cuda
```

The build fails on any CUDA other than 12.x. To build fewer targets, for example only your own
card, set `BUCLE_CUDA_TARGETS` (default `sm_60,sm_61,sm_62,compute_61`).

## Checks

A pull request must pass:

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo clippy --all-targets --features cuda -- -D warnings
cargo test
```

The comment check must print nothing:

```sh
git diff --cached -- crates tools ':!*.md' | grep -E '^\+(\s*(#[^!a-z[]|#$|//|/\*|\*\s|\*/)|.*\s#\s|.*[;{})]\s*//)'
```

The full rules are in `AGENTS.md`.

## No comments in code

Do not add comments. This covers `crates/` and `tools/`, Rust, CUDA, C++, Python and shell. Do not
edit, move or shorten an existing comment.

## Forward-pass changes

The output text looking fine is not enough. Looped models produce plausible text with broken
caches. Check every forward-pass change against the FP32 CPU oracle or llama.cpp on the same GGUF,
with the scripts in `tools/compare/`. See `tools/compare/README.md` for usage.

`tools/compare/gates.sh` runs the pinned CUDA gates. When numerics should not change, compare dumps
byte for byte with `cmp` against the previous build. When they change on purpose, say why in the
pull request.

## Pull requests

Branch from `main`, one pull request per change, and fill in the pull request template: what
changed, how you checked it, and `Closes #N` for the issue it fixes. Do not commit model weights,
GGUF or safetensors files, or tensor dumps (`compare-output/`).

Title the pull request as a Conventional Commit, with a type from `feat`, `fix`, `perf`, `refactor`,
`docs`, `ci`, `test`, `build`, `chore`, `revert` or `release`; the `pr-title` check fails otherwise.
The title becomes the squashed commit on `main`, and release-please builds the changelog and the next
version from these titles. Do not change crate versions by hand: release-please keeps a release pull
request open, and merging it tags and publishes the release.
