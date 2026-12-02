## Summary

What problem does this solve, how, and why does it matter?
Use "Closes #123" for each issue resolved.

## Testing

What you ran and what it showed. Name the GPUs (or CPU only) and the GGUF.

- Gates: `tools/compare/gates.sh` result, and any oracle runs (short, second, trace, decode; wrap or
  chat when attention, the K/V rings or positions change).
- Numerics: byte-identical to the previous build (`cmp`), or changed on purpose, and why.
- Quality: `tools/compare/quality.sh` against Q8_0, for lossy options.
- Speed: `tools/compare/bench.sh` before and after, for performance work.

Leave out lines that do not apply.

## Self-review

- [ ] I've reviewed my diff for correctness, reliability and performance.
- [ ] `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` (with and without
      `--features cuda`) and `cargo test` pass.
- [ ] The comment check in `CONTRIBUTING.md` prints nothing.
- [ ] Tests cover the new or changed behavior, including reset, reuse and error paths.
- [ ] No model weights, GGUF or safetensors files, or tensor dumps are committed.
