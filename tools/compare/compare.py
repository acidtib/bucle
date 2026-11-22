#!/usr/bin/env python3
"""Compare the published Inkling 2 Mini Q8_0 model on CPU."""

import argparse
import os
from pathlib import Path
import subprocess
import time

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--llama-source", required=True, type=Path)
    parser.add_argument("--llama-build", required=True, type=Path)
    parser.add_argument("--bucle", default=Path("target/release/bucle"), type=Path)
    parser.add_argument("--out", default=Path("compare-output/run"), type=Path)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--ubatch", type=int, default=32)
    parser.add_argument("--cases", nargs="+", choices=["short", "second", "wrap", "decode", "trace"],
                        default=["short", "second", "wrap", "decode", "trace"])
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    lib = (args.llama_build / "bin").resolve()
    helper = args.out / "llama_dump"
    subprocess.run([
        "c++", "-std=c++20", "-O2", f"-I{args.llama_source / 'include'}",
        f"-I{args.llama_source / 'ggml/include'}", str(Path(__file__).with_name("llama_dump.cpp")),
        f"-L{lib}", f"-Wl,-rpath,{lib}", "-lllama", "-lggml-base", "-o", str(helper),
    ], check=True)
    env = dict(os.environ, RAYON_NUM_THREADS=str(args.threads))
    vocab, width, slots = 200058, 2304, 48

    def run(label, command, columns):
        path = args.out / f"{label}.f32"
        start = time.monotonic()
        with path.open("wb") as out, path.with_suffix(".stderr").open("w") as err:
            result = subprocess.run(command, stdout=out, stderr=err, env=env)
        if result.returncode:
            raise RuntimeError(f"{label} failed ({result.returncode}); see {path.with_suffix('.stderr')}")
        elapsed = time.monotonic() - start
        size = path.stat().st_size
        if not size or size % (4 * columns):
            raise ValueError(f"invalid dump length: {path}")
        print(f"{label}: {elapsed:.2f}s", flush=True)
        return np.memmap(path, dtype="<f4", mode="r", shape=(size // (4 * columns), columns))

    def bucle(label, command, tokens, columns=vocab, extra=()):
        return run(label, [args.bucle, command, args.model, "--binary", "--tokens",
                           *map(str, tokens), *extra], columns)

    def llama(label, command, tokens, prefill, columns=vocab):
        path = args.out / f"{label}.tokens"
        path.write_text(" ".join(map(str, tokens)) + "\n")
        return run(label, [helper.resolve(), command, args.model, path, str(prefill),
                           str(args.threads), str(args.ubatch)], columns)

    def compare(label, actual, reference):
        if actual.shape != reference.shape:
            raise ValueError(f"{label}: shapes differ: {actual.shape} vs {reference.shape}")
        max_abs, max_rel = 0.0, 0.0
        mismatches = []
        for index, (a, b) in enumerate(zip(actual, reference, strict=True)):
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError(f"{label}: nonfinite values at row {index}")
            diff = np.abs(a - b)
            max_abs = max(max_abs, float(diff.max()))
            max_rel = max(max_rel, float((diff / np.maximum(np.abs(b), 1e-6)).max()))
            if a.argmax() != b.argmax():
                mismatches.append(index)
        print(f"| {label} | {len(actual)} | {len(mismatches)} | {max_abs:.7g} | {max_rel:.7g} |", flush=True)
        if mismatches:
            print(f"{label} argmax mismatch positions (zero-based): {mismatches}", flush=True)
        return not mismatches, max_abs

    short = [13225, 11, 2375, 0]
    second = [47, 787, 4328, 458, 8291, 30]
    wrap = [13225, 11, 2375, 0, 198, 47, 787, 4328] * 138
    print("| Comparison | Rows | Argmax mismatches | Max abs | Max rel (floor 1e-6) |")
    print("|---|---:|---:|---:|---:|", flush=True)
    ok = True
    for label, tokens in [("short", short), ("second", second), ("wrap", wrap)]:
        if label in args.cases:
            expected = llama(f"{label}-llama", "logits", tokens, len(tokens))
            actual = bucle(f"{label}-bucle", "logits", tokens)
            if len(actual) != len(tokens):
                raise ValueError(f"prefill {label}: expected one logit row per token")
            ok &= compare(f"prefill {label}", actual, expected)[0]
    if "decode" in args.cases:
        steps = 16
        actual = bucle("decode-bucle", "decode", short, extra=("--steps", str(steps)))
        generated = [int(row.argmax()) for row in actual[len(short) - 1:-1]]
        if len(generated) != steps:
            raise ValueError("decode: expected one extra logit row per generated token")
        sequence = short + generated
        recompute = bucle("decode-recompute", "logits", sequence)
        reference = llama("decode-llama", "logits", sequence, len(short))
        # A fresh layer-major causal prefill gives each decode position its full prefix.
        for label, expected in [("recompute", recompute), ("llama", reference)]:
            match, difference = compare(f"decode vs {label}", actual[-steps:], expected[-steps:])
            ok &= match and (label != "recompute" or difference == 0.0)
        ok &= compare("decode prefill vs llama", actual[:len(short)], reference[:len(short)])[0]
        ok &= compare("generated greedy IDs vs llama", actual[len(short) - 1:-1],
                      reference[len(short) - 1:-1])[0]
        print(f"Generated IDs: {generated}", flush=True)
    if "trace" in args.cases:
        expected = llama("trace-llama", "trace", short, len(short), width)
        actual = bucle("trace-bucle", "trace", short, width)
        shape = (len(short), slots, width)
        expected = np.asarray(expected, dtype=np.float64).reshape(shape)
        actual = np.asarray(actual, dtype=np.float64).reshape(shape)
        errors = np.linalg.norm(actual - expected, axis=(0, 2)) / np.maximum(
            np.linalg.norm(expected, axis=(0, 2)), 1e-12)
        print("| Visit (execution order) | Relative L2 (all prompt positions) |")
        print("|---:|---:|")
        for visit, error in enumerate(errors):
            print(f"| {visit} | {error:.7g} |")
        ok &= bool(np.isfinite(errors).all())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
