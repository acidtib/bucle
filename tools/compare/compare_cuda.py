#!/usr/bin/env python3
"""Check Pascal inference against Bucle's FP32 CPU oracle on Inkling 2 Mini."""

import argparse
import os
from pathlib import Path
import subprocess
import time

import numpy as np


VOCAB, WIDTH, VISITS, TOP = 200058, 2304, 48, 8
LIMIT = 1e-4
SHORT = [13225, 11, 2375, 0]
SECOND = [47, 787, 4328, 458, 8291, 30]
WRAP = [13225, 11, 2375, 0, 198, 47, 787, 4328] * 138


def compare(label, actual, oracle, *, logits=True, gate=True, row_base=0):
    if actual.shape != oracle.shape:
        raise ValueError(f"{label}: {actual.shape} != {oracle.shape}")
    worst = 0.0
    worst_row = 0
    differences = []
    for index, (left, right) in enumerate(zip(actual, oracle, strict=True)):
        if not (np.isfinite(left).all() and np.isfinite(right).all()):
            raise ValueError(f"{label}: nonfinite row {index}")
        left, right = left.astype(np.float64), right.astype(np.float64)
        error = np.linalg.norm(left - right) / max(np.linalg.norm(right), 1e-12)
        if error > worst:
            worst, worst_row = error, index
        if logits and left.argmax() != right.argmax():
            differences.append(row_base + index)
    passed = not differences and worst < LIMIT
    result = ("pass" if passed else "FAIL") if gate else "diagnostic"
    location = str(row_base + worst_row) if logits else str(divmod(worst_row, VISITS))
    argmax = len(differences) if logits else "n/a"
    print(f"| {label} | {len(oracle)} | {argmax} | {worst:.8g} | {location} | {result} |", flush=True)
    if differences and gate:
        print(f"{label}: argmax mismatch at {differences}", flush=True)
    return passed or not gate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--bucle", type=Path, default=Path("target/release/bucle"))
    parser.add_argument("--out", type=Path, default=Path("compare-output/milestone-2"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--cases", nargs="+", choices=("short", "second", "trace", "decode", "wrap"),
                        default=("short", "second", "trace", "decode", "wrap"))
    parser.add_argument("--reuse-cpu", action="store_true",
                        help="Reuse CPU dumps in --out only if model, prompts and oracle are unchanged.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, RAYON_NUM_THREADS=str(args.threads))

    def run(label, device, command, tokens, *, pin=None, dump=False, steps=0):
        path = args.out / f"{label}.f32"
        routes = args.out / f"{label}.i32"
        prefix = [args.bucle, command, args.model, "--device", device, "--binary",
                  "--tokens", *map(str, tokens)]
        if pin is not None:
            prefix.extend(("--routes", pin))
        if dump:
            prefix.extend(("--dump-routes", routes))
        if steps:
            prefix.extend(("--steps", str(steps)))
        if not (args.reuse_cpu and device == "cpu" and path.exists() and routes.exists()):
            started = time.monotonic()
            with path.open("wb") as out, path.with_suffix(".stderr").open("w") as err:
                result = subprocess.run(prefix, stdout=out, stderr=err, env=env)
            if result.returncode:
                raise RuntimeError(f"{label} failed: see {path.with_suffix('.stderr')}")
            print(f"{label}: {time.monotonic() - started:.2f}s", flush=True)
        columns = WIDTH if command == "trace" else VOCAB
        rows = (len(tokens) + steps) * (VISITS if command == "trace" else 1)
        if path.stat().st_size != rows * columns * 4:
            raise ValueError(f"invalid dump length: {path}")
        return np.memmap(path, dtype="<f4", mode="r", shape=(rows, columns)), routes

    def route_check(label, expected, actual, tokens, *, pinned):
        shape = (tokens, VISITS, TOP)
        if any(path.stat().st_size != tokens * VISITS * TOP * 4 for path in (expected, actual)):
            raise ValueError(f"{label}: invalid route dump length")
        left = np.memmap(expected, dtype="<i4", mode="r", shape=shape)
        right = np.memmap(actual, dtype="<i4", mode="r", shape=shape)
        differences = np.argwhere(np.any(left != right, axis=-1))
        # Ordering changes affect the FP32 sum but are distinct from picking different experts.
        sets = np.argwhere(np.any(np.sort(left, axis=-1) != np.sort(right, axis=-1), axis=-1))
        first = tuple(map(int, differences[0])) if len(differences) else None
        first_set = tuple(map(int, sets[0])) if len(sets) else None
        print(f"{label} routes: {len(differences)} ordered differences, first {first}; "
              f"{len(sets)} expert-set differences, first {first_set}", flush=True)
        return not pinned or len(differences) == 0

    def compare_prompt(label, tokens):
        trace = label == "trace"
        command = "trace" if trace else "logits"
        oracle, routes = run(f"{label}.cpu", "cpu", command, tokens, dump=True)
        pinned, selected = run(f"{label}.pinned", "cuda", command, tokens, pin=routes, dump=True)
        passed = compare(f"{label} pinned", pinned, oracle, logits=not trace)
        passed &= route_check(f"{label} pinned", routes, selected, len(tokens), pinned=True)
        if label == "wrap":
            passed &= compare("wrap pinned after first eviction", pinned[1024:], oracle[1024:],
                              row_base=1024)
        if not trace:
            unpinned, selected = run(f"{label}.unpinned", "cuda", command, tokens, dump=True)
            compare(f"{label} unpinned", unpinned, oracle, gate=False)
            route_check(f"{label} unpinned", routes, selected, len(tokens), pinned=False)
        return passed

    print("| Comparison | Rows | Argmax mismatches | Max relative L2 | Worst row or (token, visit) | Gate |")
    print("|---|---:|---:|---:|---|---|", flush=True)
    ok = True
    for label, tokens in [("short", SHORT), ("second", SECOND), ("trace", WRAP[:67])]:
        if label in args.cases:
            ok &= compare_prompt(label, tokens)

    if "decode" in args.cases:
        steps = 32
        oracle, routes = run("decode.cpu", "cpu", "decode", SHORT, steps=steps, dump=True)
        cached, selected = run("decode.pinned", "cuda", "decode", SHORT, pin=routes, steps=steps, dump=True)
        sequence = SHORT + [int(row.argmax()) for row in oracle[len(SHORT) - 1:-1]]
        recomputed, _ = run("decode.recomputed", "cuda", "logits", sequence, pin=routes)
        ok &= compare("decode prefill pinned", cached[:len(SHORT)], oracle[:len(SHORT)])
        ok &= compare("decode pinned vs oracle", cached[-steps:], oracle[-steps:],
                      row_base=len(SHORT))
        ok &= compare("decode pinned vs GPU recompute", cached[-steps:], recomputed[-steps:],
                      row_base=len(SHORT))
        ok &= route_check("decode pinned", routes, selected, len(sequence), pinned=True)
        unpinned, selected = run("decode.unpinned", "cuda", "decode", SHORT, steps=steps, dump=True)
        compare("decode unpinned", unpinned[-steps:], oracle[-steps:], gate=False,
                row_base=len(SHORT))
        route_check("decode unpinned", routes, selected, len(sequence), pinned=False)
    if "wrap" in args.cases:
        ok &= compare_prompt("wrap", WRAP)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
