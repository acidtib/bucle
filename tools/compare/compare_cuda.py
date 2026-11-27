#!/usr/bin/env python3
"""Check Pascal inference against Bucle's FP32 CPU oracle on Inkling 2 Mini."""

import argparse
import filecmp
import os
from pathlib import Path
import subprocess
import time

import numpy as np


VOCAB, WIDTH, VISITS, TOP = 200058, 2304, 48, 8
LIMIT = 1e-4
# Per-visit activations and the 1,104-token wrap case sum more expert routes in GPU order
# than the oracle's CPU order once prefill stages misses on the GPU. That drift reaches
# about 1.3e-4 on a single sensitive row with no argmax change, so those gates allow 2e-4
# (issue #30, docs/milestone-6-report.md). Real cache or routing bugs show up far larger.
DRIFT_LIMIT = 2e-4
SHORT = [13225, 11, 2375, 0]
SECOND = [47, 787, 4328, 458, 8291, 30]
WRAP = [13225, 11, 2375, 0, 198, 47, 787, 4328] * 138
PROMPTS = Path(__file__).parent / "prompts"
REALISTIC = ("prose", "code", "chat")


def compare(label, actual, oracle, *, logits=True, gate=True, row_base=0, limit=LIMIT):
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
    passed = not differences and worst < limit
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
    parser.add_argument("--cases", nargs="+", choices=("short", "second", "trace", "decode", "wrap", *REALISTIC),
                        default=("short", "second", "trace", "decode", "wrap"))
    parser.add_argument("--expert-cache-mib", type=int, default=0,
                        help="Expert cache budget in MiB on GPU 0; every other GPU is sized "
                             "automatically. Zero keeps every expert on the CPU.")
    parser.add_argument("--experts", type=Path,
                        help="Native expert sidecar from bucle convert-experts, used by both devices.")
    parser.add_argument("--cpu-dir", type=Path, help="Directory for shared CPU oracle dumps.")
    parser.add_argument("--oracle-only", action="store_true", help="Generate only the CPU dumps.")
    parser.add_argument("--kv-format", choices=("f32", "f16", "q8_0"), default="f32",
                        help="K/V cache format for CUDA runs. The 1e-4 and 2e-4 gates need "
                             "the exact F32 path; F16 and Q8_0 are diagnostic and judged "
                             "with compare_logits_quality.py.")
    parser.add_argument("--prefill-activations", choices=("f32", "q8_0"), default="f32",
                        help="Prefill activation precision for CUDA runs. The gates need f32; "
                             "Bucle's default q8_0 is judged with compare_logits_quality.py.")
    parser.add_argument("--skip-unpinned", action="store_true")
    parser.add_argument("--reuse-cpu", action="store_true",
                        help="Reuse CPU dumps in --out only if model, prompts and oracle are unchanged.")
    args = parser.parse_args()
    # F16 and Q8_0 store K/V at reduced precision, so the exact F32 oracle gates cannot
    # pass; keep the same tables as diagnostics and judge quality with
    # compare_logits_quality.py.
    gate = args.kv_format == "f32" and args.prefill_activations == "f32"
    args.out.mkdir(parents=True, exist_ok=True)
    cpu_dir = args.cpu_dir or args.out
    cpu_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, RAYON_NUM_THREADS=str(args.threads))

    def run(label, device, command, tokens, *, pin=None, dump=False, steps=0):
        directory = cpu_dir if device == "cpu" else args.out
        path = directory / f"{label}.f32"
        routes = directory / f"{label}.i32"
        prefix = [args.bucle, command, args.model, "--device", device, "--binary",
                  "--tokens", *map(str, tokens)]
        if args.experts:
            prefix.extend(("--experts", args.experts))
        if device == "cuda":
            prefix.extend(("--expert-cache-mib", str(args.expert_cache_mib)))
            prefix.extend(("--kv-format", args.kv_format))
            prefix.extend(("--prefill-activations", args.prefill_activations))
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
        if args.oracle_only:
            return True
        pinned, selected = run(f"{label}.pinned", "cuda", command, tokens, pin=routes, dump=True)
        passed = compare(f"{label} pinned", pinned, oracle, logits=not trace, gate=gate,
                         limit=DRIFT_LIMIT if label in ("trace", "wrap") else LIMIT)
        passed &= route_check(f"{label} pinned", routes, selected, len(tokens), pinned=True)
        if label == "wrap":
            passed &= compare("wrap pinned after first eviction", pinned[1024:], oracle[1024:],
                              row_base=1024, gate=gate)
        if not trace and not args.skip_unpinned:
            unpinned, selected = run(f"{label}.unpinned", "cuda", command, tokens, dump=True)
            compare(f"{label} unpinned", unpinned, oracle, gate=False)
            route_check(f"{label} unpinned", routes, selected, len(tokens), pinned=False)
        return passed

    if not gate:
        print("F16 K/V: 1e-4 and 2e-4 rows are diagnostic; judge F16 quality with "
              "compare_logits_quality.py.", flush=True)
    print("| Comparison | Rows | Argmax mismatches | Max relative L2 | Worst row or (token, visit) | Gate |")
    print("|---|---:|---:|---:|---|---|", flush=True)
    ok = True
    for label, tokens in [("short", SHORT), ("second", SECOND), ("trace", WRAP[:67])]:
        if label in args.cases:
            ok &= compare_prompt(label, tokens)

    if "decode" in args.cases:
        steps = 32
        oracle, routes = run("decode.cpu", "cpu", "decode", SHORT, steps=steps, dump=True)
        if not args.oracle_only:
            cached, selected = run("decode.pinned", "cuda", "decode", SHORT, pin=routes, steps=steps, dump=True)
            sequence = SHORT + [int(row.argmax()) for row in oracle[len(SHORT) - 1:-1]]
            recomputed, _ = run("decode.recomputed", "cuda", "logits", sequence, pin=routes)
            ok &= compare("decode prefill pinned", cached[:len(SHORT)], oracle[:len(SHORT)], gate=gate)
            ok &= compare("decode pinned vs oracle", cached[-steps:], oracle[-steps:],
                          row_base=len(SHORT), gate=gate)
            ok &= compare("decode pinned vs GPU recompute", cached[-steps:], recomputed[-steps:],
                          row_base=len(SHORT), gate=gate)
            ok &= route_check("decode pinned", routes, selected, len(sequence), pinned=True)
            if args.expert_cache_mib:
                run("decode.repeated", "cuda", "decode", SHORT, pin=routes, steps=steps, dump=True)
                for suffix in ("f32", "i32"):
                    identical = filecmp.cmp(args.out / f"decode.pinned.{suffix}",
                                            args.out / f"decode.repeated.{suffix}", shallow=False)
                    print(f"cache determinism ({suffix}): {'pass' if identical else 'FAIL'}", flush=True)
                    ok &= identical
            # Cache off: 16+ token prefills use tiled projections (#26), so decode matches a recompute only within the gate, not bit for bit; the CUDA session tests cover verification chunks.
            if not args.skip_unpinned:
                unpinned, selected = run("decode.unpinned", "cuda", "decode", SHORT, steps=steps, dump=True)
                compare("decode unpinned", unpinned[-steps:], oracle[-steps:], gate=False,
                        row_base=len(SHORT))
                route_check("decode unpinned", routes, selected, len(sequence), pinned=False)
    if "wrap" in args.cases:
        ok &= compare_prompt("wrap", WRAP)
    for label in REALISTIC:
        if label in args.cases:
            tokens = list(map(int, (PROMPTS / f"{label}.txt").read_text().split()))
            ok &= compare_prompt(label, tokens)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
