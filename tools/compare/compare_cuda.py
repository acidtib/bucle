#!/usr/bin/env python3
"""Check Pascal inference against Bucle's FP32 CPU oracle on Inkling 2 Mini."""

import argparse
import filecmp
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np


VOCAB, WIDTH, VISITS, TOP = 200058, 2304, 48, 8
LIMIT = 1e-4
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


def file_sha256(path, memo):
    path = path.resolve()
    stat = path.stat()
    key = f"{path}:{stat.st_size}:{stat.st_mtime_ns}"
    known = json.loads(memo.read_text()) if memo.exists() else {}
    if key not in known:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            while block := source.read(1 << 24):
                digest.update(block)
        known[key] = digest.hexdigest()
        partial = memo.with_suffix(".partial")
        partial.write_text(json.dumps(known, indent=1, sort_keys=True))
        partial.replace(memo)
    return known[key]


PATH_OPTIONS = ("--experts", "--routes", "--dump-routes")


def portable_command(command):
    result = []
    skip = False
    for index, part in enumerate(command):
        if skip:
            result.append("<path>")
            skip = False
        elif index == 1:
            result.append("<path>")
        elif part in PATH_OPTIONS:
            result.append(part)
            skip = True
        else:
            result.append(part)
    return result


def check_oracle(label, manifest, logits, routes, provenance, dump):
    try:
        stored = json.loads(manifest.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"{label}: cannot read oracle manifest {manifest}: {error}") from None
    stored_command = stored.get("command") if isinstance(stored, dict) else None
    if not isinstance(stored_command, list) or not all(
            isinstance(part, str) for part in stored_command):
        raise ValueError(f"{label}: invalid oracle manifest {manifest}")
    if stored.get("model") != provenance["model"]:
        raise ValueError(f"{label}: oracle model hash does not match {logits}")
    if stored.get("experts") != provenance["experts"]:
        raise ValueError(f"{label}: oracle experts hash does not match {logits}")
    if portable_command(stored_command) != portable_command(provenance["command"]):
        raise ValueError(f"{label}: oracle command does not match {logits}")
    if logits.stat().st_size != provenance["logits"]:
        raise ValueError(f"invalid dump length: {logits}")
    if dump and routes.stat().st_size != provenance["routes"]:
        raise ValueError(f"invalid route dump length: {routes}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--bucle", type=Path, default=Path("target/release/bucle"))
    parser.add_argument("--out", type=Path, default=Path("compare-output/milestone-2"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--cases", nargs="+", choices=("short", "second", "trace", "decode", "wrap", *REALISTIC),
                        default=("short", "second", "trace", "decode"))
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
    reuse = parser.add_mutually_exclusive_group()
    reuse.add_argument("--reuse-cpu", action="store_true",
                       help="Reuse CPU dumps only when their manifest matches the binary, model, experts and command.")
    reuse.add_argument("--accept-cpu-oracle", action="store_true",
                       help="Accept existing CPU dumps from another machine when their manifest model, "
                            "experts and non-path command arguments match; fail instead of regenerating.")
    args = parser.parse_args()
    gate = args.kv_format == "f32" and args.prefill_activations == "f32"
    args.out.mkdir(parents=True, exist_ok=True)
    cpu_dir = args.cpu_dir or args.out
    cpu_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, RAYON_NUM_THREADS=str(args.threads))
    memo = cpu_dir / "sha256.json"
    identity = {
        "bucle": file_sha256(args.bucle, memo),
        "model": file_sha256(args.model, memo),
        "experts": file_sha256(args.experts, memo) if args.experts else None,
    }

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
        columns = WIDTH if command == "trace" else VOCAB
        rows = (len(tokens) + steps) * (VISITS if command == "trace" else 1)
        stderr = path.with_suffix(".stderr")
        manifest = path.with_suffix(".manifest.json")
        provenance = dict(identity, command=[str(part) for part in prefix[1:]],
                          logits=rows * columns * 4,
                          routes=(len(tokens) + steps) * VISITS * TOP * 4 if dump else None)
        if device == "cpu" and args.accept_cpu_oracle:
            check_oracle(label, manifest, path, routes, provenance, dump)
            reused = True
        else:
            reused = (args.reuse_cpu and device == "cpu" and manifest.exists()
                      and json.loads(manifest.read_text()) == provenance)
        if args.reuse_cpu and device == "cpu" and not reused:
            print(f"{label}: no matching oracle manifest, regenerating", flush=True)
        if not reused:
            partial = path.with_name(path.name + ".partial")
            partial_routes = routes.with_name(routes.name + ".partial")
            partial_stderr = stderr.with_name(stderr.name + ".partial")
            partial.unlink(missing_ok=True)
            partial_routes.unlink(missing_ok=True)
            spawn = list(prefix)
            if dump:
                spawn[spawn.index("--dump-routes") + 1] = partial_routes
            started = time.monotonic()
            with partial.open("wb") as out, partial_stderr.open("w") as err:
                result = subprocess.run(spawn, stdout=out, stderr=err, env=env)
            if result.returncode:
                partial.unlink(missing_ok=True)
                partial_routes.unlink(missing_ok=True)
                raise RuntimeError(f"{label} failed: see {partial_stderr}")
            print(f"{label}: {time.monotonic() - started:.2f}s", flush=True)
            if partial.stat().st_size != provenance["logits"]:
                partial.unlink(missing_ok=True)
                partial_routes.unlink(missing_ok=True)
                raise ValueError(f"invalid dump length: {partial}")
            if dump and partial_routes.stat().st_size != provenance["routes"]:
                partial.unlink(missing_ok=True)
                partial_routes.unlink(missing_ok=True)
                raise ValueError(f"invalid route dump length: {partial_routes}")
            if device == "cpu":
                partial_manifest = manifest.with_name(manifest.name + ".partial")
                partial_manifest.write_text(json.dumps(provenance, indent=1))
            partial.replace(path)
            if dump:
                partial_routes.replace(routes)
            else:
                routes.unlink(missing_ok=True)
            partial_stderr.replace(stderr)
            if device == "cpu":
                partial_manifest.replace(manifest)
        else:
            if path.stat().st_size != provenance["logits"]:
                raise ValueError(f"invalid dump length: {path}")
            if dump and routes.stat().st_size != provenance["routes"]:
                raise ValueError(f"invalid route dump length: {routes}")
        return np.memmap(path, dtype="<f4", mode="r", shape=(rows, columns)), routes

    def route_check(label, expected, actual, tokens, *, pinned):
        shape = (tokens, VISITS, TOP)
        if any(path.stat().st_size != tokens * VISITS * TOP * 4 for path in (expected, actual)):
            raise ValueError(f"{label}: invalid route dump length")
        left = np.memmap(expected, dtype="<i4", mode="r", shape=shape)
        right = np.memmap(actual, dtype="<i4", mode="r", shape=shape)
        differences = np.argwhere(np.any(left != right, axis=-1))
        sets = np.argwhere(np.any(np.sort(left, axis=-1) != np.sort(right, axis=-1), axis=-1))
        first = tuple(map(int, differences[0])) if len(differences) else None
        first_set = tuple(map(int, sets[0])) if len(sets) else None
        print(f"{label} routes: {len(differences)} ordered differences, first {first}; "
              f"{len(sets)} expert-set differences, first {first_set}", flush=True)
        return not pinned or len(differences) == 0

    def compare_prompt(label, tokens):
        trace = label == "trace"
        command = "trace" if trace else "logits"
        limit = DRIFT_LIMIT if label in ("trace", "wrap") else LIMIT
        oracle, routes = run(f"{label}.cpu", "cpu", command, tokens, dump=True)
        if args.oracle_only:
            return True
        pinned, selected = run(f"{label}.pinned", "cuda", command, tokens, pin=routes, dump=True)
        passed = compare(f"{label} pinned", pinned, oracle, logits=not trace, gate=gate,
                         limit=limit)
        passed &= route_check(f"{label} pinned", routes, selected, len(tokens), pinned=True)
        if label == "wrap":
            passed &= compare("wrap pinned after first eviction", pinned[1024:], oracle[1024:],
                              row_base=1024, gate=gate, limit=limit)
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
            fast, _ = run("decode.fast", "cuda", "decode", SHORT, pin=routes, steps=steps)
            ok &= compare("decode fast path vs oracle", fast[-steps:], oracle[-steps:],
                          row_base=len(SHORT), gate=gate)
            ok &= compare("decode fast path vs recorded", fast[-steps:], cached[-steps:],
                          row_base=len(SHORT), gate=gate)
            if args.expert_cache_mib:
                report = (args.out / "decode.fast.stderr").read_text()
                expected = f"cached decode path: {steps} of {steps} steps"
                took = expected in report
                print(f"decode fast path taken: {'pass' if took else 'FAIL'}", flush=True)
                ok &= took
                run("decode.repeated", "cuda", "decode", SHORT, pin=routes, steps=steps)
                repeated = (args.out / "decode.repeated.stderr").read_text()
                took = expected in repeated
                print(f"repeated fast path taken: {'pass' if took else 'FAIL'}", flush=True)
                ok &= took
                identical = filecmp.cmp(args.out / "decode.fast.f32",
                                        args.out / "decode.repeated.f32", shallow=False)
                print(f"cache determinism (f32): {'pass' if identical else 'FAIL'}", flush=True)
                ok &= identical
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
