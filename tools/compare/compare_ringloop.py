"""Compare RingLoop reference dumps with Bucle trace, logits and optional routes."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def read_dump(path, dtype, shape):
    itemsize = np.dtype(dtype).itemsize
    expected = math.prod(shape) * itemsize
    actual = path.stat().st_size
    if actual != expected:
        raise ValueError(f"{path}: expected {expected} bytes for {shape}, got {actual}")
    return np.memmap(path, dtype=dtype, mode="r", shape=tuple(shape))


def relative_l2(diff_sq, reference_sq):
    return math.sqrt(diff_sq) / max(math.sqrt(reference_sq), 1e-12)


def errors(actual, reference):
    actual = np.asarray(actual, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if not np.isfinite(actual).all() or not np.isfinite(reference).all():
        raise ValueError("nonfinite trace or logits")
    diff = actual - reference
    return float(np.square(diff).sum()), float(np.square(reference).sum()), float(np.abs(diff).max())


def dump_paths(directory, manifest):
    return {name: directory / entry["name"] for name, entry in manifest["files"].items()}


def compare(args):
    reference = json.loads((args.reference / "manifest.json").read_text())
    if reference["format"] != 1:
        raise ValueError("unsupported reference manifest format")
    files = reference["files"]
    reference_paths = dump_paths(args.reference, reference)
    if args.candidate is not None:
        candidate = json.loads((args.candidate / "manifest.json").read_text())
        for key in ("format", "revision", "tokens", "visits", "route_visits"):
            if candidate[key] != reference[key]:
                raise ValueError(f"manifests differ in {key}")
        for name, entry in files.items():
            for key in ("shape", "dtype"):
                if candidate["files"][name][key] != entry[key]:
                    raise ValueError(f"manifests differ in {name} {key}")
        candidate_paths = dump_paths(args.candidate, candidate)
    else:
        candidate_paths = {"trace": args.trace, "logits": args.logits, "routes": args.routes}

    def read_pair(name, dtype):
        entry = files[name]
        if entry["dtype"] != dtype:
            raise ValueError(f"unexpected dtype for {name}: {entry['dtype']}")
        return (read_dump(candidate_paths[name], dtype, entry["shape"]),
                read_dump(reference_paths[name], dtype, entry["shape"]))

    trace, expected_trace = read_pair("trace", "<f4")
    print("Visit  Layer  Pass  Relative L2")
    max_visit = 0.0
    for slot, visit in enumerate(reference["visits"]):
        diff_sq, reference_sq, _ = errors(trace[:, slot], expected_trace[:, slot])
        error = relative_l2(diff_sq, reference_sq)
        max_visit = max(max_visit, error)
        print(f"{slot:5d}  {visit['layer']:5d}  {visit['pass']:4d}  {error:.7g}")
    print(f"Max visit relative L2: {max_visit:.7g}")

    logits, expected_logits = read_pair("logits", "<f4")
    diff_sq, reference_sq, max_abs, matches = 0.0, 0.0, 0.0, 0
    for actual, expected in zip(logits, expected_logits, strict=True):
        row_diff_sq, row_reference_sq, row_max_abs = errors(actual, expected)
        diff_sq += row_diff_sq
        reference_sq += row_reference_sq
        max_abs = max(max_abs, row_max_abs)
        matches += int(actual.argmax() == expected.argmax())
    logits_l2 = relative_l2(diff_sq, reference_sq)
    top1 = matches / len(logits)
    print(f"Logits max abs: {max_abs:.7g}; relative L2: {logits_l2:.7g}")
    print(f"Top-1 agreement: {matches}/{len(logits)} ({top1:.2%})")

    checks = [
        ("max visit relative L2", args.max_visit_rel_l2, max_visit, False),
        ("logits max abs", args.max_logits_abs, max_abs, False),
        ("logits relative L2", args.max_logits_rel_l2, logits_l2, False),
        ("top-1 agreement", args.min_top1, top1, True),
    ]
    if candidate_paths.get("routes") is not None:
        entry = files["routes"]
        if entry["dtype"] != "<i4":
            raise ValueError(f"unexpected dtype for routes: {entry['dtype']}")
        expected = read_dump(reference_paths["routes"], "<i4", entry["shape"])
        shape = list(entry["shape"])
        if args.routes_layout == "all":
            shape[1] = len(reference["visits"])
        routes = read_dump(candidate_paths["routes"], "<i4", shape)
        if args.routes_layout == "all":
            routes = routes[:, reference["route_visits"]]
        ordered = (routes == expected).all(axis=-1)
        same_set = (np.sort(routes, axis=-1) == np.sort(expected, axis=-1)).all(axis=-1)
        agreement = float(same_set.mean())
        print(f"Route set agreement: {same_set.sum()}/{same_set.size} ({agreement:.2%}); "
              f"ordered agreement: {ordered.sum()}/{ordered.size} ({ordered.mean():.2%})")
        checks.append(("route set agreement", args.min_routes, agreement, True))

    ok = True
    for name, limit, value, minimum in checks:
        if limit is not None and (value < limit if minimum else value > limit):
            print(f"FAIL {name}: {value:.7g}, {'minimum' if minimum else 'maximum'} {limit:.7g}")
            ok = False
    return 0 if ok else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="reference dump directory")
    parser.add_argument("--candidate", type=Path, help="compare another reference dump directory")
    parser.add_argument("--trace", type=Path, help="Bucle --binary trace output")
    parser.add_argument("--logits", type=Path, help="Bucle --binary logits or decode output")
    parser.add_argument("--routes", type=Path, help="optional Bucle I32 route dump")
    parser.add_argument("--routes-layout", choices=("moe", "all"), default="moe",
                        help="Bucle route rows include MoE visits only (default) or all visits")
    parser.add_argument("--max-visit-rel-l2", type=float)
    parser.add_argument("--max-logits-abs", type=float)
    parser.add_argument("--max-logits-rel-l2", type=float)
    parser.add_argument("--min-top1", type=float, help="minimum match fraction in [0, 1]")
    parser.add_argument("--min-routes", type=float, help="minimum route set match fraction in [0, 1]")
    args = parser.parse_args()
    if args.candidate is None:
        if args.trace is None or args.logits is None:
            parser.error("provide --trace and --logits, or --candidate")
        if args.min_routes is not None and args.routes is None:
            parser.error("--min-routes requires --routes or --candidate")
    else:
        explicit_dumps = any(path is not None for path in (args.trace, args.logits, args.routes))
        if explicit_dumps or args.routes_layout != "moe":
            parser.error("--candidate cannot be combined with Bucle dump options")
    for limit in (args.max_visit_rel_l2, args.max_logits_abs, args.max_logits_rel_l2):
        if limit is not None and (not math.isfinite(limit) or limit < 0):
            parser.error("maximum thresholds must be finite and nonnegative")
    for limit in (args.min_top1, args.min_routes):
        if limit is not None and not 0 <= limit <= 1:
            parser.error("minimum agreement thresholds must be in [0, 1]")
    try:
        return compare(args)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
