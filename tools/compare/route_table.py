#!/usr/bin/env python3
"""Turn a route dump into the per-visit expert histogram `bucle plan` reads."""

import argparse
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("routes", type=Path, help="--dump-routes output: int32 [tokens, visits, top]")
parser.add_argument("--visits", type=int, required=True)
parser.add_argument("--top", type=int, required=True)
parser.add_argument("--experts", type=int, required=True)
parser.add_argument("--decode", type=int, required=True, help="decode steps at the end of the dump")
parser.add_argument("out", type=Path)
args = parser.parse_args()

routes = np.fromfile(args.routes, dtype="<i4").reshape(-1, args.visits, args.top)
if routes.min() < 0 or routes.max() >= args.experts or not 0 <= args.decode <= len(routes):
    raise SystemExit("route dump does not match --experts or --decode")


def counts(part):
    table = np.zeros((args.visits, args.experts), dtype=np.int64)
    for visit in range(args.visits):
        table[visit] = np.bincount(part[:, visit].ravel(), minlength=args.experts)
    return table


lines = [f"{len(routes)} {args.decode} {args.visits} {args.experts}"]
for table in (counts(routes), counts(routes[len(routes) - args.decode:])):
    lines.extend(" ".join(map(str, row)) for row in table)
args.out.write_text("\n".join(lines) + "\n")
