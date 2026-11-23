#!/usr/bin/env python3
"""Replay a route dump through a copy of the GPU expert cache policy.

The policy in crates/bucle-engine/src/cuda/expert_cache.rs is plain host logic, so its hit
rate for any budget follows from the routes alone. This predicts hit rates for
budgets that do not fit on one 8 GB card (for example two cards).

Check it first: at a budget that does fit, the predicted hits must equal the
`expert cache:` lines that `bucle bench` prints for the same run.

Usage: simulate_cache.py ROUTES.i32 --prefill N [--format native|q8] [--budgets MIB ...]
"""

import argparse
from collections import defaultdict

import numpy as np

BATCH = 256  # The engine's PREFILL_CHUNK (crates/bucle-engine/src/cuda.rs).
AGE_INTERVAL = 128
TOP = 8
EXPERTS = 128
MIB = 1024 * 1024

# Physical layer of each visit for Inkling 2 Mini: prelude 0-5, core 6-17 three
# times, coda 18-23 (docs/inkling-2-mini.md).
VISIT_LAYERS = list(range(6)) + list(range(6, 18)) * 3 + list(range(18, 24))

# Bytes per expert (gate/up plus down), repacked. Native: NVFP4 layers 0-19 and MXFP8
# layers 20-23 (docs/inkling-2-mini.md section 9). Q8_0: every layer.
FORMATS = {
    "native": [4_497_408] * 20 + [8_211_456] * 4,
    "q8": [8_460_288] * 24,
}


class Policy:
    """Mirror of `Policy` (plan and install), including its tie rules.

    `recent` ages every AGE_INTERVAL positions and ranks decode visits, which drift
    away from the prompt. `total` is never aged and ranks prefill visits: a prefill
    chunk is a slice of the whole prompt, so earlier chunks predict the next one.
    """

    def __init__(self, sizes, budget, admissions=1):
        self.admissions = admissions
        formats = sorted(set(sizes))
        demand = {size: sum(EXPERTS * size for s in sizes if s == size) for size in formats}
        total = sum(demand.values())
        self.class_of = {}
        self.ranges = []
        start = 0
        for size in formats:
            share = budget * demand[size] // total
            count = min(share // size, demand[size] // size)
            if count == 0:
                continue
            self.class_of[size] = len(self.ranges)
            self.ranges.append(range(start, start + count))
            start += count
        self.classes = [self.class_of.get(size) for size in sizes]
        self.resident = [None] * start  # (key, last_visit)
        self.lookup = {}
        self.recent = [[0] * EXPERTS for _ in sizes]
        self.total = [[0] * EXPERTS for _ in sizes]
        self.visit = 0
        self.epoch = 0

    def plan(self, layer, position, prefill, groups):
        """groups: (expert, routes) sorted by expert. Returns (hits, admissions)."""
        self.visit += 1
        cls = self.classes[layer]
        if cls is None:
            return 0, []
        epoch = position // AGE_INTERVAL
        if epoch > self.epoch:
            shift = epoch - self.epoch
            for row in self.recent:
                for index, count in enumerate(row):
                    row[index] = count >> shift if shift < 64 else 0
            self.epoch = epoch
        recent = self.recent[layer]
        total = self.total[layer]
        hits = 0
        candidates = []
        for expert, routes in groups:
            recent[expert] += routes
            total[expert] += routes
            slot = self.lookup.get((layer, expert))
            if slot is not None:
                hits += routes
                key, _ = self.resident[slot]
                self.resident[slot] = (key, self.visit)
            else:
                candidates.append((total[expert] if prefill else recent[expert], expert))
        # The engine keeps the first expert with the highest count; a stable sort on
        # descending count gives the same first choice.
        candidates.sort(key=lambda candidate: -candidate[0])
        admissions = []
        taken = set()
        slots = self.ranges[cls]
        for count, expert in candidates[: self.admissions]:
            key = (layer, expert)
            empty = next((slot for slot in slots if self.resident[slot] is None and slot not in taken), None)
            if empty is not None:
                admissions.append((empty, key))
                taken.add(empty)
                continue
            victim = None
            for slot in slots:
                if slot in taken:
                    continue
                (rlayer, rexpert), last = self.resident[slot]
                if last == self.visit:
                    continue
                priority = ((self.total if prefill else self.recent)[rlayer][rexpert], last)
                if victim is None or priority < victim[0]:
                    victim = (priority, slot)
            if victim is not None and count > victim[0][0]:
                admissions.append((victim[1], key))
                taken.add(victim[1])
        return hits, admissions

    def install(self, admission):
        slot, key = admission
        previous = self.resident[slot]
        if previous is not None:
            del self.lookup[previous[0]]
        self.resident[slot] = (key, self.visit)
        self.lookup[key] = slot


def simulate(routes, prefill, sizes, budget, admissions, decode_admissions):
    policy = Policy(sizes, budget, admissions)
    tokens = routes.shape[0]
    phases = {"prefill": [0, 0, 0], "decode": [0, 0, 0]}  # hits, routes, uploads
    # Prefill runs in chunks of BATCH tokens, then decode one token at a time.
    chunks = [(start, min(start + BATCH, prefill)) for start in range(0, prefill, BATCH)]
    chunks += [(token, token + 1) for token in range(prefill, tokens)]
    for begin, end in chunks:
        phase = phases["prefill" if begin < prefill else "decode"]
        # The engine admits more per visit only for chunks of more than one token.
        policy.admissions = admissions if end - begin > 1 else decode_admissions
        for visit, layer in enumerate(VISIT_LAYERS):
            counts = defaultdict(int)
            for expert in routes[begin:end, visit].ravel():
                counts[int(expert)] += 1
            groups = sorted(counts.items())
            hits, admitted = policy.plan(layer, begin, end - begin > 1, groups)
            phase[0] += hits
            phase[1] += (end - begin) * TOP
            for admission in admitted:
                policy.install(admission)
                phase[2] += 1
    return phases


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("routes")
    parser.add_argument("--prefill", type=int, required=True, help="Prompt tokens in the dump.")
    parser.add_argument("--format", choices=FORMATS, default="native")
    parser.add_argument("--budgets", type=int, nargs="+", default=[4096])
    parser.add_argument("--admissions", type=int, default=32,
                        help="Experts admitted per multi-token visit (engine: PREFILL_ADMISSIONS).")
    parser.add_argument("--decode-admissions", type=int, default=1,
                        help="Experts admitted per single-token visit (engine: 1).")
    args = parser.parse_args()
    routes = np.fromfile(args.routes, dtype="<i4").reshape(-1, len(VISIT_LAYERS), TOP)
    sizes = FORMATS[args.format]
    for budget in args.budgets:
        phases = simulate(routes, args.prefill, sizes, budget * MIB, args.admissions,
                          args.decode_admissions)
        line = [f"{budget:>6} MiB"]
        for name, (hits, total, uploads) in phases.items():
            if total:
                line.append(f"{name} {hits / total:6.2%} hits ({hits}/{total}), {uploads} uploads")
        print("  ".join(line))


if __name__ == "__main__":
    main()
