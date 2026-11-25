#!/usr/bin/env python3
"""Replay a route dump through a copy of the GPU expert cache policy.

The policy in crates/bucle-engine/src/cuda/expert_cache.rs is plain host logic, so its hit
rate for any budget follows from the routes alone. This predicts hit rates for
budgets that do not fit on one 8 GB card (for example two cards).

The engine preloads its expert cache at load in (expert, layer) order; `--preload`
mirrors that. It fills every slot on every device, so preloaded experts keep their
slot-count split across the cards. It is off by default so numbers recorded before
the preload still reproduce.

Check it first: at a budget that does fit, the predicted hits must equal the
`expert cache:` lines that `bucle bench` prints for the same run.

`--device-slots 624 1352` replays a pool with those slot counts per device, using the
numbers the engine prints at startup, and reports how the hit experts spread over the
cards.

Usage: simulate_cache.py ROUTES.i32 --prefill N [--format native|q8] [--preload]
       [--budgets MIB ... | --device-slots SLOTS ...]
"""

import argparse
from collections import defaultdict
from fractions import Fraction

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

    `devices` is one CUDA device per slot, listed in device order and all device 0 by
    default; when given, its slot counts define the pool and `budget` is ignored.
    Admissions go to the least-loaded device for the visit's layer, as in the engine:
    filling slots in device order put a layer's hot experts on one card. In a decode
    trace on two GTX 1080s GPU 1 ran 7.6 ms of expert kernels per token against 2.9 ms
    on GPU 0, and each visit waits for the slower card. Replaying the prose prompt's
    routes (2,000 tokens plus 256 decode steps, 624 + 1,352 slots), the balance cut the
    per-visit maximum of experts on one device in decode from 74,833 to 64,450 (sum
    over visits), with hits and uploads unchanged.
    """

    def __init__(self, sizes, budget=None, admissions=1, devices=None):
        self.admissions = admissions
        formats = sorted(set(sizes))
        demand = {size: sum(EXPERTS * size for s in sizes if s == size) for size in formats}
        total_demand = sum(demand.values())
        capacity = {size: demand[size] // size for size in formats}
        layers = {size: sum(1 for s in sizes if s == size) for size in formats}
        total_layers = len(sizes)
        self.class_of = {}
        self.class_slots = []
        slot_devices = []
        held = {size: 0 for size in formats}
        if devices is None:
            allocated = {0: budget}
        else:
            allocated = {}
            for device in devices:
                allocated[device] = allocated.get(device, 0) + 1
        for device, amount in sorted(allocated.items()):
            if devices is None:
                counts = {size: amount * demand[size] // total_demand // size
                          for size in formats}
            else:
                # The engine splits a device's byte budget by each format's share of
                # expert bytes, which is a split by how many layers use the format.
                # Largest remainders keep the device's given slot count.
                counts = {size: amount * layers[size] // total_layers for size in formats}
                leftover = amount - sum(counts.values())
                order = sorted(formats,
                               key=lambda size: (-(amount * layers[size] % total_layers), size))
                for size in order:
                    if leftover == 0:
                        break
                    if held[size] + counts[size] < capacity[size]:
                        counts[size] += 1
                        leftover -= 1
            for size in formats:
                count = min(counts[size], capacity[size] - held[size])
                if count <= 0:
                    continue
                held[size] += count
                if size not in self.class_of:
                    self.class_of[size] = len(self.class_slots)
                    self.class_slots.append([])
                start = len(slot_devices)
                self.class_slots[self.class_of[size]].extend(range(start, start + count))
                slot_devices.extend([device] * count)
        self.devices = slot_devices
        self.classes = [self.class_of.get(size) for size in sizes]
        self.resident = [None] * len(slot_devices)  # (key, last_visit)
        self.lookup = {}
        self.recent = [[0] * EXPERTS for _ in sizes]
        self.total = [[0] * EXPERTS for _ in sizes]
        self.visit = 0
        self.epoch = 0

    def preload(self):
        """Fill the empty slots of every class on every device, in (expert, layer) order.

        Mirrors `Policy::preload`: expert 0 of every layer in the class, then expert
        1, and so on. Each key goes to a device whose share of this layer's preloaded
        experts is lowest against that device's slot count in the class, ties to the
        lower ordinal, so every layer splits across devices in proportion to their
        slots.

        This replay no longer matches the engine's upload counts exactly (a 2,000-token
        code prompt: 3,048 simulated against 3,094 engine prefill uploads), so use it
        for direction, not exact counts.
        """
        for cls, slots in enumerate(self.class_slots):
            devices = sorted({self.devices[slot] for slot in slots})
            device_slots = {device: sum(1 for slot in slots if self.devices[slot] == device)
                            for device in devices}
            empty = {device: 0 for device in devices}
            for slot in slots:
                if self.devices[slot] in empty and self.resident[slot] is None:
                    empty[self.devices[slot]] += 1
            layers = [layer for layer, layer_class in enumerate(self.classes)
                      if layer_class == cls]
            experts = max((len(self.recent[layer]) for layer in layers), default=0)
            keys = [(expert, layer) for expert in range(experts) for layer in layers
                    if expert < len(self.recent[layer])]
            placed = defaultdict(lambda: defaultdict(int))
            for expert, layer in keys[:sum(empty.values())]:
                device = min((device for device in devices if empty[device] > 0),
                             key=lambda device: Fraction(placed[layer][device],
                                                         device_slots[device]))
                slot = next(slot for slot in slots
                            if self.devices[slot] == device
                            and self.resident[slot] is None)
                self.install((slot, (layer, expert)))
                empty[device] -= 1
                placed[layer][device] += 1

    def plan(self, layer, position, prefill, groups):
        """groups: (expert, routes) sorted by expert.

        Returns (hit routes, admissions, hit experts per device).
        """
        self.visit += 1
        cls = self.classes[layer]
        if cls is None:
            return 0, [], {}
        epoch = position // AGE_INTERVAL
        if epoch > self.epoch:
            shift = epoch - self.epoch
            for row in self.recent:
                for index, count in enumerate(row):
                    row[index] = count >> shift if shift < 64 else 0
            self.epoch = epoch
        recent = self.recent[layer]
        total = self.total[layer]
        ranking = total if prefill else recent
        slots = self.class_slots[cls]
        # This layer's load on every device of the class: the ranking counts of its
        # experts resident there, as in the engine.
        loads = {}
        for slot in slots:
            device = self.devices[slot]
            loads.setdefault(device, 0)
            resident = self.resident[slot]
            if resident is not None and resident[0][0] == layer:
                loads[device] += ranking[resident[0][1]]
        hits = 0
        device_hits = {}
        candidates = []
        for expert, routes in groups:
            recent[expert] += routes
            total[expert] += routes
            slot = self.lookup.get((layer, expert))
            if slot is not None:
                hits += routes
                device = self.devices[slot]
                device_hits[device] = device_hits.get(device, 0) + 1
                key, _ = self.resident[slot]
                self.resident[slot] = (key, self.visit)
            else:
                candidates.append((ranking[expert], expert))
        # The engine keeps the first expert with the highest count; a stable sort on
        # descending count gives the same first choice.
        candidates.sort(key=lambda candidate: -candidate[0])
        admissions = []
        taken = set()
        for count, expert in candidates[: self.admissions]:
            key = (layer, expert)
            # Empty slots go to the least-loaded device for this layer; ties to the
            # lower device, and the first empty slot on it (the engine's rule).
            empty = None
            for slot in slots:
                if self.resident[slot] is not None or slot in taken:
                    continue
                device = self.devices[slot]
                priority = (loads[device], device)
                if empty is None or priority < empty[0]:
                    empty = (priority, slot)
            if empty is not None:
                slot = empty[1]
                admissions.append((slot, key))
                taken.add(slot)
                loads[self.devices[slot]] += count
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
        return hits, admissions, device_hits

    def install(self, admission):
        slot, key = admission
        previous = self.resident[slot]
        if previous is not None:
            del self.lookup[previous[0]]
        self.resident[slot] = (key, self.visit)
        self.lookup[key] = slot


def simulate(routes, prefill, sizes, budget=None, admissions=1, decode_admissions=1,
             devices=None, preload=False):
    policy = Policy(sizes, budget, admissions, devices)
    if preload:
        policy.preload()
    tokens = routes.shape[0]
    # Hits, routes, uploads, and the sum over visits of the maximum number of hit
    # experts on one device.
    phases = {"prefill": [0, 0, 0, 0], "decode": [0, 0, 0, 0]}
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
            hits, admitted, device_hits = policy.plan(layer, begin, end - begin > 1, groups)
            phase[0] += hits
            phase[1] += (end - begin) * TOP
            for admission in admitted:
                policy.install(admission)
            phase[2] += len(admitted)
            phase[3] += max(device_hits.values(), default=0)
    return phases


def report(phases, balanced):
    line = []
    for name, (hits, total, uploads, spread) in phases.items():
        if total:
            text = f"{name} {hits / total:6.2%} hits ({hits}/{total}), {uploads} uploads"
            if balanced:
                text += f", {spread} max/device experts"
            line.append(text)
    return "  ".join(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("routes")
    parser.add_argument("--prefill", type=int, required=True, help="Prompt tokens in the dump.")
    parser.add_argument("--format", choices=FORMATS, default="native")
    parser.add_argument("--budgets", type=int, nargs="+",
                        help="Expert cache budgets in MiB, one run each (default 4096).")
    parser.add_argument("--device-slots", type=int, nargs="+",
                        help="Slot counts per device, in device order, for one balanced run.")
    parser.add_argument("--admissions", type=int, default=32,
                        help="Experts admitted per multi-token visit (engine: PREFILL_ADMISSIONS).")
    parser.add_argument("--decode-admissions", type=int, default=1,
                        help="Experts admitted per single-token visit (engine: 1).")
    parser.add_argument("--preload", action="store_true",
                        help="Preload the expert cache at load, as the engine does.")
    args = parser.parse_args()
    if args.device_slots is not None and args.budgets is not None:
        parser.error("give --budgets or --device-slots, not both")
    if args.device_slots is None and args.budgets is None:
        args.budgets = [4096]
    routes = np.fromfile(args.routes, dtype="<i4").reshape(-1, len(VISIT_LAYERS), TOP)
    sizes = FORMATS[args.format]
    if args.device_slots is not None:
        devices = [device for device, count in enumerate(args.device_slots)
                   for _ in range(count)]
        phases = simulate(routes, args.prefill, sizes, None, args.admissions,
                          args.decode_admissions, devices, preload=args.preload)
        label = f"{sum(args.device_slots):>6} slots ({' + '.join(map(str, args.device_slots))})"
        print(f"{label}  {report(phases, True)}")
        return
    for budget in args.budgets:
        phases = simulate(routes, args.prefill, sizes, budget * MIB, args.admissions,
                          args.decode_admissions, preload=args.preload)
        print(f"{budget:>6} MiB  {report(phases, False)}")


if __name__ == "__main__":
    main()
