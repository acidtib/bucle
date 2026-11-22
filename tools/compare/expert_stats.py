"""Measure routing reuse and simulate visit-granularity expert caching."""

import argparse
from collections import Counter, OrderedDict

import numpy as np


class Cache:
    def __init__(self, capacity, frequency):
        self.capacity = capacity
        self.frequency = frequency
        self.resident = OrderedDict()
        self.counts = Counter()
        self.epoch = 0

    def visit(self, requests, position):
        if self.frequency and position // 128 != self.epoch:
            epoch = position // 128
            self.counts = Counter({key: count >> (epoch - self.epoch)
                                   for key, count in self.counts.items()})
            self.epoch = epoch

        hits = set(requests) & self.resident.keys()
        for key, count in requests.items():
            if self.frequency:
                self.counts[key] += count
            if key in hits:
                self.resident.move_to_end(key)

        misses = [key for key in requests if key not in hits]
        if not self.frequency:
            for key in misses:
                self.resident[key] = None
                if len(self.resident) > self.capacity:
                    self.resident.popitem(last=False)
        elif misses:
            # Requests are sorted by expert ID. max keeps the first tie.
            candidate = max(misses, key=self.counts.__getitem__)
            if len(self.resident) < self.capacity:
                self.resident[candidate] = None
            else:
                victim = min((key for key in self.resident if key not in hits),
                             key=self.counts.__getitem__, default=None)
                if victim is not None and self.counts[candidate] > self.counts[victim]:
                    del self.resident[victim]
                    self.resident[candidate] = None
        return sum(requests[key] for key in hits)


def simulate(routes, layers, chunk_size, caches, position):
    hits = [0] * len(caches)
    total = unique = 0
    for start in range(0, len(routes), chunk_size):
        for visit, layer in enumerate(layers):
            ids, counts = np.unique(
                routes[start : start + chunk_size, visit], return_counts=True
            )
            requests = {(layer, int(expert)): int(count) for expert, count in zip(ids, counts)}
            total += sum(requests.values())
            unique += len(requests)
            for index, cache in enumerate(caches):
                hits[index] += cache.visit(requests, position + start)
    return [count / total for count in hits], 1 - unique / total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("routes", help="Bucle little-endian I32 route dump")
    parser.add_argument("--chunk", type=int, default=8)
    parser.add_argument("--decode", type=int, default=0, help="trailing decode steps")
    args = parser.parse_args()

    # Geometry and entry size of the Inkling 2 Mini Q8_0 benchmark checkpoint.
    layers = [*range(6), *list(range(6, 18)) * 3, *range(18, 24)]
    routes = np.fromfile(args.routes, dtype="<i4").reshape(-1, len(layers), 8)
    if not 0 <= args.decode <= len(routes) or args.chunk < 1:
        parser.error("decode length or chunk size out of range")

    policies = [(name, gib) for name in ("LRU", "aged LFU") for gib in (1, 2, 3, 4)]
    caches = [Cache(gib * 2**30 // 8_460_288, name == "aged LFU") for name, gib in policies]
    split = len(routes) - args.decode
    for label, rows, chunk, position in [
        ("prefill", routes[:split], args.chunk, 0),
        ("decode", routes[split:], 1, split),
    ]:
        if not len(rows):
            continue
        print(f"{label} ({len(rows)} tokens)")
        for before, after in [(0, 1), (1, 2), (0, 2)]:
            left = rows[:, 6 + 12 * before : 18 + 12 * before]
            right = rows[:, 6 + 12 * after : 18 + 12 * after]
            reuse = (left[..., :, None] == right[..., None, :]).any(axis=-1).mean()
            print(f"  core pass {before} to {after}: {reuse:.2%}")
        if len(rows) > 1:
            reuse = (rows[:-1, ..., :, None] == rows[1:, ..., None, :]).any(axis=-1).mean()
            print(f"  neighboring token, same visit: {reuse:.2%}")
        hits, saved = simulate(rows, layers, chunk, caches, position)
        for (name, gib), rate in zip(policies, hits, strict=True):
            print(f"  {name} {gib} GiB: {rate:.2%}")
        print(f"  reads removed by grouping: {saved:.2%}")


if __name__ == "__main__":
    main()
