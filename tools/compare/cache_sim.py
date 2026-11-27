#!/usr/bin/env python3
"""Offline expert-cache policies on routes from `bucle bench --dump-routes` ([token][visit][rank] i32).

usage: cache_sim.py <routes.i32> <prompt tokens> <decode steps> <slots> <visit layers, comma-separated>
Reports decode hit rates for a static frequency oracle, LRU (unlimited and one admission per
visit), prompt-warmed LFU and Belady's optimal policy, the ceiling for any online policy.
"""
import sys, numpy as np, heapq, collections
r = np.fromfile(sys.argv[1], dtype=np.int32)
prompt, steps, visits, top = int(sys.argv[2]), int(sys.argv[3]), 48, 8
r = r.reshape(-1, visits, top)
sched = [int(x) for x in sys.argv[5].split(",")]
cap = int(sys.argv[4])
dec = r[prompt:]
acc = [(sched[v], int(e)) for t in range(len(dec)) for v in range(visits) for e in dec[t, v]]
visit_of = [i // top for i in range(len(acc))]
n = len(acc)
def lru(adm_per_visit=None):
    cache = collections.OrderedDict(); hits = 0; admitted = collections.Counter()
    for i, k in enumerate(acc):
        if k in cache: hits += 1; cache.move_to_end(k); continue
        v = visit_of[i]
        if adm_per_visit is not None and admitted[v] >= adm_per_visit: continue
        admitted[v] += 1
        cache[k] = 1
        if len(cache) > cap: cache.popitem(last=False)
    return hits / n
def lfu(adm_per_visit=None):
    count = collections.Counter(); cache = set(); hits = 0; admitted = collections.Counter()
    # warm counts from the prompt routes
    for t in range(prompt):
        for v in range(visits):
            for e in r[t, v]: count[(sched[v], int(e))] += 1
    for k in sorted(count, key=count.get, reverse=True)[:cap]: cache.add(k)
    for i, k in enumerate(acc):
        count[k] += 1
        if k in cache: hits += 1; continue
        v = visit_of[i]
        if adm_per_visit is not None and admitted[v] >= adm_per_visit: continue
        victim = min(cache, key=count.get)
        if count[victim] < count[k]:
            cache.remove(victim); cache.add(k); admitted[v] += 1
    return hits / n
def belady():
    nxt = [0] * n; last = {}
    for i in range(n - 1, -1, -1):
        nxt[i] = last.get(acc[i], 1 << 60); last[acc[i]] = i
    cache = {}; heap = []; hits = 0
    for i, k in enumerate(acc):
        if k in cache: hits += 1
        elif len(cache) >= cap:
            while True:
                negnext, key = heapq.heappop(heap)
                if cache.get(key) == -negnext: del cache[key]; break
        cache[k] = nxt[i]; heapq.heappush(heap, (-nxt[i], k))
    return hits / n
def static_best():
    c = collections.Counter(acc); best = sum(v for _, v in c.most_common(cap)); return best / n
print(f"decode accesses {n}, capacity {cap}")
print(f"static best (oracle frequency) {static_best():.4f}")
print(f"LRU unlimited {lru():.4f}, LRU 1/visit {lru(1):.4f}")
print(f"LFU (prompt-warmed) unlimited {lfu():.4f}, 1/visit {lfu(1):.4f}")
print(f"Belady unlimited {belady():.4f}")
