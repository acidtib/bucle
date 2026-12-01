#!/usr/bin/env python3
import argparse
import re
import statistics
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=(
    "Chart Bucle against llama.cpp for the README: prompt processing and generation as two "
    "panels, averaging rounds. Reads 'bucle QUANT cN rN: prefill: X ... decode: Y' and "
    "'rN m61-cN: prefill X decode Y' lines."))
parser.add_argument("log")
parser.add_argument("out")
parser.add_argument("--dark", action="store_true")
parser.add_argument("--bucle", default="v0.1.3", help="Bucle version for the legend")
args = parser.parse_args()
log, out, dark, bucle = args.log, args.out, args.dark, args.bucle

runs = defaultdict(lambda: {"prefill": [], "decode": []})
for line in open(log):
    if m := re.match(r"bucle (\S+) c(\d) r\d+: prefill: ([\d.]+).*decode: ([\d.]+)", line):
        key = ("bucle", m[1], int(m[2]))
        runs[key]["prefill"].append(float(m[3]))
        runs[key]["decode"].append(float(m[4]))
    elif m := re.match(r"r\d+ m61-c(\d): prefill ([\d.]+) decode ([\d.]+)", line):
        key = ("llama", "IQ4_NL", int(m[1]))
        runs[key]["prefill"].append(float(m[2]))
        runs[key]["decode"].append(float(m[3]))
mean = {key: {k: statistics.mean(v) for k, v in run.items()} for key, run in runs.items()}

if dark:
    surface, text, muted, grid = "#191919", "#efefef", "#9c9c9c", "#333333"
    colors = {"bucle": "#338ced", "llama": "#e76624"}
else:
    surface, text, muted, grid = "#ffffff", "#1f1f1f", "#6b6b6b", "#e6e6e6"
    colors = {"bucle": "#257de0", "llama": "#f47230"}
names = {"bucle": "Bucle", "llama": "llama.cpp"}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": text,
        "axes.labelcolor": muted,
        "xtick.color": text,
        "ytick.color": muted,
    }
)
fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), dpi=200, facecolor=surface)
cards = [1, 2]
width = 0.36
panels = [
    ("prefill", "Prompt processing", "4,096-token prompt, tokens/s"),
    ("decode", "Generation", "128 greedy tokens, tokens/s"),
]
for ax, (metric, title, unit) in zip(axes, panels):
    ax.set_facecolor(surface)
    top = max(mean[(e, "IQ4_NL", c)][metric] for e in ("bucle", "llama") for c in cards)
    for offset, engine in ((-width / 2 - 0.01, "bucle"), (width / 2 + 0.01, "llama")):
        for i, c in enumerate(cards):
            value = mean[(engine, "IQ4_NL", c)][metric]
            ax.bar(i + offset, value, width, color=colors[engine], zorder=3)
            label = f"{value:.0f}" if value >= 100 else f"{value:.1f}"
            if engine == "bucle":
                ratio = value / mean[("llama", "IQ4_NL", c)][metric]
                label += f"\n{ratio:.1f}x faster"
            ax.text(
                i + offset,
                value + top * 0.015,
                label,
                ha="center",
                va="bottom",
                color=text,
                fontsize=11,
                fontweight="bold" if engine == "bucle" else "normal",
                linespacing=1.15,
            )
    ax.set_xticks(range(len(cards)), [f"{c}x GTX 1080" for c in cards])
    ax.set_xlim(-0.6, len(cards) - 0.4)
    ax.set_ylim(0, top * 1.22)
    ax.set_title(title, loc="left", color=text, fontsize=14, fontweight="bold", pad=22)
    ax.text(0, 1.02, unit, transform=ax.transAxes, color=muted, fontsize=10)
    ax.grid(axis="y", color=grid, linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(grid)
    ax.tick_params(axis="both", length=0)

handles = [plt.Rectangle((0, 0), 1, 1, color=colors[e]) for e in ("bucle", "llama")]
fig.legend(
    handles,
    [names[e] for e in ("bucle", "llama")],
    loc="upper right",
    bbox_to_anchor=(0.985, 0.985),
    ncol=2,
    frameon=False,
    labelcolor=text,
    fontsize=11,
)
fig.suptitle(
    "Inkling 2 Mini on old GTX 1080s",
    x=0.012,
    y=0.975,
    ha="left",
    color=text,
    fontsize=17,
    fontweight="bold",
)
ud = {c: mean.get(("bucle", "UD-Q4_K_XL", c)) for c in cards}
note = (
    "Same file for both: ggml-org's IQ4_NL GGUF. Opencode's first 4,096 prompt tokens, then 128 "
    "greedy tokens; mean of 3 runs.\n"
    f"i7-9700K, 64 GB RAM, GTX 1080 8 GB each (PCIe 3.0 x8). Bucle {bucle}; llama.cpp 07ba74b "
    "(sm_61, flash attention), each card count in its fastest placement found."
)
if all(ud.values()):
    note += (
        f"\nBucle on Unsloth's UD-Q4_K_XL (its recommended file): "
        f"{ud[1]['prefill']:.0f} / {ud[1]['decode']:.1f} tokens/s on one card, "
        f"{ud[2]['prefill']:.0f} / {ud[2]['decode']:.1f} on two."
    )
fig.text(0.012, 0.015, note, ha="left", va="bottom", color=muted, fontsize=8.5, linespacing=1.5)
fig.subplots_adjust(left=0.05, right=0.985, top=0.80, bottom=0.2, wspace=0.18)
fig.savefig(out, facecolor=surface)
print(out)
for key in sorted(mean):
    print(key, {k: round(v, 2) for k, v in mean[key].items()})
