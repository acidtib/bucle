#!/usr/bin/env python3
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
PARITY_STEMS = [
    "tiny40",
    "odd41x37",
    "odd123x77",
    "size640x480",
    "size1000x640",
    "over3000x2400",
    "rgba320x240",
    "gray240x160",
]
QUALITY_STEMS = [
    "size640x480.f16",
    "size640x480.q8_0",
    "size1000x640.f16",
    "size1000x640.q8_0",
]
PROJECTORS = (
    (".f16", "mmproj-F16.gguf"),
    (".q8_0", "mmproj-Inkling-2-Mini-Q8_0.gguf"),
)
DEFAULT_PROJECTOR = "mmproj-F32.gguf"


def read_floats(path, count):
    values = np.fromfile(path, dtype="<f4")
    if values.size != count:
        raise ValueError(f"{path}: expected {count} float32 values, found {values.size}")
    return values


def load_json(path):
    try:
        return json.loads(path.read_text())
    except OSError as error:
        raise ValueError(f"{path}: {error}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"{path}: invalid JSON: {error}") from error


def projector_for(stem, directory):
    for suffix, name in PROJECTORS:
        if stem.endswith(suffix):
            return directory / name
    return directory / DEFAULT_PROJECTOR


def image_for(stem, directory):
    for suffix, _ in PROJECTORS:
        if stem.endswith(suffix):
            return directory / f"{stem[:-len(suffix)]}.png"
    return directory / f"{stem}.png"


def base_stem(stem):
    for suffix, _ in PROJECTORS:
        if stem.endswith(suffix):
            return stem[:-len(suffix)]
    return stem


def run_dump(example, mmproj, image, prefix, cuda=False):
    flags = ["--cuda"] if cuda else []
    result = subprocess.run(
        [str(example), *flags, str(mmproj), str(image), str(prefix)],
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise SystemExit(f"vision_dump failed for {prefix.name}:\n{result.stderr}")


def compare_pixels(stem, reference, actual, reference_dir, actual_dir):
    reference_nx = reference["preprocessed_nx"]
    reference_ny = reference["preprocessed_ny"]
    actual_nx = actual["preprocessed_nx"]
    actual_ny = actual["preprocessed_ny"]
    if (actual_nx, actual_ny) != (reference_nx, reference_ny):
        raise SystemExit(
            f"{stem}: preprocessed size {actual_nx}x{actual_ny} does not match "
            f"the reference {reference_nx}x{reference_ny}"
        )
    count = reference_nx * reference_ny * 3
    left = read_floats(reference_dir / f"{stem}.pixels.f32", count)
    right = read_floats(actual_dir / f"{stem}.pixels.f32", count)
    different = int(np.count_nonzero(left.view("<u4") != right.view("<u4")))
    max_abs = float(np.max(np.abs(left - right))) if count else 0.0
    return different, max_abs


def compare_embeddings(
    reference_stem, actual_stem, reference, actual, reference_dir, actual_dir
):
    reference_tokens = reference["n_tokens"]
    reference_embd = reference["n_embd"]
    actual_tokens = actual["n_tokens"]
    actual_embd = actual["n_embd"]
    if (actual_tokens, actual_embd) != (reference_tokens, reference_embd):
        raise SystemExit(
            f"{actual_stem}: embedding shape {actual_tokens}x{actual_embd} does not "
            f"match the reference {reference_tokens}x{reference_embd}"
        )
    count = reference_tokens * reference_embd
    left = read_floats(reference_dir / f"{reference_stem}.embd.f32", count).reshape(
        reference_tokens, reference_embd
    )
    right = read_floats(actual_dir / f"{actual_stem}.embd.f32", count).reshape(
        actual_tokens, actual_embd
    )
    left64 = left.astype(np.float64)
    right64 = right.astype(np.float64)
    difference = left64 - right64
    left_norm = np.linalg.norm(left64, axis=1)
    right_norm = np.linalg.norm(right64, axis=1)
    relative = np.linalg.norm(difference, axis=1) / np.maximum(left_norm, 1e-12)
    cosine = np.sum(left64 * right64, axis=1) / np.maximum(
        left_norm * right_norm, 1e-12
    )
    return {
        "max_abs": float(np.max(np.abs(difference))),
        "rel_max": float(np.max(relative)),
        "rel_mean": float(np.mean(relative)),
        "cos_min": float(np.min(cosine)),
    }


def print_parity_header():
    print(
        f"{'stem':<20} {'tokens':>6} {'grid':>7} {'pixels':>8} {'max_abs':>10} "
        f"{'rel_max':>10} {'rel_mean':>10} {'cos_min':>9} {'bucle_s':>8} {'ref_s':>8}",
        flush=True,
    )


def print_quality_header():
    print(
        f"{'stem':<20} {'tokens':>6} {'max_abs':>10} {'rel_max':>10} "
        f"{'rel_mean':>10} {'cos_min':>9} {'bucle_s':>8}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stems", nargs="+", default=PARITY_STEMS)
    parser.add_argument("--llama-dir", type=Path, default=None)
    parser.add_argument(
        "--stock",
        action="store_true",
        help="compare against the stock llama.cpp dumps instead of the FP32 reference",
    )
    parser.add_argument(
        "--images-dir", type=Path, default=ROOT / "compare-output/vision/images"
    )
    parser.add_argument("--bucle-dir", type=Path, default=None)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument(
        "--mmproj-dir", type=Path, default=ROOT / "compare-output/mmproj"
    )
    parser.add_argument(
        "--example",
        type=Path,
        default=ROOT / "target/release/examples/vision_dump",
    )
    parser.add_argument("--max-rel-l2", type=float, default=5e-4)
    parser.add_argument("--no-quality", action="store_true")
    args = parser.parse_args()

    if args.llama_dir is None:
        args.llama_dir = ROOT / (
            "compare-output/vision/llama"
            if args.stock
            else "compare-output/vision/llama-fp32"
        )

    if args.bucle_dir is None:
        args.bucle_dir = ROOT / (
            "compare-output/vision/bucle-cuda"
            if args.cuda
            else "compare-output/vision/bucle"
        )

    if not args.example.is_file():
        features = " --features cuda" if args.cuda else ""
        raise SystemExit(
            f"{args.example} is missing; build it with "
            f"cargo build --release -p bucle-engine{features} --example vision_dump"
        )
    args.bucle_dir.mkdir(parents=True, exist_ok=True)

    print(f"reference {args.llama_dir}", flush=True)
    print_parity_header()
    failures = []
    for stem in args.stems:
        reference = load_json(args.llama_dir / f"{stem}.json")
        mmproj = projector_for(stem, args.mmproj_dir)
        image = image_for(stem, args.images_dir)
        prefix = args.bucle_dir / stem
        run_dump(args.example, mmproj, image, prefix, args.cuda)
        actual = load_json(args.bucle_dir / f"{stem}.json")

        different, pixel_max_abs = compare_pixels(
            stem, reference, actual, args.llama_dir, args.bucle_dir
        )
        metrics = compare_embeddings(
            stem, stem, reference, actual, args.llama_dir, args.bucle_dir
        )
        pixels = "exact" if different == 0 else f"{different} bad"
        grid = f"{actual['token_grid_nx']}x{actual['token_grid_ny']}"
        bucle_seconds = actual["timing_seconds"]["encode"]
        reference_seconds = reference["timing_seconds"]["encode"]
        print(
            f"{stem:<20} {actual['n_tokens']:>6} {grid:>7} {pixels:>8} "
            f"{metrics['max_abs']:>10.3e} {metrics['rel_max']:>10.3e} "
            f"{metrics['rel_mean']:>10.3e} {metrics['cos_min']:>9.6f} "
            f"{bucle_seconds:>8.3f} {reference_seconds:>8.3f}",
            flush=True,
        )

        if different:
            failures.append(
                f"{stem}: {different} pixel values differ from the reference, "
                f"max abs {pixel_max_abs:.6g}"
            )
        if metrics["rel_max"] > args.max_rel_l2:
            failures.append(
                f"{stem}: max per-token relative L2 {metrics['rel_max']:.6g} "
                f"exceeds {args.max_rel_l2:.6g}"
            )

    selected = set(args.stems)
    quality_stems = [stem for stem in QUALITY_STEMS if base_stem(stem) in selected]
    if not args.no_quality and not args.cuda and quality_stems:
        print(flush=True)
        print("quality against Bucle F32", flush=True)
        print_quality_header()
        for stem in quality_stems:
            reference_stem = base_stem(stem)
            mmproj = projector_for(stem, args.mmproj_dir)
            image = image_for(stem, args.images_dir)
            prefix = args.bucle_dir / stem
            run_dump(args.example, mmproj, image, prefix)
            reference = load_json(args.bucle_dir / f"{reference_stem}.json")
            actual = load_json(args.bucle_dir / f"{stem}.json")
            metrics = compare_embeddings(
                reference_stem,
                stem,
                reference,
                actual,
                args.bucle_dir,
                args.bucle_dir,
            )
            print(
                f"{stem:<20} {actual['n_tokens']:>6} "
                f"{metrics['max_abs']:>10.3e} {metrics['rel_max']:>10.3e} "
                f"{metrics['rel_mean']:>10.3e} {metrics['cos_min']:>9.6f} "
                f"{actual['timing_seconds']['encode']:>8.3f}",
                flush=True,
            )

    if failures:
        for failure in failures:
            print(failure, file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
