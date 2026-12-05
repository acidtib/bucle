#!/usr/bin/env python3
"""Compare Bucle's logits after an image prompt with llama.cpp on the same GGUF, mmproj and image."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
PLACEHOLDER = "<|unused_200054|>"
IMAGE_BLOCK = "<|content_image|>" + PLACEHOLDER
MEDIA = "<__media__>"
QUESTION = "Describe this image in one sentence."


def run(command, stdin=None):
    result = subprocess.run(
        [str(part) for part in command], input=stdin, capture_output=True, text=True
    )
    if result.returncode:
        raise SystemExit(f"{command[0]} failed:\n{result.stderr}")
    return result.stdout


def render(args, messages):
    request = json.dumps({"messages": messages, "reasoning_effort": "none"})
    return json.loads(run([args.render, args.model], request + "\n"))


def tokenize(args, text):
    lines = run([args.tokenize, args.model], json.dumps([text, True]) + "\n").splitlines()
    specials = dict(json.loads(lines[0]))
    return json.loads(lines[1]), specials


def read_ids(path):
    return [int(value) for value in path.read_text().split()]


def llama(args, prompt, image, prefix):
    prompt_file = prefix.with_suffix(".prompt.txt")
    prompt_file.write_text(prompt)
    run([args.llama, args.model, args.mmproj, image, prompt_file, args.steps, prefix])
    layout = read_ids(prefix.with_suffix(".layout.txt"))
    greedy = read_ids(prefix.with_suffix(".greedy.txt"))
    logits = np.fromfile(prefix.with_suffix(".logits.f32"), dtype="<f4")
    return layout, greedy, logits.reshape(args.steps + 1, -1)


def bucle(args, ids, greedy, prefix, image):
    tokens = prefix.with_suffix(".tokens.txt")
    tokens.write_text(" ".join(map(str, ids)) + "\n")
    replay = prefix.with_suffix(".replay.txt")
    replay.write_text(" ".join(map(str, greedy)) + "\n")
    output = prefix.with_suffix(".bucle.f32")
    command = [
        args.bucle, "decode", args.model, "--tokens-file", tokens,
        "--steps", args.steps, "--replay-decode-tokens", replay, "--binary",
        "--device", "cuda", "--kv-format", "f32", "--prefill-activations", "f32",
    ]
    if image is not None:
        command += ["--mmproj", args.mmproj, "--image", image]
    if args.expert_cache_mib is not None:
        command += ["--expert-cache-mib", args.expert_cache_mib]
    with output.open("wb") as sink:
        result = subprocess.run([str(part) for part in command], stdout=sink, stderr=subprocess.PIPE, text=True)
    if result.returncode:
        raise SystemExit(f"bucle decode failed:\n{result.stderr}")
    return np.fromfile(output, dtype="<f4")


def metrics(reference, actual):
    rows = []
    for left, right in zip(reference.astype(np.float64), actual.astype(np.float64), strict=True):
        relative = np.linalg.norm(left - right) / max(np.linalg.norm(left), 1e-12)
        p = np.exp(left - left.max())
        p /= p.sum()
        log_q = right - right.max()
        log_q -= np.log(np.exp(log_q).sum())
        kl = float(np.sum(p * (np.log(np.maximum(p, 1e-300)) - log_q)))
        rows.append((relative, kl, left.argmax() == right.argmax()))
    return rows


def case(args, name, messages, image):
    prefix = args.out / name
    text = render(args, messages)
    ids, specials = tokenize(args, text)
    placeholder = specials[PLACEHOLDER]
    if image is None:
        prompt = text
    else:
        if text.count(IMAGE_BLOCK) != 1:
            raise SystemExit(f"{name}: expected one {IMAGE_BLOCK} block in {text!r}")
        prompt = text.replace(IMAGE_BLOCK, MEDIA)
    layout, greedy, reference = llama(args, prompt, image or "-", prefix)
    collapsed = []
    for token in layout:
        if token == -1:
            if not collapsed or collapsed[-1] != placeholder:
                collapsed.append(placeholder)
        else:
            collapsed.append(token)
    image_tokens = layout.count(-1)
    if collapsed != ids:
        raise SystemExit(
            f"{name}: token layout differs from llama.cpp\nBucle: {ids}\nllama.cpp: {collapsed}"
        )
    rows = bucle(args, ids, greedy, prefix, image)
    vocab = reference.shape[1]
    actual = rows.reshape(-1, vocab)[-(args.steps + 1):]
    result = metrics(reference, actual)
    worst = max(row[0] for row in result)
    mean_kl = float(np.mean([row[1] for row in result]))
    top1 = sum(row[2] for row in result)
    print(
        f"| {name} | {len(layout)} | {image_tokens} | {result[0][0]:.3e} | {worst:.3e} | "
        f"{mean_kl:.3e} | {top1}/{len(result)} |",
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--mmproj", type=Path, default=ROOT / "compare-output/mmproj/mmproj-F32.gguf")
    parser.add_argument("--image", type=Path, default=ROOT / "compare-output/vision/images/size640x480.png")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--llama", type=Path, default=ROOT / "compare-output/llama_mtmd_logits")
    parser.add_argument("--bucle", type=Path, default=ROOT / "target/release/bucle")
    parser.add_argument("--render", type=Path, default=ROOT / "target/release/examples/render_chat")
    parser.add_argument("--tokenize", type=Path, default=ROOT / "target/release/examples/tokenize")
    parser.add_argument("--out", type=Path, default=ROOT / "compare-output/image-prompt")
    parser.add_argument("--max-kl", type=float, default=1e-2)
    parser.add_argument("--expert-cache-mib", type=int)
    parser.add_argument("--no-text", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    image = [{"type": "image"}, {"type": "text", "text": QUESTION}]
    text = [{"type": "text", "text": QUESTION}]
    print("| case | tokens | image tokens | rel L2 first | rel L2 max | mean KL | top-1 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    baseline = None
    if not args.no_text:
        baseline = case(args, "text", [{"role": "user", "content": text}], None)
    result = case(args, "image", [{"role": "user", "content": image}], args.image)
    failures = []
    if not result[0][2]:
        failures.append("image: the first row's top-1 token differs from llama.cpp")
    mean_kl = float(np.mean([row[1] for row in result]))
    if mean_kl > args.max_kl:
        failures.append(f"image: mean KL {mean_kl:.3e} exceeds {args.max_kl:.3e}")
    if baseline is not None and not baseline[0][2]:
        failures.append("text: the first row's top-1 token differs from llama.cpp")
    for failure in failures:
        print(failure, file=sys.stderr)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
