#!/usr/bin/env python3
"""Render chat in Bucle and llama.cpp, then compare the rendered token IDs."""

import argparse
import json
from pathlib import Path

from compare_tokenizer import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--llama", type=Path, default=Path("compare-output/llama_render_chat"))
    parser.add_argument("--bucle", type=Path, default=Path("target/release/examples/render_chat"))
    parser.add_argument("--tokenize", type=Path, default=Path("target/release/examples/tokenize"))
    args = parser.parse_args()
    basic = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "reasoning_content": "A greeting.", "content": "Hi!"},
        {"role": "user", "content": "What is the forecast?"},
    ]
    cases = {
        "default": {"messages": basic, "tools": []},
        **{effort: {"messages": basic, "tools": [], "reasoning_effort": effort}
           for effort in ("none", "minimal", "low", "medium", "high", "xhigh", "max", 0.45)},
        "image": {"messages": [
            {"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": "What is in this picture?"},
            ]},
            {"role": "assistant", "content": "A cat."},
            {"role": "tool", "tool_call_id": "call1", "content": [{"type": "image_url"}]},
        ], "tools": []},
        "tools": {
            "messages": basic + [
                {"role": "assistant", "tool_calls": [{"id": "call1", "type": "function",
                 "function": {"name": "forecast", "arguments": {"place": "Paris"}}}]},
                {"role": "tool", "tool_call_id": "call1", "content": "Rain"},
            ],
            "tools": [{"type": "function", "function": {"name": "forecast",
                       "description": "Get a forecast",
                       "parameters": {"type": "object", "properties": {
                           "place": {"type": "string"}}}}}],
        },
    }
    inputs = "".join(json.dumps(case) + "\n" for case in cases.values())
    bucle = list(map(json.loads, run([args.bucle, args.model], inputs).splitlines()))
    reference = list(map(json.loads, run([args.llama, args.model], inputs).splitlines()))
    encoded = run([args.tokenize, args.model], "".join(
        json.dumps((text, True)) + "\n" for text in bucle + reference))
    ids = list(map(json.loads, encoded.splitlines()[1:]))
    for name, actual, expected, current, oracle in zip(
            cases, bucle, reference, ids[:len(cases)], ids[len(cases):], strict=True):
        if actual != expected or current != oracle:
            raise SystemExit(f"{name}: template mismatch\nBucle: {actual!r}\nllama.cpp: {expected!r}")
        print(f"{name}: rendered text and {len(current)} IDs match")


if __name__ == "__main__":
    main()
