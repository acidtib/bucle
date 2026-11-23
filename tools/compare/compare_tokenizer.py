#!/usr/bin/env python3
"""Check Inkling 2 token IDs and round trips against the pinned llama.cpp."""

import argparse
import json
from pathlib import Path
import subprocess


def run(command, text):
    result = subprocess.run(command, input=text.encode(), capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace"))
    return result.stdout.decode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "--llama", type=Path, default=Path("compare-output/llama-cuda-build/bin/llama-tokenize")
    )
    parser.add_argument(
        "--bucle", type=Path, default=Path("target/release/examples/tokenize")
    )
    args = parser.parse_args()
    fixtures = Path(__file__).with_name("prompts")
    cases = [
        (name, (fixtures / name).read_text(), True)
        for name in ("prose.txt", "code.txt", "chat.prompt")
    ]
    cases.extend([
        ("empty", "", True),
        ("whitespace", "  \t \r\n   alpha  \t\r\nbeta\u00a0\r\n  ", True),
        ("emoji", "Hi \U0001f44b\U0001f3fc! \U0001f469\u200d\U0001f4bb", True),
        ("CJK", "\u96fb\u8eca\u3067\u884c\u304d\u307e\u3059\u3002 123456789", True),
        ("mixed case and marks", "XMLParser we're WE'LL a\u0301 \u00e9ABC 42///", True),
        ("literal special", "<|message_user|>hi<|end_message|>", False),
    ])
    bucle = [args.bucle, args.model]
    specials = json.loads(run(bucle, "").splitlines()[0])
    cases.append(("all special tokens", "".join(text for text, _ in specials), True))
    batch = "".join(json.dumps((text, parse)) + "\n" for _, text, parse in cases)
    results = run(bucle, batch).splitlines()[1:]
    for (name, text, parse), line in zip(cases, results, strict=True):
        command = [args.llama, "-m", args.model, "--stdin", "--ids", "--no-bos", "--log-disable"]
        if not parse:
            command.append("--no-parse-special")
        expected = json.loads(run(command, text))
        actual = json.loads(line)
        if actual != expected:
            index = next((i for i, pair in enumerate(zip(actual, expected))
                          if pair[0] != pair[1]), min(len(actual), len(expected)))
            raise SystemExit(f"{name}: token {index}: bucle {actual[index:index + 8]}, "
                             f"llama.cpp {expected[index:index + 8]}")
        print(f"{name}: {len(actual)} IDs match; round trip passed", flush=True)


if __name__ == "__main__":
    main()
