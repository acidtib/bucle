#!/usr/bin/env python3
"""Compare tool-call parsing in `bucle serve` against llama-server on the same GGUF.

Each server runs alone (they would compete for VRAM). Requests are greedy, and both
streamed and plain replies are reduced to (text, calls, finish reason) before comparing.
"""

import argparse
import json
from pathlib import Path
import subprocess
import time
import urllib.error
import urllib.request

FORECAST = {"type": "function", "function": {
    "name": "forecast", "description": "Get the weather forecast for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"]}}}
BASH = {"type": "function", "function": {
    "name": "bash", "description": "Run a shell command in the project directory",
    "parameters": {"type": "object", "properties": {
        "command": {"type": "string", "description": "The command to run"},
        "description": {"type": "string", "description": "Five words on what it does"}},
        "required": ["command", "description"]}}}
CALLED = {"role": "assistant", "content": None, "tool_calls": [
    {"id": "call_1", "type": "function",
     "function": {"name": "forecast", "arguments": json.dumps({"city": "Paris"})}}]}
CASES = {
    "one call": ([{"role": "user", "content": "What is the weather in Paris?"}], [FORECAST]),
    "parallel calls": ([{"role": "user", "content":
                         "Get the weather in Paris and in Rome."}], [FORECAST]),
    "tool result": ([{"role": "user", "content": "What is the weather in Paris?"}, CALLED,
                     {"role": "tool", "tool_call_id": "call_1",
                      "content": "Rain, 12 C"}], [FORECAST]),
    "no call": ([{"role": "user", "content": "What is 17 times 3?"}], [FORECAST]),
    "bash": ([{"role": "system", "content": "You are a coding agent. Use tools to act."},
              {"role": "user", "content": "List the files in the src directory."}],
             [BASH, FORECAST]),
}


def post(port, body):
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                     json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    return urllib.request.urlopen(request, timeout=600)


def reduce_plain(response):
    choice = response["choices"][0]
    message = choice["message"]
    calls = [(call["function"]["name"], json.loads(call["function"]["arguments"]))
             for call in message.get("tool_calls") or []]
    return ((message.get("content") or "").strip(), calls, choice["finish_reason"],
            response["usage"]["prompt_tokens"])


def reduce_stream(lines):
    text, calls, reason = "", {}, None
    for line in lines:
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        choices = json.loads(line[6:]).get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        text += delta.get("content") or ""
        # llama-server streams arguments in pieces; Bucle sends each call whole.
        for call in delta.get("tool_calls") or []:
            entry = calls.setdefault(call["index"], ["", ""])
            function = call.get("function") or {}
            entry[0] += function.get("name") or ""
            entry[1] += function.get("arguments") or ""
        reason = choices[0].get("finish_reason") or reason
    calls = [(name, json.loads(arguments)) for _, (name, arguments) in sorted(calls.items())]
    return text.strip(), calls, reason


def run(command, port, effort, max_tokens):
    results = {}
    with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as server:
        try:
            for _ in range(900):
                if server.poll() is not None:
                    raise RuntimeError(f"{command[0]} exited with {server.returncode}")
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5)
                    break
                except (urllib.error.URLError, ConnectionError):
                    time.sleep(1)
            else:
                raise RuntimeError(f"{command[0]} did not start")
            for name, (messages, tools) in CASES.items():
                body = {"model": "inkling-2-mini", "messages": messages, "tools": tools,
                        "temperature": 0, "max_tokens": max_tokens, "reasoning_effort": effort,
                        "chat_template_kwargs": {"reasoning_effort": effort}}
                with post(port, body) as response:
                    plain = reduce_plain(json.load(response))
                with post(port, {**body, "stream": True}) as response:
                    streamed = reduce_stream(response)
                results[name] = (plain, streamed)
        finally:
            server.terminate()
            server.wait(timeout=30)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--bucle", type=Path, default=Path("target/release/bucle"))
    parser.add_argument("--llama-server", type=Path,
                        default=Path("compare-output/llama-server-build/bin/llama-server"))
    parser.add_argument("--effort", default="low")
    parser.add_argument("--max-tokens", type=int, default=768)
    args = parser.parse_args()
    # Full-precision prefill: this compares greedy text against llama.cpp.
    bucle = run([args.bucle, "serve", args.model, "--port", "18081", "--context", "4096",
                 "--prefill-activations", "f32"],
                18081, args.effort, args.max_tokens)
    llama = run([args.llama_server, "-m", args.model, "--jinja", "--port", "18082",
                 "-c", "4096", "-np", "1", "-ngl", "99", "-ot", "exps=CPU",
                 # The default micro-batch's compute buffer does not fit in 8 GB.
                 "-b", "32", "-ub", "32", "--no-op-offload"],
                18082, args.effort, args.max_tokens)
    failed = False
    for name in CASES:
        (plain, streamed), (reference, reference_streamed) = bucle[name], llama[name]
        checks = {
            "prompt tokens": plain[3] == reference[3],
            "plain": plain[:3] == reference[:3],
            "streamed": streamed == reference_streamed,
            "bucle stream = plain": streamed == plain[:3],
        }
        failed |= not all(checks.values())
        status = "match" if all(checks.values()) else "DIFFER " + ", ".join(
            check for check, ok in checks.items() if not ok)
        print(f"{name}: {status}; calls {plain[1]}, finish {plain[2]}, {plain[3]} prompt tokens")
        if not all(checks.values()):
            print(f"  bucle: {plain[:3]}\n  llama: {reference[:3]}")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
