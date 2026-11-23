#!/usr/bin/env python3
"""Smoke-test the terminal and both SDKs against the same greedy chat prompt."""

import argparse
from pathlib import Path
import subprocess
import time

from anthropic import Anthropic
from openai import APIConnectionError, OpenAI


MODEL_ID = "inkling-2-mini"
PROMPT = "Reply with exactly the word hello."


def check(model, bucle, port, draft):
    flags = ["--reasoning-effort", "none", "--max-tokens", "192"]
    if draft:
        flags += ["--draft", draft]
    terminal = subprocess.run([bucle, "chat", model, *flags], input=f"{PROMPT}\n",
                              text=True, capture_output=True, timeout=180, check=True)
    terminal_text = terminal.stdout.split("Assistant: ", 1)[1].removesuffix("\nYou: ")
    flags = ["--port", str(port)]
    if draft:
        flags += ["--draft", draft]
    with subprocess.Popen([bucle, "serve", model, *flags]) as server:
        try:
            base = f"http://127.0.0.1:{port}"
            with OpenAI(base_url=f"{base}/v1", api_key="local", max_retries=0, timeout=180) as client:
                for _ in range(300):
                    if server.poll() is not None:
                        raise RuntimeError(f"bucle serve exited with {server.returncode}")
                    try:
                        models = client.models.list().data
                        break
                    except APIConnectionError:
                        time.sleep(0.1)
                else:
                    raise RuntimeError("server did not start")
                assert any(item.id == MODEL_ID for item in models)
                request = dict(model=MODEL_ID, messages=[{"role": "user", "content": PROMPT}],
                               temperature=0, max_tokens=192, reasoning_effort="none")
                response = client.chat.completions.create(**request)
                text = response.choices[0].message.content
                assert text and text == terminal_text, (text, terminal_text)
                with client.chat.completions.create(**request, stream=True) as events:
                    streamed = "".join(event.choices[0].delta.content or "" for event in events)
                assert streamed == text, (streamed, text)
                stopped = client.chat.completions.create(**request, stop="llo").choices[0]
                assert stopped.message.content == "he" and stopped.finish_reason == "stop"
                print(f"CLI and OpenAI SDK (plain and streamed): {text!r}", flush=True)
            with Anthropic(base_url=base, api_key="local", max_retries=0, timeout=180) as client:
                request.pop("reasoning_effort")
                request.pop("temperature")
                request["extra_body"] = {"reasoning_effort": "none", "temperature": 0}
                response = client.messages.create(**request)
                result = "".join(part.text for part in response.content if part.type == "text")
                with client.messages.stream(**request) as events:
                    streamed = "".join(events.text_stream)
                assert result == text == streamed, (result, text, streamed)
                print(f"Anthropic SDK (plain and streamed): {result!r}", flush=True)
        finally:
            server.terminate()
            server.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--bucle", type=Path, default=Path("target/release/bucle"))
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--draft", type=Path)
    args = parser.parse_args()
    check(args.model, args.bucle, args.port, args.draft)


if __name__ == "__main__":
    main()
