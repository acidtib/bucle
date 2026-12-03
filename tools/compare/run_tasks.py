#!/usr/bin/env python3
"""Run the task quality set against `bucle serve`, once per serve configuration, and report pass rates."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


MODEL_ID = "inkling-2-mini"
INSTRUCTION = (
    "Implement the following Python code. Reply with the complete implementation in a single "
    "```python code block, with any imports it needs.\n\n"
)


def load_tasks(kind):
    path = Path(__file__).resolve().parent / "tasks" / f"{kind}_tasks.py"
    spec = importlib.util.spec_from_file_location(f"{kind}_tasks", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return [dict(task, kind=kind) for task in module.TASKS]


def post(base, body, timeout):
    request = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def wait_ready(base, server, seconds):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"bucle serve exited with {server.returncode}")
        try:
            with urllib.request.urlopen(f"{base}/v1/models", timeout=5) as response:
                if any(item["id"] == MODEL_ID for item in json.load(response)["data"]):
                    return
        except (urllib.error.URLError, ConnectionError):
            time.sleep(0.5)
    raise RuntimeError("server did not start")


def extract_code(text):
    blocks = re.findall(r"```(?:python|py)?[^\n]*\n(.*?)```", text, re.S)
    return blocks[-1] if blocks else text


def grade(task, code, timeout):
    program = task.get("before", "") + code + "\n\n" + task["tests"] + "\n"
    with tempfile.TemporaryDirectory() as work:
        try:
            result = subprocess.run(
                [sys.executable, "-I", "-c", program],
                cwd=work,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
    if result.returncode == 0:
        return True, ""
    return False, result.stderr.strip().splitlines()[-1:] and result.stderr.strip().splitlines()[-1]


def run_code_task(args, base, task):
    body = dict(
        model=MODEL_ID,
        messages=[{"role": "user", "content": INSTRUCTION + task["prompt"]}],
        temperature=0,
        max_tokens=args.max_tokens,
        reasoning_effort=args.effort,
    )
    response = post(base, body, args.request_seconds)
    choice = response["choices"][0]
    text = choice["message"].get("content") or ""
    passed, error = grade(task, extract_code(text), args.test_seconds)
    return dict(
        passed=passed,
        error=error,
        finish=choice.get("finish_reason"),
        tokens=response.get("usage", {}).get("completion_tokens"),
        reply=text,
        reasoning=choice["message"].get("reasoning_content") or "",
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def run_agent_task(args, base, task):
    with tempfile.TemporaryDirectory(prefix=f"bucle-task-{task['id']}-") as work:
        return run_agent_in(args, base, task, Path(work))


def run_agent_in(args, base, task, repo):
    for name, text in task["files"].items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)
    provider = {
        "npm": "@ai-sdk/openai-compatible",
        "name": "Bucle",
        "options": {"baseURL": f"{base}/v1", "apiKey": "local"},
        "models": {MODEL_ID: {"name": "Inkling 2 Mini", "limit": {"context": 131072, "output": 32768}}},
    }
    config = {"provider": {"bucle": provider}, "model": f"bucle/{MODEL_ID}"}
    (repo / "opencode.json").write_text(json.dumps(config))
    for command in (["git", "init", "-q"], ["git", "add", "-A"],
                    ["git", "-c", "user.name=task", "-c", "user.email=task@localhost",
                     "commit", "-qm", "start"]):
        subprocess.run(command, cwd=repo, check=True)
    protected = {name: digest(repo / name) for name in task.get("protected", [])}
    command = [args.opencode, "run", "--standalone", "--auto", "--archived",
               "-m", f"bucle/{MODEL_ID}", task["prompt"]]
    try:
        agent = subprocess.run(command, cwd=repo, capture_output=True, text=True,
                               timeout=args.agent_seconds)
        transcript, finish = agent.stdout + agent.stderr, f"exit {agent.returncode}"
    except subprocess.TimeoutExpired as expired:
        transcript, finish = str(expired.stdout or "") + str(expired.stderr or ""), "timeout"
    changed = [name for name, value in protected.items() if digest(repo / name) != value]
    if changed:
        return dict(passed=False, error=f"changed protected {changed}", finish=finish,
                    tokens=None, reply=transcript)
    (repo / "check_task.py").write_text(task["check"])
    try:
        result = subprocess.run([sys.executable, "check_task.py"], cwd=repo,
                                capture_output=True, text=True, timeout=args.test_seconds)
        lines = result.stderr.strip().splitlines()
        passed, error = result.returncode == 0, lines[-1] if lines and result.returncode else ""
    except subprocess.TimeoutExpired:
        passed, error = False, "timeout"
    return dict(passed=passed, error=error, finish=finish, tokens=None, reply=transcript)


def run_config(args, name, flags, tasks, out):
    command = [str(args.bucle), "serve", str(args.model), "--port", str(args.port), *flags]
    print(f"[{name}] {shlex.join(command)}", flush=True)
    rows = []
    with (out / f"{name}.jsonl").open("w") as handle, (out / f"{name}.serve.log").open("w") as log:
        with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as server:
            try:
                base = f"http://127.0.0.1:{args.port}"
                wait_ready(base, server, args.startup_seconds)
                for task in tasks:
                    start = time.time()
                    runner = run_agent_task if task["kind"] == "agent" else run_code_task
                    row = dict(config=name, kind=task["kind"], id=task["id"], **runner(args, base, task))
                    row["seconds"] = round(time.time() - start, 1)
                    rows.append(row)
                    handle.write(json.dumps(row) + "\n")
                    handle.flush()
                    verdict = "pass" if row["passed"] else f"FAIL {row['error']}"
                    print(f"[{name}] {task['kind']}/{task['id']}: {verdict}", flush=True)
            finally:
                server.terminate()
                server.wait(timeout=60)
    return rows


def parse_config(text):
    name, _, flags = text.partition("=")
    if not name or not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise argparse.ArgumentTypeError(f"config needs NAME=FLAGS with a plain name: {text!r}")
    return name, shlex.split(flags)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--config",
        type=parse_config,
        action="append",
        help='NAME=SERVE_FLAGS, repeatable, for example loopcd-0.3="--loopcd 0.3". Default: base=""',
    )
    parser.add_argument("--bucle", type=Path, default=Path("target/release/bucle"))
    parser.add_argument("--port", type=int, default=18090)
    parser.add_argument("--effort", default="none")
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--set", choices=["code", "agent", "all"], default="all")
    parser.add_argument("--only", nargs="*", help="task ids to run")
    parser.add_argument("--opencode", default="opencode")
    parser.add_argument("--agent-seconds", type=int, default=1200)
    parser.add_argument("--startup-seconds", type=int, default=900)
    parser.add_argument("--request-seconds", type=int, default=900)
    parser.add_argument("--test-seconds", type=int, default=30)
    args = parser.parse_args()
    kinds = ["code", "agent"] if args.set == "all" else [args.set]
    tasks = [task for kind in kinds for task in load_tasks(kind)]
    if args.only:
        unknown = set(args.only) - {task["id"] for task in tasks}
        if unknown:
            parser.error(f"unknown task ids: {sorted(unknown)}")
        tasks = [task for task in tasks if task["id"] in args.only]
    configs = args.config or [("base", [])]
    args.out.mkdir(parents=True, exist_ok=True)
    summary = []
    for name, flags in configs:
        rows = run_config(args, name, flags, tasks, args.out)
        cells = []
        for kind in kinds:
            subset = [row for row in rows if row["kind"] == kind]
            cells.append(f"{sum(row['passed'] for row in subset)}/{len(subset)}")
        truncated = sum(row["finish"] in ("length", "timeout") for row in rows)
        summary.append((name, cells, truncated))
    print()
    print(f"| config | {' | '.join(kinds)} | truncated or timed out |")
    print("|---|" + "---|" * len(kinds) + "---|")
    for name, cells, truncated in summary:
        print(f"| {name} | {' | '.join(cells)} | {truncated} |")


if __name__ == "__main__":
    main()
