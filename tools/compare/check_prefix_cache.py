#!/usr/bin/env python3

import argparse, json, shutil, subprocess, sys, time, urllib.request
from pathlib import Path


def failed_checks(report):
    failed = []
    if report.get("cold_equals_warm") is not True:
        failed.append("cold_equals_warm")
    if report.get("no_cache_equals_cold") is not True:
        failed.append("no_cache_equals_cold")
    if not (report.get("saved_files", 0) > 0 and report.get("saved_bytes", 0) > 0):
        failed.append("saved_prefix")
    return failed


if "--self-test" in sys.argv[1:]:
    import unittest

    class PrefixCacheChecks(unittest.TestCase):
        def report(self):
            return {"cold_equals_warm": True, "no_cache_equals_cold": True,
                    "saved_files": 2, "saved_bytes": 1 << 20}

        def test_matching_replies_and_saved_prefix_pass(self):
            self.assertEqual(failed_checks(self.report()), [])

        def test_failed_reply_comparison_fails(self):
            for field in ("cold_equals_warm", "no_cache_equals_cold"):
                report = self.report()
                report[field] = False
                self.assertEqual(failed_checks(report), [field])

        def test_unsaved_prefix_fails(self):
            for field in ("saved_files", "saved_bytes"):
                report = self.report()
                report[field] = 0
                self.assertEqual(failed_checks(report), ["saved_prefix"])

        def test_missing_report_fields_fail(self):
            self.assertEqual(failed_checks({}),
                             ["cold_equals_warm", "no_cache_equals_cold", "saved_prefix"])

    result = unittest.main(argv=[sys.argv[0], "-v"], exit=False).result
    sys.exit(0 if result.wasSuccessful() else 1)

parser = argparse.ArgumentParser(description=(
    "Time to first token on a recorded opencode request from a fresh `bucle serve`: without the "
    "prefix cache, with an empty one, and after a restart. Greedy replies must match."))
parser.add_argument("bucle")
parser.add_argument("model")
parser.add_argument("exchanges", help="JSONL of recorded requests; line 2 is replayed")
parser.add_argument("out")
parser.add_argument("serve_flags", nargs=argparse.REMAINDER, help="extra `bucle serve` flags")
args = parser.parse_args()
BUCLE, MODEL, EXCHANGES, OUT, EXTRA = args.bucle, args.model, args.exchanges, args.out, args.serve_flags
OUT = Path(OUT)
OUT.mkdir(parents=True, exist_ok=True)
CACHE = OUT / "prefix-cache"
PORT = 18098
MAX = 64


def post(body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    text, first, usage = "", None, None
    start = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: {"):
                continue
            ev = json.loads(line[6:])
            usage = ev.get("usage") or usage
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                piece = (d.get("reasoning_content") or "") + (d.get("content") or "")
                for c in d.get("tool_calls") or []:
                    piece += json.dumps(c.get("function") or {})
                if piece and first is None:
                    first = time.time() - start
                text += piece
    return dict(text=text, ttft=first, seconds=time.time() - start, usage=usage)


def serve(tag, flags, bodies):
    log_path = OUT / f"serve-{tag}.log"
    with open(log_path, "w") as log, subprocess.Popen([BUCLE, "serve", MODEL, "--port", str(PORT), *flags, *EXTRA],
                                                      stderr=log, stdout=log) as server:
        try:
            for _ in range(1200):
                if "listening" in log_path.read_text():
                    break
                if server.poll() is not None:
                    raise SystemExit(f"serve exited: see {log_path}")
                time.sleep(0.5)
            else:
                raise SystemExit("serve did not start")
            replies = [post(body) for body in bodies]
        finally:
            server.terminate()
            server.wait()
    lines = [l for l in log_path.read_text().splitlines() if l.startswith("prefix cache:")]
    return replies, lines


L = [json.loads(l) for l in open(EXCHANGES)]
first = json.loads(L[1]["request"])
first.update(temperature=0, max_completion_tokens=MAX, stream=True, stream_options={"include_usage": True})
other = json.loads(json.dumps(first))
other["messages"] = [m for m in first["messages"] if m["role"] in ("system", "developer")] + [
    {"role": "user", "content": "List the files in this directory."}]

if CACHE.exists():
    shutil.rmtree(CACHE)
cache = ["--prefix-cache-dir", str(CACHE)]
runs = {
    "off": serve("off", ["--no-prefix-cache"], [first]),
    "cold": serve("cold", cache, [first]),
    "warm": serve("warm", cache, [first, other]),
}
(off, _), (cold, cold_log), (warm, warm_log) = runs["off"], runs["cold"], runs["warm"]
prompt = cold[0]["usage"]["prompt_tokens"]
files = sorted(CACHE.glob("*.prefix"))
size = sum(f.stat().st_size for f in files)
report = {
    "prompt_tokens": prompt,
    "ttft_s": {"no_cache": off[0]["ttft"], "cold_save": cold[0]["ttft"], "warm_load": warm[0]["ttft"],
               "warm_new_conversation": warm[1]["ttft"]},
    "saved_files": len(files),
    "saved_bytes": size,
    "saved_mib": round(size / 2**20, 1),
    "cold_equals_warm": cold[0]["text"] == warm[0]["text"],
    "no_cache_equals_cold": off[0]["text"] == cold[0]["text"],
    "log": cold_log + warm_log,
}
(OUT / "report.json").write_text(json.dumps(report, indent=1))
for tag, replies in (("off", off), ("cold", cold), ("warm", warm)):
    for i, r in enumerate(replies):
        (OUT / f"reply-{tag}-{i}.txt").write_text(r["text"])
print(json.dumps(report, indent=1))
failed = failed_checks(report)
if failed:
    print(f"FAIL: {', '.join(failed)}", file=sys.stderr)
sys.exit(1 if failed else 0)
