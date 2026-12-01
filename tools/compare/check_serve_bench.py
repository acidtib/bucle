#!/usr/bin/env python3

import argparse, json, subprocess, sys, time, urllib.request
from pathlib import Path

sys.path.insert(0, "compare-output/llama.cpp/gguf-py")
from gguf import GGUFReader

parser = argparse.ArgumentParser(description=(
    "Replay a recorded opencode request and a follow-up turn through `bucle serve`, then the same "
    "prompt IDs through `bucle bench`. Greedy output must match token for token. Needs the "
    "tokenizer examples and the pinned llama.cpp checkout's gguf-py."))
parser.add_argument("bucle")
parser.add_argument("model")
parser.add_argument("exchanges", help="JSONL: line 1 the first turn, line 2 the turn after a tool call")
parser.add_argument("out")
parser.add_argument("--draft")
args = parser.parse_args()
BUCLE, MODEL, EXCHANGES, OUT, DRAFT = args.bucle, args.model, args.exchanges, args.out, args.draft
OUT = Path(OUT)
TAG = OUT.name
OUT.mkdir(parents=True, exist_ok=True)
PORT = 18099
MAX = 256


def byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


fields = GGUFReader(MODEL).fields
VOCAB = fields["tokenizer.ggml.tokens"].contents()
TYPES = fields["tokenizer.ggml.token_type"].contents()
DEC = byte_decoder()


def detok(ids):
    out = bytearray()
    for i in ids:
        t = VOCAB[i]
        out += t.encode() if TYPES[i] != 1 else bytes(DEC[c] for c in t)
    return out.decode("utf-8", "replace")


def canonical(messages):
    for m in messages:
        for c in m.get("tool_calls") or []:
            if isinstance(c["function"]["arguments"], str):
                c["function"]["arguments"] = json.loads(c["function"]["arguments"])
    return messages


def render_ids(body):
    msg = json.dumps({"messages": canonical(json.loads(json.dumps(body["messages"]))), "tools": body.get("tools")})
    text = subprocess.run(["target/release/examples/render_chat", MODEL], input=msg + "\n", text=True,
                          capture_output=True, check=True).stdout
    prompt = json.loads(text)
    tok = subprocess.run(["target/release/examples/tokenize", MODEL], input=json.dumps([prompt, True]) + "\n",
                         text=True, capture_output=True, check=True).stdout.splitlines()
    return json.loads(tok[1])


def post(body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    reasoning, content, calls, usage, finish = "", "", {}, None, None
    start = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: {"):
                continue
            ev = json.loads(line[6:])
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                reasoning += d.get("reasoning_content") or ""
                content += d.get("content") or ""
                for c in d.get("tool_calls") or []:
                    slot = calls.setdefault(c["index"], {"id": "", "name": "", "arguments": ""})
                    slot["id"] += c.get("id") or ""
                    f = c.get("function") or {}
                    slot["name"] += f.get("name") or ""
                    slot["arguments"] += f.get("arguments") or ""
                finish = ch.get("finish_reason") or finish
    return dict(reasoning=reasoning, content=content, calls=[calls[k] for k in sorted(calls)], usage=usage,
                finish=finish, seconds=time.time() - start)


def bench(ids, steps):
    path = OUT / f"bench-{len(ids)}.ids"
    cmd = [BUCLE, "bench", MODEL, "--device", "cuda", "--steps", str(steps), "--tokens", ",".join(map(str, ids)),
           "--dump-decode-tokens", str(path)]
    subprocess.run(cmd, check=True, capture_output=True)
    return [int(x) for x in path.read_text().split()]


L = [json.loads(l) for l in open(EXCHANGES)]
first = json.loads(L[1]["request"])
first.update(temperature=0, max_completion_tokens=MAX, stream=True, stream_options={"include_usage": True})
tool_reply = json.loads(L[2]["request"])["messages"][3]["content"]

flags = ["--port", str(PORT)] + (["--draft", DRAFT] if DRAFT else [])
log = open(OUT / "serve.log", "w")
turns = []
with subprocess.Popen([BUCLE, "serve", MODEL, *flags], stderr=log, stdout=log) as server:
    try:
        for _ in range(600):
            if "listening" in (OUT / "serve.log").read_text():
                break
            time.sleep(0.5)
        else:
            raise SystemExit("serve did not start")
        r1 = post(first)
        assistant = {"role": "assistant", "content": r1["content"] or None, "reasoning_content": r1["reasoning"]}
        follow = dict(first)
        if r1["calls"]:
            assistant["tool_calls"] = [{"id": c["id"], "type": "function",
                                        "function": {"name": c["name"], "arguments": c["arguments"]}} for c in r1["calls"]]
            follow["messages"] = first["messages"] + [assistant] + [
                {"role": "tool", "tool_call_id": c["id"], "content": tool_reply} for c in r1["calls"]]
        else:
            follow["messages"] = first["messages"] + [assistant, {"role": "user", "content": "Go on."}]
        r2 = post(follow)
        turns = [(first, r1), (follow, r2)]
    finally:
        server.terminate()
        server.wait()

ok = True
for n, (body, r) in enumerate(turns, 1):
    ids = render_ids(body)
    got = r["usage"]["completion_tokens"]
    gen = bench(ids, max(got, 1))[:got]
    raw = detok(gen)
    checks = {
        "prompt_tokens": r["usage"]["prompt_tokens"] == len(ids),
        "reasoning": r["reasoning"].strip() in raw,
        "content": r["content"].strip() in raw,
        "calls": all(c["name"] in raw and json.dumps(json.loads(c["arguments"]), separators=(",", ":")) in
                     raw.replace(", ", ",").replace(": ", ":") for c in r["calls"]),
    }
    ok &= all(checks.values())
    (OUT / f"turn{n}.json").write_text(json.dumps(dict(serve=r, bench_ids=gen, bench_text=raw), indent=1))
    print(f"{TAG} turn {n}: prompt {len(ids)} serve {r['usage']['prompt_tokens']}, {got} tokens in {r['seconds']:.1f} s, "
          f"finish {r['finish']}, calls {[c['name'] for c in r['calls']]}, {checks}", flush=True)
print(f"{TAG}: {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
