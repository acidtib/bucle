#!/usr/bin/env python3

import argparse, json, subprocess, sys, time, urllib.request
from pathlib import Path

sys.path.insert(0, "compare-output/llama.cpp/gguf-py")
from gguf import GGUFReader

TOOL_JSON = b"<|content_invoke_tool_json|>"


def token_bytes(token, kind, dec):
    return bytes(dec[c] for c in token) if kind == 1 else token.encode()


def parse_generation(ids, tools, vocab, kinds, dec, end_token=None):
    tool_names = set(tools)
    answer, reasoning, calls = bytearray(), bytearray(), []
    state = ("content", "answer")

    def abandon():
        nonlocal state
        if state[0] == "name":
            answer.extend(state[1])
        elif state[0] == "json":
            answer.extend(state[1] + TOOL_JSON + state[2])
        state = ("content", "answer")

    def finish(name, raw):
        nonlocal state
        try:
            name_text = name.decode("utf-8")
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            name_text, payload = None, None
        if (name_text is not None and name_text in tool_names and isinstance(payload, dict)
                and payload.get("name") == name_text and isinstance(payload.get("args"), dict)):
            calls.append({"name": name_text, "arguments": payload["args"]})
        else:
            answer.extend(name + TOOL_JSON + raw)
        state = ("content", "answer")

    for id in ids:
        if id == end_token:
            break
        piece = token_bytes(vocab[id], kinds[id], dec)
        if piece == b"<|message_model|>":
            abandon()
            state = ("header",)
        elif piece == b"<|content_thinking|>" and state[0] in ("header", "content"):
            state = ("content", "reasoning")
        elif piece == b"<|content_text|>" and state[0] in ("header", "content"):
            state = ("content", "answer")
        elif piece == TOOL_JSON and state[0] == "name":
            state = ("json", state[1], bytearray())
        elif piece == b"<|end_message|>" and state[0] == "json":
            finish(state[1], state[2])
        elif piece == b"<|end_message|>" and state == ("content", "reasoning"):
            state = ("content", "answer")
        elif piece == b"<|end_message|>":
            abandon()
        elif state[0] == "header":
            state = ("name", bytearray(piece))
        elif state[0] in ("name", "json"):
            state[-1].extend(piece)
        else:
            (reasoning if state[1] == "reasoning" else answer).extend(piece)
    abandon()
    return {"reasoning": reasoning.decode("utf-8", "replace"),
            "content": answer.decode("utf-8", "replace"), "calls": calls}


def parse_arguments(call):
    arguments = call.get("arguments")
    if not isinstance(arguments, str):
        return None
    try:
        return json.loads(arguments)
    except json.JSONDecodeError:
        return None


def compare_turn(reply, ids, gen, tools, vocab, kinds, dec, end_token=None):
    expected = parse_generation(gen, tools, vocab, kinds, dec, end_token)
    usage = reply.get("usage") or {}
    calls = [{"name": call.get("name"), "arguments": parse_arguments(call)}
             for call in reply.get("calls") or []]
    return {
        "prompt_tokens": usage.get("prompt_tokens") == len(ids),
        "completion_tokens": usage.get("completion_tokens") == len(gen),
        "reasoning": reply.get("reasoning", "") == expected["reasoning"],
        "content": reply.get("content", "") == expected["content"],
        "calls": calls == expected["calls"],
        "reply": bool((reply.get("reasoning") or "").strip() or (reply.get("content") or "").strip()
                      or reply.get("calls")),
    }


if "--self-test" in sys.argv[1:]:
    import unittest

    class ServeBenchChecks(unittest.TestCase):
        def setUp(self):
            self.vocab = ["<|message_model|>", "<|content_thinking|>", "Need ", "the weather.",
                          "<|end_message|>", "<|content_text|>", "Checking.", "<|end_message|>",
                          "<|message_model|>", "forecast", "<|content_invoke_tool_json|>",
                          '{"name":"forecast","args":{"place":"Paris"}}', "<|end_message|>"]
            self.kinds = [3] * len(self.vocab)
            self.ids = list(range(len(self.vocab)))
            self.reply = {
                "reasoning": "Need the weather.",
                "content": "Checking.",
                "calls": [{"id": "call_1_0", "name": "forecast", "arguments": '{"place": "Paris"}'}],
                "usage": {"prompt_tokens": 4, "completion_tokens": len(self.ids)},
            }

        def checks(self, reply=None, ids=None):
            return compare_turn(reply or self.reply, ids or [1, 2, 3, 4], self.ids, ["forecast"],
                                self.vocab, self.kinds, {})

        def test_matching_reply_passes(self):
            self.assertTrue(all(self.checks().values()))

        def test_empty_reply_fails(self):
            reply = {"reasoning": "", "content": "", "calls": [],
                     "usage": {"prompt_tokens": 4, "completion_tokens": 0}}
            checks = compare_turn(reply, [1, 2, 3, 4], [], [], self.vocab, self.kinds, {})
            self.assertFalse(checks["reply"])
            self.assertFalse(all(checks.values()))

        def test_substring_reply_fails(self):
            for field, value in (("content", "heck"), ("reasoning", "Need")):
                reply = dict(self.reply)
                reply[field] = value
                checks = self.checks(reply)
                self.assertFalse(checks[field])
                self.assertFalse(all(checks.values()))

        def test_wrong_call_arguments_fail(self):
            reply = dict(self.reply)
            reply["calls"] = [{"id": "call_1_0", "name": "forecast",
                               "arguments": '{"place": "Rome"}'}]
            checks = self.checks(reply)
            self.assertFalse(checks["calls"])
            self.assertFalse(all(checks.values()))

        def test_wrong_completion_count_fails(self):
            reply = dict(self.reply)
            reply["usage"] = {"prompt_tokens": 4, "completion_tokens": len(self.ids) - 1}
            checks = self.checks(reply)
            self.assertFalse(checks["completion_tokens"])
            self.assertFalse(all(checks.values()))

        def test_end_token_is_not_part_of_the_reply(self):
            vocab = ["<|message_model|>", "<|content_text|>", "hello",
                     "<|content_model_end_sampling|>"]
            ids = list(range(len(vocab)))
            reply = {"reasoning": "", "content": "hello", "calls": [],
                     "usage": {"prompt_tokens": 4, "completion_tokens": len(ids)}}
            checks = compare_turn(reply, [1, 2, 3, 4], ids, [], vocab, [3] * len(vocab), {},
                                  end_token=3)
            self.assertTrue(all(checks.values()))

        def test_missing_usage_fails(self):
            reply = dict(self.reply)
            reply.pop("usage")
            checks = self.checks(reply)
            self.assertFalse(checks["prompt_tokens"] or checks["completion_tokens"])

    result = unittest.main(argv=[sys.argv[0], "-v"], exit=False).result
    sys.exit(0 if result.wasSuccessful() else 1)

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
END = fields["tokenizer.ggml.eot_token_id"].contents()
DEC = byte_decoder()


def detok(ids):
    out = bytearray()
    for i in ids:
        out += token_bytes(VOCAB[i], TYPES[i], DEC)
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
    usage = r.get("usage") or {}
    got = usage.get("completion_tokens")
    steps = got if isinstance(got, int) and got > 0 else 1
    gen = bench(ids, steps)
    raw = detok(gen)
    tools = [tool.get("function", tool).get("name") for tool in body.get("tools") or []]
    end = END if r.get("finish") in ("stop", "tool_calls") else None
    checks = compare_turn(r, ids, gen, tools, VOCAB, TYPES, DEC, end)
    ok &= all(checks.values())
    (OUT / f"turn{n}.json").write_text(json.dumps(dict(serve=r, bench_ids=gen, bench_text=raw), indent=1))
    print(f"{TAG} turn {n}: prompt {len(ids)} serve {usage.get('prompt_tokens')}, {got} tokens in {r['seconds']:.1f} s, "
          f"finish {r['finish']}, calls {[c['name'] for c in r.get('calls') or []]}, {checks}", flush=True)
print(f"{TAG}: {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
