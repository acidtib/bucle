TASKS = [
    dict(
        id="fix_median",
        prompt="The tests in test_stats.py fail. Find and fix the bug in stats.py. Do not change the tests.",
        files={
            "stats.py": '''def mean(xs):
    return sum(xs) / len(xs)


def median(xs):
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return (s[mid] + s[mid + 1]) / 2
''',
            "test_stats.py": '''import unittest

from stats import mean, median


class StatsTest(unittest.TestCase):
    def test_mean(self):
        self.assertEqual(mean([1, 2, 3, 4]), 2.5)

    def test_median_odd(self):
        self.assertEqual(median([3, 1, 2]), 2)

    def test_median_even(self):
        self.assertEqual(median([4, 1, 3, 2]), 2.5)


if __name__ == "__main__":
    unittest.main()
''',
        },
        protected=["test_stats.py"],
        check='''from stats import median
assert median([4, 1, 3, 2]) == 2.5
assert median([1, 2]) == 1.5
assert median([7]) == 7
assert median([5, 1, 9]) == 5
''',
    ),
    dict(
        id="cli_reverse_flag",
        prompt=(
            "sortlines.py prints the lines of a file sorted. Add a --reverse flag that sorts in "
            "descending order and a --unique flag that drops duplicate lines. Both flags can be "
            "combined. Keep the existing behavior when no flag is given."
        ),
        files={
            "sortlines.py": '''import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    args = parser.parse_args()
    with open(args.path) as handle:
        lines = handle.read().splitlines()
    for line in sorted(lines):
        print(line)


if __name__ == "__main__":
    main()
''',
        },
        check='''import subprocess, sys
open("in.txt", "w").write("b\\na\\nc\\na\\n")
def run(*flags):
    return subprocess.run([sys.executable, "sortlines.py", "in.txt", *flags], capture_output=True, text=True, check=True).stdout.split()
assert run() == ["a", "a", "b", "c"]
assert run("--reverse") == ["c", "b", "a", "a"]
assert run("--unique") == ["a", "b", "c"]
assert run("--reverse", "--unique") == ["c", "b", "a"]
''',
    ),
    dict(
        id="rename_across_files",
        prompt=(
            "Rename the function get_usr to get_user everywhere in this project, including every "
            "call site. No name get_usr should remain."
        ),
        files={
            "users.py": '''USERS = {1: "ada", 2: "lin"}


def get_usr(user_id):
    return USERS.get(user_id)
''',
            "report.py": '''from users import get_usr


def greeting(user_id):
    name = get_usr(user_id)
    return f"hello {name}" if name else "hello stranger"
''',
            "admin.py": '''import users


def is_known(user_id):
    return users.get_usr(user_id) is not None
''',
        },
        check='''import pathlib
for path in pathlib.Path(".").glob("*.py"):
    if path.name != "check_task.py":
        assert "get_usr" not in path.read_text(), path
from report import greeting
from admin import is_known
from users import get_user
assert greeting(1) == "hello ada" and greeting(9) == "hello stranger"
assert is_known(2) and not is_known(3)
assert get_user(2) == "lin"
''',
    ),
    dict(
        id="implement_from_readme",
        prompt="Implement slugify in text_tools.py as README.md describes.",
        files={
            "README.md": '''# text_tools

`slugify(title: str) -> str` turns a title into a URL slug:

- lowercase everything;
- replace each run of characters that are not ASCII letters or digits with a single `-`;
- strip `-` from both ends.

`slugify("Hello, World!")` is `"hello-world"`, and `slugify("  Rust & CUDA 2026 ")` is `"rust-cuda-2026"`.
''',
            "text_tools.py": '''def slugify(title: str) -> str:
    raise NotImplementedError
''',
        },
        check='''from text_tools import slugify
assert slugify("Hello, World!") == "hello-world"
assert slugify("  Rust & CUDA 2026 ") == "rust-cuda-2026"
assert slugify("") == ""
assert slugify("---") == ""
assert slugify("Caf\\u00e9 au lait") == "caf-au-lait"
assert slugify("a__b") == "a-b"
''',
    ),
    dict(
        id="config_defaults",
        prompt=(
            "load_config in config.py crashes when settings.json leaves out a key. Make every key "
            "optional: missing keys take the values in DEFAULTS, and unknown keys in the file "
            "raise ValueError naming the key."
        ),
        files={
            "config.py": '''import json

DEFAULTS = {"host": "127.0.0.1", "port": 8080, "workers": 4}


def load_config(path):
    with open(path) as handle:
        data = json.load(handle)
    return {"host": data["host"], "port": data["port"], "workers": data["workers"]}
''',
            "settings.json": '{"port": 9000}\n',
        },
        check='''import json
from config import load_config
assert load_config("settings.json") == {"host": "127.0.0.1", "port": 9000, "workers": 4}
json.dump({}, open("empty.json", "w"))
assert load_config("empty.json") == {"host": "127.0.0.1", "port": 8080, "workers": 4}
json.dump({"host": "h", "port": 1, "workers": 2}, open("full.json", "w"))
assert load_config("full.json") == {"host": "h", "port": 1, "workers": 2}
json.dump({"prot": 1}, open("typo.json", "w"))
try:
    load_config("typo.json")
except ValueError as error:
    assert "prot" in str(error)
else:
    raise AssertionError("unknown key")
''',
    ),
    dict(
        id="tokenizer_bug",
        prompt=(
            "python3 main.py '2 * (3 + 40)' should print 86 but crashes or prints the wrong "
            "answer. Find the bug and fix it."
        ),
        files={
            "lexer.py": '''def tokenize(text):
    tokens = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch.isspace():
            i += 1
        elif ch.isdigit():
            j = i
            while j < len(text) and text[j].isdigit():
                j += 1
            tokens.append(("num", int(text[i])))
            i = j
        elif ch in "+-*/()":
            tokens.append(("op", ch))
            i += 1
        else:
            raise ValueError(f"bad character {ch!r}")
    return tokens
''',
            "parser.py": '''from lexer import tokenize


def evaluate(text):
    tokens = tokenize(text)
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else (None, None)

    def take():
        nonlocal pos
        pos += 1
        return tokens[pos - 1]

    def atom():
        kind, value = take()
        if kind == "num":
            return value
        if value == "(":
            result = expr()
            take()
            return result
        if value == "-":
            return -atom()
        raise ValueError("unexpected token")

    def term():
        result = atom()
        while peek()[1] in ("*", "/"):
            op = take()[1]
            rhs = atom()
            result = result * rhs if op == "*" else result // rhs
        return result

    def expr():
        result = term()
        while peek()[1] in ("+", "-"):
            op = take()[1]
            rhs = term()
            result = result + rhs if op == "+" else result - rhs
        return result

    return expr()
''',
            "main.py": '''import sys

from parser import evaluate

print(evaluate(sys.argv[1]))
''',
        },
        protected=["main.py"],
        check='''import subprocess, sys
def run(text):
    return subprocess.run([sys.executable, "main.py", text], capture_output=True, text=True, check=True).stdout.strip()
assert run("2 * (3 + 40)") == "86"
assert run("100 - 1") == "99"
assert run("12/5") == "2"
assert run("-(7)") == "-7"
''',
    ),
]
