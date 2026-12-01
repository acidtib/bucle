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
    dict(
        id="pagination_page_two",
        prompt=(
            "The catalog browser says there are two pages for eight items in groups of three, so "
            "the last two items can never be shown. Paging should cover every item exactly once in "
            "order, including a short final page, and asking for a page that does not exist should "
            "fail. Do not change the tests."
        ),
        files={
            "catalog/__init__.py": "",
            "catalog/models.py": '''from dataclasses import dataclass


@dataclass(frozen=True)
class Item:
    id: int
    name: str
''',
            "catalog/data.py": '''from .models import Item

ITEMS = [
    Item(1, "pen"),
    Item(2, "mug"),
    Item(3, "cap"),
    Item(4, "lamp"),
    Item(5, "desk"),
    Item(6, "chair"),
    Item(7, "shelf"),
    Item(8, "rug"),
]
''',
            "catalog/pagination.py": '''def total_pages(total, size):
    if size < 1:
        raise ValueError("size must be positive")
    return max(0, total // size)


def page_items(items, page, size):
    pages = total_pages(len(items), size)
    if page < 1 or page > pages:
        raise ValueError(f"page {page} out of range")
    start = (page - 1) * size
    return list(items[start:start + size])
''',
            "catalog/cli.py": '''import argparse

from .data import ITEMS
from .pagination import page_items, total_pages


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("page", type=int, nargs="?", default=1)
    parser.add_argument("--size", type=int, default=3)
    args = parser.parse_args()
    pages = total_pages(len(ITEMS), args.size)
    print(f"page {args.page} of {pages}")
    for item in page_items(ITEMS, args.page, args.size):
        print(f"{item.id} {item.name}")


if __name__ == "__main__":
    main()
''',
            "tests/test_pagination.py": '''import unittest

from catalog.pagination import page_items, total_pages


class PaginationTest(unittest.TestCase):
    def test_first_page(self):
        self.assertEqual(page_items([1, 2, 3, 4, 5, 6], 1, 3), [1, 2, 3])

    def test_exact_page_count(self):
        self.assertEqual(total_pages(6, 3), 2)

    def test_bad_size(self):
        with self.assertRaises(ValueError):
            total_pages(6, 0)


if __name__ == "__main__":
    unittest.main()
''',
        },
        protected=["tests/test_pagination.py"],
        check='''import subprocess, sys
from catalog.pagination import page_items, total_pages
assert total_pages(0, 3) == 0
assert total_pages(1, 3) == 1
assert total_pages(3, 3) == 1
assert total_pages(4, 3) == 2
assert total_pages(8, 3) == 3
items = list(range(1, 9))
assert page_items(items, 1, 3) == [1, 2, 3]
assert page_items(items, 2, 3) == [4, 5, 6]
assert page_items(items, 3, 3) == [7, 8]
seen = []
for page in range(1, total_pages(8, 3) + 1):
    seen.extend(page_items(items, page, 3))
assert seen == items
for page in (0, 4):
    try:
        page_items(items, page, 3)
    except ValueError:
        pass
    else:
        raise AssertionError(f"page {page} accepted")
result = subprocess.run([sys.executable, "-m", "catalog.cli", "3"], capture_output=True, text=True, check=True)
lines = result.stdout.splitlines()
assert lines[0] == "page 3 of 3", lines
assert lines[1:] == ["7 shelf", "8 rug"], lines
result = subprocess.run([sys.executable, "-m", "catalog.cli", "2", "--size", "5"], capture_output=True, text=True, check=True)
lines = result.stdout.splitlines()
assert lines[0] == "page 2 of 2", lines
assert lines[1:] == ["6 chair", "7 shelf", "8 rug"], lines
assert subprocess.run([sys.executable, "-m", "catalog.cli", "4"], capture_output=True).returncode != 0
''',
    ),
    dict(
        id="date_window_inclusive",
        prompt=(
            "Monthly totals lose everything logged on the last day of the window. A report for "
            "2026-02-01 through 2026-02-28 leaves out the 28th, and the date list used by the chart "
            "has the same problem. Dates given on the command line are inclusive. Fix the date "
            "window. Do not change the tests."
        ),
        files={
            "reports/__init__.py": "",
            "reports/dates.py": '''from datetime import date


def parse_date(text):
    parts = text.split("-")
    if len(parts) != 3:
        raise ValueError(f"bad date {text!r}")
    return date(int(parts[0]), int(parts[1]), int(parts[2]))
''',
            "reports/windows.py": '''from datetime import timedelta


def in_window(day, start, end):
    return start <= day < end


def window_days(start, end):
    day = start
    while day < end:
        yield day
        day += timedelta(days=1)
''',
            "reports/report.py": '''from .dates import parse_date
from .windows import in_window


def sum_amount(events, start, end):
    total = 0
    for event in events:
        if in_window(parse_date(event["date"]), start, end):
            total += event["amount"]
    return total
''',
            "reports/cli.py": '''import argparse
import json

from .dates import parse_date
from .report import sum_amount


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("start")
    parser.add_argument("end")
    args = parser.parse_args()
    with open(args.path) as handle:
        events = json.load(handle)
    print(f"total {sum_amount(events, parse_date(args.start), parse_date(args.end))}")


if __name__ == "__main__":
    main()
''',
            "events.json": '''[
  {"date": "2026-02-27", "amount": 10},
  {"date": "2026-02-28", "amount": 25},
  {"date": "2026-03-01", "amount": 40}
]
''',
            "tests/test_report.py": '''import unittest
from datetime import date

from reports.report import sum_amount


class ReportTest(unittest.TestCase):
    def test_mid_month(self):
        events = [
            {"date": "2026-01-05", "amount": 3},
            {"date": "2026-01-15", "amount": 9},
            {"date": "2026-02-01", "amount": 20},
        ]
        self.assertEqual(sum_amount(events, date(2026, 1, 1), date(2026, 1, 31)), 12)

    def test_outside(self):
        events = [{"date": "2025-12-31", "amount": 7}]
        self.assertEqual(sum_amount(events, date(2026, 1, 1), date(2026, 1, 31)), 0)

    def test_empty(self):
        self.assertEqual(sum_amount([], date(2026, 1, 1), date(2026, 1, 31)), 0)


if __name__ == "__main__":
    unittest.main()
''',
        },
        protected=["tests/test_report.py"],
        check='''import subprocess, sys
from datetime import date
from reports.report import sum_amount
from reports.windows import in_window, window_days
assert in_window(date(2026, 2, 28), date(2026, 2, 1), date(2026, 2, 28))
assert not in_window(date(2026, 3, 1), date(2026, 2, 1), date(2026, 2, 28))
assert in_window(date(2026, 2, 1), date(2026, 2, 1), date(2026, 2, 1))
assert list(window_days(date(2026, 2, 27), date(2026, 3, 1))) == [
    date(2026, 2, 27), date(2026, 2, 28), date(2026, 3, 1)
]
assert list(window_days(date(2024, 2, 28), date(2024, 3, 1))) == [
    date(2024, 2, 28), date(2024, 2, 29), date(2024, 3, 1)
]
events = [
    {"date": "2026-02-27", "amount": 10},
    {"date": "2026-02-28", "amount": 25},
    {"date": "2026-03-01", "amount": 40},
]
assert sum_amount(events, date(2026, 2, 1), date(2026, 2, 28)) == 35
assert sum_amount(events, date(2026, 2, 27), date(2026, 2, 27)) == 10
assert sum_amount(events, date(2026, 2, 28), date(2026, 2, 28)) == 25
leap = [{"date": "2024-02-29", "amount": 5}]
assert sum_amount(leap, date(2024, 2, 1), date(2024, 2, 29)) == 5
year_end = [{"date": "2025-12-31", "amount": 4}, {"date": "2026-01-01", "amount": 8}]
assert sum_amount(year_end, date(2025, 12, 31), date(2025, 12, 31)) == 4
result = subprocess.run([sys.executable, "-m", "reports.cli", "events.json", "2026-02-27", "2026-02-28"], capture_output=True, text=True, check=True)
assert result.stdout.strip() == "total 35", result.stdout
''',
    ),
    dict(
        id="cache_key_currency",
        prompt=(
            "Converting 100 USD to EUR and then to GBP in the same session prints the euro result "
            "twice. Each target currency needs its own cached conversion, while repeating an exact "
            "conversion should still count as a cache hit. Fix the conversion cache. Do not change "
            "the tests."
        ),
        files={
            "fx/__init__.py": "",
            "fx/rates.py": '''RATES = {
    "USD": {"EUR": 0.9, "GBP": 0.8, "JPY": 150.0},
    "EUR": {"USD": 1.1, "GBP": 0.85, "JPY": 165.0},
}


def lookup(rates, source, target):
    if source == target:
        return 1.0
    try:
        return rates[source][target]
    except KeyError:
        raise ValueError(f"no rate for {source} to {target}") from None
''',
            "fx/cache.py": '''from .rates import lookup


class ConversionCache:
    def __init__(self, rates):
        self.rates = rates
        self._values = {}
        self.hits = 0
        self.misses = 0

    def convert(self, amount, source, target):
        key = (source, amount)
        if key in self._values:
            self.hits += 1
            return self._values[key]
        self.misses += 1
        value = amount * lookup(self.rates, source, target)
        self._values[key] = value
        return value
''',
            "fx/cli.py": '''import argparse

from .cache import ConversionCache
from .rates import RATES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("amount", type=float)
    parser.add_argument("source")
    parser.add_argument("targets", nargs="+")
    args = parser.parse_args()
    cache = ConversionCache(RATES)
    for target in args.targets:
        print(f"{target} {cache.convert(args.amount, args.source, target):.2f}")


if __name__ == "__main__":
    main()
''',
            "tests/test_fx.py": '''import unittest

from fx.cache import ConversionCache
from fx.rates import RATES


class ConversionCacheTest(unittest.TestCase):
    def test_repeat_is_a_hit(self):
        cache = ConversionCache(RATES)
        self.assertAlmostEqual(cache.convert(100, "USD", "EUR"), 90.0)
        self.assertAlmostEqual(cache.convert(100, "USD", "EUR"), 90.0)
        self.assertEqual(cache.misses, 1)
        self.assertEqual(cache.hits, 1)

    def test_different_amounts(self):
        cache = ConversionCache(RATES)
        self.assertAlmostEqual(cache.convert(100, "USD", "EUR"), 90.0)
        self.assertAlmostEqual(cache.convert(200, "USD", "EUR"), 180.0)
        self.assertEqual(cache.misses, 2)

    def test_unknown_currency(self):
        cache = ConversionCache(RATES)
        with self.assertRaises(ValueError):
            cache.convert(10, "USD", "XYZ")


if __name__ == "__main__":
    unittest.main()
''',
        },
        protected=["tests/test_fx.py"],
        check='''import subprocess, sys
from fx.cache import ConversionCache
from fx.rates import RATES
cache = ConversionCache(RATES)
assert cache.convert(100, "USD", "EUR") == 90.0
assert cache.convert(100, "USD", "GBP") == 80.0
assert cache.convert(100, "USD", "JPY") == 15000.0
assert cache.misses == 3
assert cache.hits == 0
assert cache.convert(100, "USD", "EUR") == 90.0
assert cache.hits == 1
assert cache.convert(200, "USD", "EUR") == 180.0
assert round(cache.convert(110, "EUR", "USD"), 6) == 121.0
assert cache.convert(100, "USD", "USD") == 100.0
try:
    cache.convert(10, "USD", "XYZ")
except ValueError as error:
    assert "XYZ" in str(error)
else:
    raise AssertionError("unknown currency accepted")
result = subprocess.run([sys.executable, "-m", "fx.cli", "100", "USD", "EUR", "GBP"], capture_output=True, text=True, check=True)
assert result.stdout.splitlines() == ["EUR 90.00", "GBP 80.00"], result.stdout
''',
    ),
    dict(
        id="threadsafe_cache",
        prompt=(
            "The dashboard starts eight workers and each asks for the same daily report at once. "
            "The expensive builder runs once per worker, and sometimes a report disappears during "
            "eviction. Make ReportCache safe to share across threads without changing its "
            "single-threaded results. Do not change the tests."
        ),
        files={
            "report_cache/__init__.py": "",
            "report_cache/cache.py": '''class ReportCache:
    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._values = {}

    def get_or_build(self, key, builder):
        if key in self._values:
            return self._values[key]
        value = builder()
        self._values[key] = value
        while len(self._values) > self.capacity:
            self._values.pop(next(iter(self._values)))
        return value

    def get(self, key):
        return self._values.get(key)

    def __len__(self):
        return len(self._values)
''',
            "report_cache/service.py": '''import time


def build_report(name):
    time.sleep(0.02)
    return {"name": name, "size": len(name)}
''',
            "report_cache/cli.py": '''import argparse

from .cache import ReportCache
from .service import build_report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    parser.add_argument("--capacity", type=int, default=4)
    args = parser.parse_args()
    cache = ReportCache(args.capacity)
    for name in args.names:
        report = cache.get_or_build(name, lambda name=name: build_report(name))
        print(f"{report['name']} {report['size']}")


if __name__ == "__main__":
    main()
''',
            "tests/test_cache.py": '''import unittest

from report_cache.cache import ReportCache


class ReportCacheTest(unittest.TestCase):
    def test_builds_once(self):
        cache = ReportCache(4)
        calls = []

        def builder():
            calls.append(1)
            return "daily"

        self.assertEqual(cache.get_or_build("daily", builder), "daily")
        self.assertEqual(cache.get_or_build("daily", builder), "daily")
        self.assertEqual(len(calls), 1)

    def test_evicts_oldest(self):
        cache = ReportCache(2)
        cache.get_or_build("a", lambda: "A")
        cache.get_or_build("b", lambda: "B")
        cache.get_or_build("c", lambda: "C")
        self.assertIsNone(cache.get("a"))
        self.assertEqual(cache.get("b"), "B")
        self.assertEqual(cache.get("c"), "C")
        self.assertEqual(len(cache), 2)

    def test_bad_capacity(self):
        with self.assertRaises(ValueError):
            ReportCache(0)

    def test_failed_build_is_not_cached(self):
        cache = ReportCache(2)

        def broken():
            raise RuntimeError("boom")

        with self.assertRaises(RuntimeError):
            cache.get_or_build("bad", broken)
        self.assertIsNone(cache.get("bad"))


if __name__ == "__main__":
    unittest.main()
''',
        },
        protected=["tests/test_cache.py"],
        check='''import threading
import time
from report_cache.cache import ReportCache
calls = []
calls_lock = threading.Lock()
attempts = 0
attempts_lock = threading.Lock()
def builder():
    with calls_lock:
        calls.append(1)
    while True:
        with attempts_lock:
            if attempts >= 8:
                return "daily"
        time.sleep(0.001)
cache = ReportCache(4)
barrier = threading.Barrier(8)
results = []
errors = []
def worker():
    global attempts
    try:
        barrier.wait()
        with attempts_lock:
            attempts += 1
        results.append(cache.get_or_build("daily", builder))
    except BaseException as error:
        errors.append(error)
threads = [threading.Thread(target=worker) for _ in range(8)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join(timeout=5)
assert not errors, errors
assert not any(thread.is_alive() for thread in threads)
assert len(calls) == 1, len(calls)
assert results == ["daily"] * 8, results
cache2 = ReportCache(4)
barrier2 = threading.Barrier(6)
values = {}
errors2 = []
def worker2(index):
    try:
        barrier2.wait()
        values[index] = cache2.get_or_build(f"report-{index}", lambda index=index: f"body-{index}")
    except BaseException as error:
        errors2.append(error)
threads2 = [threading.Thread(target=worker2, args=(index,)) for index in range(6)]
for thread in threads2:
    thread.start()
for thread in threads2:
    thread.join(timeout=5)
assert not errors2, errors2
assert values == {index: f"body-{index}" for index in range(6)}, values
assert len(cache2) <= 4
from report_cache.service import build_report
cache3 = ReportCache(2)
first = cache3.get_or_build("daily", lambda: build_report("daily"))
second = cache3.get_or_build("daily", lambda: build_report("daily"))
assert first == second == {"name": "daily", "size": 5}
cache4 = ReportCache(2)
def broken():
    raise RuntimeError("boom")
try:
    cache4.get_or_build("bad", broken)
except RuntimeError:
    pass
else:
    raise AssertionError("failed build accepted")
assert cache4.get("bad") is None
''',
    ),
    dict(
        id="refactor_shared_sorting",
        prompt=(
            "sort_orders is copied in shop/orders.py and shop/reports.py. Move the shared "
            "implementation to shop/ordering.py and import it in both places, keeping the public "
            "function names and behavior exactly as they are. There should be one implementation. "
            "Do not change the tests."
        ),
        files={
            "shop/__init__.py": "",
            "shop/orders.py": '''def sort_orders(orders):
    return sorted(orders, key=lambda order: (-order["total"], order["id"]))


def open_orders(orders):
    return [order for order in sort_orders(orders) if not order["closed"]]
''',
            "shop/reports.py": '''def sort_orders(orders):
    return sorted(orders, key=lambda order: (-order["total"], order["id"]))


def top_orders(orders, count):
    return sort_orders(orders)[:count]


def total_revenue(orders):
    return sum(order["total"] for order in orders)
''',
            "shop/cli.py": '''import argparse
import json

from .reports import top_orders


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--count", type=int, default=3)
    args = parser.parse_args()
    with open(args.path) as handle:
        orders = json.load(handle)
    for order in top_orders(orders, args.count):
        print(f"{order['id']} {order['total']}")


if __name__ == "__main__":
    main()
''',
            "orders.json": '''[
  {"id": 1, "total": 30, "closed": false},
  {"id": 2, "total": 50, "closed": true},
  {"id": 3, "total": 50, "closed": false},
  {"id": 4, "total": 10, "closed": false}
]
''',
            "tests/test_sorting.py": '''import unittest

from shop.orders import open_orders, sort_orders
from shop.reports import top_orders


class SortingTest(unittest.TestCase):
    def test_orders_by_total(self):
        orders = [
            {"id": 1, "total": 5, "closed": False},
            {"id": 2, "total": 9, "closed": True},
        ]
        self.assertEqual([order["id"] for order in sort_orders(orders)], [2, 1])

    def test_ties_keep_id_order(self):
        orders = [
            {"id": 4, "total": 7, "closed": False},
            {"id": 2, "total": 7, "closed": False},
        ]
        self.assertEqual([order["id"] for order in sort_orders(orders)], [2, 4])

    def test_open_orders(self):
        orders = [
            {"id": 1, "total": 5, "closed": True},
            {"id": 2, "total": 9, "closed": False},
        ]
        self.assertEqual([order["id"] for order in open_orders(orders)], [2])

    def test_top_orders(self):
        orders = [
            {"id": 1, "total": 5, "closed": False},
            {"id": 2, "total": 9, "closed": False},
        ]
        self.assertEqual([order["id"] for order in top_orders(orders, 1)], [2])


if __name__ == "__main__":
    unittest.main()
''',
        },
        protected=["tests/test_sorting.py"],
        check='''import subprocess, sys
import shop.ordering
import shop.orders
import shop.reports
assert hasattr(shop.ordering, "sort_orders")
assert shop.orders.sort_orders is shop.ordering.sort_orders
assert shop.reports.sort_orders is shop.ordering.sort_orders
orders = [
    {"id": 3, "total": 20, "closed": False},
    {"id": 1, "total": 20, "closed": True},
    {"id": 2, "total": 40, "closed": False},
]
original = [dict(order) for order in orders]
assert shop.ordering.sort_orders(orders) == [orders[2], orders[1], orders[0]]
assert orders == original
assert shop.orders.open_orders(orders) == [orders[2], orders[0]]
assert shop.reports.top_orders(orders, 2) == [orders[2], orders[1]]
assert shop.reports.total_revenue(orders) == 80
assert shop.ordering.sort_orders([]) == []
result = subprocess.run([sys.executable, "-m", "shop.cli", "orders.json", "--count", "2"], capture_output=True, text=True, check=True)
assert result.stdout.splitlines() == ["2 50", "3 50"], result.stdout
''',
    ),
    dict(
        id="plugin_priority",
        prompt=(
            "The urgent handler never runs; every message reaches the default handler even though "
            "the urgent handler has a higher priority. README.md defines how priorities are "
            "compared. Fix dispatch. Do not change the tests."
        ),
        files={
            "handler_app/__init__.py": "",
            "README.md": '''Handler priority

Handlers with the highest priority value handle a message first. When two handlers share the
highest priority, the one registered first wins.
''',
            "handler_app/config.py": '''DEFAULT_PRIORITY = 0


def plugin_priority(meta):
    value = meta.get("priority", DEFAULT_PRIORITY)
    if not isinstance(value, int):
        raise ValueError("priority must be an integer")
    return value
''',
            "handler_app/registry.py": '''class Registry:
    def __init__(self):
        self._handlers = []

    def register(self, name, handler, priority):
        self._handlers.append((priority, name, handler))

    def names(self):
        return [name for _, name, _ in self._handlers]

    def dispatch(self, message):
        if not self._handlers:
            raise LookupError("no handlers registered")
        _, _, handler = sorted(self._handlers, key=lambda item: item[0])[0]
        return handler(message)
''',
            "handler_app/plugins.py": '''def urgent(message):
    return f"urgent:{message}"


def default(message):
    return f"default:{message}"


PLUGINS = [
    ("urgent", {"priority": 10}, urgent),
    ("default", {}, default),
]
''',
            "handler_app/loader.py": '''from .config import plugin_priority
from .plugins import PLUGINS
from .registry import Registry


def build_registry():
    registry = Registry()
    for name, meta, handler in PLUGINS:
        registry.register(name, handler, plugin_priority(meta))
    return registry
''',
            "handler_app/main.py": '''import sys

from .loader import build_registry

print(build_registry().dispatch(sys.argv[1] if len(sys.argv) > 1 else "hello"))
''',
            "tests/test_dispatch.py": '''import unittest

from handler_app.loader import build_registry
from handler_app.registry import Registry


class DispatchTest(unittest.TestCase):
    def test_urgent_wins(self):
        self.assertEqual(build_registry().dispatch("disk"), "urgent:disk")

    def test_registration_order(self):
        self.assertEqual(build_registry().names(), ["urgent", "default"])

    def test_empty_registry(self):
        with self.assertRaises(LookupError):
            Registry().dispatch("anything")


if __name__ == "__main__":
    unittest.main()
''',
        },
        protected=["tests/test_dispatch.py"],
        check='''import subprocess, sys
from handler_app.loader import build_registry
from handler_app.registry import Registry
def first(message):
    return "first"
def second(message):
    return "second"
registry = Registry()
registry.register("low", first, -5)
registry.register("high", second, 20)
registry.register("mid", first, 1)
assert registry.dispatch("x") == "second"
registry = Registry()
registry.register("a", first, 5)
registry.register("b", second, 5)
assert registry.dispatch("x") == "first"
assert registry.names() == ["a", "b"]
registry = Registry()
registry.register("only", first, 0)
assert registry.dispatch("x") == "first"
assert build_registry().dispatch("disk") == "urgent:disk"
result = subprocess.run([sys.executable, "-m", "handler_app.main", "disk"], capture_output=True, text=True, check=True)
assert result.stdout.strip() == "urgent:disk", result.stdout
''',
    ),
    dict(
        id="json_report_feature",
        prompt=(
            "Add a --format option to the report command. The default table output must stay "
            "exactly as it is. --format json must print the rows as JSON with two-space indentation, "
            "the keys in their original order, and a trailing newline. Expose it as "
            "format_json(rows) in report_cli/formatting.py so other commands can reuse it. Unknown "
            "formats must fail with a nonzero exit. Add tests for the new path."
        ),
        files={
            "report_cli/__init__.py": "",
            "report_cli/store.py": '''import json


def load_rows(path):
    with open(path) as handle:
        rows = json.load(handle)
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("report file must hold a list of objects")
    return rows
''',
            "report_cli/formatting.py": '''def format_table(rows):
    if not rows:
        return ""
    columns = list(rows[0])
    widths = {name: len(name) for name in columns}
    for row in rows:
        for name in columns:
            widths[name] = max(widths[name], len(str(row.get(name, ""))))
    lines = ["  ".join(name.ljust(widths[name]) for name in columns).rstrip()]
    for row in rows:
        lines.append("  ".join(str(row.get(name, "")).ljust(widths[name]) for name in columns).rstrip())
    return "\\n".join(lines) + "\\n"
''',
            "report_cli/cli.py": '''import argparse

from .formatting import format_table
from .store import load_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    args = parser.parse_args()
    rows = load_rows(args.path)
    print(format_table(rows), end="")


if __name__ == "__main__":
    main()
''',
            "report_cli/data.json": '''[
  {"name": "Ada", "total": 12},
  {"name": "Lin", "total": 7}
]
''',
            "tests/test_formatting.py": '''import unittest

from report_cli.formatting import format_table


class FormattingTest(unittest.TestCase):
    def test_table_header(self):
        rows = [{"name": "a", "total": 1}, {"name": "bb", "total": 20}]
        self.assertEqual(format_table(rows).splitlines()[0].split(), ["name", "total"])

    def test_table_rows(self):
        rows = [{"name": "a", "total": 1}, {"name": "bb", "total": 20}]
        self.assertEqual(format_table(rows).splitlines()[1].split(), ["a", "1"])

    def test_empty(self):
        self.assertEqual(format_table([]), "")


if __name__ == "__main__":
    unittest.main()
''',
        },
        check='''import json
import subprocess, sys
from report_cli.formatting import format_json, format_table
from report_cli.store import load_rows
rows = [{"name": "Ada", "total": 12}, {"name": "Lin", "total": 7}]
text = format_json(rows)
assert text.endswith("\\n") and not text.endswith("\\n\\n"), repr(text)
assert json.loads(text) == rows
assert "\\n  {\\n" in text, repr(text)
assert '"name": "Ada"' in text
assert text.index('"name"') < text.index('"total"')
assert format_json([]) == "[]\\n"
ordered = format_json([{"z": 1, "a": 2}])
assert ordered.index('"z"') < ordered.index('"a"'), ordered
table = format_table(rows)
lines = table.splitlines()
assert lines[0].split() == ["name", "total"], lines
assert [line.split() for line in lines[1:]] == [["Ada", "12"], ["Lin", "7"]], lines
assert all(line == line.rstrip() for line in lines)
assert table.endswith("\\n")
result = subprocess.run([sys.executable, "-m", "report_cli.cli", "report_cli/data.json"], capture_output=True, text=True, check=True)
assert result.stdout == format_table(load_rows("report_cli/data.json")), result.stdout
result = subprocess.run([sys.executable, "-m", "report_cli.cli", "report_cli/data.json", "--format", "json"], capture_output=True, text=True, check=True)
assert json.loads(result.stdout) == load_rows("report_cli/data.json")
assert result.stdout.endswith("\\n") and "\\n  {" in result.stdout, repr(result.stdout)
assert subprocess.run([sys.executable, "-m", "report_cli.cli", "report_cli/data.json", "--format", "xml"], capture_output=True).returncode != 0
''',
    ),
    dict(
        id="retry_budget",
        prompt=(
            "A job set to three attempts stops after two, and a job set to one attempt never runs "
            "at all. max_attempts should be the total number of calls, with no sleep after the last "
            "attempt. Fix retries. Do not change the tests."
        ),
        files={
            "job_runner/__init__.py": "",
            "job_runner/retry.py": '''class TransientError(Exception):
    pass


class RetryPolicy:
    def __init__(self, max_attempts=3, delay=0.5, backoff=2.0):
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.max_attempts = max_attempts
        self.delay = delay
        self.backoff = backoff

    def delay_for(self, attempt):
        return self.delay * self.backoff ** attempt
''',
            "job_runner/client.py": '''from .retry import TransientError


def run_with_retries(policy, operation, sleeper):
    error = None
    for attempt in range(policy.max_attempts - 1):
        try:
            return operation(attempt)
        except TransientError as caught:
            error = caught
            if attempt < policy.max_attempts - 2:
                sleeper(policy.delay_for(attempt))
    raise error
''',
            "job_runner/cli.py": '''import argparse

from .client import run_with_retries
from .retry import RetryPolicy, TransientError


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--fail-first", type=int, default=0)
    parser.add_argument("--delay", type=float, default=0.0)
    args = parser.parse_args()
    calls = []

    def operation(attempt):
        calls.append(attempt)
        if attempt < args.fail_first:
            raise TransientError("try again")
        return "ok"

    policy = RetryPolicy(max_attempts=args.attempts, delay=args.delay)
    print(run_with_retries(policy, operation, lambda seconds: None))
    print(f"attempts {len(calls)}")


if __name__ == "__main__":
    main()
''',
            "tests/test_retry.py": '''import unittest

from job_runner.client import run_with_retries
from job_runner.retry import RetryPolicy, TransientError


class RetryTest(unittest.TestCase):
    def test_success_first_try(self):
        calls = []

        def operation(attempt):
            calls.append(attempt)
            return "ok"

        sleeps = []
        self.assertEqual(run_with_retries(RetryPolicy(max_attempts=3), operation, sleeps.append), "ok")
        self.assertEqual(calls, [0])
        self.assertEqual(sleeps, [])

    def test_permanent_error_propagates(self):
        calls = []

        def operation(attempt):
            calls.append(attempt)
            raise ValueError("permanent")

        with self.assertRaises(ValueError):
            run_with_retries(RetryPolicy(max_attempts=3), operation, lambda seconds: None)
        self.assertEqual(calls, [0])

    def test_delay_for(self):
        policy = RetryPolicy(max_attempts=4, delay=0.25, backoff=2.0)
        self.assertEqual([policy.delay_for(attempt) for attempt in range(3)], [0.25, 0.5, 1.0])

    def test_bad_policy(self):
        with self.assertRaises(ValueError):
            RetryPolicy(max_attempts=0)


if __name__ == "__main__":
    unittest.main()
''',
        },
        protected=["tests/test_retry.py"],
        check='''import subprocess, sys
from job_runner.client import run_with_retries
from job_runner.retry import RetryPolicy, TransientError
calls = []
sleeps = []
def always(attempt):
    calls.append(attempt)
    raise TransientError(f"fail {attempt}")
try:
    run_with_retries(RetryPolicy(max_attempts=3, delay=0.5, backoff=2.0), always, sleeps.append)
except TransientError as error:
    assert str(error) == "fail 2", error
else:
    raise AssertionError("failure was swallowed")
assert calls == [0, 1, 2], calls
assert sleeps == [0.5, 1.0], sleeps
calls = []
sleeps = []
def third(attempt):
    calls.append(attempt)
    if attempt < 2:
        raise TransientError("again")
    return "done"
assert run_with_retries(RetryPolicy(max_attempts=3, delay=0.25), third, sleeps.append) == "done"
assert calls == [0, 1, 2], calls
assert sleeps == [0.25, 0.5], sleeps
calls = []
sleeps = []
def once(attempt):
    calls.append(attempt)
    return "only"
assert run_with_retries(RetryPolicy(max_attempts=1), once, sleeps.append) == "only"
assert calls == [0], calls
assert sleeps == [], sleeps
calls = []
def permanent(attempt):
    calls.append(attempt)
    raise ValueError("permanent")
try:
    run_with_retries(RetryPolicy(max_attempts=4), permanent, sleeps.append)
except ValueError:
    pass
else:
    raise AssertionError("permanent error retried")
assert calls == [0], calls
result = subprocess.run([sys.executable, "-m", "job_runner.cli", "--attempts", "3", "--fail-first", "2", "--delay", "0"], capture_output=True, text=True, check=True)
assert result.stdout.splitlines() == ["ok", "attempts 3"], result.stdout
''',
    ),
    dict(
        id="subscription_iteration",
        prompt=(
            "A listener that cancels its subscription inside a callback crashes the event loop with "
            "a dictionary changed size error. Listeners added during an emit should start with the "
            "next event, and removing a listener during an emit must not break the rest of that "
            "emit. Fix the dispatcher. Do not change the tests."
        ),
        files={
            "event_bus/__init__.py": "",
            "event_bus/dispatcher.py": '''class Dispatcher:
    def __init__(self):
        self._next_token = 1
        self._handlers = {}

    def subscribe(self, handler):
        token = self._next_token
        self._next_token += 1
        self._handlers[token] = handler
        return token

    def unsubscribe(self, token):
        if token not in self._handlers:
            raise KeyError(token)
        del self._handlers[token]

    def emit(self, event):
        for handler in self._handlers.values():
            handler(event)
''',
            "event_bus/notifier.py": '''class Notifier:
    def __init__(self, dispatcher):
        self.dispatcher = dispatcher
        self.token = None

    def set_handler(self, handler):
        if self.token is not None:
            self.dispatcher.unsubscribe(self.token)
        self.token = self.dispatcher.subscribe(handler)

    def close(self):
        if self.token is not None:
            self.dispatcher.unsubscribe(self.token)
            self.token = None
''',
            "event_bus/cli.py": '''import argparse

from .dispatcher import Dispatcher


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("event")
    args = parser.parse_args()
    dispatcher = Dispatcher()
    tokens = []

    def first(event):
        print(f"first {event}")
        dispatcher.unsubscribe(tokens[0])

    def second(event):
        print(f"second {event}")

    tokens.append(dispatcher.subscribe(first))
    dispatcher.subscribe(second)
    dispatcher.emit(args.event)
    dispatcher.emit(args.event)


if __name__ == "__main__":
    main()
''',
            "tests/test_dispatcher.py": '''import unittest

from event_bus.dispatcher import Dispatcher


class DispatcherTest(unittest.TestCase):
    def test_emit(self):
        dispatcher = Dispatcher()
        seen = []
        dispatcher.subscribe(seen.append)
        dispatcher.emit("a")
        self.assertEqual(seen, ["a"])

    def test_unsubscribe(self):
        dispatcher = Dispatcher()
        seen = []
        token = dispatcher.subscribe(seen.append)
        dispatcher.unsubscribe(token)
        dispatcher.emit("b")
        self.assertEqual(seen, [])

    def test_unknown_token(self):
        with self.assertRaises(KeyError):
            Dispatcher().unsubscribe(99)

    def test_order(self):
        dispatcher = Dispatcher()
        seen = []
        dispatcher.subscribe(lambda event: seen.append(f"a{event}"))
        dispatcher.subscribe(lambda event: seen.append(f"b{event}"))
        dispatcher.emit("x")
        self.assertEqual(seen, ["ax", "bx"])


if __name__ == "__main__":
    unittest.main()
''',
        },
        protected=["tests/test_dispatcher.py"],
        check='''import subprocess, sys
from event_bus.dispatcher import Dispatcher
from event_bus.notifier import Notifier
seen = []
dispatcher = Dispatcher()
def second(event):
    seen.append(("second", event))
def first(event):
    seen.append(("first", event))
    dispatcher.unsubscribe(token)
token = dispatcher.subscribe(first)
dispatcher.subscribe(second)
dispatcher.emit("a")
assert seen == [("first", "a"), ("second", "a")], seen
seen.clear()
dispatcher.emit("b")
assert seen == [("second", "b")], seen
seen = []
dispatcher = Dispatcher()
holder = {}
def late(event):
    seen.append(("late", event))
def opener(event):
    seen.append(("first", event))
    if "token" not in holder:
        holder["token"] = dispatcher.subscribe(late)
dispatcher.subscribe(opener)
dispatcher.emit("x")
assert seen == [("first", "x")], seen
seen.clear()
dispatcher.emit("y")
assert seen == [("first", "y"), ("late", "y")], seen
dispatcher = Dispatcher()
notifier = Notifier(dispatcher)
old = []
new = []
notifier.set_handler(old.append)
notifier.set_handler(new.append)
dispatcher.emit("z")
assert old == [], old
assert new == ["z"], new
notifier.close()
dispatcher.emit("w")
assert new == ["z"], new
result = subprocess.run([sys.executable, "-m", "event_bus.cli", "ping"], capture_output=True, text=True, check=True)
assert result.stdout.splitlines() == ["first ping", "second ping", "second ping"], result.stdout
''',
    ),
    dict(
        id="wrap_long_words",
        prompt=(
            "Some report lines are wider than --width because a URL or identifier is longer than "
            "the limit. Split any word longer than the width into its own consecutive chunks of at "
            "most width characters, with no hyphen, starting a fresh line when it does not fit, "
            "and keep normal words joined by single spaces. Fix the wrapper. Do not change the "
            "tests."
        ),
        files={
            "layout/__init__.py": "",
            "layout/wrap.py": '''def wrap(text, width):
    if width < 1:
        raise ValueError("width must be positive")
    words = text.split()
    lines = []
    current = ""
    for word in words:
        if not current:
            current = word
        elif len(current) + 1 + len(word) <= width:
            current = f"{current} {word}"
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines
''',
            "layout/report.py": '''from .wrap import wrap


def format_report(rows, width):
    lines = []
    for row in rows:
        lines.extend(wrap(row, width))
    return "\\n".join(lines) + ("\\n" if lines else "")
''',
            "layout/cli.py": '''import argparse

from .report import format_report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--width", type=int, default=20)
    args = parser.parse_args()
    with open(args.path) as handle:
        rows = handle.read().splitlines()
    print(format_report(rows, args.width), end="")


if __name__ == "__main__":
    main()
''',
            "notes.txt": '''short line
https://example.test/a/very/long/path
another line
''',
            "tests/test_wrap.py": '''import unittest

from layout.wrap import wrap


class WrapTest(unittest.TestCase):
    def test_short_text(self):
        self.assertEqual(wrap("one two three", 20), ["one two three"])

    def test_splits_between_words(self):
        self.assertEqual(wrap("alpha beta gamma", 10), ["alpha beta", "gamma"])

    def test_collapses_whitespace(self):
        self.assertEqual(wrap("a   b", 4), ["a b"])

    def test_empty(self):
        self.assertEqual(wrap("   ", 5), [])

    def test_bad_width(self):
        with self.assertRaises(ValueError):
            wrap("text", 0)


if __name__ == "__main__":
    unittest.main()
''',
        },
        protected=["tests/test_wrap.py"],
        check='''import subprocess, sys
from layout.report import format_report
from layout.wrap import wrap
assert wrap("abcdefghij", 4) == ["abcd", "efgh", "ij"]
assert wrap("abcdefgh", 4) == ["abcd", "efgh"]
assert wrap("abcd", 4) == ["abcd"]
assert wrap("abcde", 4) == ["abcd", "e"]
assert wrap("ab abcdefghij cd", 4) == ["ab", "abcd", "efgh", "ij", "cd"]
assert wrap("", 4) == []
assert wrap("a   b", 4) == ["a b"]
text = format_report(["alpha beta https://example.test/really/long/path", "short line"], 12)
lines = text.splitlines()
assert lines, text
assert all(len(line) <= 12 for line in lines), lines
assert lines[0] == "alpha beta", lines
result = subprocess.run([sys.executable, "-m", "layout.cli", "notes.txt", "--width", "12"], capture_output=True, text=True, check=True)
lines = result.stdout.splitlines()
assert lines[0] == "short line", lines
assert all(len(line) <= 12 for line in lines), lines
assert "another line" in lines, lines
''',
    ),
]
