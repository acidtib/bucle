TASKS = [
    dict(
        id="run_length",
        prompt='''def run_length(s: str) -> list[tuple[str, int]]:
    """Return the run-length encoding of s as (character, count) pairs, in order.
    run_length("aaabccdd") == [("a", 3), ("b", 1), ("c", 2), ("d", 2)]
    run_length("") == []
    """''',
        tests='''assert run_length("aaabccdd") == [("a", 3), ("b", 1), ("c", 2), ("d", 2)]
assert run_length("") == []
assert run_length("x") == [("x", 1)]
assert run_length("abab") == [("a", 1), ("b", 1), ("a", 1), ("b", 1)]
assert run_length("zzzz") == [("z", 4)]''',
    ),
    dict(
        id="merge_intervals",
        prompt='''def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge closed intervals that share at least one point and return them sorted by start.
    merge_intervals([(5, 7), (1, 3), (2, 4), (8, 8)]) == [(1, 4), (5, 7), (8, 8)]
    (1, 2) and (2, 4) merge; (1, 2) and (3, 4) do not.
    """''',
        tests='''assert merge_intervals([(5, 7), (1, 3), (2, 4), (8, 8)]) == [(1, 4), (5, 7), (8, 8)]
assert merge_intervals([]) == []
assert merge_intervals([(1, 2), (2, 4)]) == [(1, 4)]
assert merge_intervals([(1, 2), (3, 4)]) == [(1, 2), (3, 4)]
assert merge_intervals([(1, 10), (2, 3), (4, 5)]) == [(1, 10)]
assert merge_intervals([(3, 3)]) == [(3, 3)]''',
    ),
    dict(
        id="roman_to_int",
        prompt='''def roman_to_int(s: str) -> int:
    """Convert a valid Roman numeral (I, V, X, L, C, D, M with subtractive pairs) to an integer.
    roman_to_int("MCMXCIV") == 1994
    """''',
        tests='''assert roman_to_int("MCMXCIV") == 1994
assert roman_to_int("III") == 3
assert roman_to_int("IV") == 4
assert roman_to_int("LVIII") == 58
assert roman_to_int("MMMCMXCIX") == 3999
assert roman_to_int("XL") == 40''',
    ),
    dict(
        id="int_to_roman",
        prompt='''def int_to_roman(n: int) -> str:
    """Convert 1 <= n <= 3999 to a Roman numeral using subtractive notation.
    int_to_roman(1994) == "MCMXCIV"
    """''',
        tests='''assert int_to_roman(1994) == "MCMXCIV"
assert int_to_roman(4) == "IV"
assert int_to_roman(9) == "IX"
assert int_to_roman(3999) == "MMMCMXCIX"
assert int_to_roman(444) == "CDXLIV"
assert int_to_roman(1) == "I"''',
    ),
    dict(
        id="balanced",
        prompt='''def balanced(s: str) -> bool:
    """Return True if every bracket in s, of the kinds (), [] and {}, is closed in the right order.
    Other characters are ignored.
    balanced("a(b[c]{d})") is True
    balanced("(]") is False
    """''',
        tests='''assert balanced("a(b[c]{d})") is True
assert balanced("(]") is False
assert balanced("") is True
assert balanced("((") is False
assert balanced("))((") is False
assert balanced("{[()()]}") is True
assert balanced("x]") is False''',
    ),
    dict(
        id="word_freq",
        prompt='''def top_words(text: str, k: int) -> list[str]:
    """Return the k most frequent words in text, lowercased.
    Words are maximal runs of ASCII letters. Ties break alphabetically.
    top_words("The cat and the hat. A cat!", 2) == ["cat", "the"]
    """''',
        tests='''assert top_words("The cat and the hat. A cat!", 2) == ["cat", "the"]
assert top_words("", 3) == []
assert top_words("b a c b a", 2) == ["a", "b"]
assert top_words("one", 5) == ["one"]
assert top_words("It's it's IT", 1) == ["it"]''',
    ),
    dict(
        id="flatten",
        prompt='''def flatten(value) -> list:
    """Flatten arbitrarily nested lists and tuples into a flat list, keeping order.
    Strings are atoms, not sequences.
    flatten([1, [2, (3, [4])], "ab"]) == [1, 2, 3, 4, "ab"]
    """''',
        tests='''assert flatten([1, [2, (3, [4])], "ab"]) == [1, 2, 3, 4, "ab"]
assert flatten([]) == []
assert flatten([[[]]]) == []
assert flatten(5) == [5]
assert flatten(("x", ["y", ("z",)])) == ["x", "y", "z"]''',
    ),
    dict(
        id="spiral",
        prompt='''def spiral(matrix: list[list[int]]) -> list[int]:
    """Return the elements of a rectangular matrix in clockwise spiral order, starting top left.
    spiral([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == [1, 2, 3, 6, 9, 8, 7, 4, 5]
    """''',
        tests='''assert spiral([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == [1, 2, 3, 6, 9, 8, 7, 4, 5]
assert spiral([]) == []
assert spiral([[1]]) == [1]
assert spiral([[1, 2, 3, 4]]) == [1, 2, 3, 4]
assert spiral([[1], [2], [3]]) == [1, 2, 3]
assert spiral([[1, 2], [3, 4], [5, 6]]) == [1, 2, 4, 6, 5, 3]''',
    ),
    dict(
        id="lis",
        prompt='''def longest_increasing(nums: list[int]) -> int:
    """Return the length of the longest strictly increasing subsequence of nums.
    longest_increasing([10, 9, 2, 5, 3, 7, 101, 18]) == 4
    """''',
        tests='''assert longest_increasing([10, 9, 2, 5, 3, 7, 101, 18]) == 4
assert longest_increasing([]) == 0
assert longest_increasing([7, 7, 7]) == 1
assert longest_increasing([1, 2, 3, 4]) == 4
assert longest_increasing([4, 3, 2, 1]) == 1
assert longest_increasing(list(range(2000))) == 2000''',
    ),
    dict(
        id="edit_distance",
        prompt='''def edit_distance(a: str, b: str) -> int:
    """Return the Levenshtein distance between a and b (insert, delete, substitute each cost 1).
    edit_distance("kitten", "sitting") == 3
    """''',
        tests='''assert edit_distance("kitten", "sitting") == 3
assert edit_distance("", "") == 0
assert edit_distance("abc", "") == 3
assert edit_distance("", "ab") == 2
assert edit_distance("flaw", "lawn") == 2
assert edit_distance("same", "same") == 0''',
    ),
    dict(
        id="parse_duration",
        prompt='''def parse_duration(s: str) -> int:
    """Parse a duration like "1h30m", "45s", "2d4h" or "1h0m5s" into seconds.
    Units are d, h, m and s, each at most once, in that order. Raise ValueError for anything else,
    including an empty string.
    parse_duration("1h30m") == 5400
    """''',
        tests='''assert parse_duration("1h30m") == 5400
assert parse_duration("45s") == 45
assert parse_duration("2d4h") == 2 * 86400 + 4 * 3600
assert parse_duration("1h0m5s") == 3605
for bad in ["", "5", "1x", "30m1h", "1h1h", "h", "1.5h"]:
    try:
        parse_duration(bad)
    except ValueError:
        pass
    else:
        raise AssertionError(bad)''',
    ),
    dict(
        id="eval_rpn",
        prompt='''def eval_rpn(tokens: list[str]) -> int:
    """Evaluate a reverse Polish expression of integers and + - * /.
    Division truncates toward zero. eval_rpn(["2", "1", "+", "3", "*"]) == 9
    """''',
        tests='''assert eval_rpn(["2", "1", "+", "3", "*"]) == 9
assert eval_rpn(["4", "13", "5", "/", "+"]) == 6
assert eval_rpn(["7", "-2", "/"]) == -3
assert eval_rpn(["-7", "2", "/"]) == -3
assert eval_rpn(["5"]) == 5
assert eval_rpn(["3", "4", "-"]) == -1''',
    ),
    dict(
        id="calc",
        prompt='''def calc(expr: str) -> int:
    """Evaluate an integer expression with + - * /, parentheses, unary minus and spaces.
    Multiplication and division bind tighter than + and -, all left associative; / is floor
    division.
    Do not use eval or exec. calc("2 + 3 * (4 - 1)") == 11
    """''',
        before='''import builtins
builtins.eval = None
builtins.exec = None
''',
        tests='''assert calc("2 + 3 * (4 - 1)") == 11
assert calc("10 - 4 - 3") == 3
assert calc("-(2 + 3) * 2") == -10
assert calc("7 / 2") == 3
assert calc("((1))") == 1
assert calc("2*-3") == -6
assert calc("100 / 10 / 5") == 2''',
    ),
    dict(
        id="lru",
        prompt='''class LRUCache:
    """A least-recently-used cache with a fixed capacity >= 1.
    get(key) returns the value or -1 and marks the key as used.
    put(key, value) inserts or updates and marks it used; when over capacity, evict the least
    recently used key.
    """
    def __init__(self, capacity: int): ...
    def get(self, key: int) -> int: ...
    def put(self, key: int, value: int) -> None: ...''',
        tests='''c = LRUCache(2)
c.put(1, 1)
c.put(2, 2)
assert c.get(1) == 1
c.put(3, 3)
assert c.get(2) == -1
c.put(4, 4)
assert c.get(1) == -1
assert c.get(3) == 3
assert c.get(4) == 4
d = LRUCache(1)
d.put(1, 1)
d.put(1, 5)
assert d.get(1) == 5
d.put(2, 2)
assert d.get(1) == -1''',
    ),
    dict(
        id="topo_sort",
        prompt='''def topo_order(deps: dict[str, list[str]]) -> list[str]:
    """deps maps each task to the tasks it depends on. Return an order where every task comes after
    its dependencies. A dependency missing from the keys is still a task. Among tasks that are ready
    at the same time, pick the alphabetically smallest first. Raise ValueError on a cycle.
    topo_order({"b": ["a"], "c": ["a"], "a": []}) == ["a", "b", "c"]
    """''',
        tests='''assert topo_order({"b": ["a"], "c": ["a"], "a": []}) == ["a", "b", "c"]
assert topo_order({}) == []
assert topo_order({"x": ["y"]}) == ["y", "x"]
assert topo_order({"d": ["b", "c"], "b": ["a"], "c": ["a"]}) == ["a", "b", "c", "d"]
assert topo_order({"b": [], "a": [], "c": ["b"]}) == ["a", "b", "c"]
try:
    topo_order({"a": ["b"], "b": ["a"]})
except ValueError:
    pass
else:
    raise AssertionError("cycle")''',
    ),
    dict(
        id="shortest_path",
        prompt='''def shortest_path(grid: list[str]) -> int:
    """grid rows hold "." (open), "#" (wall), one "S" and one "E". Moves go up, down, left or right.
    Return the fewest moves from S to E, or -1 if E cannot be reached.
    shortest_path(["S.#", "..#", "#.E"]) == 4
    """''',
        tests='''assert shortest_path(["S.#", "..#", "#.E"]) == 4
assert shortest_path(["SE"]) == 1
assert shortest_path(["S#E"]) == -1
assert shortest_path(["S....", "####.", "E...."]) == 10
assert shortest_path(["S", ".", "E"]) == 2''',
    ),
    dict(
        id="dijkstra",
        prompt='''def cheapest(n: int, edges: list[tuple[int, int, int]], src: int) -> list[int]:
    """Nodes are 0..n-1; edges are directed (u, v, weight >= 0). Return the cheapest cost from src to
    every node, with -1 for unreachable nodes.
    cheapest(3, [(0, 1, 4), (0, 2, 1), (2, 1, 2)], 0) == [0, 3, 1]
    """''',
        tests='''assert cheapest(3, [(0, 1, 4), (0, 2, 1), (2, 1, 2)], 0) == [0, 3, 1]
assert cheapest(1, [], 0) == [0]
assert cheapest(3, [(1, 2, 1)], 0) == [0, -1, -1]
assert cheapest(4, [(0, 1, 1), (1, 2, 1), (0, 2, 5), (2, 3, 0), (3, 0, 1)], 1) == [2, 0, 1, 1]''',
    ),
    dict(
        id="median_stream",
        prompt='''class RunningMedian:
    """add(x) takes an integer; median() returns the median of everything added so far as a float
    (the mean of the two middle values when the count is even). Each call should be O(log n).
    """
    def __init__(self): ...
    def add(self, x: int) -> None: ...
    def median(self) -> float: ...''',
        tests='''m = RunningMedian()
m.add(5)
assert m.median() == 5.0
m.add(1)
assert m.median() == 3.0
m.add(9)
assert m.median() == 5.0
m.add(2)
assert m.median() == 3.5
import random
r = random.Random(1)
m = RunningMedian()
xs = []
for _ in range(20000):
    x = r.randint(-1000, 1000)
    xs.append(x)
    m.add(x)
xs.sort()
assert m.median() == (xs[9999] + xs[10000]) / 2''',
    ),
    dict(
        id="anagram_groups",
        prompt='''def anagram_groups(words: list[str]) -> list[list[str]]:
    """Group words that are anagrams of each other. Each group keeps the input order; groups are
    ordered by the position of their first word.
    anagram_groups(["eat", "tea", "tan", "ate", "nat", "bat"]) == [["eat", "tea", "ate"], ["tan", "nat"], ["bat"]]
    """''',
        tests='''assert anagram_groups(["eat", "tea", "tan", "ate", "nat", "bat"]) == [["eat", "tea", "ate"], ["tan", "nat"], ["bat"]]
assert anagram_groups([]) == []
assert anagram_groups(["a"]) == [["a"]]
assert anagram_groups(["ab", "ba", "ab"]) == [["ab", "ba", "ab"]]
assert anagram_groups(["abc", "abd"]) == [["abc"], ["abd"]]''',
    ),
    dict(
        id="wrap_text",
        prompt='''def wrap(text: str, width: int) -> list[str]:
    """Greedily wrap the words of text (split on whitespace) into lines of at most width characters,
    words separated by one space. A word longer than width gets a line of its own.
    wrap("the quick brown fox", 10) == ["the quick", "brown fox"]
    """''',
        tests='''assert wrap("the quick brown fox", 10) == ["the quick", "brown fox"]
assert wrap("", 5) == []
assert wrap("   ", 5) == []
assert wrap("a b c", 1) == ["a", "b", "c"]
assert wrap("hello", 3) == ["hello"]
assert wrap("aa bb cc dd", 5) == ["aa bb", "cc dd"]
assert wrap("x  y\\nz", 80) == ["x y z"]''',
    ),
    dict(
        id="semver",
        prompt='''def compare_versions(a: str, b: str) -> int:
    """Compare dotted version strings of non-negative integers, like "1.10.2" and "1.9".
    Missing parts count as 0. Return -1, 0 or 1.
    compare_versions("1.10", "1.9") == 1
    """''',
        tests='''assert compare_versions("1.10", "1.9") == 1
assert compare_versions("1.0", "1") == 0
assert compare_versions("1.0.1", "1") == 1
assert compare_versions("0.9", "1.0") == -1
assert compare_versions("2.0.0.0", "2") == 0
assert compare_versions("1.01", "1.1") == 0''',
    ),
    dict(
        id="matrix_mult",
        prompt='''def matmul(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
    """Multiply matrices a (n x k) and b (k x m). Raise ValueError if the shapes do not fit.
    matmul([[1, 2], [3, 4]], [[5], [6]]) == [[17], [39]]
    """''',
        tests='''assert matmul([[1, 2], [3, 4]], [[5], [6]]) == [[17], [39]]
assert matmul([[2]], [[3]]) == [[6]]
assert matmul([[1, 0], [0, 1]], [[4, 5], [6, 7]]) == [[4, 5], [6, 7]]
try:
    matmul([[1, 2]], [[1, 2]])
except ValueError:
    pass
else:
    raise AssertionError("shape")''',
    ),
    dict(
        id="primes",
        prompt='''def primes_below(n: int) -> list[int]:
    """Return all primes p < n in increasing order. Must handle n up to 2,000,000 in under a second.
    primes_below(20) == [2, 3, 5, 7, 11, 13, 17, 19]
    """''',
        tests='''assert primes_below(20) == [2, 3, 5, 7, 11, 13, 17, 19]
assert primes_below(2) == []
assert primes_below(0) == []
assert primes_below(3) == [2]
import time
t = time.time()
p = primes_below(2_000_000)
assert len(p) == 148933 and p[-1] == 1999993
assert time.time() - t < 3''',
    ),
    dict(
        id="base_convert",
        prompt='''def to_base(n: int, base: int) -> str:
    """Write the integer n in the given base (2..36) using digits 0-9 then lowercase a-z.
    Negative numbers get a leading "-". to_base(255, 16) == "ff"
    """''',
        tests='''assert to_base(255, 16) == "ff"
assert to_base(0, 2) == "0"
assert to_base(-10, 2) == "-1010"
assert to_base(35, 36) == "z"
assert to_base(36, 36) == "10"
assert to_base(123456789, 10) == "123456789"''',
    ),
    dict(
        id="csv_line",
        prompt='''def parse_csv_line(line: str) -> list[str]:
    """Split one CSV line on commas. A field may be wrapped in double quotes; inside quotes, commas
    are literal and "" stands for one quote. Do not use the csv module.
    parse_csv_line('a,"b,c",d') == ["a", "b,c", "d"]
    """''',
        before='''import sys
sys.modules["csv"] = None
''',
        tests='''assert parse_csv_line('a,"b,c",d') == ["a", "b,c", "d"]
assert parse_csv_line("") == [""]
assert parse_csv_line("a,,b") == ["a", "", "b"]
assert parse_csv_line('"he said ""hi"""') == ['he said "hi"']
assert parse_csv_line('x,""') == ["x", ""]
assert parse_csv_line("a,") == ["a", ""]''',
    ),
    dict(
        id="sliding_max",
        prompt='''def window_max(nums: list[int], k: int) -> list[int]:
    """Return the maximum of every contiguous window of size k (1 <= k <= len(nums)), in O(n).
    window_max([1, 3, -1, -3, 5, 3, 6, 7], 3) == [3, 3, 5, 5, 6, 7]
    """''',
        tests='''assert window_max([1, 3, -1, -3, 5, 3, 6, 7], 3) == [3, 3, 5, 5, 6, 7]
assert window_max([4], 1) == [4]
assert window_max([1, 2, 3], 3) == [3]
assert window_max([5, 4, 3, 2], 2) == [5, 4, 3]
import time
t = time.time()
xs = list(range(300000, 0, -1))
assert window_max(xs, 1000)[:2] == [300000, 299999]
assert time.time() - t < 3''',
    ),
    dict(
        id="two_sum_sorted",
        prompt='''def pair_count(nums: list[int], target: int) -> int:
    """Return how many index pairs i < j have nums[i] + nums[j] == target.
    pair_count([1, 5, 7, -1, 5], 6) == 3
    """''',
        tests='''assert pair_count([1, 5, 7, -1, 5], 6) == 3
assert pair_count([], 0) == 0
assert pair_count([3, 3, 3], 6) == 3
assert pair_count([1, 2], 4) == 0
assert pair_count([0, 0, 0, 0], 0) == 6''',
    ),
    dict(
        id="bank_account",
        prompt='''def apply_ledger(ops: list[str]) -> dict[str, int]:
    """Each op is "open NAME", "dep NAME AMOUNT", "wd NAME AMOUNT" or "xfer FROM TO AMOUNT".
    Accounts start at 0 when opened. An op on an account that is not open, or one that would make
    a balance negative, is skipped entirely. Return the final balances of all open accounts.
    apply_ledger(["open a", "dep a 10", "wd a 20", "open b", "xfer a b 4"]) == {"a": 6, "b": 4}
    """''',
        tests='''assert apply_ledger(["open a", "dep a 10", "wd a 20", "open b", "xfer a b 4"]) == {"a": 6, "b": 4}
assert apply_ledger([]) == {}
assert apply_ledger(["dep x 5", "open x"]) == {"x": 0}
assert apply_ledger(["open a", "dep a 5", "xfer a b 5"]) == {"a": 5}
assert apply_ledger(["open a", "open b", "xfer a b 1"]) == {"a": 0, "b": 0}''',
    ),
    dict(
        id="decode_string",
        prompt='''def expand(s: str) -> str:
    """Expand patterns like "3[ab]" into "ababab"; patterns nest. Counts are positive integers that
    may have several digits. expand("2[a3[b]]c") == "abbbabbbc"
    """''',
        tests='''assert expand("2[a3[b]]c") == "abbbabbbc"
assert expand("abc") == "abc"
assert expand("") == ""
assert expand("10[x]") == "x" * 10
assert expand("2[2[2[z]]]") == "z" * 8
assert expand("a2[]b") == "ab"''',
    ),
    dict(
        id="islands",
        prompt='''def count_islands(grid: list[str]) -> int:
    """Count groups of "1" cells connected up, down, left or right. Other cells are "0".
    count_islands(["110", "010", "001"]) == 2
    """''',
        tests='''assert count_islands(["110", "010", "001"]) == 2
assert count_islands([]) == 0
assert count_islands(["0"]) == 0
assert count_islands(["101", "010", "101"]) == 5
assert count_islands(["111", "101", "111"]) == 1
big = ["1" * 300] * 300
assert count_islands(big) == 1''',
    ),
    dict(
        id="knapsack",
        prompt='''def best_value(items: list[tuple[int, int]], capacity: int) -> int:
    """items are (weight, value) pairs, each usable at most once. Return the largest total value
    with total weight <= capacity. best_value([(1, 1), (3, 4), (4, 5), (5, 7)], 7) == 9
    """''',
        tests='''assert best_value([(1, 1), (3, 4), (4, 5), (5, 7)], 7) == 9
assert best_value([], 10) == 0
assert best_value([(5, 10)], 4) == 0
assert best_value([(2, 3), (2, 3), (2, 3)], 4) == 6
assert best_value([(w, w * 2 + 1) for w in range(1, 60)], 500) > 0''',
    ),
    dict(
        id="coin_change",
        prompt='''def fewest_coins(coins: list[int], amount: int) -> int:
    """Return the fewest coins (unlimited supply of each denomination) that sum to amount, or -1.
    fewest_coins([1, 2, 5], 11) == 3
    """''',
        tests='''assert fewest_coins([1, 2, 5], 11) == 3
assert fewest_coins([2], 3) == -1
assert fewest_coins([1], 0) == 0
assert fewest_coins([3, 7], 14) == 2
assert fewest_coins([186, 419, 83, 408], 6249) == 20''',
    ),
    dict(
        id="snake_case",
        prompt='''def to_snake(name: str) -> str:
    """Convert camelCase or PascalCase to snake_case. A run of capitals is one word, except that its
    last capital starts a new word when a lowercase letter follows.
    to_snake("parseHTTPResponse") == "parse_http_response"
    """''',
        tests='''assert to_snake("parseHTTPResponse") == "parse_http_response"
assert to_snake("simple") == "simple"
assert to_snake("PascalCase") == "pascal_case"
assert to_snake("getID") == "get_id"
assert to_snake("HTMLParser") == "html_parser"
assert to_snake("a") == "a"''',
    ),
    dict(
        id="ipv4",
        prompt='''def is_ipv4(s: str) -> bool:
    """Return True for a dotted IPv4 address: four decimal parts 0..255, no leading zeros (except
    "0" itself), no signs or spaces. is_ipv4("192.168.0.1") is True
    """''',
        tests='''assert is_ipv4("192.168.0.1") is True
assert is_ipv4("0.0.0.0") is True
assert is_ipv4("255.255.255.255") is True
for bad in ["256.0.0.1", "1.2.3", "1.2.3.4.5", "01.2.3.4", "1.2.3.-4", " 1.2.3.4", "1..3.4", "a.b.c.d", "1.2.3.4 ", "+1.2.3.4"]:
    assert is_ipv4(bad) is False, bad''',
    ),
    dict(
        id="date_add",
        prompt='''def add_days(date: str, days: int) -> str:
    """Add days (possibly negative) to an ISO date "YYYY-MM-DD" in the Gregorian calendar and return
    the result in the same format. Do not import datetime, time or calendar.
    add_days("2024-02-28", 1) == "2024-02-29"
    """''',
        before='''import sys
for mod in ["datetime", "time", "calendar", "_datetime"]:
    sys.modules[mod] = None
''',
        tests='''assert add_days("2024-02-28", 1) == "2024-02-29"
assert add_days("2023-02-28", 1) == "2023-03-01"
assert add_days("2000-12-31", 1) == "2001-01-01"
assert add_days("2001-01-01", -1) == "2000-12-31"
assert add_days("1900-02-28", 1) == "1900-03-01"
assert add_days("2020-01-01", 366) == "2021-01-01"
assert add_days("2020-03-01", -1) == "2020-02-29"''',
    ),
    dict(
        id="trie",
        prompt='''class Trie:
    """insert(word) adds a word. count_prefix(p) returns how many inserted words (counting
    duplicates) start with p. remove(word) deletes one copy if present and returns whether it did.
    """
    def __init__(self): ...
    def insert(self, word: str) -> None: ...
    def count_prefix(self, prefix: str) -> int: ...
    def remove(self, word: str) -> bool: ...''',
        tests='''t = Trie()
for w in ["apple", "app", "apply", "apple", "bat"]:
    t.insert(w)
assert t.count_prefix("app") == 4
assert t.count_prefix("apple") == 2
assert t.count_prefix("") == 5
assert t.count_prefix("c") == 0
assert t.remove("apple") is True
assert t.count_prefix("apple") == 1
assert t.remove("ap") is False
assert t.count_prefix("ap") == 3
assert t.remove("bat") is True and t.remove("bat") is False''',
    ),
    dict(
        id="bigint_add",
        prompt='''def add_strings(a: str, b: str) -> str:
    """Add two non-negative decimal integers given as strings, without converting either whole
    string to int. The result has no leading zeros. add_strings("999", "1") == "1000"
    """''',
        tests='''assert add_strings("999", "1") == "1000"
assert add_strings("0", "0") == "0"
assert add_strings("123", "877") == "1000"
assert add_strings("1" * 500, "9" * 500) == "1" + "1" * 499 + "0"
assert add_strings("5", "17") == "22"''',
    ),
    dict(
        id="rotate_image",
        prompt='''def rotate(matrix: list[list[int]]) -> None:
    """Rotate a square matrix 90 degrees clockwise in place.
    """''',
        tests='''m = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
assert rotate(m) is None
assert m == [[7, 4, 1], [8, 5, 2], [9, 6, 3]]
m = [[1]]
rotate(m)
assert m == [[1]]
m = [[1, 2], [3, 4]]
rotate(m)
assert m == [[3, 1], [4, 2]]''',
    ),
    dict(
        id="json_path",
        prompt='''def get_path(data, path: str, default=None):
    """Follow a dotted path through nested dicts and lists. Numeric parts index lists (negative
    indexes allowed). Return default if any step is missing.
    get_path({"a": [{"b": 2}]}, "a.0.b") == 2
    """''',
        tests='''d = {"a": [{"b": 2}, {"b": 3}], "c": {"d": None}}
assert get_path(d, "a.0.b") == 2
assert get_path(d, "a.-1.b") == 3
assert get_path(d, "a.5.b", "x") == "x"
assert get_path(d, "c.d", "x") is None
assert get_path(d, "c.e") is None
assert get_path(d, "a.b", 7) == 7
assert get_path({"1": "s"}, "1") == "s"''',
    ),
    dict(
        id="histogram_area",
        prompt='''def largest_rectangle(heights: list[int]) -> int:
    """Return the area of the largest rectangle under a histogram of bars of width 1, in O(n).
    largest_rectangle([2, 1, 5, 6, 2, 3]) == 10
    """''',
        tests='''assert largest_rectangle([2, 1, 5, 6, 2, 3]) == 10
assert largest_rectangle([]) == 0
assert largest_rectangle([4]) == 4
assert largest_rectangle([2, 4]) == 4
assert largest_rectangle([3, 3, 3]) == 9
assert largest_rectangle(list(range(1, 200001))) == 10000100000''',
    ),
    dict(
        id="schedule_rooms",
        prompt='''def rooms_needed(meetings: list[tuple[int, int]]) -> int:
    """Each meeting is [start, end). Return the fewest rooms that hold all meetings without overlap.
    A meeting ending at t frees its room for one starting at t.
    rooms_needed([(0, 30), (5, 10), (15, 20)]) == 2
    """''',
        tests='''assert rooms_needed([(0, 30), (5, 10), (15, 20)]) == 2
assert rooms_needed([]) == 0
assert rooms_needed([(1, 2), (2, 3)]) == 1
assert rooms_needed([(1, 5), (1, 5), (1, 5)]) == 3
assert rooms_needed([(1, 10), (2, 3), (4, 5), (6, 7)]) == 2''',
    ),
]
