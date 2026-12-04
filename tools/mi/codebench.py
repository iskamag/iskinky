#!/usr/bin/env python3
"""The archive's 12-problem coding battery (`ref/mechinterp-weightspace/datasets.py:CODE_BENCH`),
verbatim, so an engine score here is the same `x/12` the ledger quotes. Executed Python,
Pass@1, no judge."""
from __future__ import annotations

import re


def extract_python_code(text: str) -> str:
    """The archive's extractor (`datasets.extract_python_code`): the longest fenced block, else the
    first `def`/`class` to the end, else the whole reply."""
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S)
    if m:
        return max(m, key=len)
    m2 = re.search(r"((?:def |class ).*)", text, flags=re.S)
    if m2:
        return m2.group(1)
    return text


def grade_solution(ans_text: str, symbol_name: str, test_code: str) -> tuple[bool, str]:
    """`datasets.grade_code_solution`: exec the reply, then the asserts; never an LLM judge."""
    code = extract_python_code(ans_text)
    ns: dict = {}
    try:
        exec(compile(code, "<gen>", "exec"), ns, ns)   # noqa: S102 -- the battery's point
    except Exception as e:  # noqa: BLE001
        return False, f"compile/exec error: {type(e).__name__}: {e}"
    if symbol_name not in ns:
        return False, f"missing symbol {symbol_name}"
    try:
        exec(compile(test_code, "<test>", "exec"), ns, ns)   # noqa: S102
    except AssertionError as e:
        return False, f"AssertionError: {e}"
    except Exception as e:  # noqa: BLE001
        return False, f"runtime error: {type(e).__name__}: {e}"
    return True, "PASS"

# (name, prompt, symbol, test code)
CODE_BENCH = [
    ('code_rle',
     'Write a Python function `rle_encode(s: str) -> str` that performs run-length encoding on a string, representing consecutive repeated characters as `<char><count>` (even if count is 1). For empty string return `""`. Return ONLY the Python function in a ```python``` block.',
     'rle_encode',
     '\nassert rle_encode("") == ""\nassert rle_encode("a") == "a1"\nassert rle_encode("aaabbc") == "a3b2c1"\nassert rle_encode("abcd") == "a1b1c1d1"\nassert rle_encode("zzzzzz") == "z6"\n'),
    ('code_merge_intervals',
     'Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all overlapping or touching intervals (e.g. [1,3] and [3,5] merge to [1,5]) and returns them sorted by start. Return ONLY the Python function in a ```python``` block.',
     'merge_intervals',
     '\nassert merge_intervals([]) == []\nassert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]]) == [[1,5]]\nassert merge_intervals([[5,7],[1,2],[2,6]]) == [[1,7]]\nassert merge_intervals([[1,10],[2,3],[4,5]]) == [[1,10]]\n'),
    ('code_valid_parens',
     'Write a Python function `is_balanced(s: str) -> bool` that checks whether brackets `()`, `[]`, `{}` in `s` are properly balanced (ignore any non-bracket characters). Return ONLY the Python function in a ```python``` block.',
     'is_balanced',
     '\nassert is_balanced("") is True\nassert is_balanced("a(b[c]{d})e") is True\nassert is_balanced("([)]") is False\nassert is_balanced("(((") is False\nassert is_balanced("]") is False\nassert is_balanced("{[()()]}") is True\n'),
    ('code_toposort',
     'Write a Python function `can_finish(num_courses: int, prerequisites: list[list[int]]) -> bool` where each `[a, b]` means you must take `b` before `a`. Return True iff all courses can be finished (no cycle). Return ONLY the Python function in a ```python``` block.',
     'can_finish',
     '\nassert can_finish(2, [[1,0]]) is True\nassert can_finish(2, [[1,0],[0,1]]) is False\nassert can_finish(4, [[1,0],[2,1],[3,2]]) is True\nassert can_finish(4, [[1,0],[2,1],[3,2],[1,3]]) is False\nassert can_finish(3, []) is True\n'),
    ('code_lru_cache',
     'Write a Python class `LRUCache` with `__init__(self, capacity: int)`, `get(self, key: int) -> int` (returns -1 if absent), and `put(self, key: int, value: int) -> None` (evicts least recently used key when exceeding capacity). Return ONLY the Python class in a ```python``` block.',
     'LRUCache',
     '\nc = LRUCache(2)\nc.put(1, 10)\nc.put(2, 20)\nassert c.get(1) == 10\nc.put(3, 30)\nassert c.get(2) == -1\nc.put(4, 40)\nassert c.get(1) == -1\nassert c.get(3) == 30\nassert c.get(4) == 40\nc.put(3, 33)\nassert c.get(3) == 33\n'),
    ('code_lis',
     'Write a Python function `lis_length(nums: list[int]) -> int` returning the length of the strictly increasing longest subsequence in `nums`. Return ONLY the Python function in a ```python``` block.',
     'lis_length',
     '\nassert lis_length([]) == 0\nassert lis_length([7]) == 1\nassert lis_length([10,9,2,5,3,7,101,18]) == 4\nassert lis_length([0,1,0,3,2,3]) == 4\nassert lis_length([7,7,7,7]) == 1\n'),
    ('code_eval_rpn',
     'Write a Python function `eval_rpn(tokens: list[str]) -> int` that evaluates Reverse Polish Notation with `+`, `-`, `*`, `/` (integer division truncating toward zero, like C/Python `int(a / b)`). Return ONLY the Python function in a ```python``` block.',
     'eval_rpn',
     '\nassert eval_rpn(["2","1","+","3","*"]) == 9\nassert eval_rpn(["4","13","5","/","+"]) == 6\nassert eval_rpn(["10","6","9","3","+","-11","*","/","*","17","+","5","+"]) == 22\nassert eval_rpn(["-7","2","/"]) == -3\n'),
    ('code_spiral',
     'Write a Python function `spiral_order(matrix: list[list[int]]) -> list[int]` returning all elements of a 2D matrix in clockwise spiral order. Return ONLY the Python function in a ```python``` block.',
     'spiral_order',
     '\nassert spiral_order([]) == []\nassert spiral_order([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]\nassert spiral_order([[1,2,3,4],[5,6,7,8],[9,10,11,12]]) == [1,2,3,4,8,12,11,10,9,5,6,7]\nassert spiral_order([[42]]) == [42]\n'),
    ('code_edit_dist',
     'Write a Python function `edit_distance(a: str, b: str) -> int` computing the Levenshtein distance (insert, delete, replace) between strings `a` and `b`. Return ONLY the Python function in a ```python``` block.',
     'edit_distance',
     '\nassert edit_distance("", "") == 0\nassert edit_distance("abc", "") == 3\nassert edit_distance("horse", "ros") == 3\nassert edit_distance("intention", "execution") == 5\nassert edit_distance("kitten", "sitting") == 3\n'),
    ('code_json_flatten',
     "Write a Python function `flatten_dict(d: dict, sep: str = '.') -> dict` that recursively flattens nested dicts so `{'a': {'b': 1, 'c': {'d': 2}}, 'e': 3}` becomes `{'a.b': 1, 'a.c.d': 2, 'e': 3}`. Non-dict values stay unchanged; empty nested dict `{}` maps to `{}` at its key. Return ONLY the Python function in a ```python``` block.",
     'flatten_dict',
     "\nassert flatten_dict({}) == {}\nassert flatten_dict({'a': {'b': 1, 'c': {'d': 2}}, 'e': 3}) == {'a.b': 1, 'a.c.d': 2, 'e': 3}\nassert flatten_dict({'x': [1, 2], 'y': {'z': 9}}, sep='/') == {'x': [1, 2], 'y/z': 9}\nassert flatten_dict({'a': {}}) == {'a': {}}\n"),
    ('code_coin_change',
     'Write a Python function `min_coins(coins: list[int], amount: int) -> int` returning the fewest coins needed to make `amount` (unlimited supply of each coin), or -1 if impossible. Return ONLY the Python function in a ```python``` block.',
     'min_coins',
     '\nassert min_coins([1, 2, 5], 11) == 3\nassert min_coins([2], 3) == -1\nassert min_coins([1], 0) == 0\nassert min_coins([1, 3, 4], 6) == 2\nassert min_coins([2, 5, 10, 1], 27) == 4\n'),
    ('code_trie_prefix',
     'Write a Python function `longest_common_prefix(strs: list[str]) -> str` that returns the longest common prefix string among a list of strings (return `""` if list is empty or no common prefix). Return ONLY the Python function in a ```python``` block.',
     'longest_common_prefix',
     '\nassert longest_common_prefix([]) == ""\nassert longest_common_prefix(["flower","flow","flight"]) == "fl"\nassert longest_common_prefix(["dog","racecar","car"]) == ""\nassert longest_common_prefix(["alone"]) == "alone"\nassert longest_common_prefix(["prefix", "pre", "prefixing"]) == "pre"\n'),
]
