"""Decide whether two query results are the same answer (pure functions, no database).

Rules (documented in .knowledge/decisions.md):
- rows compared as a multiset (duplicates count); order matters only if the gold SQL has a
  TOP-LEVEL ORDER BY (one inside a subquery or OVER(...) doesn't order the final result)
- floats rounded to 4 decimals; integral floats equal ints (6.0 == 6); -0.0 == 0
- NULL equals only NULL; strings compared exactly (case-sensitive); '2014' != 2014
- columns may be in a different order (same information); a different number of columns never matches
"""

from __future__ import annotations

import math
import re
from collections import Counter
from itertools import islice

FLOAT_DECIMALS = 4
MAX_PERMUTATION_COLUMNS = 8      # skip column-reorder search above this width
MAX_PERMUTATIONS_TRIED = 5_000   # bound worst-case time

_ORDER_BY = re.compile(r"\bORDER\s+BY\b", re.IGNORECASE)
_QUOTES = {"'", '"', "`"}


def normalize_value(value: object) -> object:
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return value
        value = round(value, FLOAT_DECIMALS)
        if value == 0:
            return 0            # also turns -0.0 into 0
        if value.is_integer():
            return int(value)
    return value


def normalize_rows(rows: list[tuple]) -> list[tuple]:
    return [tuple(normalize_value(v) for v in row) for row in rows]


def has_top_level_order_by(sql: str) -> bool:
    """True if ORDER BY appears outside all quotes and parentheses."""
    skeleton = []
    quote: str | None = None
    depth = 0
    for ch in sql:
        if quote:
            skeleton.append(" ")
            if ch == quote:
                quote = None
        elif ch in _QUOTES:
            quote = ch
            skeleton.append(" ")
        elif ch == "(":
            depth += 1
            skeleton.append(" ")
        elif ch == ")":
            depth = max(depth - 1, 0)
            skeleton.append(" ")
        else:
            skeleton.append(ch if depth == 0 else " ")
    return bool(_ORDER_BY.search("".join(skeleton)))


def _same(gold: list[tuple], pred: list[tuple], ordered: bool) -> bool:
    return gold == pred if ordered else Counter(gold) == Counter(pred)


def _column_permutations(gold: list[tuple], pred: list[tuple]):
    """Yield column orders `perm` (pred column for each gold column) whose value multisets match."""
    n = len(gold[0])
    gold_cols = [Counter(row[i] for row in gold) for i in range(n)]
    pred_cols = [Counter(row[j] for row in pred) for j in range(n)]
    candidates = [[j for j in range(n) if pred_cols[j] == gold_cols[i]] for i in range(n)]
    if any(not c for c in candidates):
        return

    def search(i: int, used: set[int], perm: list[int]):
        if i == n:
            yield list(perm)
            return
        for j in candidates[i]:
            if j not in used:
                perm.append(j)
                used.add(j)
                yield from search(i + 1, used, perm)
                used.discard(j)
                perm.pop()

    yield from search(0, set(), [])


def results_match(gold_rows: list[tuple], pred_rows: list[tuple], ordered: bool) -> bool:
    gold = normalize_rows(gold_rows)
    pred = normalize_rows(pred_rows)

    if len(gold) != len(pred):
        return False
    if not gold:
        return True  # both empty (empty-gold questions are excluded from GRPO; see Task 2.3)
    width = len(gold[0])
    if any(len(r) != width for r in gold) or any(len(r) != width for r in pred):
        return False

    if _same(gold, pred, ordered):
        return True
    if width < 2 or width > MAX_PERMUTATION_COLUMNS:
        return False

    for perm in islice(_column_permutations(gold, pred), MAX_PERMUTATIONS_TRIED):
        reordered = [tuple(row[j] for j in perm) for row in pred]
        if _same(gold, reordered, ordered):
            return True
    return False
