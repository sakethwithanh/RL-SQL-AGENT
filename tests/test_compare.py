"""Tests for compare.py: do two query results mean the same answer?

Rules:
- multiset of rows (duplicates count); order matters only if gold has a TOP-LEVEL ORDER BY
- floats rounded (4 dp); 6 == 6.0; NULL only equals NULL; strings exact (case-sensitive)
- columns may appear in a different order (same information); extra/missing columns don't match
"""

import pytest

from sqlagent.compare import has_top_level_order_by, normalize_value, results_match

# ---------- basic matching ----------

def test_identical_rows_match():
    assert results_match([(1, "a"), (2, "b")], [(1, "a"), (2, "b")], ordered=False)


def test_row_order_ignored_when_unordered():
    assert results_match([(1,), (2,), (3,)], [(3,), (1,), (2,)], ordered=False)


def test_row_order_matters_when_ordered():
    assert results_match([(1,), (2,)], [(1,), (2,)], ordered=True)
    assert not results_match([(1,), (2,)], [(2,), (1,)], ordered=True)


def test_duplicates_count():
    gold = [("France",), ("France",), ("US",)]
    assert not results_match(gold, [("France",), ("US",)], ordered=False)       # DISTINCT dropped one
    assert not results_match(gold, gold + [("US",)], ordered=False)               # extra duplicate


# ---------- values ----------

def test_floats_rounded():
    assert results_match([(34.5,)], [(34.500000000001,)], ordered=False)
    assert not results_match([(34.5,)], [(34.6,)], ordered=False)


def test_int_equals_integral_float():
    assert results_match([(6,)], [(6.0,)], ordered=False)


def test_null_only_equals_null():
    assert results_match([(None,)], [(None,)], ordered=False)
    assert not results_match([(None,)], [(0,)], ordered=False)
    assert not results_match([(None,)], [("NULL",)], ordered=False)


def test_strings_are_case_sensitive():
    assert not results_match([("France",)], [("france",)], ordered=False)


def test_number_and_numeric_string_differ():
    assert not results_match([("2014",)], [(2014,)], ordered=False)


@pytest.mark.parametrize("raw, norm", [(1.23456789, 1.2346), (2.0, 2), (-0.0, 0), (None, None), ("x", "x"), (7, 7)])
def test_normalize_value(raw, norm):
    assert normalize_value(raw) == norm


# ---------- columns ----------

def test_swapped_columns_match():
    gold = [("Joe", 52), ("Rose", 41)]
    pred = [(52, "Joe"), (41, "Rose")]
    assert results_match(gold, pred, ordered=False)
    assert results_match(gold, pred, ordered=True)


def test_column_swap_must_be_consistent_across_rows():
    # no single column permutation turns pred into gold
    assert not results_match([(1, 2), (3, 4)], [(2, 1), (3, 4)], ordered=False)


def test_extra_or_missing_column_does_not_match():
    assert not results_match([("Joe",)], [("Joe", 52)], ordered=False)
    assert not results_match([("Joe", 52)], [("Joe",)], ordered=False)


def test_select_star_dump_does_not_match_specific_columns():
    gold = [("Joe",), ("Rose",)]
    star = [(1, "Joe", "NL", 52), (2, "Rose", "FR", 41)]
    assert not results_match(gold, star, ordered=False)


def test_many_identical_value_columns_still_fast():
    # 9 columns all holding the same values: worst case for permutation search
    row = tuple([1] * 9)
    assert results_match([row] * 50, [row] * 50, ordered=False)


# ---------- empty results ----------

def test_empty_vs_empty_matches():
    assert results_match([], [], ordered=False)


def test_empty_never_matches_non_empty():
    assert not results_match([(1,)], [], ordered=False)
    assert not results_match([], [(1,)], ordered=False)


# ---------- top-level ORDER BY detection ----------

@pytest.mark.parametrize("sql, expected", [
    ("SELECT a FROM t ORDER BY a", True),
    ("select a from t order   by a desc limit 3", True),
    ("SELECT a FROM t\nORDER\nBY a", True),
    ("SELECT a FROM t UNION SELECT b FROM u ORDER BY 1", True),
    ("SELECT a FROM t", False),
    ("SELECT a FROM t WHERE a IN (SELECT b FROM u ORDER BY b LIMIT 1)", False),   # only in subquery
    ("SELECT a, rank() OVER (ORDER BY a) FROM t", False),                         # window function
    ("SELECT a FROM t WHERE s = 'ORDER BY x'", False),                             # inside a string
    ('SELECT "order by" FROM t', False),                                          # quoted identifier
    ("SELECT recorder FROM t WHERE border > 1", False),                           # not the keyword
])
def test_has_top_level_order_by(sql, expected):
    assert has_top_level_order_by(sql) is expected
