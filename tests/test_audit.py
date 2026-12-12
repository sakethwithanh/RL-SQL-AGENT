"""Tests for audit.py: flag questions whose gold answer may be wrong.

Rule: a question is SUSPECT when ≥2 models return the same result as each other,
and that shared result differs from the gold result.
"""

import pytest

from sqlagent.audit import cluster_results, flag_question

GOLD = [(1,), (2,), (3,)]
OTHER = [(1,), (2,)]          # a different answer
OTHER2 = [(9,)]               # yet another answer


# ---------- clustering model results ----------

def test_identical_results_cluster_together():
    clusters = cluster_results({"a": OTHER, "b": OTHER, "c": OTHER2}, ordered=False)
    assert sorted(map(sorted, clusters)) == [["a", "b"], ["c"]]


def test_errors_are_not_votes():
    clusters = cluster_results({"a": OTHER, "b": None, "c": OTHER}, ordered=False)
    assert clusters == [["a", "c"]]


def test_row_order_respected_when_ordered():
    rev = list(reversed(OTHER))
    assert len(cluster_results({"a": OTHER, "b": rev}, ordered=False)) == 1
    assert len(cluster_results({"a": OTHER, "b": rev}, ordered=True)) == 2


def test_swapped_columns_count_as_agreement():
    assert len(cluster_results({"a": [(1, "x")], "b": [("x", 1)]}, ordered=False)) == 1


# ---------- flagging ----------

def test_three_models_agree_against_gold_is_strong_suspect():
    f = flag_question(GOLD, {"a": OTHER, "b": OTHER, "c": OTHER}, ordered=False)
    assert f["suspect"] and f["strength"] == 3 and f["gold_support"] == 0
    assert f["category"] == "strong"
    assert sorted(f["consensus_models"]) == ["a", "b", "c"]


def test_two_agree_third_errors_is_medium_suspect():
    f = flag_question(GOLD, {"a": OTHER, "b": OTHER, "c": None}, ordered=False)
    assert f["suspect"] and f["strength"] == 2 and f["category"] == "medium"


def test_two_agree_third_backs_gold_is_contested():
    f = flag_question(GOLD, {"a": OTHER, "b": OTHER, "c": GOLD}, ordered=False)
    assert f["suspect"] and f["gold_support"] == 1 and f["category"] == "contested"


def test_models_all_disagree_is_not_suspect():
    f = flag_question(GOLD, {"a": OTHER, "b": OTHER2, "c": None}, ordered=False)
    assert not f["suspect"] and f["category"] == "no_consensus"


def test_models_agree_with_gold_is_not_suspect():
    f = flag_question(GOLD, {"a": GOLD, "b": GOLD, "c": OTHER}, ordered=False)
    assert not f["suspect"] and f["gold_support"] == 2 and f["category"] == "gold_supported"


def test_empty_consensus_is_marked():
    """Two models both returning nothing is usually a shared mistake (e.g. wrong value casing): mark it."""
    f = flag_question(GOLD, {"a": [], "b": [], "c": OTHER2}, ordered=False)
    assert f["suspect"] and f["consensus_empty"] is True


def test_no_votes_at_all():
    f = flag_question(GOLD, {"a": None, "b": None, "c": None}, ordered=False)
    assert not f["suspect"] and f["n_votes"] == 0


# ---------- difference type (separates likely-real gold errors from shared model mistakes) ----------

from sqlagent.audit import diff_type  # noqa: E402


@pytest.mark.parametrize("gold, cons, expected", [
    ([("a",), ("b",)], [("a",), ("b",), ("b",)], "duplicates_only"),   # DISTINCT dispute
    ([("a",), ("b",)], [], "degenerate"),                               # models return nothing
    ([(3,)], [(0,)], "degenerate"),                                     # count/sum of nothing
    ([(3,)], [(None,)], "degenerate"),                                  # aggregate of nothing
    ([(1,), (2,)], [(1,), (2,), (3,)], "superset"),                     # filter too loose
    ([(1,), (2,), (3,)], [(1,)], "subset"),                             # filter too strict
    ([("Serena Williams",)], [("Serena", "Williams")], "different_columns"),  # presentation dispute
    ([(52500, 730)], [(52500, 917.89)], "other"),                       # genuinely different values
])
def test_diff_type(gold, cons, expected):
    assert diff_type(gold, cons) == expected
