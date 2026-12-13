"""Tests for difficulty.py: keep questions the model gets right SOMETIMES (1..k-1 of k samples).

All-right or all-wrong groups give every sample the same reward → advantage 0 → nothing to learn.
"""

import pytest

from sqlagent.difficulty import count_correct, difficulty_split


def recs(*pairs):
    return [{"id": i, "reason": "match" if ok else "wrong_result"} for i, ok in pairs]


def test_count_correct_over_k_passes():
    passes = [recs(("a", 1), ("b", 0), ("c", 1)), recs(("a", 1), ("b", 0), ("c", 0)),
              recs(("a", 1), ("b", 0), ("c", 1)), recs(("a", 1), ("b", 0), ("c", 0))]
    assert count_correct(passes) == {"a": 4, "b": 0, "c": 2}


def test_passes_must_cover_same_questions():
    with pytest.raises(ValueError):
        count_correct([recs(("a", 1)), recs(("b", 1))])


def test_split_keeps_only_middle_zone():
    s = difficulty_split({"a": 4, "b": 0, "c": 2, "d": 1, "e": 3}, k=4)
    assert s["keep"] == ["c", "d", "e"]
    assert s["too_easy"] == ["a"] and s["too_hard"] == ["b"]
    assert s["histogram"] == {0: 1, 1: 1, 2: 1, 3: 1, 4: 1}


def test_split_rejects_counts_above_k():
    with pytest.raises(ValueError):
        difficulty_split({"a": 5}, k=4)
