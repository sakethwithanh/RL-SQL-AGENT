"""Difficulty filter for GRPO (Task 6.3).

Sample the current model k times per question (temperature > 0) and count correct answers.
Keep questions answered correctly 1..k-1 times. If all k are right (too easy) or all wrong
(too hard), every answer in a GRPO group gets the same reward → advantage 0 → no learning,
only wasted GPU time.
"""

from __future__ import annotations


def count_correct(passes: list[list[dict]]) -> dict[str, int]:
    """passes = k eval runs (records with 'id' and 'reason') over the same questions → id → #correct."""
    ids = [r["id"] for r in passes[0]]
    counts = dict.fromkeys(ids, 0)
    for records in passes:
        if sorted(r["id"] for r in records) != sorted(ids):
            raise ValueError("every pass must cover exactly the same questions")
        for r in records:
            counts[r["id"]] += r["reason"] == "match"
    return counts


def difficulty_split(counts: dict[str, int], k: int) -> dict:
    if any(not 0 <= c <= k for c in counts.values()):
        raise ValueError(f"counts must be within 0..{k}")
    return {
        "keep": sorted(i for i, c in counts.items() if 0 < c < k),
        "too_easy": sorted(i for i, c in counts.items() if c == k),
        "too_hard": sorted(i for i, c in counts.items() if c == 0),
        "histogram": {n: sum(c == n for c in counts.values()) for n in range(k + 1)},
        "k": k,
    }
