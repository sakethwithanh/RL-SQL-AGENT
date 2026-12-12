"""Reward for one model reply: pure, deterministic, never fooled by format tricks.

    text ─parse─► not found / malformed / wrong tool / no SQL ────────► 0 total
                  │ final_answer found
                  ├─ reply is exactly one JSON call (strict)?  → format    +0.2
                  ├─ SQL runs without error?                   → executes  +0.2
                  │     └─ timeout ───────────────────────────────────► 0 total
                  └─ result == gold result (compare.py)?       → match     +1.0
    max = 1.4

Anti-hacking (see tests/test_rewards.py): malformed JSON → 0 total; timeouts → 0 total;
first call wins (no hedging); truncated results can't match; empty or SELECT * results
can't match a different gold; writes never execute.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from sqlagent.compare import has_top_level_order_by, results_match
from sqlagent.db import DEFAULT_MAX_ROWS, DEFAULT_TIMEOUT_S, ExecResult, execute_sql
from sqlagent.parsing import parse_tool_call

FORMAT_REWARD = 0.2
EXECUTES_REWARD = 0.2
MATCH_REWARD = 1.0
MAX_REWARD = FORMAT_REWARD + EXECUTES_REWARD + MATCH_REWARD

GOLD_TIMEOUT_S = 10.0  # slowest Spider gold is 0.44 s (Task 2.3); generous so gold never times out


@dataclass(frozen=True)
class RewardBreakdown:
    format: float = 0.0
    executes: float = 0.0
    match: float = 0.0
    reason: str = ""  # why: match | wrong_result | unparseable | no_final_answer | no_sql | timeout | truncated | <error_type>

    @property
    def total(self) -> float:
        return self.format + self.executes + self.match


@lru_cache(maxsize=4096)
def gold_result(db_path: str, gold_sql: str) -> ExecResult:
    """Run the gold query once per (db, sql) and cache it: a GRPO group scores 8 replies against the same gold."""
    r = execute_sql(db_path, gold_sql, timeout_s=GOLD_TIMEOUT_S, max_rows=DEFAULT_MAX_ROWS)
    if not r.ok or r.truncated:
        # our data bug, not the model's fault: fail loudly (broken golds are filtered out in Task 2.3)
        raise ValueError(f"gold query failed ({r.error_type or 'truncated'}): {r.error} | {gold_sql}")
    return r


def score(
    text: object,
    db_path: str | Path,
    gold_sql: str,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> RewardBreakdown:
    """Score one single-turn reply against the gold SQL."""
    p = parse_tool_call(text)
    if not p.ok:
        return RewardBreakdown(reason="unparseable")
    if p.tool != "final_answer":
        return RewardBreakdown(reason="no_final_answer")
    sql = p.args.get("sql")
    if not isinstance(sql, str) or not sql.strip():
        return RewardBreakdown(reason="no_sql")

    gold = gold_result(str(db_path), gold_sql)
    fmt = FORMAT_REWARD if p.strict else 0.0

    r = execute_sql(db_path, sql, timeout_s=timeout_s, max_rows=max_rows)
    if r.error_type == "timeout":
        return RewardBreakdown(reason="timeout")  # 0 total: slow queries waste training time
    if not r.ok:
        return RewardBreakdown(format=fmt, reason=r.error_type or "sql_error")
    if r.truncated:
        return RewardBreakdown(format=fmt, executes=EXECUTES_REWARD, reason="truncated")

    if results_match(gold.rows, r.rows, ordered=has_top_level_order_by(gold_sql)):
        return RewardBreakdown(format=fmt, executes=EXECUTES_REWARD, match=MATCH_REWARD, reason="match")
    return RewardBreakdown(format=fmt, executes=EXECUTES_REWARD, reason="wrong_result")


def efficiency_penalty(n_turns: int, free_turns: int = 3, per_turn: float = 0.05) -> float:
    """Multi-turn only: small negative reward for each turn beyond `free_turns`."""
    return -per_turn * max(0, n_turns - free_turns)
