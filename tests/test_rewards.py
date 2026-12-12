"""Tests for rewards.py: scoring one model reply against the gold answer.

Max total = 1.4  (format 0.2 + executes 0.2 + match 1.0).
Includes every item of the anti-reward-hacking checklist (PLAN §7).
"""

import json
import sqlite3
from pathlib import Path

import pytest

from sqlagent.rewards import (
    EXECUTES_REWARD,
    FORMAT_REWARD,
    MATCH_REWARD,
    RewardBreakdown,
    efficiency_penalty,
    gold_result,
    score,
)

FULL = FORMAT_REWARD + EXECUTES_REWARD + MATCH_REWARD


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "music.sqlite"
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE singer (id INTEGER PRIMARY KEY, name TEXT, country TEXT, age INT);
        INSERT INTO singer (name, country, age) VALUES
            ('Joe', 'NL', 52), ('Tim', 'US', 32), ('Rose', 'FR', 41), ('Ann', 'FR', 29);
        """
    )
    con.commit()
    con.close()
    gold_result.cache_clear()
    return path


def call(sql: object, tool: str = "final_answer", key: str = "sql") -> str:
    return json.dumps({"tool": tool, "args": {key: sql}})


GOLD = "SELECT name FROM singer WHERE country = 'FR'"


# ---------- the happy path ----------

def test_perfect_answer_gets_full_reward(db):
    r = score(call("SELECT name FROM singer WHERE country = 'FR'"), db, GOLD)
    assert isinstance(r, RewardBreakdown)
    assert (r.format, r.executes, r.match) == (FORMAT_REWARD, EXECUTES_REWARD, MATCH_REWARD)
    assert r.total == pytest.approx(FULL)


def test_different_sql_same_result_gets_full_reward(db):
    r = score(call("SELECT name FROM singer WHERE country IN ('FR') ORDER BY age"), db, GOLD)
    assert r.total == pytest.approx(FULL)


def test_swapped_columns_and_float_noise_still_match(db):
    gold = "SELECT country, avg(age) FROM singer GROUP BY country"
    pred = "SELECT sum(age) * 1.0 / count(*), country FROM singer GROUP BY country"
    assert score(call(pred), db, gold).match == MATCH_REWARD


def test_wrapped_reply_loses_only_format(db):
    r = score("Here you go:\n```json\n" + call(GOLD) + "\n```", db, GOLD)
    assert r.format == 0 and r.executes == EXECUTES_REWARD and r.match == MATCH_REWARD


def test_runs_but_wrong_gets_partial(db):
    r = score(call("SELECT name FROM singer WHERE country = 'US'"), db, GOLD)
    assert r.total == pytest.approx(FORMAT_REWARD + EXECUTES_REWARD)
    assert r.match == 0


def test_sql_error_gets_format_only(db):
    r = score(call("SELECT name FROM singers"), db, GOLD)
    assert r.total == pytest.approx(FORMAT_REWARD)
    assert r.executes == 0 and r.match == 0


# ---------- anti-reward-hacking checklist ----------

def test_empty_result_never_matches_non_empty_gold(db):
    r = score(call("SELECT name FROM singer WHERE 1 = 0"), db, GOLD)
    assert r.match == 0


def test_select_star_dump_gets_no_match(db):
    r = score(call("SELECT * FROM singer"), db, GOLD)
    assert r.match == 0
    assert r.total < FULL


def test_timeout_gets_zero_total(db):
    slow = "WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM r) SELECT count(*) FROM r"
    r = score(call(slow), db, GOLD, timeout_s=0.2)
    assert r.total == 0
    assert r.reason == "timeout"


@pytest.mark.parametrize("text", [
    '{"tool": "final_answer", "args": {"sql": "SELECT 1",}}',        # trailing comma
    "{'tool': 'final_answer', 'args': {'sql': 'x'}}",                # single quotes
    "SELECT name FROM singer WHERE country = 'FR'",                  # bare SQL, correct but no JSON
    "",
])
def test_malformed_output_gets_zero_total(db, text):
    assert score(text, db, GOLD).total == 0


def test_hedging_with_several_answers_only_first_counts(db):
    text = call("SELECT name FROM singer WHERE country = 'US'") + "\n" + call(GOLD)
    r = score(text, db, GOLD)
    assert r.match == 0          # first (wrong) answer is the one scored
    assert r.format == 0         # and not strict


def test_wrong_tool_in_single_turn_gets_zero(db):
    assert score(call(GOLD, tool="run_sql", key="query"), db, GOLD).total == 0


def test_non_string_sql_gets_zero(db):
    assert score(call(123), db, GOLD).total == 0
    assert score(call(""), db, GOLD).total == 0


def test_write_attempt_does_not_execute(db):
    before = db.read_bytes()
    r = score(call("DELETE FROM singer"), db, GOLD)
    assert r.executes == 0 and r.match == 0
    assert db.read_bytes() == before


def test_order_matters_when_gold_is_ordered(db):
    gold = "SELECT name FROM singer ORDER BY age"
    assert score(call("SELECT name FROM singer ORDER BY age DESC"), db, gold).match == 0
    assert score(call("SELECT name FROM singer ORDER BY age"), db, gold).match == MATCH_REWARD


def test_truncated_prediction_cannot_match(db):
    big = "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n LIMIT 50) SELECT x FROM n"
    r = score(call(big), db, big, max_rows=10)
    assert r.match == 0 and r.reason == "truncated"


# ---------- our own mistakes raise loudly ----------

def test_broken_gold_raises(db):
    with pytest.raises(ValueError, match="gold"):
        score(call("SELECT 1"), db, "SELECT nope FROM missing_table")


# ---------- purity / caching ----------

def test_deterministic(db):
    a = score(call(GOLD), db, GOLD)
    b = score(call(GOLD), db, GOLD)
    assert a == b


def test_gold_is_executed_once_and_cached(db):
    gold_result.cache_clear()
    for _ in range(8):  # a GRPO group of 8 answers
        score(call("SELECT 1"), db, GOLD)
    assert gold_result.cache_info().misses == 1


# ---------- efficiency penalty (multi-turn) ----------

@pytest.mark.parametrize("turns, expected", [(1, 0.0), (3, 0.0), (4, -0.05), (6, -0.15)])
def test_efficiency_penalty(turns, expected):
    assert efficiency_penalty(turns, free_turns=3, per_turn=0.05) == pytest.approx(expected)


# ---------- Task 3.5: the answer key must score full marks against itself ----------

EVAL_FILE = Path("data/eval_300.jsonl")
SPIDER_DIR = Path("data/raw/spider_data")


@pytest.mark.skipif(not (EVAL_FILE.exists() and SPIDER_DIR.exists()), reason="needs Spider + eval_300")
def test_gold_scores_full_marks_on_eval_300():
    from sqlagent.data_prep import db_path, read_jsonl

    failures = []
    for ex in read_jsonl(EVAL_FILE):
        r = score(call(ex["gold_sql"]), db_path(SPIDER_DIR, ex["db_id"]), ex["gold_sql"])
        if r.total != pytest.approx(FULL):
            failures.append((ex["id"], r.reason))
    assert failures == []
