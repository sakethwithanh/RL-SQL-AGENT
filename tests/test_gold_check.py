"""Tests for gold_check.py: profiling gold queries."""

import sqlite3
from pathlib import Path

from sqlagent.gold_check import profile_gold, summarize


def _spider(tmp_path: Path) -> Path:
    root = tmp_path / "spider"
    (root / "database" / "s").mkdir(parents=True)
    con = sqlite3.connect(root / "database" / "s" / "s.sqlite")
    con.executescript("CREATE TABLE t (x INT); INSERT INTO t VALUES (1), (2), (3);")
    con.close()
    return root


def test_profile_flags_ok_empty_and_broken(tmp_path):
    rows = [
        {"id": "a", "db_id": "s", "gold_sql": "SELECT x FROM t"},
        {"id": "b", "db_id": "s", "gold_sql": "SELECT x FROM t WHERE x > 99"},
        {"id": "c", "db_id": "s", "gold_sql": "SELECT x FROM missing_table"},
    ]
    prof = {p["id"]: p for p in profile_gold(rows, _spider(tmp_path))}
    assert prof["a"]["ok"] and prof["a"]["n_rows"] == 3
    assert prof["b"]["ok"] and prof["b"]["n_rows"] == 0
    assert not prof["c"]["ok"] and prof["c"]["error_type"] == "sql_error" and prof["c"]["n_rows"] is None


def test_summary_counts(tmp_path):
    rows = [
        {"id": "a", "db_id": "s", "gold_sql": "SELECT x FROM t"},
        {"id": "b", "db_id": "s", "gold_sql": "SELECT x FROM t WHERE x > 99"},
        {"id": "c", "db_id": "s", "gold_sql": "SELECT nope"},
    ]
    s = summarize(profile_gold(rows, _spider(tmp_path)))
    assert s["total"] == 3 and s["ok"] == 2
    assert s["errors"] == {"sql_error": 1}
    assert s["empty_results"] == 1
    assert s["rows_max"] == 3
