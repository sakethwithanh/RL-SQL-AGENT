"""Tests for db.py: the safe SQL executor.

Model-written SQL is untrusted. The executor must:
- only ever read (several independent layers),
- never hang (timeout) or flood memory (row cap, size limits),
- never raise on bad SQL: every failure comes back as an ExecResult with an error_type.
"""

import sqlite3
import time
from pathlib import Path

import pytest

from sqlagent.db import ExecResult, execute_sql

SPIDER_DB_DIR = Path("data/raw/spider_data/database")


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "shop.sqlite"
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE item (id INTEGER PRIMARY KEY, name TEXT, price REAL);
        INSERT INTO item (name, price) VALUES ('pen', 10.0), ('book', 250.5), ('bag', 999.0);
        """
    )
    con.commit()
    con.close()
    return path


def unchanged(path: Path, before: bytes) -> bool:
    return path.read_bytes() == before


# ---------- normal reads ----------

def test_simple_select(db):
    r = execute_sql(db, "SELECT name FROM item ORDER BY id")
    assert isinstance(r, ExecResult)
    assert r.ok and r.error_type is None
    assert r.rows == [("pen",), ("book",), ("bag",)]
    assert r.columns == ["name"]
    assert r.truncated is False


def test_cte_select(db):
    r = execute_sql(db, "WITH cheap AS (SELECT * FROM item WHERE price < 100) SELECT count(*) FROM cheap")
    assert r.ok and r.rows == [(1,)]


@pytest.mark.parametrize("sql", [
    "select count(*) from item",              # lowercase
    "SELECT count(*) FROM item;",             # trailing semicolon
    "  \n SELECT count(*) FROM item  ",       # surrounding whitespace
    "-- a comment\nSELECT count(*) FROM item",
    "/* block */ SELECT count(*) FROM item",
])
def test_harmless_variations_work(db, sql):
    r = execute_sql(db, sql)
    assert r.ok and r.rows == [(3,)]


def test_empty_result_is_ok(db):
    r = execute_sql(db, "SELECT name FROM item WHERE price > 1e9")
    assert r.ok and r.rows == []


# ---------- layer 1: gate check ----------

@pytest.mark.parametrize("sql", ["", "   ", ";", "-- only a comment"])
def test_empty_sql(db, sql):
    r = execute_sql(db, sql)
    assert not r.ok and r.error_type == "empty"


@pytest.mark.parametrize("sql", [
    "INSERT INTO item (name, price) VALUES ('x', 1)",
    "UPDATE item SET price = 0",
    "DELETE FROM item",
    "DROP TABLE item",
    "CREATE TABLE evil (x)",
    "ALTER TABLE item ADD COLUMN y",
    "PRAGMA table_info(item)",
    "ATTACH DATABASE 'other.db' AS o",
    "VACUUM",
])
def test_non_select_statements_rejected_and_db_unchanged(db, sql):
    before = db.read_bytes()
    r = execute_sql(db, sql)
    assert not r.ok and r.error_type == "not_select"
    assert unchanged(db, before)


# ---------- layer 2: authorizer (catches disguised writes) ----------

def test_cte_disguised_delete_is_blocked(db):
    """Starts with WITH so it passes the gate check, but it DELETEs. The authorizer must stop it."""
    before = db.read_bytes()
    r = execute_sql(db, "WITH x AS (SELECT 1) DELETE FROM item")
    assert not r.ok and r.error_type == "forbidden"
    assert unchanged(db, before)


# ---------- layer 4: one statement only ----------

def test_multiple_statements_rejected(db):
    before = db.read_bytes()
    r = execute_sql(db, "SELECT 1; DROP TABLE item")
    assert not r.ok and r.error_type == "multiple_statements"
    assert unchanged(db, before)


# ---------- layer 5: timeout ----------

def test_infinite_recursion_times_out(db):
    start = time.monotonic()
    r = execute_sql(db, "WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM r) SELECT count(*) FROM r",
                    timeout_s=0.3)
    assert not r.ok and r.error_type == "timeout"
    assert time.monotonic() - start < 2.0


def test_huge_cross_join_times_out(db):
    r = execute_sql(db, "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n LIMIT 100000) "
                        "SELECT count(*) FROM n a, n b", timeout_s=0.3)
    assert not r.ok and r.error_type == "timeout"


# ---------- layer 6: row cap and size limits ----------

def test_row_cap_truncates(db):
    sql = "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n LIMIT 50) SELECT x FROM n"
    r = execute_sql(db, sql, max_rows=10)
    assert r.ok and r.truncated is True
    assert r.rows == [(i,) for i in range(1, 11)]


def test_exactly_max_rows_is_not_truncated(db):
    sql = "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n LIMIT 10) SELECT x FROM n"
    r = execute_sql(db, sql, max_rows=10)
    assert r.ok and r.truncated is False and len(r.rows) == 10


def test_giant_blob_rejected_without_crash(db):
    r = execute_sql(db, "SELECT zeroblob(2000000000)")
    assert not r.ok and r.error_type == "sql_error"


# ---------- never raises on bad SQL ----------

def test_syntax_error(db):
    r = execute_sql(db, "SELEC name FRM item")
    assert not r.ok and r.error_type in {"not_select", "sql_error"}


def test_missing_table_is_sql_error_with_message(db):
    r = execute_sql(db, "SELECT * FROM singers")
    assert not r.ok and r.error_type == "sql_error"
    assert "no such table" in r.error


@pytest.mark.parametrize("garbage", ["'", "SELECT '", "SELECT ((((", "\x00", "SELECT 1 FROM", "WITH", "😀"])
def test_garbage_never_raises(db, garbage):
    r = execute_sql(db, garbage)
    assert isinstance(r, ExecResult) and not r.ok


def test_elapsed_is_recorded(db):
    r = execute_sql(db, "SELECT 1")
    assert r.elapsed_s >= 0


# ---------- our own mistakes still raise ----------

def test_missing_database_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        execute_sql(tmp_path / "nope.sqlite", "SELECT 1")


# ---------- real Spider ----------

@pytest.mark.skipif(not SPIDER_DB_DIR.exists(), reason="Spider not downloaded")
def test_real_concert_singer():
    r = execute_sql(SPIDER_DB_DIR / "concert_singer" / "concert_singer.sqlite", "SELECT count(*) FROM singer")
    assert r.ok and r.rows == [(6,)]


# ---------- found by Task 2.3 on real data (wta_1) ----------

def test_invalid_utf8_text_is_replaced_not_crashing(tmp_path):
    path = tmp_path / "bad_text.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE p (name TEXT)")
    con.execute("INSERT INTO p VALUES (CAST(x'416cff42' AS TEXT))")  # 'Al' + invalid byte + 'B'
    con.commit()
    con.close()
    r = execute_sql(path, "SELECT name FROM p")
    assert r.ok
    assert r.rows == [("Al�B",)]  # U+FFFD replacement character, same every time
