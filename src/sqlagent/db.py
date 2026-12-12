"""Safe executor for untrusted (model-written) SQL against SQLite.

Defense in depth, like exam-hall security: if one layer misses something, the next catches it.

  1. gate check     - first keyword must be SELECT or WITH            → "not_select"
  2. authorizer     - SQLite asks us before EVERY operation; only reads allowed
                      (catches disguised writes like `WITH x AS (...) DELETE ...`) → "forbidden"
  3. read-only file - database opened with mode=ro
  4. one statement  - `SELECT 1; DROP TABLE t` refused                 → "multiple_statements"
  5. timeout        - progress handler aborts long queries             → "timeout"
  6. size limits    - row cap (result marked truncated) + max string/blob length

The executor never raises on bad SQL: every failure is returned as an ExecResult.
It only raises for OUR mistakes (e.g. the database file doesn't exist).
"""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from sqlagent.schema import connect_readonly

DEFAULT_TIMEOUT_S = 2.0
DEFAULT_MAX_ROWS = 10_000
MAX_VALUE_BYTES = 10_000_000  # no single string/blob above ~10 MB
PROGRESS_EVERY_N_OPS = 1_000  # how often SQLite calls our timeout check

ALLOWED_FIRST_KEYWORDS = {"SELECT", "WITH"}
ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,     # run a SELECT
    sqlite3.SQLITE_READ,       # read a column
    sqlite3.SQLITE_FUNCTION,   # call a function like count(), lower()
    sqlite3.SQLITE_RECURSIVE,  # WITH RECURSIVE
}

_LEADING_JUNK = re.compile(r"(\s+|--[^\n]*(\n|$)|/\*.*?\*/)", re.S)  # whitespace and comments
_FIRST_WORD = re.compile(r"[A-Za-z]+")


@dataclass(frozen=True)
class ExecResult:
    ok: bool
    rows: list[tuple] | None = None
    columns: list[str] | None = None
    truncated: bool = False
    error_type: str | None = None  # empty | not_select | forbidden | multiple_statements | timeout | sql_error
    error: str | None = None       # human-readable message (shown to the model in multi-turn mode)
    elapsed_s: float = 0.0


def _strip_leading_comments(sql: str) -> str:
    pos = 0
    while m := _LEADING_JUNK.match(sql, pos):
        pos = m.end()
    return sql[pos:]


def _authorizer(action: int, *_args) -> int:
    return sqlite3.SQLITE_OK if action in ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


def _classify(exc: Exception) -> str:
    msg = str(exc).lower()
    if "interrupted" in msg:
        return "timeout"
    if "not authorized" in msg:
        return "forbidden"
    if "one statement at a time" in msg:
        return "multiple_statements"
    return "sql_error"


def execute_sql(
    db_path: str | Path,
    sql: str,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> ExecResult:
    start = time.monotonic()

    def fail(error_type: str, error: str) -> ExecResult:
        return ExecResult(ok=False, error_type=error_type, error=error, elapsed_s=time.monotonic() - start)

    # Layer 1: gate check (cheap, gives a clear message)
    body = _strip_leading_comments(sql)
    if not body.strip().strip(";").strip():
        return fail("empty", "empty query")
    first = _FIRST_WORD.match(body)
    if not first or first.group(0).upper() not in ALLOWED_FIRST_KEYWORDS:
        return fail("not_select", "only a single SELECT (or WITH ... SELECT) query is allowed")

    con = connect_readonly(db_path)  # Layer 3; raises FileNotFoundError for our own mistakes
    try:
        con.set_authorizer(_authorizer)                                  # Layer 2
        con.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_VALUE_BYTES)       # Layer 6 (value size)
        deadline = start + timeout_s
        con.set_progress_handler(lambda: int(time.monotonic() > deadline), PROGRESS_EVERY_N_OPS)  # Layer 5

        cur = con.execute(sql)                       # Layer 4: sqlite3 refuses multiple statements
        rows = cur.fetchmany(max_rows + 1)           # Layer 6: never pull more than we keep
        truncated = len(rows) > max_rows
        return ExecResult(
            ok=True,
            rows=[tuple(r) for r in rows[:max_rows]],
            columns=[d[0] for d in cur.description or []],
            truncated=truncated,
            elapsed_s=time.monotonic() - start,
        )
    except Exception as exc:  # noqa: BLE001  (bad SQL must never crash training)
        return fail(_classify(exc), str(exc))
    finally:
        con.close()
