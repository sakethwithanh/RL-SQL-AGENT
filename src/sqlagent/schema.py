"""Turn a SQLite database into compact schema text for the model's prompt.

Example output:

    Table stadium: Stadium_ID (int, primary key), Name (text), Capacity (int)
    Table concert: concert_ID (int, primary key), concert_Name (text), Stadium_ID (text), Year (text)
    Foreign keys:
    - concert.Stadium_ID -> stadium.Stadium_ID

The model cannot open the database file itself, so this text is its only view of
the tables (like the circuit diagram printed with a physics question).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

MAX_VALUE_CHARS = 40  # truncate long sample values so prompts stay short


def connect_readonly(db_path: str | Path) -> sqlite3.Connection:
    """Open a SQLite file read-only. Raises FileNotFoundError if it doesn't exist."""
    path = Path(db_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    con = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    # Some Spider text is not valid UTF-8 (e.g. a name in wta_1). Replace bad bytes with U+FFFD
    # instead of crashing; gold and predicted results then see the same replacement character.
    con.text_factory = lambda b: b.decode("utf-8", errors="replace")
    return con


def _quote(name: str) -> str:
    """Quote an identifier so names with spaces or quotes are safe in PRAGMA/SELECT."""
    return '"' + name.replace('"', '""') + '"'


def _format_value(value: object) -> str:
    if isinstance(value, str):
        if len(value) > MAX_VALUE_CHARS:
            value = value[:MAX_VALUE_CHARS] + "..."
        return repr(value)  # keep quotes: shows the model the value is stored as text
    return repr(value)


def _tables(con: sqlite3.Connection) -> list[str]:
    """User tables in creation order (SQLite's internal sqlite_* tables hidden)."""
    return [
        row[0]
        for row in con.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite\\_%' ESCAPE '\\' "
            "ORDER BY rowid"
        )
    ]


def _primary_keys(con: sqlite3.Connection, table: str) -> list[str]:
    # PRAGMA table_info rows: (cid, name, type, notnull, default, pk); pk = position in the key, 0 = not part
    columns = list(con.execute(f"PRAGMA table_info({_quote(table)})"))
    return [c[1] for c in sorted(columns, key=lambda c: c[5]) if c[5] > 0]


def _table_lines(con: sqlite3.Connection, table: str, sample_rows: int) -> list[str]:
    """`Table t: col (type, primary key), ...` plus optional `  e.g. (...)` sample rows."""
    parts = []
    for _cid, name, col_type, _notnull, _default, pk in con.execute(f"PRAGMA table_info({_quote(table)})"):
        details = [col_type.lower()] if col_type else []
        if pk:
            details.append("primary key")
        parts.append(f"{name} ({', '.join(details)})" if details else name)
    lines = [f"Table {table}: " + ", ".join(parts)]
    if sample_rows > 0:
        for row in con.execute(f"SELECT * FROM {_quote(table)} LIMIT ?", (sample_rows,)):
            lines.append("  e.g. (" + ", ".join(_format_value(v) for v in row) + ")")
    return lines


def _foreign_key_lines(con: sqlite3.Connection, table: str) -> list[str]:
    lines = []
    # PRAGMA foreign_key_list rows: (id, seq, ref_table, from, to, ...)
    for fk in con.execute(f"PRAGMA foreign_key_list({_quote(table)})"):
        ref_table, from_col, to_col = fk[2], fk[3], fk[4]
        if to_col is None:  # "REFERENCES concert" with no column → its primary key
            ref_pks = _primary_keys(con, ref_table)
            to_col = ref_pks[fk[1]] if fk[1] < len(ref_pks) else "?"
        lines.append(f"- {table}.{from_col} -> {ref_table}.{to_col}")
    return lines


def schema_text(db_path: str | Path, sample_rows: int = 0) -> str:
    """Describe every user table, its columns (+ types, primary keys) and foreign keys.

    sample_rows: if > 0, also show that many example rows per table.
    """
    con = connect_readonly(db_path)
    try:
        tables = _tables(con)
        lines = [line for t in tables for line in _table_lines(con, t, sample_rows)]
        fk_lines = [line for t in tables for line in _foreign_key_lines(con, t)]
    finally:
        con.close()

    if fk_lines:
        lines.append("Foreign keys:")
        lines.extend(fk_lines)
    return "\n".join(lines)


def list_tables(db_path: str | Path) -> list[str]:
    con = connect_readonly(db_path)
    try:
        return _tables(con)
    finally:
        con.close()


def describe_table(db_path: str | Path, table: str, sample_rows: int = 3) -> str | None:
    """One table's columns, sample rows and outgoing foreign keys. None if the table doesn't exist.

    The name is matched case-insensitively against the REAL table list, so a model-supplied
    name is never pasted into SQL unless it is an existing table.
    """
    con = connect_readonly(db_path)
    try:
        match = next((t for t in _tables(con) if t.lower() == table.strip().lower()), None)
        if match is None:
            return None
        lines = _table_lines(con, match, sample_rows)
        fks = _foreign_key_lines(con, match)
        if fks:
            lines.append("Foreign keys:")
            lines.extend(fks)
        return "\n".join(lines)
    finally:
        con.close()
