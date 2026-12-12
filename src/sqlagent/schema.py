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


def schema_text(db_path: str | Path, sample_rows: int = 0) -> str:
    """Describe every user table, its columns (+ types, primary keys) and foreign keys.

    sample_rows: if > 0, also show that many example rows per table.
    """
    con = connect_readonly(db_path)
    try:
        tables = [
            row[0]
            for row in con.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite\\_%' ESCAPE '\\' "
                "ORDER BY rowid"
            )
        ]

        primary_keys: dict[str, list[str]] = {}
        lines: list[str] = []
        fk_lines: list[str] = []

        for table in tables:
            # PRAGMA table_info rows: (cid, name, type, notnull, default, pk)
            columns = list(con.execute(f"PRAGMA table_info({_quote(table)})"))
            primary_keys[table] = [c[1] for c in sorted(columns, key=lambda c: c[5]) if c[5] > 0]

            parts = []
            for _cid, name, col_type, _notnull, _default, pk in columns:
                details = [col_type.lower()] if col_type else []
                if pk:
                    details.append("primary key")
                parts.append(f"{name} ({', '.join(details)})" if details else name)
            lines.append(f"Table {table}: " + ", ".join(parts))

            if sample_rows > 0:
                rows = con.execute(f"SELECT * FROM {_quote(table)} LIMIT ?", (sample_rows,))
                for row in rows:
                    lines.append("  e.g. (" + ", ".join(_format_value(v) for v in row) + ")")

        for table in tables:
            # PRAGMA foreign_key_list rows: (id, seq, ref_table, from, to, ...)
            for fk in con.execute(f"PRAGMA foreign_key_list({_quote(table)})"):
                ref_table, from_col, to_col = fk[2], fk[3], fk[4]
                if to_col is None:  # "REFERENCES concert" with no column → its primary key
                    ref_pks = primary_keys.get(ref_table, [])
                    to_col = ref_pks[fk[1]] if fk[1] < len(ref_pks) else "?"
                fk_lines.append(f"- {table}.{from_col} -> {ref_table}.{to_col}")
    finally:
        con.close()

    if fk_lines:
        lines.append("Foreign keys:")
        lines.extend(fk_lines)
    return "\n".join(lines)
