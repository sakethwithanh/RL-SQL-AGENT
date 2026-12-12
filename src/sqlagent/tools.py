"""The agent's tools: definitions (what the model is told) and execution (what actually happens).

The model calls a tool by emitting one JSON object:
    {"tool": "run_sql", "args": {"query": "SELECT ..."}}

Every tool returns plain text (the "observation" the model reads next turn).
Bad calls (unknown tool, missing/wrong args, bad SQL) return an "Error..." string, never raise:
in multi-turn mode the model reads the error and can fix its next call.
"""

from __future__ import annotations

from pathlib import Path

from sqlagent.db import execute_sql
from sqlagent.schema import describe_table, list_tables

RUN_SQL_DISPLAY_ROWS = 20  # rows shown to the model; scoring uses the full result (db.DEFAULT_MAX_ROWS)

TOOL_SCHEMAS = [
    {
        "name": "list_tables",
        "description": "List all table names in the database.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "describe_table",
        "description": "Show a table's columns and types, 3 example rows, and its foreign keys.",
        "parameters": {
            "type": "object",
            "properties": {"table": {"type": "string", "description": "Table name"}},
            "required": ["table"],
        },
    },
    {
        "name": "run_sql",
        "description": f"Run a read-only SQLite SELECT query and see up to {RUN_SQL_DISPLAY_ROWS} rows or the error.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "A single SELECT statement"}},
            "required": ["query"],
        },
    },
    {
        "name": "final_answer",
        "description": "Submit the final SQL query that answers the question. Ends the episode.",
        "parameters": {
            "type": "object",
            "properties": {"sql": {"type": "string", "description": "The final SELECT statement"}},
            "required": ["sql"],
        },
    },
]
TOOL_NAMES = [s["name"] for s in TOOL_SCHEMAS]
_SCHEMA_BY_NAME = {s["name"]: s for s in TOOL_SCHEMAS}


def validate_args(name: str, args: object) -> str | None:
    """Return an error message if the call doesn't match the tool's schema, else None."""
    if name not in _SCHEMA_BY_NAME:
        return f"Error: unknown tool {name!r}. Available tools: {', '.join(TOOL_NAMES)}"
    if not isinstance(args, dict):
        return f"Error: args for {name} must be a JSON object"
    params = _SCHEMA_BY_NAME[name]["parameters"]
    for key in params["required"]:
        if key not in args:
            return f"Error: {name} needs argument {key!r}"
    for key, value in args.items():
        if key not in params["properties"]:
            return f"Error: {name} has no argument {key!r}"
        if not isinstance(value, str):
            return f"Error: argument {key!r} of {name} must be a string"
    return None


def _cell(value: object) -> str:
    return "NULL" if value is None else str(value)


def format_result_table(columns: list[str], rows: list[tuple], total: int, truncated: bool) -> str:
    lines = [" | ".join(columns)]
    lines += [" | ".join(_cell(v) for v in row) for row in rows[:RUN_SQL_DISPLAY_ROWS]]
    if len(rows) > RUN_SQL_DISPLAY_ROWS or truncated:
        total_text = f"{total}+" if truncated else str(total)
        lines.append(f"(showing first {RUN_SQL_DISPLAY_ROWS} of {total_text} rows)")
    else:
        lines.append(f"({total} rows)")
    return "\n".join(lines)


def run_tool(db_path: str | Path, name: str, args: dict) -> str:
    """Execute one tool call against the database and return the observation text."""
    error = validate_args(name, args)
    if error:
        return error

    if name == "list_tables":
        return "Tables: " + ", ".join(list_tables(db_path))

    if name == "describe_table":
        text = describe_table(db_path, args["table"])
        if text is None:
            return f"Error: no table named {args['table']!r}. Tables: {', '.join(list_tables(db_path))}"
        return text

    if name == "run_sql":
        r = execute_sql(db_path, args["query"])
        if not r.ok:
            return f"Error ({r.error_type}): {r.error}"
        return format_result_table(r.columns, r.rows, len(r.rows), r.truncated)

    # final_answer: the environment reads the SQL from the call itself; nothing to execute here
    return "Final answer received."
