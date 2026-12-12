"""Tests for tools.py (what the agent can do) and prompts.py (what the model sees)."""

import json
import sqlite3
from pathlib import Path

import pytest

from sqlagent.prompts import SYSTEM_PROMPT_AGENT, SYSTEM_PROMPT_SINGLE, build_messages
from sqlagent.tools import RUN_SQL_DISPLAY_ROWS, TOOL_NAMES, TOOL_SCHEMAS, run_tool


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "shop.sqlite"
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE maker (maker_id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE item (id INTEGER PRIMARY KEY, name TEXT, price REAL,
                           maker_id INT REFERENCES maker(maker_id));
        INSERT INTO maker VALUES (1, 'Acme');
        """
    )
    con.executemany("INSERT INTO item (name, price, maker_id) VALUES (?, ?, 1)",
                    [(f"thing{i}", float(i)) for i in range(30)])
    con.commit()
    con.close()
    return path


# ---------- tool definitions ----------

def test_four_tools_defined():
    assert TOOL_NAMES == ["list_tables", "describe_table", "run_sql", "final_answer"]
    assert [s["name"] for s in TOOL_SCHEMAS] == TOOL_NAMES


def test_schemas_are_json_serializable_with_required_args():
    json.dumps(TOOL_SCHEMAS)
    required = {s["name"]: s["parameters"].get("required", []) for s in TOOL_SCHEMAS}
    assert required == {"list_tables": [], "describe_table": ["table"], "run_sql": ["query"], "final_answer": ["sql"]}


# ---------- running tools ----------

def test_list_tables(db):
    assert run_tool(db, "list_tables", {}) == "Tables: maker, item"


def test_describe_table_shows_columns_samples_and_links(db):
    out = run_tool(db, "describe_table", {"table": "ITEM"})  # case-insensitive
    assert out.startswith("Table item: id (integer, primary key)")
    assert "e.g. (1, 'thing0', 0.0, 1)" in out
    assert "- item.maker_id -> maker.maker_id" in out


def test_describe_unknown_table_is_helpful_error(db):
    out = run_tool(db, "describe_table", {"table": "items"})
    assert out.startswith("Error:") and "maker, item" in out


def test_describe_table_name_injection_is_harmless(db):
    before = db.read_bytes()
    out = run_tool(db, "describe_table", {"table": 'item"); DROP TABLE item; --'})
    assert out.startswith("Error:")
    assert db.read_bytes() == before


def test_run_sql_formats_rows_as_table(db):
    out = run_tool(db, "run_sql", {"query": "SELECT name, price FROM item WHERE price < 2 ORDER BY price"})
    assert out.splitlines() == ["name | price", "thing0 | 0.0", "thing1 | 1.0", "(2 rows)"]


def test_run_sql_shows_only_first_rows_and_says_so(db):
    out = run_tool(db, "run_sql", {"query": "SELECT id FROM item"})
    lines = out.splitlines()
    assert len(lines) == 1 + RUN_SQL_DISPLAY_ROWS + 1  # header + rows + footer
    assert lines[-1] == f"(showing first {RUN_SQL_DISPLAY_ROWS} of 30 rows)"


def test_run_sql_empty_result(db):
    assert run_tool(db, "run_sql", {"query": "SELECT id FROM item WHERE 1 = 0"}).endswith("(0 rows)")


def test_run_sql_error_message_is_shown_to_model(db):
    out = run_tool(db, "run_sql", {"query": "SELECT * FROM items"})
    assert out == "Error (sql_error): no such table: items"


def test_run_sql_still_safe(db):
    before = db.read_bytes()
    out = run_tool(db, "run_sql", {"query": "DELETE FROM item"})
    assert out.startswith("Error (not_select)")
    assert db.read_bytes() == before


def test_final_answer_just_acknowledges(db):
    assert run_tool(db, "final_answer", {"sql": "SELECT 1"}) == "Final answer received."


@pytest.mark.parametrize("name, args", [
    ("drop_everything", {}),
    ("run_sql", {}),                    # missing required arg
    ("run_sql", {"query": 123}),        # wrong type
    ("describe_table", {"tbl": "x"}),   # wrong arg name
])
def test_bad_tool_calls_return_errors_not_exceptions(db, name, args):
    assert run_tool(db, name, args).startswith("Error")


# ---------- prompts ----------

EXAMPLE = {"id": "dev_00000", "db_id": "shop", "question": "How many items are there?",
           "gold_sql": "SELECT count(*) FROM item", "schema_text": "Table item: id (integer, primary key)"}


def test_single_turn_messages():
    msgs = build_messages(EXAMPLE)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"] == SYSTEM_PROMPT_SINGLE
    assert "Table item: id (integer, primary key)" in msgs[1]["content"]
    assert "How many items are there?" in msgs[1]["content"]


def test_prompt_never_leaks_the_gold_answer():
    for mode in ["single", "agent"]:
        text = json.dumps(build_messages(EXAMPLE, mode=mode))
        assert EXAMPLE["gold_sql"] not in text


def test_single_prompt_specifies_exact_output_format():
    assert '{"tool": "final_answer", "args": {"sql": "..."}}' in SYSTEM_PROMPT_SINGLE
    assert "SQLite" in SYSTEM_PROMPT_SINGLE


def test_agent_prompt_lists_every_tool():
    for name in TOOL_NAMES:
        assert name in SYSTEM_PROMPT_AGENT


def test_agent_mode_has_no_schema_in_user_message():
    """In agent mode the model must discover the schema with tools; the first message has only the question."""
    user = build_messages(EXAMPLE, mode="agent")[1]["content"]
    assert "How many items are there?" in user
    assert "Table item" not in user


def test_unknown_mode_rejected():
    with pytest.raises(ValueError):
        build_messages(EXAMPLE, mode="chatty")
