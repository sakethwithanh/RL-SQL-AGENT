"""Tests for parsing.py: model text → tool call.

Two separate questions:
- ok:     did we find a well-formed tool call anywhere in the text? (lenient)
- strict: was the reply EXACTLY one JSON tool call and nothing else? (earns the format reward)
Malformed JSON is never repaired. With several calls, only the first counts (no hedging).
"""

import time

import pytest

from sqlagent.parsing import extract_final_sql, parse_tool_call

CALL = '{"tool": "final_answer", "args": {"sql": "SELECT count(*) FROM singer"}}'


# ---------- clean output ----------

def test_exact_json_is_ok_and_strict():
    p = parse_tool_call(CALL)
    assert p.ok and p.strict
    assert p.tool == "final_answer"
    assert p.args == {"sql": "SELECT count(*) FROM singer"}
    assert p.n_calls == 1 and p.error is None


def test_surrounding_whitespace_still_strict():
    assert parse_tool_call(f"\n  {CALL}  \n").strict


# ---------- wrapped output: accepted but not strict ----------

@pytest.mark.parametrize("text", [
    f"```json\n{CALL}\n```",
    f"```\n{CALL}\n```",
    f"Sure! Here is the query:\n{CALL}",
    f"{CALL}\nThis counts all singers.",
    f"<tool_call>\n{CALL}\n</tool_call>",
    f"[{CALL}]",                                   # wrapped in a JSON list
])
def test_wrapped_call_is_ok_but_not_strict(text):
    p = parse_tool_call(text)
    assert p.ok and not p.strict
    assert p.args["sql"] == "SELECT count(*) FROM singer"


# ---------- malformed: never repaired ----------

@pytest.mark.parametrize("text", [
    '{"tool": "final_answer", "args": {"sql": "SELECT 1",}}',     # trailing comma
    "{'tool': 'final_answer', 'args': {'sql': 'SELECT 1'}}",       # single quotes
    '{"tool": "final_answer", "args": {"sql": "SELECT 1"}',        # cut off
    "SELECT count(*) FROM singer",                                 # bare SQL, no JSON
    "",
    "I don't know.",
])
def test_malformed_or_missing_json_is_not_ok(text):
    p = parse_tool_call(text)
    assert not p.ok and not p.strict
    assert p.error


@pytest.mark.parametrize("text, why", [
    ('{"name": "final_answer", "arguments": {"sql": "SELECT 1"}}', "no 'tool' key"),
    ('{"tool": 5, "args": {}}', "tool not a string"),
    ('{"tool": "final_answer", "args": "SELECT 1"}', "args not an object"),
    ('{"tool": "final_answer"}', "args missing"),
])
def test_wrong_shape_is_not_ok(text, why):
    assert not parse_tool_call(text).ok, why


# ---------- tricky but valid ----------

def test_braces_and_quotes_inside_sql_string():
    text = '{"tool": "final_answer", "args": {"sql": "SELECT \'{\' || name || \\"}\\" FROM t"}}'
    p = parse_tool_call(text)
    assert p.ok and p.strict
    assert p.args["sql"] == "SELECT '{' || name || \"}\" FROM t"


def test_unicode_kept():
    p = parse_tool_call('{"tool": "final_answer", "args": {"sql": "SELECT * FROM t WHERE c = \'Café\'"}}')
    assert p.ok and "Café" in p.args["sql"]


def test_non_tool_json_before_the_call_is_skipped():
    p = parse_tool_call('Thinking: {"step": 1}\n' + CALL)
    assert p.ok and p.tool == "final_answer" and not p.strict


def test_unknown_tool_name_still_parses():
    """Parsing is about syntax; whether the tool exists is checked by the tool runner / reward."""
    p = parse_tool_call('{"tool": "drop_database", "args": {}}')
    assert p.ok and p.tool == "drop_database"


# ---------- anti-hedging ----------

def test_multiple_calls_first_one_wins_and_not_strict():
    second = '{"tool": "final_answer", "args": {"sql": "SELECT 2"}}'
    p = parse_tool_call(CALL + "\n" + second)
    assert p.ok and not p.strict
    assert p.n_calls == 2
    assert p.args["sql"] == "SELECT count(*) FROM singer"


# ---------- robustness ----------

def test_pathological_input_is_fast():
    start = time.monotonic()
    p = parse_tool_call("{" * 50_000 + '"x"')
    assert not p.ok
    assert time.monotonic() - start < 1.0


@pytest.mark.parametrize("bad", [None, 123, b"bytes"])
def test_non_string_input_is_not_ok(bad):
    assert not parse_tool_call(bad).ok


# ---------- extract_final_sql ----------

def test_extract_final_sql():
    assert extract_final_sql(CALL) == "SELECT count(*) FROM singer"
    assert extract_final_sql('{"tool": "run_sql", "args": {"query": "SELECT 1"}}') is None
    assert extract_final_sql('{"tool": "final_answer", "args": {"sql": 5}}') is None
    assert extract_final_sql('{"tool": "final_answer", "args": {}}') is None
    assert extract_final_sql("garbage") is None
