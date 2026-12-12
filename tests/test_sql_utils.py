"""Tests for normalize_sql: tidy whitespace without ever changing what a query means."""

import pytest

from sqlagent.sql_utils import normalize_sql


@pytest.mark.parametrize(
    "raw, clean",
    [
        # collapse runs of spaces outside quotes
        ("SELECT name FROM t WHERE a  =  b", "SELECT name FROM t WHERE a = b"),
        # tabs and newlines become single spaces
        ("SELECT a\n\tFROM t", "SELECT a FROM t"),
        # strip outer whitespace
        ("   SELECT 1   ", "SELECT 1"),
        # trailing semicolon(s) removed
        ("SELECT 1;", "SELECT 1"),
        ("SELECT 1 ;  ", "SELECT 1"),
        ("SELECT 1;;", "SELECT 1"),
        # case is untouched
        ("select Name from T", "select Name from T"),
    ],
)
def test_normalizes_formatting(raw, clean):
    assert normalize_sql(raw) == clean


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM t WHERE city = 'New  York'",        # single-quoted string
        'SELECT * FROM t WHERE city = "New  York"',        # double-quoted (Spider uses these for strings too)
        "SELECT `my  col` FROM t",                          # backtick identifier
        "SELECT * FROM t WHERE s = 'it''s  here'",          # escaped quote inside a string
        "SELECT * FROM t WHERE s = 'a;'",                   # semicolon inside a string
    ],
)
def test_never_touches_text_inside_quotes(sql):
    assert normalize_sql(sql) == sql


def test_cleans_outside_while_keeping_inside():
    assert normalize_sql("SELECT  *  FROM t WHERE c = 'x  y'  ;") == "SELECT * FROM t WHERE c = 'x  y'"


def test_idempotent():
    once = normalize_sql("SELECT  a ,  b  FROM t WHERE x = 'p  q' ;")
    assert normalize_sql(once) == once


def test_unterminated_quote_does_not_crash():
    # malformed SQL (e.g. from a model) must not raise; text after the open quote is kept as-is
    assert normalize_sql("SELECT  'abc  def") == "SELECT 'abc  def"


def test_empty():
    assert normalize_sql("") == ""
    assert normalize_sql("  ;  ") == ""
