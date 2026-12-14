import json
import sqlite3
from pathlib import Path

import pytest

from sqlagent.agent import answer, initial_state
from sqlagent.prompts import SYSTEM_PROMPT_SINGLE


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "shop.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE item (id INTEGER PRIMARY KEY, name TEXT, price REAL)")
    con.executemany("INSERT INTO item VALUES (?, ?, ?)", [(1, "pen", 2.0), (2, "book", 12.5)])
    con.commit()
    con.close()
    return path


def call(sql: str) -> str:
    return json.dumps({"tool": "final_answer", "args": {"sql": sql}})


class FakeModel:
    """Returns scripted replies in order and records the messages it was shown."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def __call__(self, messages):
        self.seen.append([dict(m) for m in messages])
        return self.replies.pop(0)


def test_prompt_is_the_training_prompt(db):
    s = initial_state(db, "How many items?")
    assert s["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT_SINGLE}
    assert "item" in s["messages"][1]["content"] and "How many items?" in s["messages"][1]["content"]


def test_good_answer_first_try(db):
    model = FakeModel([call("SELECT name FROM item ORDER BY price DESC")])
    out = answer(model, db, "Items by price?")
    assert out["sql"] == "SELECT name FROM item ORDER BY price DESC"
    assert out["columns"] == ["name"] and out["rows"] == [("book",), ("pen",)]
    assert out["error"] is None and out["turn"] == 1
    assert [s["kind"] for s in out["steps"]] == ["model", "sql_ok"]


def test_sql_error_is_shown_to_model_and_retried(db):
    model = FakeModel([call("SELECT nme FROM item"), call("SELECT name FROM item")])
    out = answer(model, db, "Item names?")
    assert out["rows"] == [("pen",), ("book",)] and out["turn"] == 2
    assert [s["kind"] for s in out["steps"]] == ["model", "sql_error", "model", "sql_ok"]
    retry_msgs = model.seen[1]
    assert retry_msgs[-2] == {"role": "assistant", "content": call("SELECT nme FROM item")}
    assert "no such column" in retry_msgs[-1]["content"]


def test_unparseable_reply_is_retried(db):
    model = FakeModel(["I think the answer is pens", call("SELECT count(*) FROM item")])
    out = answer(model, db, "How many items?")
    assert out["rows"] == [(2,)]
    assert out["steps"][1]["kind"] == "parse_error"
    assert "not a valid final_answer call" in model.seen[1][-1]["content"]


def test_stops_after_max_turns(db):
    model = FakeModel([call("SELECT x FROM nope")] * 5)
    out = answer(model, db, "?", max_turns=3)
    assert out["turn"] == 3 and out["error"] and out["rows"] == []
    assert len(model.seen) == 3


def test_write_queries_are_refused_not_run(db):
    model = FakeModel([call("DELETE FROM item")] * 2)
    out = answer(model, db, "?", max_turns=2)
    assert out["error"] and out["rows"] == []
    con = sqlite3.connect(db)
    assert con.execute("SELECT count(*) FROM item").fetchone() == (2,)
