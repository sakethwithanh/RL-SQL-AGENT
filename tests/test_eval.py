"""Tests for eval.py: the examiner. Uses fake models, so no GPU needed."""

import json
import sqlite3
from pathlib import Path

import pytest

from sqlagent.eval import evaluate, save_run
from sqlagent.rewards import gold_result

SPIDER_DIR = Path("data/raw/spider_data")
EVAL_FILE = Path("data/eval_300.jsonl")


@pytest.fixture
def spider(tmp_path: Path) -> Path:
    root = tmp_path / "spider"
    (root / "database" / "music").mkdir(parents=True)
    con = sqlite3.connect(root / "database" / "music" / "music.sqlite")
    con.executescript(
        "CREATE TABLE singer (id INTEGER PRIMARY KEY, name TEXT, country TEXT);"
        "INSERT INTO singer (name, country) VALUES ('Joe','NL'), ('Rose','FR'), ('Ann','FR');"
    )
    con.close()
    gold_result.cache_clear()
    return root


def ex(i: int, gold: str, question: str = "q") -> dict:
    return {"id": f"dev_{i:05d}", "db_id": "music", "question": question, "gold_sql": gold,
            "schema_text": "Table singer: id (integer, primary key), name (text), country (text)"}


EXAMPLES = [
    ex(0, "SELECT count(*) FROM singer"),
    ex(1, "SELECT name FROM singer WHERE country = 'FR'"),
    ex(2, "SELECT name FROM singer WHERE country = 'US'"),  # empty gold result
]


def call(sql: str) -> str:
    return json.dumps({"tool": "final_answer", "args": {"sql": sql}})


def perfect_model(batch):
    """Fake model that 'knows' the answer: reads the question id we smuggle in the user message."""
    return [call(GOLD_BY_Q[msgs[1]["content"].split("Question: ")[1]]) for msgs in batch]


GOLD_BY_Q = {}


@pytest.fixture(autouse=True)
def _gold_lookup():
    GOLD_BY_Q.clear()
    for e in EXAMPLES:
        e["question"] = f"question {e['id']}"
        GOLD_BY_Q[e["question"]] = e["gold_sql"]


# ---------- metrics ----------

def test_perfect_model_scores_100_percent(spider):
    report = evaluate(EXAMPLES, perfect_model, spider)
    s = report.summary
    assert s["n"] == 3
    assert s["execution_accuracy"] == 1.0
    assert s["valid_format"] == 1.0 and s["parsed"] == 1.0 and s["executable"] == 1.0


def test_wrapped_replies_lose_format_not_accuracy(spider):
    wrapped = lambda batch: ["Sure:\n```json\n" + r + "\n```" for r in perfect_model(batch)]  # noqa: E731
    s = evaluate(EXAMPLES, wrapped, spider).summary
    assert s["execution_accuracy"] == 1.0
    assert s["valid_format"] == 0.0 and s["parsed"] == 1.0


def test_garbage_model_scores_zero_and_never_crashes(spider):
    garbage = lambda batch: [None, "lol", "{'bad': json}"][: len(batch)]  # noqa: E731
    s = evaluate(EXAMPLES, garbage, spider, batch_size=3).summary
    assert s["execution_accuracy"] == 0.0 and s["parsed"] == 0.0
    assert s["reasons"] == {"unparseable": 3}


def test_empty_gold_questions_reported_separately(spider):
    s = evaluate(EXAMPLES, perfect_model, spider).summary
    assert s["empty_gold"]["n"] == 1 and s["empty_gold"]["execution_accuracy"] == 1.0
    assert s["non_empty_gold"]["n"] == 2


def test_lazy_empty_answers_are_visible(spider):
    """A model returning nothing 'solves' only the empty-gold question: the split makes that obvious."""
    lazy = lambda batch: [call("SELECT name FROM singer WHERE 1 = 0")] * len(batch)  # noqa: E731
    s = evaluate(EXAMPLES, lazy, spider).summary
    assert s["empty_gold"]["execution_accuracy"] == 1.0
    assert s["non_empty_gold"]["execution_accuracy"] == 0.0


# ---------- batching & bookkeeping ----------

def test_batches_and_order(spider):
    sizes = []

    def counting_model(batch):
        sizes.append(len(batch))
        return perfect_model(batch)

    report = evaluate(EXAMPLES, counting_model, spider, batch_size=2)
    assert sizes == [2, 1]
    assert [r["id"] for r in report.records] == ["dev_00000", "dev_00001", "dev_00002"]


def test_wrong_number_of_replies_raises(spider):
    with pytest.raises(ValueError, match="replies"):
        evaluate(EXAMPLES, lambda batch: ["x"], spider, batch_size=3)


def test_records_hold_everything_needed_to_debug(spider):
    rec = evaluate(EXAMPLES, perfect_model, spider).records[1]
    for key in ["id", "db_id", "question", "gold_sql", "reply", "pred_sql", "strict", "parsed",
                "format", "executes", "match", "reward", "reason", "gold_empty", "sec_per_question"]:
        assert key in rec
    assert rec["pred_sql"] == "SELECT name FROM singer WHERE country = 'FR'"


def test_agent_mode_prompts_have_no_schema(spider):
    seen = []

    def spy(batch):
        seen.extend(batch)
        return ["x"] * len(batch)

    evaluate(EXAMPLES[:1], spy, spider, mode="agent")
    assert "Table singer" not in seen[0][1]["content"]


def test_save_run_writes_records_and_summary(spider, tmp_path):
    report = evaluate(EXAMPLES, perfect_model, spider)
    out = save_run(report, tmp_path / "runs", run_id="20261212-baseline-fake", config={"model": "fake"})
    assert (out / "records.jsonl").read_text().count("\n") == 3
    summary = json.loads((out / "summary.json").read_text())
    assert summary["run_id"] == "20261212-baseline-fake"
    assert summary["config"] == {"model": "fake"}
    assert summary["execution_accuracy"] == 1.0


# ---------- real data, fake perfect model ----------

@pytest.mark.skipif(not (EVAL_FILE.exists() and SPIDER_DIR.exists()), reason="needs Spider + eval_300")
def test_perfect_model_on_real_eval_300():
    from sqlagent.data_prep import read_jsonl
    from sqlagent.prompts import build_messages

    rows = read_jsonl(EVAL_FILE)
    # key on the full prompt: the same question text can appear in two different databases
    by_prompt = {build_messages(r)[1]["content"]: r["gold_sql"] for r in rows}
    assert len(by_prompt) == len(rows)

    def oracle(batch):
        return [call(by_prompt[m[1]["content"]]) for m in batch]

    s = evaluate(rows, oracle, SPIDER_DIR, batch_size=32).summary
    assert s["n"] == 300 and s["execution_accuracy"] == 1.0
    assert s["empty_gold"]["n"] == 13


def test_progress_logging(spider, capsys):
    evaluate(EXAMPLES, perfect_model, spider, batch_size=1, log_every=2)
    out = capsys.readouterr().out
    assert "2/3" in out and "3/3" in out and "ETA" in out
