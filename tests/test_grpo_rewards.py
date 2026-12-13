"""Tests for grpo_rewards.py: our reward wrapped in TRL's GRPOTrainer reward-function signature.

TRL (1.19.0, read from source) calls each reward function as
    f(prompts=[...], completions=[...], completion_ids=[...], <every extra dataset column as a list>,
      trainer_state=..., log_extra=..., log_metric=...)
and expects one float (or None) per completion. Several functions are summed AND logged separately.
"""

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from sqlagent.grpo_rewards import SQLRewards, completion_text, to_grpo_row
from sqlagent.rewards import EXECUTES_REWARD, FORMAT_REWARD, MATCH_REWARD, gold_result

GOLD = "SELECT name FROM singer WHERE country = 'FR'"


@pytest.fixture
def spider_dir(tmp_path: Path) -> Path:
    path = tmp_path / "database" / "music" / "music.sqlite"
    path.parent.mkdir(parents=True)
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE singer (id INTEGER PRIMARY KEY, name TEXT, country TEXT, age INT);
        INSERT INTO singer (name, country, age) VALUES ('Joe','NL',52), ('Rose','FR',41), ('Ann','FR',29);
        """
    )
    con.commit()
    con.close()
    gold_result.cache_clear()
    return tmp_path


def call(sql: str) -> str:
    return json.dumps({"tool": "final_answer", "args": {"sql": sql}})


RIGHT = call("SELECT name FROM singer WHERE country = 'FR'")
WRONG = call("SELECT name FROM singer")
BROKEN = call("SELECT nme FROM singer")
FENCED = "```json\n" + RIGHT + "\n```"
JUNK = "I think the answer is Rose."


def run_all(rewards: SQLRewards, completions: list, step: int = 1, **extra) -> dict[str, list]:
    n = len(completions)
    kwargs = dict(
        prompts=["p"] * n,
        completions=completions,
        completion_ids=[[1]] * n,
        db_id=["music"] * n,
        gold_sql=[GOLD] * n,
        trainer_state=SimpleNamespace(global_step=step),
        log_extra=lambda *a, **k: None,
        log_metric=lambda *a, **k: None,
    )
    kwargs.update(extra)
    return {f.__name__: f(**kwargs) for f in rewards.funcs}


# ---------- signature and component values ----------

def test_three_named_functions_in_order(spider_dir):
    names = [f.__name__ for f in SQLRewards(spider_dir).funcs]
    assert names == ["format_reward", "executes_reward", "match_reward"]


def test_components_per_completion(spider_dir):
    out = run_all(SQLRewards(spider_dir), [RIGHT, WRONG, BROKEN, FENCED, JUNK])
    assert out["format_reward"] == [FORMAT_REWARD, FORMAT_REWARD, FORMAT_REWARD, 0.0, 0.0]
    assert out["executes_reward"] == [EXECUTES_REWARD, EXECUTES_REWARD, 0.0, EXECUTES_REWARD, 0.0]
    assert out["match_reward"] == [MATCH_REWARD, 0.0, 0.0, MATCH_REWARD, 0.0]


def test_sum_equals_score_total(spider_dir):
    out = run_all(SQLRewards(spider_dir), [RIGHT, FENCED, WRONG])
    totals = [sum(v) for v in zip(*out.values())]
    assert totals == pytest.approx([1.4, 1.2, 0.4])


def test_one_float_per_completion(spider_dir):
    out = run_all(SQLRewards(spider_dir), [RIGHT] * 8)
    for values in out.values():
        assert len(values) == 8 and all(isinstance(v, float) for v in values)


def test_conversational_completions_accepted(spider_dir):
    convo = [[{"role": "assistant", "content": RIGHT}]]
    assert run_all(SQLRewards(spider_dir), convo)["match_reward"] == [MATCH_REWARD]


def test_completion_text_helper():
    assert completion_text("abc") == "abc"
    assert completion_text([{"role": "assistant", "content": "abc"}]) == "abc"
    assert completion_text(None) == ""


def test_mixed_databases_in_one_batch(spider_dir):
    other = spider_dir / "database" / "zoo" / "zoo.sqlite"
    other.parent.mkdir(parents=True)
    con = sqlite3.connect(other)
    con.executescript("CREATE TABLE animal (name TEXT); INSERT INTO animal VALUES ('cat');")
    con.commit()
    con.close()
    out = run_all(
        SQLRewards(spider_dir),
        [RIGHT, call("SELECT name FROM animal")],
        db_id=["music", "zoo"],
        gold_sql=[GOLD, "SELECT name FROM animal"],
    )
    assert out["match_reward"] == [MATCH_REWARD, MATCH_REWARD]


def test_each_completion_executed_once_per_step(spider_dir, monkeypatch):
    import sqlagent.grpo_rewards as gr

    calls = []
    real = gr.score
    monkeypatch.setattr(gr, "score", lambda *a, **k: calls.append(a) or real(*a, **k))
    run_all(SQLRewards(spider_dir), [RIGHT, WRONG])
    assert len(calls) == 2  # three reward functions share one execution per completion


# ---------- rollout logger ----------

def test_logs_rollouts_on_log_steps_only(spider_dir, tmp_path):
    log = tmp_path / "rollouts.jsonl"
    rewards = SQLRewards(spider_dir, log_path=log, log_every=5, n_log=3, seed=0)
    run_all(rewards, [RIGHT, WRONG, BROKEN, JUNK], step=3)
    assert not log.exists()
    run_all(rewards, [RIGHT, WRONG, BROKEN, JUNK], step=5, question=["q"] * 4)
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(rows) == 3
    assert {"step", "db_id", "question", "gold_sql", "completion", "reason", "total"} <= set(rows[0])
    assert all(r["step"] == 5 for r in rows)


def test_logs_once_per_step_even_with_grad_accumulation(spider_dir, tmp_path):
    log = tmp_path / "rollouts.jsonl"
    rewards = SQLRewards(spider_dir, log_path=log, log_every=5, n_log=2, seed=0)
    for _ in range(3):  # TRL calls reward funcs several times within one optimizer step
        run_all(rewards, [RIGHT, WRONG, JUNK], step=5)
    assert len(log.read_text().splitlines()) == 2


def test_step_zero_logged(spider_dir, tmp_path):
    log = tmp_path / "rollouts.jsonl"
    rewards = SQLRewards(spider_dir, log_path=log, log_every=10, n_log=1)
    run_all(rewards, [RIGHT], step=0)
    assert len(log.read_text().splitlines()) == 1  # see what the model does before any update


# ---------- dataset rows ----------

class FakeTok:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kw):
        assert tokenize is False and add_generation_prompt is True
        body = "|".join(f"{m['role']}:{m['content']}" for m in messages)
        return body + ("|think-off" if kw.get("enable_thinking") is False else "") + "|assistant:"


def test_to_grpo_row_renders_prompt_like_eval_and_keeps_scoring_columns():
    ex = {"id": "train_1", "db_id": "music", "question": "Who is French?", "gold_sql": GOLD,
          "schema_text": "Table singer: name (text)"}
    row = to_grpo_row(ex, FakeTok(), {"enable_thinking": False})
    assert row["prompt"].startswith("system:") and row["prompt"].endswith("|think-off|assistant:")
    assert "Who is French?" in row["prompt"] and GOLD not in row["prompt"]  # never leak the answer
    assert {k: row[k] for k in ("id", "db_id", "question", "gold_sql")} == {
        "id": "train_1", "db_id": "music", "question": "Who is French?", "gold_sql": GOLD}


def test_works_without_trainer_state(spider_dir, tmp_path):
    """Unsloth patches GRPOTrainer; if its copy doesn't pass trainer_state, rewards and logging must still work."""
    log = tmp_path / "rollouts.jsonl"
    rewards = SQLRewards(spider_dir, log_path=log, log_every=2, n_log=1)
    for _ in range(4):  # call count stands in for the step: logs at calls 0 and 2
        out = run_all(rewards, [RIGHT, WRONG], trainer_state=None)
        assert out["match_reward"] == [MATCH_REWARD, 0.0]
    assert len(log.read_text().splitlines()) == 2
    assert rewards._cache == {}  # cleared after every batch, so memory can't grow
