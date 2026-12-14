"""Tests for sft_data.py: split train into an SFT pile and a disjoint GRPO pool."""

import json
from pathlib import Path

import pytest

from sqlagent.parsing import parse_tool_call
from sqlagent.prompts import SYSTEM_PROMPT_SINGLE
from sqlagent.sft_data import all_sft_examples, assistant_reply, build_splits, to_sft_example


def row(i, db="a", gold="SELECT 1"):
    return {"id": f"train_{i:05d}", "db_id": db, "question": f"q{i}", "gold_sql": gold, "schema_text": "Table t: x"}


def prof(i, ok=True, n_rows=1):
    return {"id": f"train_{i:05d}", "ok": ok, "n_rows": n_rows if ok else None, "truncated": False}


# ---------- one SFT example ----------

def test_assistant_reply_is_strict_tool_call_with_the_gold_sql():
    sql = "SELECT name FROM t WHERE c = \"x\" AND d = 'it''s'"
    reply = assistant_reply(sql)
    p = parse_tool_call(reply)
    assert p.ok and p.strict and p.tool == "final_answer"
    assert p.args["sql"] == sql
    assert not reply.startswith("```") and not reply.rstrip().endswith(".")


def test_sft_example_is_exam_prompt_plus_answer():
    ex = to_sft_example(row(0, gold="SELECT count(*) FROM t"))
    roles = [m["role"] for m in ex["messages"]]
    assert roles == ["system", "user", "assistant"]
    assert ex["messages"][0]["content"] == SYSTEM_PROMPT_SINGLE          # identical to eval
    assert "Question: q0" in ex["messages"][1]["content"]
    assert json.loads(ex["messages"][2]["content"])["args"]["sql"] == "SELECT count(*) FROM t"
    assert ex["id"] == "train_00000" and ex["db_id"] == "a"


# ---------- splitting ----------

@pytest.fixture
def data():
    rows = [row(i, db="a" if i < 60 else "b") for i in range(100)]
    profile = {r["id"]: prof(int(r["id"][-5:])) for r in rows}
    profile["train_00001"] = prof(1, ok=False)          # broken gold
    profile["train_00002"] = prof(2, n_rows=0)           # empty gold
    profile["train_00003"] = prof(3, n_rows=50_000)      # huge gold
    return rows, profile


def test_broken_golds_never_used(data):
    rows, profile = data
    sft, grpo = build_splits(rows, profile, n_sft=40, seed=7)
    used = {e["id"] for e in sft} | {r["id"] for r in grpo}
    assert "train_00001" not in used


def test_sft_and_grpo_are_disjoint(data):
    rows, profile = data
    sft, grpo = build_splits(rows, profile, n_sft=40, seed=7)
    assert not ({e["id"] for e in sft} & {r["id"] for r in grpo})


def test_grpo_pool_excludes_empty_and_huge_golds(data):
    rows, profile = data
    _, grpo = build_splits(rows, profile, n_sft=10, seed=7)
    ids = {r["id"] for r in grpo}
    assert "train_00002" not in ids and "train_00003" not in ids


def test_sft_size_stratified_and_deterministic(data):
    rows, profile = data
    a, _ = build_splits(rows, profile, n_sft=40, seed=7)
    b, _ = build_splits(rows, profile, n_sft=40, seed=7)
    assert len(a) == 40
    assert [e["id"] for e in a] == [e["id"] for e in b]
    assert sum(e["db_id"] == "a" for e in a) == 24   # 60% of DB "a" in the source → 60% of 40


def test_everything_eligible_ends_up_somewhere(data):
    rows, profile = data
    sft, grpo = build_splits(rows, profile, n_sft=40, seed=7)
    # 100 rows − 1 broken = 99 usable; GRPO also drops the 2 (empty, huge) not picked for SFT
    picked_bad = {e["id"] for e in sft} & {"train_00002", "train_00003"}
    assert len(sft) + len(grpo) == 99 - (2 - len(picked_bad))


# ---------- real data ----------

TRAIN = Path("data/train.jsonl")
PROFILE = Path("data/gold_profile.jsonl")


@pytest.mark.skipif(not (TRAIN.exists() and PROFILE.exists()), reason="needs data + gold profile")
def test_real_split_sizes_and_sft_answers_score_full_marks():
    from sqlagent.data_prep import db_path, read_jsonl
    from sqlagent.rewards import MAX_REWARD, score

    rows = read_jsonl(TRAIN)
    profile = {p["id"]: p for p in read_jsonl(PROFILE)}
    sft, grpo = build_splits(rows, profile, n_sft=2000, seed=7)
    assert len(sft) == 2000
    assert 5000 < len(grpo) < 5600
    assert len({e["db_id"] for e in sft}) >= 140              # nearly every train DB represented
    for e in sft[:200]:                                         # the answers we teach must be perfect
        reply = e["messages"][2]["content"]
        gold = json.loads(reply)["args"]["sql"]
        r = score(reply, db_path(Path("data/raw/spider_data"), e["db_id"]), gold)
        assert r.total == pytest.approx(MAX_REWARD), e["id"]


def test_all_sft_examples_keeps_every_working_gold_including_empty_ones():
    rows = [row(i) for i in range(5)]
    profile = {p["id"]: p for p in [prof(0), prof(1, ok=False), prof(2, n_rows=0), prof(3, n_rows=50_000), prof(4)]}
    out = all_sft_examples(rows, profile)
    assert [e["id"] for e in out] == ["train_00000", "train_00002", "train_00003", "train_00004"]
    assert out[0]["messages"][-1]["role"] == "assistant"
