"""Tests for data_prep.py: raw Spider JSON → clean JSONL examples."""

import json
import sqlite3
from pathlib import Path

import pytest

from sqlagent.data_prep import FIELDS, build_examples, read_jsonl, write_jsonl

SPIDER_DIR = Path("data/raw/spider_data")


@pytest.fixture
def fake_spider(tmp_path: Path) -> Path:
    """A miniature Spider folder: two databases, raw train/dev JSON files."""
    root = tmp_path / "spider_data"
    for db_id, ddl in {
        "shop": "CREATE TABLE item (id INTEGER PRIMARY KEY, name TEXT);",
        "school": "CREATE TABLE student (sid INTEGER PRIMARY KEY, age INT);",
    }.items():
        (root / "database" / db_id).mkdir(parents=True)
        con = sqlite3.connect(root / "database" / db_id / f"{db_id}.sqlite")
        con.executescript(ddl)
        con.close()

    def raw(db_id, q, sql):
        # Spider rows carry many extra fields; we must ignore them.
        return {"db_id": db_id, "question": q, "query": sql, "query_toks": ["..."], "sql": {"tree": 1}}

    (root / "train_spider.json").write_text(json.dumps([
        raw("shop", "How many items?", "SELECT count(*) FROM item"),
        raw("school", "Oldest student age?", "SELECT max(age) FROM student"),
    ]))
    (root / "train_others.json").write_text(json.dumps([
        raw("shop", "List item names.", "SELECT  name  FROM item WHERE name = 'a  b' ;"),
    ]))
    (root / "dev.json").write_text(json.dumps([
        raw("school", "Café students?", "SELECT count(*) FROM student"),
    ]))
    return root


def test_train_combines_both_files_in_order(fake_spider):
    rows = build_examples(fake_spider, "train")
    assert [r["question"] for r in rows] == ["How many items?", "Oldest student age?", "List item names."]


def test_every_row_has_exactly_the_five_fields(fake_spider):
    for row in build_examples(fake_spider, "train") + build_examples(fake_spider, "dev"):
        assert list(row) == FIELDS


def test_ids_are_unique_and_stable(fake_spider):
    first = [r["id"] for r in build_examples(fake_spider, "train")]
    second = [r["id"] for r in build_examples(fake_spider, "train")]
    assert first == second == ["train_00000", "train_00001", "train_00002"]
    assert build_examples(fake_spider, "dev")[0]["id"] == "dev_00000"


def test_gold_sql_and_schema_filled(fake_spider):
    row = build_examples(fake_spider, "train")[0]
    assert row["gold_sql"] == "SELECT count(*) FROM item"
    assert row["schema_text"].startswith("Table item:")


def test_gold_sql_is_normalized_but_quoted_text_kept(fake_spider):
    row = build_examples(fake_spider, "train")[2]
    assert row["gold_sql"] == "SELECT name FROM item WHERE name = 'a  b'"


def test_same_database_gives_same_schema_text(fake_spider):
    rows = build_examples(fake_spider, "train")
    shop_rows = [r for r in rows if r["db_id"] == "shop"]
    assert shop_rows[0]["schema_text"] == shop_rows[1]["schema_text"]


def test_unknown_split_rejected(fake_spider):
    with pytest.raises(ValueError):
        build_examples(fake_spider, "test_set_typo")


def test_missing_database_raises(fake_spider):
    data = json.loads((fake_spider / "dev.json").read_text())
    data.append({"db_id": "ghost", "question": "?", "query": "SELECT 1"})
    (fake_spider / "dev.json").write_text(json.dumps(data))
    with pytest.raises(FileNotFoundError):
        build_examples(fake_spider, "dev")


def test_jsonl_round_trip_keeps_unicode(fake_spider, tmp_path):
    rows = build_examples(fake_spider, "dev")
    out = tmp_path / "dev.jsonl"
    write_jsonl(out, rows)
    assert len(out.read_text(encoding="utf-8").splitlines()) == 1
    assert "Café" in out.read_text(encoding="utf-8")  # not escaped as é
    assert read_jsonl(out) == rows


# ---- Real Spider (skipped if not downloaded) ----

needs_spider = pytest.mark.skipif(not SPIDER_DIR.exists(), reason="Spider not downloaded")


@needs_spider
def test_real_counts():
    assert len(build_examples(SPIDER_DIR, "train")) == 8659
    assert len(build_examples(SPIDER_DIR, "dev")) == 1034


@needs_spider
def test_real_train_and_dev_databases_do_not_overlap():
    train_dbs = {r["db_id"] for r in build_examples(SPIDER_DIR, "train")}
    dev_dbs = {r["db_id"] for r in build_examples(SPIDER_DIR, "dev")}
    assert train_dbs and dev_dbs and not (train_dbs & dev_dbs)


# ---- eval subset (Task 1.5) ----

from collections import Counter  # noqa: E402

from sqlagent.data_prep import make_eval_subset  # noqa: E402


def _fake_rows():
    # 3 databases with uneven sizes: 60 / 30 / 10 questions
    rows = []
    for db, n in [("big", 60), ("mid", 30), ("small", 10)]:
        for _ in range(n):
            rows.append({"id": f"dev_{len(rows):05d}", "db_id": db})  # unique, increasing ids
    return rows


def test_subset_has_requested_size_and_no_duplicates():
    sub = make_eval_subset(_fake_rows(), n=20, seed=0)
    assert len(sub) == 20
    assert len({r["id"] for r in sub}) == 20


def test_subset_is_part_of_input_and_sorted_by_id():
    rows = _fake_rows()
    sub = make_eval_subset(rows, n=20, seed=0)
    assert all(r in rows for r in sub)
    assert [r["id"] for r in sub] == sorted(r["id"] for r in sub)


def test_subset_is_proportional_per_database():
    counts = Counter(r["db_id"] for r in make_eval_subset(_fake_rows(), n=20, seed=0))
    assert counts == {"big": 12, "mid": 6, "small": 2}  # 60% / 30% / 10% of 20


def test_same_seed_same_subset_different_seed_different_subset():
    rows = _fake_rows()
    a = [r["id"] for r in make_eval_subset(rows, n=20, seed=42)]
    b = [r["id"] for r in make_eval_subset(rows, n=20, seed=42)]
    c = [r["id"] for r in make_eval_subset(rows, n=20, seed=7)]
    assert a == b
    assert a != c


def test_every_database_gets_at_least_one_question():
    rows = _fake_rows() + [{"id": "dev_99999", "db_id": "tiny"}]  # 1 of 101 questions
    counts = Counter(r["db_id"] for r in make_eval_subset(rows, n=10, seed=0))
    assert counts["tiny"] == 1
    assert sum(counts.values()) == 10


def test_subset_larger_than_data_rejected():
    with pytest.raises(ValueError):
        make_eval_subset(_fake_rows(), n=101, seed=0)


@needs_spider
def test_real_eval_300_covers_all_dev_databases():
    sub = make_eval_subset(build_examples(SPIDER_DIR, "dev"), n=300, seed=42)
    assert len(sub) == 300
    assert len({r["db_id"] for r in sub}) == 20


EVAL_FILE = Path("data/eval_300.jsonl")


@pytest.mark.skipif(not (SPIDER_DIR.exists() and EVAL_FILE.exists()), reason="needs Spider + committed eval file")
def test_committed_eval_300_matches_regeneration():
    """The 'sealed paper' on disk must equal what the code produces; guards against silent drift."""
    assert read_jsonl(EVAL_FILE) == make_eval_subset(build_examples(SPIDER_DIR, "dev"), n=300, seed=42)


def test_scorable_drops_broken_and_oversized_golds():
    from sqlagent.data_prep import scorable
    rows = [{"id": "a"}, {"id": "b"}, {"id": "c"}, {"id": "d"}]
    profile = {
        "a": {"ok": True, "truncated": False, "n_rows": 5},
        "b": {"ok": False, "truncated": False, "n_rows": 0},
        "c": {"ok": True, "truncated": False, "n_rows": 20_662},   # over the scorer's 10,000 cap
        "d": {"ok": True, "truncated": True, "n_rows": 1_000_000},
    }
    assert [r["id"] for r in scorable(rows, profile)] == ["a"]
    assert [r["id"] for r in scorable(rows, profile, max_rows=30_000)] == ["a", "c"]
