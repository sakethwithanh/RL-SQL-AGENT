"""Convert raw Spider JSON into clean JSONL files, one example per line.

Output row:
    {"id": "dev_00000", "db_id": "...", "question": "...", "gold_sql": "...", "schema_text": "..."}

Usage:
    uv run python -m sqlagent.data_prep            # writes data/train.jsonl, data/dev.jsonl, data/eval_300.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from sqlagent.schema import schema_text
from sqlagent.sql_utils import normalize_sql

FIELDS = ["id", "db_id", "question", "gold_sql", "schema_text"]

# Official Spider training set = train_spider + train_others (see Spider README).
SPLIT_FILES = {
    "train": ["train_spider.json", "train_others.json"],
    "dev": ["dev.json"],
}

EVAL_SIZE = 300
EVAL_SEED = 42

DEFAULT_SPIDER_DIR = Path("data/raw/spider_data")
DEFAULT_OUT_DIR = Path("data")


def db_path(spider_dir: Path, db_id: str) -> Path:
    return spider_dir / "database" / db_id / f"{db_id}.sqlite"


def build_examples(spider_dir: str | Path, split: str) -> list[dict]:
    """Load one split and return clean rows with exactly FIELDS, in file order."""
    if split not in SPLIT_FILES:
        raise ValueError(f"unknown split {split!r}; expected one of {sorted(SPLIT_FILES)}")
    spider_dir = Path(spider_dir)

    raw_rows: list[dict] = []
    for name in SPLIT_FILES[split]:
        raw_rows.extend(json.loads((spider_dir / name).read_text(encoding="utf-8")))

    schema_cache: dict[str, str] = {}  # many questions share a DB: build each schema once
    rows = []
    for i, raw in enumerate(raw_rows):
        db_id = raw["db_id"]
        if db_id not in schema_cache:
            schema_cache[db_id] = schema_text(db_path(spider_dir, db_id))
        rows.append({
            "id": f"{split}_{i:05d}",
            "db_id": db_id,
            "question": raw["question"],
            # whitespace tidied outside quotes only; verified to give identical results on all of Spider
            "gold_sql": normalize_sql(raw["query"]),
            "schema_text": schema_cache[db_id],
        })
    return rows


def make_eval_subset(rows: list[dict], n: int = EVAL_SIZE, seed: int = EVAL_SEED) -> list[dict]:
    """Pick n rows, stratified by db_id: each database gets its proportional share
    (like chapter-wise weightage in a board paper), at least 1 question each if possible.
    Random within each database, fixed by `seed`. Returned sorted by id.
    """
    if n > len(rows):
        raise ValueError(f"asked for {n} rows but only {len(rows)} available")

    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["db_id"], []).append(row)
    dbs = sorted(groups)

    # Largest-remainder method: floor of the exact share, then hand out leftovers
    # to the databases with the biggest fractional parts.
    exact = {db: n * len(groups[db]) / len(rows) for db in dbs}
    quota = {db: int(exact[db]) for db in dbs}
    if n >= len(dbs):  # guarantee every database appears at least once
        for db in dbs:
            quota[db] = max(quota[db], 1)
    leftover = n - sum(quota.values())
    by_remainder = sorted(dbs, key=lambda db: (exact[db] - quota[db], db), reverse=True)
    for db in by_remainder[:max(leftover, 0)]:
        quota[db] += 1
    while leftover < 0:  # min-1 bumps overshot: take back from the largest quotas
        db = max(dbs, key=lambda d: (quota[d], d))
        quota[db] -= 1
        leftover += 1

    rng = random.Random(seed)
    picked = [row for db in dbs for row in rng.sample(groups[db], quota[db])]
    return sorted(picked, key=lambda r: r["id"])


def scorable(rows: list[dict], profile: dict[str, dict], max_rows: int | None = None) -> list[dict]:
    """Rows whose gold SQL the scorer can grade: it runs, and its result fits the scorer's row cap.

    profile: {id: gold_profile record} from gold_check (which uses a much larger row cap).
    """
    from sqlagent.db import DEFAULT_MAX_ROWS

    cap = DEFAULT_MAX_ROWS if max_rows is None else max_rows
    return [r for r in rows if profile[r["id"]]["ok"] and not profile[r["id"]]["truncated"]
            and profile[r["id"]]["n_rows"] <= cap]


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clean Spider JSONL files.")
    parser.add_argument("--spider-dir", type=Path, default=DEFAULT_SPIDER_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    for split in SPLIT_FILES:
        rows = build_examples(args.spider_dir, split)
        out = args.out_dir / f"{split}.jsonl"
        write_jsonl(out, rows)
        n_dbs = len({r["db_id"] for r in rows})
        print(f"{split}: {len(rows)} examples, {n_dbs} databases -> {out}")
        if split == "dev":
            subset = make_eval_subset(rows)
            eval_out = args.out_dir / f"eval_{EVAL_SIZE}.jsonl"
            write_jsonl(eval_out, subset)
            print(f"eval: {len(subset)} examples, {len({r['db_id'] for r in subset})} databases "
                  f"(stratified, seed={EVAL_SEED}) -> {eval_out}")


if __name__ == "__main__":
    main()
