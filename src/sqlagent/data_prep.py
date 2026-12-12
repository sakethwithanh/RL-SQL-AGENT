"""Convert raw Spider JSON into clean JSONL files, one example per line.

Output row:
    {"id": "dev_00000", "db_id": "...", "question": "...", "gold_sql": "...", "schema_text": "..."}

Usage:
    uv run python -m sqlagent.data_prep            # writes data/train.jsonl and data/dev.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sqlagent.schema import schema_text
from sqlagent.sql_utils import normalize_sql

FIELDS = ["id", "db_id", "question", "gold_sql", "schema_text"]

# Official Spider training set = train_spider + train_others (see Spider README).
SPLIT_FILES = {
    "train": ["train_spider.json", "train_others.json"],
    "dev": ["dev.json"],
}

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


if __name__ == "__main__":
    main()
