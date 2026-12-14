"""Split Spider train into an SFT pile and a disjoint GRPO pool.

SFT pile  (default 2,000, stratified by database): full conversations whose last message is the
          perfect answer, exactly in our strict format. Teaches the FORMAT.
GRPO pool (the rest): questions the model has NOT memorised, with a usable gold result
          (not broken, not empty, ≤ 10,000 rows; see Task 2.3). Teaches CORRECTNESS.

Why disjoint: if GRPO practised on questions SFT memorised, all 8 answers would be identical and
correct → zero advantage → nothing learned.

Usage (needs data/train.jsonl and data/gold_profile.jsonl from `python -m sqlagent.gold_check`):
    uv run python -m sqlagent.sft_data
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sqlagent.data_prep import make_eval_subset, read_jsonl, write_jsonl
from sqlagent.db import DEFAULT_MAX_ROWS
from sqlagent.prompts import build_messages

SFT_SIZE = 2000
SFT_SEED = 7


def assistant_reply(sql: str) -> str:
    """The perfect reply: exactly one JSON tool call, no fences, no extra text."""
    return json.dumps({"tool": "final_answer", "args": {"sql": sql}}, ensure_ascii=False)


def to_sft_example(row: dict) -> dict:
    messages = build_messages(row, mode="single") + [{"role": "assistant", "content": assistant_reply(row["gold_sql"])}]
    return {"id": row["id"], "db_id": row["db_id"], "messages": messages}


def _grpo_usable(p: dict) -> bool:
    return p["ok"] and not p["truncated"] and 0 < p["n_rows"] <= DEFAULT_MAX_ROWS


def build_splits(rows: list[dict], profile: dict[str, dict], n_sft: int = SFT_SIZE,
                 seed: int = SFT_SEED) -> tuple[list[dict], list[dict]]:
    """Return (sft_examples, grpo_rows). Broken golds are dropped from both."""
    usable = [r for r in rows if profile[r["id"]]["ok"]]
    sft_rows = make_eval_subset(usable, n=n_sft, seed=seed)  # stratified by database
    sft_ids = {r["id"] for r in sft_rows}
    grpo_rows = [r for r in usable if r["id"] not in sft_ids and _grpo_usable(profile[r["id"]])]
    return [to_sft_example(r) for r in sft_rows], grpo_rows


def all_sft_examples(rows: list[dict], profile: dict[str, dict]) -> list[dict]:
    """Every train question with a working answer key, as SFT conversations.

    Used only by the SFT-only control experiment (Task 6.9: "traditional training on all data"),
    not by the main recipe.
    """
    return [to_sft_example(r) for r in rows if profile[r["id"]]["ok"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SFT examples and the GRPO question pool.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--n-sft", type=int, default=SFT_SIZE)
    parser.add_argument("--seed", type=int, default=SFT_SEED)
    args = parser.parse_args()

    profile_path = args.data_dir / "gold_profile.jsonl"
    if not profile_path.exists():
        raise SystemExit(f"{profile_path} missing: run `python -m sqlagent.gold_check` first")
    rows = read_jsonl(args.data_dir / "train.jsonl")
    profile = {p["id"]: p for p in read_jsonl(profile_path)}

    sft, grpo = build_splits(rows, profile, n_sft=args.n_sft, seed=args.seed)
    write_jsonl(args.data_dir / "sft_train.jsonl", sft)
    write_jsonl(args.data_dir / "grpo_pool.jsonl", grpo)

    chars = sorted(sum(len(m["content"]) for m in e["messages"]) for e in sft)
    print(f"SFT:  {len(sft)} examples, {len({e['db_id'] for e in sft})} databases, "
          f"~{chars[len(chars) // 2] // 4} tokens median, ~{chars[-1] // 4} max -> {args.data_dir / 'sft_train.jsonl'}")
    print(f"GRPO: {len(grpo)} questions, {len({r['db_id'] for r in grpo})} databases -> {args.data_dir / 'grpo_pool.jsonl'}")


if __name__ == "__main__":
    main()
