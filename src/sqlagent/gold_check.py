"""Run every gold (answer-key) query through the safe executor and profile it.

Finds gold queries that are broken, slow, huge or empty, because any of these make a
question unscorable or easy to game. Results are written to data/gold_profile.jsonl
(one row per example) so later stages can filter on them.

Usage:
    uv run python -m sqlagent.gold_check
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from sqlagent.data_prep import DEFAULT_OUT_DIR, DEFAULT_SPIDER_DIR, db_path, read_jsonl, write_jsonl
from sqlagent.db import execute_sql

PROFILE_TIMEOUT_S = 30.0     # generous: we want each query's TRUE cost
PROFILE_MAX_ROWS = 1_000_000


def profile_gold(rows: list[dict], spider_dir: str | Path,
                 timeout_s: float = PROFILE_TIMEOUT_S, max_rows: int = PROFILE_MAX_ROWS) -> list[dict]:
    out = []
    for row in rows:
        r = execute_sql(db_path(Path(spider_dir), row["db_id"]), row["gold_sql"],
                        timeout_s=timeout_s, max_rows=max_rows)
        out.append({
            "id": row["id"],
            "db_id": row["db_id"],
            "ok": r.ok,
            "error_type": r.error_type,
            "error": r.error,
            "n_rows": len(r.rows) if r.ok else None,
            "truncated": r.truncated,
            "elapsed_s": round(r.elapsed_s, 4),
        })
    return out


def summarize(profile: list[dict]) -> dict:
    ok = [p for p in profile if p["ok"]]
    times = sorted(p["elapsed_s"] for p in profile)
    sizes = sorted(p["n_rows"] for p in ok)

    def pct(values, q):
        return values[min(len(values) - 1, int(q * len(values)))] if values else None

    return {
        "total": len(profile),
        "ok": len(ok),
        "errors": dict(Counter(p["error_type"] for p in profile if not p["ok"])),
        "empty_results": sum(1 for p in ok if p["n_rows"] == 0),
        "over_2s": sum(1 for t in times if t > 2.0),
        "time_p50_s": pct(times, 0.50), "time_p99_s": pct(times, 0.99), "time_max_s": times[-1] if times else None,
        "rows_p50": pct(sizes, 0.50), "rows_p99": pct(sizes, 0.99), "rows_max": sizes[-1] if sizes else None,
        "over_10k_rows": sum(1 for s in sizes if s > 10_000),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile every gold query.")
    parser.add_argument("--spider-dir", type=Path, default=DEFAULT_SPIDER_DIR)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    all_profiles = []
    for split in ["train", "dev", "eval_300"]:
        rows = read_jsonl(args.data_dir / f"{split}.jsonl")
        profile = profile_gold(rows, args.spider_dir)
        print(f"\n== {split} ==")
        for k, v in summarize(profile).items():
            print(f"  {k:15s} {v}")
        for p in profile:
            if not p["ok"]:
                print(f"  ✗ {p['id']} [{p['db_id']}] {p['error_type']}: {p['error']}")
        if split != "eval_300":  # eval rows are a subset of dev; don't duplicate
            all_profiles += profile

    out = args.data_dir / "gold_profile.jsonl"
    write_jsonl(out, all_profiles)
    print(f"\nwrote {len(all_profiles)} rows -> {out}")


if __name__ == "__main__":
    main()
