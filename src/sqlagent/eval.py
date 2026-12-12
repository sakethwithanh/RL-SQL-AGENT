"""The examiner: give a model every question, grade every answer, report metrics.

The model is just a function: list of chat-message lists -> list of reply strings.
So the same code grades a real GPU model (generate.py) or a fake one in tests.

Metrics (all fractions of n):
    execution_accuracy  result matches gold (the headline number)
    valid_format        reply is exactly one JSON tool call (strict)
    parsed              a tool call was found anywhere in the reply
    executable          the final SQL ran without error
Plus mean reward, seconds per question, reason counts, and accuracy split by
empty-gold vs non-empty-gold questions (empty answers are a reward trap; Task 2.3).
"""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from sqlagent.data_prep import db_path, write_jsonl
from sqlagent.parsing import extract_final_sql, parse_tool_call
from sqlagent.prompts import build_messages
from sqlagent.rewards import gold_result, score

GenerateFn = Callable[[list[list[dict]]], list[str]]


@dataclass
class EvalReport:
    records: list[dict]
    summary: dict


def _rate(records: list[dict], key: str) -> float:
    return round(sum(1 for r in records if r[key]) / len(records), 4) if records else 0.0


def _subset(records: list[dict]) -> dict:
    return {"n": len(records), "execution_accuracy": _rate(records, "match")}


def evaluate(
    examples: list[dict],
    generate_fn: GenerateFn,
    spider_dir: str | Path,
    batch_size: int = 16,
    mode: str = "single",
    log_every: int | None = None,
) -> EvalReport:
    """log_every: print progress (done/total, accuracy so far, ETA) roughly every N questions."""
    spider_dir = Path(spider_dir)
    records: list[dict] = []
    started = time.monotonic()
    next_log = log_every or 0

    for start in range(0, len(examples), batch_size):
        batch = examples[start:start + batch_size]
        prompts = [build_messages(e, mode=mode) for e in batch]

        t0 = time.monotonic()
        replies = generate_fn(prompts)
        sec_each = (time.monotonic() - t0) / len(batch)
        if len(replies) != len(batch):
            raise ValueError(f"generate_fn returned {len(replies)} replies for {len(batch)} prompts")

        for e, reply in zip(batch, replies):
            db = db_path(spider_dir, e["db_id"])
            r = score(reply, db, e["gold_sql"])
            p = parse_tool_call(reply)
            records.append({
                "id": e["id"],
                "db_id": e["db_id"],
                "question": e["question"],
                "gold_sql": e["gold_sql"],
                "reply": reply if isinstance(reply, str) else repr(reply),
                "pred_sql": extract_final_sql(reply),
                "strict": bool(r.format),
                "parsed": p.ok,
                "format": r.format,
                "executes": r.executes > 0,
                "match": r.match > 0,
                "reward": round(r.total, 4),
                "reason": r.reason,
                "gold_empty": len(gold_result(str(db), e["gold_sql"]).rows) == 0,
                "sec_per_question": round(sec_each, 4),
            })

        if log_every and (len(records) >= next_log or len(records) == len(examples)):
            done, elapsed = len(records), time.monotonic() - started
            acc = sum(r["match"] for r in records) / done
            eta = elapsed / done * (len(examples) - done)
            print(f"  {done}/{len(examples)} | exec acc so far {acc:.1%} | elapsed {elapsed / 60:.1f} min | "
                  f"ETA {eta / 60:.1f} min", flush=True)
            next_log += log_every

    n = len(records)
    summary = {
        "n": n,
        "mode": mode,
        "execution_accuracy": _rate(records, "match"),
        "valid_format": _rate(records, "strict"),
        "parsed": _rate(records, "parsed"),
        "executable": _rate(records, "executes"),
        "mean_reward": round(sum(r["reward"] for r in records) / n, 4) if n else 0.0,
        "sec_per_question": round(sum(r["sec_per_question"] for r in records) / n, 4) if n else 0.0,
        "reasons": dict(Counter(r["reason"] for r in records)),
        "empty_gold": _subset([r for r in records if r["gold_empty"]]),
        "non_empty_gold": _subset([r for r in records if not r["gold_empty"]]),
    }
    return EvalReport(records=records, summary=summary)


def save_run(report: EvalReport, out_dir: str | Path, run_id: str, config: dict) -> Path:
    """Write <out_dir>/<run_id>/records.jsonl and summary.json (summary includes run_id + config)."""
    run_dir = Path(out_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(run_dir / "records.jsonl", report.records)
    summary = {"run_id": run_id, "config": config, **report.summary}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return run_dir
