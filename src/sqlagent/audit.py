"""Stage A: flag GRPO-pool questions whose gold answer may be wrong.

Idea: one model disagreeing with gold usually means the MODEL is wrong. But when ≥2 independent
models return the SAME result as each other and it differs from gold, the answer key is suspect.

Categories:
    strong          all voting models agree with each other, against gold (≥3 votes)
    medium          2 agree against gold; no model supports gold
    contested       2+ agree against gold, but at least one model supports gold
    gold_supported  ≥1 model matches gold and no ≥2 consensus against it
    no_consensus    no two models agree on a non-gold result
consensus_empty = the suspect consensus is an EMPTY result (often a shared mistake, e.g. value casing).

Usage (after the A.1 runs are pulled into runs/):
    uv run python -m sqlagent.audit
"""

from __future__ import annotations

import argparse
import glob
import json
import random
from collections import Counter
from pathlib import Path

from sqlagent.compare import has_top_level_order_by, normalize_rows, results_match
from sqlagent.data_prep import db_path, read_jsonl, write_jsonl
from sqlagent.db import execute_sql
from sqlagent.rewards import gold_result

PREVIEW_ROWS = 5


def cluster_results(preds: dict[str, list | None], ordered: bool) -> list[list[str]]:
    """Group models whose results match each other. None (error / no answer) is not a vote."""
    clusters: list[list[str]] = []
    reps: list[list] = []
    for name, rows in preds.items():
        if rows is None:
            continue
        for i, rep in enumerate(reps):
            if results_match(rep, rows, ordered=ordered):
                clusters[i].append(name)
                break
        else:
            clusters.append([name])
            reps.append(rows)
    return clusters


def diff_type(gold_rows: list, cons_rows: list) -> str:
    """How the consensus result differs from gold (used to separate shared model mistakes from gold errors).

    duplicates_only  same distinct rows, different counts (a DISTINCT dispute; often ambiguous)
    degenerate       consensus is empty, or a single 0 / NULL value (usually a shared wrong filter)
    different_columns  different number of columns (presentation dispute, e.g. full name vs first + last)
    subset/superset  consensus rows ⊂ / ⊃ gold rows (filter too strict / too loose)
    other            genuinely different answer (most likely to be a real gold error)
    """
    g, c = normalize_rows(gold_rows), normalize_rows(cons_rows)
    if not c or (len(c) == 1 and len(c[0]) == 1 and c[0][0] in (0, None)):
        return "degenerate"
    if g and len(g[0]) != len(c[0]):
        return "different_columns"
    gs, cs = set(g), set(c)
    if gs == cs:
        return "duplicates_only"
    if cs < gs:
        return "subset"
    if cs > gs:
        return "superset"
    return "other"


def flag_question(gold_rows: list, preds: dict[str, list | None], ordered: bool) -> dict:
    voting = {n: r for n, r in preds.items() if r is not None}
    supporters = [n for n, r in voting.items() if results_match(gold_rows, r, ordered=ordered)]
    against = {n: r for n, r in voting.items() if n not in supporters}
    clusters = sorted(cluster_results(against, ordered), key=len, reverse=True)
    top = clusters[0] if clusters else []

    suspect = len(top) >= 2
    if suspect:
        if supporters:
            category = "contested"
        elif len(top) == len(voting) and len(top) >= 3:
            category = "strong"
        else:
            category = "medium"
    else:
        category = "gold_supported" if supporters else "no_consensus"

    return {
        "suspect": suspect,
        "category": category,
        "strength": len(top) if suspect else 0,
        "gold_support": len(supporters),
        "n_votes": len(voting),
        "consensus_models": top if suspect else [],
        "consensus_empty": bool(suspect and against[top[0]] == []),
    }


def _model_rows(db: Path, sql: str | None) -> list | None:
    if not sql:
        return None
    r = execute_sql(db, sql)
    return r.rows if r.ok and not r.truncated else None


def run_audit(pool: list[dict], runs: dict[str, dict[str, dict]], spider_dir: str | Path) -> list[dict]:
    """runs = {model_name: {question_id: record}}. Returns one audit row per pool question."""
    spider_dir = Path(spider_dir)
    out = []
    for q in pool:
        db = db_path(spider_dir, q["db_id"])
        gold = gold_result(str(db), q["gold_sql"]).rows
        ordered = has_top_level_order_by(q["gold_sql"])
        preds_sql = {m: runs[m].get(q["id"], {}).get("pred_sql") for m in runs}
        preds = {m: _model_rows(db, s) for m, s in preds_sql.items()}
        f = flag_question(gold, preds, ordered)
        row = {"id": q["id"], "db_id": q["db_id"], "question": q["question"], "gold_sql": q["gold_sql"], **f}
        if f["suspect"]:
            rep = f["consensus_models"][0]
            row["consensus_sql"] = {m: preds_sql[m] for m in f["consensus_models"]}
            row["gold_preview"] = [list(r) for r in gold[:PREVIEW_ROWS]]
            row["consensus_preview"] = [list(r) for r in preds[rep][:PREVIEW_ROWS]]
            row["gold_n_rows"], row["consensus_n_rows"] = len(gold), len(preds[rep])
            row["diff_type"] = diff_type(gold, preds[rep])
        out.append(row)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Flag suspect gold answers in the GRPO pool.")
    parser.add_argument("--runs-glob", default="runs/*-audit-*")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--spider-dir", type=Path, default=Path("data/raw/spider_data"))
    parser.add_argument("--n-controls", type=int, default=50)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    runs = {}
    for d in sorted(glob.glob(args.runs_glob)):
        name = json.loads((Path(d) / "summary.json").read_text())["run_id"].split("-audit-", 1)[1]
        runs[name] = {r["id"]: r for r in read_jsonl(Path(d) / "records.jsonl")}
    if len(runs) < 2:
        raise SystemExit(f"need ≥2 audit runs matching {args.runs_glob}, found {list(runs)}")

    pool = read_jsonl(args.data_dir / "grpo_pool.jsonl")
    rows = run_audit(pool, runs, args.spider_dir)
    suspects = [r for r in rows if r["suspect"]]
    order = {"strong": 0, "medium": 1, "contested": 2}
    likely = {"other": 0, "subset": 1, "superset": 1, "different_columns": 2, "duplicates_only": 2, "degenerate": 3}
    suspects.sort(key=lambda r: (likely[r["diff_type"]], order[r["category"]], -r["strength"], r["id"]))

    rng = random.Random(args.seed)
    controls = rng.sample([r for r in rows if not r["suspect"]], min(args.n_controls, len(rows) - len(suspects)))

    write_jsonl(args.data_dir / "audit_all.jsonl", rows)
    write_jsonl(args.data_dir / "audit_suspects.jsonl", suspects)
    write_jsonl(args.data_dir / "audit_controls.jsonl", controls)

    print(f"models: {list(runs)} | questions: {len(rows)}")
    print("categories:", dict(Counter(r["category"] for r in rows)))
    print("suspect difference types:", dict(Counter(r["diff_type"] for r in suspects)))
    print(f"suspects: {len(suspects)} ({len(suspects) / len(rows):.1%}) | of which empty-consensus: "
          f"{sum(r['consensus_empty'] for r in suspects)} | strong: {sum(r['category'] == 'strong' for r in suspects)}")


if __name__ == "__main__":
    main()
