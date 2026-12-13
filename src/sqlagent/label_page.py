"""Task A.3: build a self-contained HTML page for hand-labelling audit items.

Picks a seeded, stratified random sample (strong suspects, medium suspects, controls),
shuffles them together, and renders each as: question, schema, the answer key's SQL +
result, and one model's SQL + result. The labeller decides whether the answer key is
correct. Labels live in the browser (localStorage) and are exported as JSON.

    python -m sqlagent.label_page            # → data/label/audit_label.html
"""

from __future__ import annotations

import argparse
import glob
import html
import json
import random
from pathlib import Path

from sqlagent.data_prep import db_path, read_jsonl
from sqlagent.db import execute_sql
from sqlagent.schema import schema_text

PREFERRED_VOTER = "qwen3-4b-2507"   # most accurate model: its SQL is shown when it is in the consensus
PREVIEW_ROWS = 8


def pick_items(suspects: list[dict], controls: list[dict], n_strong: int, n_medium: int,
               n_controls: int, seed: int) -> list[dict]:
    """Seeded stratified sample, shuffled so the labeller can't tell the strata apart by position."""
    rng = random.Random(seed)
    strong = [r for r in suspects if r["category"] == "strong"]
    medium = [r for r in suspects if r["category"] == "medium"]
    items = (rng.sample(strong, min(n_strong, len(strong))) + rng.sample(medium, min(n_medium, len(medium)))
             + rng.sample(controls, min(n_controls, len(controls))))
    rng.shuffle(items)
    return items


def alternative_sql(item: dict, preds: dict[str, dict[str, dict]]) -> tuple[str, str | None]:
    """(model name, SQL) shown next to the answer key.

    Suspects: a consensus model's SQL (4B preferred). Controls: the 4B model's own prediction.
    """
    cons = item.get("consensus_sql") or {}
    if cons:
        name = PREFERRED_VOTER if PREFERRED_VOTER in cons else sorted(cons)[0]
        return name, cons[name]
    for name in [PREFERRED_VOTER, *sorted(preds)]:
        rec = preds.get(name, {}).get(item["id"])
        if rec and rec.get("pred_sql"):
            return name, rec["pred_sql"]
    return "none", None


def _result_html(db: Path, sql: str | None) -> str:
    if not sql:
        return "<i>no SQL</i>"
    r = execute_sql(db, sql)
    if not r.ok:
        return f"<span class=err>error: {html.escape(r.error or r.error_type or '')}</span>"
    rows = r.rows or []
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in (r.columns or []))
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in row) + "</tr>"
                   for row in rows[:PREVIEW_ROWS])
    more = f"<div class=more>… {len(rows) - PREVIEW_ROWS} more rows</div>" if len(rows) > PREVIEW_ROWS else ""
    return f"<div class=n>{len(rows)} row(s)</div><table><tr>{head}</tr>{body}</table>{more}"


def render(items: list[dict], preds: dict[str, dict[str, dict]], spider_dir: Path) -> str:
    cards = []
    for i, it in enumerate(items):
        db = db_path(spider_dir, it["db_id"])
        model, alt = alternative_sql(it, preds)
        cards.append(f"""
<section class=card data-id="{html.escape(it['id'])}" data-i="{i}">
  <div class=meta>#{i + 1} / {len(items)} · {html.escape(it['id'])} · db <b>{html.escape(it['db_id'])}</b></div>
  <h2>{html.escape(it['question'])}</h2>
  <details><summary>schema</summary><pre>{html.escape(schema_text(db))}</pre></details>
  <div class=cols>
    <div><h3>Answer key</h3><pre class=sql>{html.escape(it['gold_sql'])}</pre>{_result_html(db, it['gold_sql'])}</div>
    <div><h3>Model ({html.escape(model)})</h3><pre class=sql>{html.escape(alt or '')}</pre>{_result_html(db, alt)}</div>
  </div>
  <div class=btns>
    <button data-v="key_correct">1 · Key correct</button>
    <button data-v="key_wrong">2 · Key wrong</button>
    <button data-v="ambiguous">3 · Question ambiguous</button>
    <button data-v="unsure">4 · Unsure</button>
    <input class=note placeholder="note (optional)">
  </div>
</section>""")
    return PAGE.replace("{{CARDS}}", "".join(cards)).replace("{{N}}", str(len(items)))


PAGE = """<!DOCTYPE html><html><head><meta charset=utf-8><title>Spider answer-key audit</title><style>
body{font:15px/1.45 system-ui,sans-serif;max-width:1100px;margin:0 auto;padding:12px 16px 80px;background:#fafafa;color:#222}
.card{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px 16px;margin:14px 0}
.card.done{border-left:6px solid #2a9d8f}.card.cur{box-shadow:0 0 0 3px #e9c46a}
h2{font-size:18px;margin:4px 0 8px}h3{font-size:14px;margin:6px 0;color:#555}
.meta{color:#777;font-size:12px}.cols{display:grid;grid-template-columns:1fr 1fr;gap:16px}
pre{white-space:pre-wrap;background:#f3f3f3;padding:6px;border-radius:4px;font-size:12.5px;margin:4px 0}
pre.sql{background:#eef4ff}table{border-collapse:collapse;font-size:12.5px}td,th{border:1px solid #ddd;padding:2px 6px}
.n,.more{color:#777;font-size:12px}.err{color:#c0392b}
.btns{margin-top:10px;display:flex;gap:8px;flex-wrap:wrap}button{padding:6px 10px;border:1px solid #aaa;border-radius:5px;background:#fff;cursor:pointer}
button.on{background:#264653;color:#fff}.note{flex:1;min-width:200px;padding:5px}
#bar{position:fixed;bottom:0;left:0;right:0;background:#264653;color:#fff;padding:8px 16px;display:flex;gap:16px;align-items:center}
#bar button{background:#e9c46a;border:0}
</style></head><body>
<h1>Spider answer-key audit</h1>
<p>For each question, decide: <b>is the answer key's SQL a correct answer to the question?</b> Judge the key, not the model.
The model's SQL and both result tables are there to help. Keys: <b>1</b> correct · <b>2</b> wrong · <b>3</b> ambiguous · <b>4</b> unsure · <b>j/k</b> next/previous.
Labels save in this browser automatically; click <b>Download labels</b> when done.</p>
{{CARDS}}
<div id=bar><span id=prog></span><button id=dl>Download labels</button></div>
<script>
const KEY='spider-audit-labels-v1';let L=JSON.parse(localStorage.getItem(KEY)||'{}');
const cards=[...document.querySelectorAll('.card')];let cur=0;
function save(){localStorage.setItem(KEY,JSON.stringify(L));paint()}
function paint(){let n=0;cards.forEach(c=>{const l=L[c.dataset.id];c.classList.toggle('done',!!(l&&l.label));if(l&&l.label)n++;
 c.querySelectorAll('button').forEach(b=>b.classList.toggle('on',!!(l&&b.dataset.v===l.label)));
 const inp=c.querySelector('.note');if(l&&l.note&&document.activeElement!==inp)inp.value=l.note;
 c.classList.toggle('cur',c===cards[cur])});document.getElementById('prog').textContent=n+' / {{N}} labelled'}
function go(i){cur=Math.max(0,Math.min(cards.length-1,i));cards[cur].scrollIntoView({behavior:'smooth',block:'start'});paint()}
function set(c,v){const id=c.dataset.id;L[id]=Object.assign(L[id]||{},{label:v,t:new Date().toISOString()});save()}
cards.forEach((c,i)=>{c.querySelectorAll('button').forEach(b=>b.onclick=()=>{cur=i;set(c,b.dataset.v);go(i+1)});
 c.querySelector('.note').oninput=e=>{const id=c.dataset.id;L[id]=Object.assign(L[id]||{},{note:e.target.value});save()};
 c.onclick=()=>{cur=i;paint()}});
document.addEventListener('keydown',e=>{if(e.target.tagName==='INPUT')return;
 const m={'1':'key_correct','2':'key_wrong','3':'ambiguous','4':'unsure'};
 if(m[e.key]){set(cards[cur],m[e.key]);go(cur+1)}else if(e.key==='j')go(cur+1);else if(e.key==='k')go(cur-1)});
document.getElementById('dl').onclick=()=>{const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([JSON.stringify(L,null,1)],{type:'application/json'}));a.download='audit_labels.json';a.click()};
const first=cards.findIndex(c=>!(L[c.dataset.id]&&L[c.dataset.id].label));go(first<0?0:first);
</script></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the hand-labelling page for the answer-key audit.")
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--spider-dir", type=Path, default=Path("data/raw/spider_data"))
    ap.add_argument("--runs-glob", default="runs/*-audit-*")
    ap.add_argument("--n-strong", type=int, default=60)
    ap.add_argument("--n-medium", type=int, default=40)
    ap.add_argument("--n-controls", type=int, default=50)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=Path("data/label/audit_label.html"))
    a = ap.parse_args()

    preds = {}
    for d in sorted(glob.glob(a.runs_glob)):
        name = json.loads((Path(d) / "summary.json").read_text())["run_id"].split("-audit-", 1)[1]
        preds[name] = {r["id"]: r for r in read_jsonl(Path(d) / "records.jsonl")}
    items = pick_items(read_jsonl(a.data_dir / "audit_suspects.jsonl"), read_jsonl(a.data_dir / "audit_controls.jsonl"),
                       a.n_strong, a.n_medium, a.n_controls, a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(render(items, preds, a.spider_dir))
    key = [{"id": it["id"], "stratum": it["category"] if it["suspect"] else "control",
            "diff_type": it.get("diff_type")} for it in items]
    (a.out.parent / "audit_label_key.json").write_text(json.dumps(key, indent=1))
    print(f"{len(items)} items → {a.out} (strata key → {a.out.parent / 'audit_label_key.json'})")


if __name__ == "__main__":
    main()
