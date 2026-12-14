"""RL-SQL demo: ask a question about a database, watch the agent write, run and fix SQL.

Runs on a free Hugging Face CPU Space:
- model: the trained Qwen3-1.7B as a 4-bit GGUF, run with llama-cpp-python
- agent: sqlagent.agent (LangGraph loop: generate -> run SQL -> retry on error)
- data:  a few Spider dev databases in ./databases (read-only)

Env vars: GGUF_REPO (model repo), GGUF_PATTERN (file to pick, default q4_k_m),
DEMO_FAKE_MODEL=1 (no model; scripted reply, for testing the UI).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import gradio as gr

from sqlagent.agent import build_agent, initial_state
from sqlagent.schema import list_tables

HERE = Path(__file__).parent
DB_DIR = HERE / "databases"
EXAMPLES = json.loads((HERE / "examples.json").read_text())        # {db_id: [question, ...]}
DATABASES = sorted(p.stem for p in DB_DIR.glob("*.sqlite"))
GGUF_REPO = os.environ.get("GGUF_REPO", "sakethwithanH/rl-sql-qwen3-1.7b-GGUF")
GGUF_PATTERN = os.environ.get("GGUF_PATTERN", "q4_k_m").lower()
BASE_TOKENIZER = "Qwen/Qwen3-1.7B"
MAX_TURNS = 3


def load_generate_fn():
    if os.environ.get("DEMO_FAKE_MODEL") == "1":
        def fake(messages):
            time.sleep(0.3)
            return '{"tool": "final_answer", "args": {"sql": "SELECT name FROM sqlite_master WHERE type = \'table\'"}}'
        return fake, "fake model (UI test)"

    from huggingface_hub import hf_hub_download, list_repo_files
    from llama_cpp import Llama
    from transformers import AutoTokenizer

    from sqlagent.generate import wrap_llama_cpp

    name = next(f for f in list_repo_files(GGUF_REPO) if f.lower().endswith(".gguf") and GGUF_PATTERN in f.lower())
    llm = Llama(model_path=hf_hub_download(GGUF_REPO, name), n_ctx=3072, n_threads=os.cpu_count(), verbose=False)
    tok = AutoTokenizer.from_pretrained(BASE_TOKENIZER)
    gen = wrap_llama_cpp(llm, tok, max_new_tokens=256, chat_template_kwargs={"enable_thinking": False})
    return (lambda messages: gen([messages])[0]), f"{GGUF_REPO}/{name}"


GENERATE, MODEL_NAME = load_generate_fn()


def db_path(db_id: str) -> Path:
    return DB_DIR / f"{db_id}.sqlite"


def tables_md(db_id: str) -> str:
    return "**Tables:** " + ", ".join(f"`{t}`" for t in list_tables(db_path(db_id)))


def steps_md(steps: list[dict]) -> str:
    lines = []
    for s in steps:
        if s["kind"] == "model":
            lines.append(f"**Turn {s['turn']} · model** ({s['seconds']} s)\n```json\n{s['text'].strip()}\n```")
        elif s["kind"] == "sql_ok":
            lines.append(f"✅ **Ran the SQL:** {s['text']}")
        elif s["kind"] == "sql_error":
            lines.append(f"⚠️ **SQL error, sent back to the model:** `{s['text']}`")
        else:
            lines.append(f"⚠️ **Unreadable reply, asked again:** {s['text']}")
    return "\n\n".join(lines) or "_thinking…_"


def on_db_change(db_id: str):
    qs = EXAMPLES.get(db_id, [])
    return tables_md(db_id), gr.update(choices=qs, value=None), (qs[0] if qs else "")


def ask(db_id: str, question: str):
    question = (question or "").strip()
    if not question:
        yield "Type a question first.", "", None
        return
    agent = build_agent(GENERATE, db_path(db_id), max_turns=MAX_TURNS)
    state = initial_state(db_path(db_id), question)
    for state in agent.stream(state, stream_mode="values", config={"recursion_limit": 4 * MAX_TURNS + 4}):
        yield steps_md(state.get("steps", [])), state.get("sql") or "", None
    if state.get("error"):
        yield steps_md(state["steps"]) + f"\n\n❌ **Gave up after {state['turn']} turns.**", state.get("sql") or "", None
        return
    rows = [list(r) for r in state["rows"][:200]]
    yield steps_md(state["steps"]), state["sql"], {"headers": state["columns"], "data": rows}


with gr.Blocks(title="RL-SQL: text-to-SQL agent") as demo:
    gr.Markdown(
        "# RL-SQL · ask a database in plain English\n"
        "A 1.7B model (Qwen3-1.7B) fine-tuned with SFT (Supervised Fine-Tuning) and GRPO (Group Relative Policy "
        "Optimization) on Spider, rewarded by **running its SQL** and comparing results. It writes one query, the "
        f"app runs it, and on an error the model sees the message and retries (up to {MAX_TURNS} turns). "
        f"Runs on a free CPU. Model: `{MODEL_NAME}`."
    )
    with gr.Row():
        db = gr.Dropdown(DATABASES, value=DATABASES[0], label="Database")
        example = gr.Dropdown(EXAMPLES.get(DATABASES[0], []), label="Example questions (Spider dev)")
    schema = gr.Markdown(tables_md(DATABASES[0]))
    question = gr.Textbox(label="Question", value=(EXAMPLES.get(DATABASES[0]) or [""])[0])
    go = gr.Button("Ask", variant="primary")
    steps = gr.Markdown(label="Agent steps")
    sql = gr.Code(label="Final SQL", language="sql")
    table = gr.Dataframe(label="Result (first 200 rows)")

    db.change(on_db_change, db, [schema, example, question])
    example.change(lambda q: q or gr.update(), example, question)
    go.click(ask, [db, question], [steps, sql, table])
    question.submit(ask, [db, question], [steps, sql, table])

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch()
