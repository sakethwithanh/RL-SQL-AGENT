"""Inference-time agent for the demo: a small LangGraph loop around the trained model.

The model was trained single-turn (schema + question -> one final_answer call), so the
agent keeps that exact prompt and adds the one thing an agent can do on top of it:
run the SQL, and if it fails (SQL error or unreadable reply), show the model the error
and let it try again, up to `max_turns` times.

    generate --> execute --(error, turns left)--> generate
                         \\--(ok / out of turns)--> END

Every step is recorded in state["steps"] so the UI can show what the agent did.
`generate_fn` takes a list of chat messages and returns the model's text, so tests can
use a fake model and the Space can use the GGUF via llama-cpp-python.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from sqlagent.db import execute_sql
from sqlagent.parsing import parse_tool_call
from sqlagent.prompts import build_messages
from sqlagent.schema import schema_text

GenerateFn = Callable[[list[dict]], str]

RETRY_FORMAT = 'Reply with exactly one JSON object: {"tool": "final_answer", "args": {"sql": "..."}}'


class AgentState(TypedDict, total=False):
    messages: list[dict]
    steps: list[dict]
    turn: int
    reply: str
    sql: str | None
    columns: list[str]
    rows: list[tuple]
    truncated: bool
    error: str | None
    done: bool


def build_agent(generate_fn: GenerateFn, db_path: str | Path, max_turns: int = 3):
    """Compile the generate -> execute -> (retry | end) graph for one database."""

    def generate(state: AgentState) -> AgentState:
        t0 = time.monotonic()
        reply = generate_fn(state["messages"])
        turn = state.get("turn", 0) + 1
        step = {"turn": turn, "kind": "model", "text": reply, "seconds": round(time.monotonic() - t0, 2)}
        return {"reply": reply, "turn": turn, "steps": state["steps"] + [step]}

    def execute(state: AgentState) -> AgentState:
        reply, turn = state["reply"], state["turn"]
        p = parse_tool_call(reply)
        if not (p.ok and p.tool == "final_answer" and isinstance(p.args.get("sql"), str)):
            error = p.error or f"expected a final_answer call, got {p.tool!r}"
            feedback = f"Your reply was not a valid final_answer call ({error}). {RETRY_FORMAT}"
            step = {"turn": turn, "kind": "parse_error", "text": error}
            return _after_error(state, error, feedback, step, sql=None)

        sql = p.args["sql"]
        r = execute_sql(db_path, sql)
        if not r.ok:
            error = f"{r.error_type}: {r.error}"
            feedback = f"Running that query gave an error:\n{error}\nFix the query. {RETRY_FORMAT}"
            step = {"turn": turn, "kind": "sql_error", "sql": sql, "text": error}
            return _after_error(state, error, feedback, step, sql=sql)

        step = {"turn": turn, "kind": "sql_ok", "sql": sql, "text": f"{len(r.rows)} rows" + (" (truncated)" if r.truncated else "")}
        return {"sql": sql, "columns": r.columns, "rows": r.rows, "truncated": r.truncated,
                "error": None, "done": True, "steps": state["steps"] + [step]}

    def _after_error(state, error, feedback, step, sql):
        out: AgentState = {"sql": sql, "columns": [], "rows": [], "truncated": False, "error": error,
                           "steps": state["steps"] + [step]}
        if state["turn"] >= max_turns:
            out["done"] = True
        else:
            out["messages"] = state["messages"] + [{"role": "assistant", "content": state["reply"]},
                                                   {"role": "user", "content": feedback}]
            out["done"] = False
        return out

    g = StateGraph(AgentState)
    g.add_node("generate", generate)
    g.add_node("execute", execute)
    g.add_edge(START, "generate")
    g.add_edge("generate", "execute")
    g.add_conditional_edges("execute", lambda s: END if s["done"] else "generate", ["generate", END])
    return g.compile()


def initial_state(db_path: str | Path, question: str) -> AgentState:
    """Same prompt as training/eval: schema text + question (single mode)."""
    example = {"db_id": Path(db_path).stem, "question": question, "schema_text": schema_text(db_path)}
    return {"messages": build_messages(example, mode="single"), "steps": [], "turn": 0}


def answer(generate_fn: GenerateFn, db_path: str | Path, question: str, max_turns: int = 3) -> AgentState:
    """Run the agent to the end and return the final state."""
    agent = build_agent(generate_fn, db_path, max_turns=max_turns)
    return agent.invoke(initial_state(db_path, question), config={"recursion_limit": 4 * max_turns + 4})
