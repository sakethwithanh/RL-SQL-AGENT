"""Exactly what the model sees.

Two modes:
- "single": schema + question in the prompt → the model replies with one final_answer call.
            Used for baseline eval, SFT and single-turn GRPO.
- "agent":  only the question → the model explores with tools over several turns.
            Used for multi-turn (stretch) and the demo.

Messages are model-agnostic [{"role", "content"}]; each model's own chat template
(tokenizer.apply_chat_template) turns them into its exact token format later.
"""

from __future__ import annotations

RULES = """Rules:
- Use only tables and columns that exist in the database.
- Write a single SQLite SELECT statement (WITH ... SELECT is allowed).
- Return only the columns the question asks for."""

SYSTEM_PROMPT_SINGLE = f"""You are an expert SQLite assistant. You are given a database schema and a question.
Write one SQLite query that answers the question.

Reply with exactly one JSON object and nothing else:
{{"tool": "final_answer", "args": {{"sql": "..."}}}}

{RULES}"""

SYSTEM_PROMPT_AGENT = f"""You are an expert SQLite assistant. Answer the question by exploring the database with tools.
Call one tool per turn by replying with exactly one JSON object and nothing else:

- list_tables: {{"tool": "list_tables", "args": {{}}}}
  Lists all tables.
- describe_table: {{"tool": "describe_table", "args": {{"table": "<name>"}}}}
  Shows columns, types, 3 example rows and foreign keys.
- run_sql: {{"tool": "run_sql", "args": {{"query": "<SELECT ...>"}}}}
  Runs a query and shows up to 20 rows, or the error.
- final_answer: {{"tool": "final_answer", "args": {{"sql": "<SELECT ...>"}}}}
  Submits your final query and ends the task.

After each call you will see the tool's result. Explore only as much as you need, then call final_answer.

{RULES}"""

MODES = ("single", "agent")


def build_messages(example: dict, mode: str = "single") -> list[dict]:
    """Chat messages for one example. Never includes the gold SQL."""
    if mode == "single":
        user = f"Database schema:\n{example['schema_text']}\n\nQuestion: {example['question']}"
        return [{"role": "system", "content": SYSTEM_PROMPT_SINGLE}, {"role": "user", "content": user}]
    if mode == "agent":
        user = f"Database: {example['db_id']}\n\nQuestion: {example['question']}"
        return [{"role": "system", "content": SYSTEM_PROMPT_AGENT}, {"role": "user", "content": user}]
    raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
