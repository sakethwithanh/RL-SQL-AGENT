# Project Plan: SQL Agent Trained with RL (GRPO + Verifiable Rewards)

> **For Claude Code:** This is the full project spec. Work **one phase at a time**. At the end of each phase, stop, summarise what you built, show test/eval results, and wait for my review before starting the next phase. Never skip the acceptance criteria.
>
> Day-to-day progress is tracked in `TASKS.md` (stages → small tasks).

---

## 1. Goal

Train a **small open model (≈1–4B)** to act as a **tool-calling text-to-SQL agent**, using:

1. A short **SFT warm-up** so the model learns the tool-call format, then
2. **GRPO with verifiable rewards (RLVR)**: the reward comes from *actually executing* the model's SQL against a real SQLite database and comparing the result with the gold answer. No reward model, no human labels.

Then evaluate it honestly against the base model and an API model, export it, and ship a **free public demo** on Hugging Face Spaces as a LangGraph agent.

**Why:** portfolio project for GenAI / Applied AI / Forward Deployed Engineer roles. Every phase produces a LinkedIn post, so results must be reproducible and numbers must be real.

### Our contribution: cleaning the training signal (added 2026-12-12)
GRPO + execution rewards on Spider is a well-trodden recipe (many public repos/papers). Our own layer:
**audit the Spider *training* set for wrong gold answers** (prior audits cover dev / BIRD / Spider 2.0; training data is described as "largely unverified"),
publish a human-checked list, and **measure whether removing flagged questions changes GRPO results** on a 1.7B model with free compute.
Honest framing: *new evidence + a reusable artefact in an under-audited place*, not a "world-first method". Related work: Jin et al. (VLDB 2026), ReViSQL (2603.20004), Arctic-Text2SQL-R1, "Noisy Data is Destructive to RLVR" (2603.16140).

---

## 2. Hard constraints

| Constraint | Detail |
|---|---|
| Budget | **₹0.** No paid compute. |
| Training compute | **Kaggle Notebooks**: GPU T4 (16 GB), ~30 GPU-hrs/week, **12-hr max per session**. Assume sessions can die at any time. Plan for a **single T4** (Unsloth is single-GPU; T4 has no bf16, so use fp16). |
| Hosting | **Hugging Face Hub** (models, datasets) + **HF Spaces free CPU tier** (demo). |
| Local machine | Used for coding, unit tests, and tiny CPU smoke tests only. No local GPU assumed. |
| Secrets | `HF_TOKEN` stored as a Kaggle Secret and in a local `.env` (git-ignored). **Never** hard-code or commit tokens. |
| Model size | Must run as a 4-bit GGUF on HF free CPU at a usable speed → **base model ≤ 4B params**. Start at ~1.5B. |

---

## 3. Tech stack

- **Python 3.13** (matches Kaggle as of Dec 2026; package supports 3.11–3.13), `uv` + `pyproject.toml`
- **Unsloth** (SFT + GRPO, memory-efficient on T4) and **TRL** (`SFTTrainer`, `GRPOTrainer`)
- **sqlite3** (stdlib) for execution
- **LangGraph** for the inference-time agent loop
- **llama-cpp-python** for CPU inference of the GGUF in the Space
- **Gradio** for the Space UI
- **pytest** for tests

> Before writing training code, **check the current Unsloth and TRL docs** (GRPO guide + notebooks) and pin versions that work together on Kaggle T4. APIs change often. Do not rely on memory.

### Base model
Pick a **Qwen or Llama family instruct model in the 1.5–4B range** that Unsloth supports for GRPO. Verify the exact Hugging Face model ID before use. Start with the **smallest viable model**, scale up only if time allows. Record the choice and reason in `.knowledge/decisions.md`.

---

## 4. Data

- **Primary dataset: Spider** (text-to-SQL with SQLite databases). Record the licence in the README and credit the authors.
- **Train split** for SFT/GRPO, **dev split** for evaluation. Never train on dev.
- Fixed **eval subset of 300 dev examples** (seeded) at `data/eval_300.jsonl`.
- Optional stretch: BIRD mini-dev.

Each processed example (JSONL):
```json
{"id": "...", "db_id": "...", "question": "...", "gold_sql": "...", "schema_text": "..."}
```

---

## 5. Repo structure

```
RL-SQL/
├── README.md
├── .knowledge/                # all planning + learning docs (no code)
│   ├── PLAN.md               # this file
│   ├── TASKS.md              # stage/task tracker
│   ├── concepts/             # plain-English notes on each concept learned
│   ├── decisions.md          # model choice, hyperparams, why
│   └── results.md            # every eval run, dated
├── pyproject.toml
├── .env.example              # HF_TOKEN=...
├── .gitignore                # .env, data/raw, checkpoints, *.gguf
├── data/
├── src/sqlagent/
│   ├── __init__.py
│   ├── db.py                 # read-only SQLite executor (timeout, row cap)
│   ├── schema.py             # schema → compact text
│   ├── tools.py              # tool definitions + JSON schemas
│   ├── prompts.py            # system prompt + chat templates
│   ├── parsing.py            # extract tool calls / final answer
│   ├── rewards.py            # reward functions (pure, tested)
│   ├── env.py                # multi-turn rollout env (stretch)
│   ├── data_prep.py          # Spider → JSONL
│   ├── sft_data.py           # SFT trajectories
│   └── eval.py               # execution-accuracy eval
├── notebooks/                # thin Kaggle notebooks: clone repo, call src/
├── app/                      # HF Space (app.py, agent.py, requirements.txt)
├── tests/
└── posts/                    # LinkedIn notes per phase
```

**Notebook rule:** notebooks stay thin. They `git clone` the repo, `pip install -e .`, read `HF_TOKEN` from Kaggle Secrets, and call functions in `src/`.

---

## 6. Agent design

### Tools
| Tool | Args | Returns |
|---|---|---|
| `list_tables` | – | table names |
| `describe_table` | `table` | columns + types + a few sample rows |
| `run_sql` | `query` | up to 20 rows, or an error message |
| `final_answer` | `sql` | ends the episode; this SQL is scored |

### Output format
One JSON tool call per turn, e.g. `{"tool": "run_sql", "args": {"query": "SELECT ..."}}`. Use the base model's native chat template. Document the exact prompt in `prompts.py`.

### Safety (enforced in `db.py`, tested)
- Open databases **read-only** (`mode=ro` URI).
- Reject anything that isn't a single `SELECT` / `WITH` statement.
- **Timeout** (~2 s via progress handler) and **row cap**.

---

## 7. Reward design

All rewards are **pure functions** in `rewards.py`, unit-tested with good, bad and adversarial examples.

| Reward | Value | Purpose |
|---|---|---|
| `format_reward` | +0.2 if output parses as a valid tool call | learn the format |
| `executes_reward` | +0.2 if final SQL runs without error | valid SQL |
| `execution_match_reward` | **+1.0** if result set equals gold result set | the real objective |
| `efficiency_penalty` | small negative per extra turn beyond N (multi-turn) | discourage looping |

**Result comparison:** multiset of rows (order-insensitive) **unless** gold SQL has `ORDER BY`, then order matters. Normalise floats (round) and NULLs.

### Anti-reward-hacking checklist (test each)
- Empty result must not match non-empty gold.
- `SELECT *` dumps must not get full credit by accident.
- Timeouts get 0, not partial credit.
- Malformed JSON gets 0 total.
- Log **10 random rollouts every N steps** and read them.

---

## 8. Phases

0. **Setup** (local): skeleton, pytest runs, package imports.
1. **Data, DB executor, rewards** (local): all tests pass; gold SQL scores 1.0 on ≥ 99% of eval_300.
2. **Baseline eval** (Kaggle): exec accuracy, % valid format, % executable, latency → `.knowledge/results.md`. *Post #1.*
3. **SFT warm-up** (Kaggle): QLoRA SFT, checkpoint to HF Hub. Format validity ≥ 95%. *Post #2.*
4. **GRPO single-turn** (Kaggle): beat SFT-only on eval_300, or write a clear analysis why not. *Posts #3, #4.*
5. **Multi-turn GRPO** (stretch).
6. **Final eval + export**: comparison table; 4-bit GGUF on a public HF repo with model card; loads in llama-cpp-python on CPU.
7. **Demo Space**: LangGraph + Gradio, shows tool calls step by step, < ~30 s per reply. *Post #5.*
8. **Write-up**: README good enough for a stranger to reproduce.

---

## 9. Experiment tracking

- Run ID `YYYYMMDD-phase-shortname`, entry in `.knowledge/results.md`: model, data size, hyperparams, steps, wall time, metrics, notes.
- Save each run's config (YAML/JSON) next to its checkpoint on HF Hub.
- Fix seeds; note non-determinism.

---

## 10. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Kaggle session dies | Checkpoints to HF Hub every ~50 steps; notebooks resume. |
| T4 OOM in GRPO | Smaller model, fewer generations, shorter max length, 4-bit, gradient checkpointing. |
| Reward hacking | Adversarial reward tests + reading rollouts. |
| GRPO doesn't beat SFT | Filter train prompts to the "sometimes right" zone first; publish honest negative results otherwise. |
| GPU quota runs out | Debug on tiny runs only. |
| Library breakage | Run official Unsloth notebooks unchanged first; pin versions. |

---

## 11. Working rules

1. One task at a time; stop for review at the end of each stage.
2. Tests before/alongside `db.py`, `parsing.py`, `rewards.py`.
3. Notebooks thin; logic in `src/`.
4. Never commit secrets, raw datasets, checkpoints or GGUF files.
5. Check current docs when unsure about a library API.
6. Report numbers exactly as measured. Never omit failed runs.
7. After each phase write `posts/phase-N.md`: what was built, key number, one thing that broke, a visual suggestion.
