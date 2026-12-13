# System Map

Living diagram of the whole system. **Updated after every task.**
Status: ✅ built · 🚧 in progress · ⬜ planned

_Last updated: 2026-12-12 (after Task 5.1)._

## 1. Whole system

```mermaid
flowchart LR
    subgraph DATA["Stage 1 · Data 💻"]
        DL["download.py"]:::done
        RAW[("Spider raw<br/>8,659 train · 1,034 dev<br/>166 SQLite DBs")]:::done
        DL --> RAW
        PREP["data_prep.py<br/>+ sql_utils.normalize_sql"]:::done
        SCHEMA["schema.py<br/>DB → prompt text"]:::done
        JSONL[("train.jsonl 8,659<br/>dev.jsonl 1,034<br/>eval_300.jsonl 🔒 sealed")]:::done
        RAW --> PREP --> JSONL
        SCHEMA --> PREP
    end

    subgraph CORE["Stages 2–3 · Core 💻"]
        DB["db.py<br/>safe SQL executor<br/>6 security layers"]:::done
        PROMPTS["prompts.py + tools.py<br/>4 tools, 2 modes"]:::done
        PARSE["parsing.py<br/>text → tool call<br/>ok + strict"]:::done
        REWARD["rewards.py<br/>format 0.2 / executes 0.2 / match 1.0"]:::done
        CMP["compare.py<br/>same answer?"]:::done
        CMP --> REWARD
        PARSE --> REWARD
        DB --> REWARD
    end

    subgraph TRAIN["Stages 4–6 · Training ☁️ Kaggle"]
        BASE["Base model<br/>Qwen3-1.7B (54.7% baseline)"]:::done
        SFT["SFT (LoRA adapter)<br/>format 100%, 56.7%"]:::done
        GRPO["GRPO<br/>learn correctness"]:::wip
        EVAL["eval.py + generate.py<br/>exec accuracy"]:::done
        BASE --> SFT --> GRPO
    end

    subgraph SHIP["Stages 7–8 · Ship 🤗"]
        HUB[("HF Hub<br/>checkpoints, GGUF")]:::planned
        SPACE["HF Space<br/>LangGraph + Gradio"]:::planned
        HUB --> SPACE
    end

    JSONL --> SFT
    JSONL --> GRPO
    JSONL --> EVAL
    PROMPTS --> SFT
    PROMPTS --> GRPO
    REWARD --> GRPO
    REWARD --> EVAL
    SFT -. checkpoints .-> HUB
    GRPO -. checkpoints .-> HUB
    DB --> SPACE

    classDef done fill:#d1fadf,stroke:#12b76a,color:#054f31
    classDef wip fill:#fef0c7,stroke:#f79009,color:#7a2e0e
    classDef planned fill:#f2f4f7,stroke:#98a2b3,color:#344054
```

## 2. How code reaches each environment

```mermaid
flowchart LR
    LAP["💻 Laptop<br/>write code + tests"] -- git push --> GH[("GitHub<br/>RL-SQL-AGENT")]
    GH -- git clone --> KAG["☁️ Kaggle notebook ✅ verified<br/>2× T4, Python 3.13, fp16"]
    KAG -- push checkpoints --> HUB[("🤗 HF Hub")]
    HUB -- pull to resume --> KAG
    HUB -- GGUF --> SPACE["🤗 HF Space demo"]
    SEC["🔑 HF_TOKEN"] -.-> LAP
    SEC -.-> KAG
```

## 3. Component status

| Component | File | Status | Purpose | Tested by |
|---|---|---|---|---|
| Project skeleton | `pyproject.toml`, `src/sqlagent/` | ✅ | installable package, Python 3.11 via uv | `tests/test_smoke.py` |
| Docs | `.knowledge/` | ✅ | plan, tasks, decisions, results, concepts, this map, recipe | – |
| Spider download | `src/sqlagent/download.py` → `data/raw/spider_data/` | ✅ | download + SHA-256 verify + extract (idempotent) | manual check (Task 1.1) |
| Schema text | `src/sqlagent/schema.py` | ✅ | DB → compact prompt text (tables, types, primary keys, foreign keys, optional sample rows); read-only | `tests/test_schema.py` (13 tests, incl. all 166 Spider DBs) |
| Data prep | `src/sqlagent/data_prep.py` → `data/train.jsonl`, `data/dev.jsonl` | ✅ | Spider → clean JSONL rows `{id, db_id, question, gold_sql, schema_text}`; `eval_300.jsonl` = stratified-by-DB sample, seed 42, **committed** | `tests/test_data_prep.py` |
| SQL normalizer | `src/sqlagent/sql_utils.py` | ✅ | `normalize_sql`: collapse whitespace **outside quotes**, drop trailing `;` | `tests/test_sql_utils.py` (16) + execution check on all 9,693 gold queries |
| Safe executor | `src/sqlagent/db.py` | ✅ | `execute_sql(db, sql, timeout_s=2, max_rows=10000) -> ExecResult`; 6 layers: gate check, authorizer, read-only, single statement, timeout, size limits; never raises on bad SQL | `tests/test_db.py` (40) + layer-off demo |
| Gold profiler | `src/sqlagent/gold_check.py` → `data/gold_profile.jsonl` | ✅ | runs every gold query (30 s / 1M rows) and records ok / error / n_rows / time, used to filter GRPO questions | `tests/test_gold_check.py` |
| Tools + prompts | `src/sqlagent/tools.py`, `src/sqlagent/prompts.py` | ✅ | 4 tools (`list_tables`, `describe_table`, `run_sql`, `final_answer`) + `run_tool()` (never raises); `build_messages(example, mode="single"\|"agent")` | `tests/test_tools.py` (22) |
| Parsing | `src/sqlagent/parsing.py` | ✅ | `parse_tool_call(text) -> ParseResult(ok, tool, args, strict, n_calls, error)`; lenient find + strict flag; never repairs JSON; first call wins; `extract_final_sql()` | `tests/test_parsing.py` (28) |
| Result comparison | `src/sqlagent/compare.py` | ✅ | `results_match(gold, pred, ordered)`: multiset rows, order only if gold has **top-level** ORDER BY, floats rounded 4 dp, 6 == 6.0, column reorder allowed (≤8 cols, bounded search) | `tests/test_compare.py` (32) |
| Rewards | `src/sqlagent/rewards.py` | ✅ | `score(text, db, gold_sql) -> RewardBreakdown(format, executes, match, reason, total)`; max 1.4; gold cached (`lru_cache`); `efficiency_penalty()` for multi-turn | `tests/test_rewards.py` (26, full anti-hacking checklist) + 3 mutation checks |
| Eval | `src/sqlagent/eval.py`, `src/sqlagent/generate.py` | ✅ | `evaluate(examples, generate_fn, spider_dir, batch_size, mode)` → records + summary (exec acc, format, parsed, executable, mean reward, s/q, reasons, empty vs non-empty gold); `save_run()`; `make_hf_generator()` greedy fp16 HF wrapper (Kaggle only) | `tests/test_eval.py` (11, fake models incl. oracle on real eval_300) |
| SFT data | `src/sqlagent/sft_data.py` → `data/sft_train.jsonl`, `data/grpo_pool.jsonl` | ✅ | 2,000 SFT conversations (stratified, seed 7, all 146 DBs) + **disjoint** GRPO pool of 5,413 (no broken/empty/huge golds) | `tests/test_sft_data.py` (8) |
| SFT run | `notebooks/02_sft.ipynb`, `src/sqlagent/sft_format.py` | ✅ | Unsloth 4-bit QLoRA on Qwen3-1.7B, completion-only loss, 125 steps; adapter → private HF `rl-sql-qwen3-1.7b-sft`; eval_300 56.7%, format 100% | `tests/test_sft_format.py` |
| Audit (Stage A) | `src/sqlagent/audit.py`, `notebooks/A1_audit_predictions.ipynb` | 🚧 A.1–A.2 done | cross-model agreement on the GRPO pool → suspect gold answers (612 suspects, 98 strong with 3 voters) | `tests/test_audit.py` |
| GRPO rewards | `src/sqlagent/grpo_rewards.py` | ✅ | `SQLRewards(spider_dir).funcs` = format / executes / match reward functions in TRL's signature (one execution per completion per step); rollout logger (n random rollouts every k steps → JSONL); `to_grpo_row()` renders the eval prompt | `tests/test_grpo_rewards.py` (12) |
| GRPO run | `notebooks/03_grpo` | ⬜ 6.x | RL training | – |
| Export | `notebooks/05_export_gguf` | ⬜ 7.x | 4-bit GGUF | – |
| Demo | `app/` | ⬜ 8.x | LangGraph agent + Gradio | – |

## 4. Data flow (one example, end to end)

_Filled in as Stages 1–3 are built: one real Spider question through every component._

**Question:** "How many singers do we have?" · `db_id = concert_singer`

**Step 1: `schema_text(db)`** ✅
```
Table stadium: Stadium_ID (int, primary key), Location (text), Name (text), Capacity (int), Highest (int), Lowest (int), Average (int)
Table singer: Singer_ID (int, primary key), Name (text), Country (text), Song_Name (text), Song_release_year (text), Age (int), Is_male (bool)
Table concert: concert_ID (int, primary key), concert_Name (text), Theme (text), Stadium_ID (text), Year (text)
Table singer_in_concert: concert_ID (int, primary key), Singer_ID (text, primary key)
Foreign keys:
- concert.Stadium_ID -> stadium.Stadium_ID
- singer_in_concert.Singer_ID -> singer.Singer_ID
- singer_in_concert.concert_ID -> concert.concert_ID
```
**Step 2a: prompt** ✅ (`build_messages(example)`, single mode, ~301 tokens median on eval_300)
```
[system] You are an expert SQLite assistant ... Reply with exactly one JSON object and nothing else:
         {"tool": "final_answer", "args": {"sql": "..."}}  + 3 rules
[user]   Database schema:\n<schema_text>\n\nQuestion: How many singers do we have?
```
**Step 2b: model text → parsed tool call** ✅
```
'```json\n{"tool": "final_answer", "args": {"sql": "SELECT count(*) FROM singer"}}\n```'
→ ParseResult(ok=True, tool='final_answer', args={'sql': 'SELECT count(*) FROM singer'}, strict=False, n_calls=1)
   (found the call → can be scored; wrapped in a fence → no format bonus)
```
**Step 3: run SQL safely** ✅
```
execute_sql(db, "SELECT count(*) FROM singer")
→ ExecResult(ok=True, rows=[(6,)], columns=['count(*)'], truncated=False, error_type=None, elapsed_s≈0.001)
```
**Step 4: reward** ✅
```
score('{"tool": "final_answer", "args": {"sql": "SELECT count(*) FROM singer"}}', db, "SELECT count(*) FROM singer")
→ RewardBreakdown(format=0.2, executes=0.2, match=1.0, reason='match')   total = 1.4
```
