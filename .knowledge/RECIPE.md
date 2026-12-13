# Rebuild Recipe

Exact steps to rebuild this project **from an empty folder**. **Updated after every task.**
Each step: what to run, and how to check it worked.
If a step changes, edit it here; this file always describes the *current* way.

_Last updated: 2026-12-12 (after Task 5.1)._

---

## Prerequisites

| Need | Check |
|---|---|
| Linux/macOS terminal, `git` | `git --version` |
| `uv` (Python manager) | `uv --version` (install: https://docs.astral.sh/uv/) |
| GitHub account | – |
| Kaggle account, **phone-verified** | Kaggle → Settings → Phone verification = Verified |
| Hugging Face account + **fine-grained Write token** | see step 0.5 |

No local GPU needed.

---

## Stage 0 · Setup

### 0.1 Repo
```bash
mkdir RL-SQL && cd RL-SQL
git init -b main
```
Create `.gitignore` blocking: `.env`, `data/raw/`, `*.sqlite`, `*.db`, `checkpoints/`, `*.gguf`, `*.safetensors`, `*.bin`, `*.pt`, `.venv/`, `__pycache__/`, `.pytest_cache/`.
**Check:** `touch .env && git status --ignored` shows `.env` under ignored.

### 0.2 Python project
- `.python-version` contains `3.13` (matches Kaggle, Dec 2026)
- `pyproject.toml`: name `sqlagent`, `requires-python = ">=3.11,<3.14"`, no runtime deps, dev group `pytest>=8`, hatchling build with `packages = ["src/sqlagent"]`
- `src/sqlagent/__init__.py` with `__version__ = "0.1.0"`
```bash
uv sync
uv run python -c "import sqlagent; print(sqlagent.__version__)"
```
**Check:** prints `0.1.0`, Python is 3.13.x.

### 0.3 Tests
- `[tool.pytest.ini_options]` in `pyproject.toml`: `testpaths = ["tests"]`
- `tests/test_smoke.py` asserts the package version.
```bash
uv run pytest
```
**Check:** `1 passed`.

### 0.4 Docs
`.knowledge/` with `PLAN.md`, `TASKS.md`, `SYSTEM.md`, `RECIPE.md`, `decisions.md`, `results.md`, `concepts/`; `posts/README.md`; `.env.example` with `HF_TOKEN=hf_xxx...`.

### 0.5 Accounts + secrets
1. Create a **public** GitHub repo, then:
   ```bash
   git remote add origin https://github.com/<user>/<repo>.git
   git push -u origin main
   ```
2. Kaggle: Settings → Phone verification.
3. Hugging Face: Settings → Access Tokens → **Fine-grained**, preset **Write**, scope = your account only.
   ```bash
   cp .env.example .env   # paste real token; never commit
   ```
**Check token:**
```bash
set -a && . ./.env && set +a
curl -s -H "Authorization: Bearer $HF_TOKEN" https://huggingface.co/api/whoami-v2 | python3 -c "import sys,json; print(json.load(sys.stdin)['name'])"
```
Prints your HF username.

---

## Stage 1 · Data

### 1.1 Download Spider
`src/sqlagent/download.py` (stdlib only): downloads the official zip from Google Drive id `1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J`, checks SHA-256 `00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b`, extracts it (skipping `__MACOSX/`) into `data/raw/spider_data/`. Re-running skips work already done.
```bash
uv run python -m sqlagent.download                 # laptop
python -m sqlagent.download --dest <path>          # Kaggle / elsewhere
```
**Check:** `data/raw/spider_data/` contains `train_spider.json` (7000), `train_others.json` (1659), `dev.json` (1034), `tables.json`, `database/` (166 DB folders, ~840 MB). `git status` does not show `data/`.

### 1.2 Explore the data (learning task, nothing to build)
Open a DB read-only and look around:
```bash
sqlite3 "file:data/raw/spider_data/database/concert_singer/concert_singer.sqlite?mode=ro"
.tables
SELECT * FROM singer LIMIT 5;
```
See `concepts/04-sql-basics.md` for the exercise.

### 1.3 Schema → prompt text
`src/sqlagent/schema.py` → `schema_text(db_path, sample_rows=0) -> str` (stdlib only):
- opens the DB **read-only** (`file:...?mode=ro` URI); raises `FileNotFoundError` if missing
- lists user tables in creation order (skips `sqlite_*` internal tables)
- one line per table: `Table <name>: col (type, primary key), ...` (types lowercased; untyped columns show no brackets)
- `Foreign keys:` section, `- a.col -> b.col`; a foreign key naming only a table resolves to that table's primary key
- `sample_rows > 0` adds `  e.g. (...)` rows; strings keep quotes, truncated at 40 chars
- identifiers are double-quoted, so names with spaces work

Tests first (`tests/test_schema.py`), using a tiny temp DB, plus real-Spider checks skipped if data is absent.
```bash
uv run pytest tests/test_schema.py -v
```
**Check:** 13 passed (incl. `test_every_spider_database_works` over all 166 DBs). Schema size: median ≈156 tokens, max ≈1,759 (`baseball_1`).

### 1.4 Build JSONL
**`src/sqlagent/sql_utils.py`** → `normalize_sql(sql)`: walks the query char by char, tracking whether it's inside `'...'`, `"..."` or `` `...` ``. Outside quotes: runs of whitespace → one space. Then strips outer whitespace and trailing `;` (only if not inside an unterminated quote). Never changes case or quoted text. Idempotent; never raises.

**`src/sqlagent/data_prep.py`** → `build_examples(spider_dir, split)`:
- `train` = `train_spider.json` + `train_others.json` (in that order), `dev` = `dev.json`
- row = `{"id": "<split>_<00000>", "db_id", "question", "gold_sql": normalize_sql(query), "schema_text": schema_text(db)}` (schema cached per DB)
- `write_jsonl` (UTF-8, `ensure_ascii=False`) / `read_jsonl`
- `.gitignore`: `data/*.jsonl` (generated, ~13 MB)
```bash
uv run pytest -q                       # 41 passed
uv run python -m sqlagent.data_prep    # train: 8659 / 146 DBs, dev: 1034 / 20 DBs
```
**Check:** counts above; `0` gold queries end in `;`; only 6 contain double spaces, all inside quoted strings (real data).
**Safety check (one-off, done 2026-12-12):** executed every gold query raw vs normalized: 7,676 changed text with **identical results**, 3 errored identically (broken in Spider), **0 different**.

### 1.5 Eval subset (`eval_300.jsonl`)
`make_eval_subset(rows, n=300, seed=42)` in `data_prep.py`: **stratified by `db_id`**:
- each DB's quota = its share of dev × 300 (largest-remainder rounding), minimum 1 per DB
- random within each DB via `random.Random(42)`, DBs processed in sorted order; output sorted by id
- `python -m sqlagent.data_prep` also writes `data/eval_300.jsonl`
- `.gitignore` has `!data/eval_300.jsonl`: the file is **committed** (the sealed paper)

**Check:** 300 rows, all 20 dev DBs, each DB within ±1 of its exact share (`world_1` 35 … `real_estate_properties` 1). `test_committed_eval_300_matches_regeneration` passes. 49 tests total.

---

## Stage 2 · Safe SQL executor

### 2.1 + 2.2 `db.py`
`execute_sql(db_path, sql, timeout_s=2.0, max_rows=10_000) -> ExecResult` (frozen dataclass: `ok, rows, columns, truncated, error_type, error, elapsed_s`).
Layers, in order:
1. **Gate:** strip leading whitespace/comments (`--`, `/* */`); empty → `empty`; first word not `SELECT`/`WITH` → `not_select`
2. **Authorizer:** `con.set_authorizer`, allow only `SQLITE_SELECT`, `SQLITE_READ`, `SQLITE_FUNCTION`, `SQLITE_RECURSIVE` → else `forbidden`
3. **Read-only:** `connect_readonly` (`file:...?mode=ro`); missing file raises `FileNotFoundError` (our bug, not the model's)
4. **Single statement:** Python's sqlite3 refuses `a; b` → `multiple_statements`
5. **Timeout:** `set_progress_handler` every 1,000 ops; past deadline → abort → `timeout`
6. **Size:** `fetchmany(max_rows + 1)` → `truncated`; `setlimit(SQLITE_LIMIT_LENGTH, 10 MB)`
Any other exception → `sql_error` with SQLite's message. Never raises on bad SQL.
```bash
uv run pytest tests/test_db.py -v     # 40 passed
```
**Check:** 40 pass; attack `WITH x AS (SELECT 1) DELETE FROM singer` → `forbidden`; with authorizer disabled (scratch copy) → still blocked by read-only.

### 2.3 Gold sanity check
- Fix found here: `connect_readonly` sets `con.text_factory = lambda b: b.decode("utf-8", errors="replace")` (invalid UTF-8 in `wta_1` names crashed reads). Regression test `test_invalid_utf8_text_is_replaced_not_crashing`.
- `src/sqlagent/gold_check.py`: `profile_gold(rows, spider_dir)` runs each gold query with `timeout_s=30`, `max_rows=1_000_000`; `summarize()` gives counts + percentiles.
```bash
uv run python -m sqlagent.gold_check     # ~6 s; writes data/gold_profile.jsonl (9,693 rows, git-ignored)
```
**Check (2026-12-12):**
| | train | dev | eval_300 |
|---|---|---|---|
| broken gold | 3 (`train_03153`, `train_04513`, `train_04514`) | 0 | 0 |
| max time | 0.44 s | 0.25 s | 0.25 s |
| > 10,000 rows | 6 | 2 | 0 |
| empty result | 1,616 | 49 | 13 |

---

## Stage 3 · Parsing + rewards

### 3.1 Tools + prompts
- `schema.py` refactor: helpers `_tables`, `_table_lines`, `_foreign_key_lines`; new `list_tables(db)` and `describe_table(db, table, sample_rows=3)` (case-insensitive match against the real table list; returns `None` if missing). `schema_text` output unchanged; `eval_300.jsonl` regenerates identical.
- `tools.py`: `TOOL_SCHEMAS` (JSON-schema style) for `list_tables`, `describe_table(table)`, `run_sql(query)`, `final_answer(sql)`; `validate_args`; `run_tool(db, name, args) -> str` (errors as `"Error..."` strings; `run_sql` shows header + ≤20 rows + `(N rows)` / `(showing first 20 of N rows)`).
- `prompts.py`: `SYSTEM_PROMPT_SINGLE` (one `final_answer` JSON object, 3 rules), `SYSTEM_PROMPT_AGENT` (all 4 tools with JSON examples), `build_messages(example, mode)`: single = schema + question; agent = db_id + question only. Never includes gold SQL.
```bash
uv run pytest -q     # 114 passed
```
**Check:** prompt ≈301 tokens median / 811 max on eval_300.

### 3.2 Parsing
`src/sqlagent/parsing.py`:
- `parse_tool_call(text) -> ParseResult(ok, tool, args, strict, n_calls, error)`; never raises
- **strict** = `json.loads(text.strip())` is exactly `{"tool": <str>, "args": <object>}` and it's the only call
- **lenient** scan: at each `{`, try `json.JSONDecoder().raw_decode`; keep objects with the right shape; skip past a found call; **first call wins**; `n_calls` counts all
- malformed JSON never repaired; replies over 20,000 chars rejected (bounds time; worst case under the cap < 0.05 s)
- `extract_final_sql(text)` → SQL string from a `final_answer` call, else `None`
```bash
uv run pytest tests/test_parsing.py -v     # 28 passed
```

### 3.3 Result comparison
`src/sqlagent/compare.py` (pure, no DB):
- `normalize_value`: float → `round(x, 4)`; `-0.0` → `0`; integral float → `int`; others unchanged
- `has_top_level_order_by(sql)`: blank out quoted text and anything inside parentheses, then regex `\bORDER\s+BY\b` (case-insensitive)
- `results_match(gold_rows, pred_rows, ordered)`: same row count → (both empty ⇒ True) → same width → direct compare (`==` if ordered, else `Counter`) → else try column permutations whose per-column value multisets match (width 2–8, ≤5,000 tries)
```bash
uv run pytest tests/test_compare.py -v    # 32 passed
```
**Check:** adversarial 8-column case < 0.1 s. Spider gold: 2,040 contain "ORDER BY", 2,000 top-level, **40 subquery-only** (must be treated as unordered).

### 3.4 Reward functions
`src/sqlagent/rewards.py`:
- constants `FORMAT_REWARD = 0.2`, `EXECUTES_REWARD = 0.2`, `MATCH_REWARD = 1.0` (max 1.4)
- `gold_result(db_path: str, gold_sql)`: `@lru_cache(4096)`, runs gold with 10 s / 10,000 rows; **raises ValueError** if gold fails or is truncated (our data bug)
- `score(text, db, gold_sql, timeout_s=2, max_rows=10000) -> RewardBreakdown`:
  not parseable / not `final_answer` / no SQL string → 0 · format = 0.2 only if `strict` · timeout → **0 total** · other error → format only · truncated → no match · else `results_match(gold, pred, ordered=has_top_level_order_by(gold_sql))`
- `efficiency_penalty(n_turns, free_turns=3, per_turn=0.05)`
```bash
uv run pytest tests/test_rewards.py -v    # 26 passed
```
**Check:** 200 tests total. Mutation check: (format for non-strict), (format on timeout), (ignore ORDER BY) each make ≥1 test fail.

### 3.5 Validate on gold
`test_gold_scores_full_marks_on_eval_300` (in `tests/test_rewards.py`): every eval_300 gold, wrapped as a strict `final_answer` call, must score 1.4 against itself.
**Check (2026-12-12):** full marks on **100%** of train (8,650 scored; 9 known-bad golds skipped), dev (1,032; 2 skipped), eval_300 (300/300). ≈0.7 ms per score. 201 tests total.

---

## Stage 4 · Kaggle + baseline

### 4.1 Hello Kaggle (`notebooks/00_hello_kaggle.ipynb`)
Kaggle → **+ Create → New Notebook** → **File → Import Notebook → GitHub** → `https://github.com/<user>/<repo>/blob/main/notebooks/00_hello_kaggle.ipynb`
- **Settings → Accelerator → GPU T4 x2**; **Settings → Internet** on (menu shows "Turn off internet" when on)
- **Add-ons → Secrets → + Add Secret**: label `HF_TOKEN`, value = token, **tick the checkbox** to attach
- **Run → Restart & Run All**
Cells: GPU + Python → `%cd /kaggle/working`, clone, `pip install -e . pytest` → HF `whoami` → `sqlagent.download` + `sqlagent.data_prep` → `pytest` → torch/GPU/bf16 checks.
**Check (2026-12-12):** `HF user: <you>`, `201 passed`, 2 × T4 15.6 GB cc 7.5, torch 2.11.0+cu130, Python 3.13.16; bf16 native = False → train fp16. **Stop the session (⏻) when done.**

### 4.3 `eval.py` + `generate.py`
- `eval.py`: `GenerateFn = list[list[message]] -> list[str]`. `evaluate()` batches prompts (`build_messages`), times each batch, scores every reply with `rewards.score`, records `{id, db_id, question, gold_sql, reply, pred_sql, strict, parsed, format, executes, match, reward, reason, gold_empty, sec_per_question}`; summary adds rates + `reasons` + `empty_gold` / `non_empty_gold` accuracy. Raises if the model returns the wrong number of replies. `save_run(report, out_dir, run_id, config)` → `<run_id>/records.jsonl` + `summary.json`.
- `generate.py` (Kaggle only, lazy torch/transformers imports): `make_hf_generator(model_id, max_new_tokens=256, dtype="float16", chat_template_kwargs=...)`: left padding, chat template, **greedy** (`do_sample=False`), returns only new tokens; falls back to `torch_dtype=` if `dtype=` is ignored. `free_generator()` releases GPU memory.
```bash
uv run pytest tests/test_eval.py -v   # 11 passed (oracle fake model on real eval_300 = 100%, 13 empty-gold)
```

### 4.4 Baseline (`notebooks/01_baseline_eval.ipynb`)
Import from GitHub, GPU T4 x2, Internet on, tick `HF_TOKEN`, **Run All** (~30 min).
Cells: setup (clone, install, secret, **`sys.path.insert(0, '/kaggle/working/RL-SQL-AGENT/src')`** so the kernel can import) → data (+ `git diff --quiet data/eval_300.jsonl`) → config (3 models) → smoke test (3 questions, read raw replies) → full eval of each model (`make_hf_generator` → `evaluate` → `save_run` → `free_generator`) → comparison table → `upload_folder` to private HF dataset `<user>/rl-sql-runs`.
Pull results to the laptop (git-ignored `runs/`):
```bash
set -a && . ./.env && set +a
curl -s -H "Authorization: Bearer $HF_TOKEN" "https://huggingface.co/api/datasets/<user>/rl-sql-runs/tree/main/runs?recursive=true"   # list files
curl -s -L -H "Authorization: Bearer $HF_TOKEN" -o <path> "https://huggingface.co/datasets/<user>/rl-sql-runs/resolve/main/<path>"
```
**Check (2026-12-12):** Coder-1.5B 46.3%, Qwen3-1.7B 54.7%, Qwen3-4B-2507 72.0% execution accuracy (see results.md).

---

## Stage 5 · SFT

### 5.1 SFT data
`src/sqlagent/sft_data.py`:
- `assistant_reply(sql)` = `json.dumps({"tool": "final_answer", "args": {"sql": sql}})` (strict format, no fences)
- `to_sft_example(row)` = `build_messages(row, "single")` + assistant reply → `{id, db_id, messages}`
- `build_splits(rows, profile, n_sft=2000, seed=7)`: drop broken golds; SFT = `make_eval_subset(usable, 2000, 7)` (stratified by DB); GRPO pool = remaining usable rows with `0 < n_rows ≤ 10,000`, not truncated
```bash
uv run python -m sqlagent.gold_check   # if data/gold_profile.jsonl is missing
uv run python -m sqlagent.sft_data     # SFT 2000 / 146 DBs (~419 tokens median, ~1,975 max); GRPO 5,413 / 146 DBs
```
**Check:** `tests/test_sft_data.py` 8 passed (incl. first 200 SFT answers score 1.4). 220 tests total.

### 5.2–5.4 SFT on Kaggle (`notebooks/02_sft.ipynb`)
Import from GitHub, GPU T4 x2, Internet on, tick `HF_TOKEN`. Cell 4: `SMOKE = True` first (10 steps, 20 eval questions, ~5 min), then `SMOKE = False` (1 epoch = 125 steps + all 300 questions, ~20 min). Prefer **Save Version → Save & Run All** for the real run (runs offline); cancel any duplicate queued version.
- `pip install unsloth` → unsloth 2026.12.8 (works on Kaggle Python 3.13; pins transformers 5.18.0, trl 1.19.0, peft 0.21.2).
- Recipe: Qwen/Qwen3-1.7B 4-bit, LoRA r16 α32 on q/k/v/o/gate/up/down, lr 2e-4, batch 4×4, fp16, completion-only loss, `enable_thinking=False`, prompts rendered by `sft_format.to_prompt_completion` (same as eval).
- Uploads: adapter → private `<user>/rl-sql-qwen3-1.7b-sft` (+ `train_config.json` with losses); eval run → `<user>/rl-sql-runs/runs/<date>-sft-qwen3-1.7b`.

**Check (2026-12-12):** loss ~1.24 → ~0.14; peak GPU 8.9 GB (smoke); eval_300 56.7% exec acc, 100% strict format, 83.3% executable.

---

## Stage A · Audit the training answer key

### A.1 Predictions (`notebooks/A1_audit_predictions.ipynb`)
Save Version (background, ~3.5 h for 3 models; `RUN_ONLY` to run a subset). Each model answers all 5,413 `data/grpo_pool.jsonl` questions (greedy) and uploads `runs/<date>-audit-<model>/` to `<user>/rl-sql-runs` as soon as it finishes.

### A.2 Flag suspects
Pull `runs/*-audit-*` (curl as in 4.4), then:
```bash
uv run python -m sqlagent.audit   # → data/audit_all.jsonl, audit_suspects.jsonl, audit_controls.jsonl
```
**Check (2026-12-12, 3 voters):** gold_supported 4,307 · no_consensus 494 · contested 184 · medium 330 · strong 98 (612 suspects).

---

## Stage 6 · GRPO

### 6.2 Reward adapters + rollout logger
`src/sqlagent/grpo_rewards.py` (signature read from TRL 1.19.0 source: `f(prompts, completions, completion_ids, <dataset columns>, trainer_state, log_extra, log_metric) -> list[float|None]`):
- `SQLRewards(spider_dir, log_path, log_every, n_log).funcs` → `[format_reward, executes_reward, match_reward]`; TRL sums them and logs each.
- `to_grpo_row(example, tokenizer, {"enable_thinking": False})` → `{prompt, id, db_id, question, gold_sql}`.

**Check:** `tests/test_grpo_rewards.py` 12 passed; 4 deliberate bugs all caught. 257 tests total.

### 6.3–6.4 Difficulty filter + tiny GRPO (`notebooks/03_grpo.ipynb`, one Save Version run)
- Loads Qwen3-1.7B 4-bit + LoRA, copies the SFT adapter weights from `<user>/rl-sql-qwen3-1.7b-sft` (asserts 0 missing LoRA keys and ≥90% format on 20 questions).
- Filter: 2,000 random pool questions (seed 13) × 4 samples (temperature 1.0) → keep 1–3 correct (`sqlagent.difficulty`).
- Tiny GRPO: 30 steps, 2 prompts × 8 generations per step, max 128 completion tokens, prompts ≤ 1,536 tokens (giant schemas dropped), MAX_LEN 3072, lr 5e-6, beta 0 (no KL), DAPO loss (TRL default), truncated completions masked, fp16, adamw_8bit.
- Re-takes eval_300 greedy; uploads `runs/<date>-grpo-tiny-qwen3-1.7b/` (eval + filter + rollouts + log history) and adapter → private `<user>/rl-sql-qwen3-1.7b-grpo-tiny`.

- Result: filter kept 1,061 of 2,000 (81 min). Tiny GRPO → eval_300 61.3% (SFT 56.7%, McNemar p=0.016). No hacking in rollouts.

### 6.6 Long GRPO run (Kaggle, `notebooks/03b_grpo_long.ipynb`)
- Same start (SFT adapter), same hyperparameters, reuses `runs/20261213-grpo-tiny-qwen3-1.7b/grpo_filtered.jsonl`.
- 300 steps × 4 questions × 8 answers. Checkpoint every 50 steps → private `<user>/rl-sql-qwen3-1.7b-grpo/checkpoints/` (adapter + optimizer + trainer state); partial logs → `rl-sql-runs/runs/<id>/partial/`. Re-running the notebook resumes from the last checkpoint.
- Exam at steps 100/200/300 (`curve.json`); step 300 = headline.

- Result: 100 min, eval_300 64.7% at step 300 (64.7 / 65.3 / 64.7 at 100/200/300). vs SFT p = 0.003.

### 7. Export (Kaggle, `notebooks/05_export_gguf.ipynb`)
- Load Qwen3-1.7B in **16-bit** + final GRPO adapter (repo root of `<user>/rl-sql-qwen3-1.7b-grpo` = step 300); 20-question sanity check.
- `model.save_pretrained_gguf(..., quantization_method=['q4_k_m', 'q8_0'])` (Unsloth builds llama.cpp, merges LoRA).
- Load q4_k_m with **llama-cpp-python on CPU** (`sqlagent.generate.wrap_llama_cpp`: HF chat template text → greedy) and re-take eval_300.
- Push GGUF files + model card to **public** `<user>/rl-sql-qwen3-1.7b-GGUF`; exam → `rl-sql-runs/runs/<date>-gguf-q4_k_m-qwen3-1.7b`.

_Next: run 05, then Stage 8 demo._
