# Decisions Log

Every important choice, with the reason. Newest at the bottom.
Format: **date · decision** · why · alternatives considered.

---

### 2026-12-09 · Use a single Kaggle T4 (16 GB), fp16
- **Why:** Unsloth is built for single-GPU training; T4 does not support bf16.
- **Alternatives:** both T4s via multi-GPU, which adds complexity for little gain with a ~1.5B model.

### 2026-12-09 · Start with a ~1.5B model, scale to 3–4B only if time allows
- **Why:** faster GRPO iteration on free GPUs, and faster CPU inference on the free HF Space.
- **Exact model ID:** see the 2026-12-12 "Base model" entry below (Task 4.2).

### 2026-12-09 · Single-turn GRPO first, multi-turn as a stretch goal
- **Why:** single-turn is supported out of the box by TRL/Unsloth; multi-turn needs a custom rollout loop and more memory.

### 2026-12-09 · Tooling: `uv`, Python 3.11, `src/` layout, pytest
- **Why:** Python 3.11 matches Kaggle; `uv` is fast and reproducible (`uv.lock`); the `src/` layout makes tests use the installed package.

### 2026-12-09 · All non-code docs live in `.knowledge/`
- **Why:** one place for plan, tasks, concept notes, decisions and results.

### 2026-12-09 · Code reaches Kaggle via a public GitHub repo
- **Why:** notebooks `git clone` the repo, so there is no copy-paste and no out-of-sync code. Public, so no GitHub token is needed on Kaggle.

---

## Library versions (pinned)

_Verified by our own SFT smoke run (Task 5.2); recheck at 6.1 (GRPO)._ Note: xformers does not load with torch 2.11 → Unsloth uses PyTorch attention (harmless).

| Library | Version | Verified on |
|---|---|---|
| unsloth | 2026.12.8 (`pip install unsloth`, imports on Python 3.13) | Kaggle T4, 2026-12-12 (SFT smoke) |
| trl | 1.19.0 | Kaggle T4, 2026-12-12 |
| transformers | 5.18.0 after Unsloth install (image default 5.20.2; Unsloth pins it back) | Kaggle T4, 2026-12-12 |
| peft | 0.21.2 | Kaggle T4, 2026-12-12 |
| torch | 2.11.0+cu130 (Kaggle default image) | Kaggle T4 ×2, 2026-12-12 |
| CUDA | 13.0 | Kaggle, 2026-12-12 |
| Python | 3.13.16 (Kaggle) / 3.13.9 (laptop) | 2026-12-12 |

### 2026-12-09 · Accounts + token
- GitHub repo: https://github.com/sakethwithanh/RL-SQL-AGENT (public).
- HF user: `sakethwithanH`. Token `rl-sql` is **fine-grained, Write preset, scoped to the personal account only** (least privilege; no org access).
- Kaggle: phone-verified (GPU + internet enabled).

### 2026-12-09 · Spider source, splits
- **Source:** official Yale Google Drive release (`spider_data.zip`, 206 MB), SHA-256 `00636695…121b`, matching an independent HF mirror. Download via `python -m sqlagent.download`.
- **Contents:** train_spider 7,000 + train_others 1,659 = **8,659 train** (146 DBs) · **dev 1,034** (20 DBs) · test 2,147 (206 DBs, in `test_database/`).
- **Train and dev databases do not overlap (0 shared DBs)**, so dev measures generalisation to unseen schemas.
- **Use:** train = train_spider + train_others. Eval = dev (eval_300 subset). **Test set kept untouched** as an optional final held-out check; never used for tuning.
- **Licence:** CC BY-SA 4.0; citations in README.

### 2026-12-10 · Schema prompt format
- **Format:** one compact line per table (`Table t: col (type, primary key), ...`) + a `Foreign keys:` section. Read live from SQLite (`PRAGMA table_info` / `foreign_key_list`), not from `tables.json`, so the same code works for any DB (incl. the demo).
- **Why not `CREATE TABLE` statements:** about 2× more tokens for the same information; compact lines are easier to scan. Can revisit if the baseline struggles.
- **Sample rows:** supported (`sample_rows=N`), default off. They show value formats (e.g. `Year` stored as text `'2014'`) but cost tokens. **Decide in Task 3.1** (prompt design).
- **Size:** median ≈156 tokens, max ≈1,759 (`baseball_1`), ~1,219 (`cre_Drama_Workshop_Groups`). Big schemas matter for GRPO (Group Relative Policy Optimization) memory on a T4. Consider a max prompt length / filtering in Stage 6.

### 2026-12-12 · Normalize gold SQL whitespace (outside quotes only)
- **Why:** 6,624 / 8,659 train gold queries have odd spacing (`a  =  b`), 2,046 have trailing `;`. SFT (Supervised Fine-Tuning) would teach the model to copy that noise.
- **Risk:** spaces inside quotes are data (`'Schmidt ,  Kertzmann and Lubowitz'` really exists in a Spider DB). Collapsing them changes the gold *result*, which corrupts every reward.
- **How:** `normalize_sql` only touches text outside `'`, `"`, `` ` ``. Proven by executing raw vs normalized for all 9,693 gold queries: **0 result differences**.
- **Consequence:** `gold_sql` in our JSONL is the normalized form; raw Spider stays untouched in `data/raw/`.
- **Found:** 3 gold queries error even in raw Spider → investigate in Task 2.3.

### 2026-12-12 · Eval set: 300 dev questions, stratified by database, seed 42, committed
- **Why not the first 300:** `dev.json` is sorted by DB; the first 300 cover only 6 of 20 DBs, a biased paper.
- **Why stratified (not just random):** DB sizes are very uneven (120 → 4 questions). Proportional quotas per DB (largest remainder, min 1) guarantee every DB appears in its fair share; plain random could under-sample small DBs by luck.
- **Why committed:** the "sealed exam paper". Even if code or library versions change, every model is scored on these exact 300 rows. A test fails if regeneration ever drifts from the committed file.
- **Licence:** `eval_300.jsonl` contains Spider content → stays under CC BY-SA 4.0 with attribution (see README).

### 2026-12-12 · Executor: defense in depth, never raise, defaults 2 s / 10,000 rows
- **Layers:** gate check + SQLite authorizer + read-only connection + single statement + timeout + size limits. Verified by disabling layers one at a time on a scratch copy: each of authorizer / read-only alone blocks a CTE-disguised DELETE.
- **Why the authorizer, not just a "starts with SELECT" check:** `WITH x AS (SELECT 1) DELETE FROM t` is valid SQLite and starts with WITH.
- **Never raise:** bad SQL is normal model output; an exception in the reward would kill a multi-hour run. Only our own mistakes (missing DB) raise.
- **Defaults:** `timeout_s=2.0`, `max_rows=10_000` (scoring). Display to the model (tool `run_sql`) will show far fewer (≈20) rows; that's formatting, Stage 3. Revisit both after 2.3 measures gold query times and result sizes.

### 2026-12-12 · Gold profile findings → filtering rules
Measured by `python -m sqlagent.gold_check` (all 9,693 gold queries, 30 s / 1M-row limits).
- **Timeout stays 2 s:** slowest gold is 0.44 s (4.5× margin).
- **Invalid UTF-8 in data** (`wta_1`): reads now replace bad bytes with U+FFFD instead of crashing. Both gold and prediction see the same character, so comparison is unaffected. Was a bug in *our* executor, not Spider.
- **3 broken train golds** (`train_03153` missing table, `train_04513/4` ORDER BY before INTERSECT): **exclude from SFT and GRPO.**
- **Gold results > 10,000 rows** (6 train, 2 dev, 0 in eval_300): can't be verified under the row cap → **exclude from GRPO**.
- **Empty gold results** (1,616 train = 18.7%, 49 dev, 13 eval_300): **reward-hacking trap**. Any empty-returning query (e.g. `WHERE 1 = 0`) would score +1.0.
  - **GRPO:** exclude (no honest signal).
  - **SFT:** keep (the SQL is still correct to imitate).
  - **Eval:** keep in eval_300 for honesty; **report accuracy on the 13 empty-gold questions separately** so a model gaming empties is visible.

### 2026-12-12 · Prompt and tool design (Task 3.1)
- **No reasoning text before the tool call (for now).** Reasoning costs ~150–300 tokens × 8 answers per GRPO step and ~10 s per turn on the CPU demo. Revisit as an **ablation** (with vs without short reasoning) once single-turn GRPO works.
- **Own JSON tool-call format** `{"tool": ..., "args": {...}}`, not each model's native tool syntax: one parser for any base model; documented in the system prompt.
- **No sample rows in the single-turn prompt** (closes the 1.3 open question): tokens × 8 in GRPO. The agent can call `describe_table` for samples. Revisit if the baseline shows value-format errors (e.g. `'france'` vs `'France'`).
- **Agent mode starts without the schema:** the model must discover it with `list_tables` / `describe_table`. Makes the demo's step-by-step tool use meaningful and scales to big DBs. Revisitable.
- **Rule "return only the columns the question asks for"** in the prompt: discourages `SELECT *` (which also fails result matching).
- **`run_sql` shows 20 rows to the model**, but scoring always uses the full result (up to 10,000).

### 2026-12-12 · Parser: lenient to find, strict to reward (Task 3.2)
- **Two flags:** `ok` (a well-formed call exists anywhere: fences / prose / `<tool_call>` tags / list wrapper OK) and `strict` (reply is exactly one JSON call). Correctness rewards use `ok`; the **format reward needs `strict`**.
- **Why not strict-only:** small models often wrap output; early in training almost every reward would be 0, so there's no signal to learn from.
- **Why not lenient-only:** the model would never learn clean output; the +0.2 strict bonus teaches it gradually.
- **Never repair malformed JSON** (trailing commas, single quotes, truncation) → `ok=False` → 0 total, per the anti-hacking checklist.
- **Several calls → first wins, not strict:** prevents hedging with multiple `final_answer`s.
- **Unknown tool names still parse:** existence is checked by `run_tool` / the reward, keeping the parser purely about syntax.

### 2026-12-12 · Result comparison rules (Task 3.3)
- **Multiset** of rows (duplicates count): `DISTINCT` that drops a duplicate is wrong.
- **Order matters only for a top-level `ORDER BY`** in the gold SQL. 40 Spider gold queries have ORDER BY only inside a subquery / window; a naive text check would wrongly demand order there.
- **Floats rounded to 4 decimals**, integral floats equal ints (`6.0 == 6`), `-0.0 == 0`. Floating-point noise isn't a wrong answer.
- **Strings exact** (case-sensitive) and **no string↔number coercion** (`'2014' != 2014`): the data's types are part of the answer.
- **Column order may differ** (same information, matches Spider's official test-suite spirit). Column *count* must match, so `SELECT *` dumps fail. Search bounded: width ≤ 8, ≤ 5,000 permutations, pruned by per-column value multisets.
- **Known limitation, ties under ORDER BY:** rows with equal sort keys may legally come back in either order, so a correct answer could be marked wrong. Rare; accepted for now. Possible fix later: compare ordered results group-by-group on the sort key.

### 2026-12-12 · Reward function (Task 3.4)
- **Scale:** format 0.2 + executes 0.2 + match 1.0 = 1.4 max. Partial rewards are small so correctness dominates whenever it's reachable.
- **Malformed / no final_answer / non-string or empty SQL → 0 total.**
- **Timeout → 0 total** (not even format): slow queries cost 2 s of training time each; no reason to reward them.
- **Truncated prediction → no match** (can't verify a cut-off result).
- **Gold failures raise**, since they're our bug; broken/huge/empty golds are filtered out of GRPO beforehand (Task 2.3).
- **Gold results cached** per (db, sql): a GRPO group scores 8 replies against one gold.
- **Known risk, "farming" 0.4 on hard questions:** when no answer in a group is correct, a safe always-runs query (e.g. `SELECT *`) is the best in the group and gets reinforced. Mitigations: (1) small partial rewards, (2) difficulty filter (Task 6.3) so groups usually contain a correct answer, (3) watch the share of trivial queries in rollout logs, (4) option: anneal partial rewards to 0 once format is learned.

### 2026-12-12 · Base model candidates (Task 4.2), final pick after the baseline (4.4)
Checked on the Hugging Face API (licence tags) + web research.

| Role | HF model ID (Unsloth copy) | Licence | Why |
|---|---|---|---|
| **Primary / start** | `Qwen/Qwen2.5-Coder-1.5B-Instruct` (`unsloth/Qwen2.5-Coder-1.5B-Instruct`) | Apache-2.0 | Code-specialist pretraining (SQL-aware); several public SFT/GRPO-on-Spider projects with the same recipe to compare against; fast on T4; ~1 GB Q4 GGUF for the CPU demo |
| Candidate | `Qwen/Qwen3-1.7B` (thinking disabled) | Apache-2.0 | Newer general model, similar size: tests "specialist vs newer generalist" |
| **Scale-up / final** | `Qwen/Qwen3-4B-Instruct-2507` (`unsloth/Qwen3-4B-Instruct-2507`) | Apache-2.0 | Official Unsloth Kaggle GRPO notebook exists for Qwen3-4B; "Instruct-2507" = non-thinking variant (matches our no-reasoning decision); still ≤ 4B for the GGUF demo |
| **Rejected** | `Qwen/Qwen2.5-Coder-3B-Instruct` | **other (Qwen Research, non-commercial)** | Publishing a public fine-tune under a research licence is awkward for a portfolio |

- **Reference numbers (community, not controlled; different prompts/subsets):** Qwen2.5-Coder-1.5B + GRPO with execution reward on Spider dev: 62.2 → 70.2 (github.com/LL333111/rl-text2sql); QLoRA SFT on one T4: 68.5 → 74.1 (github.com/sgupta005/sqlsmith). Specialised small-model papers reach ~79–85% on Spider with heavier methods (SLM-SQL, FINER-SQL).
- **Risk noted:** Reward-SQL (arXiv 2505.04671) observed reward hacking and volatile training with GRPO on Qwen2.5-Coder-1.5B-Instruct. Covered by our anti-hacking tests + rollout reading.
- **Plan:** Task 4.4 scores all three candidates on eval_300 (inference only, cheap). Pick the GRPO base from measured numbers, not reputation.

### 2026-12-12 · Python 3.13 (Kaggle moved)
- First Kaggle run failed: `Package 'sqlagent' requires a different Python: 3.13.16 not in '<3.13,>=3.11'`. Kaggle's image is now **Python 3.13**.
- **Fix:** `requires-python = ">=3.11,<3.14"`; local `.python-version` → `3.13` so laptop == Kaggle. All 201 tests pass on 3.13 and 3.11.
- Notebook cell 2 now `%cd /kaggle/working` before `rm -rf` + clone, so re-running it works.
- **Lesson:** environments drift; pin and verify (the "Hello Kaggle" notebook exists exactly to catch this before training).

### 2026-12-12 · Kaggle environment verified (Task 4.1); precision = fp16
- `00_hello_kaggle.ipynb`: clone + install + HF secret + Spider download + **201 tests pass on Kaggle**; rebuilt eval_300 == committed file.
- GPUs: 2 × Tesla T4, 15.6 GB, compute capability 7.5 (Turing).
- `torch.cuda.is_bf16_supported()` printed **True**, but that counts **software emulation**; the T4 has no bf16 tensor-core support (`including_emulation=False` → False). **Decision: fp16.** Notebook now prints both checks.

### 2026-12-12 · Evaluation protocol (Task 4.3)
- **Greedy decoding** (`do_sample=False`) for every eval: deterministic, so a score difference means a model difference, not dice. (Training uses temperature > 0 because GRPO needs variety; eval needs repeatability.)
- **Model-agnostic examiner:** `eval.py` only sees a `generate_fn`, so it's tested on the laptop with fake models (incl. a perfect oracle on the real eval_300 = 100%).
- **Reported per run:** execution accuracy (headline), strict format %, parsed %, executable %, mean reward, seconds/question (batched throughput, not single-request latency), reason counts, and accuracy on **empty-gold (13)** vs **non-empty-gold (287)** questions separately.
- **Run artifacts:** `runs/<YYYYMMDD-phase-name>/records.jsonl` + `summary.json` (with config: model id, decoding, dtype, batch size, git commit, library versions), uploaded to the private HF dataset repo `<user>/rl-sql-runs`.

### 2026-12-12 · Notebook gotcha: in-kernel import after `pip install -e .`
- `!python -m sqlagent...` worked but `from sqlagent import ...` in a cell failed (`ModuleNotFoundError`): the Jupyter kernel computed `sys.path` at startup, before the editable install added its `.pth` entry; `!` commands start fresh processes and see it.
- **Fix:** setup cell does `sys.path.insert(0, '/kaggle/working/RL-SQL-AGENT/src')` + `importlib.invalidate_caches()` and imports `sqlagent` as a check. Apply to every notebook that imports in-kernel.

### 2026-12-12 · Training base: Qwen3-1.7B first, Qwen3-4B-Instruct-2507 for the final run (after Task 4.4)
- Baseline (eval_300): Coder-1.5B 46.3%, **Qwen3-1.7B 54.7%**, Qwen3-4B-2507 72.0%.
- **Qwen3-1.7B for building SFT + GRPO:** cheap/fast iterations on a T4, large headroom (54.7% → ?), more questions in the "sometimes right" zone for GRPO, fast CPU demo.
- **Qwen3-4B-Instruct-2507 for one final run** with the proven recipe, if GPU quota allows (best absolute number).
- **Drop Qwen2.5-Coder-1.5B:** worst on every metric under our prompt/format (the "specialist came last" finding).
- Qwen3-1.7B is a hybrid thinking model: always use `enable_thinking=False` in the chat template (training and eval) to match the no-reasoning decision.
- **Not repairing model output:** the 4B's trailing "." is left as a model error; SFT should remove the habit.

### 2026-12-12 · SFT set vs GRPO pool (Task 5.1)
- **SFT: 2,000 examples**, stratified by database (seed 7), all 146 train DBs. Assistant turn = strict JSON `final_answer` with the (normalized) gold SQL. Keeps empty-gold questions (the SQL is still right to imitate).
- **GRPO pool: 5,413** remaining questions: **disjoint from SFT** (memorised questions would give 8 identical correct answers → zero advantage), and only golds with 1–10,000 rows (no broken / empty / huge).
- **Why only 2,000 for SFT:** SFT's job is format; heavy SFT makes the policy overconfident (low entropy), leaving GRPO little variety to learn from. Light warm-up, then practice.

### 2026-12-12 · Contribution: audit Spider train gold answers + cleaning ablation
- **Why:** the recipe (GRPO + execution reward + Spider) is common; prior checks of related ideas showed "multi-DB counterfactual rewards" (arXiv 2611.34363) and "abstention RL" (Abstain-R1, TRUST-SQL, abstain-sql) are already published. Spider **dev** has been audited (R³, GBV-SQL, ~0.7–4.5% wrong golds); **train** appears unaudited ("training data remains largely unverified", ReViSQL 2603.20004). Noisy labels measurably hurt RLVR (2603.16140).
- **Detector:** 3 independent untrained models (Qwen2.5-Coder-1.5B, Qwen3-1.7B no-think, Qwen3-4B-2507), greedy, on the 5,413-question GRPO pool. Suspect = ≥2 models return the **same result as each other** and that result **≠ gold**. Strength = number agreeing (3 > 2). Uses our `results_match` for every comparison.
- **Validation:** human audit of ~100 suspects + ~50 random controls → precision of the flag and a rough base error rate. Labels: `gold_wrong`, `model_wrong`, `ambiguous`, `both_ok`.
- **Ablation:** GRPO on full pool vs pool minus flagged (or minus human-confirmed), same budget/seed, scored on eval_300.
- **Claim discipline:** "as far as I could find, Spider train had not been audited"; report precision and failures honestly.

### 2026-12-12 · Audit detector refinements after a dry run on eval_300 (Task A.2)
- Dry run with the 3 baseline runs on eval_300: **36/300 suspects**. Hand-reading the top 6: only **1** was a clear gold error (stadium "maximum capacity and the average" → gold returns one row's `average` column). The rest were **shared model mistakes** (missing JOIN → count 0; `'French'` vs data value `'France'`; extra JOINs creating duplicates) or ambiguity (DISTINCT).
- **Cause, correlated errors:** all 3 voters are Qwen models trained on similar data, so they fail the same way. Plan a **4th voter from a different family** (A.2b).
- **Difference type** added to each suspect: `degenerate` (empty / single 0 / NULL: 15 of 36), `duplicates_only` (5), `different_columns` (5), `subset`/`superset` (3), `other` (8). Human audit prioritises `other` → `subset/superset` → the rest. This both raises expected precision and gives the error typology for the write-up.

### 2026-12-12 · SFT setup (Task 5.2) and 4th audit voter (A.2b)
- **Unsloth with automatic fallback:** Unsloth's Python 3.13 support could not be confirmed (an older release said 3.13 unsupported; Kaggle is now 3.13). `02_sft.ipynb` tries `pip install unsloth`; if install/import fails it uses plain TRL + PEFT + bitsandbytes (4-bit NF4 QLoRA). Either way: LoRA r=16, α=32, all attention + MLP projections, lr 2e-4, eff. batch 16 (4×4), 1 epoch ≈125 steps, fp16, max length 2048.
- **Prompt/completion format** (`sft_format.to_prompt_completion`): prompt rendered with the *same* `apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)` call eval uses, so train/test prompts are identical by construction (Qwen3's template inserts an empty `<think></think>` block when thinking is off). Completion = JSON answer + `eos_token`; `completion_only_loss=True`.
- **Smoke first:** `SMOKE = True` → 10 steps + 20 eval questions to prove the environment before the real run.
- **4th voter:** `microsoft/Phi-4-mini-instruct` (MIT, 3.8B, ungated, different family). Rejected: Gemma-3-4B / Llama-3.2-3B (gated, custom licences). Backup: SmolLM3-3B (Apache-2.0). Added to A1 with a `RUN_ONLY` switch.
- `generate.wrap_model()` added (wraps an in-memory model for eval); tokenizes with `add_special_tokens=False` because the chat template already contains them (no change for Qwen tokenizers, which add none).
