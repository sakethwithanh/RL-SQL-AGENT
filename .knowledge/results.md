# Results Log

Every eval or training run, including failed ones. Numbers exactly as measured; never rounded in our favour.

Run ID format: `YYYYMMDD-phase-shortname` (e.g. `20261215-baseline-qwen1.5b`).

---

## Summary table (eval_300, Spider dev)

| Run ID | Model | Stage | Exec accuracy | Valid format | Executable | Avg latency | Notes |
|---|---|---|---|---|---|---|---|
| 20261212-baseline-qwen2.5-coder-1.5b | Qwen/Qwen2.5-Coder-1.5B-Instruct | baseline | 46.3% | 0.0% | 66.7% | 0.46 s/q | 279/300 replies fenced; 85 "no such column" |
| 20261212-baseline-qwen3-1.7b-nothink | Qwen/Qwen3-1.7B (thinking off) | baseline | 54.7% | 90.3% | 86.7% | 0.37 s/q | 6 broken-JSON replies; mostly wrong results |
| 20261212-baseline-qwen3-4b-2507 | Qwen/Qwen3-4B-Instruct-2507 | baseline | 72.0% | 100.0% | 92.3% | 0.84 s/q | 15 SQL ending in "." |
| 20261212-sft-qwen3-1.7b | Qwen/Qwen3-1.7B + LoRA SFT | SFT | 56.7% | 100.0% | 83.3% | 0.31 s/q | format fixed; "no such column" 25→48 |
| 20261213-grpo-tiny-qwen3-1.7b | SFT + GRPO 30 steps | GRPO | 61.3% | 100.0% | 84.7% | 0.29 s/q | 22 fixed / 8 broken vs SFT, McNemar p=0.016 |
| 20261213-grpo-long-qwen3-1.7b | SFT + GRPO 300 steps | GRPO | **64.7%** | 100.0% | 89.3% | – | 43 fixed / 19 broken vs SFT, p=0.003; plateau after step 100 |
| 20261214-sftcmp-same-questions-qwen3-1.7b | SFT + more SFT on GRPO's 1,061 questions | SFT control A | 63.3% (best, epoch 2) | 100.0% | 84.7% | 0.29 s/q | vs GRPO-long: 20 / 24, p=0.65 (tie) |
| 20261214-sftcmp-all-data-qwen3-1.7b | base + SFT on all 8,656 train | SFT control B | 68.3% (best, epoch 1) | 100.0% | 88.3% | – | vs GRPO-long: 37 / 26, p=0.21 (not significant) |
| grpo-on-sftall-qwen3-1.7b (2026-12-14/15) | SFT-all (1 epoch) + GRPO 200 steps | SFT → GRPO | **69.7%** | 100.0% | 93.7% | – | **dev-1,032: 69.3% → 71.3%, 41 / 20, p=0.010** |

---

## Run entries

<!-- Copy this template for each run:

### <run-id>
- **Model:**
- **Stage:** baseline / SFT / GRPO / multi-turn
- **Data:** which set, how many examples
- **Key hyperparams:** lr, steps, batch, num_generations, max_len, LoRA r, ...
- **Seed:**
- **Wall time / GPU:**
- **Checkpoint:** HF Hub link
- **Metrics:** exec acc / format % / executable % / latency
- **What happened / notes:**
- **Sample outputs worth noting:**
-->

### 20261212-phase1-gold-selfcheck
- **Model:** none (answer key scored against itself, validates the reward)
- **Stage:** Phase 1 validation (Task 3.5)
- **Data:** train 8,650 / dev 1,032 / eval_300 300 (known-bad golds from Task 2.3 skipped: 9 train, 2 dev)
- **Metrics:** full marks (1.4) on **100.00%** of every split
- **Wall time:** ~8.5 s on laptop CPU (≈0.7 ms per score)
- **Notes:** the PLAN target was ≥ 99% on eval_300.

### 20261212-baseline-* (3 runs, one notebook)
- **Notebook:** `notebooks/01_baseline_eval.ipynb`, code commit `d52eef7`, torch 2.11.0+cu130, transformers 5.20.2, Tesla T4, fp16, greedy, max_new_tokens 256, single-turn mode.
- **Data:** `data/eval_300.jsonl` (300 questions, 20 dev DBs; 13 empty-gold).
- **Artifacts:** private HF dataset `sakethwithanH/rl-sql-runs` → `runs/<run_id>/{records,summary}.json*`.

| Model | Exec acc | Strict fmt | Parsed | Executable | Mean reward | s/q (batched) | Empty-gold acc (n=13) | Non-empty acc (n=287) | Reasons |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-Coder-1.5B-Instruct (bs 16) | **46.3%** | 0.0% | 96.7% | 66.7% | 0.597 | 0.46 | 61.5% | 45.6% | match 139, sql_error 90, wrong_result 61, unparseable 10 |
| Qwen3-1.7B, thinking off (bs 16) | **54.7%** | 90.3% | 98.0% | 86.7% | 0.901 | 0.37 | 92.3% | 53.0% | match 164, wrong_result 96, sql_error 34, unparseable 6 |
| Qwen3-4B-Instruct-2507 (bs 8) | **72.0%** | 100.0% | 100.0% | 92.3% | 1.105 | 0.84 | 69.2% | 72.1% | match 216, wrong_result 61, sql_error 23 |

- **Solved by ≥1 of the 3 models:** 242/300 (80.7%). By all 3: 95/300.
- **Failure reading (rollouts read by hand):**
  - Coder-1.5B: wraps 279/300 replies in ```json fences (strict format 0%); 85 "no such column" (hallucinated columns); 10 replies are prose explanations with no JSON.
  - Qwen3-1.7B: a few malformed JSON replies (stray `"}` / `]`) → 0 total by design; errors mostly *wrong results* (valid SQL, wrong logic).
  - Qwen3-4B: clean format; 15 SQL errors are **a trailing "." after the query** (`... = 'Alton'.`), not our bug; wrong results are subtle (extra columns, DESC vs ASC, COUNT instead of id).
- **Comparison to public numbers:** community repos report ~62% for Qwen2.5-Coder-1.5B on Spider dev with different prompts; our strict JSON tool-call format is harder for it.

### 20261212-audit-* (Stage A.1, 3 runs, notebook A1_audit_predictions)
- **Data:** `data/grpo_pool.jsonl` (5,413 Spider train questions), single-turn, greedy, max_new_tokens 256, fp16, one T4. Interactive session (~3.5 h).
- **Per model (pool):**

| Model | Exec acc | Strict format | Executable | s/question |
|---|---|---|---|---|
| Qwen3-1.7B (no-think) | 55.4% | 90.0% | — | 0.44 |
| Qwen2.5-Coder-1.5B | 48.1% | 0.0% | 68.1% | 0.56 |
| Qwen3-4B-Instruct-2507 | 72.7% | 99.8% | 94.1% | 1.00 |

  Pool accuracy tracks the eval_300 baseline (54.7 / 46.3 / 72.0), so eval_300 is representative.
- **Audit (3 voters, `python -m sqlagent.audit`):** gold_supported 4,307 · no_consensus 494 · contested 184 · medium 330 · **strong 98**. Suspects 612 (11.3%), 158 with empty consensus.
  - strong by type: degenerate 42 · other 29 · different_columns 13 · subset 7 · duplicates_only 5 · superset 2.
- **Quick read of 8 strong/other suspects:** ~5 look like real gold errors (JOIN on `genre_id` instead of `album_id` ×2, aggregate without GROUP BY ×2, wrong table for "registered"); 1 ambiguous (extra `billing_country = "USA"` filter); 1 gold likely right ("highest rank" = `min(rank)`); 1 unclear. Not a measurement — A.3 hand-labelling gives the real precision.

### 20261212-sft-qwen3-1.7b-smoke (Task 5.2/5.3, not uploaded)
- Qwen/Qwen3-1.7B, 4-bit QLoRA via Unsloth 2026.12.8, LoRA r16 α32 all proj, lr 2e-4, batch 4×4, **10 steps** (160 examples), fp16, T4.
- Loss 1.46 → 0.46 (min 0.35 at step 9). 0.7 min train, peak GPU 8.9 GB. Trainable 17.4M / 1.74B (1.00%).
- Eval on first **20** eval_300 questions: exec acc 55.0% · strict format 95.0% · executable 85.0% · {match 11, wrong_result 6, sql_error 2, unparseable 1}. n=20 → too small to compare; purpose was pipeline proof only.

### 20261212-sft-qwen3-1.7b (Task 5.4)
- **Recipe:** Qwen/Qwen3-1.7B, 4-bit QLoRA (Unsloth 2026.12.8), LoRA r16 α32 dropout 0 on q/k/v/o/gate/up/down, lr 2e-4 linear, warmup 5%, batch 4 × grad-accum 4 = 16, **1 epoch = 125 steps** on `data/sft_train.jsonl` (2,000), completion-only loss, fp16, max_len 2048, seed 3407. Code commit 0ff1b58. Adapter: private `sakethwithanH/rl-sql-qwen3-1.7b-sft` (with `train_config.json`).
- **Loss:** 1.24 (step 5) → ~0.14 (last 3 logs).
- **eval_300 (greedy):** exec acc **56.7%** (170/300) · strict format **100.0%** · parsed 100% · executable 83.3% · mean reward 0.933 · 0.31 s/q. Empty-gold acc 53.8% (n=13; baseline 92.3%) · non-empty 56.8% (baseline 53.0%).
- **vs baseline (54.7%, 164/300):** +6 questions net, but **45 fixed, 39 broken**. McNemar (45 vs 39): χ² ≈ 0.30, p ≈ 0.58 → **accuracy change not significant**. Format change is real (90.3% → 100%, 6 unparseable → 0).
- **Error shift:** "no such column" **25 → 48**; "misuse of aggregate" 7 → 2. SFT copied Spider's *style* (T1/T2 aliases, snake_case guesses like `pet_type` for `PetType`) without improving schema grounding → more invented columns. Executable 86.7% → 83.3%.
- **Takeaway:** SFT did its job (format) and nothing more. Grounding errors are exactly what the execution reward penalises → GRPO's job.

### 20261213-grpo-tiny-qwen3-1.7b · difficulty filter + tiny GRPO (Tasks 6.3–6.5)
- **Code:** commit 1c5e155 · notebook `03_grpo.ipynb` · start point = SFT adapter.
- **Filter:** 2,000 pool questions (60 of 5,413 dropped for prompts > 1,536 tokens) × 4 samples at temperature 1.0. Pass accuracy 45.3 / 45.7 / 47.1 / 45.9%. Histogram (#correct of 4 → questions): 0→554, 1→351, 2→343, 3→367, 4→385. **Kept 1,061 (53%).** Took **81 min** (estimate was 40), so the long run reuses this list instead of refiltering.
- **Tiny GRPO:** 30 steps × 2 questions × 8 answers, lr 5e-6, beta 0, max 128 completion tokens. **6.1 min (12 s/step).** `frac_reward_zero_std` 0 on most steps (filter works). Format reward ≈ 0.2 throughout; match reward noisy 0.13–0.88 per step (only 2 questions/step). Completion length 58 → ~40 tokens. 2 steps with 12–19% truncated completions.
- **Rollouts (60 read):** no reward hacking seen. All completions are a single clean `final_answer` call. Errors are ordinary wrong tables (e.g. `avg(UnitPrice) FROM ALBUM`).
- **eval_300:** **61.3%** (184/300) vs SFT 56.7% (170). Format 100%, executable 84.7% (SFT 83.3%), mean reward 0.983. Empty-gold 61.5% (n=13). vs SFT: **22 fixed, 8 broken, exact McNemar p = 0.016**.
- **Caveats:** one seed; only 60 training questions seen; part of the gain may come from shorter, simpler SQL (mean predicted SQL 105 → 92 chars).
- **6.5 decision:** nothing to fix. Long run = same hyperparameters, 4 questions/step (less noisy updates), 300 steps (~1.1 epochs over the 1,061 kept).

### 20261213-grpo-long-qwen3-1.7b · long GRPO run (Tasks 6.6–6.7)
- **Code:** commit be31f6e · notebook `03b_grpo_long.ipynb` · start = SFT adapter · 1,061 filtered questions from the tiny run.
- **Setup:** 300 steps × 4 questions × 8 answers (1,200 question visits ≈ 1.1 epochs), lr 5e-6 constant (5% warmup), beta 0, max 128 completion tokens. **100.4 min, ~19 s/step**, no resume needed. Checkpoints every 50 steps → private `rl-sql-qwen3-1.7b-grpo/checkpoints/`.
- **Training curve (50-step means):** reward 0.883 → 0.969 → 1.059 → 1.064 → 1.086 → 1.128; match 0.54 → 0.75; `frac_reward_zero_std` 0.14 → 0.41 (more groups all-right/all-wrong as the model masters training questions → less learning signal); completion length 47 → 43 tokens; truncation < 1%.
- **eval_300 curve:** step 100 **64.7%** · step 200 **65.3%** · step 300 **64.7%**. Executable 88.0 → 89.3 → 89.3%. **Exam accuracy plateaus after step 100 while training reward keeps rising** → later steps fit the training questions (second pass over them starts ~step 265), not general skill.
- **Headline (step 300, chosen in advance):** **64.7%** (194/300), format 100%, executable 89.3%, sql_error 50 → 32 vs SFT. Empty-gold 76.9% (n=13).
- **Significance (exact McNemar):** vs SFT 43 fixed / 19 broken, **p = 0.003**; vs untrained 48 / 18, **p = 0.0003**; vs tiny run 25 / 15, p = 0.15 (not significant).
- **Rollouts (300 checked by script, samples by eye):** 296 / 300 a single clean `final_answer` call; 4 broken JSON (bad quote escaping or cut at 128 tokens), scored 0 (corrected 2026-12-16; earlier note said all 300). No reward hacking seen. Late errors are ordinary (wrong JOIN key, e.g. `account_id = customer_id`).
- **Takeaways:** (1) execution reward fixed what SFT couldn't: +8.0 points and fewer SQL errors; (2) most of the gain arrives in the first ~100 steps (~35 min); (3) more steps on the same 1,061 questions don't transfer → for more gain we need more/new questions, not more steps.

### 20261214-sftcmp-* · traditional-training comparison (Task 6.9)
- **Code:** commit d4f62b9 · notebook `02b_sft_compare.ipynb` · same SFT settings as Task 5.4 (QLoRA r16, lr 2e-4 linear, batch 16, completion-only loss, fp16, max_len 3072, seed 3407). Exam = eval_300, greedy, after every epoch.
- **A · same questions:** start = SFT adapter, SFT on the 1,061 GRPO-filtered questions (gold SQL as target), 3 epochs = 201 steps, **13.4 min**. Loss 0.12 → 0.025.
  - eval_300 per epoch: **62.7% · 63.3% · 62.7%** (188 / 190 / 188). Executable 84.0 / 84.7 / 83.0%.
  - vs SFT start (epoch 2): 36 fixed / 16 broken, p = 0.008 → real gain.
  - vs GRPO-long (194/300): GRPO 24 fixed / 20 broken vs A epoch 2, **p = 0.65 → tie**.
- **B · all data:** start = Qwen3-1.7B (post-trained instruct checkpoint, before our training), SFT on all 8,656 usable train questions, 2 epochs = 1,082 steps, **83.2 min**. Loss 1.40 → 0.029.
  - eval_300 per epoch: **68.3% · 68.0%** (205 / 204). Executable 88.3%. Empty-gold 100% / 92.3% (n=13).
  - vs GRPO-long: B epoch 1 37 fixed / 26 broken, **p = 0.21 → B ahead by 3.6 points, not significant** on 300 questions.
  - vs SFT (56.7%): 55 / 20, p = 0.0001.
  - Adapter not uploaded by the notebook; checkpoints are in the Kaggle version's output (`/kaggle/working/sftcmp_all-data/checkpoint-541` = epoch 1).
- **Findings:**
  1. On the **same questions**, GRPO and ordinary SFT end up level (64.7% vs 63.3%, p = 0.65). Most of the earlier gain is available without RL (more training on those questions by either method). No unfiltered-questions control, so the filter's own effect is untested.
  2. **More data beats the method:** plain SFT on all 8,656 questions (68.3%) is ahead of GRPO on 1,061 questions (64.7%). Our GRPO only ever saw ~12% of train.
  3. GRPO still needs less: only the gold *result*, never the gold SQL (relevant because some Spider train keys look wrong, Stage A).
  4. Both A and B plateau after epoch 1, like GRPO after step 100.
- **Next (6.10):** the fair RL test is GRPO **on top of B** (standard SFT → RL recipe): notebook `03c_grpo_on_sftall.ipynb`, with a full dev-1,034 exam.

### grpo-on-sftall-qwen3-1.7b · GRPO on top of SFT on all train (Task 6.10)
- **Code:** notebook `03c_grpo_on_sftall.ipynb`, first session commit 89d7a55 (start model, filter, 200 GRPO steps, eval_300 curve); crashed in the dev exam (2 dev golds return 20,662 rows > scorer cap). Re-run at commit cd17de8 skipped training and re-did the exams.
- **Start model:** SFT on all 8,656 usable train questions, **1-epoch schedule, retrained in the 03c session** (the 02b output was not attached), so not byte-identical to 02b Run B epoch 1. eval_300 68.0% (02b B epoch 1: 68.3%). Private `sakethwithanH/rl-sql-qwen3-1.7b-sft-all`.
- **Filter (start model, 2,000 pool questions × 4, 56 min):** pass accuracy 72.5 / 71.6 / 71.5 / 71.2%. Histogram 0→220, 1→149, 2→250, 3→439, 4→942. **Kept 838** (old SFT model kept 1,061: a stronger model leaves fewer "sometimes right" questions).
- **GRPO:** 200 steps × 4 questions × 8 answers, same hyperparameters as GRPO-long. Training (50-step means): reward 1.067 → 1.080 → 1.116 → 1.175; match 0.70 → 0.79; zero-std 0.23 → 0.45; length ~51 tokens. 200 logged rollouts: all clean `final_answer` calls, no reward hacking seen.
- **eval_300:** start 68.0% (204) · step 100 68.3% · **step 200 69.7% (209)**, format 100%, executable 92.0 → 93.7%, sql_error 24 → 19 (corrected 2026-12-15: an earlier note copied control B's 88.3% / 35). vs start 12 / 7, p = 0.36 (300 too small to tell).
- **Dev, all scorable questions (1,032 of 1,034):**
  - start **69.3% ± 2.8** (715) · executable 91.0% · sql_error 90
  - GRPO **71.3% ± 2.8** (736) · executable 92.9% · sql_error 72
  - **start → GRPO: 41 fixed / 20 broken, exact McNemar p = 0.0099 → significant.**
  - Empty-gold (n=49): 85.7% → 87.8%.
- **eval_300 vs other models:** vs GRPO-long (64.7%) 35 / 20, p = 0.058 · vs SFT-2k (56.7%) p < 0.001 · vs untrained 1.7B p < 0.001 · vs **untrained Qwen3-4B (72.0%) 31 / 38, p = 0.47 → no significant difference** from a model 2.3× larger.
- **Conclusion for the SFT-vs-RL question:** data matters most (SFT on all train: 56.7 → 68%). On top of the best SFT model, **GRPO adds a small but significant +2.0 points on dev** and cuts SQL errors by 20%. Same pattern as the first GRPO run (fewer SQL errors), now confirmed on 1,032 questions.
- **Best model so far → export this one** (`rl-sql-qwen3-1.7b-sftall-grpo`, repo root = step 200).
