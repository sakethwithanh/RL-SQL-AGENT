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
