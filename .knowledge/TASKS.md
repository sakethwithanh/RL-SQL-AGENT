# Task Tracker

Work **one task at a time**. Each task is small (roughly 30–90 min) and has a clear "done when".
Tick `[x]` when done. Stages map to the phases in `PLAN.md`.

**After every task (definition of done):**
1. Task check passes (tests / numbers).
2. `SYSTEM.md` updated: diagram status + component table.
3. `RECIPE.md` updated: exact steps to rebuild this task from scratch.
4. Concept note added/updated in `concepts/` if a new idea was learned.
5. Tick `[x]` here, commit, push.

Legend: 💻 laptop (no GPU) · ☁️ Kaggle GPU · 🤗 Hugging Face · 📝 writing/learning

---

## Stage 0: Setup 💻
Goal: an empty but working project you can test and push.

- [x] **0.1 Repo init** · `git init`, `.gitignore`, README stub.
  Done when: `git status` is clean after the first commit.
- [x] **0.2 Python project** · `pyproject.toml` (uv, Python 3.11), `src/sqlagent/__init__.py`, `tests/`.
  Done when: `uv run python -c "import sqlagent"` works.
- [x] **0.3 Test runner** · pytest configured, one trivial test.
  Done when: `uv run pytest` passes.
- [x] **0.4 Docs skeleton** · `.knowledge/decisions.md`, `.knowledge/results.md`, `.knowledge/concepts/`, `posts/`, `.env.example`.
  Done when: files exist with headings/templates.
- [x] **0.5 Accounts** 📝 · GitHub repo (public), Kaggle (phone-verified for GPU), HF write token in `.env` + Kaggle Secret.
  Done when: first push to GitHub works, and `HF_TOKEN` is saved in `.env` (verified via HF whoami). Kaggle Secret is added in Task 4.1.

## Stage 1: Data 💻
Goal: Spider downloaded, understood, and converted to clean JSONL.

- [x] **1.1 Download Spider** · into `data/raw/` (git-ignored). Record licence + citation in README.
  Done when: train/dev JSON files and the `database/` folder exist locally.
- [x] **1.2 Explore the data** 📝 · Look at 10 examples, open 2 databases, run 3 gold queries by hand.
  Done when: you can explain what `db_id`, `question` and `query` mean.
- [x] **1.3 Schema to text** · `schema.py` turns a SQLite DB into compact prompt text, with tests.
  Done when: tests pass and the output for one DB looks readable.
- [x] **1.4 Build JSONL** · `data_prep.py` writes `data/train.jsonl` and `data/dev.jsonl`.
  Done when: row counts match Spider and each row has all 5 fields.
- [x] **1.5 Eval subset** · seeded random 300 dev examples saved to `data/eval_300.jsonl`.
  Done when: running twice gives an identical file.

## Stage 2: Safe SQL executor 💻
Goal: a sandbox where model-written SQL can't hurt anything or hang.

- [x] **2.1 Write tests first** · `tests/test_db.py`: read-only, SELECT/WITH only, multi-statement rejected, timeout, row cap.
  Done when: tests exist and fail (nothing is implemented yet).
- [x] **2.2 Implement `db.py`** · read-only URI, statement check, progress-handler timeout, row cap.
  Done when: all of 2.1 passes.
- [x] **2.3 Gold sanity check** · run every dev gold SQL through the executor.
  Done when: the failure count is reported, with reasons. (Known: 3 gold queries already error in raw Spider; found in Task 1.4.)

## Stage 3: Parsing + rewards 💻 (the heart of the project)
Goal: a scoring system that is correct and hard to cheat.

- [x] **3.1 Tools + prompts** · `tools.py` (4 tool schemas), `prompts.py` (system prompt).
  Done when: the prompt for one example prints and reads well.
- [x] **3.2 Parsing** · `parsing.py` extracts a JSON tool call from model text, tests first.
  Done when: tests pass for valid, broken, extra-text and multiple-call cases.
- [x] **3.3 Result comparison** · multiset compare, order-aware if gold has `ORDER BY`, float/NULL normalising, tests first.
  Done when: tests pass.
- [x] **3.4 Reward functions** · format / executes / match (+ efficiency stub), with anti-hacking tests.
  Done when: every checklist item in PLAN §7 has a passing test.
- [x] **3.5 Validate on gold** · gold SQL scored against itself on eval_300.
  Done when: ≥ 99% score 1.0, and the failures are explained.

## Stage 4: Kaggle + baseline ☁️
Goal: prove the Kaggle pipeline works and measure the untrained model.

- [x] **4.1 Hello Kaggle** · notebook: GPU on, clone repo, `pip install -e .`, read HF secret, `nvidia-smi`.
  Done when: all cells run green.
- [x] **4.2 Choose base model** 📝 · check the Unsloth GRPO-supported list; record the choice in `.knowledge/decisions.md`.
  Done when: the exact HF model ID is recorded with a reason.
- [x] **4.3 `eval.py`** · single-turn eval loop; smoke test on laptop CPU with 3 examples.
  Done when: it prints accuracy / format% / exec% / latency for 3 examples.
- [x] **4.4 Baseline run** · `01_baseline_eval.ipynb` on eval_300, **3 candidates** (Qwen2.5-Coder-1.5B, Qwen3-1.7B no-think, Qwen3-4B-Instruct-2507).
  Done when: numbers are in `.knowledge/results.md`.
- [x] **4.5 Post #1** 📝 · `posts/phase-2.md`.

## Stage 5: SFT warm-up ☁️
Goal: model reliably outputs the correct tool-call format.

- [x] **5.1 SFT data** · `sft_data.py` builds about 2k chat examples; inspect 5 by eye.
  Done when: the JSONL exists and the examples look right.
- [x] **5.2 Run the official Unsloth SFT notebook unchanged** 📝 · learn the environment and pin versions. _Done via our own `02_sft.ipynb` SMOKE run instead (2026-12-12): Unsloth works on Py 3.13._
  Done when: it finishes on Kaggle T4, and versions are noted in `decisions.md`.
- [x] **5.3 Short SFT run** · ~50 steps, checkpoint pushed to HF Hub (private).
  Done when: the checkpoint is visible on HF and resume-from-Hub works.
- [x] **5.4 Full SFT run + eval** · on eval_300.
  Done when: format validity ≥ 95%, and numbers are in `results.md`.
- [ ] **5.5 Post #2** 📝

## Stage A: Audit Spider train (our contribution) ☁️💻📝
Goal: find wrong gold answers in the GRPO pool, measure how reliable the detection is, publish the list, and test whether cleaning helps GRPO.

- [x] **A.1 Cross-model predictions** ☁️ · 3 untrained models answer all 5,413 GRPO-pool questions (greedy), results to HF Hub.
  Done when: 3 runs uploaded (`<date>-audit-<model>`).
- [x] **A.2 Flag suspects** 💻 · `audit.py`: per question compare gold vs each model's result; flag when ≥2 models agree with each other but not with gold; label difference type (`other / subset / superset / different_columns / duplicates_only / degenerate`); rank likely-real errors first.
  Done when: flag list saved + counts by type; tests pass. Done 2026-12-12 with 3 voters: 612 suspects (98 strong). Re-run after A.2b adds the 4th voter.
- [-] **A.2b (skipped 2026-12-15, future work) 4th, non-Qwen voter** ☁️ · all 3 voters are Qwen (correlated errors). Add a different-family model (e.g. Phi-4-mini / SmolLM3; check licence + T4 fit) to A.1.
- [-] **A.3 (skipped 2026-12-15, future work) Audit tool + human labels** (page built: `python -m sqlagent.label_page` → 60 strong + 40 medium + 50 controls, seed 7, shuffled; labels pending) 💻📝 · simple local page: question, schema, gold SQL + result, model SQL + result → label `gold_wrong / model_wrong / ambiguous / both_ok`. You label ~100 flagged + ~50 random controls.
  Done when: labels saved.
- [-] **A.4 (skipped 2026-12-15, future work) Measure + publish** 💻🤗 · precision of the flag, error typology with examples, estimated noise rate; publish HF dataset (CC BY-SA 4.0, attribution).
  Done when: numbers in `results.md`, dataset public, post draft.
- [-] **A.5 (skipped 2026-12-15, future work) Cleaning ablation** ☁️ · (inside Stage 6) GRPO on full pool vs pool − flagged, same budget/seed; compare on eval_300.
  Done when: both runs evaluated; honest analysis written (including "no difference" if so).

## Stage 6: GRPO single-turn ☁️
Goal: RL improves the model past SFT (or we explain honestly why not).

- [~] **6.1 Run the official Unsloth GRPO notebook unchanged** _(replaced by our own tiny run in `03_grpo.ipynb`, same as 5.2)_ 📝 on a Kaggle T4.
  Done when: it trains a few steps; versions are pinned.
- [x] **6.2 Reward adapters + rollout logger** · wrap rewards in the TRL signature; log 10 rollouts every N steps.
  Done when: a CPU test calls the wrappers with fake completions.
- [x] **6.3 Difficulty filter** · sample the SFT model 4× per train question; keep those it gets right 1–3 times out of 4.
  Done when: the filtered set is saved, with its size recorded.
- [x] **6.4 Tiny GRPO run** · ~20 steps.
  Done when: seconds/step, peak memory and 10 read-through rollouts are recorded.
- [x] **6.5 Fix + tune** · patch any reward hacks seen; adjust LR, generations, length.
  Done when: a second tiny run looks sane.
- [x] **6.6 Long GRPO run** · checkpoints to Hub every ~50 steps, resumable.
  Done when: planned steps are complete.
- [x] **6.7 Eval + analysis** · SFT vs SFT+GRPO on eval_300.
  Done when: results and a written analysis are in `results.md`.
- [ ] **6.8 Posts #3, #4** 📝 · reward-hacking story and results table.

- [x] **6.9 Traditional-training comparison (SFT-only control)** ☁️ · done 2026-12-14: A 63.3% (tie with GRPO, p=0.65), B 68.3% (ahead of GRPO, p=0.21) · see results.md · answers "is RL better or worse than plain fine-tuning with the same budget?". Notebook `02b_sft_compare.ipynb` (to build), two runs, eval_300 after every epoch:
  - **A · same questions:** start from the SFT adapter, SFT on the **same 1,061 filtered questions** GRPO trained on (gold SQL as the answer), 3 epochs, lr 2e-4. Same start + same questions, only the learning method differs → the cleanest comparison.
  - **B · all data:** from the base model, SFT on **all ~8,656 usable train questions**, 2 epochs (~55 min, about GRPO's 100 min of compute). The strongest "traditional" baseline.
  - Reuse: `sft_data.to_sft_example`, `sft_format.to_prompt_completion`, SFT settings from `02_sft.ipynb` cell 7; filtered list = `rl-sql-runs/runs/20261213-grpo-tiny-qwen3-1.7b/grpo_filtered.jsonl`.
  - Report: exam accuracy per epoch, McNemar vs GRPO-long (194/300), "no such column" counts. Honest either way.
- [x] **6.10 GRPO on top of control B** ☁️ · done 2026-12-15: dev-1,032 69.3% → **71.3%** (p = 0.010); eval_300 69.7%. Best model → export. Start = B epoch 1 (68.3%); refilter with that model; 200 GRPO steps; eval_300 at 100/200; **full dev-1,034 exam** for start vs final. Answers "does RL add on top of the best ordinary training?".

## Stage 7: Export ☁️🤗
- [~] **7.1 Merge + GGUF** · notebook `05_export_gguf.ipynb` built (commit 62dd901): 16-bit merge → q4_k_m + q8_0 → CPU exam with llama-cpp-python → **public** `sakethwithanH/rl-sql-qwen3-1.7b-GGUF` + model card. **Not run yet.**
- [ ] **7.2 CPU test** 💻 · llama-cpp-python loads the GGUF and answers 1 question.
- [ ] **7.3 Model card** · task, data, recipe, eval table, limitations, licence.

## Stage 8: Demo 💻🤗
- [~] **8.1 LangGraph agent** · built 2026-12-14 as `src/sqlagent/agent.py` (generate → run SQL → on error show it to the model and retry, max 3 turns; same prompt as training), 6 tests. Local check with the real Q4_K_M GGUF passed 2026-12-15: 3/3 correct on the first turn, 1.2–2.0 s each (8-thread laptop CPU).
  Done when: it answers 3 questions end-to-end locally.
- [~] **8.2 Gradio UI** · `app/app.py` built + smoke-tested with a fake model (`DEMO_FAKE_MODEL=1`). `app/build_space.py` assembles `app/dist/` (6 Spider dev DBs, example questions, pinned requirements, Space README with Spider credit); `--push` uploads to the **public** Space `sakethwithanH/rl-sql-agent`.
- [-] **8.3 Deploy Space** · skipped 2026-12-16: HF now requires PRO for Gradio/Docker Spaces on free CPU (402 on create). User chose: no hosted demo; README has local run instructions. Vercel options (server function / in-browser WASM) noted, not built.
  Done when: the public URL works and a reply takes < ~30 s.
- [ ] **8.4 Post #5** 📝

## Stage 9: Write-up 📝
- [ ] **9.1 README** · overview, Mermaid diagram, recipe, results, reproduce steps, links.
  Done when: a stranger could reproduce the results.

## Stretch (only if time + quota allow)
- [ ] **S.1** Multi-turn env (`env.py`) + multi-turn GRPO
- [ ] **S.2** Scale to a 3–4B model
- [ ] **S.3** BIRD mini-dev as a second benchmark
