# Results Log

Every eval or training run, including failed ones. Numbers exactly as measured; never rounded in our favour.

Run ID format: `YYYYMMDD-phase-shortname` (e.g. `20261215-baseline-qwen1.5b`).

---

## Summary table (eval_300, Spider dev)

| Run ID | Model | Stage | Exec accuracy | Valid format | Executable | Avg latency | Notes |
|---|---|---|---|---|---|---|---|
| – | – | – | – | – | – | – | – |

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
