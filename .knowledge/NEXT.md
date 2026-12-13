# Next session (written 2026-12-13)

## Where we stopped
- GRPO long run done: **64.7%** on eval_300 (SFT 56.7%, untrained 54.7%; vs SFT p = 0.003). Plateau after step 100.
- Export notebook `05_export_gguf.ipynb` is built and pushed but **not run yet**. It publishes the GGUF **publicly**.
- A.3 labelling page built: open `data/label/audit_label.html` (rebuild: `uv run python -m sqlagent.label_page`), label 150 cards, save the download as `data/label/audit_labels.json`.

## Do next, in order
1. **6.9 SFT-only comparison** (user request): build `notebooks/02b_sft_compare.ipynb` (plan in TASKS.md 6.9), run on Kaggle (~1.5 h). Can run right after or before export.
2. **GRPO with more questions:** filter the remaining 3,413 pool questions (~2.5 h; ~53% expected to pass → ~1,800 more) and run GRPO on all ~2,900 from the SFT adapter (~3 h). Goal: get past the 64.7% plateau (the long run only ever saw 1,061 questions). Export the better model.
3. **Run 05 export** on Kaggle (~1.5 h) → check GGUF CPU accuracy vs 64.7%, CPU s/question.
4. **Stage 8 demo:** LangGraph agent + Gradio on a free HF Space, using the q4_k_m GGUF and `sqlagent.generate.wrap_llama_cpp`.
5. Stage A: user labels (A.3) → A.4 precision + publish → A.5 cleaned-pool GRPO ablation.
6. **Final exam on all 1,034 dev questions** (not just 300) for every model: untrained, SFT, SFT-compare A/B, GRPO. ~5 min per model on GPU (0.3 s/q). 300 → ±5.5 points margin; 1,034 → ±3. Optionally the sealed Spider test (2,147) once, at the very end.
7. Posts #2–#4, README write-up. Optional: Qwen3-4B with the same recipe if quota allows.

## GPU used this week (approx.)
A1 audit ~3 h · SFT ~0.5 h · GRPO tiny ~1.7 h · GRPO long ~2 h · misc ~1 h → **~8 h of ~30 h**.
