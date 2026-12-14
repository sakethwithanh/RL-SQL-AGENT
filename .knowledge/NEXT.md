# Next session (updated 2026-12-14)

## Where we stopped
- eval_300: untrained 54.7% · SFT 56.7% · GRPO-long **64.7%** · control A (more SFT, same 1,061 questions) 63.3% · control B (SFT on all 8,656) **68.3%**.
- Finding: on the same questions GRPO ≈ SFT (p = 0.65); more data (B) is ahead of our GRPO (p = 0.21, not significant on 300).
- `03c_grpo_on_sftall.ipynb` built, **not run**: GRPO on top of B → the real "does RL add value?" test, plus a dev-1,034 exam.
- Export notebook `05_export_gguf.ipynb` built, not run (publishes the GGUF **publicly**). It loads the old GRPO adapter: point it at the best model before running.
- A.3 labelling page: `data/label/audit_label.html` → save download as `data/label/audit_labels.json`.

## Do next, in order
1. **Run `03c`** on Kaggle (~3 h). Add the `02b` notebook output as input (has Run B's epoch-1 adapter); otherwise it retrains (+45 min).
2. Pick the best model (dev-1,034 numbers) → update `05_export_gguf.ipynb` to load it → run export.
3. **Stage 8 demo:** agent + UI are built (`src/sqlagent/agent.py`, `app/app.py`). After export: test locally with the real GGUF, then `uv run python app/build_space.py --push` (public Space; ask the user first).
4. Stage A: labels (A.3) → A.4 precision + publish → A.5 cleaned-vs-full ablation.
5. Dev-1,034 exam for the remaining models (untrained, SFT, GRPO-long, A) for the final table; optional sealed test once.
6. Posts #2–#4 (the SFT-vs-RL comparison is the strongest post), README.

## GPU used this week (approx.)
~8 h before 2026-12-14 + 02b ~1.7 h → **~10 h of ~30 h**.
