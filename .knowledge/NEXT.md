# Next session (updated 2026-12-15)

## Where we stopped
- Results final: SFT-all 69.3% -> SFT-all + GRPO 71.3% on dev-1,032 (p = 0.010). Best eval_300: 69.7%.
- Export done: public `sakethwithanH/rl-sql-qwen3-1.7b-GGUF` (Q4_K_M 1.11 GB, Q8_0 1.83 GB). CPU eval_300 67.7%, 3.9 s/q. Model card row corrected 2026-12-15.
- Demo (`src/sqlagent/agent.py`, `app/app.py`) tested locally with the real GGUF: 3/3 correct, 1.2-2.0 s. **Not online.**
- `report/rl-sql-report.tex` pushed (compile on Overleaf). `.knowledge/WALKTHROUGH.md` local only.

## 2026-12-16: user chose to publish now (lessons continue afterwards).
- Pushed report + README findings (4eb579f). Model card: audit line corrected + report link. WALKTHROUGH.md stays local (.git/info/exclude).
- Demo NOT hosted (HF Gradio Spaces need PRO; user declined Vercel). README: local run instructions. Findings post draft: `posts/findings.md`.
- Remaining: Overleaf PDF (user), post on LinkedIn (user), optional lessons.

## Lessons (optional, user's pace)
Lessons (one step per message, real project examples, optional quick check):
- Done: 0 language model, 1 tokenization, 2 chat template (+ side notes: instruct vs base model; we used post-trained `Qwen/Qwen3-1.7B`, not `-Base`).
- **Next: Step 3 Generation** (greedy vs sampling, temperature, max_new_tokens, stop token).
- Then: 4 data prep, 5 marking/reward, 6 baseline, 7 training basics (loss, gradient, lr, batch, grad accum, step, epoch, warmup), 8 LoRA/QLoRA, 9 SFT, 10 RL/GRPO, 11 our GRPO runs, 12 controls + statistics, 13 export, 14 demo agent, 15 the report.

## After the lessons (user decides)
1. Commit + push report and walkthrough; compile PDF on Overleaf.
2. Put the demo Space online (`uv run python app/build_space.py --push`, public).
3. Audit A.2b–A.5: **skipped by the user (2026-12-15)** → future work in report/walkthrough. Public model card still says "a hand audit is in progress" → update if the user approves.
4. Posts, README.
