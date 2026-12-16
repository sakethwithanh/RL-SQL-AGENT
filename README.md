# RL-SQL: A Small Text-to-SQL Agent Trained with Reinforcement Learning

Teaching a small open model (Qwen3-1.7B) to write correct SQL by **letting it practise and grading it automatically**:
each SQL query the model writes is executed on a real database, and the reward is whether the result matches the correct answer.

**Recipe:** SFT (Supervised Fine-Tuning) → GRPO (Group Relative Policy Optimization) with verifiable, execution-based rewards → 4-bit GGUF for CPU → local demo agent (LangGraph + Gradio).

**Budget:** ₹0. Kaggle free GPUs for training, Hugging Face for hosting.

## Key findings

Full write-up: **[technical report (PDF)](report/rl-sql-report.pdf)**, LaTeX source [`report/rl-sql-report.tex`](report/rl-sql-report.tex).

1. **On the same questions, RL ≈ SFT.** GRPO on 1,061 filtered questions (64.7%) vs plain SFT on the same questions (63.3%): not significantly different (McNemar p = 0.65).
2. **Data volume matters most.** Plain SFT on all 8,656 train questions reaches 68.3%, ahead of GRPO trained on 1,061.
3. **GRPO on top of the strongest SFT model adds a small, significant gain:** 69.3% → **71.3%** on all 1,032 gradable Spider dev questions (41 fixed / 20 broken, p = 0.010). Clearest net effect: 20% fewer SQL execution errors (90 → 72), mostly invented column names; wrong-result count flat (GRPO fixed 21 wrong-logic answers but broke 12 others).
4. **Runs on a CPU:** the 4-bit GGUF (1.1 GB) scores 67.7% on `eval_300` at 3.9 s/question on 4 CPU threads.

All numbers are single training runs (one seed); see the report's limitations section.

## Results

Execution accuracy on `eval_300` (300 Spider dev questions, 20 unseen databases), greedy decoding, Kaggle T4.

| Model | Stage | Execution accuracy | Strict format | Executable |
|---|---|---|---|---|
| Qwen2.5-Coder-1.5B-Instruct | untrained baseline | 46.3% | 0.0% | 66.7% |
| Qwen3-1.7B (thinking off) | untrained baseline | 54.7% | 90.3% | 86.7% |
| Qwen3-4B-Instruct-2507 | untrained baseline | 72.0% | 100.0% | 92.3% |
| Qwen3-1.7B | + SFT (2,000 examples, 1 epoch) | 56.7% | 100.0% | 83.3% |
| Qwen3-1.7B | + SFT + GRPO (tiny: 30 steps) | 61.3% | 100.0% | 84.7% |
| Qwen3-1.7B | **+ SFT + GRPO (long: 300 steps)** | **64.7%** | 100.0% | 89.3% |
| Qwen3-1.7B | control A: + SFT + more SFT on GRPO's 1,061 questions (best epoch) | 63.3% | 100.0% | 84.7% |
| Qwen3-1.7B | control B: SFT on all 8,656 train questions (best epoch) | 68.3% | 100.0% | 88.3% |
| Qwen3-1.7B | **SFT on all train + GRPO (200 steps)** | **69.7%** | 100.0% | 93.7% |

Full dev set (1,032 of 1,034 questions): SFT on all train **69.3%** → + GRPO **71.3%** (41 fixed / 20 broken, McNemar p = 0.010).

## Links

- Model (GGUF, Apache-2.0): https://huggingface.co/sakethwithanH/rl-sql-qwen3-1.7b-GGUF
- Report: [PDF](report/rl-sql-report.pdf) · [LaTeX source](report/rl-sql-report.tex)
- Findings write-up: [`posts/findings.md`](posts/findings.md)
- Spec and progress: [`.knowledge/PLAN.md`](.knowledge/PLAN.md), [`.knowledge/TASKS.md`](.knowledge/TASKS.md), run log [`.knowledge/results.md`](.knowledge/results.md)

## Run the demo locally

The demo (LangGraph agent + Gradio page) runs on a laptop CPU with the public GGUF model (~2 s per question on 8 threads). It is not hosted online: Hugging Face now requires a paid plan for Gradio Spaces on free CPU.

```bash
uv sync --all-groups
uv run python -m sqlagent.download        # Spider (official release)
uv run python -m sqlagent.data_prep       # builds data/dev.jsonl etc.
uv run python app/build_space.py          # assembles app/dist/ with 6 demo databases
cd app/dist && uv run --project ../.. --group app python app.py   # opens http://127.0.0.1:7860
```
The first start downloads the 1.1 GB model from Hugging Face.

## Data & licence

This project uses the **Spider** dataset (Yu et al., EMNLP 2018), licensed **CC BY-SA 4.0**.
Download: `uv run python -m sqlagent.download` (official Yale release, checksum-verified). Site: https://yale-lily.github.io/spider

```bibtex
@inproceedings{Yu&al.18c,
  title     = {Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-SQL Task},
  author    = {Tao Yu and Rui Zhang and Kai Yang and Michihiro Yasunaga and Dongxu Wang and Zifan Li and James Ma and Irene Li and Qingning Yao and Shanelle Roman and Zilin Zhang and Dragomir Radev},
  booktitle = {EMNLP},
  year      = {2018}
}
```
`train_others.json` uses databases prepared by Finegan-Dollak et al. (2018) from Restaurants, GeoQuery, Scholar, Academic, IMDB and Yelp; see `data/raw/spider_data/README.txt` for those citations.

`data/eval_300.jsonl` (committed) is a 300-question subset derived from Spider dev and is shared under the same **CC BY-SA 4.0** licence.
