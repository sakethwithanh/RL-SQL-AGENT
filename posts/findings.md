# Findings post: does RL beat fine-tuning? (post #3/#4)

## What was built (2–3 lines)
A 1.7B model (Qwen3-1.7B) trained to write SQL two ways: SFT (Supervised Fine-Tuning, copying correct answers) and GRPO (Group Relative Policy Optimization, a reinforcement-learning method rewarded by *running* its SQL on the real database). Then the comparison most RL write-ups skip: SFT on the **same** questions RL used, and SFT on **all** the data. Free Kaggle T4 GPU, ₹0 total.

## The key numbers
| Model (Spider dev, unseen databases) | Score |
|---|---|
| Untrained Qwen3-1.7B (eval_300) | 54.7% |
| GRPO on 1,061 filtered questions (eval_300) | 64.7% |
| SFT on the **same** 1,061 questions (eval_300) | 63.3% (tie, p = 0.65) |
| SFT on **all** 8,656 questions (eval_300) | 68.3% |
| SFT on all data → **+ GRPO** (all 1,032 dev questions) | 69.3% → **71.3%** (p = 0.010) |
| Same model as a 1.1 GB 4-bit file on a CPU (eval_300) | 67.7%, 3.9 s/question |

- GRPO's clearest net effect on top of strong SFT: **fewer SQL errors** (90 → 72, mostly invented column names). The wrong-result count is flat (224 → 223) only because questions moved both ways: it fixed 21 wrong-logic answers and broke 12 others.
- No reward hacking found in 500 sampled training answers.

## One thing that broke
- My first result said "RL: +8 points!". The control run (plain SFT on the same questions) got +6.6. Most of the "RL gain" was available without RL: just more training on those questions. (I did not test unfiltered questions, so I can't say the filter itself mattered.)
- Hugging Face now requires a paid plan for Gradio Spaces on free CPU, so the live demo stays local for now.

## Visual suggestion
- Bar chart of the eval_300 table, with the "same questions" pair (64.7 vs 63.3) highlighted.
- Or a two-bar chart for the full dev set: SQL errors 90 → 72 vs wrong results 224 → 223 ("net effect: fewer crashes").

## Draft post
> Is reinforcement learning better than plain fine-tuning? I tested it fairly on a small model. Mostly: no. But not quite never.
>
> I trained Qwen3-1.7B to turn English questions into SQL, on a free Kaggle GPU. Two methods:
> • Fine-tuning (SFT): copy the correct SQL.
> • RL (GRPO): write 8 attempts, run each one on the real database, reward the ones whose result is right. No human labels, no judge model.
>
> My first RL run looked great: 56.7% → 64.7%. Then I ran the control that's easy to skip: plain fine-tuning on the exact same questions. 63.3%. Statistically a tie. Most of the "RL gain" came from extra practice on those questions, not from RL itself.
>
> What I found:
> 1. Data beats the method. Fine-tuning on all 8,656 questions reached 68%.
> 2. RL on top of that still helps, a little: 69.3% → 71.3% on all 1,032 held-out questions (Spider dev, p = 0.01).
> 3. Its clearest effect: SQL errors fell 20%, mostly made-up column names. The reward punishes SQL that crashes, and that's where the net gain shows.
>
> The final 1.7B model is in the same range as an untrained model 2.3× its size, and runs on a laptop CPU as a 1.1 GB file.
>
> Model (free, Apache-2.0): https://huggingface.co/sakethwithanH/rl-sql-qwen3-1.7b-GGUF
> Code, every run log and a full technical report: https://github.com/sakethwithanh/RL-SQL-AGENT
>
> Single runs, one seed each: treat 1–2 point gaps on small test sets as noise. The report lists every limitation.
>
> #MachineLearning #ReinforcementLearning #LLM #TextToSQL
