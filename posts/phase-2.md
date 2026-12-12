# Phase 2 Post Notes: baseline (post #1)

## What was built (2–3 lines)
A reproducible examiner: every candidate model answers the same 300 unseen-database questions, each answer is executed on the real database and graded automatically. Greedy decoding, so scores are repeatable; every reply saved for inspection.

## The key numbers (eval_300, untrained)
| Model | Execution accuracy | Strict format |
|---|---|---|
| Qwen2.5-Coder-1.5B-Instruct (code specialist) | 46.3% | 0.0% |
| Qwen3-1.7B (general, thinking off) | 54.7% | 90.3% |
| Qwen3-4B-Instruct-2507 | 72.0% | 100% |
80.7% of questions are solved by at least one model → plenty of headroom.

## One thing that broke
- Kaggle silently moved to Python 3.13; the first install failed. Our "hello Kaggle" notebook caught it before any GPU time was spent.
- The 4B model ends some SQL with a full stop (`... = 'Alton'.`): 15 answers lost to punctuation. Not repaired on purpose; training should remove the habit.

## Visual suggestion
Bar chart: execution accuracy for the 3 models, with strict-format % as a second bar each. Annotate "specialist came last".

## Draft post
> I expected the code-specialist model to win. It came last.
>
> Before training a small model to write SQL with reinforcement learning, I measured three untrained candidates on the same 300 questions from databases they had never seen. Every answer is *executed* and checked against the correct result, so no human or AI judge is needed.
>
> • Qwen2.5-Coder-1.5B (code specialist): 46.3%
> • Qwen3-1.7B (general): 54.7%
> • Qwen3-4B-Instruct: 72.0%
>
> Reading the answers mattered more than the scores:
> – The specialist wrapped 279 of 300 answers in markdown fences it was told not to use, and invented column names 85 times.
> – The 4B model lost 15 answers to… a full stop at the end of its SQL.
>
> Lesson: benchmark on *your* task and *your* format before choosing a base model.
>
> Next: teach Qwen3-1.7B the format with supervised fine-tuning, then reinforcement learning with execution rewards.
