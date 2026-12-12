# 16 · SFT (Supervised Fine-Tuning): Learning from Solved Examples

Started in Task 5.1 (`src/sqlagent/sft_data.py`).

## The analogy
Before a coaching institute lets you attempt mock tests, it hands you a **solved guide**: question → model answer, in the exact format examiners want. You copy the pattern until it's automatic.
SFT = the solved guide. The model sees full conversations and learns to produce the **last message**.

## One example
```
[system]     exam instructions (identical to eval)
[user]       schema + question
[assistant]  {"tool": "final_answer", "args": {"sql": "<gold SQL>"}}   ← what the model learns to write
```
Training loss is computed **only on the assistant part** (the answer), not on the instructions/question; the model must learn to *answer*, not to repeat the question paper.

## What SFT fixes (from our baseline)
| Baseline problem | Why SFT fixes it |
|---|---|
| Coder-1.5B wraps 279/300 replies in ```fences | every example shows bare JSON |
| Qwen3-1.7B: some broken JSON | every example is perfectly formed JSON |
| Qwen3-4B: SQL ending with "." | no example ever ends with "." |
| Extra columns (`SELECT Name, Age` for "names") | gold answers return exactly what was asked |

## What SFT can't fix well
SFT only **imitates**. It never runs SQL or sees whether an answer was right. Copying 2,000 answers teaches *style*; it doesn't teach the model to *check its own logic*. That's GRPO's job (practice + automatic marking).

## Two piles, never mixed
```
8,656 usable train questions
 ├── 2,000 → SFT   (memorise the format)
 └── 5,413 → GRPO  (practise correctness on questions NOT memorised)
```
If GRPO used SFT questions, the model would already know those exact answers → all 8 replies identical and correct → advantage 0 → **no learning**.

## Why a *light* warm-up (2,000, not 8,000)
Heavy SFT makes the model **overconfident** (low entropy): it always writes the same thing. GRPO *needs* variety among the 8 answers. So: just enough SFT to fix the format, then let practice do the rest.

## Quick check (one at a time)
1. Why is the assistant message the only part the model is trained to produce?
2. Why must SFT and GRPO questions be disjoint?
3. What can GRPO teach that SFT can't?

<details><summary>Answers</summary>

1. The model's job is answering; learning to reproduce the system prompt or question wastes capacity and could make it echo inputs.
2. Memorised questions give identical correct answers in GRPO, so zero advantage and wasted GPU time.
3. Correctness judged by *running* SQL: SFT only copies text, GRPO rewards results.
</details>
