# 15 · Evaluation: Running a Fair Exam

Learned in Task 4.3 (`src/sqlagent/eval.py`, `src/sqlagent/generate.py`).

## The analogy
Every student gets the **same paper** (eval_300), the **same rules**, and the **same strict examiner** (our reward). Their answer sheets are **kept** (records) so anyone can re-check the marking.

## The examiner doesn't care who the student is
`evaluate()` takes any function "prompts in → replies out". Real GPU model, fake test model, an API model later: all are graded the same way.
That's why we could test the examiner fully on a laptop: a **fake perfect model** (an "oracle" that looks up the gold answer) must score 100% on the real eval_300, and it does.

## Greedy decoding: why temperature 0 for eval
- **Training (GRPO):** temperature > 0 → 8 *different* answers per question → something to compare.
- **Eval:** temperature 0 (**greedy**: always the most likely next token) → the *same* answers every run.
If eval used randomness, running the same model twice could give 61% then 64%, so you couldn't tell whether a +3% after training was real.

## What we report, and why each number exists
| Metric | Question it answers |
|---|---|
| **Execution accuracy** | Is the answer right? (headline) |
| Valid format (strict) | Does it follow the output format exactly? (SFT should push this to ~100%) |
| Parsed | Could we find a tool call at all? |
| Executable | Is the SQL at least valid? |
| Mean reward | The number training will chase |
| Seconds per question | Will the demo be fast enough? |
| Reasons | *Why* it fails: format? SQL errors? wrong results? |
| Empty-gold vs non-empty-gold accuracy | Is it "winning" by returning nothing? (Task 2.3 trap) |

## Batched generation (engineering details)
- Many prompts at once = much faster on a GPU. Prompts have different lengths, so they're **padded**; decoder-only models must be padded on the **left**, so every reply starts right after its prompt.
- We keep only the **new tokens** (drop the prompt) before decoding the reply.
- `seconds/question` is **batched throughput** (time per batch ÷ batch size), not one user's wait time. The demo (one user, CPU) will be slower.

## Reproducibility package for every run
`runs/<run_id>/summary.json` stores the config: model id, decoding, dtype, batch size, **git commit**, torch/transformers versions, GPU. `records.jsonl` stores every reply.
Anyone can see exactly what produced a number, and re-run it.

## Quick check (one at a time)
1. Why greedy for eval but sampling for GRPO?
2. Why test the examiner with a fake "perfect" model?
3. Why report empty-gold accuracy separately?

<details><summary>Answers</summary>

1. Eval must be repeatable (same model → same score); GRPO needs different answers per question to compare.
2. If a perfect model doesn't get 100%, the bug is in the examiner, found before spending GPU time.
3. A model returning empty results would look decent overall while being useless; the split exposes it.
</details>
