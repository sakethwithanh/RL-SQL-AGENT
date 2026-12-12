# 10 · Profiling the Answer Key Before Training

Learned in Task 2.3 (`src/sqlagent/gold_check.py`).

## The analogy
Before a board exam, the board **checks the answer key itself**: Is every answer actually solvable? Does any answer take longer than the exam allows? Is any question so vague that a blank answer would also be "correct"?
A wrong answer key punishes right students and rewards wrong ones, silently.

Our answer key = gold SQL. Our "marking" = the reward function. So we **ran all 9,693 gold queries** through the real executor first.

## What we found

| Problem | Count | Why it matters | Decision |
|---|---|---|---|
| Broken gold SQL | 3 train | Unscorable; SFT (Supervised Fine-Tuning) would also teach broken SQL | exclude everywhere |
| Invalid UTF-8 text (`wta_1`) | 2 dev | **Bug in our executor**: Python crashed reading a corrupted name | fixed: bad bytes → `�` |
| Slow gold | 0 over 2 s (max 0.44 s) | a gold answer timing out makes the question unscorable | keep 2 s timeout |
| > 10,000 rows | 6 train, 2 dev | truncated result can't be verified | exclude from GRPO (Group Relative Policy Optimization) |
| **Empty result** | **1,616 train (18.7%)**, 49 dev, 13 eval | **reward-hacking trap** | exclude from GRPO; keep in SFT; report separately in eval |

## The empty-result trap (reward hacking, found in the data)
Gold: *"what did sharon goldwater write?"* → **0 rows** (the DB has no such papers).
Then **any** query returning nothing gets full marks:
```sql
SELECT paperid FROM writes WHERE 1 = 0     -- +1.0 (!!)
```
With 18.7% of training questions like this, GRPO could teach the model: **"when unsure, return nothing."** It scores in training and is useless for real users.
Fix at the data level: don't train RL on questions where "nothing" is the right answer. Keep them in SFT (the SQL is still correct to copy) and in eval (honesty), but report them separately.

**General lesson:** reward hacking isn't only about clever models. It starts with **what the reward *can't tell apart*.** Here, "correctly empty" and "lazily empty" look identical.

## Bugs found by real data, again
The UTF-8 crash was in **our** code, not Spider's. Unit tests never had corrupted text because we didn't think of it. Same lesson as Task 1.4: **real data finds unknown unknowns.**
We added a **regression test** (a test that pins a bug found in the wild so it can never silently come back).

## Percentiles: why not just the average?
Gold query time: **p50** (median) 0.0001 s, **p99** 0.003 s, **max** 0.44 s.
For a timeout, the **max** (worst case) matters, not the average. Averages hide the one slow query that would freeze a training step.

## Quick check (one at a time)
1. Why is an empty gold result dangerous for GRPO but fine for SFT?
2. The UTF-8 fix replaces bad bytes with `�`. Why doesn't that break the comparison between gold and model answers?
3. Why choose the timeout from the **max** gold time, not the average?

<details><summary>Answers</summary>

1. GRPO rewards *results*: any empty result matches, so lazy/wrong queries score +1.0. SFT copies the *SQL text*: the gold SQL is still a correct query to imitate.
2. Both run on the same DB with the same decoding, so the same bad bytes become the same `�` on both sides.
3. A single gold query over the timeout makes that question permanently unscorable; the worst case is what breaks things.
</details>
