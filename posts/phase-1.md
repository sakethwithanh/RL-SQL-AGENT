# Phase 1 Post Notes: data, safe SQL executor, reward function

## What was built (2–3 lines)
Everything needed to **grade** a text-to-SQL model automatically, before training anything:
Spider data pipeline (8,659 train / 1,034 dev, stratified 300-question eval set), a **6-layer safe executor** for untrusted model SQL, and an **execution-based reward** (format 0.2 + runs 0.2 + correct result 1.0) with tests for every reward-hacking trick on the checklist. 201 tests.

## The key numbers
- Answer key scored against itself: **100% full marks** on train, dev and eval_300 (target ≥ 99%).
- **18.7%** of Spider training questions have an **empty** correct answer, so "return nothing" would score full marks. Found by profiling, excluded from RL (Reinforcement Learning).
- Each layer of the executor independently blocks a disguised `WITH ... DELETE` attack.

## One thing that broke
Real data broke our own code twice:
1. A corrupted name in one database (`'Albarrac��N'`) crashed every query touching that column. Fixed by decoding bad bytes as `�` (both sides see the same character).
2. A careless whitespace cleanup would have changed gold answers like `'Schmidt ,  Kertzmann'` (two spaces are real data). Caught by executing all 9,693 gold queries before and after cleaning: 0 differences.
Lesson: **unit tests check what you imagined; real data checks what exists.**

## Visual suggestion
- Diagram: the reward pipeline (parse → strict? → runs? → same result?) with the anti-hacking table beside it.
- Or a bar chart: Spider train questions by gold-result type (normal / **empty 18.7%** / huge / broken).
- Screenshot of `pytest` showing 201 passed.

## Draft post
> Before training an AI model to write SQL, I built the thing that grades it.
>
> The plan: teach a small open model text-to-SQL with reinforcement learning, where the reward comes from *running* its SQL on a real database and checking the result. No human labels, no judge model.
>
> But a reward is only as good as its loopholes. Profiling the answer key turned up a big one: 18.7% of training questions have an *empty* correct answer. A model that learns "when unsure, return nothing" would score full marks on all of them. So those questions are out of the RL set.
>
> Phase 1, done:
> • 6-layer sandbox for model-written SQL (a CTE-disguised DELETE is blocked by two independent layers)
> • Reward = format + runs + correct result, with tests for every cheating trick I could think of
> • The answer key scores 100% against itself, so the grader is validated before any training
>
> Next: measure how a base model does before any training.
