# 08 · Building a Fair Exam Paper (eval_300)

Learned in Task 1.5.

## Why not "the first 300 questions"?
`dev.json` is **sorted by database**. The first 300 questions came from only **6 of 20** databases.
Analogy: a Maths pre-board made only from the first 3 chapters. If those are easy chapters, everyone looks like a topper. **Sampling bias.**

## Random + seed
**Random** spreads questions across the whole dev set.
**Seed** makes "random" repeatable: `random.Random(42)` makes the same choices on every laptop, every Kaggle session, every year.
Without a seed, each run gets a different paper, and model A vs model B comparisons mean nothing.

## Stratified sampling: chapter-wise weightage
DB sizes are very uneven:
```
world_1                120 questions (11.6%)  → 35 in eval
real_estate_properties   4 questions ( 0.4%)  →  1 in eval
```
Plain random could, by bad luck, skip the small databases entirely. **Stratified** = split into groups (**strata** = databases), then sample each group **in proportion to its size**, like a board paper where each chapter gets marks matching its syllabus weightage.

Result: every one of the 20 databases appears, each within ±1 of its exact share.

## Fair rounding: largest remainder
300 × 11.6% = 34.8 questions, but you can't pick 0.8 of a question.
1. Give each DB the **floor** (34).
2. Leftover seats go to DBs with the **largest fractional parts** (0.8 beats 0.2).
3. Bump any DB at 0 up to **1**, so every DB is tested.
Same method some countries use to allocate parliament seats.

## Sealing the paper
`eval_300.jsonl` is **committed to git** (the only generated data file we commit).
- Code changes, library upgrades, a different Python random implementation: none of them can silently change the paper.
- A test regenerates the subset and asserts it **equals the committed file**. If it ever drifts, the test fails loudly.

## Lesson from a failing test
Two tests failed. The bug was **in the test's fake data** (every row got the same id), not in the code. The duplicate-id test caught it.
**When a test fails, suspect both sides:** the code *and* the test.

## Quick check (one at a time)
1. Why fix the seed?
2. When does stratified sampling matter more than plain random?
3. Why commit `eval_300.jsonl` when we don't commit `train.jsonl`?

<details><summary>Answers</summary>

1. Same paper every run, so score differences come from the model, not from a different set of questions.
2. When groups are uneven or matter individually (small DBs could be missed by luck; one easy DB could dominate).
3. It defines the measurement. It must never change, even if code changes. `train.jsonl` can be regenerated freely; small changes there don't invalidate comparisons.
</details>
