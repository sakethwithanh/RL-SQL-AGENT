# 17 · Auditing an Answer Key with Model "Second Opinions"

Stage A (our contribution), Tasks A.1–A.2 (`src/sqlagent/audit.py`).

## The analogy
You suspect the printed answer key of a practice book has mistakes. You ask several toppers to solve every question independently.
- One topper disagreeing with the key → probably the topper made a mistake.
- **Several toppers agreeing with each other, but not with the key** → check the key.

## Our rule
For each GRPO-pool question, compare 4 results: **gold** and 3 models.
**Suspect** = ≥2 models return the *same* result (using our `results_match`) and it ≠ gold.

| Category | Meaning |
|---|---|
| strong | all voters agree against gold |
| medium | 2 agree against gold, nobody supports gold |
| contested | 2 agree against gold, but another model supports gold |
| gold_supported / no_consensus | not suspect |

## First lesson from the dry run: correlated errors
On eval_300: 36 suspects, but reading the top 6, **only 1** was a real gold error. The models agreed on **the same wrong answer**:
- all skipped a needed JOIN → all returned 0
- all wrote `'French'` when the data says `'France'`
All 3 voters are **Qwen** models (same family, similar training data). It's like asking three toppers from the **same coaching class**: they share the same blind spots.
**"Wisdom of the crowd" only works when the crowd is independent.** Fix: add a voter from a **different model family**.

## Second lesson: label the *type* of disagreement
| Type | What it usually means |
|---|---|
| `degenerate` (empty / 0 / NULL) | shared wrong filter: models wrong |
| `duplicates_only` | DISTINCT dispute: ambiguous |
| `different_columns` | presentation (full name vs first + last): ambiguous |
| `subset` / `superset` | filter too strict / loose: check |
| `other` | genuinely different answer: **most likely real gold error** |
Sorting by type turns 36 suspects into ~11 worth a careful human look.

## Why a human audit is essential
The detector only produces **suspects**. Only a human check tells us **precision** ("when we flag, how often is the gold really wrong?"). Without it, any claim like "Spider train has X% errors" would be unsupported.

## Quick check (one at a time)
1. Why is one model disagreeing with gold weak evidence, but two agreeing against gold stronger?
2. Why does using three Qwen models weaken the detector?
3. Why are `degenerate` suspects usually *not* gold errors?

<details><summary>Answers</summary>

1. Models are often wrong individually; independent agreement on the same alternative is less likely by chance.
2. Same family = similar training data = correlated mistakes; they agree on the same wrong answer.
3. Empty / 0 / NULL results usually mean the models' filter matched nothing (e.g. wrong value spelling), a shared mistake.
</details>
