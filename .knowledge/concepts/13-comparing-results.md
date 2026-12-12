# 13 · When Are Two Answers "the Same"?

Learned in Task 3.3 (`src/sqlagent/compare.py`).

## The analogy
A Maths teacher accepts `0.5`, `1/2` and `0.50` as the same answer, but **not** `0.6`.
And if the question says "arrange in **ascending** order", order matters; if it says "list the factors", it doesn't.
Our comparison function is that teacher: generous about **presentation**, strict about **content**.

## The rules

| Situation | Same answer? | Why |
|---|---|---|
| Rows in a different order, gold has no ORDER BY | ✅ | Question didn't ask for an order |
| Rows in a different order, gold has **top-level** ORDER BY | ❌ | Question asked for an order |
| `34.5` vs `34.500000000001` | ✅ | Floating-point noise (round to 4 dp) |
| `6` vs `6.0` | ✅ | Same number |
| `[France, France, US]` vs `[France, US]` | ❌ | **Multiset**: duplicates count |
| `(name, age)` vs `(age, name)` | ✅ | Same information, columns reordered |
| `(name)` vs `(name, age)` | ❌ | Extra column = different answer (blocks `SELECT *`) |
| `'France'` vs `'france'` | ❌ | Data is case-sensitive |
| `'2014'` (text) vs `2014` (number) | ❌ | Types are part of the data |
| `NULL` vs `0` | ❌ | "Unknown" ≠ zero |
| empty vs empty | ✅ | (but empty-gold questions are excluded from GRPO; see note 10) |

## Multiset (a "bag")
A **set** ignores duplicates: {France, US}. A **multiset** counts them: {France×2, US×1}.
Python's `Counter` is a multiset. We compare `Counter(gold_rows) == Counter(pred_rows)`.

## Why only a *top-level* ORDER BY counts
```sql
SELECT name FROM t WHERE id IN (SELECT id FROM u ORDER BY score DESC LIMIT 1)
```
The ORDER BY here picks *which* id; it says nothing about the order of the **final** result.
40 Spider gold queries look like this. A naive "contains ORDER BY" check would wrongly mark correct answers wrong.
**Trick:** blank out everything inside quotes and parentheses, then look for `ORDER BY` in what's left.

## Column reordering: a small search problem
To check whether `pred` is `gold` with columns shuffled:
1. For each gold column, find pred columns with **exactly the same bag of values** (prunes almost everything).
2. Try the remaining assignments (**backtracking search**), checking the full rows each time.
3. Bound it: ≤ 8 columns, ≤ 5,000 tries. The adversarial worst case runs in 0.1 s.
Lesson: anything that runs **inside a training loop** must have a bounded worst case.

## Why this matters for RL (Reinforcement Learning)
This function **is** the +1.0 reward. Too strict → correct answers punished, so the model learns noise. Too lenient → wrong answers rewarded, so the model learns tricks.
Every rule above is a decision about **what "correct" means**, which is what the model will chase.

## Known limitation: ties
`ORDER BY age` with two singers aged 41: the database may return them in either order, so a correct answer can be marked wrong. Rare; documented, not fixed yet.

## Quick check (one at a time)
1. Why is `Counter` (multiset) used instead of `set`?
2. Gold: `SELECT name FROM t ORDER BY age`. Model returns the right names in the wrong order. Score?
3. Why allow swapped columns but not extra columns?

<details><summary>Answers</summary>

1. A set would treat `[France, France, US]` and `[France, US]` as equal, so a wrong DISTINCT would pass.
2. Not a match (0 for correctness): the top-level ORDER BY means order is part of the answer.
3. Swapped columns carry exactly the same information; extra columns are a different answer (and would let `SELECT *` dumps pass).
</details>
