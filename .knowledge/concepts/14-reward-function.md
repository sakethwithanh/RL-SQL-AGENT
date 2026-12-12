# 14 · The Reward Function: Marking Scheme for the Model

Learned in Task 3.4 (`src/sqlagent/rewards.py`). Everything in Stages 1–3 feeds into this one function.

## The analogy: a board-exam marking scheme
| Marks | For | Our reward |
|---|---|---|
| Presentation | answer written in the box, nothing else | **format +0.2** (strict JSON only) |
| Method | working is valid | **executes +0.2** (SQL runs) |
| Final answer | correct | **match +1.0** (same result as gold) |

Max **1.4**. And the marking scheme has strict rules against tricks:

## Anti-hacking rules (each has a test)
| Trick | Result |
|---|---|
| Unreadable / malformed JSON | **0 total** |
| Wrong tool (`run_sql` instead of `final_answer`) | 0 total |
| Several answers, hoping one matches | **first one** scored, no format bonus |
| `SELECT *` dump | runs (0.4) but **never matches** specific columns |
| Return nothing (`WHERE 1 = 0`) | never matches a non-empty gold (and empty-gold questions are excluded from GRPO) |
| Very slow query | **0 total** |
| Huge result past the row cap | can't match (unverifiable) |
| Write attempt (`DELETE`) | blocked; doesn't "execute" |

## The "farming" risk (deep idea)
GRPO (Group Relative Policy Optimization) rewards being **better than your 7 siblings**, not being right.
- Easy question: correct answers (1.4) exist → a safe `SELECT *` (0.4) is below average → discouraged.
- **Hard question: nobody is correct** → scores are 0.0 / 0.2 / 0.4 → the safe 0.4 query is the **best** → reinforced!
The model could learn to **give up gracefully** on hard questions.
Defences: small partial rewards; the difficulty filter (train where correct answers appear); read rollout logs; optionally fade partial rewards out later (**reward annealing**).

**General lesson:** shaping rewards (partial credit) speed up early learning but create **new optima** the model can settle into. Every partial reward is a potential shortcut.

## Engineering details that matter at scale
- **Pure & deterministic:** same input, same score. No randomness, no hidden state (except a cache that doesn't change answers).
- **Gold cached:** 8 replies per question share one gold execution (`functools.lru_cache`).
- **Our bugs raise, model mistakes don't:** a broken gold query raises `ValueError` (fix the data); a broken model query just scores low.
- **`reason` field:** every score says *why* (`match`, `wrong_result`, `timeout`, `unparseable`, …). Counting reasons across rollouts shows *what* the model is getting wrong; the total alone can't.

## Mutation testing: do the tests have teeth?
We broke the reward code on purpose 3 ways (format bonus for wrapped replies; format bonus on timeout; ignore ORDER BY). **Each break was caught by a test.** A test suite that never fails when the code is wrong is decoration.

## Quick check (one at a time)
1. Why does a timeout get 0 total instead of the 0.2 format bonus?
2. On a question where no answer in the group is correct, why might `SELECT * FROM singer` get *reinforced*?
3. What does the `reason` field let you do that `total` can't?

<details><summary>Answers</summary>

1. Slow queries waste training time (2 s each); rewarding them at all would make them a viable strategy.
2. GRPO compares within the group: 0.4 is the top score when nobody gets 1.4, so its advantage is positive.
3. Diagnose *why* the model fails (format vs SQL errors vs wrong results vs timeouts) and spot hacking patterns.
</details>
