# 09 · Running Untrusted SQL Safely: Defense in Depth

Learned in Tasks 2.1–2.2 (`src/sqlagent/db.py`).

## Why this matters
During GRPO (Group Relative Policy Optimization) the model writes **thousands of queries nobody has read**. Most are harmless; some will, by accident, try to write, loop forever, or dump millions of rows.
The model isn't "evil"; it's **random**, and random exploration eventually tries everything.

## Read-only ≠ harmless
```sql
WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM r) SELECT * FROM r   -- never ends
SELECT * FROM a, b, c, d                                                       -- billions of rows
```
One stuck query freezes the whole GRPO step (all 8 answers are scored together) while the GPU idles and Kaggle hours burn.

## The exam-hall analogy
Gate frisking, invigilator, locked room, one paper per student, exam timer, fixed answer-sheet pages. **If one fails, the next catches it.**

| # | Layer | Stops | Mechanism | error_type |
|---|---|---|---|---|
| 1 | Gate check | obvious non-SELECTs, empty input | first keyword after comments must be SELECT/WITH | `empty`, `not_select` |
| 2 | **Authorizer** | disguised writes | SQLite asks our function before *every* operation; we allow only SELECT/READ/FUNCTION/RECURSIVE | `forbidden` |
| 3 | Read-only file | any write that slips through | `file:...?mode=ro` | (`sql_error`) |
| 4 | One statement | `SELECT 1; DROP TABLE t` | Python sqlite3 refuses multiple statements | `multiple_statements` |
| 5 | Timer | infinite loops, huge joins | **progress handler**: SQLite calls us every 1,000 internal steps; past the deadline → abort | `timeout` |
| 6 | Size limits | million-row dumps, giant blobs | `fetchmany(max_rows+1)`, max value length 10 MB | (`truncated=True`) |

## The sneaky query that beats a single check
```sql
WITH x AS (SELECT 1) DELETE FROM singer
```
Starts with `WITH`, so it passes layer 1, but it **deletes**. Layer 2 sees the real DELETE operation and blocks it.

**We proved each layer independently** (on a scratch copy):
```
all layers on        → forbidden ("not authorized")
authorizer OFF       → still blocked: "attempt to write a readonly database"
authorizer + ro OFF  → attack succeeds, 6 singers deleted
```

## Allow-list vs block-list
The authorizer uses an **allow-list** ("only these 4 actions are OK"), not a block-list ("these are bad").
A block-list must anticipate every bad thing (and SQLite has dozens of actions); an allow-list fails *safe*: anything new or unexpected is denied by default.
**Security rule of thumb: allow-list whenever possible.**

## Never crash on bad input
Every failure comes back as `ExecResult(ok=False, error_type=..., error=...)`.
- Bad SQL is *normal* model output. Raising would kill a 10-hour run.
- The error **message** is useful later: in multi-turn mode the model reads it and fixes its query.
- Exception: **our** mistakes (DB file missing) still raise, loudly, because that's a bug to fix, not model behaviour to score.

## How the timeout works
SQLite runs queries as small internal instructions (a virtual machine). The **progress handler** is a callback SQLite runs every N instructions. Ours checks the clock; returning non-zero tells SQLite to stop → `interrupted` error → we report `timeout`.
It's cooperative and cheap: no threads, no killing processes.

## Quick check (one at a time)
1. Why isn't "first word must be SELECT" enough?
2. Why an allow-list for the authorizer instead of a block-list?
3. Why return errors instead of raising them?
4. A gold query takes 3 s on a slow database. What goes wrong with `timeout_s=2`, and how would we notice?

<details><summary>Answers</summary>

1. `WITH ... DELETE` starts with WITH; also anything the gate misses. Only the engine knows what a statement really does.
2. Unknown or new actions are denied by default; a block-list silently allows anything you forgot.
3. Bad SQL is expected; a crash would end training. Also the message is feedback for multi-turn.
4. The **gold** answer would time out, so every model answer for that question looks wrong (or the question is unscorable). Task 2.3 measures gold query times to pick a safe timeout.
</details>
