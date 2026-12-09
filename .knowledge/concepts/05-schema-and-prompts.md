# 05 · Schema Text: the Model's "Circuit Diagram"

Learned in Task 1.3 (`src/sqlagent/schema.py`).

## The analogy
A physics question "find the current" comes **with the circuit diagram printed**. Without it, even a topper can't answer.
The model **cannot open the database file**. It only sees text. So we print the database's structure (**schema**) into its question paper (**prompt**).

```
schema text + question  ──►  model  ──►  SQL (Structured Query Language)
```

## What our schema text contains, and why each part exists

```
Table concert: concert_ID (int, primary key), concert_Name (text), Stadium_ID (text), Year (text)
Foreign keys:
- concert.Stadium_ID -> stadium.Stadium_ID
```

| Part | Why the model needs it |
|---|---|
| Table names | Can't write `FROM singer` without knowing `singer` exists |
| Column names, **exact spelling/case** | One typo means `no such column`, and the reward drops to 0 |
| Types (`text`, `int`) | Tells it to write `Year = '2014'` (quotes) vs `Age > 30` |
| Primary key | The row's unique **roll number**, useful for counting and joining |
| **Foreign keys** | The **links** between tables. Without them the model has to *guess* how to JOIN. This is the most valuable line for hard questions |
| Sample rows (optional) | Shows value formats: `'France'` not `'FR'`, `'T'`/`'F'` for booleans. Costs tokens |

## Design choices (and the reasons)

1. **Read from the live database, not `tables.json`.** Works for *any* SQLite file, including the demo's databases. One source of truth.
2. **Open read-only** (`?mode=ro`). Describing a database must never change it. A test checks the file's bytes are identical before and after.
3. **Compact lines, not `CREATE TABLE` statements.** About half the tokens for the same information. Tokens matter: GRPO (Group Relative Policy Optimization) generates 8 answers per prompt, so every prompt token costs memory 8 times over on a 16 GB T4 (NVIDIA Tesla T4) GPU (Graphics Processing Unit).
4. **Quote identifiers** (`"weird table"`). Real databases have names with spaces; unquoted, the code would crash.
5. **Skip `sqlite_*` tables.** SQLite's own bookkeeping tables, not user data. They would confuse the model.

## The token budget (why size matters)

| Schema | Approx tokens |
|---|---|
| smallest (`student_1`) | ~51 |
| **median** | **~156** |
| `baseball_1` (largest) | ~1,759 |

**Token** = a word-piece, roughly 4 characters of English. Long prompts mean more GPU memory and slower training. We may cap prompt length in Stage 6.

## TDD (Test-Driven Development) in action
1. Wrote 13 tests first. Each one is a **promise** ("hides internal tables", "doesn't modify the DB", …).
2. Ran them: **red** (module didn't exist).
3. Wrote `schema.py`: **green** (13/13 pass).
4. Bonus test: runs on **all 166 Spider databases**, which catches weird real-world cases the tiny fake DB can't.

**Fixture** (`tiny_db`): a fresh fake database built for each test in a temp folder. Tests stay independent and don't need the 840 MB download.

## Quick check (explain in your own words)
1. Why can't the model just "look at" the database?
2. Which line of schema text helps most with a JOIN question, and why?
3. Why does it matter that the schema prompt is short, specifically for GRPO?
4. Why test on a tiny fake DB *and* on all 166 real ones?

<details><summary>Answers</summary>

1. The model only reads text (tokens). The schema text is its only view of the database.
2. Foreign keys: they say exactly which columns link two tables, so the model doesn't have to guess the JOIN condition.
3. GRPO generates many answers per prompt; long prompts multiply memory use and slow every step on a small GPU.
4. Fake DB: precise, fast, controls tricky cases (weird names, missing types). Real DBs: catch surprises from messy real data.
</details>
