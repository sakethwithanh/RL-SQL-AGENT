# 07 · Cleaning Data Without Changing Its Meaning

Learned in Task 1.4 (`data_prep.py`, `sql_utils.py`).

## The analogy
You're rewriting a classmate's messy notes neatly before exams. Tidying handwriting is fine.
But if the notes say *"answer = 0.5 0"* and you "tidy" it to *"0.50"*, you've **changed the answer**, not the handwriting.
**Cleaning must change the look, never the meaning.** And you should **check** that it didn't.

## What we cleaned, and why
Spider's gold SQL (Structured Query Language) is messy: `a  =  b` (6,624 of 8,659 train queries), trailing `;` (2,046).
SFT (Supervised Fine-Tuning) teaches the model to **copy** gold SQL, so it would learn the mess: wasted tokens and weird style.

## The trap: spaces inside quotes are data
```sql
WHERE cmi_details != 'Schmidt ,  Kertzmann and Lubowitz'   -- two spaces really exist in the DB
```
Collapse that and the query looks for a value that doesn't exist, so the **gold result changes**, and every reward computed from it is silently wrong.

**Rule:** normalize only **outside** quotes (`'...'`, `"..."`, `` `...` ``).

## How `normalize_sql` works (a tiny state machine)
Walk the text one character at a time, remembering one thing: **am I inside quotes right now?**
```
outside quotes: whitespace run → one space; on a quote char → switch to "inside"
inside quotes:  copy every char exactly; on the matching quote → switch back to "outside"
```
`'it''s'` (escaped quote) works automatically: close, then immediately reopen, with nothing lost.
This pattern (a **state machine**: behaviour depends on a small remembered state) shows up everywhere: tokenizers, parsers, and our tool-call parser in Stage 3.

## Prove it, don't assume it
Unit tests check the cases we **thought of**. Real data has cases we **didn't**.
So we ran **every one of 9,693 gold queries twice** (raw vs cleaned) and compared results:

| Outcome | Count |
|---|---|
| text changed, **same result** | 7,676 |
| text unchanged | 2,014 |
| same error both ways (broken in Spider) | 3 |
| **different result** | **0** ✅ |

This is called checking **semantic equivalence by execution**: two queries are "the same" if they return the same rows. It's the **same idea our reward function uses**.

## Other ideas from this task
- **JSONL (JSON Lines):** one JSON object per line. Streamable, appendable, `wc -l` counts examples, and Hugging Face loads it directly.
- **Generated files aren't committed.** `train.jsonl` is rebuilt by one command, so committing it would only bloat git history. Commit the **recipe**, not the meal.
- **Caching:** 8,659 questions share 146 databases, so each schema is built once and reused.
- **Idempotent:** running `normalize_sql` twice = running it once. Safe to apply anywhere, any number of times.
- **Stable IDs** (`train_00042`): the same example always has the same name, so results from different runs can be compared row by row.

## Quick check (one at a time)
1. Why is cleaning `'New  York'` → `'New York'` dangerous specifically for **rewards**?
2. Unit tests passed. Why still run all 9,693 queries?
3. Why does `normalize_sql` need to be idempotent?

<details><summary>Answers</summary>

1. The gold result changes (0 rows instead of the real ones), so correct model answers would score 0 and wrong ones might score 1. The training signal is corrupted, with no error message.
2. Tests only cover cases we imagined; real data contains surprises. Execution over everything is evidence, not assumption.
3. It may be applied to already-clean SQL (e.g. model output, re-runs of data prep); applying it again must not change anything.
</details>
