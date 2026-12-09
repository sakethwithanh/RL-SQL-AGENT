# 02 · The Spider Dataset

Learned in Task 1.1.

## ELI5
Spider is a **giant homework book** for robots learning SQL.
Each page has: **which toy room** (database), **a question** in English, and **the teacher's answer** (correct SQL).
The book also comes with **all the toy rooms themselves** (real SQLite database files), so you can *run* any answer and see what comes out. That's what makes our verifiable rewards possible.

## Real facts
- Made by Yale (Tao Yu et al., EMNLP 2018). Licence **CC BY-SA 4.0** (free to use; credit the authors).
- ~200 databases across many domains: concerts, flights, hospitals, colleges, car makers, …
- Written by humans (Yale students), including hard queries: `JOIN`, `GROUP BY`, nested `SELECT`, `INTERSECT`, …

## What we downloaded (`data/raw/spider_data/`)

| File | What | Count |
|---|---|---|
| `train_spider.json` | training questions | 7,000 |
| `train_others.json` | more training questions (older datasets) | 1,659 |
| `dev.json` | evaluation questions | 1,034 |
| `test.json` | held-out test questions | 2,147 |
| `tables.json` | schema of every DB (tables, columns, keys) | 166 DBs |
| `database/<db_id>/<db_id>.sqlite` | the actual databases (train + dev) | 166 |
| `test_database/` | databases for the test split | 206 |
| `*_gold.sql` | gold SQL as plain text | – |

## One example
```json
{"db_id": "concert_singer",
 "question": "How many singers do we have?",
 "query": "SELECT count(*) FROM singer"}
```
- `db_id`: which database (folder name in `database/`)
- `question`: English input
- `query`: gold SQL (the "teacher's answer")

## The most important fact: no overlap ⚠️
Train uses **146 databases**; dev uses **20 different databases**. **Zero overlap.**
So the dev score answers: *"Can the model handle a database it has never seen?"*, not *"did it memorise these tables?"*
That's why we **never train on dev**: it would be like seeing the exam before the exam.

## How we use the splits
| Split | Used for |
|---|---|
| train (8,659) | SFT examples + GRPO practice questions |
| dev → `eval_300` | every model scored on the same 300 questions |
| test (2,147) | untouched; optional final check at the very end |

## Why checksums matter
The download is 206 MB from Google Drive. A **SHA-256 checksum** is a fingerprint of the file: change one byte and the fingerprint changes completely.
Our script compares the fingerprint with a known value, so a broken or tampered download is caught immediately instead of causing weird bugs later.

## Self-test
1. Why does Spider include the database files, not just questions and SQL?
2. Why is "zero overlap between train and dev databases" important?
3. If you accidentally trained on dev, what would happen to the reported accuracy, and why is that bad?
4. What does the checksum protect against?

<details><summary>Answers</summary>

1. So you can execute SQL and compare results. Without DBs there are no verifiable rewards and no execution accuracy.
2. It tests generalisation to unseen schemas, which is what real users need.
3. It would look higher than it really is (the model has seen the answers). The number would be a lie, which is fatal for a portfolio project.
4. Corrupted or tampered downloads. The script refuses a file whose fingerprint doesn't match.
</details>
