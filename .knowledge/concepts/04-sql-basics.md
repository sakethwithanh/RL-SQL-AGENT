# 04 · SQL (Structured Query Language) Basics, from the Exercise

Learned in Task 1.2, on the `concert_singer` database.

## The skeleton: always in this order
```sql
SELECT   <which columns>
FROM     <which table>  [JOIN <other table> ON <link>]
WHERE    <keep only rows matching this>        -- optional
GROUP BY <column>                               -- optional
ORDER BY <column> [DESC]                        -- optional
LIMIT    <n>                                    -- optional
```
Analogy: a **library request slip**: *which* details (SELECT), from *which shelf* (FROM), *only books that…* (WHERE), *sorted by…* (ORDER BY), *just the top n* (LIMIT).

## Exercise answers

| Question | SQL | Result |
|---|---|---|
| Singers from France? | `SELECT count(*) FROM singer WHERE Country = 'France'` | 4 |
| Biggest stadium + capacity | `SELECT Name, Capacity FROM stadium ORDER BY Capacity DESC LIMIT 1` | Hampden Park, 52500 |
| Singers per country | `SELECT Country, count(*) FROM singer GROUP BY Country` | France 4, Netherlands 1, US 1 |
| 2014 concerts + stadium | `SELECT concert.concert_Name, stadium.Name FROM concert JOIN stadium ON concert.Stadium_ID = stadium.Stadium_ID WHERE concert.Year = '2014'` | Auditions/Stark's Park, Super bootcamp/Somerset Park, Week 1/Glebe Park |

## Traps we hit (models hit the same ones)

| Trap | Example | Why it matters |
|---|---|---|
| **Sort direction** | `ORDER BY Capacity LIMIT 1` gives the **smallest** stadium | Default is ascending. Runs fine, answers the wrong question |
| **Text needs quotes** | `Country = France` → `no such column: France` | Without quotes it's read as a column name |
| **Missing a column in the schema** | "the tables don't have year" (but `concert.Year` exists) | Models also skim and miss or invent columns, so the schema text must be easy to scan |
| **Types are messy** | `concert.Stadium_ID` is text `'1'`, `stadium.Stadium_ID` is the number `1` | SQLite converts quietly; other databases might not |

## JOIN = matching roll numbers
Each concert row carries a `Stadium_ID`. JOIN looks up that ID in the `stadium` table and pastes that stadium's details next to the concert, like matching a student's roll number to the register to get their name.
The **link** (foreign key) `concert.Stadium_ID -> stadium.Stadium_ID` tells you which columns to match.

## Two lessons that shape the project

1. **Valid SQL ≠ correct SQL.** The no-`DESC` query runs perfectly and is still wrong. That's why the reward has levels: +0.2 "runs", +1.0 "correct result".
2. **Compare results, not text.** `count(*)` and `count(Singer_ID)` look different but both return 4. So we **execute** both SQLs and compare outputs.

Also: the database only accepts **exact syntax**. Pseudocode with the right logic still scores 0. That's the gap SFT (Supervised Fine-Tuning) closes before GRPO (Group Relative Policy Optimization) sharpens the logic.

## Quick check
1. Write SQL: the youngest singer's name.
2. Why can `SELECT Name FROM stadium ORDER BY Capacity LIMIT 1` be dangerous for a reward function?
3. Why do we compare query *results* instead of query *text*?

<details><summary>Answers</summary>

1. `SELECT Name FROM singer ORDER BY Age ASC LIMIT 1` (ASC is the default, so it can be omitted).
2. It runs without error (gets +0.2) but returns the smallest stadium. Only result comparison catches it.
3. Many different SQL texts are equally correct; only the result tells you if the answer is right.
</details>
