# 03 · Train / Dev / Test, and Overfitting

Learned in Task 1.2. Level: 10th-grade analogies → real ML terms.

## The board-exam analogy

You're preparing for **10th boards (Maths)**.

| Your prep | What it is | ML name | Spider file | Our use |
|---|---|---|---|---|
| **Textbook exercises + solved guide** | You solve them *with* the answer key next to you | **Train set** | `train_spider.json` + `train_others.json` (8,659) | SFT copies the solutions; GRPO practises and gets marked |
| **Pre-board exam** | Paper set by your school, questions you haven't seen. Marks tell you if you're ready | **Dev set** (validation) | `dev.json` (1,034 → we use 300) | Score every model after each stage |
| **Actual board exam** | Sealed paper, opened once, final result | **Test set** | `test.json` (2,147) | Don't touch; maybe one final check at the end |

## Why not just use the textbook marks?

Think of the student who **mugs up** (memorises) every solved example in RD Sharma.
- On textbook questions: **95%**. Looks like a topper.
- Board paper changes the numbers and wording: **45%**.

They memorised **answers**, not the **method**.

**ML name: overfitting.** The model memorises training examples instead of learning the skill.

```
Score on train questions:  95%   ← "mugged up"
Score on dev questions:    45%   ← the truth
```

**Rule:** you can only trust marks on questions the student has **never seen**. Train scores are not evidence of learning.

## Why three piles, not two?

Imagine your coaching sir keeps tweaking your study plan **based on pre-board marks**:
"More trigonometry → pre-board marks up! Fewer mock tests → pre-board up!"
After 20 tweaks, your plan is tuned to **that particular pre-board paper**. Your pre-board marks are now a bit **flattering**; they no longer predict the real boards perfectly.

The **board exam** (test set) is the honest final judge, because nobody tuned anything against it.

**ML name: overfitting to the dev set.** Each time you pick settings (learning rate, number of steps, …) by dev score, a little information about dev leaks into your choices.

For this project, dev is enough (standard for Spider). Test stays sealed as a bonus.

## The Spider twist: different chapters, not just different questions

Spider doesn't just change the questions; it changes the **databases**:

```
Train questions → 146 databases (concerts, flights, colleges, …)
Dev questions   →  20 OTHER databases, never seen in training
```

Analogy: you practise **Algebra, Trigonometry, Geometry** chapters, and the pre-board tests **Statistics and Probability**, chapters you never saw, using the **same underlying maths skills**.
Harsh, but it's exactly what real life looks like: every company's database is one the model has never seen. So it must learn the **general skill**: read an unfamiliar schema → understand the question → write the SQL.

## Same paper for everyone = fair comparison

Comparing two students' marks only makes sense if they wrote **the same paper**.
So **base, SFT and GRPO models all take the same 300 dev questions** (`eval_300.jsonl`, fixed with a random seed). Otherwise one model might get an "easier paper" by luck.

## The answer key has mistakes

Even CBSE answer keys sometimes have errors. Spider too:
- Q: "airlines with **at least** 10 flights" → gold SQL uses `> 10` (should be `>= 10`).
- Q: "**engineering** department" → gold SQL searches `'engineer'`.

If our model writes the *truly* correct SQL, it gets **0** because it's checked against the flawed key.
**ML name: label noise.** It caps the maximum possible score below 100%. Worth mentioning when reporting results.

## Mapping to our project

```
Stage 5 SFT:   study solved textbook (train)   → write pre-board (eval_300)
Stage 6 GRPO:  practise + get marked (train)   → write pre-board (eval_300)
Results table: base vs SFT vs GRPO, same pre-board paper
Board exam:    test.json, sealed (optional, end)
```

## Quick check
1. Why can't we judge the model by its score on train questions?
2. Why does it matter that dev uses *different databases*, not just different questions?
3. You tried 20 settings and kept the one with the best dev score. Why is that dev score now slightly too optimistic?
4. Model A was scored on 300 questions, model B on a different 300. Why can't you compare them?

<details><summary>Answers</summary>

1. It may have memorised (overfitting). Only unseen questions show real skill.
2. Real users have their own unseen databases; dev tests that general skill, not memorised table names.
3. You chose settings *because* they did well on dev, so dev is no longer "unseen" in spirit; some luck is baked in.
4. Different papers, different difficulty. The gap might be the paper, not the model.
</details>
