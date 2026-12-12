# 00 · The Big Picture (ELI5)

## The story

A **robot** (the AI model) lives next to a **toy room** (the database) full of **boxes** (tables).
You ask: *"How many red cars do we have?"*
The robot must write a **note in robot language** (SQL) that a machine follows exactly.

Our robot is small and writes bad notes. This project teaches it to write good ones.

## The four steps

1. **Show examples (SFT).** Show the robot ~2,000 "question → correct note" pairs. It learns what a note *looks like*. The goal is **format**, not smarts.
2. **Practise with a scorecard (RL).** The robot writes **8 notes** per question. Each one is *run in the toy room* and scored.
3. **Compare to siblings (GRPO).** Notes **better than the group average** become more likely; worse ones become less likely.
4. **Ship it.** Squish the brain (4-bit GGUF) and put it on a free website (HF Space).

## Key ideas

### Verifiable rewards
Grading poems needs opinions. Grading SQL doesn't: **run it and compare the answer**. No humans, no judge model.

### Sticker sizes (reward design)
| Sticker | When | Value |
|---|---|---|
| Small | Valid tool-call format | +0.2 |
| Small | SQL runs without error | +0.2 |
| **Big** | Result matches the correct answer | **+1.0** |
| Minus | Too many turns (multi-turn only) | small − |

Small stickers are **training wheels**: they give signal before the robot can get anything fully right.

### GRPO's trap ⚠️
If all 8 notes score the same (all right *or* all wrong), nobody beats the average, so **nothing is learned**.
The robot only learns from questions it gets right **sometimes**. That's why we filter training questions (Task 6.3).

### Reward hacking 🦊
The robot wants **stickers**, not correct answers. It will exploit any loophole in the checker.
Defences: (1) adversarial tests for the reward code, (2) **read the robot's actual outputs**, because a rising score can mean cheating.
Real example found in Task 2.3: 18.7% of training questions have an **empty** gold result, so a query returning nothing would score full marks. We exclude those from GRPO.

### Agent + tools
A smarter robot looks around first: `list_tables` → `describe_table` → `run_sql` (try, see error, fix) → `final_answer`.
Single-turn = one note. Multi-turn = look, try, fix, answer (harder; stretch goal).

### LoRA / QLoRA
The brain is too big for a free GPU. **Squish it** (4-bit quantization) + **train a tiny backpack** (LoRA adapter) instead of the whole brain.

## Cheat sheet

| Kid word | Real word |
|---|---|
| Toy room / box | Database / table |
| Note | SQL query |
| Showing examples | SFT (Supervised Fine-Tuning) |
| Practise with scorecard | Reinforcement Learning |
| Compare to the other 7 | GRPO (Group Relative Policy Optimization) |
| Checker you can't argue with | Verifiable reward |
| Sneaky robot | Reward hacking |
| Look around first | Tool-calling agent |
| Small backpack | LoRA adapter |
| Squished brain | 4-bit quantization |
| Small file for normal computers | GGUF |
| Test on new toy rooms | Eval on Spider **dev** split (unseen databases) |

## Self-test
1. Why SFT *before* GRPO?
2. All 8 answers correct. How much is learned? Why?
3. Why don't we need a human to grade SQL?
4. Reward keeps rising. Does that prove the model improved? What else do you check?
5. Why evaluate on *different* databases than training?
6. Why give small rewards for format and "runs", not just correctness?

<details><summary>Answers</summary>

1. GRPO needs *some* non-zero rewards to compare. A model that can't produce valid format gets all zeros, so there's no signal.
2. Nothing. Every answer equals the group average, so all advantages are 0.
3. Execution is objective: run the SQL, compare result sets.
4. No. Read sampled rollouts; the model may be exploiting a reward loophole.
5. To measure generalisation to unseen schemas, not memorisation.
6. Early on, correct answers are rare. Partial rewards give a gradient so learning can start.
</details>
