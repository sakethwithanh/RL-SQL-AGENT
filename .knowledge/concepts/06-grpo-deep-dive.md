# 06 · GRPO (Group Relative Policy Optimization), Deep Dive

The core training method of this project (Stage 6). Read top to bottom; each layer builds on the last.

---

## Layer 1: What the model actually is

A language model is a **next-token predictor**. Given the text so far, it gives a probability for every possible next token (word-piece):

```
"SELECT count(*) FROM"  →  singer 62% · stadium 21% · concert 9% · ...
```

It picks one (with some randomness), appends it, repeats. A whole SQL (Structured Query Language) answer is a chain of these picks.

**Training = nudging these percentages.** If `singer` was right, push 62% → 65%. Millions of tiny nudges.
In RL (Reinforcement Learning) this "habit of probabilities" is called the **policy**.

**Temperature** = how much randomness when picking. Low (0.1): almost always the top choice, so all answers look the same. Higher (0.7–1.0): more variety. GRPO *needs* variety, or the 8 answers are identical and there's nothing to compare.

---

## Layer 2: One GRPO step

**Analogy:** your coaching institute gives the **same question to 8 copies of you**. Each solves it slightly differently. The teacher marks all 8.

**Step 1: generate a group of G = 8 answers** to one question.
**Step 2: score each** by running the SQL (verifiable reward).

| | What it wrote | Reward |
|---|---|---|
| A1, A4, A8 | correct (`WHERE Country = 'France'`) → 4 | **1.4** each |
| A2 | `'france'` lowercase → 0 rows | 0.4 |
| A3 | forgot `WHERE` → 6 | 0.4 |
| A5 | returned names, not a count | 0.4 |
| A6 | table `singers` doesn't exist → error | 0.2 |
| A7 | broken JSON | 0.0 |

**Step 3: compare to the group** (the "Group Relative" part):
```
average = 0.70
advantage = reward − average
A1, A4, A8: +0.70  → do MORE of this
A2, A3, A5: −0.30  → do a bit LESS
A6:         −0.50
A7:         −0.70  → do much LESS
```
Real formula also divides by the **standard deviation** (how spread out the 8 scores are):
`advantage = (reward − mean) / std`. This puts every question's nudges on a similar scale: an easy question with tiny score differences and a hard one with big differences both produce sensible nudges.

**Step 4: nudge.** Every token in a positive-advantage answer gets its probability pushed **up**; every token in a negative one gets pushed **down**, in proportion to the advantage.

---

## Layer 3: PPO (Proximal Policy Optimization), GRPO's parent

PPO (OpenAI, 2017) is the classic method, used for the original ChatGPT's RLHF (Reinforcement Learning from Human Feedback).

PPO also needs a baseline ("what score was expected?") to compute advantage. It gets it from a **second neural network, the critic** (also called a **value model**):

```
PPO:   advantage = actual reward − critic's PREDICTED reward
GRPO:  advantage = actual reward − group's MEASURED average
```

**Analogy:**
- PPO = a separate **examiner** who, before you write, predicts "you'll score about 70% on this". You're judged against that prediction. The examiner must also be trained, and is often wrong early on.
- GRPO = no examiner. Just **write 8 answers and use their real average**.

| | PPO | GRPO |
|---|---|---|
| Baseline from | critic network (predicted) | group average (measured) |
| Extra model to train + store | **yes**, roughly the size of the policy | **no** |
| GPU (Graphics Processing Unit) memory | high | lower → **fits a free T4 (NVIDIA Tesla T4)** |
| Cost per question | 1 answer + critic | G answers (8) |
| Made popular by | OpenAI (2017) | DeepSeek (DeepSeekMath 2024, R1 2025) |

**"Proximal"** means "stay close": PPO's key idea is to change the policy only a little per step. That's **clipping**, which GRPO keeps.

---

## Layer 4: Clipping, the speed limit

During an update, for each token the trainer compares:
```
ratio = new probability / old probability
```
- ratio 1.0 = unchanged
- ratio 1.3 = this token became 30% more likely

**Clipping** (with ε, epsilon, usually 0.2): once the ratio leaves the range **0.8 to 1.2**, the push in that direction **stops**.

**Example:** token `singer` at 50%, positive advantage.
- Update pushes it to 55% (ratio 1.1): allowed, keep pushing.
- Reaches 60% (ratio 1.2): **limit hit**, no more push this round.
- Next round, 60% becomes the new "old", and it can go to 72%, and so on.

**Analogy:** coach's rule: *"change your bowling action at most 20% per practice session."* Even after one great delivery, you don't rebuild your whole action overnight.

**Why it matters:** one lucky answer with a huge advantage could otherwise **overshoot**: shove probabilities to extremes, break the format, and the model collapses into gibberish. Small steady steps are safer.

---

## Layer 5: KL (Kullback–Leibler) penalty, the rubber band

Clipping limits **each step**. But 1,000 small steps can still carry the model **far** from where it started.

**KL divergence** measures *how different two probability habits are*:
```
SFT model (start):  singer 60%  stadium 30%  concert 10%
Current model:      singer 95%  stadium  4%  concert  1%   ← drifted far, KL is big
```

**The penalty:** keep a **frozen copy** of the starting model (the **reference model**, our SFT (Supervised Fine-Tuning) checkpoint). Each step:
```
final score = reward − β × KL(current ‖ reference)
```
β (beta) = how strong the rubber band is.

**Analogy:** a **rubber band tied to your starting position**. Walk toward higher marks, but the further you go from how your teacher taught you, the harder it pulls back.

**Why:** protects what SFT taught (format, valid JSON (JavaScript Object Notation)) and slows **reward hacking**: weird tricks usually need weird outputs, which means a big drift.

**Trade-off:**
| β | Effect |
|---|---|
| too high | model can't move: no learning |
| too low / 0 | free to drift: faster learning, more risk |

Note: several recent GRPO setups use **β = 0 (no KL)** and rely on clipping alone, since it saves memory and often learns faster. Check the current TRL (Transformer Reinforcement Learning) default in Task 6.1; don't assume.
With LoRA (Low-Rank Adaptation), the reference model is nearly free: it's the same base weights with the adapter switched off.

---

## Layer 6: The "1–3 out of 4" zone

**The trap:** if all G answers get the **same reward**, every advantage is 0 and **nothing is learned**.
```
Too easy:  8/8 correct → all 1.4 → average 1.4 → advantages 0
Too hard:  0/8 correct → all ~0.2–0.4 → little or no correctness signal
```

**Analogy:** a coaching class that spends time on questions you **always** get right (boring, no growth) or questions you **can't even start** (no idea what to fix). Real improvement happens on **"almost there"** questions.

**The filter (Task 6.3), before GRPO training:**
1. Take the SFT model.
2. For each training question, generate **4 answers** (a cheap trial run).
3. Count how many are correct:

| Correct out of 4 | Zone | Keep for GRPO? |
|---|---|---|
| 0/4 | too hard | ❌ (likely all-wrong groups) |
| **1/4, 2/4, 3/4** | **learnable** | ✅ |
| 4/4 | already mastered | ❌ (all-right groups) |

**Why 4 for the filter, but 8 in training?** The filter only needs a rough estimate of difficulty, and it runs over thousands of questions, so cheap wins. 0/4 doesn't *guarantee* 0/8; we accept losing a few borderline questions.

**Nuance:** our partial rewards (+0.2 format, +0.2 runs) mean an all-wrong group can still differ (0.2 vs 0.4), but that only teaches *"write valid SQL"*, not *"write correct SQL"*. The filter targets correctness signal.

---

## Layer 7: Why G = 8? Why not more?

G (group size, called `num_generations` in TRL) is a **trade-off**.

**More answers = better:**
1. **Better average.** With 2 answers the "average" is mostly luck; with 8 it's a decent estimate; with 64 it's very reliable.
2. **More chances to find a correct answer** on hard questions. If the model is right 10% of the time on some question, the chance that **at least one** of G answers is correct is:

| G | 1 − 0.9^G | Meaning |
|---|---|---|
| 4 | 34% | usually no correct answer → no signal |
| **8** | **57%** | about half the time there's something to learn from |
| 16 | 81% | |
| 64 | ~100% | |

**More answers = worse:**
- **Memory and time grow roughly ×G.** Each step holds prompt + G answers on the GPU. 16 answers ≈ double the memory and time of 8.
- On a 16 GB T4 with a ~1.5B model, **8 is a practical middle**. If we hit OOM (Out Of Memory), we drop to 4–6; if there's room, try 12–16.
- Research labs often use 16 to 64 because they have far bigger GPUs.

**Rule of thumb:** use the largest G that fits in memory at an acceptable speed, then tune.

---

## Layer 8: What one step costs (connects to prompt length)

For **one question**, the GPU holds:
```
prompt (schema + question)  ×  processed for each of G answers
+ G answers
+ calculations for the nudges (gradients)
```
Every prompt token costs about **G×**:
| Schema | Tokens | × 8 answers |
|---|---|---|
| median | ~156 | ~1,250 |
| `baseball_1` | ~1,759 | ~14,000 |

That's why short schema text (Task 1.3) and a max prompt length matter.

---

## Summary in one picture

```
question ──► policy writes G=8 answers (temperature > 0 for variety)
                │
                ▼
         run each SQL → rewards [1.4, 0.4, 0.4, 1.4, 0.4, 0.2, 0.0, 1.4]
                │
                ▼
   advantage = (reward − group mean) / group std      ← no critic needed (vs PPO)
                │
                ▼
   nudge token probabilities up/down by advantage
      ├─ clipping: max ~20% change per step          ← speed limit
      └─ KL penalty: pulled back toward SFT model    ← rubber band (optional, β)
                │
                ▼
   repeat on "1–3 out of 4" questions only           ← where learning happens
```

---

## Quick check (answer one at a time)
1. A2 (`'france'`) and A3 (no `WHERE`) both scored 0.4. After this step, is `WHERE Country = ...` more or less likely? Why?
2. Why does GRPO need temperature > 0?
3. What does PPO have that GRPO doesn't, and why does that matter on a free GPU?
4. Clipping vs KL: one limits ______, the other limits ______.
5. A question scores 8/8 correct every time. Why is training on it a waste?
6. Going from G=8 to G=16: one benefit, one cost.

<details><summary>Answers</summary>

1. **More likely.** A1, A4, A8 (positive advantage) all contain `WHERE Country = 'France'`. A2 also has `WHERE` but with the wrong value, so its *specific* tokens (`'france'`) get pushed down. Net effect: `WHERE Country =` up, `'France'` (capital) up, lowercase `'france'` down.
2. With no randomness all 8 answers are identical, so they get identical rewards, zero advantage, and no learning.
3. A critic (value model): a second large network to train and store. Removing it saves roughly half the memory, which is what makes the free T4 feasible.
4. Clipping limits **each step's size**; KL limits **total drift from the starting model**.
5. All rewards are equal, so all advantages are 0 and there's no gradient. GPU time is spent and nothing is learned.
6. Benefit: better average estimate and more chance of at least one correct answer on hard questions. Cost: about 2× memory and time per step (OOM risk on T4).
</details>
