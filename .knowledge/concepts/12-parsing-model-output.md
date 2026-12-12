# 12 · Parsing Model Output: Lenient to Find, Strict to Reward

Learned in Task 3.2 (`src/sqlagent/parsing.py`).

## The analogy
An exam says "write the final answer **in the box**". A student writes the right answer **next to** the box.
- A *harsh* examiner gives 0: the student learns nothing about the maths, only frustration.
- A *soft* examiner gives full marks: the student never learns to use the box.
- A *good* examiner gives marks for the correct answer **but deducts presentation marks**. Both habits improve.

Our parser + reward is the good examiner.

## Two flags
| Flag | Question | Used by |
|---|---|---|
| `ok` | Is there a well-formed tool call **anywhere**? (code fences, prose, `<tool_call>` tags, list wrapper allowed) | executes / match rewards |
| `strict` | Is the reply **exactly one** JSON call and nothing else? | +0.2 format reward |

```
'```json\n{"tool": "final_answer", ...}\n```'  → ok=True, strict=False   (scored, no format bonus)
'{"tool": "final_answer", ...}'                → ok=True, strict=True    (scored + format bonus)
"{'tool': 'final_answer', ...}"                 → ok=False                (single quotes: malformed, 0 total)
```

## Why "strict only" fails at the start of training
If the base model wraps 80% of replies in fences, strict-only scoring makes **almost every reward 0**. In GRPO (Group Relative Policy Optimization), identical rewards mean advantage 0, so **nothing is learned**. Lenient finding keeps the correctness signal alive while the format bonus slowly teaches clean output.

## Rules that block cheating
- **Never repair malformed JSON.** Fixing trailing commas would teach sloppiness and blur "valid format".
- **First call wins.** Three different `final_answer`s in one reply can't be used to hedge.
- **Length cap (20,000 chars).** Bounds parsing time; a runaway reply is garbage anyway.

## How it finds JSON inside text
At every `{`, try Python's `json.JSONDecoder().raw_decode(text, position)`: it parses **one complete JSON value starting there** and reports where it ended. That correctly handles braces and quotes *inside strings* (e.g. `SELECT '{' FROM t`), which naive "count the braces" code gets wrong.

## Parser vs validator: separation of concerns
The parser answers only "is this syntactically a tool call?". An unknown tool name (`drop_database`) still **parses**; `run_tool` and the reward decide it's invalid. Each piece has one job, so each is easy to test.

## Quick check (one at a time)
1. Why give correctness credit to a fenced reply but no format credit?
2. Why is "first call wins" an anti-hacking rule?
3. Why not use a regex like `\{.*\}` to find the JSON?

<details><summary>Answers</summary>

1. Keeps a learning signal early (correct SQL still rewarded) while the missing +0.2 teaches clean output over time.
2. Otherwise the model could list several guesses and get credit if any one matches.
3. Braces/quotes inside SQL strings break it, and greedy `.*` spans multiple objects. A real JSON decoder handles strings and nesting properly.
</details>
