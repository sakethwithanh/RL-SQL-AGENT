# Glossary

Every acronym and term used in this project. Full form → plain meaning → where it shows up.
Updated whenever a new term appears.

## Training methods

| Short | Full form | Plain meaning (10th-grade) | Where |
|---|---|---|---|
| **ML** | Machine Learning | Computers learning patterns from examples instead of being hand-programmed | everywhere |
| **LLM** | Large Language Model | A big text-predicting model (like the one we fine-tune) | everywhere |
| **SFT** | Supervised Fine-Tuning | Studying from a **solved guide**: the model copies correct question → answer examples | Stage 5 |
| **RL** | Reinforcement Learning | Learning by **practice + marks**: try, get scored, do more of what scored well | Stage 6 |
| **RLVR** | Reinforcement Learning with Verifiable Rewards | RL where marks come from an **automatic checker** (run the SQL, compare result), no human grader | Stage 6 |
| **GRPO** | Group Relative Policy Optimization | The model writes **8 answers** to one question; answers scoring **above the group average** are made more likely, below-average ones less likely | Stage 6 |
| **PPO** | Proximal Policy Optimization | Older RL method; needs an extra "critic" model, so more memory. GRPO avoids that | background |
| **Policy** | – | The model's habits: how likely it is to write each answer | GRPO |
| **Reward** | – | The marks given to one answer | Stage 3 |
| **Advantage** | – | Reward minus group average: "how much better than your usual" | GRPO |
| **Reward hacking** | – | Model scores marks by exploiting a loophole in the checker, not by being right | Stage 3, 6 |

## Model size and efficiency

| Short | Full form | Plain meaning | Where |
|---|---|---|---|
| **B** (e.g. 1.5B) | Billion parameters | Size of the model's "brain" (number of adjustable numbers) | model choice |
| **LoRA** | Low-Rank Adaptation | Train a **small add-on** (adapter) instead of the whole model: like sticky notes in a textbook instead of rewriting it | Stage 5–6 |
| **QLoRA** | Quantized Low-Rank Adaptation | LoRA on a model loaded in compressed 4-bit form, to fit on a small GPU | Stage 5–6 |
| **Quantization** | – | Storing numbers with fewer bits (e.g. 4-bit), smaller and faster, slightly less precise | Stage 5–7 |
| **GGUF** | GPT-Generated Unified Format | File format for running compressed models fast on a normal CPU | Stage 7–8 |
| **fp16 / bf16** | 16-bit floating point / brain floating point 16 | Two ways to store numbers in 16 bits. T4 GPU supports fp16, not bf16 | Kaggle |
| **OOM** | Out Of Memory | GPU ran out of memory; the run crashes | Kaggle |

## Data and evaluation

| Term | Meaning | Where |
|---|---|---|
| **Train set** | Textbook exercises with solutions: the model learns from these | Spider train (8,659) |
| **Dev set** | Pre-board exam: unseen questions to measure progress | Spider dev → `eval_300` |
| **Test set** | Sealed board exam: final honest check | Spider test (untouched) |
| **Overfitting** | Mugging up answers instead of learning the method: great train marks, poor dev marks | everywhere |
| **Gold SQL** | The answer-key SQL from the dataset | Spider `query` field |
| **Label noise** | Mistakes in the answer key | Spider has some |
| **Execution accuracy** | % of questions where the model's SQL returns the **same result** as the gold SQL | main metric |
| **Schema** | The structure of a database: tables, columns, types | prompts |

## Tools and infrastructure

| Short | Full form | Plain meaning | Where |
|---|---|---|---|
| **SQL** | Structured Query Language | Language for asking databases questions | everywhere |
| **SQLite** | – | A whole database stored in a single file; Spider ships these | Stage 1–2 |
| **JSON / JSONL** | JavaScript Object Notation / JSON Lines | Text format for structured data / one JSON object per line | data files |
| **GPU** | Graphics Processing Unit | Chip that does the heavy maths for training | Kaggle T4 |
| **CPU** | Central Processing Unit | Normal computer processor; runs the demo | HF Space |
| **T4** | NVIDIA Tesla T4 | The free 16 GB GPU on Kaggle | Kaggle |
| **HF** | Hugging Face | Website hosting models, datasets and demos | Hub, Spaces |
| **TRL** | Transformer Reinforcement Learning | Hugging Face library with SFT and GRPO trainers | Stage 5–6 |
| **API** | Application Programming Interface | A way for programs to talk to a service | HF, optional API model |
| **UI** | User Interface | The screen the user interacts with | Gradio demo |
| **CI/CD** | Continuous Integration / Continuous Deployment | Auto-testing/deploying code (not used yet) | – |
| **SHA-256** | Secure Hash Algorithm, 256-bit | A file's fingerprint; one changed byte changes it completely | download check |
| **uv** | – (name, not an acronym) | Fast Python package/environment manager | setup |
| **TDD** | Test-Driven Development | Write the test first, watch it fail, then write code until it passes | Stage 2–3 |

## Database terms

| Term | Plain meaning (10th-grade) | Example |
|---|---|---|
| **Table** | One sheet of a spreadsheet: rows and columns | `singer` |
| **Column** | One field every row has | `Age` |
| **Primary key** | Each row's unique **roll number** | `singer.Singer_ID` |
| **Foreign key** | A column that stores **another table's roll number**, i.e. a link between tables | `concert.Stadium_ID -> stadium.Stadium_ID` |
| **JOIN** | Matching rows from two tables using the link | concert + stadium |
| **Prompt** | The full text given to the model as its "question paper" | schema + question |
| **Token** | A word-piece the model reads; roughly 4 characters of English. Prompt length is measured in tokens | `schema_text` ≈ 156 tokens median |

## RL (Reinforcement Learning) training terms

| Short | Full form | Plain meaning (10th-grade) |
|---|---|---|
| **G** / `num_generations` | Group size | How many answers GRPO (Group Relative Policy Optimization) writes per question (we plan 8) |
| **Temperature** | – | Randomness when picking tokens; needs to be > 0 so the 8 answers differ |
| **Advantage** | – | (reward − group mean) / group std: "how much better than your usual" |
| **std** | Standard deviation | How spread out a set of scores is |
| **Critic / value model** | – | PPO (Proximal Policy Optimization)'s extra network that *predicts* the expected score; GRPO replaces it with the measured group average |
| **Clipping (ε, epsilon)** | – | Speed limit: each token's probability can change by at most ~20% per update |
| **KL** | Kullback–Leibler divergence | How different two probability habits are; the KL penalty is a rubber band pulling the model back toward the reference model |
| **β (beta)** | – | Strength of the KL rubber band (0 = off) |
| **Reference model** | – | Frozen copy of the starting (SFT (Supervised Fine-Tuning)) model, used to measure drift |
| **RLHF** | Reinforcement Learning from Human Feedback | RL where rewards come from human preferences (via a reward model), e.g. early ChatGPT |
| **Difficulty filter** | – | Keep only training questions the model gets right 1–3 out of 4 times, where learning happens |
| **Gradient** | – | The direction and size of each nudge to the model's numbers |

## Data engineering terms

| Term | Plain meaning (10th-grade) |
|---|---|
| **Normalization** (of text) | Tidying the *look* (spaces, semicolons) without changing the *meaning* |
| **Semantic equivalence** | Two queries mean the same thing; we test it by running both and comparing results |
| **Idempotent** | Doing it twice = doing it once (`normalize(normalize(x)) == normalize(x)`) |
| **State machine** | Code whose behaviour depends on a small remembered state (e.g. "inside quotes?") |
| **Caching** | Compute once, reuse (each DB schema built once for many questions) |
| **Stable ID** | An example's name never changes between runs (`train_00042`), so results line up |

## Sampling terms

| Term | Plain meaning (10th-grade) |
|---|---|
| **Random seed** | The starting number for "random" choices: same seed, same picks, every time. Makes randomness repeatable |
| **Stratified sampling** | Board-paper "chapter-wise weightage": split into groups (strata = databases), sample each group in proportion to its size |
| **Largest-remainder method** | Fair rounding: floor every share, then give leftover seats to the biggest fractional parts (used for elections too) |
| **Sampling bias** | A sample that doesn't represent the whole (e.g. first 300 = only 6 DBs) |

## Security terms

| Term | Plain meaning (10th-grade) |
|---|---|
| **Defense in depth** | Several independent safety layers, so one failing doesn't cause disaster (exam-hall security) |
| **Allow-list** | "Only these are allowed"; everything else is denied by default (fails safe) |
| **Block-list** | "These are forbidden"; everything else is allowed (fails open if you forget something) |
| **Authorizer** (SQLite) | Our function SQLite calls before each operation, answering OK or DENY |
| **Progress handler** (SQLite) | Our function SQLite calls every N internal steps; used as a timer to stop slow queries |
| **CTE** | Common Table Expression: `WITH name AS (...)`, a named temporary result. Can also prefix DELETE/INSERT |
| **Untrusted input** | Anything you didn't write and can't predict (model-generated SQL) |

## Measurement terms

| Term | Plain meaning (10th-grade) |
|---|---|
| **Profiling** | Measuring how something actually behaves (time, size, errors) before relying on it |
| **Percentile (p50, p99)** | p50 = middle value (median); p99 = 99% of values are below this. Worst cases hide in the tail |
| **Regression test** | A test added for a bug found in the wild, so it can never silently come back |
| **Unscorable question** | One whose gold answer is broken / times out / can't be verified, so no fair marks are possible |

## Agent terms

| Term | Plain meaning (10th-grade) |
|---|---|
| **System prompt** | The fixed instructions at the top of every question paper |
| **Chat template** | Each model's own special-token wrapping of system/user/assistant messages |
| **Tool call** | The model's request to do something: `{"tool": "run_sql", "args": {...}}` |
| **Observation** | What the agent sees after acting (a tool's output text) |
| **Episode / trajectory** | One full attempt at a question: all turns from first call to `final_answer` |
| **Ablation** | An experiment that removes or changes one thing to measure its effect (e.g. with vs without reasoning) |
| **Input validation** | Checking untrusted input against what's allowed before using it (table name vs real table list) |

## Comparison terms

| Term | Plain meaning (10th-grade) |
|---|---|
| **Multiset (bag)** | Like a set, but counts duplicates: {France×2, US×1}. Python: `Counter` |
| **Floating-point error** | Computers store decimals approximately: `0.1 + 0.2 = 0.30000000000000004` |
| **Backtracking search** | Try a choice, go deeper; if stuck, undo and try the next choice |
| **Pruning** | Skipping choices that obviously can't work (columns with different values) |
| **Bounded worst case** | A hard limit on how long code can take, essential inside a training loop |
| **False negative (in scoring)** | A correct answer marked wrong (e.g. ties under ORDER BY) |
| **False positive (in scoring)** | A wrong answer marked correct (e.g. empty vs empty) |

## Reward terms

| Term | Plain meaning (10th-grade) |
|---|---|
| **Reward shaping** | Giving partial marks (format, executes) so learning can start before full answers are correct |
| **Reward farming** | Collecting easy partial marks instead of attempting the real answer |
| **Reward annealing** | Gradually reducing partial marks over training once their job is done |
| **Mutation testing** | Breaking code on purpose to check that the tests notice |
| **Pure function** | Output depends only on inputs; no hidden state, no side effects. Easy to test and trust |
| **lru_cache** | Python's built-in memoization: remember recent results so repeat calls are instant |

## Hardware terms

| Short | Full form | Plain meaning (10th-grade) |
|---|---|---|
| **CUDA** | Compute Unified Device Architecture | NVIDIA's software layer that lets programs (like PyTorch) use the GPU |
| **Compute capability** | – | NVIDIA's version number for a GPU's features (T4 = 7.5 "Turing"; bf16 tensor cores need ≥ 8.0 "Ampere") |
| **Tensor cores** | – | Special GPU circuits that do matrix maths very fast, but only for supported number formats |
| **Emulation** | – | Doing in software what the hardware can't do natively: works, but slowly |
| **Environment drift** | – | The machine you run on changes over time (Kaggle 3.11 → 3.13); pin and re-verify |

## Model types

| Term | Plain meaning (10th-grade) |
|---|---|
| **Pretraining** | Stage 1: read trillions of words, learn to predict the next word. Costs millions of dollars; done by Qwen/Meta/etc. |
| **Base model** | Result of pretraining only: knows a lot, but just *continues text*; doesn't reliably follow instructions (e.g. `Qwen3-1.7B-Base`) |
| **Post-training** | Stage 2: SFT on instruction→answer examples + RL for helpfulness. Turns a base model into an assistant |
| **Instruct / chat model** | Base model + post-training: answers questions, follows formats (e.g. `Qwen2.5-Coder-1.5B-Instruct`, `Qwen3-4B-Instruct-2507`). Note: `Qwen3-1.7B` (no suffix) is already post-trained |
| **Fine-tuning** | Further training of an already-trained model for a specific job: what we do (stage 3: our SQL task) |
| **Checkpoint** | A saved copy of a model's weights at some point in training |
