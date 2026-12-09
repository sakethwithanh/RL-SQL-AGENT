# RL-SQL: A Small Text-to-SQL Agent Trained with Reinforcement Learning

Teaching a small open model (~1.5B parameters) to write correct SQL by **letting it practise and grading it automatically**:
each SQL query the model writes is executed on a real database, and the reward is whether the result matches the correct answer.

**Recipe:** SFT warm-up → GRPO with verifiable (execution-based) rewards → 4-bit GGUF → free demo on Hugging Face Spaces.

**Budget:** ₹0. Kaggle free GPUs for training, Hugging Face for hosting.

> 🚧 Work in progress. See [`.knowledge/PLAN.md`](.knowledge/PLAN.md) for the full spec and [`.knowledge/TASKS.md`](.knowledge/TASKS.md) for progress.

## Results

_Coming soon. Base vs SFT vs SFT+GRPO on 300 Spider dev questions._

| Model | Execution accuracy | Valid format | Executable |
|---|---|---|---|
| Base | – | – | – |
| SFT | – | – | – |
| SFT + GRPO | – | – | – |

## Links

- Model: _TBD_
- Demo: _TBD_
- Posts: _TBD_

## Data & licence

_To be filled in Task 1.1 (Spider dataset licence + citation)._
