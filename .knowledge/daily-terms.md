# Daily Terms

10 terms a day: **3 RL (Reinforcement Learning)** + **7 AI / GenAI (Generative AI)**.
One day at a time; new days are added as the project raises new ideas.
For each term, try to answer: **What is it? Why does it exist? Where would I see it?**
Tick `[x]` when you could explain it to a friend.

---

## Day 1 · 2026-12-11

### RL (Reinforcement Learning)
- [ ] **Policy gradient** (REINFORCE algorithm): the basic idea behind PPO and GRPO. Increase the probability of actions that led to high reward. *Search: "REINFORCE policy gradient intuition".*
- [ ] **Reward model**: a neural network trained on human preferences ("answer A is better than B") to *predict* a score. Used in RLHF (Reinforcement Learning from Human Feedback). We **don't** need one, because our reward is verifiable (run the SQL).
- [ ] **Exploration vs exploitation**: try new things (might find better answers) vs repeat what already works (safe). Temperature controls this in our project.

### AI / GenAI (Generative AI)
- [ ] **Transformer**: the neural network architecture behind almost every modern LLM (Large Language Model). Paper: *"Attention Is All You Need"* (2017).
- [ ] **Self-attention**: how each token "looks at" every other token to decide what's relevant. E.g. in "singers from France", `France` attends to `singers`.
- [ ] **Tokenizer** (BPE (Byte Pair Encoding)): splits text into tokens (word-pieces). Why "~4 characters per token" and why prompt length is measured in tokens.
- [ ] **Embedding**: turning a token (or sentence) into a list of numbers where similar meanings are close together. The model's internal "meaning space".
- [ ] **Context window**: the maximum number of tokens a model can read at once (prompt + answer). Why big schemas like `baseball_1` are a problem.
- [ ] **Base model vs instruct model**: base = raw next-token predictor trained on internet text; instruct = further trained (SFT (Supervised Fine-Tuning) + RLHF) to follow instructions and chat. We start from an instruct model.
- [ ] **Hallucination**: the model confidently produces something false, e.g. inventing a column `singer.nationality` that doesn't exist. Execution-based rewards punish this automatically.

**Bonus, if time:** watch 3Blue1Brown's *"But what is a GPT?"* and *"Attention in transformers"* on YouTube. These are the best visual intros to Transformer, embedding and attention.
