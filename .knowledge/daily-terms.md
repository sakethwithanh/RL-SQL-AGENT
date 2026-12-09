# Daily Terms

10 **deep** terms a day: **3 RL (Reinforcement Learning)** + **7 AI / GenAI (Generative AI)**.
Level: beyond basics (you already know transformer, attention, tokens, embeddings, context window). Think PPO / clipping / KL level.
One day at a time; new days are added as the project raises new ideas.
For each: **What problem does it solve? How, mechanically? What's the trade-off?**
Tick `[x]` when you could explain it to a friend.

---

## Day 1 · 2026-12-11

### RL (Reinforcement Learning)

- [ ] **On-policy vs off-policy + importance sampling ratio**
  On-policy = learn only from answers the *current* model wrote; off-policy = learn from answers an *older/other* model wrote.
  The fix for "slightly old data" is to reweight by `π_new(token) / π_old(token)`, the **importance sampling ratio**. This is **exactly the ratio PPO (Proximal Policy Optimization) clipping clips**. GRPO (Group Relative Policy Optimization) takes several update steps per batch, so later steps are slightly off-policy.
  *Ask yourself:* why does the ratio blow up if the policies drift far apart?

- [ ] **GAE (Generalized Advantage Estimation)**
  PPO's way of computing advantage from the critic: blends short-horizon estimates (low variance, biased) and long-horizon ones (unbiased, noisy) with a knob **λ (lambda)**. A classic **bias–variance trade-off**.
  GRPO throws all of this away and uses the group mean instead.
  *Search:* "GAE lambda bias variance" (Schulman et al., 2015).

- [ ] **Entropy collapse**
  **Entropy** = how spread out the model's probabilities are. During RL the model can become overconfident, so all G answers become identical, all advantages become 0, and **learning stalls**.
  Fixes: higher temperature, entropy bonus, "clip-higher" (an asymmetric clip range, from the DAPO paper).
  **We will monitor entropy in Stage 6.**

### AI / GenAI (Generative AI)

- [ ] **KV cache (Key-Value cache)**
  During generation, each new token's attention needs the keys and values of all previous tokens. Cache them instead of recomputing, which turns O(n²) recomputation into O(n) per token.
  Cost: memory grows with `layers × heads × head_dim × sequence length × batch`. **This is why GRPO's 8 answers × long prompts eat T4 (NVIDIA Tesla T4) memory.**

- [ ] **GQA (Grouped-Query Attention)**
  Many query heads **share** one key/value head, which shrinks the KV cache several-fold with little quality loss. Spectrum: MHA (Multi-Head Attention) → GQA → MQA (Multi-Query Attention). Qwen and Llama use GQA.

- [ ] **RoPE (Rotary Position Embedding)**
  Encodes position by **rotating** query/key vectors by an angle proportional to position, so their dot product depends only on **relative** distance. Enables context-length extension tricks (NTK scaling, YaRN).
  *Ask yourself:* why is relative position better than absolute?

- [ ] **FlashAttention**
  Same exact attention math, but computed in **tiles** inside the GPU's (Graphics Processing Unit's) tiny fast memory (SRAM), never writing the full n×n attention matrix to slow memory (HBM (High Bandwidth Memory)). It's **IO-aware**: speed comes from fewer memory reads/writes, not fewer FLOPs (Floating-Point Operations).
  **Project relevance:** FlashAttention-2 needs Ampere-or-newer GPUs; the **T4 is Turing (older)**. One reason T4 training is slower, and why Unsloth's own kernels matter.

- [ ] **MoE (Mixture of Experts)**
  Replace one big feed-forward layer with many "experts" plus a **router** that sends each token to the top-k experts. Total parameters are huge, but **active** parameters per token are small (names like "30B-A3B" = 30B total, 3B active). Trade-offs: load balancing, memory to hold all experts.

- [ ] **DPO (Direct Preference Optimization)**
  Alignment **without** a reward model and **without** RL. It derives a simple classification-style loss directly from the RLHF (Reinforcement Learning from Human Feedback) objective (reward − β·KL), trained on (chosen, rejected) answer pairs. Hidden insight: `β · log(π / π_ref)` acts as an **implicit reward**.
  *Paper:* "Direct Preference Optimization: Your Language Model is Secretly a Reward Model" (Rafailov et al., 2023).
  *Ask yourself:* why can't DPO replace GRPO for our project? (Hint: what data does each need?)

- [ ] **Speculative decoding**
  A small fast **draft model** guesses k tokens ahead; the big model **verifies all k in one forward pass** and keeps the agreeing prefix. With the right acceptance rule, the output distribution is **identical** to the big model alone, just 2–3× faster.
