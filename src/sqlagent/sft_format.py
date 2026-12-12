"""Render an SFT conversation as (prompt, completion) text for training.

prompt     = system + user rendered with the model's chat template and add_generation_prompt=True,
             with the SAME template kwargs eval uses (e.g. enable_thinking=False for hybrid Qwen3).
             So training sees byte-for-byte the prompt the model gets at test time.
completion = the assistant's JSON answer + the tokenizer's end token (so the model learns to STOP).

The trainer computes loss on the completion only: the model learns to answer, not to echo the question.
"""

from __future__ import annotations


def to_prompt_completion(example: dict, tokenizer, template_kwargs: dict | None = None) -> dict:
    messages = example["messages"]
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("SFT example must end with an assistant message")
    if not getattr(tokenizer, "eos_token", None):
        raise ValueError("tokenizer has no eos_token; the model would never learn to stop")

    prompt = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True, **(template_kwargs or {})
    )
    completion = messages[-1]["content"] + tokenizer.eos_token
    return {"prompt": prompt, "completion": completion}
