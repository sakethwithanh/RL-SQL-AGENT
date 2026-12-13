"""Wrap a Hugging Face model as a GenerateFn for eval.py (runs on Kaggle GPU).

torch / transformers are imported inside the function, so the rest of the package
(and the laptop test suite) never needs them.

Decoding is GREEDY (do_sample=False): the most likely token every time, so the same
model + same prompts always give the same answers, and scores are reproducible.
"""

from __future__ import annotations

import gc


def make_hf_generator(
    model_id: str,
    max_new_tokens: int = 256,
    dtype: str = "float16",           # T4: fp16 (no native bf16)
    device: str = "cuda:0",
    chat_template_kwargs: dict | None = None,  # e.g. {"enable_thinking": False} for hybrid Qwen3
):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = getattr(torch, dtype)
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"  # decoder-only models must be left-padded for batched generation
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch_dtype, device_map=device)
    if model.dtype != torch_dtype:  # older transformers ignored `dtype=` and loaded fp32: reload properly
        del model
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch_dtype, device_map=device)
    return wrap_model(model, tok, max_new_tokens=max_new_tokens, chat_template_kwargs=chat_template_kwargs)


def wrap_model(
    model,
    tok,
    max_new_tokens: int = 256,
    chat_template_kwargs: dict | None = None,
    do_sample: bool = False,   # True only for sampling-based uses (difficulty filter); eval stays greedy
    temperature: float = 1.0,
    top_p: float = 1.0,
):
    """Turn an already-loaded (model, tokenizer), e.g. one just trained in this notebook, into a GenerateFn."""
    import torch

    model.eval()
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    template_kwargs = chat_template_kwargs or {}
    decoding = (
        dict(do_sample=True, temperature=temperature, top_p=top_p, top_k=None)
        if do_sample
        else dict(do_sample=False, temperature=None, top_p=None, top_k=None)  # greedy, silence sampling warnings
    )

    def generate(batch: list[list[dict]]) -> list[str]:
        texts = [
            tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **template_kwargs)
            for messages in batch
        ]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                **decoding,
                pad_token_id=tok.pad_token_id,
            )
        new_tokens = out[:, enc["input_ids"].shape[1]:]  # drop the prompt, keep only the reply
        return tok.batch_decode(new_tokens, skip_special_tokens=True)

    generate.model = model
    generate.tokenizer = tok
    return generate


def wrap_llama_cpp(llm, tok, max_new_tokens: int = 256, chat_template_kwargs: dict | None = None):
    """Wrap a llama-cpp-python `Llama` (a GGUF file, CPU) as a GenerateFn.

    The prompt text is built with the Hugging Face tokenizer's chat template, exactly as in
    training and eval, so the GGUF model sees the same prompt. Greedy (temperature 0).
    """
    kw = chat_template_kwargs or {}

    def generate(batch: list[list[dict]]) -> list[str]:
        replies = []
        for messages in batch:
            text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kw)
            out = llm(text, max_tokens=max_new_tokens, temperature=0.0, top_k=1, stop=["<|im_end|>", "<|endoftext|>"])
            replies.append(out["choices"][0]["text"])
        return replies

    return generate


def free_generator(generate) -> None:
    """Release GPU memory before loading the next model."""
    import torch

    for attr in ("model", "tokenizer"):
        if hasattr(generate, attr):
            delattr(generate, attr)
    gc.collect()
    torch.cuda.empty_cache()
