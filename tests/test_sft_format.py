"""Tests for sft_format.py: SFT conversation → (prompt, completion) rendered exactly like eval."""

import json

import pytest

from sqlagent.sft_data import to_sft_example
from sqlagent.sft_format import to_prompt_completion

ROW = {"id": "train_00000", "db_id": "a", "question": "How many items?",
       "gold_sql": "SELECT count(*) FROM item", "schema_text": "Table item: id (integer, primary key)"}


class FakeTokenizer:
    """Mimics apply_chat_template for a ChatML-style model."""
    eos_token = "<|im_end|>"

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        self.calls.append({"n": len(messages), "add_generation_prompt": add_generation_prompt, **kwargs})
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        if add_generation_prompt:
            text += "<|im_start|>assistant\n"
            if kwargs.get("enable_thinking") is False:
                text += "<think>\n\n</think>\n\n"
        return text


def test_prompt_is_exactly_what_eval_sends():
    tok = FakeTokenizer()
    pc = to_prompt_completion(to_sft_example(ROW), tok, {"enable_thinking": False})
    assert pc["prompt"].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert tok.calls == [{"n": 2, "add_generation_prompt": True, "enable_thinking": False}]


def test_completion_is_the_json_answer_plus_end_token():
    pc = to_prompt_completion(to_sft_example(ROW), FakeTokenizer())
    assert pc["completion"].endswith("<|im_end|>")
    answer = pc["completion"][: -len("<|im_end|>")]
    assert json.loads(answer) == {"tool": "final_answer", "args": {"sql": "SELECT count(*) FROM item"}}


def test_gold_answer_is_only_in_the_completion():
    pc = to_prompt_completion(to_sft_example(ROW), FakeTokenizer())
    assert ROW["gold_sql"] not in pc["prompt"]
    assert ROW["gold_sql"] in pc["completion"]


def test_requires_assistant_last():
    ex = to_sft_example(ROW)
    ex["messages"] = ex["messages"][:-1]
    with pytest.raises(ValueError):
        to_prompt_completion(ex, FakeTokenizer())


def test_tokenizer_without_eos_rejected():
    tok = FakeTokenizer()
    tok.eos_token = None
    with pytest.raises(ValueError):
        to_prompt_completion(to_sft_example(ROW), tok)
