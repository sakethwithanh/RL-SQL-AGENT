from sqlagent.generate import wrap_llama_cpp


class FakeTok:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kw):
        assert tokenize is False and add_generation_prompt is True
        return "|".join(m["content"] for m in messages) + f"|think={kw.get('enable_thinking')}"


class FakeLlama:
    def __init__(self):
        self.calls = []

    def __call__(self, prompt, **kw):
        self.calls.append((prompt, kw))
        return {"choices": [{"text": f"reply to {prompt}"}]}


def test_wrap_llama_cpp_builds_prompt_with_template_and_is_greedy():
    llm = FakeLlama()
    gen = wrap_llama_cpp(llm, FakeTok(), max_new_tokens=99, chat_template_kwargs={"enable_thinking": False})
    out = gen([[{"role": "user", "content": "q1"}], [{"role": "user", "content": "q2"}]])
    assert out == ["reply to q1|think=False", "reply to q2|think=False"]
    prompt, kw = llm.calls[0]
    assert kw["max_tokens"] == 99 and kw["temperature"] == 0.0 and "<|im_end|>" in kw["stop"]
