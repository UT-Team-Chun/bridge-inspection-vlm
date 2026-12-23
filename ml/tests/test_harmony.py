"""LLM-jp-4-VL's Harmony prompt (reasoning low, final channel open) and its answer."""

from typing import Any

import pytest

from cgm_ml.infer.harmony import (
    FINAL_HEADER,
    IGNORE,
    REASONING_EFFORT,
    final_answer,
    prompt_text,
    target_labels,
    training_text,
    with_final_header,
)


class FakeTokenizer:
    def __init__(self) -> None:
        self.calls: list[tuple[list[dict[str, Any]], dict[str, Any]]] = []

    def apply_chat_template(self, turns: list[dict[str, Any]], **kwargs: Any) -> str:  # noqa: ANN401
        self.calls.append((turns, kwargs))
        body = "".join(f"<|start|>{t['role']}<|message|>{t['content']}<|end|>" for t in turns)
        return body + ("<|start|>assistant" if kwargs.get("add_generation_prompt") else "")


def test_the_prompt_drops_the_target_and_opens_the_final_channel() -> None:
    tokenizer = FakeTokenizer()
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "<image>\n部材: 主桁"},
        {"role": "assistant", "content": '{"finding": "..."}'},
    ]
    prompt = prompt_text(tokenizer, messages)
    turns, kwargs = tokenizer.calls[0]
    assert [t["role"] for t in turns] == ["system", "user"]
    assert kwargs == {
        "tokenize": False,
        "add_generation_prompt": True,
        "reasoning_effort": REASONING_EFFORT,
    }
    assert REASONING_EFFORT == "low"
    assert prompt.endswith("<|start|>assistant" + FINAL_HEADER)
    assert "<image>\n部材: 主桁" in prompt  # the processor expands the placeholder


def test_the_final_header_needs_a_generation_prompt() -> None:
    with pytest.raises(ValueError, match="generation prompt"):
        with_final_header("<|start|>user<|message|>hi<|end|>")


@pytest.mark.parametrize(
    ("generated", "answer"),
    [
        ('{"degree": "c"}<|return|>', '{"degree": "c"}'),
        (
            '{"degree": "c"}<|return|><|endoftext|><|endoftext|>',
            '{"degree": "c"}',
        ),  # batch padding
        ('{"degree": "c"}<|end|>', '{"degree": "c"}'),
        ('  {"degree": "c"}\n', '{"degree": "c"}'),  # cut at the token limit
        ("考える<|end|>", "考える"),  # generation stops at <|end|>: what came before it
        (
            "考える<|end|><|start|>assistant<|channel|>final<|message|>{}<|return|>",
            "{}",  # a whole turn: the last final message, as in the model card
        ),
        ("<|start|>assistant<|channel|> final <|message|>{}<|return|>", "{}"),
    ],
)
def test_the_answer_is_the_final_message_up_to_its_stop_token(generated: str, answer: str) -> None:
    assert final_answer(generated) == answer


def test_training_shares_the_inference_prompt_and_ends_with_return() -> None:
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "<image>\n部材: 主桁"},
        {"role": "assistant", "content": '{"degree": "c"}'},
    ]
    prompt, target = training_text(FakeTokenizer(), messages)
    assert prompt == prompt_text(FakeTokenizer(), messages)
    assert target == '{"degree": "c"}<|return|>'
    with pytest.raises(ValueError, match="assistant"):
        training_text(FakeTokenizer(), messages[:2])


def test_only_the_target_carries_the_loss() -> None:
    assert target_labels([5, 6, 7, 8, 9], [8, 9]) == [IGNORE, IGNORE, IGNORE, 8, 9]
    with pytest.raises(ValueError, match="target"):
        target_labels([5, 6, 7, 8, 9], [7, 9])  # the boundary moved
    with pytest.raises(ValueError, match="target"):
        target_labels([5], [])
