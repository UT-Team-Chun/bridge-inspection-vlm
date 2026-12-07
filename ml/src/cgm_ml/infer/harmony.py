"""LLM-jp-4-VL's Harmony chat format: a prompt that answers without thinking, and the answer.

LLM-jp-4-VL (``llm-jp/llm-jp-4-vl-9b``) is a reasoning model with an extension of the OpenAI Harmony
format. A turn may hold an ``analysis`` message (the reasoning) and then the ``final`` message:

    <|start|>assistant<|channel|>analysis<|message|>...<|end|>
    <|start|>assistant<|channel|>final<|message|>{answer}<|return|>

Its chat template takes ``reasoning_effort``; samples without reasoning were trained with ``low``
(the model's ``constants.py``), but the model card says the effort is not reliably controllable
with images. So the prompt also ends with the ``final`` channel header, as Qwen's prompt ends with
the empty think block: the model writes the answer directly, and SFT trains the same sequence
(the header in the prompt, the answer and ``<|return|>`` as the target). Framework-free, so it is
tested on the Mac; ``cgm_ml.infer.batch_hf`` uses it with the model's processor.
"""

import re
from collections.abc import Sequence
from typing import Any

FINAL_HEADER = "<|channel|>final<|message|>"
REASONING_EFFORT = "low"  # the effort LLM-jp-4-VL was trained with on samples without reasoning
STOP_TOKENS = ("<|return|>", "<|end|>")  # the end of the answer, the end of any other message
RETURN = "<|return|>"  # how the template ends the last assistant message (the trained target)
IGNORE = -100  # label of a token without loss
_MARKER = re.compile(r"<\|[^|]*\|>")
_FINAL = re.compile(r"<\|channel\|>\s*final\s*<\|message\|>")


def with_final_header(prompt: str) -> str:
    """The chat-template prompt (ending ``<|start|>assistant``) with the final channel opened."""
    if not prompt.endswith("<|start|>assistant"):
        msg = "the prompt must end with the generation prompt <|start|>assistant"
        raise ValueError(msg)
    return prompt + FINAL_HEADER


def prompt_text(tokenizer: Any, messages: Sequence[dict[str, Any]]) -> str:  # noqa: ANN401
    """The prompt of an ms-swift row: its chat template (reasoning low) with the final channel open.

    A trailing assistant turn (the SFT target) is dropped. ``<image>`` placeholders stay in the text
    for the model's processor to expand into the image tokens.
    """
    turns = list(messages)
    while turns and turns[-1]["role"] == "assistant":
        turns.pop()
    prompt = tokenizer.apply_chat_template(
        turns, tokenize=False, add_generation_prompt=True, reasoning_effort=REASONING_EFFORT
    )
    return with_final_header(prompt)


def final_answer(generated: str) -> str:
    """The answer in text generated after ``with_final_header`` (decoded with special tokens).

    It is the text up to the first stop token. If the model opened another final message anyway
    (``<|start|>assistant<|channel|>final<|message|>``), the last one is the answer, as in the
    model card's example. Harmony markers left in it are removed.
    """
    finals = list(_FINAL.finditer(generated))
    text = generated[finals[-1].end() :] if finals else generated
    for stop in STOP_TOKENS:
        text = text.split(stop, 1)[0]
    return _MARKER.sub("", text).strip()


def training_text(tokenizer: Any, messages: Sequence[dict[str, Any]]) -> tuple[str, str]:  # noqa: ANN401
    """The SFT sequence of an ms-swift row, as (prompt, target).

    The prompt is the inference prompt (``prompt_text``, the final channel open), so training and
    inference share it token for token; the target is the assistant's answer and ``<|return|>``,
    as the chat template ends the last assistant message. Only the target carries the loss.
    """
    if not messages or messages[-1]["role"] != "assistant":
        msg = "an SFT row ends with the assistant's answer"
        raise ValueError(msg)
    return prompt_text(tokenizer, messages), str(messages[-1]["content"]) + RETURN


def target_labels(input_ids: Sequence[int], target_ids: Sequence[int]) -> list[int]:
    """Labels for prompt + target: ``IGNORE`` on the prompt, the target's own ids after it.

    ``input_ids`` must end with ``target_ids`` (the prompt ends with a special token, so the two
    tokenize apart); anything else means the boundary moved and the labels would be wrong.
    """
    n, m = len(input_ids), len(target_ids)
    if m == 0 or m > n or list(input_ids[n - m :]) != list(target_ids):
        msg = "the sequence does not end with the target's tokens"
        raise ValueError(msg)
    return [IGNORE] * (n - m) + list(target_ids)
