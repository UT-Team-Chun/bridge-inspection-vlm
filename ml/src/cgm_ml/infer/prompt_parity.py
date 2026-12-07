"""Prompt parity: the tokens vLLM saw at inference against the tokens ms-swift trains on.

    python -m cgm_ml.infer.prompt_parity --model DIR --model-type gemma4 --template gemma4 \\
        --items rows.jsonl --prompt-ids OUT/prompt_ids.jsonl

``prompt_ids.jsonl`` comes from a batch inference run with ``--keep-prompt-ids N``: the prompts
exactly as vLLM tokenized them (chat template, image tokens, special tokens). For the same rows,
ms-swift's template encodes the row as in training (thinking off). The inference prompt must be a
prefix of the training sequence: with thinking off both end the prompt with the empty thinking
block (Qwen's ``<think>\n\n</think>\n\n``, Gemma 4's ``<|channel>thought\n<channel|>``), which
ms-swift adds to the answer and leaves out of the loss (``ignore_empty_think``). Any difference is
printed with its position. CPU only (the processor and the template, no weights), so it runs on a
login node.

``--hf N`` makes the inference side here instead, for the first N rows: the prompt as
``cgm_ml.infer.batch`` renders it (``batch_core.to_template_messages``, Qwen photographs resized
as there), tokenized by the HF processor. vLLM tokenizes Qwen's prompts as the processor does (the
M1/U2 smoke tests), so this checks a Qwen model in minutes without a batch run; it cannot show a
budget vLLM takes from elsewhere (Gemma 4's image tokens, 2026-10-15), which only a batch run's
``--keep-prompt-ids`` shows.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image
from qwen_vl_utils import fetch_image
from swift.model import get_processor
from swift.template import get_template

from cgm_ml.infer.batch_core import (
    QWEN,
    image_bounds,
    load_rows,
    model_family,
    to_template_messages,
)

IGNORE = -100


def training_sequence(template: Any, row: dict[str, Any]) -> tuple[list[int], int]:  # noqa: ANN401
    """The sequence ms-swift trains on and the index of its first token with a loss."""
    encoded = template.encode(row)
    ids, labels = list(encoded["input_ids"]), list(encoded["labels"])
    return ids, next((i for i, label in enumerate(labels) if label != IGNORE), len(ids))


def first_difference(a: list[int], b: list[int]) -> int | None:
    """The first index where two token lists differ (the shorter length if one is a prefix)."""
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def hf_prompt_ids(processor: Any, model: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:  # noqa: ANN401
    """The inference prompts of ``rows`` as batch inference renders them, tokenized by the processor."""
    family = model_family(model)
    seen = []
    for row in rows:
        text = processor.apply_chat_template(
            to_template_messages(row["messages"], family),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        paths = row.get("images", [])
        if family == QWEN:  # resized exactly as cgm_ml.infer.batch resizes them for vLLM
            patch = int(processor.image_processor.patch_size)
            bounds = image_bounds(patch)
            images = [fetch_image({"image": p, **bounds}, image_patch_size=patch) for p in paths]
            encoded = processor(
                text=[text], images=images or None, do_resize=False, return_tensors="pt"
            )
        else:
            images = [Image.open(p).convert("RGB") for p in paths]
            encoded = processor(text=[text], images=images or None, return_tensors="pt")
        seen.append({"id": row["id"], "ids": encoded["input_ids"][0].tolist()})
    return seen


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-type", required=True)
    parser.add_argument("--template", required=True)
    parser.add_argument("--items", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt-ids", type=Path)
    source.add_argument("--hf", type=int, metavar="N", help="tokenize the first N prompts here")
    args = parser.parse_args(argv)
    ordered = load_rows(args.items, limit=args.hf)
    rows = {row["id"]: row for row in ordered}
    processor = get_processor(args.model, model_type=args.model_type)
    if args.hf is not None:
        seen = hf_prompt_ids(processor, args.model, ordered)
    else:
        text = args.prompt_ids.read_text(encoding="utf-8")
        seen = [json.loads(line) for line in text.splitlines()]
        rows = {row["id"]: row for row in load_rows(args.items, limit=None)}
    template = get_template(processor, template_type=args.template, enable_thinking=False)
    template.set_mode("train")
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    mismatches = 0
    for record in seen:
        full, first_loss = training_sequence(template, rows[record["id"]])
        trained = full[: len(record["ids"])]  # the inference prompt must be a prefix of it
        at = first_difference(trained, record["ids"])
        if at is None:
            print(
                f"{record['id']}: prefix of the training sequence ({len(trained)} tokens; the loss "
                f"starts at {first_loss})"
            )
            continue
        mismatches += 1
        context = slice(max(0, at - 3), at + 5)
        print(
            f"{record['id']}: differ at {at} (training {len(trained)}, inference "
            f"{len(record['ids'])} tokens)\n"
            f"  training : {tokenizer.convert_ids_to_tokens(trained[context])}\n"
            f"  inference: {tokenizer.convert_ids_to_tokens(record['ids'][context])}"
        )
    print("parity OK" if not mismatches else f"{mismatches} of {len(seen)} prompts differ")
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
