"""Batch inference with HF generate under the job contract, for a model vLLM does not run.

    python -m cgm_ml.infer.batch_hf --model DIR --items rows.jsonl --out-dir OUT [contract flags]

LLM-jp-4-VL-9B (``llm-jp/llm-jp-4-vl-9b``, the base-model comparison E24) ships its own model code
(``trust_remote_code``), which neither vLLM nor ms-swift registers. Rows, outputs and the contract
are those of ``cgm_ml.infer.batch``, so ``cgm_ml.eval.score`` reads the outputs unchanged.

- The prompt is the model's chat template with ``reasoning_effort`` low and the final channel
  opened (``cgm_ml.infer.harmony``): the answer comes without reasoning, as with thinking off for
  Qwen and Gemma. The completion is the final answer (``harmony.final_answer``).
- Photographs are tiled by the model's processor into 512 px tiles of 256 tokens each, plus a
  thumbnail; ``--max-dynamic-patch 4`` (the processor's default is 12) gives a 4:3 photograph
  4 tiles and the thumbnail, 1,280 image tokens, near Qwen3.8's 1,024 and Gemma 4's 1,120.
- ``--adapter`` evaluates a LoRA checkpoint of ``cgm_ml.train.sft_hf``: PEFT merges it into the
  base in memory (ms-swift's export cannot load this model). Given twice, the adapters merge in
  order: the SFT checkpoint, then an RL checkpoint of ``cgm_ml.train.grpo_hf`` trained on it.
- Prompts are encoded one row at a time and generated in left-padded batches of
  ``--batch-size``; ``--n`` > 1 samples several completions per item.
- Sampling is temperature and top-p only, as vLLM samples in ``cgm_ml.infer.batch`` and in
  ms-swift's GRPO rollouts: ``--top-k 0`` (the default) turns off transformers' own default of 50,
  which applies when neither the call nor the model's generation config sets it. Until 2026-10-19
  it was not passed, so the 8-sample runs of LLM-jp-4-VL-9B's SFT sampled from the top 50 tokens.
- The model code was written for transformers 4.57: its class gets the ``post_init()`` call
  transformers 5 needs (``cgm_ml.llmjpvl_compat``). Without flash-attn it runs
  eager attention, and ``--attn sdpa`` (default) switches the language model and the vision tower
  to PyTorch SDPA after loading.
"""

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from PIL import Image
from transformers import AutoProcessor
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from cgm_ml.contract.config import add_contract_args, config_from_namespace
from cgm_ml.infer.batch_core import (
    LLMJPVL,
    GenerateFn,
    cut_at_stop,
    load_rows,
    model_family,
    run_batch,
)
from cgm_ml.infer.harmony import STOP_TOKENS, final_answer, prompt_text
from cgm_ml.llmjpvl_compat import auto_model_reference, with_post_init


def use_attention(model: Any, kind: str) -> str:  # noqa: ANN401
    """Switch the language model and the vision tower to ``kind`` attention; return what is set."""
    for part in (model.language_model, model.vision_backbone):
        setter = getattr(part, "set_attn_implementation", None)
        if setter is not None:
            setter(kind)
        else:
            part.config._attn_implementation = kind  # noqa: SLF001  (read at every forward)
    return str(model.language_model.config._attn_implementation)  # noqa: SLF001


def merge_adapters(model: Any, adapters: Sequence[Path]) -> Any:  # noqa: ANN401
    """Merge LoRA checkpoints into ``model`` in order (ms-swift's export cannot load this model).

    An RL adapter of ``cgm_ml.train.grpo_hf`` was trained on the SFT adapter merged into the base,
    so it is merged after it, as in training.
    """
    for adapter in adapters:
        model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    return model


def left_pad(sequences: list[torch.Tensor], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Stack 1-D token tensors, padded on the left, with their attention mask."""
    width = max(len(s) for s in sequences)
    ids = torch.full((len(sequences), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(sequences), width), dtype=torch.long)
    for i, s in enumerate(sequences):
        ids[i, width - len(s) :] = s
        mask[i, width - len(s) :] = 1
    return ids, mask


def stop_token_ids(tokenizer: Any) -> list[int]:  # noqa: ANN401
    """The ids of the tokens that end an answer (``harmony.STOP_TOKENS``)."""
    return [int(tokenizer.convert_tokens_to_ids(t)) for t in STOP_TOKENS]


def encode_prompt(processor: Any, row: dict[str, Any]) -> Any:  # noqa: ANN401
    """A row's inference prompt (``harmony.prompt_text``) with its photographs, as tensors."""
    images = [Image.open(path).convert("RGB") for path in row.get("images", [])]
    prompt = prompt_text(processor.tokenizer, row["messages"])
    return processor(images=images or None, text=prompt, return_tensors="pt")


def sampling_kwargs(temperature: float, top_p: float, top_k: int) -> dict[str, Any]:
    """generate()'s sampling flags; ``top_k`` 0 is off (transformers would apply 50 otherwise)."""
    if temperature <= 0:
        return {"do_sample": False}
    return {"do_sample": True, "temperature": temperature, "top_p": top_p, "top_k": top_k}


def make_generate(
    model: Any,  # noqa: ANN401
    processor: Any,  # noqa: ANN401
    *,
    n: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    batch_size: int,
    top_k: int = 0,
    prompt_ids: list[dict[str, Any]] | None = None,
    keep_prompt_ids: int = 0,
) -> GenerateFn:
    """Wrap HF generation as the engine-independent generate function of ``batch_core``."""
    tokenizer = processor.tokenizer
    stop_ids = stop_token_ids(tokenizer)
    pad_id = int(tokenizer.pad_token_id)

    def run(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        encoded = [encode_prompt(processor, row) for row in rows]
        sequences = [e["input_ids"][0] for e in encoded]
        ids, mask = left_pad(sequences, pad_id)
        pixels = [e["pixel_values"] for e in encoded if "pixel_values" in e]
        out = model.generate(
            pixel_values=torch.cat(pixels).to(model.device, dtype=model.dtype) if pixels else None,
            input_ids=ids.to(model.device),
            attention_mask=mask.to(model.device),
            max_new_tokens=max_new_tokens,
            num_return_sequences=n,
            eos_token_id=stop_ids,
            pad_token_id=pad_id,
            **sampling_kwargs(temperature, top_p, top_k),
        )  # only the new tokens (the model generates from input embeddings), n rows per item
        if prompt_ids is not None:
            for row, seq in zip(rows, sequences, strict=True):
                if len(prompt_ids) < keep_prompt_ids:
                    prompt_ids.append({"id": row["id"], "ids": seq.tolist()})
        results = []
        for i, (row, seq) in enumerate(zip(rows, sequences, strict=True)):
            texts, lengths, reasons = [], [], []
            for new in out[i * n : (i + 1) * n].tolist():
                kept, stopped = cut_at_stop(new, stop_ids)
                texts.append(final_answer(tokenizer.decode(kept, skip_special_tokens=False)))
                lengths.append(len(kept))
                reasons.append("stop" if stopped else "length")
            results.append(
                {
                    "id": row["id"],
                    "completions": texts,
                    "prompt_tokens": len(seq),
                    "output_tokens": lengths,
                    "finish_reasons": reasons,
                }
            )
        return results

    def generate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for start in range(0, len(rows), batch_size):
            results.extend(run(rows[start : start + batch_size]))
        return results

    return generate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_contract_args(parser, default_kind="batch_item")
    parser.add_argument("--model", default=os.environ.get("CGM_MODEL_DIR"))
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path(os.environ.get("CGM_OUT_DIR", "out")))
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument(
        "--top-k", type=int, default=0, help="0 (default) is off, as in vLLM's sampling"
    )
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-dynamic-patch", type=int, default=4)
    parser.add_argument("--attn", choices=("sdpa", "eager"), default="sdpa")
    parser.add_argument(
        "--adapter",
        type=Path,
        action="append",
        default=[],
        help="a LoRA checkpoint merged in memory; repeat to merge several in order (SFT, then RL)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--keep-prompt-ids", type=int, default=0, help="write the first N prompts' token ids"
    )
    args = parser.parse_args()
    cfg = config_from_namespace(args)
    if model_family(args.model) != LLMJPVL:
        sys.exit(
            f"{args.model}: batch_hf runs LLM-jp-4-VL (model_type llmjpvl); use cgm_ml.infer.batch"
        )

    torch.manual_seed(args.seed)
    rows = load_rows(args.items, limit=round(cfg.work_units))
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    processor.max_dynamic_patch = args.max_dynamic_patch
    model_cls = with_post_init(
        get_class_from_dynamic_module(auto_model_reference(args.model), args.model)
    )
    model = model_cls.from_pretrained(args.model, dtype=torch.bfloat16, use_flash_attn=False)
    model = merge_adapters(model, args.adapter)
    model = model.eval().to("cuda")
    attention = use_attention(model, args.attn) if args.attn != "eager" else "eager"
    print(
        json.dumps(
            {
                "attention": attention,
                "max_dynamic_patch": args.max_dynamic_patch,
                "adapters": [str(a) for a in args.adapter],
                "top_k": args.top_k,
            }
        )
    )
    kept: list[dict[str, Any]] = []
    generate = make_generate(
        model,
        processor,
        n=args.n,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_tokens,
        batch_size=args.batch_size,
        top_k=args.top_k,
        prompt_ids=kept,
        keep_prompt_ids=args.keep_prompt_ids,
    )
    code = run_batch(cfg, rows, generate, args.out_dir)
    if kept:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        with (args.out_dir / "prompt_ids.jsonl").open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(k) + "\n" for k in kept)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
