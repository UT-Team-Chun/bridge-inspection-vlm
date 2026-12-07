"""Batch inference with vLLM under the job contract (W-INF; zero-shot / SFT / RL evaluation).

    python -m cgm_ml.infer.batch --model DIR --items rows.jsonl --out-dir OUT [contract flags]

Rows are ms-swift rows (``messages`` with ``<image>`` placeholders, ``images``; any trailing
assistant target is ignored). The prompt is rendered once with the model's HF processor (thinking
off unless ``--enable-thinking``), the row's text kept exactly as ms-swift trains on it
(``batch_core.to_template_messages``), and fed to vLLM with the images; ``--keep-prompt-ids`` and
``cgm_ml.infer.prompt_parity`` check it token for token against the training sequence. Qwen images are resized exactly as ms-swift's Qwen template
resizes them for training (``qwen_vl_utils.fetch_image`` within ``batch_core.image_bounds``), and
vLLM is told not to resize them again; Gemma 4 images go to its processor as they are, which resizes
them to the budget in the model's processor config, as in training (``batch_core.model_family``).
``--n`` > 1 samples several completions per item (candidate generation for DPO / RFT). FP8 on one
48 GB GPU: pass the FP8 checkpoint as ``--model``, or ``--quantization fp8`` to quantize BF16
weights as they load (vLLM's dynamic FP8; the deployment evaluation added after G4), with
``--linear-backend triton`` so that Miyabi's H100 and gpu48-node's Blackwell cards run the same FP8 kernel
(vLLM picked DeepGEMM, which did not build on Miyabi, and a CUTLASS kernel that fails on sm_120).

``--thinking-budget N`` (with ``--enable-thinking``, one completion per item) caps the reasoning at
N tokens (E3, added after G4): the model thinks until it closes ``</think>`` or reaches N tokens; the
reasoning is then closed (``\n</think>\n\n``) and the answer generated with ``--max-tokens``. The
answer alone is the completion that is scored; the reasoning, its length and whether it was cut are
kept beside it (``thinking``, ``thinking_tokens``, ``thinking_cut``).
"""

import argparse
import json
import os
from pathlib import Path
from typing import Any

from PIL import Image
from qwen_vl_utils import fetch_image
from transformers import AutoProcessor
from vllm import LLM, SamplingParams

from cgm_ml.contract.config import add_contract_args, config_from_namespace
from cgm_ml.infer.batch_core import (
    QWEN,
    GenerateFn,
    image_bounds,
    images_per_prompt,
    load_rows,
    model_family,
    run_batch,
    to_template_messages,
)


def _load_images(paths: list[str], patch_size: int) -> list[Image.Image]:
    bounds = image_bounds(patch_size)
    return [fetch_image({"image": path, **bounds}, image_patch_size=patch_size) for path in paths]


def make_generate(
    llm: LLM,
    processor: Any,
    params: SamplingParams,
    *,
    enable_thinking: bool,  # noqa: ANN401
    family: str = QWEN,
    prompt_ids: list[dict[str, Any]] | None = None,
    keep_prompt_ids: int = 0,
    thinking_budget: int = 0,
) -> GenerateFn:
    """Wrap vLLM generation as the engine-independent generate function.

    ``prompt_ids`` collects the first ``keep_prompt_ids`` prompts exactly as vLLM tokenized them,
    to compare with the training template's tokens (``cgm_ml.infer.prompt_parity``)."""

    patch_size = int(processor.image_processor.patch_size)

    def generate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        requests = []
        for row in rows:
            prompt = processor.apply_chat_template(
                to_template_messages(row["messages"], family),
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            request: dict[str, Any] = {"prompt": prompt}
            if family == QWEN:
                images = _load_images(row.get("images", []), patch_size)
            else:  # the processor resizes to the model's own budget, as in training
                images = [Image.open(path).convert("RGB") for path in row.get("images", [])]
            if images:
                request["multi_modal_data"] = {"image": images[0] if len(images) == 1 else images}
                if family == QWEN:
                    request["mm_processor_kwargs"] = {"do_resize": False}  # resized above
            requests.append(request)
        thoughts: list[dict[str, Any]] = []
        if thinking_budget:
            # Stop on the closing tag as text and, where it is one token, as that token too (a
            # special token may not appear in the detokenized text).
            close_id = processor.tokenizer.convert_tokens_to_ids("</think>")
            stop_ids = [close_id] if isinstance(close_id, int) and close_id >= 0 else []
            if stop_ids and close_id == processor.tokenizer.unk_token_id:
                stop_ids = []
            think = SamplingParams(
                n=1, temperature=params.temperature, top_p=params.top_p,
                max_tokens=thinking_budget, stop=["</think>"], stop_token_ids=stop_ids,
                seed=params.seed,
            )  # fmt: skip
            first = llm.generate(requests, think, use_tqdm=False)
            for request, out in zip(requests, first, strict=True):
                text = out.outputs[0].text.removesuffix("</think>")
                thoughts.append({
                    "thinking": text,
                    "thinking_tokens": len(out.outputs[0].token_ids),
                    "thinking_cut": out.outputs[0].finish_reason == "length",
                })  # fmt: skip
                request["prompt"] = request["prompt"] + text.rstrip() + "\n</think>\n\n"
        outputs = llm.generate(requests, params, use_tqdm=False)
        if prompt_ids is not None:
            for row, out in zip(rows, outputs, strict=True):
                if len(prompt_ids) < keep_prompt_ids:
                    prompt_ids.append({"id": row["id"], "ids": list(out.prompt_token_ids)})
        results = [
            {
                "id": row["id"],
                "completions": [o.text for o in out.outputs],
                "prompt_tokens": len(out.prompt_token_ids),
                "output_tokens": [len(o.token_ids) for o in out.outputs],
                "finish_reasons": [o.finish_reason for o in out.outputs],
            }
            for row, out in zip(rows, outputs, strict=True)
        ]
        for result, thought in zip(results, thoughts, strict=False):
            result.update(thought)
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
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int, default=32)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument(
        "--thinking-budget", type=int, default=0, help="cap the reasoning at N tokens (E3)"
    )
    parser.add_argument("--quantization", default=None, help="vLLM's, e.g. fp8_per_block")
    parser.add_argument(
        "--linear-backend",
        default=None,
        help="vLLM's kernel_config linear_backend, e.g. triton (one FP8 kernel on every GPU)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--keep-prompt-ids", type=int, default=0, help="write the first N prompts' token ids"
    )
    args = parser.parse_args()
    if args.thinking_budget and (not args.enable_thinking or args.n != 1):
        parser.error("--thinking-budget needs --enable-thinking and --n 1")
    cfg = config_from_namespace(args)

    rows = load_rows(args.items, limit=round(cfg.work_units))
    processor = AutoProcessor.from_pretrained(args.model)
    llm = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        limit_mm_per_prompt={"image": images_per_prompt(rows)},
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
        seed=args.seed,
        **({"quantization": args.quantization} if args.quantization else {}),
        **(
            {"kernel_config": {"linear_backend": args.linear_backend}}
            if args.linear_backend
            else {}
        ),
    )
    params = SamplingParams(
        n=args.n,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )
    kept: list[dict[str, Any]] = []
    generate = make_generate(
        llm,
        processor,
        params,
        enable_thinking=args.enable_thinking,
        family=model_family(args.model),
        prompt_ids=kept,
        keep_prompt_ids=args.keep_prompt_ids,
        thinking_budget=args.thinking_budget,
    )
    code = run_batch(cfg, rows, generate, args.out_dir)
    if kept:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        with (args.out_dir / "prompt_ids.jsonl").open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(k) + "\n" for k in kept)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
