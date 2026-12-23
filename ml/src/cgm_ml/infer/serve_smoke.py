"""M1 smoke test: vLLM loads Qwen3.8-27B and answers synthetic images with thinking off.

Checks (written to <out>/m1_summary.json):
- model load time, generation time, output tokens/s
- share of outputs that parse as JSON
- prompt parity: the HF processor and vLLM count the same number of prompt tokens
  (including the expanded image tokens) for the identical rendered prompt

Synthetic images only (no inspection data), so the outputs are safe to keep anywhere.
"""

import argparse
import json
import random
import time
from pathlib import Path

from PIL import Image, ImageDraw
from transformers import AutoProcessor
from vllm import LLM, SamplingParams

SYSTEM_PROMPT = (
    "あなたは経験豊富な橋梁点検員です。写真と部材の情報から、点検記録を JSON で答えてください。"
)
USER_PROMPT = (
    "部材: 主桁（鋼）\n"
    "次のキーだけを持つ JSON を 1 つ出力してください: "
    '{"finding": 所見文（日本語 1 文）, "damage_type": 損傷の種類 または "損傷なし", '
    '"degree": "a"〜"e"}'
)


def make_synthetic_images(out_dir: Path, n_images: int, seed: int) -> list[Path]:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(n_images):
        img = Image.new("RGB", (1280, 960), (rng.randint(90, 160),) * 3)
        draw = ImageDraw.Draw(img)
        for _ in range(rng.randint(5, 30)):
            x0, y0 = rng.randint(0, 1279), rng.randint(0, 959)
            x1, y1 = x0 + rng.randint(-300, 300), y0 + rng.randint(-300, 300)
            color = (rng.randint(60, 200), rng.randint(40, 120), rng.randint(20, 80))
            draw.line([(x0, y0), (x1, y1)], fill=color, width=rng.randint(1, 6))
        path = out_dir / f"synthetic_{i:02d}.jpg"
        img.save(path, quality=92)
        paths.append(path)
    return paths


def build_messages() -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": USER_PROMPT}]},
    ]


def parse_json(text: str) -> dict | None:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="local snapshot directory of the model")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--n-images", type=int, default=10)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=192)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    images = make_synthetic_images(args.out / "smoke_images", args.n_images, args.seed)
    processor = AutoProcessor.from_pretrained(args.model)
    prompt = processor.apply_chat_template(
        build_messages(), tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    hf_prompt_tokens = []
    for path in images:
        with Image.open(path) as img:
            encoded = processor(text=[prompt], images=[img.convert("RGB")], return_tensors="pt")
        hf_prompt_tokens.append(int(encoded["input_ids"].shape[1]))

    t0 = time.time()
    llm = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        max_num_seqs=16,
        limit_mm_per_prompt={"image": 1},
        gpu_memory_utilization=0.85,
        seed=args.seed,
    )
    load_s = time.time() - t0

    requests = []
    for path in images:
        with Image.open(path) as img:
            requests.append({"prompt": prompt, "multi_modal_data": {"image": img.convert("RGB")}})
    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    t1 = time.time()
    outputs = llm.generate(requests, params)
    gen_s = time.time() - t1

    rows = []
    for path, hf_n, out in zip(images, hf_prompt_tokens, outputs, strict=True):
        text = out.outputs[0].text
        rows.append(
            {
                "image": path.name,
                "hf_prompt_tokens": hf_n,
                "vllm_prompt_tokens": len(out.prompt_token_ids),
                "output_tokens": len(out.outputs[0].token_ids),
                "text": text,
                "json_ok": parse_json(text) is not None,
            }
        )
    with (args.out / "m1_outputs.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    n_out_tokens = sum(r["output_tokens"] for r in rows)
    summary = {
        "model": args.model,
        "n_images": len(rows),
        "load_s": round(load_s, 1),
        "generate_s": round(gen_s, 2),
        "output_tokens": n_out_tokens,
        "output_tok_per_s": round(n_out_tokens / gen_s, 1) if gen_s > 0 else None,
        "non_empty": sum(1 for r in rows if r["text"].strip()),
        "json_ok": sum(1 for r in rows if r["json_ok"]),
        "prompt_parity_ok": all(r["hf_prompt_tokens"] == r["vllm_prompt_tokens"] for r in rows),
        "prompt_tokens_hf_vs_vllm": [
            (r["hf_prompt_tokens"], r["vllm_prompt_tokens"]) for r in rows
        ],
        "rendered_prompt": prompt,
    }
    (args.out / "m1_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "rendered_prompt"}, ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
