"""Image-token parity between training (ms-swift's Qwen template) and our vLLM inference path.

    python -m cgm_ml.infer.image_parity [--model DIR] [--sizes 1280x960,960x1280,640x480,4000x3000]

CPU only (processors, no weights), so it can run on a login node. For synthetic images of several
sizes it counts the image tokens of

* training: ms-swift's template encoding a row (``swift sft`` resizes with qwen-vl-utils under
  ``IMAGE_MAX_TOKEN_NUM``);
* inference: ``batch.py``'s path, ``qwen_vl_utils.fetch_image`` within ``batch_core.image_bounds``
  and then the HF processor with ``do_resize=False`` (what vLLM receives).

Exit 1 if any size differs.
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path

from PIL import Image
from qwen_vl_utils import fetch_image
from swift.model import get_processor
from swift.template import get_template
from transformers import AutoProcessor

from cgm_ml.infer.batch_core import image_bounds

IMAGE_PAD = "<|image_pad|>"
IMAGE_SPAN = "<|vision_start|><|image_pad|><|vision_end|>"


def swift_tokens(template: object, image: Path, pad_id: int) -> int:
    row = {
        "messages": [
            {"role": "user", "content": "<image>この写真の点検記録"},
            {"role": "assistant", "content": "{}"},
        ],
        "images": [str(image)],
    }
    encoded = template.encode(row)  # type: ignore[attr-defined]
    return sum(token == pad_id for token in encoded["input_ids"])


def inference_tokens(processor: object, image: Path, pad_id: int) -> int:
    patch = int(processor.image_processor.patch_size)  # type: ignore[attr-defined]
    resized = fetch_image({"image": str(image), **image_bounds(patch)}, image_patch_size=patch)
    batch = processor(text=[IMAGE_SPAN], images=[resized], do_resize=False)  # type: ignore[operator]
    return sum(token == pad_id for token in batch["input_ids"][0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("CGM_BASE_BF16"))
    parser.add_argument("--model-type", default="qwen3_5")
    parser.add_argument("--template", default="qwen3_8")
    parser.add_argument("--sizes", default="1280x960,960x1280,640x480,4000x3000,300x200")
    args = parser.parse_args()
    hf = AutoProcessor.from_pretrained(args.model)
    template = get_template(
        get_processor(args.model, model_type=args.model_type),
        template_type=args.template,
        enable_thinking=False,
    )
    template.set_mode("train")
    pad_id = hf.tokenizer.convert_tokens_to_ids(IMAGE_PAD)
    print(f"IMAGE_MAX_TOKEN_NUM={os.environ.get('IMAGE_MAX_TOKEN_NUM')} pad_id={pad_id}")
    mismatches = 0
    with tempfile.TemporaryDirectory() as tmp:
        for size in args.sizes.split(","):
            width, height = (int(v) for v in size.split("x"))
            path = Path(tmp) / f"{size}.jpg"
            Image.new("RGB", (width, height), (90, 110, 130)).save(path)
            train, infer = swift_tokens(template, path, pad_id), inference_tokens(hf, path, pad_id)
            mismatches += train != infer
            print(f"{size:>10}: training {train:5d} tokens, inference {infer:5d} tokens")
    print("parity OK" if not mismatches else f"{mismatches} size(s) differ")
    sys.exit(1 if mismatches else 0)


if __name__ == "__main__":
    main()
