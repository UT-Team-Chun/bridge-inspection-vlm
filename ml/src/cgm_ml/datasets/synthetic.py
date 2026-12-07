"""Synthetic inspection-record rows for smoke tests (no inspection data involved).

Writes ``train.jsonl`` in ms-swift's format (image paths relative to the rows file) (messages with the assistant target, ``images``,
plus the ``gold`` and ``setting`` columns read by the reward plugin) and the generated images.

    python -m cgm_ml.datasets.synthetic --out /path/to/dir --n 64
"""

import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

from alg.core.inspection_record.schema import ParsedOutput, Setting, render_output
from alg.core.inspection_record.scoring import GoldRecord, gold_to_json
from alg.core.inspection_record.taxonomy import Material, spec_for
from cgm_ml.prompts import PromptInput, build_messages, context_text

_CASES: tuple[tuple[str, Material, str, str], ...] = (
    ("主桁", Material.STEEL, "腐食", "主桁に腐食が見られる。"),
    ("主桁", Material.STEEL, "防食機能の劣化", "主桁の塗装の劣化が見られる。"),
    ("床版", Material.CONCRETE, "床版ひびわれ", "床版下面にひびわれが見られる。"),
    ("橋台", Material.CONCRETE, "剥離・鉄筋露出", "橋台に剥離が見られる。"),
    ("橋脚", Material.CONCRETE, "漏水・遊離石灰", "橋脚に遊離石灰が見られる。"),
    ("支承本体", Material.STEEL, "腐食", "支承に腐食が見られる。"),
)


def _draw_image(path: Path, rng: random.Random) -> None:
    img = Image.new("RGB", (1024, 768), (rng.randint(90, 160),) * 3)
    draw = ImageDraw.Draw(img)
    for _ in range(rng.randint(5, 25)):
        x0, y0 = rng.randint(0, 1023), rng.randint(0, 767)
        x1, y1 = x0 + rng.randint(-250, 250), y0 + rng.randint(-250, 250)
        color = (rng.randint(60, 200), rng.randint(40, 120), rng.randint(20, 80))
        draw.line([(x0, y0), (x1, y1)], fill=color, width=rng.randint(1, 6))
    img.save(path, quality=92)


def write_synthetic_dataset(out: Path, n: int, seed: int = 0) -> Path:
    """Write ``n`` synthetic PM-setting rows and their images under ``out``; return the JSONL."""
    rng = random.Random(seed)
    image_dir = out / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out / "train.jsonl"
    with jsonl.open("w", encoding="utf-8") as f:
        for index in range(n):
            member, material, damage_type, finding = _CASES[index % len(_CASES)]
            spec = spec_for(damage_type)
            degrees = spec.degrees[1:] if spec is not None else ("c",)
            degree = rng.choice(degrees)
            image = image_dir / f"synthetic_{index:04d}.jpg"
            _draw_image(image, rng)
            given = PromptInput(member=member, material=material.value)
            messages = build_messages(Setting.PM, given)
            target = ParsedOutput(
                finding=finding, damage_type=damage_type, degree=degree, secondary=()
            )
            messages.append({"role": "assistant", "content": render_output(target, Setting.PM)})
            gold = GoldRecord(
                damage_type=damage_type,
                degree=degree,
                material=material,
                input_text=context_text(Setting.PM, given),
            )
            row = {
                "messages": messages,
                "images": [f"images/{image.name}"],  # relative to the rows file
                "gold": gold_to_json(gold),
                "setting": Setting.PM.value,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(write_synthetic_dataset(args.out, args.n, args.seed))


if __name__ == "__main__":
    main()
