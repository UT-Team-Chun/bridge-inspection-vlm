"""How often two runs give the same answer to the same photograph (added after G4, described only).

    cd ml && PYTHONPATH=src:../alg uv run python -m cgm_ml.eval.same_answers \\
        --config configs/same_answers.yaml --out ../docs/research/measurements/oes2027_fp8/same_answers.json

For each pair of runs in the config (e.g. a model served in BF16 and in FP8, or on two GPUs), the
share of photographs whose answer is the same text, and whose parsed (damage type, grade) is the
same (an answer that does not parse counts as its own label). The metric differences between such
runs come from ``cgm_ml.eval.compare`` / ``progress``; this gives how many answers moved at all.
"""

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from alg.core.inspection_record.schema import Setting, parse_completion
from cgm_ml.eval.score import read_outputs


def label(text: str, setting: Setting) -> tuple[str, str] | None:
    """The answer's (damage type, grade), or None when it does not parse."""
    out = parse_completion(text, setting, strict=False).output
    return None if out is None else (out.damage_type, out.degree)


def same_answers(
    items: Sequence[Mapping[str, Any]], a: Mapping[str, str], b: Mapping[str, str]
) -> dict[str, Any]:
    """Shares of the items with the same text and the same (type, grade) in ``a`` and ``b``."""
    text = same = 0
    for item in items:
        key, setting = str(item["id"]), Setting(item["setting"])
        x, y = a.get(key, ""), b.get(key, "")
        text += x == y
        same += label(x, setting) == label(y, setting)
    n = len(items)
    return {"photos": n, "identical_text": text / n, "identical_label": same / n}


def run(config: Mapping[str, Any], root: Path) -> dict[str, Any]:
    items = [json.loads(x) for x in (root / config["items"]).read_text("utf-8").splitlines() if x]
    out: dict[str, Any] = {}
    for pair in config["pairs"]:
        a, b = read_outputs(root / pair["a"]), read_outputs(root / pair["b"])
        out[pair["id"]] = {"label": pair.get("label", ""), **same_answers(items, a, b)}
    return {"pairs": out}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = (args.config.parent / config.get("root", ".")).resolve()
    result = run(config, root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for key, entry in result["pairs"].items():
        print(f"{key}: same text {entry['identical_text']:.3f}, "
              f"same type and grade {entry['identical_label']:.3f} ({entry['photos']:,} photos)")  # fmt: skip


if __name__ == "__main__":
    main()
