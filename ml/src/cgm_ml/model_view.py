"""A model directory that reads a downloaded snapshot with a different image token budget.

    python -m cgm_ml.model_view --source SNAPSHOT --out DIR --max-soft-tokens 1120
    python -m cgm_ml.model_view --retarget DIR --max-soft-tokens 1120   # fix an existing view

Every file of the snapshot is symlinked into ``DIR`` except two, which are copied with the image
budget set:

- ``processor_config.json``: ``image_processor.max_soft_tokens`` (and ``image_seq_length`` at both
  levels). The HF processor reads it: ms-swift's template in training, prompt parity, batch_hf.
- ``config.json``: ``vision_config.default_output_length``. vLLM ignores the processor config and
  takes its image budget from here unless a request passes ``max_soft_tokens``; transformers does
  not use the field. Without it, Gemma 4 trained on 1120-token photographs but vLLM (zero-shot val
  3557215 and GRPO rollouts) saw 266-token ones (prompt parity, 2026-10-15).

Training and inference then see each photograph at the same resolution. Gemma 4 ships 280 soft
tokens per image; 1120, its largest supported budget, is closest to the at most 1,024 image tokens
Qwen3.8 gets (``IMAGE_MAX_TOKEN_NUM``). ``VIEW.json`` records the source and what changed.
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

PROCESSOR_CONFIG = "processor_config.json"
MODEL_CONFIG = "config.json"
VIEW_RECORD = "VIEW.json"
SUPPORTED_SOFT_TOKENS = (70, 140, 280, 560, 1120)  # Gemma4ImageProcessor's budgets


def _check(max_soft_tokens: int) -> None:
    if max_soft_tokens not in SUPPORTED_SOFT_TOKENS:
        msg = f"max_soft_tokens must be one of {SUPPORTED_SOFT_TOKENS}, got {max_soft_tokens}"
        raise ValueError(msg)


def patched_processor_config(config: dict[str, Any], max_soft_tokens: int) -> dict[str, Any]:
    """The processor config with the image budget set (the video budget is left alone)."""
    _check(max_soft_tokens)
    image = dict(config.get("image_processor") or {})
    if "max_soft_tokens" not in image:
        msg = "the processor config has no image_processor.max_soft_tokens to change"
        raise ValueError(msg)
    image["max_soft_tokens"] = max_soft_tokens
    if "image_seq_length" in image:
        image["image_seq_length"] = max_soft_tokens
    patched = dict(config)
    patched["image_processor"] = image
    if "image_seq_length" in patched:
        patched["image_seq_length"] = max_soft_tokens
    return patched


def patched_model_config(config: dict[str, Any], max_soft_tokens: int) -> dict[str, Any]:
    """The model config with vLLM's default image budget (``vision_config``) set."""
    _check(max_soft_tokens)
    vision = dict(config.get("vision_config") or {})
    if "default_output_length" not in vision:
        msg = "the model config has no vision_config.default_output_length to change"
        raise ValueError(msg)
    vision["default_output_length"] = max_soft_tokens
    patched = dict(config)
    patched["vision_config"] = vision
    return patched


def _write_json(path: Path, value: dict[str, Any]) -> None:
    """Write a file; a symlink there (into the shared snapshot) is replaced, never written through."""
    if path.is_symlink():
        path.unlink()
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _record(source: Path, original: dict[str, Any], max_soft_tokens: int) -> dict[str, Any]:
    return {
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "max_soft_tokens": [
            original["image_processor"]["max_soft_tokens"]
            if "image_processor" in original
            else original["vision_config"]["default_output_length"],
            max_soft_tokens,
        ],
    }


def make_view(source: Path, out: Path, max_soft_tokens: int) -> dict[str, Any]:
    """Build the view (``out`` must not exist yet); return the VIEW.json record."""
    if out.exists():
        msg = f"{out} exists"
        raise FileExistsError(msg)
    configs = {}
    for name, patch in (
        (PROCESSOR_CONFIG, patched_processor_config),
        (MODEL_CONFIG, patched_model_config),
    ):
        original = json.loads((source / name).read_text(encoding="utf-8"))
        configs[name] = (original, patch(original, max_soft_tokens))
    out.mkdir(parents=True)
    linked = []
    for item in sorted(source.iterdir()):
        if item.name in configs:
            continue
        (out / item.name).symlink_to(item.resolve())
        linked.append(item.name)
    for name, (_, patched) in configs.items():
        _write_json(out / name, patched)
    record = {
        "source": str(source.resolve()),
        "linked": linked,
        "processor_config": _record(
            source / PROCESSOR_CONFIG, configs[PROCESSOR_CONFIG][0], max_soft_tokens
        ),
        "config": _record(source / MODEL_CONFIG, configs[MODEL_CONFIG][0], max_soft_tokens),
    }
    (out / VIEW_RECORD).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def retarget(view: Path, max_soft_tokens: int) -> dict[str, Any]:
    """Set the image budget in an existing view (or a resharded copy of one); return its record.

    Both configs are rewritten as files; a symlink into the snapshot is replaced, not followed.
    """
    record_path = view / VIEW_RECORD
    record: dict[str, Any] = (
        json.loads(record_path.read_text(encoding="utf-8")) if record_path.exists() else {}
    )
    for name, patch, key in (
        (PROCESSOR_CONFIG, patched_processor_config, "processor_config"),
        (MODEL_CONFIG, patched_model_config, "config"),
    ):
        path = view / name
        original = json.loads(path.read_text(encoding="utf-8"))
        before = _record(path, original, max_soft_tokens)
        _write_json(path, patch(original, max_soft_tokens))
        record.setdefault(key, before)
        record[key]["max_soft_tokens"][1] = max_soft_tokens
        if name in record.get("linked", []):
            record["linked"].remove(name)
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--retarget", type=Path, help="an existing view to set the budget in")
    parser.add_argument("--max-soft-tokens", type=int, default=1120)
    args = parser.parse_args(argv)
    if args.retarget is not None:
        record = retarget(args.retarget, args.max_soft_tokens)
    elif args.source is not None and args.out is not None:
        record = make_view(args.source, args.out, args.max_soft_tokens)
    else:
        parser.error("give --source and --out, or --retarget")
    print(json.dumps({k: record[k] for k in ("processor_config", "config") if k in record}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
