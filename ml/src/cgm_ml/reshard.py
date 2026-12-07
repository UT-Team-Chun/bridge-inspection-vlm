"""Rewrite a safetensors checkpoint as shards of at most a few GB, one tensor at a time.

    python -m cgm_ml.reshard --source DIR --out DIR [--max-shard-gb 5]

Gemma 4 31B is published as two shards, the first 49.8 GB. vLLM reads a shard at a time into host
memory while loading, so in a colocated GRPO job, next to the trainer's 62.5 GiB host copy, it
crossed Miyabi-G's 100 GiB per-job limit (smoke 3557217, 2026-10-15). Qwen3.8's shards are about
4.6 GB. The tensors are copied unchanged, in the source order, into
``model-XXXXX-of-YYYYY.safetensors`` with a new ``model.safetensors.index.json``; every other file
of the source (a ``cgm_ml.model_view`` directory works) is copied as it is. Memory: one output shard
plus one tensor. ``RESHARD.json`` records the source and the new shards.
"""

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from safetensors import safe_open
from safetensors.torch import save_file

INDEX = "model.safetensors.index.json"
GIB = 2**30


def shard_name(index: int, total: int) -> str:
    return f"model-{index:05d}-of-{total:05d}.safetensors"


def plan_shards(sizes: list[tuple[str, int]], max_bytes: int) -> list[list[str]]:
    """Group tensor names, in order, into shards of at most ``max_bytes`` (a bigger tensor alone)."""
    shards: list[list[str]] = [[]]
    used = 0
    for name, size in sizes:
        if shards[-1] and used + size > max_bytes:
            shards.append([])
            used = 0
        shards[-1].append(name)
        used += size
    return [s for s in shards if s]


def reshard(source: Path, out: Path, max_shard_gb: float) -> dict[str, Any]:
    """Write the resharded checkpoint into ``out`` (which must not exist); return RESHARD.json."""
    if out.exists():
        msg = f"{out} exists"
        raise FileExistsError(msg)
    index = json.loads((source / INDEX).read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index["weight_map"]
    order: list[tuple[str, int]] = []  # (tensor, bytes) in source shard order, then file order
    location: dict[str, str] = {}
    for shard in sorted(set(weight_map.values())):
        with safe_open(str(source / shard), framework="pt") as f:
            for name in f.keys():  # noqa: SIM118  (safe_open has no __iter__)
                t = f.get_slice(name)
                shape, dtype = t.get_shape(), t.get_dtype()
                numel = 1
                for d in shape:
                    numel *= d
                itemsize = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4,
                            "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}[dtype]  # fmt: skip
                order.append((name, numel * itemsize))
                location[name] = shard
    groups = plan_shards(order, int(max_shard_gb * GIB))
    out.mkdir(parents=True)
    new_map: dict[str, str] = {}
    shards = []
    for i, names in enumerate(groups, 1):
        tensors = {}
        for name in names:
            with safe_open(str(source / location[name]), framework="pt") as f:
                tensors[name] = f.get_tensor(name)
        name_i = shard_name(i, len(groups))
        save_file(tensors, str(out / name_i), metadata={"format": "pt"})
        size = (out / name_i).stat().st_size
        shards.append({"file": name_i, "tensors": len(names), "bytes": size})
        new_map.update(dict.fromkeys(names, name_i))
        del tensors
    new_index = {"metadata": dict(index.get("metadata") or {}), "weight_map": new_map}
    (out / INDEX).write_text(json.dumps(new_index, indent=2) + "\n", encoding="utf-8")
    copied = []
    for item in sorted(source.iterdir()):
        if item.name == INDEX or item.suffix == ".safetensors" or item.name.startswith("."):
            continue
        target = out / item.name
        if item.is_dir():
            shutil.copytree(item, target, symlinks=False)
        else:
            shutil.copyfile(item, target)  # follows a view's symlinks: a real copy
        copied.append(item.name)
    record = {
        "source": str(source.resolve()),
        "max_shard_gb": max_shard_gb,
        "shards": shards,
        "tensors": len(new_map),
        "copied": copied,
    }
    (out / "RESHARD.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-shard-gb", type=float, default=5.0)
    args = parser.parse_args(argv)
    record = reshard(args.source, args.out, args.max_shard_gb)
    print(json.dumps({"shards": len(record["shards"]), "tensors": record["tensors"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
