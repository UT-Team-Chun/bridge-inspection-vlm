"""Merge a LoRA adapter into its base model one safetensors shard at a time.

    python -m cgm_ml.merge_lora --base BASE_DIR --adapter ADAPTER_DIR --out OUT_DIR \
        [--delete-base] [--device cuda|cpu]

For onprem-k8s' Azure nodes, whose disks hold one 27B model but not two (render_jobs.py builds the
merged weights for GRPO and evaluation on the node). Peft merges an adapted Linear as
W <- W + (B @ A) * alpha / r: the product in the adapter's dtype (fp32 here; bf16 or fp16 adapters
are lifted to fp32 first, as peft does on the CPU) and the sum stored in the base dtype by the
in-place add. This does the same tensor by tensor, so the result equals ``swift export
--merge_lora``'s up to the matmul's summation order on another device.

Each shard is written under its own name (the index stays valid); with --delete-base a base shard
is removed once its merged copy is written, so the disk holds at most one shard more than one
model. The other files of the base (config, tokenizer, processor, chat template) are copied
unchanged. The output is built in OUT.partial and renamed when complete, with SHA256SUMS and
MERGED.json (the base, the adapter, their digests, the scaling, the merged module count).
"""

import argparse
import hashlib
import json
import shutil
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

PREFIX = "base_model.model."
WEIGHTS = ("adapter_model.safetensors",)
INDEX = "model.safetensors.index.json"
NOT_COPIED = frozenset({"SHA256SUMS", "CGM_VERIFIED.json", "MERGED.json"})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def lora_scaling(config: Mapping[str, Any]) -> float:
    """alpha / r (alpha / sqrt(r) with rsLoRA); refuses what a plain merge cannot reproduce."""
    if config.get("use_dora"):
        raise ValueError("DoRA adapters are not merged here")
    if config.get("fan_in_fan_out"):
        raise ValueError("fan_in_fan_out adapters are not merged here")
    if config.get("modules_to_save"):
        raise ValueError(f"modules_to_save {config['modules_to_save']} are not merged here")
    if config.get("bias", "none") != "none":
        raise ValueError(f"bias={config['bias']!r} is not merged here")
    r, alpha = int(config["r"]), float(config["lora_alpha"])
    return alpha / (r**0.5) if config.get("use_rslora") else alpha / r


def adapter_modules(adapter: Path) -> tuple[dict[str, tuple[Any, Any]], float]:
    """Module path (as in the base's tensor names) -> (lora_A, lora_B), and the scaling."""
    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    scaling = lora_scaling(config)
    tensors = load_file(str(adapter / WEIGHTS[0]))
    pairs: dict[str, dict[str, Any]] = {}
    for key, value in tensors.items():
        if not key.startswith(PREFIX) or not key.endswith(".weight"):
            raise ValueError(f"unexpected adapter tensor {key!r}")
        stem = key[len(PREFIX) : -len(".weight")]
        path, sep, part = stem.rpartition(".lora_")
        if not sep or part.split(".")[0] not in ("A", "B"):
            raise ValueError(f"not a LoRA A/B tensor: {key!r}")
        pairs.setdefault(path, {})[part.split(".")[0]] = value
    incomplete = [p for p, ab in pairs.items() if set(ab) != {"A", "B"}]
    if incomplete:
        raise ValueError(f"LoRA modules without both A and B: {incomplete[:5]}")
    return {p: (ab["A"], ab["B"]) for p, ab in pairs.items()}, scaling


def merged_weight(weight: Any, lora_a: Any, lora_b: Any, scaling: float, device: str) -> Any:
    """W + (B @ A) * scaling as peft computes it, returned in W's dtype on the CPU."""
    a, b = lora_a.to(device), lora_b.to(device)
    if a.dtype in (torch.float16, torch.bfloat16):
        a, b = a.float(), b.float()
    delta = (b @ a) * scaling
    out = weight.to(device).clone()
    out += delta  # in-place: computed with the promoted dtype, stored in W's dtype
    return out.cpu()


def merge(
    base: Path, adapter: Path, out: Path, *, delete_base: bool = False, device: str = "cpu"
) -> dict[str, Any]:
    """Write the merged model to ``out``; return the MERGED.json record."""
    modules, scaling = adapter_modules(adapter)
    index = json.loads((base / INDEX).read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index["weight_map"]
    missing = [p for p in modules if f"{p}.weight" not in weight_map]
    if missing:
        raise ValueError(f"adapter modules not in the base: {missing[:5]}")
    adapter_sha = sha256_file(adapter / WEIGHTS[0])
    base_meta = {}
    if (base / "CGM_VERIFIED.json").is_file():
        base_meta = json.loads((base / "CGM_VERIFIED.json").read_text(encoding="utf-8"))
    stage = out.with_name(out.name + ".partial")
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    t0 = time.monotonic()
    done = 0
    for shard in sorted(set(weight_map.values())):
        with safe_open(str(base / shard), framework="pt") as f:
            metadata = f.metadata()
        tensors = load_file(str(base / shard))
        for name in list(tensors):
            path = name[: -len(".weight")] if name.endswith(".weight") else None
            if path in modules:
                lora_a, lora_b = modules[path]
                tensors[name] = merged_weight(tensors[name], lora_a, lora_b, scaling, device)
                done += 1
        save_file(tensors, str(stage / shard), metadata=metadata)
        del tensors
        if delete_base:
            (base / shard).unlink()
    if done != len(modules):
        raise ValueError(f"merged {done} of {len(modules)} adapter modules")
    for item in sorted(base.iterdir()):
        if (
            item.is_file()
            and not item.name.endswith(".safetensors")
            and item.name not in NOT_COPIED
        ):
            shutil.copy2(item, stage / item.name)
    record = {
        "base": str(base),
        "base_repo": base_meta.get("repo"),
        "base_revision": base_meta.get("revision"),
        "adapter": str(adapter),
        "adapter_sha256": adapter_sha,
        "modules": done,
        "scaling": scaling,
        "device": device,
        "seconds": round(time.monotonic() - t0, 1),
        "merged_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": "cgm_ml.merge_lora: W + (B @ A) * scaling per tensor, peft's arithmetic",
    }
    lines = [
        f"{sha256_file(p)}  {p.name}" for p in sorted(stage.iterdir()) if p.name != "SHA256SUMS"
    ]
    (stage / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (stage / "MERGED.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    if out.exists():
        shutil.rmtree(out)
    stage.rename(out)
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--delete-base", action="store_true", help="free each base shard once merged"
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    record = merge(
        args.base, args.adapter, args.out, delete_base=args.delete_base, device=args.device
    )
    print("MERGED", json.dumps(record), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
