"""Log an evaluation to W&B (job type ``eval``): the metrics of ``cgm_ml.eval.score`` as the run's
summary, and nothing else (no rows, no texts, no photos).

    python -m cgm_ml.eval.wandb_log --metrics metrics.json --name e1-val --group E1 \
        --config split=val model=Qwen3.8-27B setting=PM

An interval ``{estimate, low, high}`` becomes ``key``, ``key_low`` and ``key_high``; nested groups
become ``group/key``. Runs where wandb is installed (the Miyabi login node, the onprem-k8s image).
"""

import argparse
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from cgm_ml.wandb_guard import PROJECT, block_media, safe_env

try:
    import wandb
except ImportError:  # the Mac's light environment has no wandb
    wandb = None

INTERVAL_KEYS = frozenset({"estimate", "low", "high"})
Scalar = float | int | str


def flatten(metrics: Mapping[str, Any], prefix: str = "") -> dict[str, Scalar]:
    """Flat summary values; lists become JSON text, None is left out."""
    out: dict[str, Scalar] = {}
    for key, value in metrics.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping) and INTERVAL_KEYS <= set(value):
            out[name] = value["estimate"]
            out[f"{name}_low"] = value["low"]
            out[f"{name}_high"] = value["high"]
        elif isinstance(value, Mapping):
            out.update(flatten(value, prefix=f"{name}/"))
        elif isinstance(value, bool):
            out[name] = int(value)
        elif isinstance(value, int | float | str):
            out[name] = value
        elif isinstance(value, list):
            out[name] = json.dumps(value, ensure_ascii=False)
    return out


def parse_config(pairs: Sequence[str]) -> dict[str, str]:
    config = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise SystemExit(f"--config takes key=value, got {pair!r}")
        config[key] = value
    return config


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--config", nargs="*", default=[], help="key=value")
    parser.add_argument("--tags", nargs="*", default=[])
    args = parser.parse_args(argv)
    if wandb is None:
        raise SystemExit("wandb is not installed here: run this on Miyabi or in the onprem-k8s image")
    safe_env()
    block_media(wandb)
    summary = flatten(json.loads(args.metrics.read_text(encoding="utf-8")))
    run = wandb.init(
        project=os.environ.get("WANDB_PROJECT", PROJECT),
        name=args.name,
        group=args.group,
        job_type="eval",
        config={**parse_config(args.config), "metrics_file": args.metrics.name},
        tags=args.tags,
    )
    run.summary.update(summary)
    run.finish()
    print(f"logged {len(summary)} summary values to {run.url}")


if __name__ == "__main__":
    main()
