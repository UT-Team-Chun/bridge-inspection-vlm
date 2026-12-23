"""The contract core must import on any node and in any image: standard library only."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"
CORE = [
    "cgm_ml.contract.job_contract",
    "cgm_ml.contract.config",
    "cgm_ml.contract.checkpoint",
    "cgm_ml.contract.status",
    "cgm_ml.contract.stop",
    "cgm_ml.contract.fsio",
    "cgm_ml.contract.gpu",
    "cgm_ml.contract.loop",
    "cgm_ml.contract.supervisor",
    "cgm_ml.contract.resolve",
]
HEAVY = ["torch", "transformers", "pydantic", "gateways", "numpy", "swift", "accelerate", "vllm"]


def test_the_core_imports_none_of_the_heavy_stack() -> None:
    code = (
        "import importlib, json, sys\n"
        f"for name in {CORE!r}:\n"
        "    importlib.import_module(name)\n"
        f"heavy = sorted({{m.split('.')[0] for m in sys.modules}} & set({HEAVY!r}))\n"
        "print(json.dumps(heavy))\n"
    )
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60
    )
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout.strip().splitlines()[-1]) == []
