"""What a job ran with, written next to its outputs, so the run can be found again and repeated.

    python -m cgm_ml.provenance --out RUN/provenance.json --repo REPO --lock LOCKFILE \\
        --params MODEL,EXP,STEPS --input model=$MODEL --input data=$DATA

Every Miyabi job script writes ``provenance.json`` before it uses the GPU and stops if it cannot
(``infra/miyabi/pbs/*.pbs``). Standard library only, so it runs before anything heavy is imported.

- ``code``: the repository's commit and whether the working tree had changes (tracked files);
- ``environment``: Python and the platform, every installed distribution with its version, the
  sha256 of that sorted list (a fingerprint of the environment: two runs with the same one ran
  the same packages), the key packages' versions, and the sha256 of the lock file the environment
  was built from;
- ``hardware``: the host and the GPUs nvidia-smi lists (name, memory, driver);
- ``job``: the scheduler's ids (PBS, or the pod on onprem-k8s);
- ``parameters``: the named environment variables as the job saw them, and the variables that
  change what a job does wherever they are set (``ALWAYS``);
- ``inputs``: per named path, what identifies its content without reading model weights: a file's
  sha256; for a directory, the Hugging Face revision when it is a snapshot, and the sha256 of its
  small identifying files (configs, tokenizer, weight index, ``MERGED.json`` of a merged model,
  ``cgm_ckpt.json`` of a verified checkpoint, ``SHA256SUMS``) and of a LoRA adapter's weights.
"""

import argparse
import hashlib
import json
import os
import platform
import re
import socket
import subprocess
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

SCHEMA = 1
KEY_PACKAGES = (
    "torch",
    "vllm",
    "transformers",
    "ms-swift",
    "peft",
    "trl",
    "accelerate",
    "flash-linear-attention",
    "liger-kernel",
    "qwen-vl-utils",
    "cgm-ml",
)
# Variables that change what a job does wherever they are set.
ALWAYS = (
    "CGM_CONTRACT_ARGS",
    "CGM_FORCE_STOP_AT",
    "CGM_REWARD_PRESET",
    "CGM_FORMAT_ALARM",
    "CGM_DEADLINE_EPOCH",
    "IMAGE_MAX_TOKEN_NUM",
    "PYTORCH_CUDA_ALLOC_CONF",
    "VLLM_USE_FLASHINFER_SAMPLER",
    "HF_HUB_OFFLINE",
    "WANDB_MODE",
    "WANDB_RUN_GROUP",
)
JOB_VARIABLES = (
    "PBS_JOBID",
    "PBS_JOBNAME",
    "PBS_QUEUE",
    "PBS_O_WORKDIR",
    "POD_NAME",
    "CGM_JOB",
    "CGM_NODE",
    "RUNNER_SITE",
)
# Small files that identify a model, adapter or checkpoint directory.
IDENTIFYING_FILES = (
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "chat_template.jinja",
    "model.safetensors.index.json",
    "adapter_config.json",
    "adapter_model.safetensors",
    "MERGED.json",
    "cgm_ckpt.json",
    "SHA256SUMS",
)
CHUNK = 1 << 20


def sha256_file(path: Path) -> str:
    """The file's sha256, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def describe_input(path: Path) -> dict[str, Any]:
    """What identifies the content at ``path``, without reading model weights."""
    out: dict[str, Any] = {"path": str(path)}
    if not path.exists():
        out["exists"] = False
        return out
    if path.is_file():
        out.update(kind="file", bytes=path.stat().st_size, sha256=sha256_file(path))
        return out
    out["kind"] = "dir"
    if path.parent.name == "snapshots" and path.parent.parent.name.startswith("models--"):
        out["hf_repo"] = path.parent.parent.name.removeprefix("models--").replace("--", "/")
        out["hf_revision"] = path.name
    files = {
        name: sha256_file(path / name) for name in IDENTIFYING_FILES if (path / name).is_file()
    }
    if files:
        out["sha256"] = files
    merged = path / "MERGED.json"
    if merged.is_file():
        out["merged"] = json.loads(merged.read_text(encoding="utf-8"))
    return out


def normalize(name: str) -> str:
    """A distribution's name as PEP 503 compares them (``ms_swift`` and ``MS-Swift`` are one)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def environment(lock: Path | None = None) -> dict[str, Any]:
    """Python, the platform and every installed distribution, with a fingerprint of the set."""
    seen: dict[str, str] = {}
    for dist in metadata.distributions():
        name = normalize(dist.metadata["Name"] or "")
        if name:
            seen.setdefault(name, dist.version)
    listing = "\n".join(f"{name}=={seen[name]}" for name in sorted(seen))
    out: dict[str, Any] = {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "executable": sys.executable,
        "distributions_sha256": hashlib.sha256(listing.encode()).hexdigest(),
        "key_packages": {name: seen.get(name) for name in KEY_PACKAGES},
        "distributions": dict(sorted(seen.items())),
    }
    if lock is not None:
        out["lock"] = describe_input(lock)
    return out


def _run(argv: Sequence[str], cwd: Path | None = None) -> str | None:
    try:
        done = subprocess.run(  # noqa: S603 - fixed commands, no shell
            list(argv), cwd=cwd, capture_output=True, text=True, check=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.rstrip("\n")  # leading spaces matter (git status)


def code_state(repo: Path) -> dict[str, Any]:
    """The commit checked out in ``repo`` and whether tracked files differ from it."""
    commit = _run(["git", "rev-parse", "HEAD"], cwd=repo)
    commit = commit.strip() if commit else None
    status = _run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo)
    return {
        "repo": str(repo),
        "commit": commit,
        "dirty": None if status is None else bool(status),
        "changed": status.splitlines() if status else [],
    }


def hardware() -> dict[str, Any]:
    """The host and its GPUs (name, total memory, driver) as nvidia-smi lists them."""
    out: dict[str, Any] = {"host": socket.gethostname()}
    listed = _run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,driver_version",
            "--format=csv,noheader",
        ]
    )
    if listed is not None:
        out["gpus"] = [
            dict(
                zip(
                    ("index", "name", "memory", "driver"),
                    [p.strip() for p in line.split(",")],
                    strict=False,
                )
            )
            for line in listed.splitlines()
            if line.strip()
        ]
    return out


def parameters(names: Iterable[str], environ: Mapping[str, str]) -> dict[str, str | None]:
    """The named variables and those in ``ALWAYS``, as the job sees them (None when unset)."""
    wanted = dict.fromkeys([*names, *ALWAYS])
    return {name: environ.get(name) for name in wanted if name}


def capture(
    *,
    repo: Path,
    params: Iterable[str] = (),
    inputs: Mapping[str, Path] | None = None,
    lock: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The whole record (``SCHEMA``)."""
    env = os.environ if environ is None else environ
    return {
        "schema": SCHEMA,
        "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "job": {name: env[name] for name in JOB_VARIABLES if name in env},
        "code": code_state(repo),
        "environment": environment(lock),
        "hardware": hardware(),
        "parameters": parameters(params, env),
        "inputs": {name: describe_input(path) for name, path in (inputs or {}).items()},
    }


def _named_path(text: str) -> tuple[str, Path]:
    name, sep, path = text.partition("=")
    if not sep or not name or not path:
        msg = f"--input takes name=path, got {text!r}"
        raise argparse.ArgumentTypeError(msg)
    return name, Path(path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--lock", type=Path, help="the lock file the environment was built from")
    parser.add_argument("--params", default="", help="comma-separated environment variables")
    parser.add_argument("--input", type=_named_path, action="append", default=[], dest="inputs")
    args = parser.parse_args(argv)
    record = capture(
        repo=args.repo,
        params=[p.strip() for p in args.params.split(",") if p.strip()],
        inputs=dict(args.inputs),
        lock=args.lock,
    )
    missing = [name for name, item in record["inputs"].items() if item.get("exists") is False]
    if record["code"]["commit"] is None or missing:
        why = "no git commit" if record["code"]["commit"] is None else f"missing inputs {missing}"
        print(f"provenance: {why}", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    tmp.replace(args.out)
    print(
        f"provenance: {args.out} (commit {record['code']['commit'][:12]}"
        f"{' dirty' if record['code']['dirty'] else ''}, environment "
        f"{record['environment']['distributions_sha256'][:12]})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
