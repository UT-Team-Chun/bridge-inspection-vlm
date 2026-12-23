"""SFT entry point: ``swift sft`` (QLoRA NF4 or bf16 LoRA) under the job contract.

Used by onprem-k8s Jobs and Miyabi PBS scripts alike::

    python -m cgm_ml.train.sft [--recipe qlora48|lora-bf16] [--dataset X | --synthetic N] \
        [contract flags] [extra swift sft flags]

One work unit is one optimizer step: the contract's ``--work-units`` becomes ``--max_steps`` and
its ``--checkpoint-dir`` is the trainer's ``output_dir``. The contract flags come from
``$CGM_CONTRACT_ARGS``, the argv or both (onprem-k8s Jobs pass both); a flag in the argv overrides the
environment's (a cap sweep rewrites the argv), and the merged flags are exported for the
in-trainer callback. In profile mode the trainer never saves (``--save_strategy no``) and nothing
is resumed. The resume point is resolved here, because ms-swift
loads a LoRA adapter from ``--resume_from_checkpoint`` before any callback exists. The process
then replaces itself with the trainer (``python -m swift.cli.sft``, see cgm_ml.train.launch: the
``swift`` CLI would keep the trainer as a child that never sees the job's SIGTERM), so SIGTERM
reaches the trainer's callback directly.
"""

import argparse
import importlib.util
import os
import shlex
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import cgm_ml
from cgm_ml.contract.config import (
    ContractConfig,
    build_arg_parser,
    parse_contract_args,
)
from cgm_ml.contract.job_contract import ContractExit, JobContract
from cgm_ml.datasets.rows import write_resolved_rows
from cgm_ml.datasets.synthetic import write_synthetic_dataset
from cgm_ml.train.launch import start

CONTRACT_ENV = "CGM_CONTRACT_ARGS"
PLUGIN_PATH = Path(cgm_ml.__file__).parent / "swift_plugin.py"

# Shared with cgm_ml.train.dpo: the tuner, the template (thinking off, as at inference) and the data.
SHARED_ARGS: tuple[str, ...] = (
    "--tuner_type", "lora", "--target_modules", "all-linear",
    "--freeze_vit", "true", "--freeze_aligner", "true",
    "--torch_dtype", "bfloat16", "--attn_impl", "sdpa", "--gradient_checkpointing", "true",
    "--add_non_thinking_prefix", "true", "--loss_scale", "ignore_empty_think",
    "--split_dataset_ratio", "0", "--max_length", "2048", "--logging_steps", "1",
    "--seed", "42", "--data_seed", "42", "--dataloader_num_workers", "2",
    "--add_version", "false",
)  # fmt: skip
SFT_OPTIM_ARGS: tuple[str, ...] = (
    "--learning_rate", "1e-4", "--lr_scheduler_type", "cosine", "--warmup_ratio", "0.03",
)  # fmt: skip
COMMON_ARGS: tuple[str, ...] = SHARED_ARGS + SFT_OPTIM_ARGS

# NF4 base weights for one 48 GB GPU (onprem-k8s gpu48-node / gpu-node).
NF4_ARGS: tuple[str, ...] = (
    "--quant_method", "bnb", "--quant_bits", "4", "--bnb_4bit_quant_type", "nf4",
    "--bnb_4bit_compute_dtype", "bfloat16", "--bnb_4bit_use_double_quant", "true",
)  # fmt: skip

RECIPES: dict[str, tuple[str, ...]] = {
    # One 48 GB GPU (onprem-k8s gpu48-node / gpu-node): NF4 base, small rank, micro-batch 1.
    "qlora48": (
        *NF4_ARGS,
        "--lora_rank", "16", "--lora_alpha", "32",
        "--per_device_train_batch_size", "1", "--gradient_accumulation_steps", "8",
    ),
    # One GH200 per rank (Miyabi-G): bf16 base, plan R-3 settings.
    "lora-bf16": (
        "--lora_rank", "64", "--lora_alpha", "128", "--lora_dropout", "0.05",
        "--per_device_train_batch_size", "4", "--gradient_accumulation_steps", "4",
        "--use_liger_kernel", "true",
    ),
}  # fmt: skip


def _without(tokens: Sequence[str], removed: Sequence[str]) -> list[str]:
    """``tokens`` minus ``removed``, a subsequence of it (the flags the contract parser left)."""
    kept: list[str] = []
    i = 0
    for token in tokens:
        if i < len(removed) and token == removed[i]:
            i += 1
        else:
            kept.append(token)
    return kept


def parse_args(
    argv: Sequence[str], environ: dict[str, str]
) -> tuple[argparse.Namespace, ContractConfig, list[str], list[str]]:
    """Split the argv into our options, the contract config, its tokens and extra swift flags."""
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--recipe", choices=sorted(RECIPES), default="qlora48")
    own.add_argument(
        "--model", default=environ.get("CGM_MODEL_DIR") or environ.get("CGM_BASE_BF16")
    )
    own.add_argument("--dataset", default=None)
    own.add_argument("--synthetic", type=int, default=0)
    own.add_argument("--save-steps", type=int, default=None)
    own.add_argument("--fraction", type=float, default=1.0, help="seeded subset of the rows")
    own.add_argument("--fraction-seed", type=int, default=0)
    # ms-swift cannot infer these from a local snapshot directory (several model types share the
    # Qwen3_5ForConditionalGeneration architecture); Qwen3.8 is model_type qwen3_5 + template qwen3_8.
    own.add_argument("--model-type", default="qwen3_5")
    own.add_argument("--template", default="qwen3_8")
    ours, rest = own.parse_known_args(list(argv))
    # What the contract parser does not know is passed through to swift. The environment's flags
    # come first, so a flag repeated in the argv wins (argparse keeps the last value).
    env_tokens = shlex.split(environ.get(CONTRACT_ENV, ""))
    _, extra = build_arg_parser(default_kind="training_step").parse_known_args(
        [*env_tokens, *rest]
    )
    tokens = [*env_tokens, *_without(rest, extra)]
    cfg = parse_contract_args(tokens, env=environ, default_kind="training_step")
    if not ours.model:
        msg = "no model: pass --model or set CGM_MODEL_DIR / CGM_BASE_BF16"
        raise SystemExit(msg)
    return ours, cfg, tokens, extra


def resolve_resume(cfg: ContractConfig) -> Path | None:
    """Verified checkpoint to resume from (None for a fresh start); ContractExit if refused."""
    contract = JobContract(cfg.replace(require_cuda=False), install_signals=False)
    try:
        start = contract.begin()
    finally:
        contract.close()
    return start.path


def report_to(environ: Mapping[str, str], *, wandb_installed: bool | None = None) -> list[str]:
    """tensorboard always; W&B too unless ``WANDB_MODE=disabled`` or wandb is not installed."""
    if wandb_installed is None:
        wandb_installed = importlib.util.find_spec("wandb") is not None
    if wandb_installed and environ.get("WANDB_MODE", "").lower() != "disabled":
        return ["tensorboard", "wandb"]
    return ["tensorboard"]


def run_name(cfg: ContractConfig) -> str:
    return f"{cfg.job_id}-{cfg.attempt}" if cfg.attempt else cfg.job_id


def wandb_env(ours: argparse.Namespace, cfg: ContractConfig) -> dict[str, str]:
    """W&B run grouping: the chained jobs of one experiment share the group (its job id)."""
    return {
        "WANDB_RUN_GROUP": cfg.job_id,
        "WANDB_JOB_TYPE": "sft",
        "WANDB_TAGS": f"sft,{ours.recipe},fraction={ours.fraction:g}",
    }


def build_command(
    ours: argparse.Namespace,
    cfg: ContractConfig,
    dataset: Path,
    resume: Path | None,
    extra: Sequence[str],
    environ: Mapping[str, str] | None = None,
) -> list[str]:
    """The full ``swift sft`` argv."""
    steps = max(1, round(cfg.work_units))
    save_steps = ours.save_steps or max(1, steps // 4)
    command = [
        "swift", "sft",
        "--model", str(ours.model),
        "--model_type", ours.model_type,
        "--template", ours.template,
        "--dataset", str(dataset),
        *COMMON_ARGS,
        *RECIPES[ours.recipe],
        "--max_steps", str(steps),
        *(("--save_strategy", "no") if cfg.profile_mode else ("--save_steps", str(save_steps))),
        "--output_dir", str(cfg.checkpoint_dir),
        "--external_plugins", str(PLUGIN_PATH),
        "--callbacks", "cgm_contract",
        "--report_to", *report_to(os.environ if environ is None else environ),
        "--run_name", run_name(cfg),
    ]  # fmt: skip
    if resume is not None:
        command += ["--resume_from_checkpoint", str(resume)]
    return command + list(extra)


def main(argv: Sequence[str] | None = None, environ: dict[str, str] | None = None) -> int:
    env = dict(os.environ if environ is None else environ)
    ours, cfg, tokens, extra = parse_args(sys.argv[1:] if argv is None else argv, env)
    out = Path(env.get("CGM_OUT_DIR", cfg.checkpoint_dir))
    if ours.synthetic:
        source = write_synthetic_dataset(out / "synthetic", ours.synthetic)
    else:
        source = Path(ours.dataset or Path(env.get("CGM_IN_DIR", ".")) / "train.jsonl")
    dataset = write_resolved_rows(
        source,
        out / f"resolved-{source.name}",
        fraction=ours.fraction,
        seed=ours.fraction_seed,
    )
    try:
        resume = resolve_resume(cfg)
    except ContractExit as exc:
        return exc.code
    command = build_command(ours, cfg, dataset, resume, extra, env)
    print("exec:", shlex.join(command), flush=True)
    if environ is not None:  # tests: do not exec
        return 0
    os.environ[CONTRACT_ENV] = shlex.join(tokens)
    for key, value in wandb_env(ours, cfg).items():
        os.environ.setdefault(key, value)
    return start(command, nproc=1)  # exec: the trainer replaces this process


if __name__ == "__main__":
    raise SystemExit(main())
