"""DPO entry point: ``swift rlhf --rlhf_type dpo`` (LoRA) under the job contract (plan R-3, E11).

Used by Miyabi PBS scripts (infra/miyabi/pbs/dpo.pbs) and onprem-k8s Jobs alike::

    python -m cgm_ml.train.dpo [--recipe lora-bf16|qlora48] --model MERGED_SFT --dataset dpo.jsonl \
        [--fraction F] [contract flags] [extra swift rlhf flags]

The rows come from cgm_ml.train.preference: ``messages`` ending with the chosen answer, and
``rejected_response``. The policy is a new LoRA on the merged SFT weights (rank 16, as for GRPO),
and the reference is the same weights with the adapter off, so the model is loaded once. Plan R-3:
beta 0.1 with rpo_alpha 1, which adds the chosen answer's NLL and so keeps the SFT model's output
format. The template flags are the SFT run's (thinking off), so chosen and rejected answers are
encoded the way the SFT targets were.

Everything else is cgm_ml.train.sft's: the argv and contract handling, the resume point, absolute
image paths, W&B naming, and the launch that lets the job's SIGTERM reach the trainer. One work
unit is one optimizer step (``--max_steps``).
"""

import argparse
import os
import shlex
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from cgm_ml.contract.config import ContractConfig
from cgm_ml.contract.job_contract import ContractExit
from cgm_ml.datasets.rows import write_resolved_rows
from cgm_ml.train.launch import start
from cgm_ml.train.sft import (
    CONTRACT_ENV,
    NF4_ARGS,
    PLUGIN_PATH,
    SHARED_ARGS,
    parse_args,
    report_to,
    resolve_resume,
    run_name,
)

DPO_ARGS: tuple[str, ...] = (
    "--rlhf_type", "dpo", "--loss_type", "sigmoid", "--beta", "0.1", "--rpo_alpha", "1.0",
    "--learning_rate", "5e-6", "--lr_scheduler_type", "cosine", "--warmup_ratio", "0.05",
)  # fmt: skip

RECIPES: dict[str, tuple[str, ...]] = {
    # One 48 GB GPU (onprem-k8s gpu48-node / gpu-node): NF4 base, one pair per micro-batch.
    "qlora48": (
        *NF4_ARGS,
        "--lora_rank", "16", "--lora_alpha", "32",
        "--per_device_train_batch_size", "1", "--gradient_accumulation_steps", "64",
    ),
    # One GH200 (Miyabi-G): bf16 base. dpo.pbs sets the batch flags from GLOBAL_BATCH.
    "lora-bf16": (
        "--lora_rank", "16", "--lora_alpha", "32", "--lora_dropout", "0.05",
        "--per_device_train_batch_size", "2", "--gradient_accumulation_steps", "32",
    ),
}  # fmt: skip


def wandb_env(ours: argparse.Namespace, cfg: ContractConfig) -> dict[str, str]:
    """W&B run grouping: the chained jobs of one experiment share the group (its job id)."""
    return {
        "WANDB_RUN_GROUP": cfg.job_id,
        "WANDB_JOB_TYPE": "dpo",
        "WANDB_TAGS": f"dpo,{ours.recipe},fraction={ours.fraction:g}",
    }


def build_command(
    ours: argparse.Namespace,
    cfg: ContractConfig,
    dataset: Path,
    resume: Path | None,
    extra: Sequence[str],
    environ: Mapping[str, str] | None = None,
) -> list[str]:
    """The full ``swift rlhf --rlhf_type dpo`` argv."""
    steps = max(1, round(cfg.work_units))
    save_steps = ours.save_steps or max(1, steps // 4)
    command = [
        "swift", "rlhf",
        "--model", str(ours.model),
        "--model_type", ours.model_type,
        "--template", ours.template,
        "--dataset", str(dataset),
        *SHARED_ARGS,
        *DPO_ARGS,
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
    if not ours.dataset:
        msg = "no dataset: pass --dataset (the dpo.jsonl of cgm_ml.train.preference)"
        raise SystemExit(msg)
    out = Path(env.get("CGM_OUT_DIR", cfg.checkpoint_dir))
    source = Path(ours.dataset)
    dataset = write_resolved_rows(
        source, out / f"resolved-{source.name}", fraction=ours.fraction, seed=ours.fraction_seed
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
