"""GRPO entry point: ``swift rlhf --rlhf_type grpo`` (DAPO-style) under the job contract.

Used by onprem-k8s Jobs (an Azure H100 NVL node, or both of gpu48-node's 48 GB cards)::

    python -m cgm_ml.train.grpo --model MERGED_SFT --dataset rows.jsonl [--preset full] \
        [--prompts 16] [--generations 8] [--lr 5e-6] [--rank 16] [--gpus 1|2] \
        [contract flags] [extra swift rlhf flags]

On one GPU the command is infra/miyabi/pbs/grpo.pbs's (test_train_grpo.py keeps the two in step),
so a run on onprem-k8s trains exactly as one on Miyabi: a new LoRA on the merged SFT weights, vLLM
colocated (sleep level 2; cgm_ml.colocate_patch moves the trainer off the GPU first), the
per-term reward ORMs of cgm_ml.swift_plugin (the preset goes to CGM_REWARD_PRESET), DAPO clipping
without KL, dynamic sampling and the overlong filter. One work unit is one optimizer step
(``--max_steps``).

``--gpus 2`` runs the same training as two ranks, because the 27B model in bf16 (55.6 GB) fits
neither 48 GB card: DeepSpeed ZeRO-3 keeps the trainer's weights in host memory (ms-swift's
zero3_offload.json without the optimizer offload; the LoRA's optimizer state is small), vLLM is
split over both cards (tensor parallel 2) and the merged weights reach it in
``MOVE_MODEL_BATCHES`` groups of layers. ms-swift's own offload is off, so its usual rollout
order runs (cgm_ml.colocate_patch then leaves it alone). The algorithm is unchanged: the same
prompts and completions per step and the same gradient accumulation (each rank runs 16
micro-batches of 4 completions: 2 x 16 x 4 = 16 prompts x 8; see ``per_device``), the same
rewards, DAPO settings, LoRA and bf16 weights. Activation checkpointing is the non-reentrant kind
(``NON_REENTRANT``); both kinds compute the same gradients.

The contract flags work as in cgm_ml.train.sft: the environment's first, the argv overrides, the
resume point is resolved here, and profile mode never saves nor resumes. swift rlhf reads image
paths verbatim, so the rows are rewritten with absolute paths first. The trainer is started by
cgm_ml.train.launch (one rank replaces this process; two are started and sent SIGTERM from
here), so the job's SIGTERM reaches every rank's callback.
"""

import argparse
import json
import os
import shlex
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from cgm_ml.contract.config import ContractConfig, build_arg_parser, parse_contract_args
from cgm_ml.contract.job_contract import ContractExit
from cgm_ml.datasets.rows import write_resolved_rows
from cgm_ml.rewards import PRESET_ENV, PRESETS, TERMS
from cgm_ml.train.launch import start
from cgm_ml.train.sft import CONTRACT_ENV, PLUGIN_PATH, report_to, resolve_resume, run_name

REWARD_FUNCS: tuple[str, ...] = tuple(f"cgm_{term}" for term in TERMS)
GPU_COUNTS = (1, 2)
MOVE_MODEL_BATCHES = 16  # 4 of the 64 layers per weight-sync group (about 3 GB gathered at once)
DDP_TIMEOUT_S = 3600  # ms-swift's 18,000,000 s would keep a rank waiting for a dead peer for weeks
# Non-reentrant activation checkpointing. ms-swift picks the reentrant kind under DeepSpeed, but
# with ZeRO-3 and the weights in host memory its backward kept the gathered layers on the GPU: a
# two-step SFT probe on gpu48-node (2026-10-11, 4 sequences per card) ran out of 48 GB within the first
# backward (5 -> 12 -> 34 -> 48 GB), while the non-reentrant kind peaked at 16 GB. Both recompute
# the same forward for the backward.
NON_REENTRANT = '{"use_reentrant": false}'
DEEPSPEED_CONFIG = "deepspeed_zero3_param_offload.json"
# ms-swift 4.5.3's swift/config/zero3_offload.json without "offload_optimizer", and with pageable
# rather than pinned host memory: the trainer's weights stay in host memory and are gathered layer
# by layer; the LoRA's fp32 master weights and Adam state (well under 1 GB per rank) stay on the
# GPU, so no DeepSpeed CPU optimizer. Pinned, each rank's 26 GiB of weights took 37 GiB (PyTorch
# rounds pinned blocks up to powers of two) that the kernel cannot reclaim: with two ranks at
# 74 GiB of gpu48-node's 125 GiB the host ran out of memory and hung for five hours (2026-10-11).
ZERO3_PARAM_OFFLOAD: dict[str, object] = {
    "fp16": {
        "enabled": "auto",
        "loss_scale": 0,
        "loss_scale_window": 1000,
        "initial_scale_power": 16,
        "hysteresis": 2,
        "min_loss_scale": 1,
    },
    "bf16": {"enabled": "auto"},
    "zero_optimization": {
        "stage": 3,
        "offload_param": {"device": "cpu", "pin_memory": False},
        "overlap_comm": False,
        "contiguous_gradients": True,
        "sub_group_size": 1e9,
        "reduce_bucket_size": "auto",
        "stage3_prefetch_bucket_size": "auto",
        "stage3_param_persistence_threshold": "auto",
        "stage3_max_live_parameters": 1e9,
        "stage3_max_reuse_distance": 1e9,
        "stage3_gather_16bit_weights_on_model_save": True,
    },
    "gradient_accumulation_steps": "auto",
    "gradient_clipping": "auto",
    "steps_per_print": 2000,
    "train_batch_size": "auto",
    "train_micro_batch_size_per_gpu": "auto",
    "wall_clock_breakdown": False,
}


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
    argv: Sequence[str], environ: Mapping[str, str]
) -> tuple[argparse.Namespace, ContractConfig, list[str], list[str]]:
    """Split the argv into our options, the contract config, its tokens and extra swift flags."""
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--model", default=environ.get("CGM_MODEL_DIR"))
    own.add_argument("--dataset", default=None, help="rows with gold and setting columns")
    own.add_argument("--preset", choices=sorted(PRESETS), default=environ.get(PRESET_ENV, "full"))
    own.add_argument("--prompts", type=int, default=16, help="prompts per optimizer step")
    own.add_argument("--generations", type=int, default=8, help="completions per prompt")
    own.add_argument("--lr", default="5e-6")
    own.add_argument("--rank", type=int, default=16)
    own.add_argument(
        "--gpus", type=int, choices=GPU_COUNTS, default=int(environ.get("CGM_GPUS", "1"))
    )
    own.add_argument("--per-device", type=int, default=None, help="completions per micro-batch")
    own.add_argument("--temperature", default="1.0")
    own.add_argument("--max-completion-length", type=int, default=256)
    own.add_argument("--vllm-gpu-memory-utilization", default="0.75")
    own.add_argument("--vllm-max-model-len", type=int, default=3072)
    own.add_argument("--save-steps", type=int, default=25)
    own.add_argument("--group", default=None, help="W&B group (default: the job id)")
    own.add_argument("--model-type", default="qwen3_5")
    own.add_argument("--template", default="qwen3_8")
    ours, rest = own.parse_known_args(list(argv))
    env_tokens = shlex.split(environ.get(CONTRACT_ENV, ""))
    _, extra = build_arg_parser(default_kind="training_step").parse_known_args(
        [*env_tokens, *rest]
    )
    tokens = [*env_tokens, *_without(rest, extra)]
    cfg = parse_contract_args(tokens, env=dict(environ), default_kind="training_step")
    if not ours.model:
        msg = "no model: pass --model (the merged SFT weights) or set CGM_MODEL_DIR"
        raise SystemExit(msg)
    accumulation(ours)  # refuses a batch that does not split evenly
    return ours, cfg, tokens, extra


def per_device(ours: argparse.Namespace) -> int:
    """Completions per micro-batch: the given value, else one prompt's group split over the GPUs.

    The trainer divides each micro-batch's loss by the gradient accumulation steps (HF Trainer),
    while the DAPO normalizer already covers the whole step, so the gradient scales with 1 / GA.
    Keeping GA at the one-GPU value (``--prompts``) keeps the gradient the same as on Miyabi:
    E13c on gpu48-node with 8 per card (GA 8) logged 2.0x Miyabi's grad norm over its first 5 steps.
    On gpu48-node, 4 per card took 279 s a step against 254 s for 8 (2026-10-11 probes).
    """
    return int(ours.per_device or max(1, ours.generations // ours.gpus))


def accumulation(ours: argparse.Namespace) -> int:
    """Micro-batches per step and rank: prompts x generations completions over all the ranks."""
    size = per_device(ours)
    completions = ours.prompts * ours.generations
    if completions % (size * ours.gpus):
        msg = f"{completions} completions do not split into {ours.gpus} x {size}"
        raise SystemExit(msg)
    return completions // (size * ours.gpus)


def sharded_flags(gpus: int, deepspeed: Path) -> list[str]:
    """What ``--gpus 2`` adds: ZeRO-3 with the weights in host memory, vLLM over all the cards."""
    return [
        "--deepspeed", str(deepspeed),
        "--vllm_tensor_parallel_size", str(gpus),
        "--move_model_batches", str(MOVE_MODEL_BATCHES),
        "--ddp_timeout", str(DDP_TIMEOUT_S),
        "--gradient_checkpointing_kwargs", NON_REENTRANT,
    ]  # fmt: skip


def default_rows(inputs: Path) -> Path:
    """The rows of a onprem-k8s input: shards unpack into ``extracted/`` (render_jobs.py)."""
    unpacked = inputs / "extracted" / "rows.jsonl"
    return unpacked if unpacked.is_file() else inputs / "rows.jsonl"


def child_env(ours: argparse.Namespace, cfg: ContractConfig) -> dict[str, str]:
    """What the trainer process reads: the reward preset and the W&B run grouping."""
    return {
        PRESET_ENV: ours.preset,
        "WANDB_RUN_GROUP": ours.group or cfg.job_id,
        "WANDB_JOB_TYPE": "grpo",
        "WANDB_TAGS": f"grpo,{ours.preset}",
    }


def build_command(
    ours: argparse.Namespace,
    cfg: ContractConfig,
    dataset: Path,
    resume: Path | None,
    extra: Sequence[str],
    environ: Mapping[str, str] | None = None,
    deepspeed: Path | None = None,
) -> list[str]:
    """The full ``swift rlhf`` argv (on one GPU, infra/miyabi/pbs/grpo.pbs's command)."""
    steps = max(1, round(cfg.work_units))
    offload = "true" if ours.gpus == 1 else "false"  # ZeRO-3 holds the weights in host memory
    command = [
        "swift", "rlhf", "--rlhf_type", "grpo",
        "--model", str(ours.model), "--model_type", ours.model_type, "--template", ours.template,
        "--dataset", str(dataset), "--split_dataset_ratio", "0",
        "--tuner_type", "lora", "--target_modules", "all-linear",
        "--lora_rank", str(ours.rank), "--lora_alpha", str(2 * ours.rank),
        "--freeze_vit", "true", "--freeze_aligner", "true",
        "--torch_dtype", "bfloat16", "--attn_impl", "sdpa", "--gradient_checkpointing", "true",
        "--external_plugins", str(PLUGIN_PATH),
        "--reward_funcs", *REWARD_FUNCS,
        "--reward_weights", *(["1"] * len(REWARD_FUNCS)),
        "--use_vllm", "true", "--vllm_mode", "colocate",
        "--vllm_gpu_memory_utilization", ours.vllm_gpu_memory_utilization,
        "--vllm_max_model_len", str(ours.vllm_max_model_len),
        "--sleep_level", "2", "--offload_model", offload, "--offload_optimizer", offload,
        "--num_generations", str(ours.generations),
        "--per_device_train_batch_size", str(per_device(ours)),
        "--gradient_accumulation_steps", str(accumulation(ours)),
        "--max_completion_length", str(ours.max_completion_length),
        "--temperature", ours.temperature, "--enable_thinking", "false",
        "--loss_type", "dapo", "--epsilon", "0.2", "--epsilon_high", "0.28", "--beta", "0",
        "--learning_rate", ours.lr,
        "--dynamic_sample", "true", "--max_resample_times", "3", "--overlong_filter", "true",
        "--max_steps", str(steps), "--logging_steps", "1",
        *(("--save_strategy", "no") if cfg.profile_mode
          else ("--save_steps", str(ours.save_steps))),
        "--log_completions", "true",
        "--dataloader_num_workers", "1", "--seed", "42", "--data_seed", "42",
        "--output_dir", str(cfg.checkpoint_dir), "--add_version", "false",
        "--report_to", *report_to(os.environ if environ is None else environ),
        "--run_name", run_name(cfg),
        "--callbacks", "cgm_contract",
    ]  # fmt: skip
    if ours.gpus > 1:
        if deepspeed is None:
            msg = "--gpus 2 needs the DeepSpeed config"
            raise ValueError(msg)
        command += sharded_flags(ours.gpus, deepspeed)
    if resume is not None:
        command += ["--resume_from_checkpoint", str(resume)]
    return command + list(extra)


def main(argv: Sequence[str] | None = None, environ: dict[str, str] | None = None) -> int:
    env = dict(os.environ if environ is None else environ)
    ours, cfg, tokens, extra = parse_args(sys.argv[1:] if argv is None else argv, env)
    out = Path(env.get("CGM_OUT_DIR", cfg.checkpoint_dir))
    source = Path(ours.dataset) if ours.dataset else default_rows(Path(env.get("CGM_IN_DIR", ".")))
    dataset = write_resolved_rows(source, out / f"resolved-{source.name}", fraction=1.0, seed=0)
    try:
        resume = resolve_resume(cfg)
    except ContractExit as exc:
        return exc.code
    deepspeed = None
    if ours.gpus > 1:
        deepspeed = out / DEEPSPEED_CONFIG
        deepspeed.write_text(json.dumps(ZERO3_PARAM_OFFLOAD, indent=2) + "\n", encoding="utf-8")
    command = build_command(ours, cfg, dataset, resume, extra, env, deepspeed)
    print("exec:", shlex.join(command), flush=True)
    if environ is not None:  # tests: do not start the trainer
        return 0
    os.environ[CONTRACT_ENV] = shlex.join(tokens)
    os.environ.update(child_env(ours, cfg))  # read by cgm_ml.swift_plugin in the trainer
    return start(command, nproc=ours.gpus)


if __name__ == "__main__":
    raise SystemExit(main())
