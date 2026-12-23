"""GRPO with HF generate under the job contract: LLM-jp-4-VL-9B (E24), and Qwen3.5-9B to check it.

    python -m cgm_ml.train.grpo_hf --model BASE [--sft-adapter CKPT] --dataset rows.jsonl \\
        [--family auto|llmjpvl|qwen] [contract flags, --work-units 600]

ms-swift's GRPO samples with vLLM and encodes with its own templates, and neither runs
LLM-jp-4-VL's remote code (``cgm_ml.infer.batch_hf``). This trains it with transformers' Trainer
on the recipe of the other base models' GRPO (``infra/miyabi/pbs/grpo.pbs``, preset ``full``, the
arguments E23 resolved to), with ms-swift 4.5.3's rules re-written (``grpo_core``):

- Policy: the SFT LoRA merged into the base in memory, as at its evaluation, then a new LoRA (r 16,
  alpha 32, dropout 0.05) on the language model's linear layers; the vision tower and the
  projector stay frozen.
- Each step samples 16 prompts x 8 completions from the current policy in eval mode (no dropout,
  as vLLM samples) under the training forward's bf16 autocast, so the policy that samples is the
  one the loss reads: temperature 1, top-p 1, no top-k, at most 256 new tokens, stopping at
  ``<|return|>`` or ``<|end|>``, the prompt and photographs encoded as in evaluation
  (``batch_hf.encode_prompt``, ``--max-dynamic-patch 4``).
- Rewards: the scorer's seven weighted terms (``cgm_ml.rewards``, ``CGM_REWARD_PRESET``) on the
  final answer (``harmony.final_answer``), summed. A run whose first 256 completions all fail the
  format gate stops (``FormatAlarm``).
- Dynamic sampling and advantages as ms-swift computes them (``grpo_core``).
- Loss (DAPO): per completion token -min(r A, clip(r, 0.8, 1.28) A) with r = pi / pi_old, summed
  over the step's groups and divided by all their completion tokens (cut-off completions counted)
  and by the 16 micro-batches, as ms-swift scales it under gradient accumulation. pi_old is a
  forward without gradients in train mode, as ms-swift computes ``old_per_token_logps``, so LoRA
  dropout moves r slightly off 1. Completions cut off at 256 tokens are left out of the loss
  (overlong filter); no KL term (beta 0). One micro-batch is one prompt's 8 completions.
- Optimizer: AdamW (fused), lr 5e-6 cosine over the planned steps without warmup, weight decay
  0.1, betas (0.9, 0.95), eps 1e-8, gradient norm clipped at 1, bf16, gradient checkpointing,
  seed 42. One work unit is one step: ``CGM_FORCE_STOP_AT`` stops the 600-step schedule at 300,
  as for the other base models, and the contract commits verified checkpoints (the RL adapter,
  optimizer, scheduler and RNG states).
- ``logging.jsonl`` in the checkpoint directory carries ms-swift's keys (``reward``,
  ``reward_std``, ``frac_reward_zero_std``, ``rewards/InspectionRecordReward_<term>/mean``,
  ``completions/*``, ``clip_ratio/*``), so the same summaries read both, and per step the
  dynamic-sampling counts, the time and the peak GPU memory of sampling and of training.

Evaluate a checkpoint with ``cgm_ml.infer.batch_hf --adapter SFT_CKPT --adapter RL_CKPT``.

The same trainer runs a Qwen-VL model (``--family``, by default from the model's config): Qwen3.5-9B
from the merged SFT weights E23 started from, so this re-implementation can be told apart from the
model where LLM-jp's RL effect differs from ms-swift's runs. For a Qwen model the prompt and the
photographs are encoded as batch inference and ``prompt_parity --hf`` encode them (the chat
template with thinking off over ``batch_core.to_template_messages``; photographs resized by
qwen-vl-utils to ``IMAGE_MAX_TOKEN_NUM`` tokens, as ms-swift resizes them in training), sampling
stops at ``<|im_end|>``, the reward reads the answer decoded without special tokens, and the LoRA
covers the layers E23's did (its adapter_config.json: the language model's attention, Gated
DeltaNet and MLP projections). Merge such a checkpoint into those SFT weights
(``cgm_ml.merge_lora``, merge.pbs ``MERGER=peft``) and evaluate it with vLLM, as E23.
"""

import argparse
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, get_peft_model
from qwen_vl_utils import fetch_image
from transformers import AutoModelForImageTextToText, AutoProcessor, Trainer, TrainingArguments
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from cgm_ml.contract.config import add_contract_args, config_from_namespace
from cgm_ml.contract.hf_callback import ContractCallback
from cgm_ml.contract.job_contract import JobContract
from cgm_ml.infer.batch_core import (
    LLMJPVL,
    QWEN,
    cut_at_stop,
    image_bounds,
    model_family,
    to_template_messages,
)
from cgm_ml.infer.batch_hf import (
    encode_prompt,
    left_pad,
    merge_adapters,
    sampling_kwargs,
    stop_token_ids,
    use_attention,
)
from cgm_ml.infer.harmony import final_answer
from cgm_ml.llmjpvl_compat import auto_model_reference, with_post_init
from cgm_ml.rewards import (
    TERMS,
    FormatAlarm,
    compute_term,
    format_alarm_from_env,
    reward_config_from_env,
)
from cgm_ml.train import grpo_core
from cgm_ml.train.sft import report_to, run_name
from cgm_ml.train.sft_hf import LORA_TARGETS, JsonlLog, Rows

LORA = {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05}  # E23: --lora_rank 16, alpha 2 x rank
OPTIM = {
    "learning_rate": 5e-6,
    "lr_scheduler_type": "cosine",
    "warmup_steps": 0,
    "weight_decay": 0.1,
    "adam_beta1": 0.9,
    "adam_beta2": 0.95,
    "adam_epsilon": 1e-8,
    "max_grad_norm": 1.0,
    "optim": "adamw_torch_fused",
}
PROMPTS = 16  # per step (grpo.pbs PROMPTS: --gradient_accumulation_steps)
GENERATIONS = 8  # per prompt (grpo.pbs G: --num_generations, --per_device_train_batch_size)
MAX_COMPLETION = 256
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 0}  # vLLM's top_k -1: off
EPSILON_LOW, EPSILON_HIGH = 0.2, 0.28
SEED = 42
REWARD_NAMES = {term: f"InspectionRecordReward_{term}" for term in TERMS}  # ms-swift's log names
# E23's LoRA (its adapter_config.json): ms-swift's all-linear on the language model, ViT and
# aligner frozen; the attention, Gated DeltaNet and MLP projections of Qwen3.5
QWEN_LORA_TARGETS = (
    r"^(model\.language_model(?=\.).*\.(in_proj_qkv|in_proj_a|k_proj|out_proj|v_proj|o_proj"
    r"|up_proj|in_proj_b|down_proj|gate_proj|q_proj|in_proj_z))$"
)
QWEN_STOPS = ("<|im_end|>", "<|endoftext|>")  # the chat template's turn end and the eos


@dataclass
class Group:
    """One prompt and its completions, with their rewards."""

    row: dict[str, Any]
    prompt_ids: torch.Tensor  # 1-D, the prompt as the processor encodes it (image tokens in it)
    images: dict[str, torch.Tensor]  # the photograph's tensors (LLM-jp's tiles; Qwen's patches)
    completions: list[list[int]]  # generated ids, up to and with the stop token
    stopped: list[bool]  # False: cut off at MAX_COMPLETION (overlong)
    texts: list[str]  # the final answers the reward reads
    # Qwen: each prompt token's modality (0 text, 1 image), which M-RoPE needs to place the image
    prompt_types: torch.Tensor | None = None
    terms: dict[str, list[float]] = field(default_factory=dict)
    rewards: list[float] = field(default_factory=list)


def load_policy(model_dir: str, sft_adapters: Sequence[Path], family: str) -> Any:  # noqa: ANN401
    """The model in bf16 with SDPA, its SFT LoRA merged if given, then a new LoRA to train on it.

    LLM-jp-4-VL loads through its remote code with its SFT adapter (as batch_hf evaluated it); a
    Qwen-VL model through transformers, from merged SFT weights as E23 started.
    """
    if family == LLMJPVL:
        model_cls = with_post_init(
            get_class_from_dynamic_module(auto_model_reference(model_dir), model_dir)
        )
        model = model_cls.from_pretrained(model_dir, dtype=torch.bfloat16, use_flash_attn=False)
        model = merge_adapters(model, sft_adapters)
        use_attention(model, "sdpa")
        model.language_model.config.use_cache = False  # training; generate() turns the cache on
        targets = LORA_TARGETS
    else:
        model = AutoModelForImageTextToText.from_pretrained(
            model_dir, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        model = merge_adapters(model, sft_adapters)
        model.config.use_cache = False
        model.config.get_text_config().use_cache = False
        targets = QWEN_LORA_TARGETS
    for param in model.parameters():
        param.requires_grad_(False)
    config = LoraConfig(**LORA, target_modules=targets, bias="none")
    return get_peft_model(model, config)


def encode_row(
    processor: Any,  # noqa: ANN401
    row: dict[str, Any],
    family: str,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor | None]:
    """A row's prompt ids (1-D), its photographs' tensors and, for Qwen, its tokens' modalities.

    Encoded as evaluation encodes them. Qwen3.5 places the image tokens with M-RoPE from the
    modalities (``mm_token_type_ids``): without them transformers' generate falls back to text
    positions for the whole prompt, and the forward refuses (3624885, 2026-10-20).
    """
    if family == LLMJPVL:
        encoded = encode_prompt(processor, row)
        return encoded["input_ids"][0], {"pixel_values": encoded["pixel_values"]}, None
    text = processor.apply_chat_template(
        to_template_messages(row["messages"], QWEN),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    patch = int(processor.image_processor.patch_size)
    bounds = image_bounds(patch)
    images = [fetch_image({"image": p, **bounds}, image_patch_size=patch) for p in row["images"]]
    encoded = processor(text=[text], images=images or None, do_resize=False, return_tensors="pt")
    tensors = {
        "pixel_values": encoded["pixel_values"],
        "image_grid_thw": encoded["image_grid_thw"],
    }
    return encoded["input_ids"][0], tensors, encoded["mm_token_type_ids"][0]


def stop_ids_for(tokenizer: Any, family: str) -> list[int]:  # noqa: ANN401
    """The token ids that end an answer."""
    if family == LLMJPVL:
        return stop_token_ids(tokenizer)
    return [int(tokenizer.convert_tokens_to_ids(t)) for t in QWEN_STOPS]


def answer_text(tokenizer: Any, ids: Sequence[int], family: str) -> str:  # noqa: ANN401
    """The answer the reward reads: LLM-jp's final channel; a Qwen answer without its stop token."""
    if family == LLMJPVL:
        return final_answer(tokenizer.decode(ids, skip_special_tokens=False))
    return tokenizer.decode(ids, skip_special_tokens=True)


def image_inputs(
    groups_images: Sequence[dict[str, torch.Tensor]], repeat: int = 1
) -> dict[str, torch.Tensor]:
    """The photographs' tensors of several rows (each ``repeat`` times, row by row) for a forward."""
    out = {}
    for key in groups_images[0]:
        parts = [images[key] for images in groups_images for _ in range(repeat)]
        out[key] = torch.cat(parts)
    return out


def sample_groups(
    model: Any,  # noqa: ANN401  (the model under the LoRA wrapper, adapters active)
    processor: Any,  # noqa: ANN401
    rows: Sequence[dict[str, Any]],
    family: str,
    *,
    n: int = GENERATIONS,
    max_new_tokens: int = MAX_COMPLETION,
) -> list[Group]:
    """``n`` completions per row from the current policy, in eval mode and without gradients."""
    tokenizer = processor.tokenizer
    stop_ids, pad_id = stop_ids_for(tokenizer, family), int(tokenizer.pad_token_id)
    encoded = [encode_row(processor, dict(row), family) for row in rows]
    sequences = [prompt for prompt, _, _ in encoded]
    ids, mask = left_pad(sequences, pad_id)
    images = image_inputs([tensors for _, tensors, _ in encoded])
    images["pixel_values"] = images["pixel_values"].to(dtype=torch.bfloat16)
    types = [t for _, _, t in encoded]
    if all(t is not None for t in types):  # Qwen: the prompt tokens' modalities, padded as text
        images["mm_token_type_ids"] = left_pad(types, 0)[0]
    training = model.training
    model.eval()
    try:
        with torch.no_grad():
            out = model.generate(
                input_ids=ids.to(model.device),
                attention_mask=mask.to(model.device),
                **{key: value.to(model.device) for key, value in images.items()},
                max_new_tokens=max_new_tokens,
                num_return_sequences=n,
                eos_token_id=stop_ids,
                pad_token_id=pad_id,
                **sampling_kwargs(**SAMPLING),
            )  # n rows per item; transformers expands the photographs' tensors to match
    finally:
        model.train(training)
    if family != LLMJPVL:  # transformers returns the prompt too (LLM-jp's generate does not)
        out = out[:, ids.shape[1] :]
    groups = []
    for i, row in enumerate(rows):
        completions, stopped, texts = [], [], []
        for new in out[i * n : (i + 1) * n].tolist():
            kept, ended = cut_at_stop(new, stop_ids)
            completions.append(kept)
            stopped.append(ended)
            texts.append(answer_text(tokenizer, kept, family))
        group = Group(dict(row), sequences[i], encoded[i][1], completions, stopped, texts)
        group.prompt_types = encoded[i][2]
        groups.append(group)
    return groups


def score_groups(groups: Sequence[Group], config: Any, alarm: FormatAlarm | None) -> None:  # noqa: ANN401
    """Fill each group's weighted reward terms and their sums (reward weights of one)."""
    texts = [t for g in groups for t in g.texts]
    golds = [g.row["gold"] for g in groups for _ in g.texts]
    settings = [g.row["setting"] for g in groups for _ in g.texts]
    terms = {term: compute_term(term, texts, golds, settings, config) for term in TERMS}
    if alarm is not None:
        alarm.update(terms["format"])
    start = 0
    for g in groups:
        end = start + len(g.texts)
        g.terms = {term: values[start:end] for term, values in terms.items()}
        g.rewards = [sum(values) for values in zip(*g.terms.values(), strict=True)]
        start = end


def group_batch(
    group: Group, pad_id: int, family: str = LLMJPVL
) -> tuple[dict[str, torch.Tensor], torch.Tensor, int]:
    """One prompt's completions as a right-padded batch for the policy's forward.

    Returns the model inputs, the completion ids (padded, shape [n, width]) and ``width``; the
    logits of the last ``width + 1`` positions cover every completion token, because the prompts
    are the same length (one prompt per batch).
    """
    prompt, n = group.prompt_ids, len(group.completions)
    width = max(len(c) for c in group.completions)
    input_ids = torch.full((n, len(prompt) + width), pad_id, dtype=torch.long)
    attention = torch.zeros_like(input_ids)
    completion_ids = torch.full((n, width), pad_id, dtype=torch.long)
    for i, ids in enumerate(group.completions):
        tokens = torch.tensor(ids, dtype=torch.long)
        input_ids[i, : len(prompt)] = prompt
        input_ids[i, len(prompt) : len(prompt) + len(ids)] = tokens
        attention[i, : len(prompt) + len(ids)] = 1
        completion_ids[i, : len(ids)] = tokens
    images = image_inputs([group.images], repeat=n)  # each row's photograph, in row order
    images["pixel_values"] = images["pixel_values"].to(torch.bfloat16)
    inputs = {"input_ids": input_ids, "attention_mask": attention, **images}
    if group.prompt_types is not None:  # Qwen: the completions and the padding are text (0)
        types = torch.zeros(input_ids.shape, dtype=group.prompt_types.dtype)
        types[:, : len(prompt)] = group.prompt_types
        inputs["mm_token_type_ids"] = types
    if family == LLMJPVL:  # InternVL's flags: every tile is an image
        inputs["image_flags"] = torch.ones((images["pixel_values"].shape[0], 1), dtype=torch.long)
    return inputs, completion_ids, width


def completion_mask(group: Group, width: int, *, overlong_filter: bool = True) -> torch.Tensor:
    """True on each completion's tokens; cut-off completions all False with the overlong filter."""
    mask = torch.zeros((len(group.completions), width), dtype=torch.bool)
    for i, (ids, ended) in enumerate(zip(group.completions, group.stopped, strict=True)):
        if ended or not overlong_filter:
            mask[i, : len(ids)] = True
    return mask


def token_logps(logits: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """log p(ids) under ``logits`` ([n, w, vocab] -> [n, w]), one row at a time in float32."""
    rows = []
    for row_logits, row_ids in zip(logits, ids, strict=True):
        row = row_logits.float()
        picked = row.gather(-1, row_ids.unsqueeze(-1)).squeeze(-1)
        rows.append(picked - torch.logsumexp(row, dim=-1))
    return torch.stack(rows)


def policy_logps(
    model: Any,  # noqa: ANN401
    inputs: dict[str, torch.Tensor],
    ids: torch.Tensor,
    width: int,
) -> torch.Tensor:
    """Per-token log-probabilities of the completions under ``model`` ([n, width])."""
    out = model(**inputs, logits_to_keep=width + 1, use_cache=False)
    return token_logps(out.logits[:, :-1, :], ids)


def dapo_loss(
    logps: torch.Tensor,
    old_logps: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    normalizer: float,
    micro_batches: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    """ms-swift's DAPO loss of one micro-batch and its clipping counts.

    ``advantages`` has one value per completion; ``mask`` keeps the tokens with a loss.
    """
    ratio = torch.exp(logps - old_logps)
    clipped = torch.clamp(ratio, 1 - EPSILON_LOW, 1 + EPSILON_HIGH)
    adv = advantages.to(logps.dtype).unsqueeze(1)
    per_token = -torch.min(ratio * adv, clipped * adv)
    loss = (per_token * mask).sum() / normalizer / micro_batches
    low = (ratio < 1 - EPSILON_LOW) & (adv < 0) & mask
    high = (ratio > 1 + EPSILON_HIGH) & (adv > 0) & mask
    counts = {
        "low": float(low.sum()),
        "high": float(high.sum()),
        "tokens": float(mask.sum()),
    }
    return loss, counts


def step_metrics(
    groups: Sequence[Group], resampled: int, fell_back: bool, clip: dict[str, float]
) -> dict[str, float]:
    """ms-swift's per-step keys for the final batch, plus the dynamic-sampling bookkeeping."""
    rewards = [g.rewards for g in groups]
    flat = [r for group in rewards for r in group]
    stds = [grpo_core.group_std(group) for group in rewards]
    lengths = [len(c) for g in groups for c in g.completions]
    cut = [not s for g in groups for s in g.stopped]
    tokens = max(1.0, clip.get("tokens", 0.0))
    metrics = {
        "reward": sum(flat) / len(flat),
        "reward_std": sum(stds) / len(stds),
        "frac_reward_zero_std": sum(s == 0 for s in stds) / len(stds),
        "completions/mean_length": sum(lengths) / len(lengths),
        "completions/min_length": float(min(lengths)),
        "completions/max_length": float(max(lengths)),
        "completions/clipped_ratio": sum(cut) / len(cut),
        "clip_ratio/low_mean": clip.get("low", 0.0) / tokens,
        "clip_ratio/high_mean": clip.get("high", 0.0) / tokens,
        "clip_ratio/region_mean": (clip.get("low", 0.0) + clip.get("high", 0.0)) / tokens,
        "dynamic_sample/resampled_batches": float(resampled),
        "dynamic_sample/fell_back": float(fell_back),
    }
    for term, name in REWARD_NAMES.items():
        values = [v for g in groups for v in g.terms[term]]
        mean = sum(values) / len(values)
        metrics[f"rewards/{name}/mean"] = mean
        metrics[f"rewards/{name}/std"] = grpo_core.group_std(values)
    return metrics


class GRPOTrainer(Trainer):
    """One optimizer step = sample, score, dynamic sampling, 16 micro-batches of DAPO loss."""

    def __init__(
        self,
        *args: Any,  # noqa: ANN401
        processor: Any,  # noqa: ANN401
        reward_config: Any,  # noqa: ANN401
        family: str = LLMJPVL,
        sample_chunk: int = PROMPTS,
        **kwargs: Any,  # noqa: ANN401
    ) -> None:
        super().__init__(*args, **kwargs)
        self.processor = processor
        self.family = family
        self.reward_config = reward_config
        self.sample_chunk = sample_chunk
        self.format_alarm = format_alarm_from_env()
        self.pad_id = int(processor.tokenizer.pad_token_id)
        self._metrics: dict[str, float] = {}

    def _rollouts(self, model: Any, rows: Sequence[dict[str, Any]]) -> list[Group]:  # noqa: ANN401
        # Under the training forward's autocast: the policy that samples is the one whose
        # log-probabilities the loss takes (bf16 matmuls through the unmerged LoRA). Outside it,
        # PEFT runs the fp32 adapter in fp32 and the sampling batch held 20 GB more (3585698).
        groups: list[Group] = []
        with self.accelerator.autocast():
            for chunk in grpo_core.chunked(rows, self.sample_chunk):  # prompts per generate()
                groups.extend(
                    sample_groups(model.get_base_model(), self.processor, chunk, self.family)
                )
        score_groups(groups, self.reward_config, self.format_alarm)
        return groups

    def training_step(
        self,
        model: Any,  # noqa: ANN401
        inputs: Any,  # noqa: ANN401
        num_items_in_batch: Any = None,  # noqa: ANN401, ARG002
    ) -> torch.Tensor:
        rows = list(inputs)
        policy = self.accelerator.unwrap_model(model)
        step = int(self.state.global_step)
        cuda = torch.cuda.is_available()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        batches = [self._rollouts(policy, rows)]
        while True:  # dynamic sampling (grpo_core): enough groups whose rewards vary
            varying = [[grpo_core.group_std(g.rewards) > 0 for g in b] for b in batches]
            picked = grpo_core.pick_groups(varying, len(rows))
            if picked is not None:
                groups, fell_back = [batches[b][i] for b, i in picked], False
                break
            if len(batches) >= grpo_core.MAX_RESAMPLE_TIMES:
                groups, fell_back = batches[0], True
                break
            indices = grpo_core.resample_indices(
                len(self.train_dataset), len(rows), SEED, step, len(batches)
            )
            batches.append(self._rollouts(policy, [self.train_dataset[i] for i in indices]))
        t1 = time.perf_counter()
        sample_peak = torch.cuda.max_memory_allocated() if cuda else 0
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        rewards = [r for g in groups for r in g.rewards]
        advantages = grpo_core.advantages(rewards, GENERATIONS)
        normalizer = grpo_core.completion_tokens([len(c) for g in groups for c in g.completions])
        model.train()
        device = self.args.device
        total = torch.zeros((), device=device)
        clip = {"low": 0.0, "high": 0.0, "tokens": 0.0}
        for k, group in enumerate(groups):
            batch, ids, width = group_batch(group, self.pad_id, self.family)
            batch = {key: value.to(device) for key, value in batch.items()}
            ids = ids.to(device)
            mask = completion_mask(group, width).to(device)
            adv = torch.tensor(
                advantages[k * GENERATIONS : (k + 1) * GENERATIONS], dtype=torch.float32
            ).to(device)
            with torch.no_grad(), self.compute_loss_context_manager():
                old = policy_logps(model, batch, ids, width)  # train mode, as ms-swift's pi_old
            with self.compute_loss_context_manager():
                logps = policy_logps(model, batch, ids, width)
            loss, counts = dapo_loss(logps, old, adv, mask, normalizer, len(groups))
            self.accelerator.backward(loss)
            total += loss.detach()
            for key, value in counts.items():
                clip[key] += value
        t2 = time.perf_counter()
        self._metrics = step_metrics(groups, len(batches) - 1, fell_back, clip)
        self._metrics["time/sample_s"] = t1 - t0
        self._metrics["time/train_s"] = t2 - t1
        if cuda:  # what the step needed, apart from the allocator's cache (GiB)
            self._metrics["memory/sample_peak_gib"] = sample_peak / 2**30
            self._metrics["memory/train_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
            self._metrics["memory/reserved_gib"] = torch.cuda.memory_reserved() / 2**30
        return total

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        if self._metrics:  # the last step's rollout metrics go with the Trainer's loss and lr
            logs = {**logs, **self._metrics}
            self._metrics = {}
        super().log(logs, start_time)


def parse_args(argv: Sequence[str]) -> tuple[argparse.Namespace, Any]:  # noqa: ANN401
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_contract_args(parser, default_kind="training_step")
    parser.add_argument("--model", default=os.environ.get("CGM_MODEL_DIR"))
    parser.add_argument(
        "--sft-adapter",
        type=Path,
        action="append",
        default=[],
        help="an SFT LoRA checkpoint to merge first (LLM-jp: its SFT; none for merged SFT weights)",
    )
    parser.add_argument(
        "--family",
        choices=("auto", LLMJPVL, QWEN),
        default="auto",
        help="the model's image path (default from its config.json: batch_core.model_family)",
    )
    parser.add_argument("--dataset", type=Path, required=True, help="rows with absolute images")
    parser.add_argument("--save-steps", type=int, default=25)
    parser.add_argument("--max-dynamic-patch", type=int, default=4)
    parser.add_argument(
        "--sample-chunk",
        type=int,
        default=PROMPTS,
        help=f"prompts per generate() call (default {PROMPTS}, all at once: about 77 GiB on a "
        "GH200); 4 fits a 48 GB card (gpu48-node, gpu-node); the step's 16 x 8 completions are the same",
    )
    args = parser.parse_args(argv)
    if not args.model:
        parser.error("no model: pass --model or set CGM_MODEL_DIR")
    if args.sample_chunk < 1:
        parser.error(f"--sample-chunk {args.sample_chunk} < 1")
    for adapter in args.sft_adapter:
        for name in ("adapter_model.safetensors", "adapter_config.json"):
            if not (adapter / name).is_file():
                parser.error(f"{adapter} has no {name}: not a LoRA checkpoint")
    if args.family == "auto":
        args.family = model_family(args.model)
    return args, config_from_namespace(args)


def main(argv: Sequence[str] | None = None) -> int:
    args, cfg = parse_args(sys.argv[1:] if argv is None else argv)
    contract = JobContract(cfg, cuda_probe=torch.cuda.is_available, writer=True)
    start = contract.begin()
    if args.family == LLMJPVL:
        processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
        processor.max_dynamic_patch = args.max_dynamic_patch
    else:
        processor = AutoProcessor.from_pretrained(args.model)
    model = load_policy(args.model, args.sft_adapter, args.family)
    model.print_trainable_parameters()
    steps = max(1, round(cfg.work_units))
    training = TrainingArguments(
        output_dir=str(cfg.checkpoint_dir),
        max_steps=steps,
        per_device_train_batch_size=PROMPTS,
        gradient_accumulation_steps=1,  # the step's 16 micro-batches are in training_step
        **OPTIM,
        bf16=True,
        logging_steps=1,
        save_strategy="no" if cfg.profile_mode else "steps",
        save_steps=args.save_steps,
        save_total_limit=None,  # the contract prunes
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
        dataloader_num_workers=0,
        seed=SEED,
        data_seed=SEED,
        report_to=report_to(os.environ),
        run_name=run_name(cfg),
    )
    trainer = GRPOTrainer(
        model=model,
        args=training,
        train_dataset=Rows(args.dataset),
        data_collator=list,  # rows as they are: training_step encodes them
        callbacks=[JsonlLog()],
        processor=processor,
        reward_config=reward_config_from_env(),
        family=args.family,
        sample_chunk=args.sample_chunk,
    )
    trainer.add_callback(ContractCallback(contract=contract))
    trainer.train(resume_from_checkpoint=str(start.path) if start.path else None)
    code = contract.exit_code
    return int(code) if code is not None else 0


if __name__ == "__main__":
    raise SystemExit(main())
