"""LoRA SFT of LLM-jp-4-VL-9B with the HF Trainer under the job contract (E24).

    python -m cgm_ml.train.sft_hf --model DIR --dataset sft.jsonl [--fraction F] [contract flags] \\
        [--per_device_train_batch_size 2 --gradient_accumulation_steps 32]

ms-swift does not register LLM-jp-4-VL's remote code, so this trains it with transformers'
Trainer and PEFT, on E7's recipe (``cgm_ml.train.sft``, lora-bf16): LoRA r 64, alpha 128, dropout
0.05 on every linear layer of the language model (the vision tower and the projector frozen), lr
1e-4 cosine with 3% warmup, global batch 64, max length 2048, bf16, SDPA, gradient checkpointing,
seed 42.

- Each row is the inference prompt and the answer (``harmony.training_text``: reasoning low, the
  final channel open, then the answer and ``<|return|>``). Only the answer carries the loss, a
  token mean per micro-batch. The model's own loss weights each sample by 1/sqrt(its length), as
  InternVL does, so it is not used.
- Photographs are tiled as at inference (``--max-dynamic-patch 4``).
- One work unit is one optimizer step. The contract's callback commits the checkpoints (the LoRA
  adapter, optimizer, scheduler and RNG states), and a chained job resumes from the newest
  verified one.
- ``logging.jsonl`` in the checkpoint directory gets one line per logged step, as ms-swift writes.
"""

import argparse
import json
import math
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from peft import LoraConfig, get_peft_model
from PIL import Image
from torch.utils.data import Dataset
from transformers import AutoProcessor, Trainer, TrainerCallback, TrainingArguments
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from cgm_ml.contract.config import add_contract_args, config_from_namespace
from cgm_ml.contract.hf_callback import ContractCallback
from cgm_ml.contract.job_contract import JobContract
from cgm_ml.datasets.rows import write_resolved_rows
from cgm_ml.infer.batch_hf import use_attention
from cgm_ml.infer.harmony import IGNORE, target_labels, training_text
from cgm_ml.llmjpvl_compat import auto_model_reference, with_post_init
from cgm_ml.train.sft import report_to, run_name

LORA_TARGETS = r"language_model\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
LORA = {"r": 64, "lora_alpha": 128, "lora_dropout": 0.05}
OPTIM = {"learning_rate": 1e-4, "lr_scheduler_type": "cosine", "warmup_ratio": 0.03}
SEED = 42


class Rows(Dataset):
    """The rows of a resolved JSONL (absolute image paths), as they are."""

    def __init__(self, path: Path) -> None:
        with path.open(encoding="utf-8") as f:
            self.rows = [json.loads(line) for line in f if line.strip()]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.rows[index]


class Collator:
    """Rows to a right-padded batch: ids, mask, labels (answer only), tiles and image flags."""

    def __init__(self, processor: Any, max_length: int) -> None:  # noqa: ANN401
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.max_length = max_length
        self.pad_id = int(self.tokenizer.pad_token_id)

    def encode(self, row: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        prompt, target = training_text(self.tokenizer, row["messages"])
        images = [Image.open(path).convert("RGB") for path in row.get("images", [])]
        encoded = self.processor(images=images or None, text=prompt + target, return_tensors="pt")
        ids = encoded["input_ids"][0]
        target_ids = self.tokenizer(target, add_special_tokens=False)["input_ids"]
        labels = torch.tensor(target_labels(ids.tolist(), target_ids))
        if len(ids) > self.max_length:
            msg = f"row {row.get('id')}: {len(ids)} tokens > max length {self.max_length}"
            raise ValueError(msg)
        return ids, labels, encoded["pixel_values"]

    def __call__(self, rows: Sequence[dict[str, Any]]) -> dict[str, torch.Tensor]:
        encoded = [self.encode(row) for row in rows]
        width = max(len(ids) for ids, _, _ in encoded)
        input_ids = torch.full((len(rows), width), self.pad_id, dtype=torch.long)
        attention = torch.zeros((len(rows), width), dtype=torch.long)
        labels = torch.full((len(rows), width), IGNORE, dtype=torch.long)
        for i, (ids, lab, _) in enumerate(encoded):
            input_ids[i, : len(ids)] = ids
            attention[i, : len(ids)] = 1
            labels[i, : len(lab)] = lab
        pixels = torch.cat([p for _, _, p in encoded])
        return {
            "input_ids": input_ids,
            "attention_mask": attention,
            "labels": labels,
            "pixel_values": pixels.to(torch.bfloat16),
            "image_flags": torch.ones((pixels.shape[0], 1), dtype=torch.long),
        }


class AnswerLossTrainer(Trainer):
    """Cross entropy over the answer tokens only (labels shifted by one), a token mean."""

    def compute_loss(
        self,
        model: Any,  # noqa: ANN401
        inputs: dict[str, torch.Tensor],
        return_outputs: bool = False,  # noqa: FBT001, FBT002
        num_items_in_batch: Any = None,  # noqa: ANN401, ARG002
    ) -> Any:  # noqa: ANN401
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        target = labels[:, 1:].to(outputs.logits.device)
        keep = target != IGNORE
        logits = outputs.logits[:, :-1, :][keep].float()
        loss = F.cross_entropy(logits, target[keep])
        return (loss, outputs) if return_outputs else loss


class JsonlLog(TrainerCallback):
    """One JSON line per logged step in ``<output_dir>/logging.jsonl``."""

    def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **kwargs: Any) -> None:  # noqa: ANN401, ARG002
        if logs is None or not state.is_world_process_zero:
            return
        line = {**logs, "global_step/max_steps": f"{state.global_step}/{state.max_steps}"}
        with (Path(args.output_dir) / "logging.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(line) + "\n")


def load_model(model_dir: str) -> Any:  # noqa: ANN401
    """LLM-jp-4-VL in bf16 with SDPA, frozen, then LoRA on the language model's linear layers."""
    model_cls = with_post_init(
        get_class_from_dynamic_module(auto_model_reference(model_dir), model_dir)
    )
    model = model_cls.from_pretrained(model_dir, dtype=torch.bfloat16, use_flash_attn=False)
    use_attention(model, "sdpa")
    model.language_model.config.use_cache = False
    for param in model.parameters():
        param.requires_grad_(False)
    config = LoraConfig(**LORA, target_modules=LORA_TARGETS, bias="none")
    return get_peft_model(model, config)


def parse_args(argv: Sequence[str]) -> tuple[argparse.Namespace, Any]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_contract_args(parser, default_kind="training_step")
    parser.add_argument("--model", default=os.environ.get("CGM_MODEL_DIR"), required=False)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--fraction-seed", type=int, default=0)
    parser.add_argument("--save-steps", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-dynamic-patch", type=int, default=4)
    parser.add_argument("--per_device_train_batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=32)
    # sft.pbs passes ms-swift's choices too; this trainer has one recipe and the model's own code
    parser.add_argument("--recipe", default="lora-bf16", choices=("lora-bf16",))
    parser.add_argument("--model-type", default=None)
    parser.add_argument("--template", default=None)
    args = parser.parse_args(argv)
    if not args.model:
        parser.error("no model: pass --model or set CGM_MODEL_DIR")
    return args, config_from_namespace(args)


def main(argv: Sequence[str] | None = None) -> int:
    args, cfg = parse_args(sys.argv[1:] if argv is None else argv)
    out = Path(os.environ.get("CGM_OUT_DIR", cfg.checkpoint_dir))
    data = write_resolved_rows(
        args.dataset,
        out / f"resolved-{args.dataset.name}",
        fraction=args.fraction,
        seed=args.fraction_seed,
    )
    contract = JobContract(cfg, cuda_probe=torch.cuda.is_available, writer=True)
    start = contract.begin()
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    processor.max_dynamic_patch = args.max_dynamic_patch
    model = load_model(args.model)
    model.print_trainable_parameters()
    steps = max(1, round(cfg.work_units))
    training = TrainingArguments(
        output_dir=str(cfg.checkpoint_dir),
        max_steps=steps,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=OPTIM["learning_rate"],
        lr_scheduler_type=OPTIM["lr_scheduler_type"],
        warmup_steps=math.ceil(OPTIM["warmup_ratio"] * steps),
        bf16=True,
        logging_steps=1,
        save_strategy="no" if cfg.profile_mode else "steps",
        save_steps=args.save_steps or max(1, steps // 4),
        save_total_limit=None,  # the contract prunes
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
        dataloader_num_workers=2,
        seed=SEED,
        data_seed=SEED,
        report_to=report_to(os.environ),
        run_name=run_name(cfg),
    )
    trainer = AnswerLossTrainer(
        model=model,
        args=training,
        train_dataset=Rows(data),
        data_collator=Collator(processor, args.max_length),
        callbacks=[JsonlLog()],
    )
    trainer.add_callback(ContractCallback(contract=contract))
    trainer.train(resume_from_checkpoint=str(start.path) if start.path else None)
    code = contract.exit_code
    return int(code) if code is not None else 0


if __name__ == "__main__":
    raise SystemExit(main())
