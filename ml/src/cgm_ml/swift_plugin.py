"""ms-swift ``--external_plugins`` entry for the inspection-record study.

Registers one reward function per term (``cgm_format``, ``cgm_type``, ``cgm_deg``, ``cgm_safe``,
``cgm_guide``, ``cgm_cons``, ``cgm_len``). Each returns its weighted value, so run GRPO with all of
them and ``--reward_weights`` of ones; the sum is the scorer's total reward. The reward variant is
chosen with CGM_REWARD_PRESET (``full``, ``A``, ``B``, ``C``). Dataset rows must carry the extra
columns ``gold`` (``gold_to_json``) and ``setting`` (e.g. ``PM``). A run in which no completion
passes the format gate stops early (``cgm_ml.rewards.FormatAlarm``, CGM_FORMAT_ALARM).

It also registers the job-contract callback as ``cgm_contract`` (``--callbacks cgm_contract``):
progress/status publishing, verified checkpoints, and stop on SIGTERM or the soft deadline. The
launcher resolves the resume point first: ``RESUME=$(python -m cgm_ml.contract.resolve)``.

Importing it also makes W&B safe for this data (``cgm_ml.wandb_guard``): no photo can be logged
(the GRPO completion table would otherwise carry every prompt's image), no weights, no console.
In a GRPO process it moves the trainer off the GPU before vLLM wakes, into host memory of its own
size (``cgm_ml.colocate_patch``), which a 27B bf16 model on one GH200 needs.
"""

import importlib
import os
import sys
from typing import Any

from swift.callbacks import callbacks_map
from swift.rewards import ORM, orms

from cgm_ml import gemma4_patch
from cgm_ml.colocate_patch import apply, apply_exact_offload, wants_offload_first
from cgm_ml.contract.hf_callback import ContractCallback
from cgm_ml.rewards import TERMS, compute_term, format_alarm_from_env, reward_config_from_env
from cgm_ml.wandb_guard import block_media, safe_env

try:
    import wandb
except ImportError:  # without wandb nothing can be uploaded
    wandb = None

safe_env()
if wandb is not None:
    block_media(wandb)

# GRPO only: the rollout mixin pulls in vLLM, which an SFT process does not need
if wants_offload_first(sys.argv, os.environ):
    _rollout = importlib.import_module("swift.rlhf_trainers.rollout_mixin")
    apply(_rollout.RolloutTrainerMixin, _rollout)
    apply_exact_offload(_rollout.RolloutTrainerMixin, _rollout, environ=os.environ)

# Gemma 4 only: ms-swift 4.5.3's forward expects one image-feature tensor, transformers 5.16 gives a
# tuple per image (cgm_ml.gemma4_patch)
if gemma4_patch.wants_gemma4_patch(sys.argv):
    _torch = importlib.import_module("torch")
    _gemma4 = importlib.import_module("transformers.models.gemma4.modeling_gemma4")
    gemma4_patch.apply(_gemma4.Gemma4Model, _torch)

_CONFIG = reward_config_from_env()
_FORMAT_ALARM = format_alarm_from_env()


class _InspectionRecordTerm(ORM):
    term = ""

    def __call__(self, completions: list[str], **kwargs: Any) -> list[float]:  # noqa: ANN401
        values = compute_term(self.term, completions, kwargs["gold"], kwargs["setting"], _CONFIG)
        if self.term == "format":
            _FORMAT_ALARM.update(values)
        return values


for _term in TERMS:
    orms[f"cgm_{_term}"] = type(
        f"InspectionRecordReward_{_term}", (_InspectionRecordTerm,), {"term": _term}
    )

callbacks_map["cgm_contract"] = ContractCallback
