"""Reward terms for GRPO, computed with the shared scorer (reward = metric).

ms-swift sums the registered reward functions. We register one function per term and let each
return its already-weighted value, so the sum equals ``score_record(...).total`` exactly for any
``--reward_weights`` of all ones, and every term is logged separately (useful to spot reward
hacking). Framework-free so it can be tested on the Mac; ``swift_plugin.py`` only wraps it.

ms-swift decodes every completion with the template's response prefix in front: with thinking
off, the empty thinking block that already ends the prompt (``Template.decode_generate_ids``):
Qwen's ``<think>\n\n</think>\n\n``, Gemma 4's ``<|channel>thought\n<channel|>``. ``model_text``
removes it, so the scorer sees what the model wrote, as in batch inference.

Presets select the reward variant of an ablation run (docs/paper/oes2027_plan.md, R-3):

- ``A``: format + type + symmetric degree
- ``B``: A + asymmetric degree + safety penalty
- ``C``: B + manual-rule term
- ``full``: C + text-label consistency + length

``FormatAlarm`` stops a run in which no completion has passed the format gate after
``CGM_FORMAT_ALARM`` completions (default 256, two steps of 16 prompts x 8; 0 turns it off, e.g.
for RL from a base model).
"""

import os
from collections.abc import Sequence
from dataclasses import replace
from functools import lru_cache

from alg.core.inspection_record.schema import Setting
from alg.core.inspection_record.scoring import (
    RecordScore,
    RewardConfig,
    gold_from_json,
    score_record,
)

TERMS: tuple[str, ...] = ("format", "type", "deg", "safe", "guide", "cons", "len")
PRESET_ENV = "CGM_REWARD_PRESET"
NON_THINKING_PREFIX = "<think>\n\n</think>\n\n"  # the qwen3_8 template's, with thinking off
GEMMA4_NON_THINKING_PREFIX = "<|channel>thought\n<channel|>"  # the gemma4 template's, thinking off
NON_THINKING_PREFIXES = (NON_THINKING_PREFIX, GEMMA4_NON_THINKING_PREFIX)
FORMAT_ALARM_ENV = "CGM_FORMAT_ALARM"
FORMAT_ALARM_DEFAULT = 256

_FULL = RewardConfig()
PRESETS: dict[str, RewardConfig] = {
    "full": _FULL,
    "C": replace(_FULL, w_cons=0.0, w_len=0.0),
    "B": replace(_FULL, w_guide=0.0, w_cons=0.0, w_len=0.0),
    "A": replace(
        _FULL, w_safe=0.0, w_guide=0.0, w_cons=0.0, w_len=0.0, lambda_under=1.0, lambda_over=1.0
    ),
}


def reward_config_from_env(environ: dict[str, str] | None = None) -> RewardConfig:
    """Return the preset named by CGM_REWARD_PRESET (default ``full``)."""
    env = os.environ if environ is None else environ
    name = env.get(PRESET_ENV, "full")
    if name not in PRESETS:
        msg = f"unknown {PRESET_ENV}={name!r}; choose one of {sorted(PRESETS)}"
        raise ValueError(msg)
    return PRESETS[name]


def weighted_terms(score: RecordScore, config: RewardConfig) -> dict[str, float]:
    """Split a record score into weighted terms that sum to ``score.total``."""
    if not score.format_ok:
        return {"format": score.total, **dict.fromkeys(TERMS[1:], 0.0)}
    return {
        "format": 0.0,
        "type": config.w_type * score.r_type,
        "deg": config.w_deg * score.r_deg,
        "safe": config.w_safe * score.p_safe,
        "guide": config.w_guide * score.r_guide,
        "cons": config.w_cons * score.r_cons,
        "len": config.w_len * score.r_len,
    }


def model_text(completion: str) -> str:
    """The completion without the response prefix ms-swift's decode puts in front.

    Only one such prefix goes: a thinking block the model writes itself still fails the format gate.
    """
    for prefix in NON_THINKING_PREFIXES:
        if completion.startswith(prefix):
            return completion[len(prefix) :]
    return completion


class FormatAlarm:
    """Stops a run in which no completion has passed the format gate yet.

    From an SFT model that is a fault in the pipeline (a decode prefix, a parser change), not a
    policy to train: every reward is -1, every advantage 0, and the job spends its walltime
    learning nothing, as E13's first run did (job 3517722).
    """

    def __init__(self, limit: int = FORMAT_ALARM_DEFAULT) -> None:
        self.limit = limit
        self.seen = 0
        self.passed = 0

    def update(self, format_terms: Sequence[float]) -> None:
        """Count one batch of ``format`` terms (0 passed, -1 failed); raise if none passed yet."""
        self.seen += len(format_terms)
        self.passed += sum(1 for value in format_terms if value == 0.0)
        if self.limit and not self.passed and self.seen >= self.limit:
            msg = (
                f"none of the first {self.seen} completions passed the format gate: check the "
                f"text the reward receives ({FORMAT_ALARM_ENV}=0 turns this check off)"
            )
            raise RuntimeError(msg)


def format_alarm_from_env(environ: dict[str, str] | None = None) -> FormatAlarm:
    """The alarm with the limit from CGM_FORMAT_ALARM (default 256 completions; 0 is off)."""
    env = os.environ if environ is None else environ
    return FormatAlarm(int(env.get(FORMAT_ALARM_ENV, FORMAT_ALARM_DEFAULT)))


@lru_cache(maxsize=8192)
def _score(completion: str, gold_json: str, setting: str, config: RewardConfig) -> RecordScore:
    return score_record(completion, gold_from_json(gold_json), Setting(setting), config)


def compute_term(
    term: str,
    completions: Sequence[str],
    golds: Sequence[str],
    settings: Sequence[str],
    config: RewardConfig,
) -> list[float]:
    """Weighted value of one reward term for each completion (gold rows are JSON strings)."""
    if term not in TERMS:
        msg = f"unknown reward term {term!r}"
        raise ValueError(msg)
    return [
        weighted_terms(_score(model_text(completion), gold, setting, config), config)[term]
        for completion, gold, setting in zip(completions, golds, settings, strict=True)
    ]
