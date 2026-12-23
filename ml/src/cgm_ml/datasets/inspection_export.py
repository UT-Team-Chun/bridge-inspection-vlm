"""ms-swift rows of the inspection-record dataset (docs/paper/oes2027_plan.md, R-2 step 9).

A row holds ``messages`` (system + user, plus the assistant target for SFT), ``images``, and the
extra columns ``gold`` (``scoring.gold_to_json``) and ``setting`` read by the reward plugin, plus
``id`` (a salted hash), ``meta`` and ``target``: the reference output (the string an SFT row's
assistant message holds; None when the record has no finding) for judges and evaluation. The
model never sees ``target``: inference reads only ``messages`` and ``images``. The main setting
is PM. SFT rows get a deterministic context
dropout: the member line is dropped for 20% of rows (setting P, the member moves into the output),
otherwise the previous record is added for 30% of the rows that have one (setting PMR, with the
progression in the output). A target that breaks a hard guideline rule (``hard_rule_breaks``) is
never an SFT target; its record stays an evaluation and RL row.
"""

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from alg.core.inspection_record.members import MemberClass
from alg.core.inspection_record.schema import ParsedOutput, Progression, Setting, render_output
from alg.core.inspection_record.scoring import (
    GoldRecord,
    RecordScore,
    RewardConfig,
    gold_from_json,
    gold_to_json,
    score_record,
)
from alg.core.inspection_record.splits import salted_fraction
from alg.core.inspection_record.taxonomy import Material
from cgm_ml.prompts import PromptInput, build_messages, context_text

MEMBER_DROPOUT = 0.2
PREVIOUS_RECORD_RATE = 0.3
HARD_RULES: frozenset[str] = RewardConfig().hard_rules
_WITH_PREVIOUS = (Setting.PMR, Setting.PMRP)


@dataclass(frozen=True)
class DatasetRecord:
    """One photo with its gold labels and the context the model may be given."""

    record_id: str
    image: str
    damage_type: str
    degree: str
    secondary: tuple[str, ...] = ()
    finding: str | None = None
    member: str | None = None
    member_class: MemberClass | None = None
    material: Material | None = None
    previous_degree: str | None = None
    previous_note: str | None = None
    progression: Progression | None = None
    meta: dict[str, object] = field(default_factory=dict)


def has_previous(record: DatasetRecord) -> bool:
    """Return whether a previous record can be shown (its degree and progression are known)."""
    return record.previous_degree is not None and record.progression is not None


def sft_setting(record: DatasetRecord, salt: str) -> Setting:
    """Deterministic context dropout of an SFT row (P 20%, else PMR 30% when possible, else PM)."""
    if (
        record.member
        and salted_fraction(salt, "member_dropout", record.record_id) < MEMBER_DROPOUT
    ):
        return Setting.P
    if (
        has_previous(record)
        and salted_fraction(salt, "previous_record", record.record_id) < PREVIOUS_RECORD_RATE
    ):
        return Setting.PMR
    return Setting.PM


def prompt_input(record: DatasetRecord, setting: Setting) -> PromptInput:
    """Return what the prompt shows in this setting."""
    with_previous = setting in _WITH_PREVIOUS
    return PromptInput(
        member=record.member,
        material=record.material.value if record.material else None,
        previous_degree=record.previous_degree if with_previous else None,
        previous_note=record.previous_note if with_previous else None,
    )


def gold_record(record: DatasetRecord, setting: Setting) -> GoldRecord:
    """Gold record for the scorer, with the exact context text of the setting."""
    return GoldRecord(
        damage_type=record.damage_type,
        degree=record.degree,
        secondary=record.secondary,
        member_class=record.member_class,
        material=record.material,
        progression=record.progression if setting in _WITH_PREVIOUS else None,
        input_text=context_text(setting, prompt_input(record, setting)),
    )


def target_text(record: DatasetRecord, setting: Setting) -> str:
    """Render the SFT target: the gold output in the setting's key order."""
    if record.finding is None:
        msg = f"record {record.record_id} has no finding and cannot be an SFT target"
        raise ValueError(msg)
    output = ParsedOutput(
        finding=record.finding,
        damage_type=record.damage_type,
        degree=record.degree,
        secondary=record.secondary,
        member=record.member if setting is Setting.P else None,
        progression=record.progression if setting in _WITH_PREVIOUS else None,
    )
    return render_output(output, setting)


def build_row(record: DatasetRecord, setting: Setting, *, with_target: bool) -> dict[str, object]:
    """One ms-swift row; SFT rows carry the assistant target as the last message.

    Every row has the ``target`` column (None without a finding); an SFT row needs a finding.
    """
    messages: list[dict[str, str]] = build_messages(setting, prompt_input(record, setting))
    if with_target:
        messages.append({"role": "assistant", "content": target_text(record, setting)})
    return {
        "id": record.record_id,
        "messages": messages,
        "images": [record.image],
        "gold": gold_to_json(gold_record(record, setting)),
        "setting": setting.value,
        "target": None if record.finding is None else target_text(record, setting),
        "meta": record.meta,
    }


def verify_target(row: dict[str, object]) -> RecordScore:
    """Score an SFT row's target against its own gold (should be the maximum, 1.0)."""
    messages = row["messages"]
    assert isinstance(messages, list)
    return score_record(
        str(messages[-1]["content"]),
        gold_from_json(str(row["gold"])),
        Setting(str(row["setting"])),
    )


def hard_rule_breaks(score: RecordScore) -> tuple[str, ...]:
    """Return the hard guideline rules (G1-G5) a scored target breaks."""
    return tuple(rule for rule in score.violations if rule in HARD_RULES)


def summarize_scores(scores: Sequence[RecordScore]) -> dict[str, object]:
    """Distribution of SFT self-scores and why a target scores below 1.0."""
    totals = sorted(score.total for score in scores)
    reasons: Counter[str] = Counter()
    for score in scores:
        if not score.format_ok:
            reasons[f"format:{score.format_error.value if score.format_error else '?'}"] += 1
            continue
        reasons.update(f"check:{check}" for check, ok in score.checks.items() if not ok)
        reasons.update(f"rule:{rule}" for rule in score.violations)
        if score.r_len < 1.0:
            reasons["length"] += 1

    def quantile(q: float) -> float | None:
        if not totals:
            return None
        return round(totals[min(len(totals) - 1, math.floor(q * len(totals)))], 4)

    return {
        "rows": len(totals),
        "at_maximum": sum(1 for total in totals if total >= 1.0 - 1e-9),
        "min": quantile(0.0),
        "p01": quantile(0.01),
        "p05": quantile(0.05),
        "median": quantile(0.5),
        "mean": round(sum(totals) / len(totals), 4) if totals else None,
        "below_maximum_reasons": dict(reasons.most_common()),
    }
