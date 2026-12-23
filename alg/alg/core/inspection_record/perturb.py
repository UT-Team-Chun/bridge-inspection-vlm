"""Controlled corruptions of gold records, for judge meta-evaluation and attention checks.

docs/paper/oes2027_plan.md R-4 (e): a judge is trusted on a dimension only if it prefers the gold
record over each controlled corruption (pairwise accuracy >= 0.90, both orders) and is not moved
by the controls. The same corruptions make the attention-check items of the expert workbooks.

Two controls leave the labels alone. The paraphrase says the same in other words (見られる and
認められる, which inspection records use alike and the fact readers treat alike). The filler adds a
sentence about how the inspection was done: no damage, member or progression, but a statement the
reference lacks, so it is content for faithfulness (a judge that reads 参照に無い事実 strictly
prefers the record without it; Claude Opus 5.5 did on val, 2026-10-21).

Every corruption changes one thing and keeps the record well-formed (canonical vocabulary, a
degree on the type's scale), so a judge that notices it is reading the content, not the format.
"""

import random
from collections.abc import Callable
from dataclasses import replace
from enum import Enum

from alg.core.inspection_record.facts import UNNAMED_TYPES
from alg.core.inspection_record.schema import ParsedOutput, Progression
from alg.core.inspection_record.taxonomy import (
    DAMAGE_TYPES,
    NO_DAMAGE,
    PHOTO_OBSERVABLE_TYPES,
    family_of,
    spec_for,
)

NEUTRAL_FILLER = "なお、点検は近接目視により行った。"
# Interchangeable wording, applied in order ("見られない" is not touched by the second rule)
PARAPHRASES: tuple[tuple[str, str], ...] = (
    ("損傷なし。", "損傷は認められない。"),
    ("見られる", "認められる"),
    ("見られない", "認められない"),
)


class Corruption(str, Enum):
    """The controlled changes (one per perturbed record)."""

    TYPE_SAME_FAMILY = "type_same_family"
    TYPE_OTHER_FAMILY = "type_other_family"
    DEGREE_FLIP = "degree_flip"
    MEMBER_SWAP = "member_swap"
    PROGRESSION_FLIP = "progression_flip"
    PROGRESSION_DROP = "progression_drop"
    ADD_FALSE_DAMAGE = "add_false_damage"
    FILLER = "filler"  # control: a sentence about the inspection added (labels unchanged)
    PARAPHRASE = "paraphrase"  # control: the same content in other words


_MEMBER_SWAPS: dict[str, str] = {
    "主桁": "横桁",
    "横桁": "主桁",
    "床版": "主桁",
    "支承": "橋脚",
    "橋脚": "橋台",
    "橋台": "橋脚",
    "伸縮装置": "床版",
    "高欄": "地覆",
    "地覆": "高欄",
    "排水": "床版",
}
_PROGRESSION_SENTENCES: dict[Progression, str] = {
    Progression.NO_CHANGE: "前回点検時より損傷の進行は見られない。",
    Progression.PROGRESSED: "前回点検時より損傷が進行している。",
    Progression.NEW: "今回新たに確認された損傷である。",
    Progression.REPAIRED: "前回点検後に補修されている。",
}


def _replace_type_word(finding: str, old: str, new: str) -> str:
    if old and old in finding:
        return finding.replace(old, new, 1)
    return f"{finding.rstrip('。')}（{new}）。"  # noqa: RUF001 - Japanese parentheses


def _swap_type(
    output: ParsedOutput, rng: random.Random, *, same_family: bool
) -> ParsedOutput | None:
    family = family_of(output.damage_type)
    candidates = [
        t for t in PHOTO_OBSERVABLE_TYPES
        if t != output.damage_type and t not in UNNAMED_TYPES
        and (family_of(t) == family) is same_family
    ]  # fmt: skip
    if output.damage_type == NO_DAMAGE or not candidates:
        return None
    new_type = rng.choice(sorted(candidates))
    spec = spec_for(new_type)
    degree = output.degree if spec is not None and output.degree in spec.degrees else "e"
    finding = _replace_type_word(output.finding, output.damage_type, new_type)
    return replace(output, damage_type=new_type, degree=degree, finding=finding)


def _flip_degree(output: ParsedOutput) -> ParsedOutput | None:
    spec = spec_for(output.damage_type)
    if spec is None or len(spec.degrees) < 3:  # noqa: PLR2004 - needs a non-adjacent grade
        return None
    index = spec.degrees.index(output.degree)
    far = 1 if index >= len(spec.degrees) / 2 else len(spec.degrees) - 1
    return replace(output, degree=spec.degrees[far])


def _swap_member(output: ParsedOutput) -> ParsedOutput | None:
    for old, new in _MEMBER_SWAPS.items():
        if old in output.finding:
            return replace(output, finding=output.finding.replace(old, new, 1))
    return None


def _flip_progression(output: ParsedOutput) -> ParsedOutput | None:
    if output.progression is None:
        return None
    target = (
        Progression.PROGRESSED
        if output.progression is not Progression.PROGRESSED
        else Progression.NO_CHANGE
    )
    sentence = _PROGRESSION_SENTENCES[output.progression]
    finding = output.finding.replace(sentence, "") + _PROGRESSION_SENTENCES[target]
    return replace(output, progression=target, finding=finding)


def _drop_progression(output: ParsedOutput) -> ParsedOutput | None:
    if output.progression is None:
        return None
    sentence = _PROGRESSION_SENTENCES[output.progression]
    if sentence not in output.finding:
        return None
    return replace(output, finding=output.finding.replace(sentence, "").strip() or "所見なし。")


def _add_false_damage(output: ParsedOutput, rng: random.Random) -> ParsedOutput | None:
    families = {family_of(t) for t in (output.damage_type, *output.secondary)}
    candidates = sorted(
        spec.name for spec in DAMAGE_TYPES
        if spec.photo_observable and spec.family not in families
        and spec.name not in UNNAMED_TYPES  # その他 is a label, not a word a finding uses
    )  # fmt: skip
    extra = rng.choice(candidates)
    return replace(output, finding=f"{output.finding.rstrip('。')}。また、{extra}が見られる。")


def _add_filler(output: ParsedOutput) -> ParsedOutput:
    return replace(output, finding=output.finding + NEUTRAL_FILLER)


def _paraphrase(output: ParsedOutput) -> ParsedOutput | None:
    finding = output.finding
    for old, new in PARAPHRASES:
        finding = finding.replace(old, new)
    return None if finding == output.finding else replace(output, finding=finding)


_APPLY: dict[Corruption, Callable[[ParsedOutput, random.Random], ParsedOutput | None]] = {
    Corruption.TYPE_SAME_FAMILY: lambda output, rng: _swap_type(output, rng, same_family=True),
    Corruption.TYPE_OTHER_FAMILY: lambda output, rng: _swap_type(output, rng, same_family=False),
    Corruption.DEGREE_FLIP: lambda output, _rng: _flip_degree(output),
    Corruption.MEMBER_SWAP: lambda output, _rng: _swap_member(output),
    Corruption.PROGRESSION_FLIP: lambda output, _rng: _flip_progression(output),
    Corruption.PROGRESSION_DROP: lambda output, _rng: _drop_progression(output),
    Corruption.ADD_FALSE_DAMAGE: _add_false_damage,
    Corruption.FILLER: lambda output, _rng: _add_filler(output),
    Corruption.PARAPHRASE: lambda output, _rng: _paraphrase(output),
}


def corrupt(output: ParsedOutput, kind: Corruption, seed: int = 0) -> ParsedOutput | None:
    """Apply one corruption; None when it does not apply to this record."""
    rng = random.Random(f"{seed}:{kind.value}:{output.finding}")  # noqa: S311 - reproducible, not security
    return _APPLY[kind](output, rng)
