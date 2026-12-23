"""Label-quality filter for the gold inspection records (docs/paper/oes2027_plan.md, R-2 step 5).

Decisions (2026-10-09):

- a row is dropped when its labels break G1 (degree missing or off the type's scale), G3 (type
  incompatible with the member material) or G4 (type incompatible with the member class);
- no damage always carries degree a (G2): a no-damage row with a blank degree is relabelled, not
  dropped;
- a photo shot more than 400 days outside the inspection window is dropped; closer ones are
  flagged;
- whole bridges can be excluded (one bridge records an inspection year of 2027).

Damage rows without a usable finding are kept for their labels (RL pool, structured evaluation);
the exporter leaves them out of the SFT targets.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from enum import Enum

from alg.core.inspection_record.guideline import TYPE_MEMBER_CLASSES
from alg.core.inspection_record.members import MemberClass
from alg.core.inspection_record.schema import DEGREES, MAX_SECONDARY, Progression
from alg.core.inspection_record.taxonomy import (
    NO_DAMAGE,
    NO_DAMAGE_DEGREE,
    PHOTO_OBSERVABLE_TYPES,
    Material,
    canonical_type,
    is_valid_degree,
    material_compatible,
)

MAX_DAYS_OUTSIDE_WINDOW = 400
NEAR_WINDOW_DAYS = 30


class DropReason(str, Enum):
    """Why a gold row is left out of the dataset."""

    NO_DAMAGE_TYPE = "no_damage_type"
    EXCLUDED_BRIDGE = "excluded_bridge"
    SHOT_DATE = "shot_date_far_outside_window"
    G1 = "G1_degree"
    G3 = "G3_material"
    G4 = "G4_member_class"


class WindowFlag(str, Enum):
    """Where the shooting date lies relative to the inspection window."""

    IN_WINDOW = "in_window"
    NEAR = "within_30_days"
    OUTSIDE = "outside_window"
    NO_DATE = "no_date"


@dataclass(frozen=True)
class LabelInput:
    """What the filter needs to know about one gold row."""

    damage_type: str | None
    degree: str
    material: Material | None = None
    member_class: MemberClass | None = None
    shot_date: date | None = None
    window: tuple[date, date] | None = None
    excluded_bridge: bool = False


@dataclass(frozen=True)
class LabelQuality:
    """Filter result: keep or drop (with every reason), the label degree and the date flag."""

    keep: bool
    reasons: tuple[DropReason, ...]
    label_degree: str | None
    window_flag: WindowFlag
    days_outside_window: int | None


def days_outside_window(shot: date, start: date, end: date) -> int:
    """Days between the shooting date and the inspection window (0 inside it)."""
    if shot < start:
        return (start - shot).days
    if shot > end:
        return (shot - end).days
    return 0


def _window_flag(item: LabelInput) -> tuple[WindowFlag, int | None]:
    if item.shot_date is None or item.window is None:
        return WindowFlag.NO_DATE, None
    days = days_outside_window(item.shot_date, *item.window)
    if days == 0:
        return WindowFlag.IN_WINDOW, days
    if days <= NEAR_WINDOW_DAYS:
        return WindowFlag.NEAR, days
    return WindowFlag.OUTSIDE, days


def _rule_reasons(item: LabelInput, damage_type: str) -> list[DropReason]:
    reasons: list[DropReason] = []
    if not is_valid_degree(damage_type, item.degree):
        reasons.append(DropReason.G1)
    if item.material is not None and not material_compatible(damage_type, item.material):
        reasons.append(DropReason.G3)
    allowed = TYPE_MEMBER_CLASSES.get(damage_type)
    if allowed is not None and item.member_class is not None and item.member_class not in allowed:
        reasons.append(DropReason.G4)
    return reasons


def label_quality(item: LabelInput) -> LabelQuality:
    """Decide whether a gold row is kept, and its training degree (a for no damage)."""
    reasons: list[DropReason] = []
    if item.excluded_bridge:
        reasons.append(DropReason.EXCLUDED_BRIDGE)
    flag, days = _window_flag(item)
    if days is not None and days > MAX_DAYS_OUTSIDE_WINDOW:
        reasons.append(DropReason.SHOT_DATE)
    label_degree: str | None = None
    if item.damage_type is None:
        reasons.append(DropReason.NO_DAMAGE_TYPE)
    elif item.damage_type == NO_DAMAGE:
        label_degree = NO_DAMAGE_DEGREE
    else:
        rule_reasons = _rule_reasons(item, item.damage_type)
        reasons.extend(rule_reasons)
        if DropReason.G1 not in rule_reasons:
            label_degree = item.degree
    return LabelQuality(
        keep=not reasons,
        reasons=tuple(reasons),
        label_degree=label_degree,
        window_flag=flag,
        days_outside_window=days,
    )


def secondary_types(
    code_lines: Iterable[tuple[str, str]],
    primary: str,
    extra_types: Iterable[str] = (),
) -> tuple[str, ...]:
    """Secondary damage types of a gold record.

    The canonical, photo-observable types of the note's code lines (any degree but a), then the
    extra types (other damage rows of the same photo), in order of appearance, without the
    primary type and without no damage, at most MAX_SECONDARY. A no-damage record has none.
    """
    if primary == NO_DAMAGE:
        return ()
    coded = [canonical_type(code) for code, degree in code_lines if degree != NO_DAMAGE_DEGREE]
    found: list[str] = []
    for damage_type in (*coded, *extra_types):
        if (
            damage_type is None
            or damage_type == primary
            or damage_type not in PHOTO_OBSERVABLE_TYPES
            or damage_type in found
        ):
            continue
        found.append(damage_type)
    return tuple(found[:MAX_SECONDARY])


def progression_from_degrees(previous: str, current: str) -> Progression | None:
    """Progression implied by the degree change, for records whose note states none.

    a -> damage is new, a higher degree progressed, a lower one (damage gone included) repaired,
    the same degree no change. None when either degree is missing.
    """
    if previous not in DEGREES or current not in DEGREES:
        return None
    if previous == NO_DAMAGE_DEGREE and current != NO_DAMAGE_DEGREE:
        return Progression.NEW
    if current > previous:
        return Progression.PROGRESSED
    if current < previous:
        return Progression.REPAIRED
    return Progression.NO_CHANGE
