"""Inspection-manual rules checked on a parsed output (R_guide, rule-violation metrics).

Rule ids follow docs/paper/oes2027_plan.md (R-3):

- G1 the degree lies on the predicted type's scale
- G2 no damage if and only if degree a
- G3 the predicted type is compatible with the member material (when the material is known)
- G4 the predicted type is compatible with the member class (when the class is known)
- G5 wording in the finding implies a degree range for the predicted type

The format gate already guarantees canonical, distinct secondary types (the plan's G7).
Which rules count as hard is a reward setting: a rule becomes hard only if the gold records
break it in under 0.5% of training rows.
"""

from dataclasses import dataclass

from alg.core.inspection_record.facts import FindingFacts
from alg.core.inspection_record.members import MemberClass
from alg.core.inspection_record.schema import ParsedOutput
from alg.core.inspection_record.taxonomy import (
    NO_DAMAGE,
    NO_DAMAGE_DEGREE,
    Material,
    is_valid_degree,
    material_compatible,
)

# Member-class restrictions (G4), validated on the 2024-25 gold records: each entry is broken by
# at most 0.13% of its rows. 遊間の異常 was dropped (205 of 286 gold rows sit on girders, bearings
# or stringers, not on expansion joints).
TYPE_MEMBER_CLASSES: dict[str, frozenset[MemberClass]] = {
    "床版ひびわれ": frozenset({MemberClass.DECK}),
    "洗掘": frozenset({MemberClass.FOUNDATION, MemberClass.ABUTMENT, MemberClass.PIER}),
    "支承部の機能障害": frozenset({MemberClass.BEARING}),
    "舗装の異常": frozenset({MemberClass.ROADWAY}),
}

# (cue term in the finding, predicted type) -> degrees the type must then take (G5).
CUE_DEGREES: dict[tuple[str, str], frozenset[str]] = {
    ("鉄筋露出", "剥離・鉄筋露出"): frozenset({"d", "e"}),
    ("鉄筋が露出", "剥離・鉄筋露出"): frozenset({"d", "e"}),
    ("露筋", "剥離・鉄筋露出"): frozenset({"d", "e"}),
    ("板厚減少", "腐食"): frozenset({"d", "e"}),
    ("錆汁", "漏水・遊離石灰"): frozenset({"e"}),
}

ALL_RULES: frozenset[str] = frozenset({"G1", "G2", "G3", "G4", "G5"})


@dataclass(frozen=True)
class RuleContext:
    """Inputs the rules may use besides the output itself."""

    material: Material | None = None
    member_class: MemberClass | None = None


def check_rules(output: ParsedOutput, facts: FindingFacts, context: RuleContext) -> list[str]:
    """Return the ids of the rules the output violates, in G1..G5 order."""
    violations: list[str] = []
    damage_type, degree = output.damage_type, output.degree
    if damage_type != NO_DAMAGE and not is_valid_degree(damage_type, degree):
        violations.append("G1")
    if (damage_type == NO_DAMAGE) != (degree == NO_DAMAGE_DEGREE):
        violations.append("G2")
    if context.material is not None and not material_compatible(damage_type, context.material):
        violations.append("G3")
    allowed_classes = TYPE_MEMBER_CLASSES.get(damage_type)
    if (
        context.member_class is not None
        and allowed_classes is not None
        and context.member_class not in allowed_classes
    ):
        violations.append("G4")
    for (cue, cue_type), degrees in CUE_DEGREES.items():
        if cue_type == damage_type and cue in facts.damage_terms and degree not in degrees:
            violations.append("G5")
            break
    return violations
