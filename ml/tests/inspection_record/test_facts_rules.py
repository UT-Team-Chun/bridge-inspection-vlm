"""Tests for fact extraction, member classes, manual rules and consistency checks."""

import pytest

from alg.core.inspection_record.consistency import ConsistencyContext, check_consistency
from alg.core.inspection_record.facts import extract_facts, mentions_type
from alg.core.inspection_record.guideline import RuleContext, check_rules
from alg.core.inspection_record.members import MemberClass, member_class_of
from alg.core.inspection_record.schema import ParsedOutput, Progression
from alg.core.inspection_record.taxonomy import NO_DAMAGE, Material

# --- members ---


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("主桁", MemberClass.MAIN_GIRDER),
        ("床版（張出部）", MemberClass.DECK),  # noqa: RUF001 (full-width input on purpose)
        ("支承本体", MemberClass.BEARING),
        ("排水ます", MemberClass.DRAINAGE),
        ("橋脚柱部", MemberClass.PIER),
        ("その他", None),
    ],
)
def test_member_class_of(name: str, expected: MemberClass | None) -> None:
    assert member_class_of(name) is expected


# --- facts ---


def test_longest_match_masks_shorter_terms() -> None:
    facts = extract_facts("錆汁を伴う漏水が見られる。")
    assert facts.damage_terms == ("錆汁", "漏水")
    assert "腐食" not in facts.damage_types
    assert facts.damage_types == {"漏水・遊離石灰", "漏水・滞水"}


def test_repeated_terms_are_all_counted() -> None:
    facts = extract_facts("腐食と腐食")
    assert facts.damage_terms == ("腐食", "腐食")


def test_facts_members_numbers_and_no_damage() -> None:
    facts = extract_facts("主桁下フランジに幅０．３mmのひびわれ。損傷は見られない")  # noqa: RUF001 (full-width input on purpose)
    assert facts.member_classes == {MemberClass.MAIN_GIRDER}
    assert facts.numbers == {"0.3"}
    assert facts.says_no_damage


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("前回点検時より損傷の進行は見られない。", Progression.NO_CHANGE),
        ("損傷は進行していない。", Progression.NO_CHANGE),
        ("前回点検時から進行なし。", Progression.NO_CHANGE),
        ("補修箇所に再劣化が見られる。", Progression.PROGRESSED),
        ("前回より腐食が進行している。", Progression.PROGRESSED),
        ("新たにひびわれが発生している。", Progression.NEW),
        ("補修されている。", Progression.REPAIRED),
        ("主桁に腐食が見られる。", None),
    ],
)
def test_progression_cues(text: str, expected: Progression | None) -> None:
    assert extract_facts(text).progression is expected


def test_mentions_type() -> None:
    assert mentions_type(extract_facts("腐食が見られる。"), "腐食")
    assert not mentions_type(extract_facts("腐食が見られる。"), "亀裂")
    assert mentions_type(extract_facts("損傷なし。"), NO_DAMAGE)
    assert mentions_type(extract_facts("主桁。"), NO_DAMAGE)
    assert not mentions_type(extract_facts("腐食が見られる。"), NO_DAMAGE)


# --- guideline rules ---


def _out(damage_type: str, degree: str, finding: str = "所見。") -> ParsedOutput:
    return ParsedOutput(finding=finding, damage_type=damage_type, degree=degree, secondary=())


def _rules(output: ParsedOutput, context: RuleContext | None = None) -> list[str]:
    return check_rules(output, extract_facts(output.finding), context or RuleContext())


def test_clean_output_violates_nothing() -> None:
    assert _rules(_out("腐食", "c")) == []


def test_g1_off_scale_and_g2_no_damage_degree() -> None:
    assert _rules(_out("亀裂", "b")) == ["G1"]
    assert _rules(_out(NO_DAMAGE, "c")) == ["G2"]
    assert _rules(_out("腐食", "a")) == ["G2"]


def test_g3_material_and_g4_member_class() -> None:
    steel_crack = _out("ひびわれ", "c")
    assert _rules(steel_crack, RuleContext(material=Material.STEEL)) == ["G3"]
    deck_crack_on_girder = _out("床版ひびわれ", "c")
    assert _rules(deck_crack_on_girder, RuleContext(member_class=MemberClass.MAIN_GIRDER)) == [
        "G4"
    ]
    assert _rules(deck_crack_on_girder, RuleContext(member_class=MemberClass.DECK)) == []


def test_g5_cue_implies_degree() -> None:
    assert _rules(_out("剥離・鉄筋露出", "c", "鉄筋露出が見られる。")) == ["G5"]
    assert _rules(_out("剥離・鉄筋露出", "d", "鉄筋露出が見られる。")) == []
    assert _rules(_out("腐食", "c", "板厚減少を伴う腐食。")) == ["G5"]


# --- consistency checks ---


def _checks(output: ParsedOutput, context: ConsistencyContext | None = None) -> dict[str, bool]:
    return check_consistency(
        output, extract_facts(output.finding), context or ConsistencyContext()
    )


def test_consistent_finding_passes_all_checks() -> None:
    output = _out("腐食", "c", "主桁に腐食が見られる。")
    checks = _checks(output, ConsistencyContext(member_class=MemberClass.MAIN_GIRDER))
    assert checks == {
        "C1": True,
        "C2": True,
        "C3": True,
        "C5": True,
        "H1": True,
        "H2": True,
        "H3": True,
    }


def test_c1_family_mention_counts_and_c2_flags_unlabelled_types() -> None:
    family_only = _out("床版ひびわれ", "c", "床版にひびわれが見られる。")
    assert _checks(family_only)["C1"]
    unlabelled = _out("腐食", "c", "腐食とうきが見られる。")
    checks = _checks(unlabelled)
    assert checks["C1"]
    assert not checks["C2"]
    secondary_ok = ParsedOutput(
        finding="腐食とうきが見られる。", damage_type="腐食", degree="c", secondary=("うき",)
    )
    assert _checks(secondary_ok)["C2"]


def test_no_damage_output_must_not_name_damage() -> None:
    assert _checks(_out(NO_DAMAGE, "a", "損傷なし。"))["C2"]
    named = _checks(_out(NO_DAMAGE, "a", "腐食が見られる。"))
    assert not named["C2"]
    assert not named["C1"]
    assert not _checks(_out("腐食", "c", "損傷なし。"))["C1"]


def test_c3_member_c4_progression_c5_numbers() -> None:
    wrong_member = _out("腐食", "c", "横桁に腐食が見られる。")
    assert not _checks(wrong_member, ConsistencyContext(member_class=MemberClass.MAIN_GIRDER))[
        "C3"
    ]
    progressed = ParsedOutput(
        finding="腐食が進行している。",
        damage_type="腐食",
        degree="d",
        secondary=(),
        progression=Progression.NO_CHANGE,
    )
    assert not _checks(progressed, ConsistencyContext(check_progression=True))["C4"]
    numbers = _out("ひびわれ", "c", "幅0.3mmのひびわれ。")
    assert not _checks(numbers)["C5"]
    assert _checks(numbers, ConsistencyContext(input_numbers=frozenset({"0.3"})))["C5"]


def test_anti_gaming_checks() -> None:
    stuffed = _out("腐食", "c", "腐食、ひびわれ、うき、洗掘、遊間が見られる。")
    assert not _checks(stuffed)["H1"]
    assert not _checks(_out("腐食", "c", "腐食あり"))["H2"]
    repeated = _out("腐食", "c", "腐食腐食腐食腐食腐食腐食腐食腐食。")
    assert not _checks(repeated)["H3"]
    assert _checks(_out("腐食", "c", "腐食。"))["H3"]
