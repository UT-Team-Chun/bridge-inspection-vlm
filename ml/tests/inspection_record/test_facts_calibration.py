"""Tests for the term-table calibration on gold findings (context, negation, qualifiers)."""

import pytest

from alg.core.inspection_record.consistency import ConsistencyContext, check_consistency
from alg.core.inspection_record.facts import extract_facts, mentions_type
from alg.core.inspection_record.members import MemberClass
from alg.core.inspection_record.schema import ParsedOutput

# --- term table ---


@pytest.mark.parametrize(
    ("finding", "expected"),
    [
        ("主桁にうき錆が見られる。", {"腐食"}),
        ("主桁に孔食が見られる。", {"腐食"}),
        ("主桁に塗膜割れが見られる。", {"亀裂"}),
        ("下横構に塗膜の剥離が見られる。", {"防食機能の劣化"}),
        ("伸縮装置に劣化が見られる。", {"変色・劣化"}),
        ("床版に漏水・遊離石灰、補修・補強材の損傷が見られる。", None),
    ],
)
def test_compound_terms(finding: str, expected: set[str] | None) -> None:
    types = extract_facts(finding).damage_types
    if expected is None:
        assert "補修・補強材の損傷" in types
    else:
        assert types == expected


# --- context rules ---


def test_generic_words_take_the_meaning_of_their_context() -> None:
    assert {"舗装の異常", "路面の凹凸", "ひびわれ"} <= extract_facts(
        "舗装にひびわれが見られる。"
    ).damage_types
    assert "舗装の異常" not in extract_facts("床版にひびわれが見られる。").damage_types
    assert "補修・補強材の損傷" in extract_facts("床版に繊維シートのうきが見られる。").damage_types
    assert "定着部の異常" in extract_facts("PC定着部にひびわれが見られる。").damage_types


# --- negation, qualifiers and member roles ---


@pytest.mark.parametrize(
    ("finding", "terms"),
    [
        ("防護柵にひびわれが見られる。遊離石灰は見られない。", ("ひびわれ",)),
        ("直下の床版に漏水等の損傷は確認されなかった。", ()),
        ("主桁に腐食が見られる。前回から腐食の進行は見られない。", ("腐食", "腐食")),
    ],
)
def test_negated_mentions_are_dropped(finding: str, terms: tuple[str, ...]) -> None:
    assert extract_facts(finding).damage_terms == terms


@pytest.mark.parametrize(
    ("finding", "qualifier"),
    [
        ("床版に遊離石灰(乾)を伴うひびわれが見られる。", "遊離石灰"),
        ("竪壁に遊離石灰の滲出を伴うひびわれが見られる。", "遊離石灰"),
        ("床版にひびわれから遊離石灰の析出が見られる。", "ひびわれ"),
        ("排水管に漏水による腐食が見られる。", "漏水"),
    ],
)
def test_qualifying_terms_are_marked(finding: str, qualifier: str) -> None:
    facts = extract_facts(finding)
    roles = dict(zip(facts.damage_terms, facts.accompanying, strict=True))
    assert roles[qualifier]
    assert sum(roles.values()) == 1


@pytest.mark.parametrize(
    ("finding", "classes"),
    [
        ("橋脚に伸縮装置からの漏水が見られる。", {MemberClass.PIER}),
        ("橋脚上の沓座モルタルにひびわれが見られる。", {MemberClass.BEARING}),
        ("主桁上フランジに腐食が見られる。", {MemberClass.MAIN_GIRDER}),
    ],
)
def test_source_and_location_members_are_not_the_subject(
    finding: str, classes: set[MemberClass]
) -> None:
    assert extract_facts(finding).member_classes == classes


def test_unnamed_types_and_no_damage_wording() -> None:
    assert mentions_type(extract_facts("木片の混入が見られる。"), "その他")
    assert extract_facts("変状なし。").says_no_damage


# --- consistency (C2) ---


def _c2(finding: str, damage_type: str, secondary: tuple[str, ...] = ()) -> bool:
    output = ParsedOutput(
        finding=finding, damage_type=damage_type, degree="e", secondary=secondary
    )
    return check_consistency(output, extract_facts(finding), ConsistencyContext())["C2"]


@pytest.mark.parametrize(
    ("finding", "damage_type", "secondary", "expected"),
    [
        ("床版に遊離石灰を伴うひびわれが見られる。", "ひびわれ", (), True),
        ("床版にひびわれと剥離が見られる。", "ひびわれ", (), False),
        ("袖擁壁にうきが見られる。", "その他", (), True),
        ("排水管に腐食、欠損が見られる。", "腐食", ("その他",), True),
        ("舗装にひびわれが見られる。", "舗装の異常", (), True),
    ],
)
def test_c2_exemptions(
    finding: str, damage_type: str, secondary: tuple[str, ...], expected: bool
) -> None:
    assert _c2(finding, damage_type, secondary) is expected
