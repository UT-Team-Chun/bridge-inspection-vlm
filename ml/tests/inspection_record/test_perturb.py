"""Tests for the controlled corruptions used to meta-evaluate judges."""

import pytest

from alg.core.inspection_record.consistency import ConsistencyContext, check_consistency
from alg.core.inspection_record.facts import extract_facts
from alg.core.inspection_record.perturb import NEUTRAL_FILLER, Corruption, corrupt
from alg.core.inspection_record.schema import ParsedOutput, Progression
from alg.core.inspection_record.taxonomy import NO_DAMAGE, family_of, is_valid_degree

GOLD = ParsedOutput(
    finding="主桁に板厚減少を伴う腐食が見られる。", damage_type="腐食", degree="d", secondary=()
)
GOLD_PMR = ParsedOutput(
    finding="主桁に腐食が見られる。前回点検時より損傷の進行は見られない。",
    damage_type="腐食",
    degree="c",
    secondary=(),
    progression=Progression.NO_CHANGE,
)


def test_type_swaps_keep_valid_records() -> None:
    same = corrupt(GOLD, Corruption.TYPE_SAME_FAMILY)
    assert same is not None
    assert same.damage_type == "防食機能の劣化"
    assert family_of(same.damage_type) == family_of(GOLD.damage_type)
    assert is_valid_degree(same.damage_type, same.degree)
    assert "防食機能の劣化" in same.finding
    other = corrupt(GOLD, Corruption.TYPE_OTHER_FAMILY, seed=3)
    assert other is not None
    assert family_of(other.damage_type) != family_of(GOLD.damage_type)
    assert is_valid_degree(other.damage_type, other.degree)


def test_type_swap_appends_when_the_type_word_is_missing() -> None:
    plain = ParsedOutput(
        finding="主桁に錆が見られる。", damage_type="腐食", degree="c", secondary=()
    )
    swapped = corrupt(plain, Corruption.TYPE_SAME_FAMILY)
    assert swapped is not None
    assert swapped.finding.endswith("（防食機能の劣化）。")  # noqa: RUF001


def test_degree_flip_moves_far_and_never_to_a() -> None:
    flipped = corrupt(GOLD, Corruption.DEGREE_FLIP)
    assert flipped is not None
    assert flipped.degree == "b"
    low = corrupt(ParsedOutput(GOLD.finding, "腐食", "b", ()), Corruption.DEGREE_FLIP)
    assert low is not None
    assert low.degree == "e"
    assert corrupt(ParsedOutput("うき。", "うき", "e", ()), Corruption.DEGREE_FLIP) is None


def test_member_swap() -> None:
    swapped = corrupt(GOLD, Corruption.MEMBER_SWAP)
    assert swapped is not None
    assert swapped.finding.startswith("横桁")
    assert corrupt(ParsedOutput("腐食。", "腐食", "c", ()), Corruption.MEMBER_SWAP) is None


def test_progression_flip_and_drop() -> None:
    flipped = corrupt(GOLD_PMR, Corruption.PROGRESSION_FLIP)
    assert flipped is not None
    assert flipped.progression is Progression.PROGRESSED
    assert extract_facts(flipped.finding).progression is Progression.PROGRESSED
    dropped = corrupt(GOLD_PMR, Corruption.PROGRESSION_DROP)
    assert dropped is not None
    assert extract_facts(dropped.finding).progression is None
    assert corrupt(GOLD, Corruption.PROGRESSION_FLIP) is None
    assert corrupt(GOLD, Corruption.PROGRESSION_DROP) is None
    unlabeled = ParsedOutput("主桁に腐食。", "腐食", "c", (), progression=Progression.NEW)
    assert corrupt(unlabeled, Corruption.PROGRESSION_DROP) is None
    progressed = ParsedOutput(
        "前回点検時より損傷が進行している。", "腐食", "d", (), progression=Progression.PROGRESSED
    )
    back = corrupt(progressed, Corruption.PROGRESSION_FLIP)
    assert back is not None
    assert back.progression is Progression.NO_CHANGE
    emptied = ParsedOutput(
        "前回点検時より損傷の進行は見られない。",
        "腐食",
        "c",
        (),
        progression=Progression.NO_CHANGE,
    )
    blank = corrupt(emptied, Corruption.PROGRESSION_DROP)
    assert blank is not None
    assert blank.finding == "所見なし。"


def test_false_damage_breaks_text_label_consistency() -> None:
    added = corrupt(GOLD, Corruption.ADD_FALSE_DAMAGE, seed=1)
    assert added is not None
    assert added.damage_type == GOLD.damage_type
    checks = check_consistency(added, extract_facts(added.finding), ConsistencyContext())
    assert not checks["C2"]


def test_filler_changes_nothing_but_the_text_and_is_deterministic() -> None:
    filled = corrupt(GOLD, Corruption.FILLER)
    assert filled is not None
    assert filled.finding == GOLD.finding + NEUTRAL_FILLER
    assert (filled.damage_type, filled.degree) == (GOLD.damage_type, GOLD.degree)
    assert corrupt(GOLD, Corruption.TYPE_OTHER_FAMILY, seed=5) == corrupt(
        GOLD, Corruption.TYPE_OTHER_FAMILY, seed=5
    )


def test_paraphrase_rewords_without_changing_what_the_finding_says() -> None:
    reworded = corrupt(GOLD_PMR, Corruption.PARAPHRASE)
    assert reworded is not None
    assert reworded.finding == "主桁に腐食が認められる。前回点検時より損傷の進行は認められない。"
    assert reworded.progression is GOLD_PMR.progression
    assert reworded.degree == GOLD_PMR.degree
    assert extract_facts(reworded.finding) == extract_facts(GOLD_PMR.finding)
    none = ParsedOutput(finding="損傷なし。", damage_type=NO_DAMAGE, degree="a", secondary=())
    reworded_none = corrupt(none, Corruption.PARAPHRASE)
    assert reworded_none is not None
    assert reworded_none.finding == "損傷は認められない。"
    assert extract_facts(reworded_none.finding) == extract_facts(none.finding)
    other = ParsedOutput(finding="主桁に腐食あり。", damage_type="腐食", degree="c", secondary=())
    assert corrupt(other, Corruption.PARAPHRASE) is None  # nothing to reword


@pytest.mark.parametrize("kind", [Corruption.TYPE_SAME_FAMILY, Corruption.TYPE_OTHER_FAMILY])
def test_no_damage_records_have_no_type_swap(kind: Corruption) -> None:
    none = ParsedOutput("損傷なし。", NO_DAMAGE, "a", ())
    assert corrupt(none, kind) is None
    lonely = ParsedOutput("ゆるみ。", "ゆるみ・脱落", "c", ())
    if kind is Corruption.TYPE_SAME_FAMILY:
        assert corrupt(lonely, kind) is None


def test_the_catch_all_type_is_never_written_into_a_finding() -> None:
    for seed in range(40):
        for kind in (Corruption.TYPE_OTHER_FAMILY, Corruption.ADD_FALSE_DAMAGE):
            out = corrupt(GOLD, kind, seed=seed)
            assert out is not None
            assert out.damage_type != "その他"
            assert "その他" not in out.finding
