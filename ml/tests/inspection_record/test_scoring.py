"""Tests for the reward = metric scorer."""

import json

import pytest

from alg.core.inspection_record.members import MemberClass
from alg.core.inspection_record.schema import FormatError, ParsedOutput, Progression, Setting
from alg.core.inspection_record.scoring import (
    FORMAT_FAILURE_REWARD,
    GoldRecord,
    RewardConfig,
    degree_reward,
    gold_from_json,
    gold_to_json,
    length_reward,
    score_record,
    type_reward,
)
from alg.core.inspection_record.taxonomy import NO_DAMAGE, Material


def _completion(
    damage_type: str, degree: str, finding: str, secondary: list[str] | None = None
) -> str:
    return json.dumps(
        {
            "finding": finding,
            "damage_type": damage_type,
            "degree": degree,
            "secondary": secondary or [],
        },
        ensure_ascii=False,
    )


GOLD_CORROSION_D = GoldRecord(
    damage_type="腐食",
    degree="d",
    member_class=MemberClass.MAIN_GIRDER,
    material=Material.STEEL,
    input_text="部材: 主桁（鋼）",  # noqa: RUF001 (full-width input on purpose)
)


def test_perfect_answer_scores_one() -> None:
    score = score_record(
        _completion("腐食", "d", "主桁に板厚減少を伴う腐食が見られる。"),
        GOLD_CORROSION_D,
        Setting.PM,
    )
    assert score.format_ok
    assert score.total == pytest.approx(1.0)
    assert score.type_exact
    assert score.degree_exact
    assert score.severe_gold
    assert not score.undercall
    assert score.violations == ()
    assert score.severity_error == pytest.approx(0.0)


def test_format_failure_is_minus_one_and_keeps_gold_facts() -> None:
    score = score_record("腐食 d", GOLD_CORROSION_D, Setting.PM)
    assert score.total == FORMAT_FAILURE_REWARD
    assert not score.format_ok
    assert score.format_error is FormatError.NOT_JSON
    assert score.severe_gold


def test_missed_severe_damage_is_an_undercall() -> None:
    score = score_record(_completion(NO_DAMAGE, "a", "損傷なし。"), GOLD_CORROSION_D, Setting.PM)
    assert score.r_type == 0.0
    assert score.r_deg == 0.0
    assert score.p_safe == -1.0
    assert score.undercall
    assert score.missed_damage
    assert score.severity_error is None
    assert score.total == pytest.approx(0.35 * 0 + 0.35 * 0 - 0.30 + 0.10 + 0.15 + 0.05)


def test_false_alarm_on_no_damage_gold() -> None:
    gold = GoldRecord(damage_type=NO_DAMAGE, degree="a")
    score = score_record(_completion("腐食", "c", "腐食が見られる。"), gold, Setting.PM)
    assert score.false_alarm
    assert score.r_type == 0.0
    assert score.r_deg == pytest.approx(0.5)
    assert not score.undercall
    assert score.severity_error == pytest.approx(0.5)


def test_same_family_gets_partial_type_credit() -> None:
    score = score_record(
        _completion("防食機能の劣化", "d", "塗装の劣化が見られる。"), GOLD_CORROSION_D, Setting.PM
    )
    assert score.r_type == pytest.approx(0.5)
    assert score.family_match
    assert not score.type_exact


def test_off_scale_degree_falls_back_to_letter_position_and_breaks_g1() -> None:
    gold = GoldRecord(damage_type="亀裂", degree="c")
    score = score_record(_completion("亀裂", "b", "亀裂が見られる。"), gold, Setting.PM)
    assert score.violations == ("G1",)
    assert score.r_guide == 0.0
    assert score.r_deg == pytest.approx(0.5)


def test_member_rule_is_hard_by_default_and_can_be_softened() -> None:
    gold = GoldRecord(damage_type="床版ひびわれ", degree="c", member_class=MemberClass.MAIN_GIRDER)
    completion = _completion("床版ひびわれ", "c", "ひびわれが見られる。")
    score = score_record(completion, gold, Setting.PM)
    assert score.violations == ("G4",)
    assert score.r_guide == 0.0
    soft = RewardConfig(hard_rules=frozenset({"G1"}))
    assert score_record(completion, gold, Setting.PM, soft).r_guide == 1.0


def test_progression_check_applies_in_pmr_setting() -> None:
    gold = GoldRecord(damage_type="腐食", degree="c")
    completion = json.dumps(
        {
            "finding": "腐食が進行している。",
            "damage_type": "腐食",
            "degree": "c",
            "secondary": [],
            "progression": "no_change",
        },
        ensure_ascii=False,
    )
    score = score_record(completion, gold, Setting.PMR)
    assert score.checks["C4"] is False


# --- component functions ---


def test_type_reward() -> None:
    assert type_reward(NO_DAMAGE, NO_DAMAGE) == 1.0
    assert type_reward(NO_DAMAGE, "腐食") == 0.0
    assert type_reward("腐食", NO_DAMAGE) == 0.0
    assert type_reward("腐食", "ひびわれ") == 0.0


@pytest.mark.parametrize(
    ("gold_degree", "pred_degree", "expected"),
    [("c", "c", 1.0), ("c", "b", 0.5), ("c", "d", 0.75), ("e", "a", 0.0)],
)
def test_degree_reward_is_asymmetric(gold_degree: str, pred_degree: str, expected: float) -> None:
    gold = GoldRecord(damage_type="腐食", degree=gold_degree)
    output = ParsedOutput(finding="腐食。", damage_type="腐食", degree=pred_degree, secondary=())
    assert degree_reward(gold, output, RewardConfig()) == pytest.approx(expected)


def test_degree_reward_other_family_and_no_damage() -> None:
    gold = GoldRecord(damage_type="腐食", degree="c")
    other = ParsedOutput(finding="うき。", damage_type="うき", degree="e", secondary=())
    assert degree_reward(gold, other, RewardConfig()) == 0.0
    none_gold = GoldRecord(damage_type=NO_DAMAGE, degree="a")
    none_out = ParsedOutput(finding="損傷なし。", damage_type=NO_DAMAGE, degree="a", secondary=())
    assert degree_reward(none_gold, none_out, RewardConfig()) == 1.0


@pytest.mark.parametrize(
    ("length", "expected"), [(4, 0.8), (5, 1.0), (46, 1.0), (69, 0.5), (92, 0.0)]
)
def test_length_reward(length: int, expected: float) -> None:
    assert length_reward("あ" * length, RewardConfig()) == pytest.approx(expected)


def test_gold_json_round_trip() -> None:
    gold = GoldRecord(
        damage_type="腐食",
        degree="d",
        secondary=("防食機能の劣化",),
        member_class=MemberClass.MAIN_GIRDER,
        material=Material.STEEL,
        progression=Progression.NO_CHANGE,
        input_text="部材: 主桁",
    )
    assert gold_from_json(gold_to_json(gold)) == gold
    minimal = GoldRecord(damage_type=NO_DAMAGE, degree="a")
    assert gold_from_json(gold_to_json(minimal)) == minimal
