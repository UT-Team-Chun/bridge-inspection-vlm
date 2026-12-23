"""ms-swift rows of the inspection-record dataset: settings, targets and their self-scores."""

import json
from collections import Counter
from dataclasses import replace

import pytest

from alg.core.inspection_record.members import MemberClass
from alg.core.inspection_record.schema import Progression, Setting
from alg.core.inspection_record.scoring import gold_from_json, score_record
from alg.core.inspection_record.taxonomy import Material
from cgm_ml.datasets.inspection_export import (
    DatasetRecord,
    build_row,
    hard_rule_breaks,
    has_previous,
    sft_setting,
    summarize_scores,
    target_text,
    verify_target,
)

SALT = "test-salt"
RECORD = DatasetRecord(
    record_id="r0",
    image="images/ab/abcdef.jpg",
    damage_type="腐食",
    degree="d",
    secondary=("防食機能の劣化",),
    finding="主桁に腐食が見られる。",
    member="主桁",
    member_class=MemberClass.MAIN_GIRDER,
    material=Material.STEEL,
    previous_degree="c",
    previous_note="主桁に腐食が見られる。",
    progression=Progression.PROGRESSED,
    meta={"split": "train"},
)


def test_context_dropout_rates_and_conditions() -> None:
    settings = Counter(sft_setting(replace(RECORD, record_id=f"r{i}"), SALT) for i in range(4000))
    assert settings[Setting.P] / 4000 == pytest.approx(0.2, abs=0.02)
    assert settings[Setting.PMR] / 4000 == pytest.approx(0.8 * 0.3, abs=0.02)
    no_member = [replace(RECORD, record_id=f"r{i}", member=None) for i in range(300)]
    assert Setting.P not in {sft_setting(r, SALT) for r in no_member}
    no_previous = [replace(RECORD, record_id=f"r{i}", progression=None) for i in range(300)]
    assert not has_previous(no_previous[0])
    assert Setting.PMR not in {sft_setting(r, SALT) for r in no_previous}


@pytest.mark.parametrize("setting", [Setting.PM, Setting.P, Setting.PMR])
def test_sft_rows_score_the_maximum(setting: Setting) -> None:
    row = build_row(RECORD, setting, with_target=True)
    messages = row["messages"]
    assert isinstance(messages, list)
    target = json.loads(messages[-1]["content"])
    assert ("member" in target) is (setting is Setting.P)
    assert ("progression" in target) is (setting is Setting.PMR)
    assert ("前回点検" in messages[1]["content"]) is (setting is Setting.PMR)
    assert row["images"] == ["images/ab/abcdef.jpg"]
    assert row["setting"] == setting.value
    assert row["target"] == messages[-1]["content"]
    assert verify_target(row).total == pytest.approx(1.0)


def test_prompt_rows_have_no_target_and_targets_need_a_finding() -> None:
    row = build_row(RECORD, Setting.PM, with_target=False)
    messages = row["messages"]
    assert isinstance(messages, list)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert row["target"] == target_text(RECORD, Setting.PM)
    assert (
        build_row(replace(RECORD, finding=None), Setting.PM, with_target=False)["target"] is None
    )
    assert gold_from_json(str(row["gold"])).input_text == "部材: 主桁（鋼）"  # noqa: RUF001
    with pytest.raises(ValueError, match="no finding"):
        target_text(replace(RECORD, finding=None), Setting.PM)


def test_targets_breaking_a_hard_rule_are_found() -> None:
    cue = replace(RECORD, degree="c", finding="主桁に腐食があり板厚減少が見られる。")
    assert hard_rule_breaks(verify_target(build_row(cue, Setting.PM, with_target=True))) == ("G5",)
    assert hard_rule_breaks(verify_target(build_row(RECORD, Setting.PM, with_target=True))) == ()


def test_summarize_scores_explains_shortfalls() -> None:
    gold = gold_from_json(str(build_row(RECORD, Setting.PM, with_target=False)["gold"]))
    perfect = verify_target(build_row(RECORD, Setting.PM, with_target=True))
    leaky = replace(RECORD, finding="主桁に腐食と漏水が見られる。", secondary=())
    long = replace(RECORD, finding="主桁に腐食が見られる。" * 5)
    scores = [
        perfect,
        verify_target(build_row(leaky, Setting.PM, with_target=True)),
        verify_target(build_row(long, Setting.PM, with_target=True)),
        score_record("not json", gold, Setting.PM),
    ]
    summary = summarize_scores(scores)
    assert summary["rows"] == 4
    assert summary["at_maximum"] == 1
    reasons = summary["below_maximum_reasons"]
    assert isinstance(reasons, dict)
    assert {"check:C2", "length", "format:not_json"} <= set(reasons)
    assert summarize_scores([])["mean"] is None
