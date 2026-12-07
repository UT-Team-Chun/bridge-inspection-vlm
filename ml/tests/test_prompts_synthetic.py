"""Prompt, synthetic targets and scorer must agree: a gold target scores the maximum reward."""

import hashlib
import json
from pathlib import Path

import pytest

from alg.core.inspection_record.schema import OUTPUT_KEYS, Setting
from alg.core.inspection_record.scoring import gold_from_json, score_record
from cgm_ml.datasets.synthetic import write_synthetic_dataset
from cgm_ml.prompts import IMAGE_PLACEHOLDER, PromptInput, build_messages, context_text


@pytest.mark.parametrize("setting", list(Setting))
def test_user_text_lists_the_settings_keys_in_order(setting: Setting) -> None:
    given = PromptInput(
        member="主桁", material="鋼", previous_degree="c", previous_note="腐食あり"
    )
    user = build_messages(setting, given)[1]["content"]
    assert user.startswith(IMAGE_PLACEHOLDER)
    positions = [user.index(f"- {key}:") for key in OUTPUT_KEYS[setting]]
    assert positions == sorted(positions)
    assert ("部材: 主桁（鋼）" in user) is (setting is not Setting.P)
    assert ("前回点検" in user) is (setting in (Setting.PMR, Setting.PMRP))


# The prompts of the trained models: SHA-256 of build_user_text for the PromptInput above. A change
# here breaks every trained model's evaluation (they were trained on these texts).
FROZEN = {
    Setting.P: "b07466feb69a9ffeb93c605bc5bfb468132562721105db0ac769c2292303c927",
    Setting.PM: "3bc3618e1bb4cd09fe91546b4a2ef9b998bdac9ee0437f6a2b8a694bd43ac557",
    Setting.PMR: "9a031fb4c695e98ad3536a2c73f5bff34ef137dfe70fe10cb230041808e171d8",
}


def test_the_trained_settings_prompts_are_frozen() -> None:
    given = PromptInput(
        member="主桁", material="鋼", previous_degree="c", previous_note="腐食あり"
    )
    for setting, digest in FROZEN.items():
        text = build_messages(setting, given)[1]["content"]
        assert hashlib.sha256(text.encode()).hexdigest() == digest, setting


def test_pmrp_shows_the_previous_photograph_first() -> None:
    given = PromptInput(
        member="主桁", material="鋼", previous_degree="c", previous_note="腐食あり"
    )
    user = build_messages(Setting.PMRP, given)[1]["content"]
    assert user.count(IMAGE_PLACEHOLDER) == 2
    assert user.index("1 枚目は前回点検の写真") < user.index("部材: 主桁（鋼）")
    assert "今回の写真の点検記録" in user and "- progression:" in user


def test_pmv_shows_two_photographs_of_one_damage() -> None:
    given = PromptInput(member="主桁", material="鋼")
    user = build_messages(Setting.PMV, given)[1]["content"]
    assert user.count(IMAGE_PLACEHOLDER) == 2
    assert user.index("同じ損傷を同じ点検で撮った写真") < user.index("部材: 主桁（鋼）")
    assert "この損傷の点検記録" in user and "- progression:" not in user


def test_context_text_has_no_instructions() -> None:
    assert context_text(Setting.PM, PromptInput(member="床版")) == "部材: 床版"
    assert context_text(Setting.P, PromptInput(member="床版")) == ""


def test_synthetic_gold_targets_score_the_maximum(tmp_path: Path) -> None:
    jsonl = write_synthetic_dataset(tmp_path, n=12, seed=1)
    rows = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 12
    for row in rows:
        assert not Path(row["images"][0]).is_absolute()
        assert (jsonl.parent / row["images"][0]).exists()
        target = row["messages"][-1]["content"]
        score = score_record(target, gold_from_json(row["gold"]), Setting(row["setting"]))
        assert score.total == pytest.approx(1.0), (target, score)
