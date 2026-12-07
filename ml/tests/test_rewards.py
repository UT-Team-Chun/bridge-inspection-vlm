"""Tests for the GRPO reward terms (CPU only; run on the Mac)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from alg.core.inspection_record.schema import Setting
from alg.core.inspection_record.scoring import GoldRecord, gold_to_json, score_record
from alg.core.inspection_record.taxonomy import NO_DAMAGE
from cgm_ml.rewards import (
    FORMAT_ALARM_DEFAULT,
    GEMMA4_NON_THINKING_PREFIX,
    NON_THINKING_PREFIX,
    PRESETS,
    TERMS,
    FormatAlarm,
    compute_term,
    format_alarm_from_env,
    model_text,
    reward_config_from_env,
    weighted_terms,
)

GOLD = GoldRecord(damage_type="腐食", degree="d", input_text="部材: 主桁")
GOLD_NONE = GoldRecord(damage_type=NO_DAMAGE, degree="a")


def _completion(damage_type: str, degree: str, finding: str) -> str:
    record = {"finding": finding, "damage_type": damage_type, "degree": degree, "secondary": []}
    return json.dumps(record, ensure_ascii=False)


COMPLETIONS = [
    _completion("腐食", "d", "主桁に腐食が見られる。"),
    _completion("腐食", "b", "主桁に腐食が見られる。"),
    _completion(NO_DAMAGE, "a", "損傷なし。"),
    "腐食 d",
]


@pytest.mark.parametrize("preset", sorted(PRESETS))
@pytest.mark.parametrize("completion", COMPLETIONS)
def test_weighted_terms_sum_to_the_total(preset: str, completion: str) -> None:
    config = PRESETS[preset]
    score = score_record(completion, GOLD, Setting.PM, config)
    terms = weighted_terms(score, config)
    assert set(terms) == set(TERMS)
    assert sum(terms.values()) == pytest.approx(score.total)


def test_compute_term_matches_scorer_per_completion() -> None:
    golds = [gold_to_json(GOLD)] * len(COMPLETIONS)
    settings = [Setting.PM.value] * len(COMPLETIONS)
    config = PRESETS["full"]
    totals = [
        sum(column)
        for column in zip(
            *(compute_term(t, COMPLETIONS, golds, settings, config) for t in TERMS), strict=True
        )
    ]
    expected = [score_record(c, GOLD, Setting.PM, config).total for c in COMPLETIONS]
    assert totals == pytest.approx(expected)
    assert compute_term("format", COMPLETIONS, golds, settings, config)[-1] == -1.0


def test_the_prefix_put_back_by_the_decoder_is_not_scored() -> None:
    # ms-swift decodes each completion with the template's empty think block in front
    golds = [gold_to_json(GOLD)] * len(COMPLETIONS)
    settings = [Setting.PM.value] * len(COMPLETIONS)
    config = PRESETS["full"]
    decoded = [NON_THINKING_PREFIX + c for c in COMPLETIONS]
    for term in TERMS:
        assert compute_term(term, decoded, golds, settings, config) == compute_term(
            term, COMPLETIONS, golds, settings, config
        )
    # a think block the model writes after the prefix is the model's: it fails the format gate
    written = [NON_THINKING_PREFIX + decoded[0]]
    assert compute_term("format", written, golds[:1], settings[:1], config) == [-1.0]


def test_format_alarm_stops_a_run_without_a_valid_completion() -> None:
    alarm = FormatAlarm(limit=4)
    alarm.update([-1.0, -1.0])
    with pytest.raises(RuntimeError, match="format gate"):
        alarm.update([-1.0, -1.0])
    healthy = FormatAlarm(limit=4)
    healthy.update([-1.0, 0.0])
    healthy.update([-1.0] * 10)  # one valid completion is enough
    off = FormatAlarm(limit=0)
    off.update([-1.0] * 1000)
    assert format_alarm_from_env({}).limit == FORMAT_ALARM_DEFAULT
    assert format_alarm_from_env({"CGM_FORMAT_ALARM": "0"}).limit == 0


def test_false_alarm_is_cheaper_than_a_missed_severe_damage() -> None:
    config = PRESETS["full"]
    false_alarm = score_record(_completion("腐食", "c", "腐食が見られる。"), GOLD_NONE, Setting.PM)
    missed = score_record(_completion(NO_DAMAGE, "a", "損傷なし。"), GOLD, Setting.PM, config)
    assert false_alarm.total > missed.total


def test_presets_and_environment_selection() -> None:
    preset_a = PRESETS["A"]
    assert preset_a.w_safe == 0.0
    assert preset_a.lambda_under == preset_a.lambda_over
    assert reward_config_from_env({}) == PRESETS["full"]
    assert reward_config_from_env({"CGM_REWARD_PRESET": "B"}) == PRESETS["B"]
    with pytest.raises(ValueError, match="unknown CGM_REWARD_PRESET"):
        reward_config_from_env({"CGM_REWARD_PRESET": "Z"})
    with pytest.raises(ValueError, match="unknown reward term"):
        compute_term("speed", [], [], [], PRESETS["full"])


def test_rewards_module_stays_light() -> None:
    code = (
        "import sys, cgm_ml.rewards; "
        "heavy = [m for m in ('torch', 'transformers', 'pydantic', 'gateways') if m in sys.modules]; "
        "print(heavy); sys.exit(1 if heavy else 0)"
    )
    root = Path(__file__).resolve().parents[2]
    env = {
        **os.environ,
        "PYTHONPATH": f"{root / 'ml' / 'src'}{os.pathsep}{root / 'alg'}",
    }
    result = subprocess.run(  # noqa: S603 - fixed interpreter and code
        [sys.executable, "-c", code], capture_output=True, text=True, check=False, env=env
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_gemma4s_decode_prefix_is_removed_once() -> None:
    assert model_text(GEMMA4_NON_THINKING_PREFIX + '{"a": 1}') == '{"a": 1}'
    twice = GEMMA4_NON_THINKING_PREFIX * 2 + "{}"
    assert model_text(twice) == GEMMA4_NON_THINKING_PREFIX + "{}"  # one prefix only
    assert model_text(NON_THINKING_PREFIX + "{}") == "{}"
