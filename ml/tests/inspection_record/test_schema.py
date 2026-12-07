"""Tests for the output contract parser (format gate) and the canonical renderer."""

import json

import pytest

from alg.core.inspection_record.schema import (
    FormatError,
    ParsedOutput,
    Progression,
    Setting,
    parse_completion,
    render_output,
)
from alg.core.inspection_record.taxonomy import NO_DAMAGE


def _pm(**overrides: object) -> str:
    record: dict[str, object] = {
        "finding": "主桁に腐食が見られる。",
        "damage_type": "腐食",
        "degree": "d",
        "secondary": ["防食機能の劣化"],
    }
    record.update(overrides)
    return json.dumps(record, ensure_ascii=False)


def test_strict_parse_of_a_valid_pm_output() -> None:
    result = parse_completion(_pm(), Setting.PM)
    assert result.ok
    assert result.output == ParsedOutput(
        finding="主桁に腐食が見られる。",
        damage_type="腐食",
        degree="d",
        secondary=("防食機能の劣化",),
    )


def test_strict_rejects_code_fences_but_lenient_accepts_them() -> None:
    fenced = "```json\n" + _pm() + "\n```"
    assert parse_completion(fenced, Setting.PM).error is FormatError.NOT_JSON
    assert parse_completion(fenced, Setting.PM, strict=False).ok


def test_strict_rejects_trailing_text() -> None:
    assert parse_completion(_pm() + " 以上", Setting.PM).error is FormatError.EXTRA_TEXT


def test_lenient_without_braces_is_not_json() -> None:
    assert parse_completion("腐食 d", Setting.PM, strict=False).error is FormatError.NOT_JSON


def test_non_object_json() -> None:
    assert parse_completion("[1, 2]", Setting.PM).error is FormatError.NOT_OBJECT


def test_missing_and_extra_keys() -> None:
    record = json.loads(_pm())
    del record["secondary"]
    missing = json.dumps(record, ensure_ascii=False)
    assert parse_completion(missing, Setting.PM).error is FormatError.MISSING_KEY
    assert parse_completion(_pm(member="主桁"), Setting.PM).error is FormatError.EXTRA_KEY


def test_key_order_is_enforced_only_in_strict_mode() -> None:
    reordered = json.dumps(
        {"damage_type": "腐食", "degree": "d", "secondary": [], "finding": "腐食がある。"},
        ensure_ascii=False,
    )
    assert parse_completion(reordered, Setting.PM).error is FormatError.KEY_ORDER
    assert parse_completion(reordered, Setting.PM, strict=False).ok


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"finding": "  "}, FormatError.EMPTY_FINDING),
        ({"finding": 3}, FormatError.EMPTY_FINDING),
        ({"damage_type": "錆び"}, FormatError.BAD_TYPE),
        ({"damage_type": "異常な音・振動"}, FormatError.BAD_TYPE),
        ({"degree": "f"}, FormatError.BAD_DEGREE),
        ({"secondary": "防食機能の劣化"}, FormatError.BAD_SECONDARY),
        ({"secondary": ["うき", "ひびわれ", "変色・劣化"]}, FormatError.BAD_SECONDARY),
        ({"secondary": ["腐食"]}, FormatError.BAD_SECONDARY),
        ({"secondary": [NO_DAMAGE]}, FormatError.BAD_SECONDARY),
        ({"secondary": ["うき", "うき"]}, FormatError.BAD_SECONDARY),
    ],
)
def test_value_errors(overrides: dict[str, object], error: FormatError) -> None:
    assert parse_completion(_pm(**overrides), Setting.PM).error is error


def test_photo_only_setting_requires_a_member() -> None:
    record = {
        "finding": "床版にひびわれが見られる。",
        "member": "床版",
        "damage_type": "床版ひびわれ",
        "degree": "c",
        "secondary": [],
    }
    text = json.dumps(record, ensure_ascii=False)
    result = parse_completion(text, Setting.P, member_vocabulary=frozenset({"床版"}))
    assert result.output is not None
    assert result.output.member == "床版"
    unknown = parse_completion(text, Setting.P, member_vocabulary=frozenset({"主桁"}))
    assert unknown.error is FormatError.BAD_MEMBER
    blank = json.dumps({**record, "member": " "}, ensure_ascii=False)
    assert parse_completion(blank, Setting.P).error is FormatError.BAD_MEMBER


def test_progression_setting() -> None:
    record = {
        "finding": "前回点検時より損傷の進行は見られない。",
        "damage_type": "腐食",
        "degree": "c",
        "secondary": [],
        "progression": "no_change",
    }
    result = parse_completion(json.dumps(record, ensure_ascii=False), Setting.PMR)
    assert result.output is not None
    assert result.output.progression is Progression.NO_CHANGE
    bad = json.dumps({**record, "progression": "same"}, ensure_ascii=False)
    assert parse_completion(bad, Setting.PMR).error is FormatError.BAD_PROGRESSION


@pytest.mark.parametrize("setting", list(Setting))
def test_render_output_round_trips_in_every_setting(setting: Setting) -> None:
    output = ParsedOutput(
        finding="主桁に腐食が見られる。",
        damage_type="腐食",
        degree="c",
        secondary=(),
        member="主桁" if setting is Setting.P else None,
        progression=Progression.NEW if setting in (Setting.PMR, Setting.PMRP) else None,
    )
    result = parse_completion(render_output(output, setting), setting)
    assert result.output == output
