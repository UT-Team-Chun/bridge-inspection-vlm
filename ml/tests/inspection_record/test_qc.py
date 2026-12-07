"""Tests for the label-quality filter and the secondary types of gold records."""

from datetime import date

import pytest

from alg.core.inspection_record.members import MemberClass
from alg.core.inspection_record.qc import (
    DropReason,
    LabelInput,
    WindowFlag,
    days_outside_window,
    label_quality,
    progression_from_degrees,
    secondary_types,
)
from alg.core.inspection_record.schema import Progression
from alg.core.inspection_record.taxonomy import NO_DAMAGE, Material

WINDOW = (date(2024, 6, 1), date(2024, 6, 30))


@pytest.mark.parametrize(
    ("shot", "expected"),
    [(date(2024, 5, 27), 5), (date(2024, 6, 15), 0), (date(2024, 7, 7), 7)],
)
def test_days_outside_window(shot: date, expected: int) -> None:
    assert days_outside_window(shot, *WINDOW) == expected


def test_no_damage_is_relabelled_to_degree_a() -> None:
    result = label_quality(LabelInput(damage_type=NO_DAMAGE, degree=""))
    assert result.keep
    assert result.label_degree == "a"
    assert result.window_flag is WindowFlag.NO_DATE
    assert result.days_outside_window is None


def test_valid_damage_row_is_kept_with_its_degree() -> None:
    item = LabelInput(
        damage_type="腐食",
        degree="d",
        material=Material.STEEL,
        member_class=MemberClass.MAIN_GIRDER,
        shot_date=date(2024, 6, 10),
        window=WINDOW,
    )
    result = label_quality(item)
    assert (result.keep, result.reasons, result.label_degree) == (True, (), "d")
    assert result.window_flag is WindowFlag.IN_WINDOW


@pytest.mark.parametrize(
    ("item", "reasons"),
    [
        (LabelInput(damage_type="うき", degree="c"), (DropReason.G1,)),
        (
            LabelInput(damage_type="腐食", degree="", material=Material.CONCRETE),
            (DropReason.G1, DropReason.G3),
        ),
        (
            LabelInput(
                damage_type="床版ひびわれ", degree="d", member_class=MemberClass.MAIN_GIRDER
            ),
            (DropReason.G4,),
        ),
        (LabelInput(damage_type=None, degree="e"), (DropReason.NO_DAMAGE_TYPE,)),
        (
            LabelInput(damage_type=NO_DAMAGE, degree="a", excluded_bridge=True),
            (DropReason.EXCLUDED_BRIDGE,),
        ),
    ],
)
def test_dropped_rows_list_every_reason(item: LabelInput, reasons: tuple[DropReason, ...]) -> None:
    result = label_quality(item)
    assert not result.keep
    assert result.reasons == reasons


@pytest.mark.parametrize(
    ("shot", "flag", "keep"),
    [
        (date(2024, 7, 20), WindowFlag.NEAR, True),
        (date(2025, 6, 1), WindowFlag.OUTSIDE, True),
        (date(2023, 4, 1), WindowFlag.OUTSIDE, False),
    ],
)
def test_shooting_date_flags_and_far_drops(shot: date, flag: WindowFlag, keep: bool) -> None:
    result = label_quality(LabelInput(NO_DAMAGE, "a", shot_date=shot, window=WINDOW))
    assert result.window_flag is flag
    assert result.keep is keep
    assert (DropReason.SHOT_DATE in result.reasons) is not keep


def test_secondary_types_from_code_lines_then_other_rows() -> None:
    code_lines = [("08", "d"), ("06", "c"), ("12", "a"), ("21", "e"), ("98", "a"), ("99", "e")]
    assert secondary_types(code_lines, "ひびわれ", ["漏水・遊離石灰", "うき"]) == (
        "漏水・遊離石灰",
        "うき",
    )
    assert secondary_types([("08", "d"), ("08", "e")], "ひびわれ") == ("漏水・遊離石灰",)
    assert secondary_types([("05", "e"), ("23", "c"), ("12", "e")], "腐食") == (
        "防食機能の劣化",
        "変形・欠損",
    )
    assert secondary_types([("08", "d")], NO_DAMAGE) == ()


@pytest.mark.parametrize(
    ("previous", "current", "expected"),
    [
        ("a", "c", Progression.NEW),
        ("b", "d", Progression.PROGRESSED),
        ("d", "a", Progression.REPAIRED),
        ("c", "c", Progression.NO_CHANGE),
        ("a", "a", Progression.NO_CHANGE),
        ("", "c", None),
        ("c", "NA", None),
    ],
)
def test_progression_from_degrees(
    previous: str, current: str, expected: Progression | None
) -> None:
    assert progression_from_degrees(previous, current) is expected
