"""Tests for the expert rating workbook (protected, dropdown-only) and its reader."""

from pathlib import Path

import pytest
from openpyxl import load_workbook

from alg.core.training.enums import Rating, ReasonTag
from cgm_ml.datasets.synthetic import write_synthetic_dataset
from cgm_ml.expert.workbook import (
    HEADERS,
    RatingItem,
    build_workbook,
    read_workbook,
    render_record,
)


def _items(tmp_path: Path) -> list[RatingItem]:
    write_synthetic_dataset(tmp_path / "synth", n=3)
    images = sorted((tmp_path / "synth" / "images").glob("*.jpg"))
    record = {"damage_type": "腐食", "degree": "d", "finding": "主桁に腐食が見られる。"}
    return [
        RatingItem(
            item_id=f"Q{i:03d}",
            image=image,
            context="部材: 主桁（鋼）",
            record_a=render_record(record),
            record_b=render_record({**record, "degree": "b"}),
        )
        for i, image in enumerate(images, start=1)
    ]


def test_workbook_is_protected_and_pick_only(tmp_path: Path) -> None:
    path = build_workbook(_items(tmp_path), tmp_path / "wb.xlsx", title="専門家評価 1")
    wb = load_workbook(path)
    ws = wb["評価"]
    assert [c.value for c in ws[1]][: len(HEADERS)] == list(HEADERS)
    assert ws.protection.sheet
    assert ws["F2"].protection.locked is False
    assert ws["D2"].protection.locked is True
    assert len(ws.data_validations.dataValidation) == 3
    assert len(ws._images) == 3  # noqa: SLF001 - openpyxl keeps images on a private list
    assert str(ws["M2"].value).startswith("=SUMPRODUCT")
    assert ws["D2"].value == "損傷: 腐食（程度 d）\n所見: 主桁に腐食が見られる。"
    assert "早見表" in wb.sheetnames


def test_answers_round_trip_onto_contracts(tmp_path: Path) -> None:
    path = build_workbook(_items(tmp_path), tmp_path / "wb.xlsx", title="t")
    wb = load_workbook(path)
    ws = wb["評価"]
    ws["F2"], ws["G2"], ws["H2"], ws["J2"] = "A", "そのまま使える", "使えない", "程度"
    ws["F3"], ws["G3"] = "同程度", "少し直せば使える"
    wb.save(path)
    answers = read_workbook(path)
    assert [a.item_id for a in answers] == ["Q001", "Q002", "Q003"]
    first, second, third = answers
    assert first.complete
    assert first.rating_a is Rating.ACCEPT
    assert first.rating_b is Rating.REJECT
    assert first.problem_b is ReasonTag.WRONG_SEVERITY
    assert first.problem_a is None
    assert not second.complete
    assert second.rating_a is Rating.REVISE
    assert not third.complete
    assert third.preference is None


def test_pilot_additions(tmp_path: Path) -> None:
    """Q4's two new choices map onto their tags, その他 keeps its label, answer cells are yellow,
    and the quick reference carries the grades the pilot's rater needed."""
    path = build_workbook(_items(tmp_path), tmp_path / "wb.xlsx", title="t")
    wb = load_workbook(path)
    ws = wb["評価"]
    assert ws["F2"].fill.fgColor.rgb.endswith("FFF2CC")
    assert ws["D2"].fill.fill_type is None
    choices = {str(dv.sqref): dv.formula1 for dv in ws.data_validations.dataValidation}
    assert "位置の記載なし" in choices["I2:J4"] and "数量・寸法の記載なし" in choices["I2:J4"]
    assert len(choices["I2:J4"]) <= 255  # noqa: PLR2004 - Excel's limit for a list validation
    reference = "\n".join(str(c.value) for c in wb["早見表"]["A"] if c.value)
    assert "点錆" in reference and "変色・劣化" in reference and "漏水・滞水" in reference
    ws["F2"], ws["G2"], ws["H2"] = "A", "使えない", "少し直せば使える"
    ws["I2"], ws["J2"], ws["K2"] = "その他", "数量・寸法の記載なし", 3
    ws["I3"], ws["J3"] = "位置の記載なし", "なし"
    wb.save(path)
    first, second, _ = read_workbook(path)
    assert first.problem_a is None and first.problem_label_a == "その他"
    assert first.problem_b is ReasonTag.MISSING_QUANTITY
    assert first.comment == "3"
    assert second.problem_a is ReasonTag.MISSING_LOCATION
    assert second.problem_b is None and second.problem_label_b == "なし"


def test_unexpected_answer_is_rejected(tmp_path: Path) -> None:
    path = build_workbook(_items(tmp_path), tmp_path / "wb.xlsx", title="t")
    wb = load_workbook(path)
    wb["評価"]["F2"] = "どちらも"
    wb.save(path)
    with pytest.raises(ValueError, match="unexpected answer"):
        read_workbook(path)
