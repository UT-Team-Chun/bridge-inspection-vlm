"""Reveal workbooks: who wrote each record, the rater's answers, the inspector's record, tallies."""

import shutil
from pathlib import Path

import pytest
from openpyxl import load_workbook
from test_expert_study import write_config, write_dataset

from cgm_ml.expert.assignment import read_key
from cgm_ml.expert.reveal import WRITERS, main, reveal
from cgm_ml.expert.study import build, load_config, pilot


def test_reveal_names_the_writers_and_counts_the_answers(tmp_path: Path) -> None:
    write_dataset(tmp_path)
    config_path = write_config(tmp_path)
    out = tmp_path / "pilot"
    pilot(load_config(config_path), "P1", out)
    key = read_key(out / "key.jsonl")
    returned = tmp_path / "returned"
    returned.mkdir()
    wb = load_workbook(out / "workbooks" / "P1_pilot.xlsx")
    ws = wb["評価"]
    for line in range(2, 12):
        ws.cell(line, 6, "A")
        ws.cell(line, 7, "そのまま使える")
        ws.cell(line, 8, "使えない")
    ws.cell(2, 10, "その他")
    ws.cell(2, 11, "汚れと思われる")
    wb.save(returned / "P1_pilot.xlsx")
    main([
        "--config", str(config_path), "--mode", "pilot", "--key", str(out / "key.jsonl"),
        "--answers", str(returned), "--out", str(tmp_path / "reveal"),
    ])  # fmt: skip
    reveal = load_workbook(tmp_path / "reveal" / "P1_pilot_ネタばらし.xlsx")
    sheet = reveal["ネタばらし"]
    for k in key:
        line = k.row + 1
        assert sheet.cell(line, 5).value == WRITERS[k.system_a][0]
        assert sheet.cell(line, 7).value == WRITERS[k.system_b][0]
        assert sheet.cell(line, 8).value == f"A（{WRITERS[k.system_a][0]}）"
        assert str(sheet.cell(line, 14).value).startswith("損傷: ")  # the inspector's record
    assert sheet.cell(2, 12).value == "その他"
    assert sheet.cell(2, 13).value == "汚れと思われる"
    assert len(sheet._images) == 10  # noqa: SLF001, PLR2004 - openpyxl keeps images privately
    rows = list(reveal["まとめ"].iter_rows(values_only=True))
    start = rows.index(("組", "問の数", "選ばれた", "選ばれた", "同程度"))
    pairs = []
    for row in rows[start + 1 :]:
        if row[0] is None:
            break
        pairs.append(row)
    assert sum(row[1] for row in pairs) == 10  # noqa: PLR2004
    start = rows.index(
        ("書いたのは", "記録の数", "そのまま使える", "少し直せば使える", "使えない")
    )
    usability = rows[
        start + 1 : start + 1 + len({WRITERS[s][0] for k in key for s in (k.system_a, k.system_b)})
    ]
    assert sum(row[1] for row in usability) == 20  # noqa: PLR2004 - two records x ten rows
    assert sum(row[2] for row in usability) == 10 and sum(row[4] for row in usability) == 10  # noqa: PLR2004
    for name in ("E1", "E7", "E14", "inspector"):  # no system ids in what a rater reads
        for ws_ in reveal.worksheets:
            for row in ws_.iter_rows(values_only=True):
                assert not any(name in str(v) for v in row if v is not None), (name, row)


def test_reveals_wait_until_every_workbook_is_back(tmp_path: Path) -> None:
    write_dataset(tmp_path)
    config_path = write_config(tmp_path)
    study = tmp_path / "study"
    build(load_config(config_path), ["R1", "R2"], study)
    stems = sorted({k.workbook for k in read_key(study / "key.jsonl")})
    returned = tmp_path / "returned"
    returned.mkdir()
    shutil.copy(study / "workbooks" / f"{stems[0]}.xlsx", returned)
    args = (config_path, "study", study / "key.jsonl", returned, tmp_path / "reveal")
    with pytest.raises(ValueError, match="not every workbook is back"):
        reveal(*args)  # a rater who has not finished could see who wrote what
    assert [p.name for p in reveal(*args, partial=True)] == [f"{stems[0]}_ネタばらし.xlsx"]
    for stem in stems[1:]:
        shutil.copy(study / "workbooks" / f"{stem}.xlsx", returned)
    assert len(reveal(*args)) == len(stems)
