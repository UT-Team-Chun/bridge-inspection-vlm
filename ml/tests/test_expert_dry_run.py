"""The dry run fills copies of workbooks with dropdown answers the reader accepts."""

import random
from pathlib import Path

from test_expert_workbook import _items

from cgm_ml.expert.dry_run import fill
from cgm_ml.expert.workbook import build_workbook, read_workbook


def test_filled_copies_read_back_complete_and_only_with_listed_answers(tmp_path: Path) -> None:
    path = build_workbook(_items(tmp_path), tmp_path / "wb.xlsx", title="t")
    rows = fill(path, random.Random(0))
    answers = read_workbook(path)  # raises on any answer outside the dropdown lists
    assert rows == len(answers) > 0
    assert all(a.complete for a in answers)
    for a in answers:  # a problem is named only where a record is not usable as is
        assert a.problem_label_a is None or a.rating_a is not None
