r"""A dry run of the expert analysis on the study's own workbooks, filled with made-up answers.

    cd ml && PYTHONPATH=src:../alg uv run --group analysis \\
        python -m cgm_ml.expert.dry_run --study ../data/derived/inspection_vlm/v1/expert/study \\
        --out ../data/derived/inspection_vlm/v1/expert/dry_run -- \\
        --without-rater R1 --items ../data/derived/inspection_vlm/v1/export/eval_core/rows.jsonl \\
        --judge ../data/derived/inspection_vlm/v1/eval/h5/test_records.json \\
        --metrics ../docs/research/measurements/oes2027_progress/test_id/metrics.json

The returned workbooks are to be analysed within days (collection by 12/4, numbers fixed at G5 on
12/9), so the analysis is run once beforehand on the files it will read: the study's key and
manifest and copies of its own workbooks, every answer cell filled at random from its dropdown
list (Q4 only where a record is not usable as is; a few comments say 見覚えあり, so the
sensitivity run without known bridges is exercised too). The copies and the analysis go to
``--out``, beside a ``DUMMY_ANSWERS`` note: none of their numbers means anything. The study's own
workbooks are only read. Arguments after ``--`` go to ``cgm_ml.expert.analysis`` unchanged.
"""

import argparse
import random
import shutil
from collections.abc import Sequence
from pathlib import Path

from openpyxl import load_workbook

from alg.core.training.enums import Rating
from cgm_ml.expert import analysis
from cgm_ml.expert.workbook import (
    FAMILIAR,
    PREFERENCE_CHOICES,
    PROBLEM_CHOICES,
    USABILITY_CHOICES,
)

ACCEPT = next(k for k, v in USABILITY_CHOICES.items() if v is Rating.ACCEPT)
FAMILIAR_SHARE = 0.02  # rows whose comment says the rater knows the bridge
NOTE = "These workbooks hold made-up answers for a dry run of the analysis; ignore every number.\n"


def fill(path: Path, rng: random.Random) -> int:
    """Answer every row of one workbook copy at random from the dropdown lists; return the rows."""
    wb = load_workbook(path)
    ws = wb["評価"]
    rows = 0
    for row in range(2, ws.max_row + 1):
        if ws.cell(row=row, column=1).value is None:
            continue
        ws.cell(row=row, column=6, value=rng.choice(PREFERENCE_CHOICES))
        for column in (7, 8):  # Q2, Q3 and, where the record needs edits, its problem (Q4)
            usable = rng.choice(tuple(USABILITY_CHOICES))
            ws.cell(row=row, column=column, value=usable)
            if usable != ACCEPT:
                ws.cell(row=row, column=column + 2, value=rng.choice(tuple(PROBLEM_CHOICES)))
        if rng.random() < FAMILIAR_SHARE:
            ws.cell(row=row, column=11, value=f"{FAMILIAR}あり（dry run）")
        rows += 1
    wb.save(path)
    return rows


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--study", type=Path, required=True, help="key.jsonl, manifest.json, workbooks/"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "rest", nargs=argparse.REMAINDER, help="-- then cgm_ml.expert.analysis's options"
    )
    args = parser.parse_args(argv)
    rest = args.rest[1:] if args.rest[:1] == ["--"] else args.rest
    answers = args.out / "answers"
    if answers.exists():
        shutil.rmtree(answers)
    answers.mkdir(parents=True)
    (args.out / "DUMMY_ANSWERS").write_text(NOTE, encoding="utf-8")
    rng = random.Random(args.seed)
    filled = {}
    for source in sorted((args.study / "workbooks").glob("*.xlsx")):
        copy = answers / source.name
        shutil.copyfile(source, copy)
        filled[source.name] = fill(copy, rng)
    print({"workbooks": len(filled), "rows": sum(filled.values())})
    analysis.main([
        "--key", str(args.study / "key.jsonl"), "--manifest", str(args.study / "manifest.json"),
        "--answers", str(answers), "--out", str(args.out / "analysis"), *rest,
    ])  # fmt: skip


if __name__ == "__main__":
    main()
