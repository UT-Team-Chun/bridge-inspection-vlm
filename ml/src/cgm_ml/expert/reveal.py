r"""Reveal workbooks: once a rater has returned every workbook, who wrote each record.

    cd ml && PYTHONPATH=src:../alg uv run --offline python -m cgm_ml.expert.reveal \\
        --config configs/expert_study.yaml --mode pilot \\
        --key ../data/derived/inspection_vlm/v1/expert/pilot/key.jsonl \\
        --answers ../data/derived/inspection_vlm/v1/expert/pilot/returned \\
        --out ../data/derived/inspection_vlm/v1/expert/pilot/reveal

For each returned workbook ``<stem>.xlsx`` the reveal ``<stem>_ネタばらし.xlsx`` holds every row as
the rater saw it (photograph, member line, records A and B), who wrote A and B (``WRITERS``), the
rater's answers, and the inspector's actual record of the photograph (from the mode's items file,
with its secondary damage types). A second sheet counts, per pair of writers, how often each was
preferred, and per writer the usability ratings, on the main and overlap rows as the analysis does.

Hand reveals out only once every rater's last workbook is back: a rater who still has rows to rate
would rate them knowing the writers, and raters who work together may show each other a reveal. The
command refuses while any of the key's workbooks is missing; ``--partial`` writes the returned ones
anyway, to check them, not to hand out.
"""

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from openpyxl import Workbook, load_workbook
from openpyxl.drawing.image import Image as XlImage
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.worksheet import Worksheet

from alg.core.inspection_record.schema import ParsedOutput, Setting, parse_completion
from cgm_ml.expert.analysis import COMPARED, TIE, Rated, rated_rows
from cgm_ml.expert.assignment import CORRUPTED, ORIGINAL, KeyRow, read_key
from cgm_ml.expert.study import INSPECTOR, inspector_record, load_config, load_items
from cgm_ml.expert.workbook import (
    HEADER_FILL,
    ROW_HEIGHT_PT,
    USABILITY_CHOICES,
    Answer,
    read_workbook,
    render_record,
    thumbnail,
)

# system -> (short name, what it is), in the words a rater reads
WRITERS: dict[str, tuple[str, str]] = {
    INSPECTOR: ("点検員", "実際の点検調書の記録"),
    ORIGINAL: ("点検員", "実際の点検調書の記録"),
    CORRUPTED: (
        "確認用",
        "点検員の記録の損傷の種類を、わざと別の系統に変えたもの（注意力の確認）",
    ),
    "E1": ("AI①", "点検記録で学習させていない汎用の AI"),
    "E7": ("AI②", "点検記録で学習させた AI"),
    "E14": ("AI③", "AI② を、重い損傷の見逃しが減るようにさらに調整したもの"),
}
KIND_NOTES: dict[str, str] = {
    "main": "",
    "overlap": "ほかの評価者にも出した問",
    "duplicate": "前に出した問の A・B を入れ替えたもの",
    "attention": "注意力の確認用",
}
HEADERS: tuple[str, ...] = (
    "No",
    "写真",
    "部材・前回点検",
    "記録 A",
    "A を書いたのは",
    "記録 B",
    "B を書いたのは",
    "Q1 選んだ方",
    "Q2 A の使いやすさ",
    "Q3 B の使いやすさ",
    "Q4 A の主な問題",
    "Q4 B の主な問題",
    "コメント",
    "点検員の実際の記録（参考）",
    "備考",
)
WIDTHS: tuple[int, ...] = (6, 46, 20, 40, 14, 40, 14, 14, 16, 16, 14, 14, 46, 40, 16)
LINE_PT = 18.0  # one wrapped line of 12-point text, with room to spare
CHARS_PER_WIDTH = 0.46  # full-width characters per unit of column width (a little under)
WRITER_FILLS: dict[str, PatternFill] = {
    "点検員": PatternFill("solid", fgColor="FCE4D6"),
    "確認用": PatternFill("solid", fgColor="EDEDED"),
}
AI_FILL = PatternFill("solid", fgColor="DDEBF7")
CHOSEN_FILL = PatternFill("solid", fgColor="E2F0D9")
RATING_TEXT = {rating: label for label, rating in USABILITY_CHOICES.items()}
REVEAL_SUFFIX = "_ネタばらし"


def short(system: str) -> str:
    return WRITERS.get(system, (system, ""))[0]


def row_height(texts: Mapping[int, str]) -> float:
    """A row tall enough for the photograph and for its longest wrapped text (column -> text)."""
    lines = 0
    for column, text in texts.items():
        per_line = max(1, int(WIDTHS[column - 1] * CHARS_PER_WIDTH))
        lines = max(lines, sum(max(1, -(-len(part) // per_line)) for part in text.splitlines()))
    return max(float(ROW_HEIGHT_PT), lines * LINE_PT + 12)


def full_record(output: ParsedOutput) -> str:
    """A record as the workbook shows it, with the secondary damage types the inspector added."""
    text = render_record(asdict(output))
    return text + (f"\n併記: {'、'.join(output.secondary)}" if output.secondary else "")


def inspector_records(items: Sequence[Mapping[str, Any]]) -> dict[str, tuple[Path | None, str]]:
    """Item id -> (photograph, the inspector's record as text) for the mode's rows."""
    out: dict[str, tuple[Path | None, str]] = {}
    for row in items:
        text = inspector_record(row)
        parsed = parse_completion(text, Setting(row["setting"]), strict=False) if text else None
        record = full_record(parsed.output) if parsed and parsed.output else "—"
        image = Path(row["images"][0]) if row.get("images") else None
        out[str(row["id"])] = (image, record)
    return out


def _shown(path: Path) -> dict[str, tuple[str, str, str]]:
    """Row number -> (member line, record A, record B) as the returned workbook shows them."""
    ws = load_workbook(path)["評価"]
    return {
        str(values[0]): (str(values[2] or ""), str(values[3] or ""), str(values[4] or ""))
        for values in ws.iter_rows(min_row=2, max_col=5, values_only=True)
        if values[0] is not None
    }


def _writer_cell(ws: Worksheet, row: int, column: int, system: str) -> None:
    name = short(system)
    cell = ws.cell(row=row, column=column, value=name)
    cell.fill = WRITER_FILLS.get(name, AI_FILL)
    cell.font = Font(size=12, bold=True)
    cell.alignment = Alignment(wrap_text=True, vertical="top")


def _chosen(answer: Answer, k: KeyRow) -> str:
    if answer.preference is None:
        return "—"
    if answer.preference == "同程度":
        return "同程度"
    return (
        f"{answer.preference}（{short(k.system_a if answer.preference == 'A' else k.system_b)}）"
    )


def _problem(label: str | None) -> str:
    return "—" if label is None else label


def _tallies(rated: Sequence[Rated]) -> tuple[list[list[object]], list[list[object]]]:
    """Q1 per pair of writers and usability per writer, on the main and overlap rows."""
    compared = [r for r in rated if r.key.kind in COMPARED]
    pairs: dict[tuple[str, str], Counter[str]] = {}
    for r in compared:
        pair = (r.key.system_a, r.key.system_b)
        first, second = sorted(pair, key=lambda s: list(WRITERS).index(s) if s in WRITERS else 99)
        counts = pairs.setdefault((first, second), Counter())
        counts["n"] += 1
        if r.judgment.winner is not None:
            counts[r.judgment.winner] += 1
    preference_rows: list[list[object]] = [
        [f"{short(x)} と {short(y)}", c["n"], f"{short(x)} {c[x]}", f"{short(y)} {c[y]}", c[TIE]]
        for (x, y), c in pairs.items()
    ]
    ratings: dict[str, Counter[str]] = {}
    for r in compared:
        for system, rating in r.judgment.ratings.items():
            if rating is not None:
                ratings.setdefault(short(system), Counter())[RATING_TEXT[rating]] += 1
    usability_rows: list[list[object]] = [
        [name, sum(c.values()), *(c[label] for label in USABILITY_CHOICES)]
        for name, c in ratings.items()
    ]
    return preference_rows, usability_rows


def build_reveal(
    stem: str,
    key: Sequence[KeyRow],
    returned: Path,
    records: Mapping[str, tuple[Path | None, str]],
    out: Path,
) -> Path:
    """Write one rater's reveal for the returned workbook ``returned`` (named ``stem``)."""
    own = [k for k in key if k.workbook == stem]
    answers = {a.item_id: a for a in read_workbook(returned)}
    shown = _shown(returned)
    wb = Workbook()
    ws = wb.active
    ws.title = "ネタばらし"
    ws.append(list(HEADERS))
    for column, width in enumerate(WIDTHS, start=1):
        header = ws.cell(row=1, column=column)
        ws.column_dimensions[header.column_letter].width = width
        header.font = Font(bold=True, size=12)
        header.fill = HEADER_FILL
        header.alignment = Alignment(wrap_text=True, vertical="center")
    ws.freeze_panes = "C2"
    for line, k in enumerate(own, start=2):
        answer = answers[str(k.row)]
        context, record_a, record_b = shown[str(k.row)]
        image, inspector = records.get(k.item_id, (None, "—"))
        values = {
            1: str(k.row),
            3: context,
            4: record_a,
            6: record_b,
            8: _chosen(answer, k),
            9: RATING_TEXT.get(answer.rating_a, "—") if answer.rating_a else "—",
            10: RATING_TEXT.get(answer.rating_b, "—") if answer.rating_b else "—",
            11: _problem(answer.problem_label_a),
            12: _problem(answer.problem_label_b),
            13: answer.comment or "",
            14: inspector,
            15: KIND_NOTES.get(k.kind, k.kind),
        }
        for column, value in values.items():
            cell = ws.cell(row=line, column=column, value=value)
            cell.font = Font(size=12)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        _writer_cell(ws, line, 5, k.system_a)
        _writer_cell(ws, line, 7, k.system_b)
        if answer.preference in ("A", "B"):
            ws.cell(row=line, column=4 if answer.preference == "A" else 6).fill = CHOSEN_FILL
        if image is not None and image.exists():
            ws.add_image(XlImage(thumbnail(image)), f"B{line}")
        ws.row_dimensions[line].height = row_height(
            {c: v for c, v in values.items() if isinstance(v, str)}
        )

    summary = wb.create_sheet("まとめ")
    summary.column_dimensions["A"].width = 24
    for column in "BCDE":
        summary.column_dimensions[column].width = 18
    summary.append([f"{stem} のネタばらし"])
    summary["A1"].font = Font(bold=True, size=14)
    summary.append([])
    summary.append(["記録を書いたのは"])
    present = sorted(
        {s for k in own for s in (k.system_a, k.system_b)},
        key=lambda s: list(WRITERS).index(s) if s in WRITERS else 99,
    )
    for system in present:
        name, what = WRITERS.get(system, (system, ""))
        summary.append([f"・{name}：{what}"])
    summary.append([])
    summary.append(["表の色：選んだ記録は緑、点検員はオレンジ、AI は青。"])
    summary.append([])
    preference_rows, usability_rows = _tallies(rated_rows(own, {stem: list(answers.values())}))
    summary.append(["Q1 で選ばれた方（組ごと）"])
    summary.append(["組", "問の数", "選ばれた", "選ばれた", "同程度"])
    for row in preference_rows:
        summary.append(row)
    summary.append([])
    summary.append(["Q2・Q3 の使いやすさ（書いた人ごと）"])
    summary.append(["書いたのは", "記録の数", *USABILITY_CHOICES])
    for row in usability_rows:
        summary.append(row)
    summary.append([])
    summary.append(["数はこの方の回答から数えたもので、問の数が少ないため傾向の参考です。"])
    summary.append(["「再提示」と「注意力の確認」の問は数に入れていません。"])
    bold = _bold_rows(summary)
    for row in summary.iter_rows(min_row=3):
        for cell in row:
            cell.font = Font(size=12, bold=cell.row in bold)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{stem}{REVEAL_SUFFIX}.xlsx"
    wb.save(path)
    return path


def _bold_rows(ws: Worksheet) -> set[int]:
    titles = (
        "記録を書いたのは",
        "Q1 で選ばれた方（組ごと）",
        "Q2・Q3 の使いやすさ（書いた人ごと）",
    )
    headers = ("組", "書いたのは")
    return {
        cell.row
        for (cell,) in ws.iter_rows(max_col=1)
        if cell.value in titles or cell.value in headers
    }


def reveal(  # noqa: PLR0913 - the command line's options
    config_path: Path,
    mode: str,
    key_path: Path,
    answers_dir: Path,
    out: Path,
    *,
    partial: bool = False,
) -> list[Path]:
    """Every returned workbook's reveal, once all of the key's workbooks are back (``partial``:
    the returned ones so far)."""
    config = load_config(config_path)
    sources = config.pilot if mode == "pilot" else config.study
    if sources is None:
        msg = f"{config_path} has no {mode} section"
        raise ValueError(msg)
    key = read_key(key_path)
    stems = {k.workbook for k in key}
    returned = [
        path
        for path in sorted(answers_dir.glob("*.xlsx"))
        if not path.name.startswith("~$") and path.stem in stems
    ]
    missing = sorted(stems - {path.stem for path in returned})
    if missing and not partial:
        msg = (
            f"not every workbook is back (missing: {', '.join(missing)}); hand reveals out once all "
            "raters are done (--partial writes the returned ones, to check, not to hand out)"
        )
        raise ValueError(msg)
    records = inspector_records(load_items(sources))
    return [build_reveal(path.stem, key, path, records, out) for path in returned]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=("study", "pilot"), required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--answers", type=Path, required=True, help="the returned workbooks")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--partial", action="store_true", help="before all are back: to check, not to hand out"
    )
    args = parser.parse_args(argv)
    try:
        written = reveal(
            args.config, args.mode, args.key, args.answers, args.out, partial=args.partial
        )
    except ValueError as error:
        parser.error(str(error))
    for path in written:
        print("wrote", path)


if __name__ == "__main__":
    main()
