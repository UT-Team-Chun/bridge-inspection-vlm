"""Photographs with an inspection board, and those whose board names the answer (plan R-4 (g);
added after gate G4, pre-registration change log 2026-10-22). Described, not tested.

    cd ml && PYTHONPATH=src:../alg uv run python -m cgm_ml.eval.blackboard \\
        --rows ../data/derived/inspection_vlm/v1/export/test_id/rows.jsonl \\
        --detections ../data/derived/inspection_vlm/v1/eval/test-bb-id/outputs.jsonl

The base model (Qwen3.8-27B, zero-shot, BF16) was asked whether an inspection board (a blackboard,
whiteboard or a written sheet) is in the photograph and to copy what it can read
(``cgm_ml.prompt_variants`` BLACKBOARD). The rules, fixed before the outputs were read:

- a photograph *has a board* when the reply parses as JSON with ``blackboard`` true; an unreadable
  reply counts as no board (and is counted);
- a board *names the answer* when its text holds a damage type of the vocabulary (or one of its
  spelling variants), or a grade written as a grade: 程度・判定・評価・区分 followed by a letter a-e
  (ASCII or full width), or a letter a-e followed by 判定.

It writes, next to the rows file, ``rows_nobb.jsonl`` (photographs with no board) and
``rows_noans.jsonl`` (photographs whose board, if any, does not name the answer), for
``restrict_to`` in a progress config, and prints the counts.
"""

import argparse
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from alg.core.inspection_record.taxonomy import _NAME_VARIANTS, OUTPUT_TYPE_VOCABULARY

GRADE = re.compile(
    r"(程度|判定|評価|区分)\s*[:：]?\s*[a-eａ-ｅA-EＡ-Ｅ](?![a-zａ-ｚA-ZＡ-Ｚ])|[a-eａ-ｅ]\s*判定"
)
NAMES: tuple[str, ...] = tuple(
    sorted({*OUTPUT_TYPE_VOCABULARY, *_NAME_VARIANTS}, key=len, reverse=True)
)


def parse_detection(text: str) -> tuple[bool, str, bool]:
    """(has a board, its text, the reply parsed) from one reply."""
    body = text.strip()
    if body.startswith("```"):
        body = body.strip("`").removeprefix("json").strip()
    start, end = body.find("{"), body.rfind("}")
    if start < 0 or end <= start:
        return False, "", False
    try:
        data = json.loads(body[start : end + 1])
    except json.JSONDecodeError:
        return False, "", False
    board = data.get("blackboard") is True
    words = data.get("text")
    return board, str(words) if board and words else "", True


NUMBER = re.compile(r"[0-9０-９]")


def parse_marks(text: str) -> dict[str, Any]:
    """One reply to ``prompt_variants`` MARKS: the board, marks on the member, a crack scale, the
    text read, whether the reply parsed. An unreadable reply counts as none of them."""
    body = text.strip()
    if body.startswith("```"):
        body = body.strip("`").removeprefix("json").strip()
    start, end = body.find("{"), body.rfind("}")
    data: dict[str, Any] = {}
    if 0 <= start < end:
        try:
            data = json.loads(body[start : end + 1])
        except json.JSONDecodeError:
            data = {}
    parsed = isinstance(data, dict) and bool(data)
    seen = {k: parsed and data.get(k) is True for k in ("blackboard", "marks", "crack_scale")}
    words = str(data.get("text") or "") if parsed and any(seen.values()) else ""
    return {"board": seen["blackboard"], "marks": seen["marks"], "scale": seen["crack_scale"],
            "words": words, "parsed": parsed}  # fmt: skip


def classify_marks(detections: Mapping[str, str]) -> dict[str, dict[str, Any]]:
    """Per photograph: ``any`` (a board, marks or a crack scale), ``number`` (a digit is legible in
    them), ``answer`` (they name a damage type or write a grade), and the parts."""
    out = {}
    for item_id, reply in detections.items():
        m = parse_marks(reply)
        out[item_id] = {**m, "any": m["board"] or m["marks"] or m["scale"],
                        "number": NUMBER.search(m["words"]) is not None,
                        "answer": names_answer(m["words"])}  # fmt: skip
    return out


def names_answer(text: str) -> bool:
    """Whether a board's text names a damage type or writes a grade."""
    return any(name in text for name in NAMES) or GRADE.search(text) is not None


def classify(detections: Mapping[str, str]) -> dict[str, dict[str, Any]]:
    out = {}
    for item_id, reply in detections.items():
        board, words, parsed = parse_detection(reply)
        out[item_id] = {"board": board, "answer": board and names_answer(words), "parsed": parsed}
    return out


def _first_completion(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            out[str(record["id"])] = (record.get("completions") or [""])[0]
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    args = parser.parse_args(argv)
    labels = classify(_first_completion(args.detections))
    lines = [line for line in args.rows.read_text(encoding="utf-8").splitlines() if line.strip()]
    nobb, noans, missing = [], [], 0
    for line in lines:
        item_id = str(json.loads(line)["id"])
        label = labels.get(item_id)
        if label is None:
            missing += 1
            continue
        if not label["board"]:
            nobb.append(line)
        if not label["answer"]:
            noans.append(line)
    if missing:
        raise SystemExit(f"{missing} rows have no detection: run the detector on every row")
    for name, kept in (("rows_nobb.jsonl", nobb), ("rows_noans.jsonl", noans)):
        (args.rows.parent / name).write_text("\n".join(kept) + "\n", encoding="utf-8")
    counts = {
        "photos": len(lines),
        "board": sum(v["board"] for v in labels.values()),
        "answer_on_board": sum(v["answer"] for v in labels.values()),
        "unparsed": sum(not v["parsed"] for v in labels.values()),
        "rows_nobb": len(nobb),
        "rows_noans": len(noans),
    }
    print(json.dumps(counts, ensure_ascii=False))


if __name__ == "__main__":
    main()
