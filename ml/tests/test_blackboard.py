import json
from pathlib import Path

import pytest

from cgm_ml.eval import blackboard as bb


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ('{"blackboard": true, "text": "主桁 腐食 程度 d"}', (True, "主桁 腐食 程度 d", True)),
        ('```json\n{"blackboard": false, "text": ""}\n```', (False, "", True)),
        ('{"blackboard": true, "text": ""}', (True, "", True)),
        ("黒板は見えません", (False, "", False)),
        ('{"blackboard": "yes"}', (False, "", True)),
    ],
)
def test_parse_detection(reply: str, expected: tuple[bool, str, bool]) -> None:
    assert bb.parse_detection(reply) == expected


@pytest.mark.parametrize(
    ("text", "names"),
    [
        ("○○橋 主桁 G1 腐食", True),
        ("判定 c", True),
        ("程度：ｅ", True),
        ("d判定", True),
        ("○○橋 P1 2024.10.03", False),
        ("Ab 区間", False),
        ("損傷なし", True),
    ],
)
def test_names_answer(text: str, names: bool) -> None:
    assert bb.names_answer(text) is names


def test_main_writes_the_subsets(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rows = tmp_path / "rows.jsonl"
    rows.write_text(
        "".join(json.dumps({"id": i}) + "\n" for i in ("a", "b", "c")), encoding="utf-8"
    )
    det = tmp_path / "det.jsonl"
    replies = {
        "a": '{"blackboard": true, "text": "腐食 d"}',
        "b": '{"blackboard": true, "text": "橋名だけ"}',
        "c": '{"blackboard": false, "text": ""}',
    }
    det.write_text(
        "".join(
            json.dumps({"id": k, "completions": [v]}, ensure_ascii=False) + "\n"
            for k, v in replies.items()
        ),  # fmt: skip
        encoding="utf-8",
    )
    bb.main(["--rows", str(rows), "--detections", str(det)])
    nobb = [json.loads(x)["id"] for x in (tmp_path / "rows_nobb.jsonl").read_text().splitlines()]
    noans = [json.loads(x)["id"] for x in (tmp_path / "rows_noans.jsonl").read_text().splitlines()]
    assert nobb == ["c"] and noans == ["b", "c"]
    counts = json.loads(capsys.readouterr().out)
    assert counts["board"] == 2 and counts["answer_on_board"] == 1


def test_parse_marks_and_classify() -> None:
    reply = (
        '```json\n{"blackboard": false, "marks": true, "crack_scale": false, "text": "0.2"}\n```'
    )
    assert bb.parse_marks(reply) == {"board": False, "marks": True, "scale": False, "words": "0.2",
                                  "parsed": True}  # fmt: skip
    assert bb.parse_marks("no json")["parsed"] is False
    nothing = '{"blackboard": false, "marks": false, "crack_scale": false, "text": "ignored"}'
    assert bb.parse_marks(nothing)["words"] == ""
    labels = bb.classify_marks({
        "a": reply,
        "b": '{"blackboard": true, "marks": false, "crack_scale": false, "text": "腐食 程度 c"}',
        "c": '{"blackboard": false, "marks": false, "crack_scale": true, "text": ""}',
        "d": nothing,
    })  # fmt: skip
    assert {k: (v["any"], v["number"], v["answer"]) for k, v in labels.items()} == {
        "a": (True, True, False),
        "b": (True, False, True),
        "c": (True, False, False),
        "d": (False, False, False),
    }
