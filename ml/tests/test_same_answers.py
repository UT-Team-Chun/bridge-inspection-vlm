import json
from pathlib import Path

from alg.core.inspection_record.schema import Setting
from cgm_ml.eval.same_answers import label, main, same_answers

A = '{"finding": "主桁に腐食が見られる。", "damage_type": "腐食", "degree": "c", "secondary": []}'
B = '{"finding": "主桁に腐食がある。", "damage_type": "腐食", "degree": "c", "secondary": []}'
C = '{"finding": "主桁に腐食が見られる。", "damage_type": "腐食", "degree": "d", "secondary": []}'


def test_label_parses_type_and_grade_or_none() -> None:
    assert label(A, Setting.PM) == ("腐食", "c")
    assert label("not json", Setting.PM) is None


def test_same_answers_counts_text_and_labels() -> None:
    items = [{"id": str(i), "setting": "PM"} for i in range(4)]
    a = {"0": A, "1": A, "2": A, "3": "x"}
    b = {"0": A, "1": B, "2": C, "3": "y"}  # same; same label; other grade; both unparsed
    out = same_answers(items, a, b)
    assert out == {"photos": 4, "identical_text": 0.25, "identical_label": 0.75}


def test_cli(tmp_path: Path) -> None:
    (tmp_path / "rows.jsonl").write_text(json.dumps({"id": "0", "setting": "PM"}) + "\n", "utf-8")
    for name, text in (("a", A), ("b", C)):
        (tmp_path / f"{name}.jsonl").write_text(
            json.dumps({"id": "0", "completions": [text]}, ensure_ascii=False) + "\n", "utf-8"
        )
    config = tmp_path / "same.yaml"
    config.write_text(
        "root: .\nitems: rows.jsonl\npairs:\n- id: p\n  a: a.jsonl\n  b: b.jsonl\n", "utf-8"
    )
    out = tmp_path / "out" / "same.json"
    main(["--config", str(config), "--out", str(out)])
    assert json.loads(out.read_text("utf-8"))["pairs"]["p"]["identical_label"] == 0.0
