"""Paired comparison: the better system wins with an interval clear of zero; ties are ties."""

import json
import math
from pathlib import Path
from typing import Any

import pytest

from cgm_ml.datasets.synthetic import write_synthetic_dataset
from cgm_ml.eval.compare import compare, main


def _items(tmp_path: Path, n: int = 40) -> list[dict[str, Any]]:
    path = write_synthetic_dataset(tmp_path / "synth", n=n, seed=5)
    items = []
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        row = json.loads(line)
        row["id"] = f"it-{index}"
        row["meta"] = {"cluster": f"bridge-{index // 4}"}
        items.append(row)
    return items


def test_gold_beats_garbage_and_equals_itself(tmp_path: Path) -> None:
    items = _items(tmp_path)
    gold = {item["id"]: item["messages"][-1]["content"] for item in items}
    garbage = {item["id"]: "not json" for item in items}
    better = compare(items, garbage, gold, n_boot=300)
    acc = better["type_accuracy"]
    assert acc["a"] == pytest.approx(0.0) and acc["b"] == pytest.approx(1.0)
    assert acc["difference"]["low"] > 0 and acc["p_value"] < 0.05
    assert better["rule_violation_rate"]["b"] == 0.0
    same = compare(items, gold, gold, n_boot=300)
    estimates = [entry["difference"]["estimate"] for entry in same.values()]
    assert all(math.isnan(e) or e == pytest.approx(0.0) for e in estimates)  # NaN: no such case
    assert any(math.isnan(e) for e in estimates)  # e.g. no severe case among synthetic rows
    assert same["type_accuracy"]["p_value"] == pytest.approx(1.0)


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    items = _items(tmp_path, 16)
    rows = tmp_path / "rows.jsonl"
    rows.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items), encoding="utf-8"
    )
    for name, outputs in (
        ("a", {r["id"]: "" for r in items}),
        ("b", {r["id"]: r["messages"][-1]["content"] for r in items}),
    ):
        (tmp_path / f"{name}.jsonl").write_text(
            "".join(
                json.dumps({"id": k, "completions": [v]}, ensure_ascii=False) + "\n"
                for k, v in outputs.items()
            ),
            encoding="utf-8",
        )
    out = tmp_path / "cmp.json"
    main(
        [
            "--items",
            str(rows),
            "--a",
            str(tmp_path / "a.jsonl"),
            "--b",
            str(tmp_path / "b.jsonl"),
            "--names",
            "E1",
            "E6",
            "--out",
            str(out),
            "--n-boot",
            "200",
            "--ratio-margin",
            "0.8",
        ]
    )
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["a"] == "E1" and report["n"] == 16
    sur = report["metrics"]["severe_undercall_rate"]
    assert sur["ratio"]["estimate"] == sur["b"] / sur["a"]
    assert sur["ratio_p_value"]["margin"] == 0.8
    assert "type_accuracy" in capsys.readouterr().out


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
    return path


def test_items_b_scores_b_on_its_own_rows_of_the_same_photos(tmp_path: Path) -> None:
    items = _items(tmp_path, 16)
    other = [
        {**row, "messages": [*row["messages"][:-1], {"role": "user", "content": "x"}]}
        for row in items
    ]  # same ids and golds, another prompt
    gold = {item["id"]: item["messages"][-1]["content"] for item in items}
    result = compare(items, gold, gold, items_b=other, n_boot=100)
    assert result["type_accuracy"]["b"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="same ids"):
        compare(items, gold, gold, items_b=other[::-1], n_boot=100)


def test_cli_items_b_restricts_a_to_bs_photos(tmp_path: Path) -> None:
    items = _items(tmp_path, 16)
    rows = _write_jsonl(tmp_path / "rows.jsonl", items)
    subset = _write_jsonl(tmp_path / "rows_b.jsonl", items[4:])
    answers = [{"id": r["id"], "completions": [r["messages"][-1]["content"]]} for r in items]
    outputs = _write_jsonl(tmp_path / "out.jsonl", answers)
    out = tmp_path / "cmp.json"
    main(["--items", str(rows), "--items-b", str(subset), "--a", str(outputs), "--b",
          str(outputs), "--out", str(out), "--n-boot", "100"])  # fmt: skip
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["n"] == 12
