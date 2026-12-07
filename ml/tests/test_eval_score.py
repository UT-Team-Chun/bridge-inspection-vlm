"""Tests for scoring batch outputs and aggregating metrics with cluster intervals."""

import json
from pathlib import Path
from typing import Any

import pytest

from cgm_ml.datasets.synthetic import write_synthetic_dataset
from cgm_ml.eval.score import aggregate, read_outputs, score_rows


def _items(tmp_path: Path, n: int = 24) -> list[dict[str, Any]]:
    path = write_synthetic_dataset(tmp_path / "synth", n=n, seed=3)
    items = []
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        row = json.loads(line)
        row["id"] = f"it-{index}"
        row["meta"] = {"cluster": f"bridge-{index // 4}"}
        items.append(row)
    return items


def test_gold_targets_score_perfectly(tmp_path: Path) -> None:
    items = _items(tmp_path)
    outputs = {item["id"]: item["messages"][-1]["content"] for item in items}
    metrics = aggregate(score_rows(items, outputs), n_boot=200)
    assert metrics["n"] == 24
    assert metrics["n_clusters"] == 6
    assert metrics["type_accuracy"]["estimate"] == pytest.approx(1.0)
    assert metrics["family_accuracy"]["estimate"] == pytest.approx(1.0)
    assert metrics["degree_within_one"]["estimate"] == pytest.approx(1.0)
    assert metrics["strict_format_rate"] == 1.0
    assert metrics["mean_reward"] == pytest.approx(1.0)
    assert metrics["rule_violation_rate"]["estimate"] == 0.0
    assert set(metrics["consistency_pass"]) >= {"C1", "C2", "C5", "H1", "H2", "H3"}


def test_always_no_damage_misses_every_severe_case(tmp_path: Path) -> None:
    items = _items(tmp_path)
    no_damage = json.dumps(
        {"finding": "損傷なし。", "damage_type": "損傷なし", "degree": "a", "secondary": []},
        ensure_ascii=False,
    )
    rows = score_rows(items, {item["id"]: no_damage for item in items})
    metrics = aggregate(rows, n_boot=200)
    assert metrics["type_accuracy"]["estimate"] == 0.0
    assert metrics["n_severe"] > 0
    assert metrics["severe_undercall_rate"]["estimate"] == pytest.approx(1.0)
    assert metrics["n_no_damage"] == 0


def test_unreadable_and_fenced_outputs(tmp_path: Path) -> None:
    items = _items(tmp_path, n=8)
    outputs = {
        item["id"]: "```json\n" + item["messages"][-1]["content"] + "\n```" for item in items
    }
    outputs[items[0]["id"]] = "腐食があります"
    rows = score_rows(items, outputs)
    metrics = aggregate(rows, n_boot=100)
    assert metrics["strict_format_rate"] == 0.0
    assert metrics["lenient_format_rate"] == pytest.approx(7 / 8)
    assert metrics["type_accuracy"]["estimate"] == pytest.approx(7 / 8)
    missing = score_rows(items[:1], {})
    assert not missing[0].score.format_ok


def test_read_outputs_takes_the_first_completion(tmp_path: Path) -> None:
    path = tmp_path / "outputs.jsonl"
    path.write_text(
        '{"id": "a", "completions": ["x", "y"]}\n{"id": "b", "completions": []}\n',
        encoding="utf-8",
    )
    assert read_outputs(path) == {"a": "x", "b": ""}
