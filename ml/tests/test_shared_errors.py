"""Untrained models on the photographs every fine-tuned model gets wrong (shared_errors)."""

import json
from pathlib import Path

import numpy as np
import pytest

from alg.core.inspection_record.scoring import GoldRecord, gold_to_json
from cgm_ml.eval.shared_errors import load_config, main, split_by_reference


def _answer(damage_type: str) -> str:
    record = {"finding": f"主桁に{damage_type}が見られる。", "damage_type": damage_type,
              "degree": "d", "secondary": []}  # fmt: skip
    return json.dumps(record, ensure_ascii=False)


RIGHT, WRONG = _answer("腐食"), _answer("防食機能の劣化")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")


def _setup(tmp_path: Path) -> Path:
    """Two sites of four photographs of corrosion d. The reference models R1 and R2 both err on
    photo 0 and both get photos 2-3 right (photo 1: only R1 errs). U errs on photo 0 alone, as if
    the photograph were hard; V errs on photo 2 alone, unrelated to the reference's errors."""
    items, answers = [], {s: {} for s in ("R1", "R2", "U", "V")}
    for site in range(2):
        for j in range(4):
            pid = f"s{site}p{j}"
            items.append({"id": pid, "gold": gold_to_json(GoldRecord("腐食", "d")),
                          "setting": "PM", "meta": {"cluster": f"site{site}"}})  # fmt: skip
            answers["R1"][pid] = WRONG if j in (0, 1) else RIGHT
            answers["R2"][pid] = WRONG if j == 0 else RIGHT
            answers["U"][pid] = WRONG if j == 0 else RIGHT
            answers["V"][pid] = WRONG if j == 2 else RIGHT
    root = tmp_path / "v1"
    _write_jsonl(root / "rows.jsonl", items)
    for s, a in answers.items():
        _write_jsonl(
            root / s / "outputs.jsonl", [{"id": k, "completions": [v]} for k, v in a.items()]
        )
    config = tmp_path / "configs" / "shared.yaml"
    config.parent.mkdir()
    config.write_text(
        """
title: "test shared errors"
root: ../v1
items: rows.jsonl
n_boot: 100
reference: {R1: R1/outputs.jsonl, R2: R2/outputs.jsonl}
others: {U: U/outputs.jsonl, V: V/outputs.jsonl}
labels: {U: "model U"}
""",
        encoding="utf-8",
    )
    return config


def test_split_by_reference() -> None:
    correct = np.array([[False, False, True, True], [False, True, True, False]])
    hard, easy = split_by_reference(correct)
    assert hard.tolist() == [True, False, False, False]
    assert easy.tolist() == [False, False, True, False]


def test_untrained_models_on_the_hard_and_the_easy_photographs(tmp_path: Path) -> None:
    out = tmp_path / "report"
    main(["--config", str(_setup(tmp_path)), "--out", str(out)])
    report = json.loads((out / "shared_errors.json").read_text(encoding="utf-8"))
    assert (report["n"], report["n_hard"], report["n_easy"]) == (8, 2, 4)
    u, v = report["systems"]["U"], report["systems"]["V"]
    assert (u["hard"]["estimate"], u["easy"]["estimate"]) == (0.0, 1.0)  # fails where they fail
    assert u["difference"]["estimate"] == 1.0
    assert (v["hard"]["estimate"], v["easy"]["estimate"]) == (1.0, 0.5)  # its own errors
    assert v["difference"]["estimate"] == pytest.approx(-0.5)
    assert "| model U |" in (out / "shared_errors.md").read_text(encoding="utf-8")


def test_a_system_in_both_lists_is_refused(tmp_path: Path) -> None:
    config = _setup(tmp_path)
    text = config.read_text(encoding="utf-8").replace("U: U/outputs.jsonl", "R1: R1/outputs.jsonl")
    config.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="both in the reference group"):
        load_config(config)
