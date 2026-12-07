"""Tests for the JSCE paper's agreement and error-location report (cgm_ml.eval.agreement)."""

import json
from pathlib import Path

import numpy as np
import pytest

from alg.core.inspection_record.scoring import GoldRecord, gold_to_json
from alg.core.inspection_record.taxonomy import NO_DAMAGE
from cgm_ml.eval.agreement import (
    evaluate,
    kappa,
    load_config,
    main,
    pattern_counts,
    records_ceiling,
)
from cgm_ml.eval.score import score_rows


def _answer(damage_type: str, degree: str) -> str:
    finding = "損傷なし。" if damage_type == NO_DAMAGE else f"主桁に{damage_type}が見られる。"
    record = {"finding": finding, "damage_type": damage_type, "degree": degree, "secondary": []}
    return json.dumps(record, ensure_ascii=False)


RIGHT_SEVERE, RIGHT_NONE = _answer("腐食", "d"), _answer(NO_DAMAGE, "a")
WRONG = _answer("防食機能の劣化", "d")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")


def _setup(tmp_path: Path) -> Path:
    """Four sites of five photos: corrosion d on photos 0-2, no damage on 3-4.

    Photo 0 kept its grade since the previous inspection (its finding says so), photo 1 changed
    it, the rest have no previous record. A errs on photo 0 of each site and B on photo 1, so they
    never err together; C and D both give the same wrong type on photos 0 and 1 (grade d, right).
    """
    items, answers = [], {s: {} for s in "ABCD"}
    for site in range(4):
        for j in range(5):
            gold = GoldRecord("腐食", "d") if j < 3 else GoldRecord(NO_DAMAGE, "a")
            previous = {0: "d", 1: "c"}.get(j)
            pid = f"s{site}p{j}"
            meta = {"cluster": f"site{site}", "previous_degree": previous}
            if j == 0:  # the inspector wrote that the damage has not progressed
                meta |= {"progression": "no_change", "progression_source": "memo"}
            item = {"id": pid, "gold": gold_to_json(gold), "setting": "PM", "meta": meta}
            if j < 3:  # the inspector's finding of a damaged photo
                item["target"] = RIGHT_SEVERE
            items.append(item)
            right = RIGHT_SEVERE if j < 3 else RIGHT_NONE
            answers["A"][pid] = WRONG if j == 0 else right
            answers["B"][pid] = WRONG if j == 1 else right
            answers["C"][pid] = answers["D"][pid] = WRONG if j in (0, 1) else right
    root = tmp_path / "v1"
    _write_jsonl(root / "rows.jsonl", items)
    for s, a in answers.items():
        _write_jsonl(
            root / s / "outputs.jsonl", [{"id": k, "completions": [v]} for k, v in a.items()]
        )
    config = tmp_path / "configs" / "agreement.yaml"
    config.parent.mkdir()
    config.write_text(
        """
title: "test agreement"
root: ../v1
items: rows.jsonl
n_boot: 200
min_support: 1
baseline: C
groups:
  first: {A: A/outputs.jsonl, B: B/outputs.jsonl}
  last: {C: C/outputs.jsonl, D: D/outputs.jsonl}
labels: {C: "model C"}
""",
        encoding="utf-8",
    )
    return config


def test_patterns_and_kappa_from_cell_counts() -> None:
    correct = np.array([[True, False, True, False], [True, False, False, True]])
    _, counts = pattern_counts(correct, ["a", "a", "b", "b"])
    assert counts.shape == (2, 1, 4) and counts.sum() == 4
    pooled = counts.sum(axis=0)
    # both right once, both wrong once, each wrong alone once: chance agreement, kappa 0
    assert kappa(0, 1, 2)(pooled) == pytest.approx(0.0)
    assert kappa(0, 0, 2)(pooled) == pytest.approx(1.0)


def test_errors_shared_by_the_last_group_and_not_by_the_first(tmp_path: Path) -> None:
    report = evaluate(load_config(_setup(tmp_path)))
    first, last = report["J2"]["groups"]["first"], report["J2"]["groups"]["last"]
    assert last["mean_kappa"]["estimate"] == pytest.approx(1.0)
    assert last["all_wrong"]["estimate"] == pytest.approx(0.4)  # photos 0 and 1 of every site
    assert last["independent_all_wrong"]["estimate"] == pytest.approx(0.16)
    assert last["all_wrong_same_answer"]["estimate"] == pytest.approx(1.0)
    assert last["n_wrong"] == {"0": 12, "1": 0, "2": 8}
    # A and B never err together: kappa (0.6 - 0.68) / 0.32
    assert first["mean_kappa"]["estimate"] == pytest.approx(-0.25)
    assert first["all_wrong"]["estimate"] == 0.0 and first["all_wrong_same_answer"] is None
    assert report["J2"]["mean_kappa_difference"]["estimate"] == pytest.approx(1.25)
    # C and D err on the same photographs: each one's errors are all shared; A's and B's never are
    given = last["all_wrong_given_wrong"]
    assert given["systems"]["C"]["estimate"] == pytest.approx(1.0)
    assert given["mean"]["estimate"] == pytest.approx(1.0)
    assert first["all_wrong_given_wrong"]["mean"]["estimate"] == 0.0


def test_equivalence_and_error_locations(tmp_path: Path) -> None:
    report = evaluate(load_config(_setup(tmp_path)))
    d = report["J1"]["D"]["type_accuracy"]  # D answers as C does
    assert (d["estimate"], d["low"], d["high"], d["equivalent"]) == (0.0, 0.0, 0.0, True)
    by_change = report["J3"]["by_change"]["C"]
    assert by_change["grade kept"]["estimate"] == 0.0 and by_change["grade kept"]["n"] == 4
    assert by_change["grade changed"]["estimate"] == 0.0
    assert by_change["no previous record"]["estimate"] == 1.0
    by_type = report["J3"]["by_type"]["C"]
    assert (
        by_type["腐食"]["estimate"] == pytest.approx(1 / 3)
        and by_type[NO_DAMAGE]["estimate"] == 1.0
    )
    top = report["J3"]["confusions"]["top"][0]
    assert (top["gold"], top["predicted"], top["per_system"]) == ("腐食", "防食機能の劣化", 8.0)


def test_review_the_answers_most_often_wrong_first(tmp_path: Path) -> None:
    report = evaluate(load_config(_setup(tmp_path)))
    first = report["review"]["points"][
        0
    ]  # C and D answer 防食機能の劣化 only where they are wrong
    assert first == {"answer": "防食機能の劣化", "reviewed": pytest.approx(0.4), "caught": 1.0}
    assert report["J3"]["confusions"]["within_family"] == 1.0  # corrosion and coating: one family


def test_findings_against_the_inspectors(tmp_path: Path) -> None:
    report = evaluate(load_config(_setup(tmp_path)))
    f = report["findings"]
    assert f["n"] == 12  # photos 0-2 of the four sites
    assert f["reference_template"] == 1.0  # 主桁に腐食が見られる。
    assert f["C"]["exact"]["estimate"] == pytest.approx(4 / 12)  # right only on photo 2
    assert f["A"]["exact"]["estimate"] == pytest.approx(8 / 12)  # wrong only on photo 0
    assert 0 < f["C"]["char_f"]["estimate"] < 1


def test_grades_against_copying_the_previous_record(tmp_path: Path) -> None:
    records = evaluate(load_config(_setup(tmp_path)))["records"]
    every = records["with_previous"]  # photos 0 and 1 of the four sites
    assert (every["n"], every["n_sites"]) == (8, 4)
    assert every["copy_previous"]["exact"]["estimate"] == 0.5  # photo 1's grade changed (c -> d)
    assert every["systems"]["C"]["exact"]["estimate"] == 1.0  # wrong type, right grade d
    unchanged = records["stated_no_progression"]  # photo 0: the inspector agrees with themself
    assert unchanged["n"] == 4 and unchanged["copy_previous"]["exact"]["estimate"] == 1.0


def test_records_without_the_photographs_graded_a_both_times() -> None:
    gold = {"d": GoldRecord("腐食", "d"), "a": GoldRecord(NO_DAMAGE, "a")}
    items = [
        {"id": f"p{i}", "gold": gold_to_json(gold[now]), "setting": "PM",
         "meta": {"cluster": f"site{i % 2}", "previous_degree": before}}
        for i, (now, before) in enumerate([("d", "d"), ("d", "c"), ("a", "a"), ("a", "a")])
    ]  # fmt: skip
    answers = {"p0": RIGHT_SEVERE, "p1": RIGHT_SEVERE, "p2": RIGHT_NONE, "p3": RIGHT_NONE}
    records = records_ceiling({"S": score_rows(items, answers)}, items, ["s0", "s1"] * 2, 50)
    assert records["with_previous"]["n"] == 4
    assert records["with_previous"]["copy_previous"]["exact"]["estimate"] == 0.75
    damaged = records["with_previous_damage"]  # a -> a dropped: the agreement is lower
    assert damaged["n"] == 2 and damaged["copy_previous"]["exact"]["estimate"] == 0.5


def test_main_writes_the_report_and_checks_the_config(tmp_path: Path) -> None:
    config = _setup(tmp_path)
    out = tmp_path / "report"
    main(["--config", str(config), "--out", str(out)])
    text = (out / "agreement.md").read_text(encoding="utf-8")
    assert "## J1" in text and "| model C と D |" in text
    assert json.loads((out / "agreement.json").read_text(encoding="utf-8"))["n"] == 20
    bad = config.read_text(encoding="utf-8").replace("baseline: C", "baseline: A")
    config.write_text(bad, encoding="utf-8")
    with pytest.raises(ValueError, match="not in the last group"):
        load_config(config)
