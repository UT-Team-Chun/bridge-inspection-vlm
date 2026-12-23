"""E0 prior baseline and the previous-inspection ceiling."""

import json
from pathlib import Path
from typing import Any

import pytest

from alg.core.inspection_record.members import MemberClass
from alg.core.inspection_record.schema import Progression, Setting, parse_completion
from alg.core.inspection_record.scoring import GoldRecord, gold_to_json
from alg.core.inspection_record.taxonomy import NO_DAMAGE, Material
from cgm_ml.eval.baselines import (
    ceiling,
    fit_prior,
    grade_steps,
    knn_label,
    main,
    prior_completion,
)

STEEL_GIRDER = (MemberClass.MAIN_GIRDER, Material.STEEL)
CONCRETE_GIRDER = (MemberClass.MAIN_GIRDER, Material.CONCRETE)
DECK = (MemberClass.DECK, Material.CONCRETE)


def row(
    i: int,
    damage_type: str,
    degree: str,
    where: tuple[MemberClass, Material],
    *,
    previous: str | None = None,
    progression: Progression | None = None,
    source: str = "memo",
    setting: Setting = Setting.PM,
) -> dict[str, Any]:
    gold = GoldRecord(
        damage_type, degree, member_class=where[0], material=where[1], progression=progression
    )
    meta = {
        "cluster": f"c{i % 3}",
        "member": "主桁" if where[0] is MemberClass.MAIN_GIRDER else "床版",
        "previous_degree": previous,
        "progression_source": source,
    }
    return {"id": f"r{i}", "setting": setting.value, "gold": gold_to_json(gold), "meta": meta}


def test_prior_takes_the_most_frequent_label_with_fallbacks() -> None:
    train = [
        row(0, "腐食", "c", STEEL_GIRDER),
        row(1, "腐食", "c", STEEL_GIRDER),
        row(2, "防食機能の劣化", "e", STEEL_GIRDER),
        row(3, "ひびわれ", "b", CONCRETE_GIRDER),
        row(4, NO_DAMAGE, "a", DECK),
        row(5, NO_DAMAGE, "a", DECK),
        row(6, "床版ひびわれ", "c", DECK),
    ]
    model = fit_prior(train)
    assert model.label(
        GoldRecord("x", "a", member_class=STEEL_GIRDER[0], material=STEEL_GIRDER[1])
    ) == ("腐食", "c")
    # unseen material for a known member class: the member class's mode (腐食 c: 2 of 4)
    other = GoldRecord("x", "a", member_class=MemberClass.MAIN_GIRDER, material=Material.OTHER)
    assert model.label(other) == ("腐食", "c")
    # unseen member class: the overall mode; 腐食 c and 損傷なし a tie at 2, sorted order decides
    pier = GoldRecord("x", "a", member_class=MemberClass.PIER, material=Material.CONCRETE)
    assert model.label(pier) == (NO_DAMAGE, "a")
    text = prior_completion(model, row(9, "腐食", "d", STEEL_GIRDER))
    parsed = parse_completion(text, Setting.PM).output
    assert parsed is not None
    assert (parsed.finding, parsed.damage_type, parsed.degree) == (
        "主桁に腐食が見られる。",
        "腐食",
        "c",
    )
    none = parse_completion(prior_completion(model, row(10, "うき", "e", DECK)), Setting.PM).output
    assert none is not None
    assert (none.finding, none.damage_type, none.degree) == ("損傷なし。", NO_DAMAGE, "a")
    with pytest.raises(ValueError, match="no train rows"):
        fit_prior([])


def test_prior_renders_every_setting() -> None:
    model = fit_prior([row(0, "腐食", "c", STEEL_GIRDER)])
    p = parse_completion(
        prior_completion(model, row(1, "腐食", "c", STEEL_GIRDER, setting=Setting.P)), Setting.P
    )
    assert p.output is not None and p.output.member == "主桁"
    pmr = row(2, "腐食", "c", STEEL_GIRDER, setting=Setting.PMR)
    out = parse_completion(prior_completion(model, pmr), Setting.PMR).output
    assert out is not None and out.progression is Progression.NO_CHANGE
    bare = {**row(3, "腐食", "c", STEEL_GIRDER), "meta": {}}
    assert "主桁・主構に腐食" in prior_completion(model, bare)


def test_ceiling_uses_only_the_inspectors_own_no_progression_notes() -> None:
    rows = [
        row(0, "腐食", "c", STEEL_GIRDER, previous="c", progression=Progression.NO_CHANGE),
        row(1, "腐食", "d", STEEL_GIRDER, previous="c", progression=Progression.NO_CHANGE),
        row(2, "腐食", "e", STEEL_GIRDER, previous="c", progression=Progression.PROGRESSED),
        # derived from the degree change: circular, so not in the no-progression subset
        row(
            3,
            "腐食",
            "c",
            STEEL_GIRDER,
            previous="c",
            progression=Progression.NO_CHANGE,
            source="degree_change",
        ),
        row(4, "腐食", "c", STEEL_GIRDER, previous=None),
        row(5, NO_DAMAGE, "a", DECK, previous="a", progression=Progression.NO_CHANGE),
    ]
    pm_row = row(6, "腐食", "c", STEEL_GIRDER, previous="c")  # setting PM: the gold has no label
    pm_row["meta"]["progression"] = "no_change"
    rows.append(pm_row)
    report = ceiling(rows, n_boot=200)
    every, stated = report["copy_previous"], report["stated_no_progression"]
    assert every["n"] == 6 and stated["n"] == 4
    assert every["exact_agreement"]["estimate"] == pytest.approx(4 / 6)
    assert stated["exact_agreement"]["estimate"] == pytest.approx(3 / 4)
    assert stated["confusion_current_by_previous"][3][2] == 1  # current d, previous c
    assert 0 < stated["qwk"]["estimate"] < 1
    assert ceiling([])["copy_previous"] == {"n": 0, "n_clusters": 0}


def test_ceiling_without_no_damage_pairs_and_the_steps_of_a_change() -> None:
    rows = [
        row(0, NO_DAMAGE, "a", DECK, previous="a"),  # no damage twice: agrees trivially
        row(1, NO_DAMAGE, "a", DECK, previous="a"),
        row(2, "腐食", "d", STEEL_GIRDER, previous="d"),
        row(3, "腐食", "d", STEEL_GIRDER, previous="c"),  # one step on a-e
        row(4, "亀裂", "e", STEEL_GIRDER, previous="c"),  # one step on a, c, e
        row(5, "腐食", "e", STEEL_GIRDER, previous="b"),  # three steps
        row(6, NO_DAMAGE, "a", DECK, previous="c"),  # repaired: no type now, scale unknown
    ]
    report = ceiling(rows, n_boot=50)
    assert report["copy_previous"]["exact_agreement"]["estimate"] == pytest.approx(3 / 7)
    damage = report["copy_previous_with_damage"]
    assert damage["n"] == 5 and damage["exact_agreement"]["estimate"] == pytest.approx(1 / 5)
    assert report["grade_changes"]["copy_previous"] == {
        "changed": 4,
        "scale_known": 3,
        "one_step": 2,
    }
    assert grade_steps("亀裂", "e", "c") == 1 and grade_steps("腐食", "e", "c") == 2
    assert grade_steps(NO_DAMAGE, "a", "c") is None and grade_steps("亀裂", "b", "c") is None


def test_cli(tmp_path: Path) -> None:
    train, items = tmp_path / "train.jsonl", tmp_path / "items.jsonl"
    train.write_text(json.dumps(row(0, "腐食", "c", STEEL_GIRDER)) + "\n\n", encoding="utf-8")
    items.write_text(
        "".join(
            json.dumps(r, ensure_ascii=False) + "\n"
            for r in (
                row(1, "腐食", "d", STEEL_GIRDER, previous="d", progression=Progression.NO_CHANGE),
                row(2, "腐食", "c", STEEL_GIRDER, previous="c", progression=Progression.NO_CHANGE),
            )
        ),
        encoding="utf-8",
    )
    out = tmp_path / "e0" / "outputs.jsonl"
    main(["prior", "--train", str(train), "--items", str(items), "--out", str(out)])
    records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in records] == ["r1", "r2"] and len(records[0]["completions"]) == 1
    report_path = tmp_path / "ceiling.json"
    main(["ceiling", "--items", str(items), "--out", str(report_path), "--n-boot", "50"])
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["stated_no_progression"]["exact_agreement"]["estimate"] == 1.0


def test_knn_label_votes_the_type_then_its_degree_ties_to_the_nearer() -> None:
    near_first = [
        ("腐食", "c"),
        ("ひびわれ", "b"),
        ("腐食", "d"),
        ("ひびわれ", "c"),
        ("腐食", "d"),
    ]
    assert knn_label(near_first) == ("腐食", "d")  # 3 腐食; among them d twice
    assert knn_label([("ひびわれ", "b"), ("腐食", "c")]) == ("ひびわれ", "b")  # a tie: the nearer
    assert knn_label([("腐食", "c"), ("腐食", "e"), ("ひびわれ", "b")]) == ("腐食", "c")
    with pytest.raises(ValueError, match="no neighbours"):
        knn_label([])


def test_knn_cli_writes_the_neighbours_majority(tmp_path: Path) -> None:
    train = tmp_path / "train.jsonl"
    train.write_text(
        "".join(
            json.dumps(r, ensure_ascii=False) + "\n"
            for r in (
                row(10, "腐食", "d", STEEL_GIRDER),
                row(11, "腐食", "d", STEEL_GIRDER),
                row(12, NO_DAMAGE, "a", DECK),
            )
        ),
        encoding="utf-8",
    )
    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps(row(1, "腐食", "c", STEEL_GIRDER)) + "\n", encoding="utf-8")
    neighbors = tmp_path / "knn.jsonl"
    neighbors.write_text(
        json.dumps({"id": "r1", "neighbors": ["r12", "r10", "r11"], "scores": [0.9, 0.8, 0.7]})
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "e0_knn" / "outputs.jsonl"
    main(["knn", "--train", str(train), "--items", str(items), "--neighbors", str(neighbors),
          "--out", str(out)])  # fmt: skip
    record = json.loads(out.read_text(encoding="utf-8"))
    parsed = parse_completion(record["completions"][0], Setting.PM).output
    assert record["id"] == "r1" and parsed is not None
    assert (parsed.damage_type, parsed.degree) == ("腐食", "d")
