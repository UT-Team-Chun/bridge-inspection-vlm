"""The expert study's analysis: statistics, rater agreement, usability, automatic evaluation."""

import json
import math
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from openpyxl import load_workbook
from PIL import Image

from alg.core.training.enums import Rating, ReasonTag
from cgm_ml.expert.analysis import (
    FIRST,
    H5_PAIR,
    SECOND,
    TIE,
    Rated,
    analyse,
    bt_strengths,
    cohen_kappa,
    coded,
    inter_rater,
    kendall_tau_b,
    krippendorff_alpha,
    main,
    metric_values,
    rated_rows,
    read_bridges,
    read_judge,
    render,
    study_pairs,
)
from cgm_ml.expert.assignment import CORRUPTED, ORIGINAL, Candidate, KeyRow, plan_study
from cgm_ml.expert.study import write_plan
from cgm_ml.expert.workbook import FAMILIAR, PROBLEM_CHOICES, USABILITY_CHOICES, Answer

P1, P2, P3 = ("E7", "E14"), ("E1", "E7"), ("E7", "inspector")
PAIRS = [P1, P2, P3]
USABLE = {r: s for s, r in USABILITY_CHOICES.items()}
PROBLEM = {t: s for s, t in PROBLEM_CHOICES.items() if t is not None}


class Study:
    """Key rows and answers built row by row, as a rater would fill a workbook."""

    def __init__(self) -> None:
        self.key: list[KeyRow] = []
        self.answers: dict[str, list[Answer]] = {}

    def add(  # noqa: PLR0913 - one row of the key and its answer
        self,
        rater: str,
        item: str,
        kind: str,
        shown: tuple[str, str],
        winner: str | None,
        ratings: Mapping[str, Rating] | None = None,
        problems: Mapping[str, ReasonTag] | None = None,
    ) -> None:
        stem = f"{rater}_01"
        row = sum(k.workbook == stem for k in self.key) + 1
        a, b = shown
        expected = None if kind != "attention" else ("A" if a == ORIGINAL else "B")
        self.key.append(KeyRow(stem, row, rater, item, kind, a, b, expected))
        side = {a: "A", b: "B", TIE: "同程度"}
        ratings, problems = ratings or {}, problems or {}
        self.answers.setdefault(stem, []).append(
            Answer(
                item_id=str(row),
                preference=None if winner is None else side[winner],
                rating_a=ratings.get(a),
                rating_b=ratings.get(b),
                problem_a=problems.get(a),
                problem_b=problems.get(b),
                comment=None,
                complete=winner is not None and a in ratings and b in ratings,
            )
        )

    def rated(self) -> list[Rated]:
        return rated_rows(self.key, self.answers)


def preference_study() -> Study:
    """E14 beats E7 (7 to 2, 2 ties, one item twice), E7 beats E1 (7 to 1, 1 tie, 1 unanswered),
    the inspector beats E7 (5 to 3, 2 ties); a duplicate and an attention check besides."""
    s = Study()
    p1 = ["E14"] * 6 + ["E7"] * 2 + [TIE] * 2
    for i, w in enumerate(p1):
        s.add("R1", f"p1_{i}", "main", P1 if i % 2 else P1[::-1], w)
    s.add("R2", "p1_0", "overlap", P1, "E14")
    s.add("R1", "p1_1", "duplicate", P1[::-1], "E7")  # left out of the preferences
    p2 = ["E7"] * 7 + ["E1", TIE, None]
    for i, w in enumerate(p2):
        s.add("R2", f"p2_{i}", "main", P2 if i % 3 else P2[::-1], w)
    p3 = ["inspector"] * 5 + ["E7"] * 3 + [TIE] * 2
    for i, w in enumerate(p3):
        s.add("R1", f"p3_{i}", "main", P3[::-1] if i % 2 else P3, w)
    s.add("R1", "a_0", "attention", (CORRUPTED, ORIGINAL), CORRUPTED)
    return s


# ------------------------------------------------------------------------------- statistics
def test_krippendorff_alpha_matches_published_examples() -> None:
    # Krippendorff (2011), "Computing Krippendorff's alpha-reliability": 4 observers, 12 units
    a = [1, 2, 3, 3, 2, 1, 4, 1, 2, None, None, None]
    b = [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, None, 3]
    c = [None, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, None]
    d = [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, None]
    units = list(zip(a, b, c, d, strict=True))
    assert krippendorff_alpha(units) == pytest.approx(0.743, abs=5e-4)
    assert krippendorff_alpha(units, levels=[1, 2, 3, 4, 5]) == pytest.approx(0.815, abs=5e-4)
    wikipedia = [  # 3 coders x 15 units (Wikipedia, "Krippendorff's alpha")
        [None, None, None, None, None, 3, 4, 1, 2, 1, 1, 3, 3, None, 3],
        [1, None, 2, 1, 3, 3, 4, 3, None, None, None, None, None, None, None],
        [None, None, 2, 1, 3, 4, 4, None, 2, 1, 1, 3, 3, None, 4],
    ]
    assert krippendorff_alpha(list(zip(*wikipedia, strict=True))) == pytest.approx(0.691, abs=5e-4)
    assert math.isnan(krippendorff_alpha([["x", "x"], ["x", "x"]]))  # nothing varies
    assert math.isnan(krippendorff_alpha([["x"], [None, "y"]]))  # nothing pairable
    assert krippendorff_alpha([["x", "x"], ["y", "y"]]) == 1.0
    with pytest.raises(ValueError, match="outside the levels"):
        krippendorff_alpha([[1, 9]], levels=[1, 2])


def test_cohen_kappa_and_kendall_tau_b() -> None:
    yes_no = ["y"] * 25 + ["n"] * 25
    other = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert cohen_kappa(yes_no, other) == pytest.approx(0.4)
    assert cohen_kappa(["a", "b"], ["a", "b"]) == 1.0
    assert math.isnan(cohen_kappa([], []))
    assert math.isnan(cohen_kappa(["a", "a"], ["a", "a"]))
    assert kendall_tau_b([1, 2, 3], [10, 20, 30]) == 1.0
    assert kendall_tau_b([1, 2, 3], [3, 2, 1]) == -1.0
    assert kendall_tau_b([1, 2, 3, 4], [1, 3, 2, 4]) == pytest.approx(2 / 3)
    assert kendall_tau_b([1, 1, 2], [1, 2, 3]) == pytest.approx(2 / math.sqrt(6))
    assert math.isnan(kendall_tau_b([1, 1], [1, 2]))


def test_bradley_terry_mle() -> None:
    truth = np.array([0.4, 0.3, 0.2, 0.1])
    wins = 1000 * truth[:, None] / (truth[:, None] + truth[None, :])
    np.fill_diagonal(wins, 0)
    assert bt_strengths(wins) == pytest.approx(truth, abs=1e-8)
    batch = bt_strengths(np.stack([wins, 3 * wins]))
    assert batch.shape == (2, 4) and batch == pytest.approx(np.stack([truth, truth]), abs=1e-8)
    ties_only = np.array([[0, 2.5, 0], [2.5, 0, 0], [0, 0, 0]])  # five ties: half a win each
    assert bt_strengths(ties_only)[:2] == pytest.approx([0.5, 0.5])
    assert math.isnan(bt_strengths(ties_only)[2])  # never compared
    assert bt_strengths(np.array([[0, 4.0], [0, 0]])) == pytest.approx([1.0, 0.0])  # never won


# ----------------------------------------------------------------------------- preferences
def test_preferences_and_bradley_terry_from_judgments() -> None:
    rated = preference_study().rated()
    report = analyse(rated, study_pairs(rated, [list(p) for p in PAIRS]), n_boot=500)
    first = report["pairs"]["E7 vs E14"]
    assert (first["items"], first["judgments"], first["ties"]) == (10, 11, 2)
    assert first["wins"] == {"E7": 2, "E14": 7}
    rate = first["second_win_rate"]
    assert rate["estimate"] == pytest.approx(7 / 9) and rate["low"] <= 7 / 9 <= rate["high"]
    second = report["pairs"]["E1 vs E7"]
    assert second["unanswered"] == 1 and second["judgments"] == 9  # noqa: PLR2004
    assert second["second_win_rate"]["estimate"] == pytest.approx(7 / 8)
    # A star around E7: the MLE gives each pair its own share, a tie half a win for each.
    ratio = {"E14": 8 / 3, "E7": 1.0, "E1": 1.5 / 7.5, "inspector": 6 / 4}
    total = sum(ratio.values())
    strengths = report["bradley_terry"]["strengths"]
    for system, value in ratio.items():
        s = strengths[system]
        assert s["estimate"] == pytest.approx(value / total, abs=1e-6)
        assert s["low"] <= s["estimate"] <= s["high"]
    assert report["bradley_terry"]["order"] == ["E14", "inspector", "E7", "E1"]
    assert report["rows"]["by_kind"] == {"attention": 1, "duplicate": 1, "main": 30, "overlap": 1}
    assert report["rows"]["unanswered"] == 1


def test_sensitivity_without_a_rater_and_without_known_bridges(tmp_path: Path) -> None:
    unmarked = preference_study().rated()
    pairs = study_pairs(unmarked, [list(p) for p in PAIRS])
    head = {"title": "t", "provenance": "p", "workbooks": {"returned": [], "missing": []}}
    plain = analyse(unmarked, pairs, n_boot=100)
    assert plain["sensitivity"]["without_familiar"]["left_out"] == 0
    assert f"コメントに「{FAMILIAR}」と書かれた行は無かった" in render({**head, **plain})
    s = preference_study()  # R1 knows the bridge of p1_2, which p1_4 is on too (p1_3 is not)
    k = next(k for k in s.key if k.item_id == "p1_2" and k.rater == "R1")
    s.answers[k.workbook][k.row - 1] = replace(
        s.answers[k.workbook][k.row - 1], comment="見覚えあり（自社で点検）"
    )
    rows = tmp_path / "rows.jsonl"
    rows.write_text(
        "".join(
            json.dumps({"id": item, "meta": {"bridge": bridge}}) + "\n"
            for item, bridge in (("p1_2", "b1"), ("p1_4", "b1"), ("p1_3", "b2"))
        ),
        encoding="utf-8",
    )
    rated = s.rated()
    report = analyse(rated, pairs, n_boot=100, without_raters=["R1"], bridges=read_bridges(rows))
    without_r1 = report["sensitivity"]["without_R1"]
    assert without_r1["left_out"] == sum(r.key.rater == "R1" for r in rated)
    assert without_r1["pairs"]["E7 vs E14"]["judgments"] == 1  # R2's overlap row
    assert without_r1["pairs"]["E7 vs inspector"]["judgments"] == 0
    familiar = report["sensitivity"]["without_familiar"]
    assert (familiar["marked"], familiar["left_out"]) == (1, 2)
    assert familiar["pairs"]["E7 vs E14"]["judgments"] == 9  # noqa: PLR2004 - 11 less p1_2, p1_4
    assert report["pairs"]["E7 vs E14"]["judgments"] == 11  # noqa: PLR2004 - the main analysis
    by_item = analyse(rated, pairs, n_boot=100)["sensitivity"]["without_familiar"]
    assert by_item["left_out"] == 1  # without bridges, only the marked item
    text = render({**head, **report})
    assert "| R1 の行 |" in text and "見覚えのある橋（コメント 1 件" in text


def test_pairs_follow_the_manifest_then_the_alphabet() -> None:
    rated = preference_study().rated()
    assert study_pairs(rated, [["E7", "inspector"], ["E7", "E14"], ["E2", "E3"]]) == [
        ("E7", "inspector"),
        ("E7", "E14"),
        ("E1", "E7"),
    ]
    assert study_pairs(rated) == [("E1", "E7"), ("E14", "E7"), ("E7", "inspector")]
    assert coded("E14", P1) == SECOND and coded("E7", P1) == FIRST and coded(TIE, P1) == TIE
    assert coded(None, P1) is None
    with pytest.raises(ValueError, match="not one of"):
        coded("E1", P1)


# ---------------------------------------------------------------------------------- raters
def test_rater_agreement_consistency_and_attention() -> None:
    s = Study()
    accept, reject = Rating.ACCEPT, Rating.REJECT
    # Two raters on four items, A and B on other sides: agree on three (E14, E7, tie).
    for item, first_choice, second_choice in (
        ("a", "E14", "E14"),
        ("b", "E7", "E7"),
        ("c", TIE, TIE),
        ("d", "E14", "E7"),
    ):
        s.add("R1", item, "main", P1, first_choice, {"E7": accept, "E14": reject})
        s.add("R2", item, "overlap", P1[::-1], second_choice, {"E7": accept, "E14": reject})
    s.add("R1", "b", "duplicate", P1[::-1], "E7")  # the same system again
    s.add("R1", "a", "duplicate", P1[::-1], "E7")  # E14 the first time
    s.add("R1", "x", "attention", (ORIGINAL, CORRUPTED), ORIGINAL)
    s.add("R1", "y", "attention", (CORRUPTED, ORIGINAL), CORRUPTED)
    s.add("R2", "z", "attention", (CORRUPTED, ORIGINAL), ORIGINAL)
    s.add("R2", "w", "attention", (ORIGINAL, CORRUPTED), None)  # unanswered: not counted
    rated = s.rated()
    raters = analyse(rated, [P1], n_boot=100)["raters"]
    inter = raters["inter"]
    assert inter["items"] == 4 and inter["preference"]["agreement"] == 0.75  # noqa: PLR2004
    # coincidences (second, second) 2, (first, first) 2, (tie, tie) 2, (second, first) 1 + 1
    assert inter["preference"]["alpha_nominal"] == pytest.approx(1 - 7 * 2 / 42)
    assert inter["preference"]["by_pair"]["E7 vs E14"]["items"] == 4  # noqa: PLR2004
    assert inter["usability"]["units"] == 8  # noqa: PLR2004 - two records x four items
    assert inter["usability"]["alpha_ordinal"] == 1.0  # every record rated alike by both
    intra = raters["intra"]
    assert intra["by_rater"]["R1"] == {
        "pairs": 2,
        "same_preference": 0.5,
        "same_usability": pytest.approx(math.nan, nan_ok=True),
    }
    attention = raters["attention"]
    assert attention["by_rater"]["R1"] == {"rows": 2, "answered": 2, "passed": 1, "pass_rate": 0.5}
    assert attention["by_rater"]["R2"] == {"rows": 2, "answered": 1, "passed": 1, "pass_rate": 1.0}
    assert (attention["answered"], attention["passed"]) == (3, 2)


def test_ordinal_usability_alpha_on_overlap() -> None:
    s = Study()
    levels = [Rating.ACCEPT, Rating.REVISE, Rating.REJECT]
    pattern = [(0, 0), (1, 1), (2, 1), (2, 2), (0, 1)]  # R1's and R2's rating of E14
    for i, (r1, r2) in enumerate(pattern):
        s.add("R1", f"u{i}", "main", P1, "E14", {"E7": Rating.ACCEPT, "E14": levels[r1]})
        s.add("R2", f"u{i}", "overlap", P1, "E14", {"E7": Rating.ACCEPT, "E14": levels[r2]})
    units = [[Rating.ACCEPT, Rating.ACCEPT]] * len(pattern)
    units += [[levels[r1], levels[r2]] for r1, r2 in pattern]
    inter = inter_rater(s.rated(), [P1])
    assert inter["usability"]["alpha_ordinal"] == pytest.approx(
        krippendorff_alpha(units, levels=levels)
    )
    assert 0 < inter["usability"]["alpha_ordinal"] < 1


# ------------------------------------------------------------------------------- usability
def test_usability_shares_and_problems() -> None:
    s = Study()
    severity, damage = ReasonTag.WRONG_SEVERITY, ReasonTag.WRONG_DAMAGE_TYPE
    for i in range(4):
        ratings = {
            "E14": Rating.ACCEPT if i else Rating.REVISE,
            "E7": Rating.REJECT if i < 2 else Rating.ACCEPT,
        }
        problems = {"E7": damage} if i < 2 else {}  # noqa: PLR2004
        if i == 0:
            problems["E14"] = severity
        s.add("R1", f"i{i}", "main", P1, "E14", ratings, problems)
    s.add("R1", "i0", "duplicate", P1[::-1], "E14", {"E14": Rating.REJECT, "E7": Rating.REJECT})
    usability = analyse(s.rated(), [P1], n_boot=50)["usability"]
    assert usability["E14"]["counts"] == {"accept": 3, "revise": 1, "reject": 0}
    assert usability["E14"]["shares"]["accept"] == 0.75  # noqa: PLR2004
    assert usability["E14"]["problems"] == [{"tag": "wrong_severity", "label": "程度", "n": 1}]
    assert usability["E7"]["counts"] == {"accept": 2, "revise": 0, "reject": 2}
    assert usability["E7"]["problems"] == [
        {"tag": "wrong_damage_type", "label": "損傷の種類", "n": 2}
    ]


def test_other_problem_counts_and_comments_are_unblinded() -> None:
    key = [
        KeyRow("R1_01", 1, "R1", "i0", "main", "E7", "inspector", None),
        KeyRow("R1_01", 2, "R1", "i1", "main", "inspector", "E7", None),
    ]
    answers = {
        "R1_01": [
            Answer("1", "A", Rating.ACCEPT, Rating.REJECT, None, None, "種類が違う\n汚れと思われる",
                   True, problem_label_a="なし", problem_label_b="その他"),
            Answer("2", "同程度", Rating.REVISE, Rating.REVISE, ReasonTag.MISSING_QUANTITY, None,
                   None, True, problem_label_a="数量・寸法の記載なし"),
        ]
    }  # fmt: skip
    report = analyse(rated_rows(key, answers), [P3], n_boot=50)
    assert report["usability"]["inspector"]["problems"] == [
        {"tag": "other", "label": "その他", "n": 1},
        {"tag": "missing_quantity", "label": "数量・寸法の記載なし", "n": 1},
    ]
    assert report["usability"]["E7"]["problems"] == []  # なし is not a problem
    assert report["comments"] == [
        {
            "rater": "R1",
            "workbook": "R1_01",
            "row": 1,
            "item_id": "i0",
            "kind": "main",
            "system_a": "E7",
            "system_b": "inspector",
            "winner": "E7",
            "ratings": {"E7": "accept", "inspector": "reject"},
            "problems": {"E7": "なし", "inspector": "その他"},
            "comment": "種類が違う\n汚れと思われる",
        }
    ]
    text = render({"title": "t", "provenance": "p", "workbooks": {"missing": []}, **report})
    assert (
        "R1_01 No 1（main、A E7・B inspector、Q1 E7、E7 そのまま使える・inspector 使えない）："
        "種類が違う / 汚れと思われる" in text
    )
    assert "その他 1、数量・寸法の記載なし 1" in text


# ---------------------------------------------------------------------- automatic evaluation
def _progress(values: Mapping[str, float], metric: str = "type_accuracy") -> dict:
    return {
        "systems": [
            {"id": "E1", "greedy": {metric: {"estimate": values["E1"]}}},
            {
                "id": "E7",
                "greedy": {metric: {"estimate": values["E7"]}},
                "selection": {"metrics": {metric: {"estimate": -1.0}}},
            },
            {
                "id": "E14-600",
                "greedy": {metric: {"estimate": -1.0}},
                "selection": {"metrics": {metric: {"estimate": values["E14"]}}},
            },
        ]
    }


def test_metric_values_and_kendall_against_bradley_terry() -> None:
    values = {"E1": 0.4, "E7": 0.8, "E14": 0.85}
    assert metric_values(_progress(values), "type_accuracy") == values  # E14: the selection
    assert metric_values({"type_accuracy": values}, "type_accuracy") == values
    assert metric_values(_progress(values), "degree_qwk") == {}
    rated = preference_study().rated()
    metrics = {
        "type_accuracy": values,
        "severe_undercall_rate": {"E1": 0.5, "E7": 0.3, "E14": 0.1},  # lower is better
        "false_alarm_rate": {"E1": 0.1, "E7": 0.3, "E14": 0.5},
    }
    report = analyse(rated, PAIRS, n_boot=300, metrics=metrics, metric_names=list(metrics))
    kendall = report["automatic"]["kendall"]
    agree = kendall["type_accuracy"]
    assert agree["systems"] == ["E7", "E14", "E1"] and agree["tau"] == 1.0
    assert 0 < agree["share_tau_1"] <= 1 and agree["replicates"]["high"] == 1.0
    assert kendall["severe_undercall_rate"]["tau"] == 1.0
    assert kendall["severe_undercall_rate"]["higher_is_better"] is False
    assert kendall["false_alarm_rate"]["tau"] == -1.0


def test_judge_files_and_kappa(tmp_path: Path) -> None:
    rated = preference_study().rated()
    expert = {
        r.key.item_id: r.judgment.winner
        for r in rated
        if r.key.kind == "main" and r.systems == frozenset(P1)
    }
    lines = [
        {"item_id": item, "system_a": "E14", "system_b": "E7", "winner": "E14"} for item in expert
    ]
    lines.append({"item_id": "p3_0", "system_a": "E7", "system_b": "inspector", "winner": TIE})
    lines.append({"item_id": "p3_1", "system_a": "E7", "system_b": "inspector", "winner": None})
    path = tmp_path / "judge.jsonl"
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    judge = read_judge(path)
    assert len(judge) == 11 and ("p3_1", frozenset(P3)) not in judge  # noqa: PLR2004
    report = analyse(rated, PAIRS, n_boot=50, judge=judge)["automatic"]["judge"]
    codes = [coded(w, P1) for w in expert.values()] + [SECOND]  # p1_0 judged twice (overlap)
    judged = [SECOND] * len(codes)
    p3 = coded(next(r.judgment.winner for r in rated if r.key.item_id == "p3_0"), P3)
    assert report["judgments"] == len(codes) + 1
    assert report["kappa"] == pytest.approx(cohen_kappa([*codes, p3], [*judged, TIE]))
    assert report["by_pair"]["E7 vs E14"]["agreement"] == pytest.approx(7 / 11)
    assert report["table"][SECOND][SECOND] == 7  # noqa: PLR2004
    records = {
        "p1_0": {"claude": {"overall": "E14", "type": "E7"}, "gpt": {"overall": "E7"}},
        "p1_1": {"claude": {"overall": "undecided"}, "gpt": {"overall": "E14"}},
        "p1_2": {"claude": {"overall": "identical"}},
    }
    h5 = tmp_path / "h5_records.json"
    h5.write_text(json.dumps(records), encoding="utf-8")
    assert read_judge(h5) == {
        ("p1_0", H5_PAIR): "E14",
        ("p1_1", H5_PAIR): TIE,
        ("p1_2", H5_PAIR): TIE,
    }
    assert read_judge(h5, name="gpt") == {("p1_0", H5_PAIR): "E7", ("p1_1", H5_PAIR): "E14"}
    assert read_judge(h5, dimension="type") == {("p1_0", H5_PAIR): "E7"}
    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        json.dumps({"item_id": "x", "system_a": "E7", "system_b": "E14", "winner": "E1"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not one of"):
        read_judge(bad)


def test_nothing_returned_still_reports() -> None:
    report = analyse([], [], n_boot=20, metrics={"type_accuracy": {"E7": 0.8}}, judge={})
    assert report["pairs"] == {} and report["bradley_terry"]["order"] == []
    full = {
        "title": "t",
        "provenance": "p",
        "workbooks": {"returned": [], "missing": ["R1_01"]},
        **report,
    }
    assert "R1_01" in render(full)
    full["identical_left_out"] = {"E7 vs E14": {"both": 4232, "identical": 3448}}
    assert "E7 vs E14 3,448 / 4,232" in render(full)


# ------------------------------------------------------------------------------ end to end
RANK = {"E1": 1, "E7": 2, "E14": 3, "inspector": 4}


def _fill(path: Path, key: Sequence[KeyRow], out: Path) -> None:
    """A rater who prefers the higher RANK (same on every fourth row), passes attention checks,
    finds the better record usable and the other in need of a fix (程度)."""
    wb = load_workbook(path)
    ws = wb["評価"]
    for k in key:
        line = k.row + 1
        if k.kind == "attention":
            ws.cell(line, 6, k.expected)
            continue
        better = "A" if RANK[k.system_a] > RANK[k.system_b] else "B"
        ws.cell(line, 6, "同程度" if k.row % 4 == 0 else better)
        ws.cell(line, 7 if better == "A" else 8, USABLE[Rating.ACCEPT])
        ws.cell(line, 8 if better == "A" else 7, USABLE[Rating.REVISE])
        ws.cell(line, 10 if better == "A" else 9, PROBLEM[ReasonTag.WRONG_SEVERITY])
    wb.save(out)


def test_end_to_end_from_returned_workbooks(tmp_path: Path) -> None:
    photo = tmp_path / "photo.jpg"
    Image.new("RGB", (64, 48), (120, 120, 120)).save(photo)
    strata = ["腐食|d", "ひびわれ|c", "損傷なし|a"]
    candidates = [
        Candidate(
            f"i{i}",
            photo,
            "部材: 主桁（鋼）",
            strata[i % 3],
            {s: f"損傷: 腐食（程度 d）\n所見: 記録{s[-1]}{i}" for s in RANK},
        )
        for i in range(60)
    ]
    pool = [
        Candidate(f"a{i}", photo, "部材: 床版", "check", {ORIGINAL: "原文", CORRUPTED: "崩した文"})
        for i in range(10)
    ]
    plan = plan_study(
        candidates, PAIRS, ["R1", "R2", "R3"], n_tasks=30, attention_pool=pool, per_file=8, seed=2
    )
    study = tmp_path / "study"
    write_plan(
        plan,
        study,
        title="専門家評価",
        summary={
            "title": "試験",
            "pairs": [list(p) for p in PAIRS],
            "design": {"skip_identical": True},
            "pair_population": {"E7 vs E14": {"both": 60, "identical": 0}},
        },
    )
    returned = tmp_path / "returned"
    returned.mkdir()
    stems = sorted(plan.workbooks)
    for stem in stems[1:]:  # the first one is not back yet
        rows = [k for k in plan.key if k.workbook == stem]
        _fill(study / "workbooks" / f"{stem}.xlsx", rows, returned / f"{stem}.xlsx")
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps(_progress({"E1": 0.4, "E7": 0.8, "E14": 0.85})), "utf-8")
    verdicts = [  # an LLM judge that agrees with the rater's ranking
        {
            "item_id": k.item_id,
            "system_a": k.system_a,
            "system_b": k.system_b,
            "winner": max((k.system_a, k.system_b), key=RANK.__getitem__),
        }
        for k in plan.key
        if k.kind == "main"
    ]
    judge = tmp_path / "judge.jsonl"
    judge.write_text("".join(json.dumps(v) + "\n" for v in verdicts), encoding="utf-8")
    out = tmp_path / "analysis"
    args = [
        f"--key={study / 'key.jsonl'}",
        f"--answers={returned}",
        f"--out={out}",
        f"--metrics={metrics}",
        f"--judge={judge}",
        "--n-boot=200",
        "--without-rater=R2",
    ]
    with pytest.raises(SystemExit):
        main([*args, "--without-rater=R9"])  # a rater the key does not have
    main(args)
    report = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    without = report["sensitivity"]["without_R2"]
    assert without["left_out"] > 0 and without["kendall"]["type_accuracy"]["tau"] == 1.0
    assert report["sensitivity"]["without_familiar"]["left_out"] == 0
    assert report["workbooks"]["missing"] == [stems[0]]
    assert report["pair_order"] == [list(p) for p in PAIRS]
    assert report["title"] == "試験：分析"
    assert report["identical_left_out"] == {"E7 vs E14": {"both": 60, "identical": 0}}
    for name in ("E7 vs E14", "E1 vs E7", "E7 vs inspector"):  # the better one always wins
        assert report["pairs"][name]["second_win_rate"]["estimate"] == 1.0
    strengths = {s: v["estimate"] for s, v in report["bradley_terry"]["strengths"].items()}
    assert strengths["E14"] > strengths["E7"] > strengths["E1"]
    assert strengths["inspector"] > strengths["E7"]
    assert report["automatic"]["kendall"]["type_accuracy"]["tau"] == 1.0
    judged = report["automatic"]["judge"]
    assert judged["judgments"] > 0 and judged["table"][TIE][TIE] == 0
    assert report["raters"]["attention"]["pass_rate"] == 1.0
    assert report["usability"]["E1"]["counts"]["revise"] > 0
    assert report["usability"]["E1"]["problems"][0]["label"] == "程度"
    markdown = (out / "analysis.md").read_text(encoding="utf-8")
    assert "## 一対比較（Q1）" in markdown and "Kendall τ = 1.00" in markdown
    assert "type_macro_f1：比べられる系が 2 つ未満" in markdown
    assert f"未回収のファイル：{stems[0]}" in markdown
    shutil.copy(returned / f"{stems[1]}.xlsx", returned / "renamed.xlsx")
    with pytest.raises(ValueError, match="does not know"):
        main(args)
