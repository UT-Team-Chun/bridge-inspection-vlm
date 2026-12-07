"""H1-H8 as registered: clearly better systems pass, families are adjusted, the subsets are §2's."""

import json
import math
from typing import Any

import pytest

from alg.core.inspection_record.scoring import GoldRecord, gold_to_json
from alg.core.inspection_record.taxonomy import NO_DAMAGE
from cgm_ml.eval.hypotheses import (
    Check,
    Data,
    families,
    run,
    temporal_main,
    without_near_duplicates,
)
from cgm_ml.eval.statistics import benjamini_hochberg, holm


def _answer(damage_type: str, degree: str, pmr: bool = False) -> str:
    finding = "損傷なし。" if damage_type == NO_DAMAGE else "主桁に腐食が見られる。"
    record = {"finding": finding, "damage_type": damage_type, "degree": degree, "secondary": []}
    if pmr:  # the setting with the previous record also answers the progression
        record["progression"] = "no_change"
    return json.dumps(record, ensure_ascii=False)


SEVERE, MILD, NONE = _answer("腐食", "d"), _answer("腐食", "c"), _answer(NO_DAMAGE, "a")
SEVERE_GOLD = GoldRecord("腐食", "d", input_text="部材: 主桁")
NO_GOLD = GoldRecord(NO_DAMAGE, "a")


def _photos(prefix: str, setting: str = "PM", n_clusters: int = 30) -> list[dict[str, Any]]:
    """Per cluster two severe and two undamaged photos; odd clusters are 2025 inspections, and every
    fourth photo is a near duplicate of a train photo (4 dHash bits)."""
    items = []
    for c in range(n_clusters):
        for j, gold in enumerate((SEVERE_GOLD, SEVERE_GOLD, NO_GOLD, NO_GOLD)):
            items.append({
                "id": f"{prefix}{c}-{j}",
                "gold": gold_to_json(gold),
                "setting": setting,
                "meta": {"cluster": f"{prefix}c{c}", "inspection_year": 2025 if c % 2 else 2024,
                         "train_nn_dhash_bits": 4 if j == 3 else 20},
            })  # fmt: skip
    return items


def _answers(items: list[dict[str, Any]], system: str) -> dict[str, str]:
    out = {}
    for item in items:
        severe = "腐食" in item["gold"]
        first = item["id"].endswith("-0")
        if system == "E1":
            out[item["id"]] = NONE
        elif system == "E7-PMR":
            out[item["id"]] = (
                _answer("腐食", "d", True) if severe else _answer(NO_DAMAGE, "a", True)
            )
        elif item["setting"] == "PMR":  # E14 with the previous record: as without it
            answer = ("d" if first else "c") if severe else "a"
            out[item["id"]] = _answer("腐食" if severe else NO_DAMAGE, answer, True)
        else:  # E7 and the RL systems answer greedily alike: half of the severe photos missed
            out[item["id"]] = (SEVERE if first else MILD) if severe else NONE
    return out


def _samples(items: list[dict[str, Any]], system: str) -> dict[str, list[str]]:
    out = {}
    for item in items:
        severe = "腐食" in item["gold"]
        if system in ("E11", "E12", "E7"):  # severe calls on some undamaged photos too
            alarm = item["id"].endswith("-2")
            out[item["id"]] = [SEVERE] * 8 if severe or alarm else [NONE] * 8
        elif item["setting"] == "PMR":
            out[item["id"]] = [
                _answer("腐食", "d", True) if severe else _answer(NO_DAMAGE, "a", True)
            ] * 8
        else:  # E14, E14-300, E15: severe calls only where the damage is severe
            out[item["id"]] = [SEVERE] * 8 if severe else [NONE] * 8
    return out


def _data() -> Data:
    rows = {"id": _photos("i"), "ood": _photos("o"), "temporal": _photos("t")}
    rows["id_pmr"] = [{**item, "setting": "PMR"} for item in rows["id"][1::2]]  # E7 misses

    def greedy(system: str, split: str) -> dict[str, str]:
        name = "E7-PMR" if (system == "E7" and split == "id_pmr") else system
        return _answers(rows[split], name)

    def samples(system: str, split: str) -> dict[str, list[str]]:
        return _samples(rows[split], system)

    k = {s: {"id": 1, "ood": 1, "temporal": 1, "id_pmr": 1}
         for s in ("E7", "E11", "E12", "E14", "E14-300", "E15")}  # fmt: skip
    return Data(rows=rows, greedy_answers=greedy, sample_answers=samples, k=k, n_boot=200)


def test_clearly_better_systems_pass_and_the_report_is_json() -> None:
    results = run(_data())
    d = results["decisions"]
    assert d["H1"]["passes"] and d["H1"]["clear"]
    assert results["H2"]["sur"]["ratio"]["estimate"] == pytest.approx(0.0)
    assert all(v["holds"] for v in results["H2"]["non_inferiority"].values())
    assert d["H2"]["passes"]
    assert results["H8"]["sur"]["difference"]["estimate"] < 0  # the previous record helps
    assert results["H3"]["E14-E11"]["b"] <= results["H3"]["E14-E11"]["a"]
    assert results["H6"]["temporal:qwk"]["photos"] == 60  # the 2025 half of the split
    assert results["sensitivity_near_duplicates"]["photos"] == 90  # 3 of every 4 photos kept
    assert {r["hypothesis"] for r in d["secondary"]} == {"H3", "H4", "H6", "H8"}
    json.dumps(results, default=float)  # writable as decisions.json


def test_families_adjust_only_the_decided_tests() -> None:
    def entry(p: float, estimate: float) -> dict[str, Any]:
        return {"p": p, "difference": {"estimate": estimate}}

    results = {
        "H1": {"degree_qwk": entry(0.001, 0.2), "type_macro_f1": entry(0.04, 0.1)},
        "H2": {"sur": {"p": 0.01, "ratio": {"estimate": 0.5}},
               "non_inferiority": {"type_accuracy": {"holds": True}}},
        "H3": {"E14-E7": {**entry(0.02, -0.03), "decided": True},
               "E14-E11": {**entry(0.5, 0.01), "decided": False}},
        "H4": {"fa_at_sur": {**entry(0.3, 0.0), "decided": True},
               "greedy_sur": entry(0.6, 0.01)},
        "H6": {"ood:qwk": {"p": 0.01, "statistic": 0.05, "decided": True}},
        "H8": {"sur": entry(0.03, -0.02), "qwk": entry(0.2, 0.01)},
    }  # fmt: skip
    d = families(results, h5=[Check("H5", "judge_win", 0.001, "higher", 0.1)])
    assert [r["adjusted_p"] for r in d["primary"]] == pytest.approx(holm([0.001, 0.04, 0.01]))
    assert d["H1"]["passes"] and d["H2"]["passes"]
    secondary = d["secondary"]
    undecided = next(r for r in secondary if r["test"] == "E14-E11")
    assert undecided["adjusted_p"] is None and not undecided["significant_in_its_direction"]
    decided = [r for r in secondary if r["decided"]]
    expected = benjamini_hochberg([r["p"] for r in decided])
    assert [r["adjusted_p"] for r in decided] == pytest.approx(expected)
    assert any(r["hypothesis"] == "H5" for r in secondary)
    wrong_way = families({**results, "H1": {**results["H1"],
                                            "type_macro_f1": entry(0.001, -0.1)}})  # fmt: skip
    assert not wrong_way["H1"]["passes"]  # significant, but against the hypothesis


def test_the_registered_subsets() -> None:
    items = _photos("x", n_clusters=4)
    assert {i["meta"]["inspection_year"] for i in temporal_main(items)} == {2025}
    kept = without_near_duplicates(items + [{"id": "u", "meta": {}}])
    assert len(kept) == 13 and all(i["meta"].get("train_nn_dhash_bits", 99) > 8 for i in kept)
    assert not math.isnan(len(kept))
