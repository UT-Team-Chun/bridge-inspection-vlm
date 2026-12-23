"""Tests for the post-review analyses of the OES test split (CPU only, made-up answers)."""

import itertools
import json
import math
from typing import Any

import pytest

from alg.core.inspection_record.schema import Setting
from alg.core.inspection_record.scoring import GoldRecord, gold_to_json
from alg.core.inspection_record.taxonomy import NO_DAMAGE
from cgm_ml.eval import oes_review
from cgm_ml.eval.oes_review import _answer, _parse, choose_km, rate_pair, two_sided


def _a(damage_type: str, degree: str, finding: str = "主桁に腐食が見られる。") -> str:
    record = {"finding": finding, "damage_type": damage_type, "degree": degree, "secondary": []}
    return json.dumps(record, ensure_ascii=False)


SEVERE = _a("腐食", "d")
SEVERE_E = _a("腐食", "e", "主桁に著しい腐食が見られる。")
MILD = _a("腐食", "c")
CRACK = _a("ひびわれ", "b", "主桁にひびわれが見られる。")
NONE = _a(NO_DAMAGE, "a", "損傷なし。")
NONE_2 = _a(NO_DAMAGE, "a", "異常なし。")
PM = Setting.PM


def _item(item_id: str, gold: GoldRecord, cluster: str | None = None) -> dict[str, Any]:
    return {"id": item_id, "gold": gold_to_json(gold), "setting": PM.value,
            "meta": {"cluster": cluster or f"c-{item_id}"}}  # fmt: skip


def test_two_sided_turns_a_mild_answer_into_no_damage_only_with_m_votes() -> None:
    samples = [NONE, NONE_2, MILD, SEVERE]
    assert two_sided(MILD, samples, PM, k=2, m=2) == NONE  # 2 no-damage votes, 1 severe < k
    assert two_sided(MILD, samples, PM, k=2, m=3) == MILD
    assert two_sided(MILD, samples, PM, k=2, m=None) == MILD  # the registered one-sided rule
    assert two_sided(SEVERE, [NONE] * 8, PM, k=8, m=1) == SEVERE  # a severe answer stays
    assert two_sided(NONE, [NONE] * 8, PM, k=8, m=1) == NONE
    # the severe upgrade wins over the no-damage votes
    assert two_sided(MILD, [NONE, NONE, SEVERE], PM, k=1, m=1) == SEVERE


def test_the_fast_path_equals_two_sided_on_every_k_and_m() -> None:
    pool = [SEVERE, SEVERE_E, MILD, CRACK, NONE, NONE_2]
    item = _item("x", GoldRecord("腐食", "c"))
    for greedy in pool:
        for samples in itertools.combinations_with_replacement(pool, 4):
            parsed = _parse(item, greedy, list(samples))
            for k, m in itertools.product(range(1, 6), (*range(1, 6), None)):
                assert _answer(parsed, k, m) == two_sided(greedy, list(samples), PM, k, m)


def test_choose_km_takes_the_lowest_false_alarms_within_the_target(monkeypatch) -> None:
    monkeypatch.setattr(oes_review, "_parse", lambda item, greedy, samples: None)
    monkeypatch.setattr(oes_review, "_answer", lambda p, k, m: f"{k}|{m}")

    def metrics(items: Any, outputs: dict[str, str]) -> dict[str, float]:
        k, m = next(iter(outputs.values())).split("|")
        k, m = int(k), (None if m == "None" else int(m))
        sur = round(0.10 + 0.01 * k, 6)  # SUR rises with k
        fa = 0.10 - (0.0 if m is None else 0.01 * (9 - m))  # more no-damage votes, fewer alarms
        type_acc = 0.8 if m in (1, 2) else 0.7
        return {"severe_undercall_rate": sur, "false_alarm_rate": round(fa, 6),
                "type_accuracy": type_acc, "degree_qwk": 0.7}  # fmt: skip

    monkeypatch.setattr(oes_review, "point_metrics", metrics)
    items = [_item("x", GoldRecord("腐食", "c"))]
    out = choose_km(items, {}, {}, target=0.15)
    # k = 1..5 reach SUR 0.15; m = 1 gives the fewest false alarms; ties go to the largest k
    assert (out["k"], out["m"], out["reached_target"]) == (5, 1, True)
    assert len(out["grid"]) == 8 * 9
    none = choose_km(items, {}, {}, target=0.05)
    assert (none["k"], none["reached_target"]) == (1, False)


def test_rate_pair_counts_events_over_the_same_items() -> None:
    items = [_item(str(i), GoldRecord("腐食", "c"), cluster=f"c{i % 4}") for i in range(8)]
    a = [True, False, False, False, True, False, False, False]
    b = [True, True, False, False, True, True, False, False]
    out = rate_pair(items, a, b, n_boot=200)
    assert out["n"] == 8
    assert out["a"]["estimate"] == pytest.approx(0.25)
    assert out["b"]["estimate"] == pytest.approx(0.5)
    assert out["difference"]["estimate"] == pytest.approx(0.25)
    assert out["difference"]["low"] <= 0.25 <= out["difference"]["high"]
    empty = rate_pair([], [], [], n_boot=10)
    assert empty["n"] == 0 and math.isnan(empty["difference"]["estimate"])


def _comparison(ratio: float, ratio_p: float, type_low: float) -> dict[str, Any]:
    def diff(low: float, high: float) -> dict[str, Any]:
        return {"a": 0.0, "b": 0.0, "difference": {"estimate": (low + high) / 2, "low": low,
                                                   "high": high}}  # fmt: skip

    return {
        "severe_undercall_rate": {
            "a": 0.26,
            "b": 0.26 * ratio,
            "ratio_p_value": {"p": ratio_p},
            "ratio": {"estimate": ratio, "low": ratio - 0.1, "high": ratio + 0.1},
        },  # fmt: skip
        "type_accuracy": diff(type_low, type_low + 0.02),
        "degree_qwk": diff(0.01, 0.03),
        "false_alarm_rate": diff(-0.02, -0.01),
    }


def test_section8_names_the_offline_system_meeting_all_four(monkeypatch) -> None:
    by_system = {"E11": _comparison(0.46, 0.0, -0.024), "E12": _comparison(0.57, 0.0, 0.001)}
    calls: list[str] = []

    class FakeAnswers:
        config = type("C", (), {"n_boot": 10, "k": {"E11": 1, "E12": 2}})()
        rows = {"id": []}

        def greedy(self, system: str, split: str) -> dict[str, str]:
            return {}

        def answers(self, system: str, mode: str, split: str, items: Any) -> dict[str, str]:
            calls.append(system)
            return {"system": system}

    monkeypatch.setattr(oes_review, "compare",
                        lambda items, a, b, **kw: by_system[b["system"]])  # fmt: skip
    decisions = {"H1": {"degree_qwk": {"p": 0.0}, "type_macro_f1": {"p": 0.0}}}
    out = oes_review.section8(FakeAnswers(), decisions)
    assert calls == ["E11", "E12"]
    assert out["E11"]["all_four"] is False  # type's lower bound -0.024 < -0.01
    assert out["E12"]["all_four"] is True
    assert out["main_system"] == "E12"
    assert out["E12"]["sur"]["p_holm_primary"] == pytest.approx(0.0)


def test_damage_splits_extra_no_damage_calls_into_severe_and_non_severe() -> None:
    items = [
        _item("s1", GoldRecord("腐食", "d"), cluster="c1"),
        _item("s2", GoldRecord("腐食", "e"), cluster="c2"),
        _item("n1", GoldRecord("腐食", "b"), cluster="c1"),
        _item("n2", GoldRecord("腐食", "c"), cluster="c2"),
        _item("u1", GoldRecord(NO_DAMAGE, "a"), cluster="c3"),
    ]
    e7_g = {"s1": SEVERE, "s2": MILD, "n1": MILD, "n2": MILD, "u1": MILD}
    e7_s = {"s1": SEVERE, "s2": SEVERE_E, "n1": MILD, "n2": MILD, "u1": MILD}
    e14_s = {"s1": SEVERE, "s2": SEVERE_E, "n1": NONE, "n2": NONE, "u1": NONE}

    class FakeAnswers:
        config = type("C", (), {"n_boot": 50, "k": {"E7": 2, "E14": 1}})()
        rows = {"id": items}

        def greedy(self, system: str, split: str) -> dict[str, str]:
            return e7_g

        def samples(self, system: str, split: str) -> dict[str, list[str]]:
            return {i["id"]: [e7_s[i["id"]]] * 2 if system == "E7" else [e14_s[i["id"]]] for i in items}

        def answers(self, system: str, mode: str, split: str, rows_arg: Any) -> dict[str, str]:
            if mode == "greedy":
                return e7_g
            return e7_s if system == "E7" else e14_s

    old_systems = oes_review.DAMAGE_SYSTEMS
    try:
        oes_review.DAMAGE_SYSTEMS = ("E7", "E14")
        out = oes_review.damage(FakeAnswers())
    finally:
        oes_review.DAMAGE_SYSTEMS = old_systems

    assert out["n"] == {"damaged": 4, "undamaged": 1, "severe": 2, "non_severe": 2}
    vs = out["vs_e7_selection"]["E14"]
    assert vs["extra_misses_total"] == 2
    assert vs["extra_misses_severe"] == 0
    assert vs["extra_misses_non_severe"] == 2
    assert vs["non_severe_share_of_extra_misses"] == pytest.approx(1.0)

    old_systems = oes_review.DAMAGE_SYSTEMS
    try:
        oes_review.DAMAGE_SYSTEMS = ("E7", "E14")
        er = oes_review.error_redistribution(FakeAnswers())
    finally:
        oes_review.DAMAGE_SYSTEMS = old_systems
    ev = er["vs_e7_selection"]["E14"]
    assert ev["severe_no_damage"]["delta_count"] == 0
    assert ev["non_severe_no_damage"]["delta_count"] == 2
    assert ev["undamaged_false_alarm"]["delta_count"] == -1
