"""Tests for false alarms at a matched miss rate (pre-registration H3; CPU only)."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from alg.core.inspection_record.scoring import GoldRecord, gold_to_json
from alg.core.inspection_record.taxonomy import NO_DAMAGE
from cgm_ml.eval.matched import (
    compare_at_sur,
    curve_counts,
    fa_at_sur,
    fa_at_sur_interval,
    main,
    rates,
)
from cgm_ml.eval.sample_select import point_metrics, selections


def _answer(damage_type: str, degree: str) -> str:
    finding = "損傷なし。" if damage_type == NO_DAMAGE else "主桁に腐食が見られる。"
    record = {"finding": finding, "damage_type": damage_type, "degree": degree, "secondary": []}
    return json.dumps(record, ensure_ascii=False)


SEVERE, MILD, NONE = _answer("腐食", "d"), _answer("腐食", "c"), _answer(NO_DAMAGE, "a")
SEVERE_GOLD = GoldRecord("腐食", "d", input_text="部材: 主桁")
NO_GOLD = GoldRecord(NO_DAMAGE, "a")


def _item(item_id: str, gold: GoldRecord, cluster: str) -> dict:
    return {
        "id": item_id,
        "gold": gold_to_json(gold),
        "setting": "PM",
        "meta": {"cluster": cluster},
    }


def _photos(n_clusters: int = 6) -> list[dict]:
    """Per cluster: two severe photos and two undamaged ones."""
    items = []
    for c in range(n_clusters):
        items += [_item(f"s{c}a", SEVERE_GOLD, f"c{c}"), _item(f"s{c}b", SEVERE_GOLD, f"c{c}")]
        items += [_item(f"n{c}a", NO_GOLD, f"c{c}"), _item(f"n{c}b", NO_GOLD, f"c{c}")]
    return items


def test_fa_at_sur_reads_the_piecewise_linear_curve() -> None:
    sur, fa = [0.30, 0.20, 0.10], [0.05, 0.07, 0.15]
    assert fa_at_sur(sur, fa, 0.35) == 0.05  # the greedy answer already meets the target
    assert fa_at_sur(sur, fa, 0.20) == pytest.approx(0.07)
    assert fa_at_sur(sur, fa, 0.15) == pytest.approx(0.11)  # halfway between k-points
    assert math.isnan(fa_at_sur(sur, fa, 0.05))  # out of reach
    assert math.isnan(fa_at_sur([], [], 0.1))


def test_curve_counts_match_the_selection_metrics_at_every_threshold() -> None:
    items = _photos(3)
    greedy = {i["id"]: NONE for i in items}
    samples = {i["id"]: [SEVERE, NONE, MILD] if i["id"].startswith("s") else [SEVERE, NONE, NONE]
               for i in items}  # fmt: skip
    clusters = sorted({i["meta"]["cluster"] for i in items})
    counts = curve_counts(items, greedy, samples, clusters)
    assert counts.ks == [4, 3, 2, 1]
    sur, fa = rates(counts, np.ones((1, len(clusters)), dtype=np.int64))
    for j, k in enumerate(counts.ks):
        metrics = point_metrics(items, selections(items, greedy, samples, k))
        assert sur[0, j] == pytest.approx(metrics["severe_undercall_rate"])
        assert fa[0, j] == pytest.approx(metrics["false_alarm_rate"])
    assert list(sur[0]) == [1.0, 1.0, 1.0, 0.0] and list(fa[0]) == [0.0, 0.0, 0.0, 1.0]


def test_compare_at_sur_finds_fewer_false_alarms_for_the_sharper_system() -> None:
    items = _photos()
    clusters = sorted({i["meta"]["cluster"] for i in items})
    greedy = {i["id"]: NONE for i in items}
    severe_ids = [i["id"] for i in items if i["id"].startswith("s")]
    # A: severe samples everywhere, so fixing misses costs false alarms one for one
    a_samples = {i["id"]: [SEVERE, NONE] for i in items}
    # B: severe samples only on the severe photos, so misses are fixed for free
    b_samples = {i["id"]: [SEVERE, NONE] if i["id"] in severe_ids else [NONE, NONE] for i in items}
    a = curve_counts(items, greedy, a_samples, clusters)
    b = curve_counts(items, greedy, b_samples, clusters)
    result = compare_at_sur(a, b, 0.5, n_boot=200)
    assert result["a"]["fa_at_target"] == pytest.approx(0.5)
    assert result["b"]["fa_at_target"] == 0.0
    assert result["difference"]["estimate"] == pytest.approx(-0.5)
    assert result["difference"]["high"] < 0 and result["p_value"] < 0.05
    assert result["unreachable_share"] == 0.0
    with pytest.raises(ValueError, match="same clusters"):
        compare_at_sur(a, curve_counts(items[:4], greedy, a_samples, clusters[:1]), 0.5)


def test_fa_at_sur_interval_for_one_system() -> None:
    items = _photos()
    clusters = sorted({i["meta"]["cluster"] for i in items})
    greedy = {i["id"]: NONE for i in items}
    every = curve_counts(items, greedy, {i["id"]: [SEVERE, NONE] for i in items}, clusters)
    result = fa_at_sur_interval(every, 0.5, n_boot=200)
    assert result["estimate"] == pytest.approx(0.5)
    assert result["low"] <= 0.5 <= result["high"] and result["unreachable_share"] == 0.0
    never = curve_counts(items, greedy, {i["id"]: [NONE, NONE] for i in items}, clusters)
    assert math.isnan(fa_at_sur_interval(never, 0.5, n_boot=20)["estimate"])  # out of reach


def test_cli_writes_the_comparison(tmp_path: Path) -> None:
    items = _photos(2)
    rows = tmp_path / "rows.jsonl"
    rows.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), "utf-8")

    def outputs(name: str, answers: dict[str, list[str]]) -> Path:
        path = tmp_path / name
        lines = [
            json.dumps({"id": k, "completions": v}, ensure_ascii=False) for k, v in answers.items()
        ]
        path.write_text("\n".join(lines) + "\n", "utf-8")
        return path

    greedy = outputs("greedy.jsonl", {i["id"]: [NONE] for i in items})
    samples = outputs("n2.jsonl", {i["id"]: [SEVERE, NONE] for i in items})
    out = tmp_path / "fa_at_sur.json"
    main(["--items", str(rows), "--a-greedy", str(greedy), "--a-samples", str(samples),
          "--b-greedy", str(greedy), "--b-samples", str(samples), "--target", "0.5",
          "--names", "E7", "E14", "--out", str(out), "--n-boot", "50"])  # fmt: skip
    report = json.loads(out.read_text("utf-8"))
    assert report["names"] == {"a": "E7", "b": "E14"} and report["n"] == len(items)
    assert report["difference"]["estimate"] == 0.0
