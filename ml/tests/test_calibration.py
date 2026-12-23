import numpy as np
import pytest

from cgm_ml.eval import calibration as cal


def _table(conf: list[float], right: list[float], miss: list[float], clusters: list[str]) -> dict:
    a = np.array
    return {
        "conf_type": a(conf, dtype=float),
        "conf_record": a(conf, dtype=float),
        "right_type": a(right, dtype=float),
        "right_record": a(right, dtype=float),
        "severe_miss": a(miss, dtype=float),
        "cluster": a(clusters),
    }


def test_perfect_calibration_has_zero_ece_and_the_brier_of_its_spread() -> None:
    t = _table([1.0, 1.0, 0.0, 0.0], [1, 1, 0, 0], [0, 0, 1, 0], ["a", "a", "b", "b"])
    sums = cal._sums(t, ["a", "b"])
    m = cal.measures({k: float(v.sum()) for k, v in sums.items()})
    assert m["ece_type"] == pytest.approx(0.0) and m["brier_type"] == pytest.approx(0.0)
    # t = 1 accepts the two confident (right) photos; t = 0 accepts all four
    assert m["coverage@0"] == pytest.approx(0.5) and m["risk_type@0"] == pytest.approx(0.0)
    assert m["coverage@8"] == pytest.approx(1.0) and m["risk_type@8"] == pytest.approx(0.5)
    # AURC: 0.5 coverage at risk 0, then 0.5 more at risk 0.5
    assert m["aurc_type"] == pytest.approx(0.25)
    assert m["aurc_miss"] == pytest.approx(0.5 * 0.25)


def test_overconfidence_shows_in_ece() -> None:
    t = _table([1.0, 1.0, 1.0, 1.0], [1, 0, 0, 0], [0, 0, 0, 0], ["a", "a", "b", "b"])
    sums = cal._sums(t, ["a", "b"])
    m = cal.measures({k: float(v.sum()) for k, v in sums.items()})
    assert m["ece_type"] == pytest.approx(0.75) and m["brier_type"] == pytest.approx(0.75)


def test_evaluate_pairs_the_systems_on_the_same_sites() -> None:
    a = _table([1.0, 0.5, 0.0, 1.0], [1, 1, 0, 1], [0, 0, 1, 0], ["a", "a", "b", "c"])
    b = _table([1.0, 1.0, 1.0, 1.0], [1, 1, 0, 1], [0, 0, 1, 0], ["a", "a", "b", "c"])
    out = cal.evaluate({"E7": a, "E14": b}, n_boot=50)
    assert set(out) >= {"E7", "E14", "E14_minus_E7", "grid", "photos"}
    d = out["E14_minus_E7"]["ece_type"]
    assert d["estimate"] == pytest.approx(
        out["E14"]["ece_type"]["estimate"] - out["E7"]["ece_type"]["estimate"]
    )
    assert d["low"] <= d["estimate"] <= d["high"]
