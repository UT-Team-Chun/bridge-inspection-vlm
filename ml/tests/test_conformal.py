"""H7's conformal risk control: the bound holds at the chosen threshold, not one step below."""

import json

import numpy as np
import pytest

from alg.core.inspection_record.schema import Setting
from cgm_ml.eval.conformal import GRID, NONE_ACCEPTED, confidence, crc_threshold, evaluate


def _answer(damage_type: str, degree: str) -> str:
    record = {"finding": "主桁に腐食が見られる。", "damage_type": damage_type, "degree": degree,
              "secondary": []}  # fmt: skip
    return json.dumps(record, ensure_ascii=False)


def test_confidence_counts_the_samples_that_agree() -> None:
    record = _answer("腐食", "d")
    samples = [record] * 5 + [_answer("腐食", "c")] * 3
    assert confidence(record, samples, Setting.PM) == pytest.approx(5 / 8)
    assert confidence("not json", samples, Setting.PM) == 0.0
    assert confidence(record, [], Setting.PM) == 0.0


def test_the_threshold_is_the_lowest_whose_bound_holds() -> None:
    rng = np.random.default_rng(0)
    conf = rng.choice(GRID, size=4000)
    miss = (rng.random(4000) < 0.4 * (1 - conf)).astype(float)  # less sure, more misses
    lam = crc_threshold(conf, miss, alpha=0.01)
    n = len(conf)

    def bound(t: float) -> float:
        return n / (n + 1) * float(np.mean((conf >= t) * miss)) + 1 / (n + 1)

    assert lam in GRID and bound(lam) <= 0.01
    lower = [t for t in GRID if t < lam]
    assert not lower or bound(max(lower)) > 0.01
    assert crc_threshold(conf, np.ones(4000), alpha=0.01) == NONE_ACCEPTED  # always a miss
    assert crc_threshold(conf, np.zeros(4000), alpha=0.01) == 0.0  # never a miss


def test_evaluate_reports_shares_risks_and_the_paired_difference() -> None:
    clusters = np.array([f"c{i // 4}" for i in range(40)])
    e7 = {"confidence": np.array([0.5] * 40), "severe_miss": np.zeros(40), "cluster": clusters}
    e14 = {"confidence": np.array([1.0] * 40), "severe_miss": np.zeros(40), "cluster": clusters}
    out = evaluate({"E7": e7, "E14": e14}, {"E7": 0.75, "E14": 0.75}, n_boot=200)
    assert out["E7"]["accepted_share"]["estimate"] == 0.0
    assert out["E14"]["accepted_share"]["estimate"] == 1.0
    assert out["E14_minus_E7_accepted_share"]["estimate"] == pytest.approx(1.0)
