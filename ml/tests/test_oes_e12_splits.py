"""E12 on temporal and OOD: absolute metrics and H6's statistic (made-up answers, CPU only)."""

import math

import pytest

from cgm_ml.eval.oes_e12_splits import splits
from test_hypotheses import _data


def test_e12_splits_report_metrics_and_kept_gains() -> None:
    out = splits(_data())
    assert out["k"] == 1
    for split in ("temporal", "ood"):
        entry = out[split]
        # the made-up E12 greedy misses half of the severe photographs; selection recovers them,
        # at the cost of false alarms on the photographs whose samples call severe damage
        assert entry["greedy"]["severe_undercall_rate"]["estimate"] == pytest.approx(0.5)
        assert entry["selection"]["severe_undercall_rate"]["estimate"] == pytest.approx(0.0)
        assert entry["selection"]["sur_within_target"]
        assert entry["selection"]["false_alarm_rate"]["estimate"] == pytest.approx(0.5)
        cut = entry["kept:sur_cut"]
        assert cut["kept"] == pytest.approx(1.0) and cut["p"] == 0.0
        assert math.isfinite(entry["kept:qwk"]["statistic"])
    assert out["temporal"]["photos"] == 60  # the 2025 inspections only (odd clusters)
