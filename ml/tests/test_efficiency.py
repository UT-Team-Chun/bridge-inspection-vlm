import datetime
import json
from pathlib import Path

import pytest

from cgm_ml.eval import efficiency as eff


def _log(path: Path, watts: list[float], mem: float = 30000.0) -> Path:
    start = datetime.datetime(2026, 10, 22, 10, 0, 0)
    lines = []
    for i, w in enumerate(watts):
        stamp = (start + datetime.timedelta(seconds=i)).strftime("%Y/%m/%d %H:%M:%S.%f")[:-3]
        lines.append(f"{stamp}, {w} W, {mem + i} MiB")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_gpu_log_sums_power_over_time(tmp_path: Path) -> None:
    out = eff.gpu_log(_log(tmp_path / "g.csv", [360.0] * 11))
    assert out["hours"] == pytest.approx(10 / 3600)
    assert out["energy_wh"] == pytest.approx(360 * 11 / 3600)
    assert out["max_memory_mib"] == pytest.approx(30010)


def test_gpu_log_counts_each_sample_as_one_second(tmp_path: Path) -> None:
    path = tmp_path / "g.csv"
    path.write_text(
        "2026/10/22 10:00:00.000, 100 W, 1 MiB\n2026/10/22 10:01:00.000, 100 W, 1 MiB\n"
        "not a row\n",
        encoding="utf-8",
    )
    out = eff.gpu_log(path)
    assert out["energy_wh"] == pytest.approx(200 / 3600) and out["hours"] == pytest.approx(
        60 / 3600
    )


def test_rows_from_the_index_and_from_logs(tmp_path: Path) -> None:
    index = {"jobs": [{"job": "1", "gpu": {"hours": 2.0, "energy_wh": 1200.0,
                                             "max_memory_mib": 90000}}]}  # fmt: skip
    (tmp_path / "index.json").write_text(json.dumps(index), encoding="utf-8")
    _log(tmp_path / "gpu48-node.csv", [200.0] * 3601)
    config = {
        "index": "index.json",
        "inference": [
            {"label": "a", "gpu": "GH200", "photos": 12000, "jobs": [1]},
            {"label": "b", "gpu": "RTX PRO 5000", "photos": 3600, "logs": ["gpu48-node.csv"]},
        ],
        "training": [{"label": "t", "gpu": "GH200", "steps": 600, "jobs": ["1"]}],
    }
    out = eff.run(config, tmp_path)
    a, b = out["inference"]
    assert a["wh_per_1000_photos"] == pytest.approx(100.0) and a["photos_per_s"] == pytest.approx(
        1.67
    )
    assert b["gpu_hours"] == pytest.approx(1.0) and b["kwh"] == pytest.approx(0.2, abs=0.01)
    assert out["training"][0]["steps"] == 600 and out["training"][0]["kwh"] == pytest.approx(1.2)
    assert "| a | GH200 | 12000 |" in eff.render(out)
    with pytest.raises(ValueError):
        eff.run({"index": "index.json", "inference": [{"label": "x", "jobs": [9]}]}, tmp_path)
