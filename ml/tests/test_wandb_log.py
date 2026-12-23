"""Evaluation summaries for W&B: flattening, config pairs, and the guard without wandb."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cgm_ml.eval import wandb_log
from cgm_ml.eval.wandb_log import flatten, parse_config

METRICS = {
    "n": 4867,
    "degree_qwk": {"estimate": 0.25, "low": 0.17, "high": 0.33},
    "type_macro_f1_labels": ["腐食", "損傷なし"],
    "consistency_pass": {"C1": 1.0, "C2": 0.98},
    "strict_format_rate": None,
    "flag": True,
}


def test_flatten() -> None:
    assert flatten(METRICS) == {
        "n": 4867,
        "degree_qwk": 0.25,
        "degree_qwk_low": 0.17,
        "degree_qwk_high": 0.33,
        "type_macro_f1_labels": '["腐食", "損傷なし"]',
        "consistency_pass/C1": 1.0,
        "consistency_pass/C2": 0.98,
        "flag": 1,
    }


def test_parse_config() -> None:
    assert parse_config(["split=val", "model=Qwen3.8-27B", "note=a=b"]) == {
        "split": "val",
        "model": "Qwen3.8-27B",
        "note": "a=b",
    }
    with pytest.raises(SystemExit, match="key=value"):
        parse_config(["oops"])


def test_main_logs_the_summary_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: dict[str, Any] = {}

    class Run:
        url = "https://wandb.example/run"
        summary: dict[str, Any] = {}

        def finish(self) -> None:
            calls["finished"] = True

    def init(**kwargs: Any) -> Run:  # noqa: ANN401
        calls["init"] = kwargs
        return Run()

    fake = SimpleNamespace(init=init, Image=object, Video=object)
    monkeypatch.setattr(wandb_log, "wandb", fake)
    monkeypatch.setenv("WANDB_PROJECT", "civil-graph-model-oes2027")
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(METRICS), encoding="utf-8")
    wandb_log.main(
        ["--metrics", str(path), "--name", "e1-val", "--group", "E1", "--config", "split=val"]
    )
    assert calls["init"]["job_type"] == "eval" and calls["init"]["group"] == "E1"
    assert calls["init"]["config"] == {"split": "val", "metrics_file": "metrics.json"}
    assert Run.summary["degree_qwk_low"] == 0.17 and calls["finished"]
    assert fake.Image("pixels") is None  # the guard was applied before logging


def test_main_refuses_without_wandb(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(wandb_log, "wandb", None)
    with pytest.raises(SystemExit, match="not installed"):
        wandb_log.main(["--metrics", str(tmp_path / "m.json"), "--name", "x", "--group", "g"])
