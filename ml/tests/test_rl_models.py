"""RL against its own SFT per base model, and the selection that keeps the damage type."""

import json
from pathlib import Path
from typing import Any

import yaml

from alg.core.inspection_record.scoring import GoldRecord, gold_to_json
from alg.core.inspection_record.taxonomy import NO_DAMAGE
from cgm_ml.eval.rl_models import against_h2, evaluate, load_config, render


def _answer(damage_type: str, degree: str) -> str:
    finding = "損傷なし。" if damage_type == NO_DAMAGE else "主桁に損傷が見られる。"
    record = {"finding": finding, "damage_type": damage_type, "degree": degree, "secondary": []}
    return json.dumps(record, ensure_ascii=False)


SEVERE, MILD, NONE = _answer("腐食", "d"), _answer("腐食", "c"), _answer(NO_DAMAGE, "a")
OTHER = _answer("亀裂", "e")  # severe, but outside corrosion's family
GOLDS = (GoldRecord("腐食", "d"), GoldRecord("腐食", "d"), GoldRecord("腐食", "c"),
         GoldRecord(NO_DAMAGE, "a"), GoldRecord(NO_DAMAGE, "a"))  # fmt: skip

# Per photo j of a cluster: greedy answer and the eight samples. The SFT misses photo 1; the RL
# system does not. SFT-A pays false alarms on photo 4 before it fixes photo 1; SFT-B's samples on
# photo 2 name another type, so the plain rule changes the type there.
SYSTEMS: dict[str, tuple[list[str], list[list[str]]]] = {
    "SFT-A": ([SEVERE, MILD, MILD, NONE, NONE],
              [[SEVERE] * 8, [SEVERE] * 4 + [MILD] * 4, [MILD] * 8, [NONE] * 8,
               [SEVERE] * 5 + [NONE] * 3]),
    "SFT-B": ([SEVERE, MILD, MILD, NONE, NONE],
              [[SEVERE] * 8, [SEVERE] * 4 + [MILD] * 4, [OTHER] * 6 + [MILD] * 2, [NONE] * 8,
               [SEVERE] * 3 + [NONE] * 5]),
    "RL": ([SEVERE, SEVERE, MILD, NONE, NONE],
           [[SEVERE] * 8, [SEVERE] * 8, [MILD] * 8, [NONE] * 8, [NONE] * 8]),
}  # fmt: skip


def _write(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), "utf-8")


def _config(tmp_path: Path) -> Path:
    for split in ("test", "calib"):
        items = [{"id": f"{split}{c}-{j}", "gold": gold_to_json(gold), "setting": "PM",
                  "meta": {"cluster": f"{split}c{c}"}}
                 for c in range(30) for j, gold in enumerate(GOLDS)]  # fmt: skip
        _write(tmp_path / "items" / f"{split}.jsonl", items)
        for system, (greedy, samples) in SYSTEMS.items():
            j = lambda item: int(item["id"].rsplit("-", 1)[1])  # noqa: E731
            _write(tmp_path / system / f"{split}_greedy.jsonl",
                   [{"id": i["id"], "completions": [greedy[j(i)]]} for i in items])  # fmt: skip
            _write(tmp_path / system / f"{split}_samples.jsonl",
                   [{"id": i["id"], "completions": samples[j(i)]} for i in items])  # fmt: skip
    config = {
        "title": "test",
        "root": ".",
        "n_boot": 200,
        "items": {"test": "items/test.jsonl", "calib": "items/calib.jsonl"},
        "systems": {
            s: {
                "greedy": {sp: f"{s}/{sp}_greedy.jsonl" for sp in ("test", "calib")},
                "samples": {sp: f"{s}/{sp}_samples.jsonl" for sp in ("test", "calib")},
                "k": 4,
            }
            for s in SYSTEMS
        },  # fmt: skip
        "models": [
            {"label": "A", "sft": "SFT-A", "rl": ["RL"]},
            {"label": "B", "sft": "SFT-B", "rl": ["RL"]},
        ],  # fmt: skip
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return path


def test_rl_lowers_false_alarms_at_the_target_miss_rate(tmp_path: Path) -> None:
    config = load_config(_config(tmp_path))
    report = evaluate(config)
    a = report["models"][0]["rl"][0]
    assert a["greedy"]["severe_undercall_rate"]["difference"]["estimate"] < 0
    assert a["fa_at_sur"]["a"] == 0.5 and a["fa_at_sur"]["b"] == 0.0  # SFT-A pays photo 4
    assert a["fa_at_sur"]["decided"]
    assert "A" in render(config, report)
    json.dumps(report)  # writable as rl_models.json


def test_keeping_the_type_meets_h2_where_the_plain_rule_changes_types(tmp_path: Path) -> None:
    report = evaluate(load_config(_config(tmp_path)))
    b = report["models"][1]["selection"]["SFT-B"]
    assert b["keep_type"]["k"] == 4  # calib: the largest k fixing photo 1, before photo 4's alarm
    assert b["keep_type"]["test"]["meets_h2_conditions"]
    plain = b["plain"]["test"]
    assert not plain["non_inferiority"]["type_accuracy"]["holds"]  # photo 2 renamed 亀裂
    assert not plain["meets_h2_conditions"]


def test_against_h2_reads_the_margins() -> None:
    def metric(estimate: float, low: float, high: float) -> dict[str, Any]:
        return {"difference": {"estimate": estimate, "low": low, "high": high}}

    result = {
        "severe_undercall_rate": {
            "a": 0.2,
            "b": 0.1,
            "ratio": {"estimate": 0.5, "low": 0.4, "high": 0.6},
            "ratio_p_value": {"p": 0.001},
        },  # fmt: skip
        "type_accuracy": metric(-0.005, -0.009, 0.0),
        "degree_qwk": metric(0.01, 0.0, 0.02),
        "false_alarm_rate": metric(0.005, 0.0, 0.0099),
    }
    assert against_h2(result)["meets_h2_conditions"]
    result["type_accuracy"] = metric(-0.005, -0.011, 0.0)
    assert not against_h2(result)["meets_h2_conditions"]
