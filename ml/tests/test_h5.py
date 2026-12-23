"""H5's analysis: which records are compared, how verdicts become a win rate, which test is run."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from alg.core.inspection_record.schema import ParsedOutput, Setting, render_output
from alg.core.inspection_record.scoring import GoldRecord, gold_to_json
from alg.core.inspection_record.taxonomy import NO_DAMAGE
from cgm_ml.eval.h5 import Config, fact_flags, load_config, main, run, win_rate
from cgm_ml.eval.hypotheses import h5_checks
from cgm_ml.eval.judge import DIMENSIONS, Judge, JudgeCache, Transport

LOCAL = "http://judge.local-llm.svc:8000/v1"
CORROSION = ParsedOutput("主桁に腐食が見られる。", "腐食", "d", ())
CRACK = ParsedOutput("主桁にひびわれが見られる。", "ひびわれ", "d", ())
NONE = ParsedOutput("損傷なし。", NO_DAMAGE, "a", ())


def _record(output: ParsedOutput) -> str:
    return render_output(output, Setting.PM)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
    return path


def _setup(tmp_path: Path, trusted: list[str]) -> Path:
    """Eight sites of five corroded photographs. E7 says crack on photos 0-1 (wrong) and
    corrosion elsewhere; E14's greedy answer says corrosion everywhere and its samples agree, so
    its selection is corrosion: E14 is right where E7 is wrong and identical elsewhere. One row is
    outside the subset."""
    root = tmp_path / "v1"
    items, e7, e14, samples = [], [], [], []
    for site in range(8):
        for j in range(5):
            pid = f"s{site}p{j}"
            gold = GoldRecord("腐食", "d", input_text="部材: 主桁（鋼）")
            meta = {"cluster": f"site{site}", "split": "test_id"}
            items.append({"id": pid, "setting": "PM", "gold": gold_to_json(gold),
                          "target": _record(CORROSION), "meta": meta})  # fmt: skip
            e7.append({"id": pid, "completions": [_record(CRACK if j < 2 else CORROSION)]})
            e14.append({"id": pid, "completions": [_record(CORROSION)]})
            samples.append({"id": pid, "completions": [_record(CORROSION)] * 8})
    items.append({**items[0], "id": "other", "meta": {"cluster": "x", "split": "val"}})
    _write_jsonl(root / "rows.jsonl", items)
    _write_jsonl(root / "e7.jsonl", e7)
    _write_jsonl(root / "e14.jsonl", e14)
    _write_jsonl(root / "e14_n8.jsonl", samples)
    validation = tmp_path / "configs" / "validation.json"
    validation.parent.mkdir()
    validation.write_text(json.dumps({"trusted": trusted}), encoding="utf-8")
    config = tmp_path / "configs" / "h5.yaml"
    config.write_text(
        f"""
title: "test H5"
root: ../v1
items: rows.jsonl
subset: {{split: test_id}}
n_boot: 200
workers: 2
E14: {{greedy: e14.jsonl, samples: e14_n8.jsonl, k: 1}}
E7: {{greedy: e7.jsonl}}
judges:
  - {{name: first, primary: true, provider: openai, base_url: "{LOCAL}", cache: cache/first,
      validation: validation.json}}
  - {{name: second, provider: openai, base_url: "{LOCAL}", cache: cache/second,
      validation: validation.json}}
facts: first
greedy_too: true
""",
        encoding="utf-8",
    )
    return config


def _sections(user: str) -> dict[str, str]:
    out = {}
    for block in user.split("\n\n"):
        if block.startswith("## "):
            title, _, body = block[3:].partition("\n")
            out[title] = body
    return out


def content_judge(url: str, headers: Mapping[str, str], body: Mapping[str, Any], timeout: float):
    """Pairwise: the candidate with the reference's damage type wins every dimension; facts: the
    damage types written in the finding."""
    user = str(body["messages"][-1]["content"])
    parts = _sections(user)
    if "候補 A" in parts:
        reference = json.loads(parts["参照（点検員の記録）"])["damage_type"]
        a, b = (json.loads(parts[f"候補 {s}"])["damage_type"] == reference for s in "AB")
        choice = "tie" if a == b else ("A" if a else "B")
        content = json.dumps(dict.fromkeys(DIMENSIONS, choice))
    else:
        finding = parts["所見"]
        types = [t for t in ("腐食", "ひびわれ") if t in finding]
        content = json.dumps({"members": ["主桁"], "damage_types": types, "progression": None,
                              "numbers": []}, ensure_ascii=False)  # fmt: skip
    return {"choices": [{"message": {"content": content}}], "usage": {}}


def _judges(config: Config, transport: Transport = content_judge) -> dict[str, Judge]:
    """The config's judges answering offline, with their caches (main then reads from them)."""
    return {
        s.name: Judge(s.config, cache=JudgeCache(s.cache), transport=transport)
        for s in config.judges
    }


def test_wins_identical_records_and_the_test_on_overall(tmp_path: Path) -> None:
    config = load_config(_setup(tmp_path, list(DIMENSIONS)))
    report = run(config, judges=_judges(config))
    assert report["photos"] == 40  # the row outside the subset is left out
    overall = report["judges"]["first"]["dimensions"]["overall"]
    assert (overall["E14"], overall["E7"], overall["identical"]) == (16, 0, 24)
    assert overall["win_rate"]["estimate"] == 1.0 and overall["p_one_sided"] == 0.0
    test = report["test"]
    assert (test["judge"], test["dimension"], test["decided"]) == ("first", "overall", True)
    assert test["check"]["estimate"] == pytest.approx(0.5)
    facts = report["facts"]
    assert facts["off_label"]["E7"] == 0.0  # E7's crack findings name crack: consistent
    assert facts["unsupported_type"]["E7"] == pytest.approx(16 / 40)  # crack: another family
    assert facts["unsupported_type"]["E14"] == 0.0
    assert facts["unsupported_type"]["difference"]["estimate"] == pytest.approx(-0.4)
    greedy = report["greedy"]  # E14's greedy answers are its selections here: the same verdicts
    assert greedy["judge"] == "first" and greedy["dimensions"]["overall"]["E14"] == 16


def test_the_test_falls_back_to_faithfulness_then_to_none(tmp_path: Path) -> None:
    config = load_config(_setup(tmp_path, ["type", "faithfulness"]))
    report = run(config, judges=_judges(config))
    assert report["test"]["dimension"] == "faithfulness"
    assert set(report["judges"]["second"]["dimensions"]) == {"type", "faithfulness"}
    config = load_config(_setup(tmp_path / "again", ["type"]))
    report = run(config, judges=_judges(config))
    assert report["test"]["decided"] is False and report["test"]["dimension"] is None


def test_identical_records_cost_no_request(tmp_path: Path) -> None:
    calls: list[str] = []

    def counting(url: str, headers: Mapping[str, str], body: Mapping[str, Any], timeout: float):
        calls.append(str(body["messages"][-1]["content"]))
        return content_judge(url, headers, body, timeout)

    config = load_config(_setup(tmp_path, list(DIMENSIONS)))
    run(config, judges=_judges(config, counting))
    pairwise = [_sections(c) for c in calls if "候補 A" in c]
    assert (
        pairwise
    )  # the differing photographs were judged (identical requests come from the cache)
    assert all(p["候補 A"] != p["候補 B"] for p in pairwise)  # identical records never were


def test_win_rate_counts_and_the_one_sided_p() -> None:
    outcomes = ["E14"] * 3 + ["E7"] * 1 + ["undecided", "identical"]
    clusters = ["a", "a", "b", "b", "c", "c"]
    stats = win_rate(outcomes, clusters, n_boot=500)
    assert (stats["E14"], stats["E7"], stats["undecided"], stats["identical"]) == (3, 1, 1, 1)
    assert stats["win_rate"]["estimate"] == pytest.approx(0.75)
    assert 0.0 <= stats["p_one_sided"] <= 1.0
    assert win_rate([], [], n_boot=10) == {
        "n": 0,
        "E14": 0,
        "E7": 0,
        "undecided": 0,
        "identical": 0,
    }


def test_fact_flags() -> None:
    gold = GoldRecord("腐食", "d")
    assert fact_flags(frozenset({"腐食"}), CORROSION, gold) == (False, False)
    assert fact_flags(frozenset({"うき"}), CORROSION, gold) == (True, True)
    assert fact_flags(frozenset(), NONE, GoldRecord(NO_DAMAGE, "a")) == (False, False)
    assert fact_flags(frozenset({"腐食"}), NONE, GoldRecord(NO_DAMAGE, "a")) == (True, True)


def test_main_writes_the_report_and_hypotheses_reads_its_check(tmp_path: Path) -> None:
    config = _setup(tmp_path, list(DIMENSIONS))
    out = tmp_path / "report"
    loaded = load_config(config)
    cached = run(loaded, judges=_judges(loaded))  # fills the caches main reads from
    assert cached["test"]["decided"]
    main(["--config", str(config), "--out", str(out), "--records", str(tmp_path / "rec.json")])
    report = json.loads((out / "h5.json").read_text(encoding="utf-8"))
    assert report["test"]["check"]["name"] == "judge_overall_win_rate"
    assert "records" not in report and (tmp_path / "rec.json").exists()
    assert "H5 の検定" in (out / "h5.md").read_text(encoding="utf-8")
    (check,) = h5_checks(out / "h5.json")
    assert (check.hypothesis, check.direction, check.p) == ("H5", "higher", 0.0)
    assert h5_checks(None) == []


def test_exactly_one_primary_judge(tmp_path: Path) -> None:
    config = _setup(tmp_path, list(DIMENSIONS))
    text = config.read_text(encoding="utf-8")
    config.write_text(text.replace("primary: true, ", ""), encoding="utf-8")
    with pytest.raises(ValueError, match="exactly one judge"):
        load_config(config)
