"""Tests for the progress report (table, metrics and figures; CPU only)."""

import dataclasses
import json
from pathlib import Path

import pytest

from alg.core.inspection_record.scoring import GoldRecord, gold_to_json
from alg.core.inspection_record.taxonomy import NO_DAMAGE
from cgm_ml.eval.progress import System, curve_styles, evaluate, load_config, main


def _answer(damage_type: str, degree: str) -> str:
    finding = "損傷なし。" if damage_type == NO_DAMAGE else "主桁に腐食が見られる。"
    record = {"finding": finding, "damage_type": damage_type, "degree": degree, "secondary": []}
    return json.dumps(record, ensure_ascii=False)


SEVERE, MILD, NONE = _answer("腐食", "d"), _answer("腐食", "c"), _answer(NO_DAMAGE, "a")


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
    return path


def _setup(tmp_path: Path) -> Path:
    """Six clusters of two severe and two undamaged photos; three systems; a config."""
    items = []
    for c in range(6):
        for kind, gold in (("s", GoldRecord("腐食", "d", input_text="部材: 主桁")),
                           ("n", GoldRecord(NO_DAMAGE, "a"))):  # fmt: skip
            for j in range(2):
                item = {"id": f"{kind}{c}{j}", "gold": gold_to_json(gold), "setting": "PM",
                        "meta": {"cluster": f"c{c}"}}  # fmt: skip
                items.append(item)
    root = tmp_path / "v1"
    _write_jsonl(root / "rows.jsonl", items)
    severe_ids = {i["id"] for i in items if i["id"].startswith("s")}

    def outputs(name: str, answer: dict[str, list[str]]) -> None:
        _write_jsonl(root / name, [{"id": k, "completions": v} for k, v in answer.items()])

    outputs("zero/outputs.jsonl", {i["id"]: [NONE] for i in items})
    # SFT: right on half the severe photos; its samples call severe on every photo
    sft = {i: [SEVERE if i.endswith("0") and i in severe_ids else NONE] for i in severe_ids}
    sft |= {i["id"]: [NONE] for i in items if i["id"] not in severe_ids}
    outputs("sft/outputs.jsonl", sft)
    outputs("sft_n2/outputs.jsonl", {i["id"]: [SEVERE, NONE] for i in items})
    # RL: same greedy answers, severe samples only where the damage is severe
    outputs("rl/outputs.jsonl", sft)
    outputs("rl_n2/outputs.jsonl",
            {i["id"]: [SEVERE, NONE] if i["id"] in severe_ids else [MILD, NONE] for i in items})  # fmt: skip
    config = tmp_path / "configs" / "progress.yaml"
    config.parent.mkdir()
    config.write_text(
        """
title: "test progress"
root: ../v1
alpha: 0.3
n_boot: 50
items: {PM: rows.jsonl}
groups: {pm: "PM"}
baselines: {pm: SFT}
systems:
  - {id: ZERO, label: "zero-shot", outputs: zero/outputs.jsonl, group: pm}
  - {id: SFT, label: "SFT", outputs: sft/outputs.jsonl, samples: sft_n2/outputs.jsonl, group: pm}
  - {id: RL, label: "RL", outputs: rl/outputs.jsonl, samples: rl_n2/outputs.jsonl, group: pm}
figures:
  - {name: progress, title: "all", x: [ZERO, SFT, RL], references: [SFT]}
  - {name: side_by_side, title: "bars", kind: bars, x: [ZERO, RL], references: [SFT]}
  - {name: blocks, title: "dots", kind: dots, x: [ZERO, SFT, RL], references: [SFT]}
curves: [SFT, RL]
stages:
  names: [zero-shot, SFT, SFT+RL]
  effects: [SFT effect, RL effect]
  rows:
    - {label: "base A", systems: [ZERO, SFT, RL]}
    - {label: "base B", systems: [ZERO, SFT, null]}
  references: [RL]
  note: "base B has no RL run."
""",
        encoding="utf-8",
    )
    return config


def test_load_config_resolves_paths_and_rejects_unknown_ids(tmp_path: Path) -> None:
    path = _setup(tmp_path)
    config = load_config(path)
    assert [s.id for s in config.systems] == ["ZERO", "SFT", "RL"]
    assert config.systems[1].samples == (tmp_path / "v1" / "sft_n2" / "outputs.jsonl").resolve()
    assert config.baselines == {"pm": "SFT"} and config.figures[0].x == ["ZERO", "SFT", "RL"]
    path.write_text(path.read_text("utf-8").replace("curves: [SFT, RL]", "curves: [RL, E99]"))
    with pytest.raises(ValueError, match="E99"):
        load_config(path)


def test_evaluate_gives_the_curve_and_the_operating_point(tmp_path: Path) -> None:
    config = load_config(_setup(tmp_path))
    items = [json.loads(x) for x in config.items["PM"].read_text("utf-8").splitlines()]
    result, scored = evaluate(config.systems[2], {"PM": items}, alpha=0.3, n_boot=50)
    assert result["n"] == 24 and result["greedy"]["severe_undercall_rate"]["estimate"] == 0.5
    selection = result["selection"]
    assert [p["k"] for p in selection["curve"]] == [3, 2, 1]
    assert selection["k"] == 1  # the only k with SUR <= 0.3
    assert selection["metrics"]["severe_undercall_rate"]["estimate"] == 0.0
    assert selection["fa_at_alpha"]["estimate"] == 0.0  # RL fixes misses without false alarms
    assert scored.chosen is not None and scored.counts is not None
    zero, _ = evaluate(config.systems[0], {"PM": items}, alpha=0.3, n_boot=50)
    assert "selection" not in zero
    restricted = System(id="X", label="X", outputs=config.systems[0].outputs, restrict_to="SUB")
    sub, _ = evaluate(restricted, {"PM": items, "SUB": items[:4]}, alpha=0.3, n_boot=50)
    assert sub["n"] == 4


def test_main_writes_the_table_with_paired_differences(tmp_path: Path) -> None:
    config = _setup(tmp_path)
    out = tmp_path / "report"
    main(["--config", str(config), "--out", str(out), "--no-figures"])
    table = (out / "table.md").read_text("utf-8")
    assert "# test progress" in table and "| zero-shot |" in table
    assert "SFT（貪欲法）との差" in table
    report = json.loads((out / "metrics.json").read_text("utf-8"))
    by_id = {s["id"]: s for s in report["systems"]}
    rl = by_id["RL"]["paired"]
    assert rl["greedy"]["severe_undercall_rate"]["difference"]["estimate"] == 0.0
    assert rl["selection"]["severe_undercall_rate"]["difference"]["estimate"] == -0.5
    assert rl["fa_at_alpha"]["difference"]["estimate"] < 0  # fewer false alarms at SUR 0.3
    assert set(by_id["SFT"]["paired"]) == {"baseline", "baseline_label", "selection"}
    assert not (out / "progress.png").exists()


def test_main_draws_the_figures(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    config = _setup(tmp_path)
    out = tmp_path / "report"
    main(["--config", str(config), "--out", str(out), "--n-boot", "20"])
    assert (out / "progress.png").stat().st_size > 0
    assert (out / "selection_curves.png").stat().st_size > 0
    assert (out / "side_by_side.png").stat().st_size > 0
    assert (out / "blocks.png").stat().st_size > 0
    assert (out / "stage_values.png").stat().st_size > 0
    assert (out / "stage_effects.png").stat().st_size > 0


def test_stages_give_each_step_its_paired_effect(tmp_path: Path) -> None:
    config = _setup(tmp_path)
    stages = load_config(config).stages
    assert stages is not None and stages.rows[1].systems == ["ZERO", "SFT", None]
    out = tmp_path / "report"
    main(["--config", str(config), "--out", str(out), "--no-figures"])
    report = json.loads((out / "metrics.json").read_text("utf-8"))["stages"]
    sft_step, rl_step = report["rows"][0]["steps"]
    assert (sft_step["from"], sft_step["to"], rl_step["from"]) == ("ZERO", "SFT", "SFT")
    # SFT finds half the severe photos the zero-shot model misses; no curve at zero-shot
    assert sft_step["greedy"]["severe_undercall_rate"]["difference"]["estimate"] == -0.5
    assert "type_macro_f1" in sft_step["greedy"] and "fa_at_alpha" not in sft_step
    assert "selection" not in rl_step  # a step compares greedy with greedy, and the curves
    assert rl_step["greedy"]["severe_undercall_rate"]["difference"]["estimate"] == 0.0
    assert rl_step["fa_at_alpha"]["difference"]["estimate"] < 0
    assert report["rows"][1]["steps"][1] is None  # base B has no RL run
    table = (out / "table.md").read_text("utf-8")
    assert "## 段階ごとの値と効果：zero-shot → SFT → SFT+RL" in table
    assert "| base A | SFT effect（zero-shot → SFT） | " in table
    assert "|  | SFT+RL | — |" in table and "base B has no RL run." in table


def test_selection_curves_pair_up_by_base_model(tmp_path: Path) -> None:
    config = load_config(_setup(tmp_path))
    # base A's SFT dashed and its RL solid in one colour; a system outside the stages comes after
    assert curve_styles(config, ["SFT", "RL", "OTHER"]) == {
        "SFT": ("C0", "--"), "RL": ("C0", "-"), "OTHER": ("C2", "-")}  # fmt: skip
    plain = dataclasses.replace(config, stages=None)
    assert curve_styles(plain, ["SFT", "RL"]) == {"SFT": ("C0", "-"), "RL": ("C1", "-")}


def test_stages_must_match_their_names(tmp_path: Path) -> None:
    path = _setup(tmp_path)
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("[ZERO, SFT, null]", "[ZERO, SFT]"), encoding="utf-8")
    with pytest.raises(ValueError, match="base B"):
        load_config(path)
    path.write_text(text.replace("[SFT effect, RL effect]", "[SFT effect]"), encoding="utf-8")
    with pytest.raises(ValueError, match="effects"):
        load_config(path)
    path.write_text(text.replace("[ZERO, SFT, null]", "[ZERO, SFT, E99]"), encoding="utf-8")
    with pytest.raises(ValueError, match="E99"):
        load_config(path)


def test_a_figure_kind_must_be_known(tmp_path: Path) -> None:
    path = _setup(tmp_path)
    path.write_text(
        path.read_text(encoding="utf-8").replace("kind: bars", "kind: pie"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="kind"):
        load_config(path)
