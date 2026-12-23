"""The main damages one at a time (JSCE paper, after G4): counts on a world whose answers are known."""

import json
from pathlib import Path
from typing import Any

import yaml

from alg.core.inspection_record.taxonomy import Material
from alg.core.inspection_record.scoring import GoldRecord, gold_to_json
from cgm_ml.eval.main_damages import (
    NO_ANSWER,
    OTHER_GROUP,
    SAME_GROUP,
    analyse_type,
    choose_examples,
    evaluate,
    load_config,
)
from cgm_ml.eval.score import score_rows


def _answer(damage_type: str, degree: str) -> str:
    return json.dumps({"finding": "主桁に腐食が見られる。", "damage_type": damage_type,
                       "degree": degree, "secondary": []}, ensure_ascii=False)  # fmt: skip


def _world() -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    """60 photographs on 6 sites: 45 recorded corrosion d (30 answered right, 5 milder, 5 as coating
    deterioration, 3 as steel cracking, 2 unreadable), 10 coating deterioration c (2 answered as
    corrosion), 5 without damage; the untrained system says no damage throughout."""
    items, ft, zs = [], {}, {}
    plan = ([("腐食", "d", ("腐食", "d"))] * 30 + [("腐食", "d", ("腐食", "b"))] * 5
            + [("腐食", "d", ("防食機能の劣化", "d"))] * 5 + [("腐食", "d", ("亀裂", "c"))] * 3
            + [("腐食", "d", None)] * 2 + [("防食機能の劣化", "c", ("腐食", "d"))] * 2
            + [("防食機能の劣化", "c", ("防食機能の劣化", "c"))] * 8 + [("損傷なし", "a", ("損傷なし", "a"))] * 5)  # fmt: skip
    for i, (gold_type, grade, answer) in enumerate(plan):
        rid = f"r{i:03d}"
        gold = GoldRecord(damage_type=gold_type, degree=grade, material=Material.STEEL)
        items.append({"id": rid, "setting": "PM", "gold": gold_to_json(gold), "images": [f"{rid}.jpg"],
                      "target": json.dumps({"finding": "主桁に腐食が見られる。"}, ensure_ascii=False),
                      "meta": {"cluster": f"s{i % 6}", "member": "主桁" if i % 2 else "支承本体",
                               "eval_core": i >= 20, "previous_degree": "c" if i % 3 else "d",
                               "progression": "no_change", "progression_source": "memo"}})  # fmt: skip
        ft[rid] = "not json" if answer is None else _answer(*answer)
        zs[rid] = _answer("損傷なし", "a")
    return items, {"FT1": ft, "FT2": dict(ft), "ZS": zs}


def test_one_type_gives_the_counts_the_world_holds() -> None:
    items, outputs = _world()
    scored = {sid: score_rows(items, out) for sid, out in outputs.items()}
    r = analyse_type("腐食", items, scored, ("FT1", "FT2"), n_boot=50, min_member=10)
    assert r["records"]["photos"] == 45 and r["records"]["sites"] == 6
    assert r["records"]["grades"] == {"d": 45}
    assert r["systems"]["FT1"]["recall"]["estimate"] == 35 / 45
    assert r["systems"]["FT1"]["precision"]["estimate"] == 35 / 37
    assert r["systems"]["ZS"]["recall"]["estimate"] == 0.0
    g = r["grades"]["FT1"]
    assert g["type_right"] == 35 and g["exact"]["estimate"] == 30 / 35
    assert g["milder"]["estimate"] == 5 / 35 and g["more_severe"]["estimate"] == 0.0
    # a miss: corrosion d answered b, as another group, or unreadable; coating d is the same group
    assert g["severe_undercall"]["estimate"] == (5 + 3 + 2) / 45
    assert r["by_grade"] == {"d|b": 5.0, "d|d": 30.0, f"d|{NO_ANSWER}": 2.0,
                             f"d|{OTHER_GROUP}": 3.0, f"d|{SAME_GROUP}": 5.0}  # fmt: skip
    assert set(r["by_member"]) == {"主桁", "支承本体"}
    assert r["ceiling"]["with_previous"]["n"] == 45
    assert r["wrong_answers"][0] == {"answer": "防食機能の劣化", "per_model": 5.0}
    assert r["false_answers"] == [{"record": "防食機能の劣化", "per_model": 2.0}]


def test_examples_follow_the_rules_in_id_order() -> None:
    items, outputs = _world()
    scored = {sid: score_rows(items, out) for sid, out in outputs.items()}
    ex = choose_examples("腐食", items, scored, ("FT1", "FT2"), skip={"r020"})
    assert ex["right"]["id"] == "r021" and ex["right"]["eval_core"]  # r020 shows a blackboard
    assert ex["grade"]["id"] == "r030" and ex["grade"]["answers"] == [("腐食", "b")] * 2
    assert ex["group"]["id"] == "r040"  # steel cracking: outside the corrosion group
    none = choose_examples("亀裂", items, scored, ("FT1", "FT2"), skip=set())
    assert none == {"right": None, "grade": None, "group": None}
    early = choose_examples(
        "腐食", items, scored, ("FT1", "FT2"), skip={f"r{i:03d}" for i in range(20, 30)}
    )
    assert early["right"]["id"] == "r000" and not early["right"]["eval_core"]  # from the rest


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )


def test_evaluate_reads_the_config(tmp_path: Path) -> None:
    items, outputs = _world()
    _write(tmp_path / "rows.jsonl", items)
    for sid, out in outputs.items():
        _write(
            tmp_path / sid / "outputs.jsonl",
            [{"id": k, "completions": [v]} for k, v in out.items()],
        )
    _write(
        tmp_path / "bb" / "outputs.jsonl",
        [{"id": "r020", "completions": ['{"blackboard": true}']}],
    )
    config = {"title": "t", "root": ".", "items": "rows.jsonl", "types": ["腐食", "床版ひびわれ"],
              "systems": {sid: f"{sid}/outputs.jsonl" for sid in outputs},
              "fine_tuned": ["FT1", "FT2"], "n_boot": 30, "blackboard": "bb/outputs.jsonl"}  # fmt: skip
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    report = evaluate(load_config(tmp_path / "c.yaml"))
    assert report["blackboard_skipped"] == 1
    assert report["types"]["腐食"]["examples"]["right"]["id"] == "r021"
    assert report["types"]["床版ひびわれ"]["records"]["photos"] == 0
