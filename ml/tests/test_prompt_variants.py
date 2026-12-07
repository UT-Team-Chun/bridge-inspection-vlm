import json
import re
from pathlib import Path

import pytest

from alg.core.inspection_record.taxonomy import DAMAGE_TYPES, NO_DAMAGE, OUTPUT_TYPE_VOCABULARY
from cgm_ml import prompt_variants as pv
from cgm_ml.prompts import PromptInput, Setting, build_messages


def _grades(text: str) -> tuple[str, ...]:
    if "〜" in text:
        first, last = text.split("〜")
        return tuple(chr(c) for c in range(ord(first), ord(last) + 1))
    return tuple(text.split("・"))


def test_guide_lists_every_type_with_the_taxonomy_grades() -> None:
    entries = dict(re.findall(r"^- ([^（\n]+)（([a-e〜・]+)）", pv.MANUAL_GUIDE, flags=re.M))
    assert set(entries) == set(OUTPUT_TYPE_VOCABULARY)
    by_name = {d.name: d.degrees for d in DAMAGE_TYPES}
    for name, grades in entries.items():
        expected = ("a",) if name == NO_DAMAGE else by_name[name]
        assert _grades(grades) == expected, name


def _row(member: str = "主桁", material: str = "鋼") -> dict:
    messages = build_messages(Setting.PM, PromptInput(member=member, material=material))
    return {"id": "q1", "messages": messages, "images": ["images/x.jpg"], "gold": "{}"}


def test_manual_variant_changes_only_the_system_prompt() -> None:
    row = _row()
    out = pv.apply_variant(row, pv.MANUAL)
    assert out["messages"][0]["content"].endswith(pv.MANUAL_GUIDE)
    assert out["messages"][1] == row["messages"][1]
    assert out["images"] == row["images"] and out["id"] == "q1"
    assert out["prompt_variant"].startswith("manual:")
    with pytest.raises(ValueError):
        pv.manual_messages([{"role": "system", "content": "other"}, row["messages"][1]])


def test_examples_go_between_the_context_and_the_instructions() -> None:
    row = _row()
    train = {
        f"t{i}": (
            "部材: 主桁（鋼）",
            {"finding": f"所見{i}", "damage_type": "腐食", "degree": "d"},
        )
        for i in range(10)
    }
    neighbors = {"q1": [f"t{i}" for i in range(10)]}
    out = pv.apply_variant(row, pv.EXAMPLES, neighbors, train)
    user = out["messages"][1]["content"]
    assert user.startswith("<image>\n部材: 主桁（鋼）\n参考：")
    assert user.index("8. 部材") < user.index("この写真の点検記録を")
    assert "9. 部材" not in user and out["examples"] == [f"t{i}" for i in range(8)]
    with pytest.raises(ValueError):
        pv.apply_variant(row, pv.EXAMPLES, {"q1": ["t0"]}, train)


def test_blackboard_variant_replaces_the_prompt() -> None:
    out = pv.apply_variant(_row(), pv.BLACKBOARD)
    assert [m["role"] for m in out["messages"]] == ["system", "user"]
    assert out["messages"][1]["content"].startswith("<image>\n")
    assert "blackboard" in out["messages"][1]["content"]


def test_cli_writes_next_to_the_rows(tmp_path: Path) -> None:
    rows = tmp_path / "rows.jsonl"
    rows.write_text(json.dumps(_row(), ensure_ascii=False) + "\n", encoding="utf-8")
    pv.main(["--rows", str(rows), "--out", str(tmp_path / "rows_e2.jsonl"), "--variant", "manual"])
    written = json.loads((tmp_path / "rows_e2.jsonl").read_text(encoding="utf-8"))
    assert written["messages"][0]["content"].endswith(pv.MANUAL_GUIDE)
    other = tmp_path / "elsewhere"
    other.mkdir()
    with pytest.raises(SystemExit):
        pv.main(["--rows", str(rows), "--out", str(other / "x.jsonl"), "--variant", "manual"])


def test_training_records_read_member_and_target(tmp_path: Path) -> None:
    path = tmp_path / "train.jsonl"
    row = {
        "id": "t1",
        "gold": json.dumps({"input_text": "部材: 床版（コンクリート）"}, ensure_ascii=False),
        "target": json.dumps({"finding": "損傷なし。", "damage_type": "損傷なし", "degree": "a"}),
    }
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    member, target = pv.training_records(path)["t1"]
    assert member == "部材: 床版（コンクリート）" and target["degree"] == "a"


def test_marks_variant_asks_for_boards_marks_and_scales() -> None:
    row = {"id": "x", "images": ["a.jpg"], "messages": [{"role": "system", "content": "s"},
                                                        {"role": "user", "content": "u"}]}  # fmt: skip
    out = pv.apply_variant(row, pv.MARKS)
    assert out["messages"][-1]["content"] == pv.MARKS_USER
    assert out["images"] == ["a.jpg"] and out["id"] == "x"
    assert out["prompt_variant"].startswith("marks:")
    for key in ("blackboard", "marks", "crack_scale", "text"):
        assert f"- {key}:" in pv.MARKS_USER
