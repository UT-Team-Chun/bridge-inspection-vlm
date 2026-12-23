"""Tests for the offline preference data (E11 DPO / E12 RFT; CPU only)."""

import json
from pathlib import Path

import pytest

from alg.core.inspection_record.schema import Setting
from alg.core.inspection_record.scoring import GoldRecord, gold_to_json, score_record
from alg.core.inspection_record.taxonomy import NO_DAMAGE
from cgm_ml.rewards import NON_THINKING_PREFIX, PRESETS
from cgm_ml.train.preference import build, main, read_candidates, score_candidates

CONFIG = PRESETS["full"]
GOLD = GoldRecord(damage_type="腐食", degree="d", input_text="部材: 主桁")  # severe


def _answer(damage_type: str, degree: str, finding: str) -> str:
    record = {"finding": finding, "damage_type": damage_type, "degree": degree, "secondary": []}
    return json.dumps(record, ensure_ascii=False)


RIGHT = _answer("腐食", "d", "主桁に腐食が見られる。")
MISSED = _answer(NO_DAMAGE, "a", "損傷なし。")  # under-calls the severe gold
BROKEN = "腐食 d"  # fails the format gate


def _row(row_id: str = "r1", gold: GoldRecord = GOLD) -> dict:
    return {
        "id": row_id,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "<image>部材: 主桁"},
        ],
        "images": ["images/r1.jpg"],
        "gold": gold_to_json(gold),
        "setting": Setting.PM.value,
        "target": RIGHT,
        "meta": {"office": "x"},
    }


def _reward(text: str) -> float:
    return score_record(text, GOLD, Setting.PM, CONFIG).total


def test_premise_right_beats_missed_by_more_than_the_gap() -> None:
    assert _reward(RIGHT) - _reward(MISSED) >= 0.3
    assert _reward(RIGHT) >= 0.8


def test_pair_is_best_against_worst_with_the_prompt_kept() -> None:
    pairs, _, stats = build([_row()], {"r1": [MISSED, RIGHT, BROKEN]}, CONFIG)
    assert len(pairs) == 1
    pair = pairs[0]
    assert [m["role"] for m in pair["messages"]] == ["system", "user", "assistant"]
    assert pair["messages"][-1]["content"] == RIGHT
    assert pair["rejected_response"] == BROKEN  # the format failure scores lowest (-1)
    assert pair["images"] == ["images/r1.jpg"] and pair["id"] == "r1"
    assert pair["meta"]["chosen_reward"] == pytest.approx(_reward(RIGHT))
    assert pair["meta"]["rejected_reward"] == pytest.approx(-1.0)
    assert stats["dpo_pairs"] == 1 and stats["prompts"] == 1 and stats["answers"] == 3


def test_safety_pair_when_the_rejected_answer_misses_severe_damage() -> None:
    pairs, _, stats = build([_row()], {"r1": [RIGHT, MISSED]}, CONFIG)
    assert pairs[0]["rejected_response"] == MISSED
    assert pairs[0]["meta"]["safety_pair"] is True
    assert stats["dpo_safety_pairs"] == 1


def test_a_format_failure_is_not_a_safety_pair() -> None:
    pairs, _, stats = build([_row()], {"r1": [RIGHT, BROKEN]}, CONFIG)
    assert pairs[0]["meta"]["safety_pair"] is False
    assert stats["dpo_safety_pairs"] == 0


def test_no_pair_below_the_gap_and_ties_keep_the_first_answer() -> None:
    near = _answer("腐食", "d", "主桁に腐食が見られる")  # same labels, reward within the gap
    pairs, rft, stats = build([_row()], {"r1": [RIGHT, near]}, CONFIG)
    assert pairs == []
    assert rft[0]["messages"][-1]["content"] == RIGHT
    same, _, same_stats = build([_row()], {"r1": [RIGHT, RIGHT]}, CONFIG)
    assert same == [] and same_stats["prompts_with_equal_rewards"] == 1


def test_rft_keeps_the_best_answer_only_above_the_threshold() -> None:
    _, rft, stats = build([_row()], {"r1": [MISSED, RIGHT]}, CONFIG)
    assert len(rft) == 1 and stats["rft_rows"] == 1
    assert rft[0]["messages"][-1] == {"role": "assistant", "content": RIGHT}
    assert "rejected_response" not in rft[0]
    _, none, _ = build([_row()], {"r1": [MISSED, BROKEN]}, CONFIG)
    assert none == []


def test_rows_without_candidates_are_skipped_and_assistant_turns_replaced() -> None:
    row = _row()
    row["messages"].append({"role": "assistant", "content": "old answer"})
    pairs, _, stats = build([row, _row("r2")], {"r1": [RIGHT, MISSED]}, CONFIG)
    assert stats["prompts"] == 1
    assert [m["role"] for m in pairs[0]["messages"]] == ["system", "user", "assistant"]
    assert pairs[0]["messages"][-1]["content"] == RIGHT


def test_the_decode_prefix_is_removed_before_scoring() -> None:
    scored = score_candidates(_row(), [NON_THINKING_PREFIX + RIGHT], CONFIG)
    assert scored[0].text == RIGHT and scored[0].format_ok
    assert scored[0].reward == pytest.approx(_reward(RIGHT))


def test_cli_writes_pairs_rft_rows_and_stats(tmp_path: Path) -> None:
    rows = tmp_path / "rows.jsonl"
    rows.write_text(json.dumps(_row(), ensure_ascii=False) + "\n", encoding="utf-8")
    outputs = tmp_path / "outputs.jsonl"
    record = {"id": "r1", "completions": [MISSED, RIGHT], "finish_reasons": ["stop", "stop"]}
    outputs.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    assert read_candidates(outputs) == {"r1": [MISSED, RIGHT]}
    out = tmp_path / "pref"
    main(["--rows", str(rows), "--outputs", str(outputs), "--out-dir", str(out)])
    dpo = [
        json.loads(line) for line in (out / "dpo.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    rft = [
        json.loads(line) for line in (out / "rft.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    stats = json.loads((out / "stats.json").read_text(encoding="utf-8"))
    assert len(dpo) == 1 and len(rft) == 1
    assert stats["dpo_pairs"] == 1 and stats["dpo_safety_pairs"] == 1 and stats["preset"] == "full"
