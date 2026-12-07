"""Tests for cost-aware selection from N samples (E8; CPU only)."""

import json
from pathlib import Path

from alg.core.inspection_record.schema import Setting
from alg.core.inspection_record.scoring import GoldRecord, gold_to_json
from alg.core.inspection_record.taxonomy import NO_DAMAGE
from cgm_ml.eval.sample_select import calls_severe, choose_k, main, miss_profile, select


def _answer(damage_type: str, degree: str, finding: str = "主桁に腐食が見られる。") -> str:
    record = {"finding": finding, "damage_type": damage_type, "degree": degree, "secondary": []}
    return json.dumps(record, ensure_ascii=False)


SEVERE = _answer("腐食", "d")
SEVERE_2 = _answer("腐食", "d", "主桁に板厚減少を伴う腐食が見られる。")
SEVERE_E = _answer("腐食", "e", "主桁に著しい腐食が見られる。")
MILD = _answer("腐食", "c")
NONE = _answer(NO_DAMAGE, "a", "損傷なし。")
PM = Setting.PM


def _item(item_id: str, gold: GoldRecord) -> dict:
    return {
        "id": item_id,
        "gold": gold_to_json(gold),
        "setting": PM.value,
        "meta": {"cluster": f"c-{item_id}"},
    }


def test_calls_severe_uses_the_predicted_type_and_degree() -> None:
    assert calls_severe(SEVERE, PM) and calls_severe(SEVERE_E, PM)
    assert not calls_severe(MILD, PM) and not calls_severe(NONE, PM)
    assert not calls_severe("腐食 d", PM)


def test_select_overrides_greedy_only_with_enough_severe_samples() -> None:
    samples = [MILD, SEVERE_E, SEVERE, SEVERE, NONE]
    # 3 of the samples are severe, and (腐食, d) is the most frequent of them
    assert select(MILD, samples, PM, k=3) == SEVERE
    assert select(MILD, samples, PM, k=4) == MILD
    assert select(MILD, [SEVERE_E, SEVERE], PM, k=1) == SEVERE_E  # a tie keeps the first
    assert select(MILD, [], PM, k=1) == MILD


def test_select_counts_type_and_degree_not_the_wording() -> None:
    # two differently worded (腐食, d) answers outvote one (腐食, e); the first of them is returned
    assert select(NONE, [SEVERE_E, SEVERE_2, SEVERE], PM, k=1) == SEVERE_2


def test_select_keep_type_raises_the_grade_within_the_named_type() -> None:
    crack = _answer("ひびわれ", "b", "主桁にひびわれが見られる。")
    spall = _answer("剥離・鉄筋露出", "d", "主桁に鉄筋露出が見られる。")
    crack_severe = _answer("ひびわれ", "d", "主桁に幅の大きいひびわれが見られる。")
    samples = [spall, spall, spall, crack_severe]
    # the plain rule takes the most frequent severe answer, of another type
    assert select(crack, samples, PM, k=2) == spall
    # keeping the type: only the one severe crack counts, too few for k = 2, enough for k = 1
    assert select(crack, samples, PM, k=2, keep_type=True) == crack
    assert select(crack, samples, PM, k=1, keep_type=True) == crack_severe
    # a greedy answer of no damage names no type, so it is replaced as before
    assert select(NONE, samples, PM, k=2, keep_type=True) == spall
    assert select("not json", samples, PM, k=2, keep_type=True) == spall


def test_select_keeps_a_severe_greedy_answer() -> None:
    assert select(SEVERE_E, [SEVERE, SEVERE, SEVERE], PM, k=1) == SEVERE_E


def test_choose_k_takes_the_largest_k_within_the_target() -> None:
    curve = [{"k": 3, "severe_undercall_rate": 0.30}, {"k": 2, "severe_undercall_rate": 0.14},
             {"k": 1, "severe_undercall_rate": 0.10}]  # fmt: skip
    assert choose_k(curve, 0.15) == 2
    assert choose_k(curve, 0.30) == 3
    assert choose_k(curve, 0.05) == 1  # out of reach: the most sensitive threshold


def test_miss_profile_counts_samples_that_avoid_the_greedy_miss() -> None:
    severe_gold = GoldRecord("腐食", "d", input_text="部材: 主桁")
    items = [_item("hit", severe_gold), _item("ambiguous", severe_gold),
             _item("confident", severe_gold), _item("none", GoldRecord(NO_DAMAGE, "a"))]  # fmt: skip
    greedy = {"hit": SEVERE, "ambiguous": NONE, "confident": MILD, "none": NONE}
    samples = {"hit": [SEVERE] * 4, "ambiguous": [NONE, SEVERE, NONE, SEVERE_E],
               "confident": [MILD] * 4, "none": [NONE] * 4}  # fmt: skip
    profile = miss_profile(items, greedy, samples)
    assert profile["greedy_misses"] == 2 and profile["samples_per_photo"] == 4
    assert profile["by_samples_avoiding_the_miss"] == {"0": 1, "1": 0, "2": 1, "3": 0, "4": 0}
    assert profile["confident_share"] == 0.5


def test_cli_writes_one_output_per_threshold_and_the_curve(tmp_path: Path) -> None:
    severe_gold = GoldRecord("腐食", "d", input_text="部材: 主桁")
    items = [_item("a", severe_gold), _item("b", GoldRecord(NO_DAMAGE, "a"))]
    rows = tmp_path / "rows.jsonl"
    rows.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), "utf-8")

    def outputs(path: Path, answers: dict[str, list[str]]) -> Path:
        lines = [
            json.dumps({"id": k, "completions": v}, ensure_ascii=False) for k, v in answers.items()
        ]
        path.write_text("\n".join(lines) + "\n", "utf-8")
        return path

    greedy = outputs(tmp_path / "greedy.jsonl", {"a": [NONE], "b": [NONE]})
    samples = outputs(tmp_path / "n2.jsonl", {"a": [SEVERE, NONE], "b": [SEVERE, NONE]})
    out = tmp_path / "sel"
    main(["--items", str(rows), "--greedy", str(greedy), "--samples", str(samples),
          "--out-dir", str(out), "--alpha", "0.5"])  # fmt: skip
    curve = json.loads((out / "curve.json").read_text("utf-8"))
    assert [point["k"] for point in curve] == [3, 2, 1]
    k3, k1 = curve[0], curve[-1]
    assert k3["changed"] == 0 and k3["severe_undercall_rate"] == 1.0
    assert k1["changed"] == 2 and k1["severe_undercall_rate"] == 0.0
    assert k1["false_alarm_rate"] == 1.0  # the price: the undamaged photo is now called severe
    assert (out / "k1" / "outputs.jsonl").exists()
    assert json.loads((out / "misses.json").read_text("utf-8"))["greedy_misses"] == 1
    point = json.loads((out / "operating_point.json").read_text("utf-8"))
    assert point["alpha"] == 0.5 and point["k"] == 1  # only k = 1 fixes the miss
