"""The expert study driver: candidates from rows and outputs, the deployed E14 record, blinding."""

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import yaml
from openpyxl import load_workbook
from PIL import Image

from alg.core.inspection_record.schema import ParsedOutput
from cgm_ml.expert.assignment import CORRUPTED, ORIGINAL, read_key
from cgm_ml.expert.study import (
    INSPECTOR,
    Config,
    Pool,
    build,
    build_candidates,
    corrupted,
    load_config,
    load_items,
    main,
    pilot,
    rendered,
    system_outputs,
)

CASES = (  # gold type, degree, member line, finding
    ("腐食", "b", "部材: 主桁（鋼）", "主桁に腐食が見られる"),
    ("腐食", "d", "部材: 主桁（鋼）", "主桁に板厚減少を伴う腐食が見られる"),
    ("ひびわれ", "c", "部材: 床版（コンクリート）", "床版にひびわれが見られる"),
    ("損傷なし", "a", "部材: 横桁（鋼）", "損傷なし"),
)
N_TEST, N_VAL = 48, 14
SELECTED = {"t01", "t13"}  # E14's greedy answer under-calls; one of its 8 samples is severe
SYSTEM_NAMES = ("E1", "E7", "E14", INSPECTOR, ORIGINAL, CORRUPTED)
SYSTEMS = {
    "E1": {"greedy": "eval/e1/outputs.jsonl"},
    "E7": {"greedy": "eval/e7/outputs.jsonl"},
    "E14": {
        "greedy": "eval/e14/outputs.jsonl",
        "samples": "eval/e14_n8/outputs.jsonl",
        "k": "eval/calib/operating_point.json",
    },
}


def answer(damage_type: str, degree: str, finding: str) -> str:
    record = {"finding": finding, "damage_type": damage_type, "degree": degree, "secondary": []}
    return json.dumps(record, ensure_ascii=False)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")


def write_dataset(root: Path) -> None:
    """Rows (test-ID and val) with photographs, and the systems' outputs on them.

    t{i}: E1's answer does not parse when i % 5 == 2; E14's greedy answer is E7's when i % 3 == 0
    (identical records); on SELECTED, E14's greedy answer under-calls and a sample is severe.
    """
    export = root / "export"
    (export / "images").mkdir(parents=True)
    rows, e1, e7, e14, e14_n8 = [], [], [], [], []
    specials = {"t90": None, "t91": answer("腐食", "b", "")}  # no record; an empty finding
    ids = [f"t{i:02d}" for i in range(N_TEST)] + [
        f"v{i:02d}" for i in range(N_TEST, N_TEST + N_VAL)
    ]
    for i, item in enumerate([*ids, *specials]):
        damage_type, degree, member, finding = CASES[i % len(CASES)]
        Image.new("RGB", (64, 48), (40 + i, 90, 120)).save(export / "images" / f"{item}.jpg")
        gold = {
            "damage_type": damage_type,
            "degree": degree,
            "secondary": [],
            "member_class": None,
            "material": None,
            "progression": None,
            "input_text": member,
        }
        target = specials.get(item, answer(damage_type, degree, f"{finding}（甲{i}）。"))
        rows.append(
            {
                "id": item,
                "messages": [{"role": "user", "content": f"<image>\n{member}"}],
                "images": [f"images/{item}.jpg"],
                "gold": json.dumps(gold, ensure_ascii=False),
                "setting": "PM",
                "target": target,
                "meta": {
                    "split": "val" if item.startswith("v") else "test_id",
                    "cluster": f"c{i // 6}",
                },
            }
        )
        sft = answer(damage_type, degree, f"{finding}（乙{i}）。")
        zero = (
            "写真からは判断できません。"
            if i % 5 == 2
            else answer(damage_type, degree, f"{finding}（丙{i}）。")
        )
        if i % 3 == 0:
            rl = sft
        elif item in SELECTED:
            rl = answer("腐食", "b", f"{finding}（丁{i}）。")
        else:
            rl = answer(damage_type, degree, f"{finding}（丁{i}）。")
        samples = [rl] * 8
        if item in SELECTED:
            samples[3] = answer("腐食", "e", f"{finding}（戊{i}）。")
        for out, completions in ((e1, [zero]), (e7, [sft]), (e14, [rl]), (e14_n8, samples)):
            out.append({"id": item, "completions": completions})
    _write_jsonl(export / "rows.jsonl", rows)
    for name, records in (("e1", e1), ("e7", e7), ("e14", e14), ("e14_n8", e14_n8)):
        _write_jsonl(root / "eval" / name / "outputs.jsonl", records)
    (root / "eval" / "calib").mkdir(parents=True)
    (root / "eval" / "calib" / "operating_point.json").write_text('{"alpha": 0.15, "k": 1}')


def write_config(root: Path, **overrides: Any) -> Path:  # noqa: ANN401
    config = {
        "title": "テストの専門家評価",
        "root": ".",
        "seed": 0,
        "pairs": [["E7", "E14"], ["E1", "E7"], ["E7", "inspector"]],
        "n_tasks": 24,
        "overlap": 0.25,
        "duplicate": 0.1,
        "attention": 0.1,
        "per_file": 10,
        "skip_identical": True,
        "attention_corruptions": ["type_other_family"],
        "study": {
            "items": "export/rows.jsonl",
            "subset": {"split": "test_id"},
            "systems": SYSTEMS,
        },
        "pilot": {
            "n_rows": 10,
            "items": "export/rows.jsonl",
            "subset": {"split": "val"},
            "systems": SYSTEMS,
        },
        **overrides,
    }
    path = root / "study.yaml"
    path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return path


@pytest.fixture
def config(tmp_path: Path) -> Config:
    write_dataset(tmp_path)
    return load_config(write_config(tmp_path))


def _pool(config: Config) -> Pool:
    rows = load_items(config.study)
    return build_candidates(rows, system_outputs(config.study, rows))


def test_candidates_hold_parsed_records_context_and_stratum(config: Config) -> None:
    pool = _pool(config)
    assert len(pool.candidates) == N_TEST  # t90 (no record) and t91 (empty finding) left out
    assert pool.left_out == {
        "no_reference": 1,
        "empty_finding": 1,
        "unparsed_E1": sum(i % 5 == 2 for i in range(N_TEST)),
    }
    by_id = {c.item_id: c for c in pool.candidates}
    first = by_id["t00"]
    assert first.context == "部材: 主桁（鋼）" and first.stratum == "腐食|b"
    assert first.image.is_absolute() and first.image.exists()
    assert first.records[INSPECTOR] == "損傷: 腐食（程度 b）\n所見: 主桁に腐食が見られる（甲0）。"
    assert first.records["E7"] == first.records["E14"]  # i % 3 == 0: the same answer
    assert by_id["t03"].stratum == "損傷なし|a"
    assert by_id["t08"].records["E1"].endswith("（丙8）。")
    assert {c.item_id.startswith("t") for c in pool.candidates} == {True}  # the subset only


def test_unparseable_answers_leave_their_system_and_pairs_out(config: Config) -> None:
    pool = _pool(config)
    for c in pool.candidates:
        assert ("E1" in c.records) is (int(c.item_id[1:]) % 5 != 2)
    summary_dir = config.root / "study"
    summary = build(config, ["R1", "R2"], summary_dir)
    unparsed = {c.item_id for c in pool.candidates if "E1" not in c.records}
    for k in read_key(summary_dir / "key.jsonl"):
        assert not ({k.system_a, k.system_b} & {"E1"} and k.item_id in unparsed)
    assert summary["items"]["left_out"]["unparsed_E1"] == len(unparsed)


def test_e14_is_the_deployed_selection_not_the_greedy_answer(config: Config) -> None:
    rows = load_items(config.study)
    outputs = system_outputs(config.study, rows)
    pool = build_candidates(rows, outputs)
    by_id = {c.item_id: c for c in pool.candidates}
    for item in SELECTED:
        i = int(item[1:])
        severe = ParsedOutput(f"主桁に板厚減少を伴う腐食が見られる（戊{i}）。", "腐食", "e", ())
        greedy = ParsedOutput(f"主桁に板厚減少を伴う腐食が見られる（丁{i}）。", "腐食", "b", ())
        assert by_id[item].records["E14"] == rendered(severe) != rendered(greedy)
    assert by_id["t02"].records["E14"].endswith("（丁2）。")  # nothing severe sampled: greedy kept


def test_pairs_strata_identical_records_and_attention_checks(config: Config) -> None:
    out = config.root / "study"
    summary = build(config, ["R1", "R2"], out)
    key = read_key(out / "key.jsonl")
    records = {c.item_id: c.records for c in _pool(config).candidates}
    pairs = {frozenset(p) for p in config.pairs}
    mains = [k for k in key if k.kind == "main"]
    assert Counter(frozenset((k.system_a, k.system_b)) for k in mains) == dict.fromkeys(pairs, 8)
    for k in key:
        if k.kind == "attention":
            assert {k.system_a, k.system_b} == {ORIGINAL, CORRUPTED}
            assert k.expected == ("A" if k.system_a == ORIGINAL else "B")
            continue
        assert frozenset((k.system_a, k.system_b)) in pairs
        assert records[k.item_id][k.system_a] != records[k.item_id][k.system_b]  # skip_identical
    stratum_counts = summary["strata"]
    assert set(stratum_counts) == {"腐食|b", "腐食|d", "ひびわれ|c", "損傷なし|a"}
    assert max(stratum_counts.values()) - min(stratum_counts.values()) <= 2  # noqa: PLR2004
    used = {k.item_id for k in key if k.kind != "attention"}
    checks = [k for k in key if k.kind == "attention"]
    assert checks and not {k.item_id for k in checks} & used  # items not used as tasks
    assert summary["kinds"] == dict(sorted(Counter(k.kind for k in key).items()))
    assert sum(summary["workbooks"].values()) == summary["rows"] == len(key)
    assert summary["by_pair"]["E7 vs E14"]["main"] == 8  # noqa: PLR2004
    population = summary["pair_population"]["E7 vs E14"]
    assert population == {"both": N_TEST, "identical": sum(i % 3 == 0 for i in range(N_TEST))}
    digest = hashlib.sha256((config.root / "study.yaml").read_bytes()).hexdigest()
    assert summary["config_sha256"] == digest
    assert summary["inputs"]["E14 samples"]["path"] == "eval/e14_n8/outputs.jsonl"
    assert summary["k"] == {"E14": 1}
    assert json.loads((out / "manifest.json").read_text(encoding="utf-8")) == summary
    without = load_config(write_config(config.root, skip_identical=False))
    loose = build(without, ["R1", "R2"], config.root / "loose")
    loose_key = read_key(config.root / "loose" / "key.jsonl")
    assert any(
        records[k.item_id][k.system_a] == records[k.item_id][k.system_b]
        for k in loose_key
        if k.kind == "main"
    )
    assert loose["design"]["skip_identical"] is False


def _cells(path: Path) -> list[str]:
    wb = load_workbook(path)
    return [str(c.value) for ws in wb.worksheets for row in ws.iter_rows() for c in row if c.value]


def test_key_maps_rows_back_to_systems_and_workbooks_name_none(config: Config) -> None:
    out = config.root / "study"
    build(config, ["R1", "R2"], out)
    key = read_key(out / "key.jsonl")
    pool = _pool(config)
    records = {c.item_id: c.records for c in pool.candidates}
    context = {c.item_id: c.context for c in pool.candidates}
    files = sorted((out / "workbooks").glob("*.xlsx"))
    assert [p.stem for p in files] == sorted({k.workbook for k in key})
    for path in files:
        ws = load_workbook(path)["評価"]
        rows = [k for k in key if k.workbook == path.stem]
        assert len(ws._images) == len(rows)  # noqa: SLF001 - openpyxl keeps images privately
        for k in rows:
            shown = records[k.item_id]
            if k.kind == "attention":
                changed = corrupted(pool.inspector[k.item_id], config.corruptions, config.seed)
                shown = {ORIGINAL: shown[INSPECTOR], CORRUPTED: rendered(changed)}
            line = k.row + 1
            assert ws.cell(line, 1).value == str(k.row)
            assert ws.cell(line, 3).value == context[k.item_id]
            assert ws.cell(line, 4).value == shown[k.system_a]
            assert ws.cell(line, 5).value == shown[k.system_b]
        for text in _cells(path):
            assert not any(name in text for name in SYSTEM_NAMES), text


def test_pilot_makes_one_ten_row_workbook_from_val(config: Config) -> None:
    out = config.root / "pilot"
    summary = pilot(config, "P1", out)
    files = list((out / "workbooks").glob("*.xlsx"))
    assert [p.name for p in files] == ["P1_pilot.xlsx"]
    key = read_key(out / "key.jsonl")
    assert len(key) == 10 and {k.kind for k in key} == {"main"}  # noqa: PLR2004
    assert [k.row for k in key] == list(range(1, 11))
    assert all(k.item_id.startswith("v") for k in key)  # val only, never test
    ws = load_workbook(files[0])["評価"]
    assert ws.cell(11, 1).value == "10" and ws.cell(12, 1).value is None
    assert summary["mode"] == "pilot" and summary["workbooks"] == {"P1_pilot": 10}
    assert summary["inputs"]["items"]["path"] == "export/rows.jsonl"
    for text in _cells(files[0]):
        assert not any(name in text for name in SYSTEM_NAMES), text


def test_cli_guards_the_key_and_the_config(config: Config, tmp_path: Path) -> None:
    path = tmp_path / "study.yaml"
    out = tmp_path / "cli"
    main(["build", "--config", str(path), "--raters", "R1", "R2", "--out-dir", str(out)])
    first = (out / "key.jsonl").read_text(encoding="utf-8")
    with pytest.raises(SystemExit, match="exists"):
        main(["build", "--config", str(path), "--raters", "R1", "R2", "--out-dir", str(out)])
    main(
        ["build", "--config", str(path), "--raters", "R1", "R2", "--out-dir", str(out), "--force"]
    )
    assert (out / "key.jsonl").read_text(encoding="utf-8") == first  # seeded: the same study
    main(["pilot", "--config", str(path), "--rater", "P1", "--out-dir", str(tmp_path / "trial")])
    assert (tmp_path / "trial" / "workbooks" / "P1_pilot.xlsx").exists()
    with pytest.raises(ValueError, match="named twice"):
        build(config, ["R1", "R1"], tmp_path / "twice")
    with pytest.raises(ValueError, match="letters"):
        build(config, ["R1", "../R2"], tmp_path / "bad")
    with pytest.raises(ValueError, match="without outputs"):
        load_config(write_config(tmp_path, pairs=[["E7", "E99"]]))
    with pytest.raises(ValueError, match="each pair once"):
        load_config(write_config(tmp_path, pairs=[["E7", "E14"], ["E14", "E7"]]))
