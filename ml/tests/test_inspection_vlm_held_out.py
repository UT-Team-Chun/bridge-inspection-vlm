"""A region the models never trained on: every photo to test_region, units as the main split's."""

import gzip
import json
from pathlib import Path
from typing import Any

import pytest

from cgm_ml.datasets.inspection_vlm import run, step_split_held_out


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def _gold(record_id: str, bridge_id: str) -> dict[str, Any]:
    return {"record_id": record_id, "bridge_id": bridge_id, "office": "30", "inspection_year": 2024,
            "material": "鋼", "diagnosis": "II", "damage_type": "腐食", "degree": "c",
            "is_hard_negative": False, "has_finding": True}  # fmt: skip


def test_every_photo_goes_to_test_region_with_site_units(tmp_path: Path) -> None:
    _write(tmp_path / "raw/30/karte_bridge.jsonl.gz", [
        {"橋梁管理番号": "B1", "北緯": "35.0", "東経": "137.0", "名称": "神明橋(上り)"},
        {"橋梁管理番号": "B2", "北緯": "35.5", "東経": "137.5", "名称": "神明橋(下り)"},
        {"橋梁管理番号": "B3", "北緯": "35.0005", "東経": "137.0005", "名称": "説法橋"},
        {"橋梁管理番号": "B4", "北緯": "34.0", "東経": "136.0", "名称": "遠い橋"},
        {"橋梁管理番号": "B5", "北緯": "33.0", "東経": "135.0", "名称": "別の橋"},
        # B6 has no copied photo but sits 220 m from B7 and 220 m from B8: it still chains them
        {"橋梁管理番号": "B6", "北緯": "32.0", "東経": "134.0", "名称": "中の橋"},
        {"橋梁管理番号": "B7", "北緯": "32.002", "東経": "134.0", "名称": "北の橋"},
        {"橋梁管理番号": "B8", "北緯": "31.998", "東経": "134.0", "名称": "南の橋"},
    ])  # fmt: skip
    golds = [
        _gold(f"r{i}", b) for i, b in enumerate(["B1", "B2", "B3", "B4", "B5", "B5", "B7", "B8"])
    ]
    _write(tmp_path / "golds.jsonl.gz", golds)
    _write(tmp_path / "duplicate_clusters.jsonl.gz", [{"records": ["r3", "r4"]}])  # B4 ~ B5
    stats = step_split_held_out(tmp_path, "salt")
    with gzip.open(tmp_path / "splits.jsonl.gz", "rt", encoding="utf-8") as f:
        rows = {r["record_id"]: r for r in map(json.loads, f)}
    assert {r["split"] for r in rows.values()} == {"test_region"}
    assert not any(r["eval_core"] for r in rows.values())
    unit = {rid: r["unit"] for rid, r in rows.items()}
    assert unit["r0"] == unit["r1"] == unit["r2"]  # one name stem (B1, B2), 300 m (B3)
    assert unit["r3"] == unit["r4"] == unit["r5"]  # joined by a duplicate photo
    assert unit["r0"] != unit["r3"]
    assert unit["r6"] == unit["r7"]  # chained through B6, a bridge without copied photographs
    assert stats["units"] == 3  # noqa: PLR2004


def test_a_region_root_takes_only_the_held_out_split(tmp_path: Path) -> None:
    _write(
        tmp_path / "raw/30/karte_bridge.jsonl.gz",
        [{"橋梁管理番号": "B1", "北緯": None, "東経": None, "名称": "x橋"}],
    )
    _write(tmp_path / "golds.jsonl.gz", [_gold("r0", "B1")])
    _write(tmp_path / "duplicate_clusters.jsonl.gz", [])
    (tmp_path / "SALT").write_text("salt")
    with pytest.raises(SystemExit):  # no REGION file: the held-out split is refused
        run("split", tmp_path, 1, held_out=True)
    (tmp_path / "REGION").write_text("chubu\n")
    with pytest.raises(SystemExit):  # a region's root: the main split is refused
        run("split", tmp_path, 1)
    run("split", tmp_path, 1, held_out=True)
