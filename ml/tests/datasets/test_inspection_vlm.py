"""End-to-end build of a tiny synthetic dataset: QC, dedup, splits, cache, export and card.

Bridge names, ids and folders are fictional; they keep the shapes of the real ones.
"""

import gzip
import json
import random
import shutil
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw

from alg.core.inspection_record.splits import salted_digest
from cgm_ml.datasets import inspection_vlm as build
from cgm_ml.datasets.image_cache import SUMS_FILE, file_sha256

SALT = "fixed-test-salt"
YEARS = {"01": 2024, "02": 2025, "03": 2024, "11": 2024}
G5_FINDING = "主桁に腐食があり板厚減少が見られる。"
CASES: tuple[dict[str, Any], ...] = (
    {
        "damage_type": "腐食",
        "degree": "d",
        "material": "鋼",
        "member_code": "Mg",
        "finding": "主桁に腐食が見られる。",
        "code_lines": [["05", "e"]],
        "previous_degree": "c",
        "progression": "progressed",
    },
    {
        "damage_type": "損傷なし",
        "degree": "a",
        "material": "鋼",
        "member_code": "Mg",
        "finding": "損傷なし。",
        "code_lines": [],
        "previous_degree": "a",
        "progression": None,
    },
    {
        "damage_type": "ひびわれ",
        "degree": "c",
        "material": "コンクリート",
        "member_code": "Ds",
        "finding": "床版にひびわれが見られる。",
        "code_lines": [],
        "previous_degree": "",
        "progression": None,
    },
    {
        "damage_type": "損傷なし",
        "degree": "a",
        "material": "鋼",
        "member_code": "Mg",
        "finding": "損傷なし。",
        "code_lines": [],
        "previous_degree": "b",
        "progression": None,
        "is_hard_negative": True,
    },
    {
        "damage_type": "腐食",
        "degree": "b",
        "material": "鋼",
        "member_code": "Mg",
        "finding": None,
        "code_lines": [],
        "previous_degree": "b",
        "progression": None,
    },
    {
        "damage_type": "漏水・遊離石灰",
        "degree": "d",
        "material": "コンクリート",
        "member_code": "Ds",
        "finding": "床版に遊離石灰が見られる。",
        "code_lines": [],
        "previous_degree": "d",
        "progression": "no_change",
    },
    {
        "damage_type": "腐食",
        "degree": "c",
        "material": "鋼",
        "member_code": "Mg",
        "finding": G5_FINDING,
        "code_lines": [],
        "previous_degree": "c",
        "progression": "no_change",
    },
)
MEMBERS = {"Mg": ("主桁", "主桁・主構"), "Ds": ("床版", "床版")}
MEMO = (
    "【R1年度記載内容】\r\n主桁に腐食が見られる。\r\n"
    "【今回点検(R6)記載内容】\r\n主桁に腐食が見られる。"
)


def _bridges() -> list[dict[str, Any]]:
    special = {0: "架空双子橋(上り)", 1: "架空双子橋(下り)", 10: "架空未来橋", 11: "架空深金橋"}
    bridges: list[dict[str, Any]] = [
        {
            "office": "01",
            "index": index,
            "name": special.get(index, f"架空第{index}橋"),
            "year": 2027 if index == 10 else 2024,
        }
        for index in range(12)
    ]
    bridges += [
        {"office": "02", "index": i, "name": f"架空二{i}橋", "year": 2025} for i in range(2)
    ]
    bridges += [
        {"office": "03", "index": i, "name": f"架空三{i}橋", "year": 2024} for i in range(4)
    ]
    bridges += [
        {"office": "11", "index": i, "name": f"架空甲{i}橋", "year": 2024} for i in range(2)
    ]
    for bridge in bridges:
        office = int(bridge["office"])
        bridge["id"] = f"99999{bridge['office']}S{bridge['index']:08d}"
        bridge["folder"] = f"{bridge['id']}{bridge['name']}"
        bridge["location"] = (35 + bridge["index"] * 0.05, 139.0 + office * 0.1)
    return bridges


def _photo(path: Path, seed: str) -> None:
    rng = random.Random(seed)  # noqa: S311 (synthetic test images)
    image = Image.new("RGB", (400, 300), tuple(rng.randrange(256) for _ in range(3)))
    draw = ImageDraw.Draw(image)
    for _ in range(12):
        x, y = rng.randrange(400), rng.randrange(300)
        box = (x, y, x + rng.randrange(20, 160), y + rng.randrange(20, 160))
        draw.rectangle(box, fill=tuple(rng.randrange(256) for _ in range(3)))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, quality=90)


def _write_gz(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _record(
    bridge: dict[str, Any], serial: int, case: dict[str, Any], photos: Path
) -> dict[str, Any]:
    filename = f"{serial:04d}.jpg"
    photo = f"{bridge['office']}/{bridge['folder']}/06_SONSHOUPHOTO/{filename}"
    _photo(photos / photo, f"{bridge['id']}/{serial}")
    member, member_class = MEMBERS[case["member_code"]]
    return {
        "bridge_id": bridge["id"],
        "serial": serial,
        "photo_number": serial,
        "kubun": "0",
        "main_task": True,
        "filename": filename,
        "photo": photo,
        "photo_status": "resolved",
        "shot_date": f"{bridge['year']}0610",
        "inspection_year": bridge["year"],
        "member_code": case["member_code"],
        "member_name": member,
        "member_class": member_class,
        "material": case["material"],
        "damage_type": case["damage_type"],
        "degree": case["degree"],
        "previous_degree": case["previous_degree"],
        "progression": case["progression"],
        "code_lines": case["code_lines"],
        "finding": case["finding"],
        "is_hard_negative": case.get("is_hard_negative", False),
    }


def _special_rows(bridge: dict[str, Any], photos: Path) -> list[dict[str, Any]]:
    g1 = _record(bridge, 90, CASES[0], photos) | {"damage_type": "うき", "degree": "c"}
    far = _record(bridge, 91, CASES[0], photos) | {"shot_date": "20190101"}
    other = _record(bridge, 92, CASES[0], photos) | {"kubun": "1", "main_task": False}
    return [g1, far, other]


def _fixture(tmp_path: Path) -> Path:
    root, photos = tmp_path / "v1", tmp_path / "photos"
    bridges = _bridges()
    for office in YEARS:
        own = [b for b in bridges if b["office"] == office]
        records = []
        for bridge in own:
            records += [_record(bridge, s, case, photos) for s, case in enumerate(CASES)]
            if bridge["index"] == 2 and office == "01":
                records += _special_rows(bridge, photos)
        _write_gz(root / "records" / f"{office}.jsonl.gz", records)
        memos = [
            {"橋梁管理番号": r["bridge_id"], "連番": r["serial"], "メモ": MEMO} for r in records
        ]
        _write_gz(root / "raw" / office / "dat016.jsonl.gz", memos)
        dates = [
            {
                "橋梁管理番号": b["id"],
                "点検年月日": f"{b['year']}0610",
                "定期点検年月日_開始": f"{b['year']}0601",
                "定期点検年月日_完了": f"{b['year']}0630",
                "前回定期点検年月日": "20190610",
            }
            for b in own
        ]
        _write_gz(root / "raw" / office / "dat011_dates.jsonl.gz", dates)
        _write_gz(
            root / "raw" / office / "dat021.jsonl.gz",
            [{"橋梁管理番号": b["id"], "診断の区分": "Ⅱ"} for b in own],
        )
        karte = [
            {
                "橋梁管理番号": b["id"],
                "名称": b["name"],
                "北緯": str(b["location"][0]),
                "東経": str(b["location"][1]),
            }
            for b in own
        ]
        _write_gz(root / "raw" / office / "karte_bridge.jsonl.gz", karte)
    shutil.copyfile(
        photos / f"01/{bridges[3]['folder']}/06_SONSHOUPHOTO/0000.jpg",
        photos / f"01/{bridges[4]['folder']}/06_SONSHOUPHOTO/0000.jpg",
    )
    deep = tmp_path / "deep"
    deep.mkdir()
    pdf = "data/x/01架空国道/01_PDF/02_調書/20250000 架空深金橋 点検調書.pdf"
    (deep / "20250000 架空深金橋.json").write_text(
        json.dumps({"_meta": {"pdf_path": pdf}}), encoding="utf-8"
    )
    (root / "SALT").write_text(SALT, encoding="utf-8")
    return root


@pytest.fixture
def built(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = _fixture(tmp_path)
    monkeypatch.setattr(build, "REPO", tmp_path)
    monkeypatch.setattr(build, "PHOTO_ROOT", tmp_path / "photos")
    monkeypatch.setattr(build, "CARD_DIR", tmp_path / "card")
    monkeypatch.setattr(build, "DEEP_GOLD_DIR", tmp_path / "deep")
    for step in build.STEPS:
        build.run(step, root, workers=1)
    return root


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _stats(root: Path) -> dict[str, Any]:
    stats: dict[str, Any] = json.loads((root / "stats_build.json").read_text(encoding="utf-8"))
    return stats


def test_quality_filter_dedup_and_split_rules(built: Path) -> None:
    stats = _stats(built)
    golds = stats["golds"]
    assert golds["excluded_bridges"] == 1
    assert {"G1_degree", "shot_date_far_outside_window", "excluded_bridge"} <= set(
        golds["drop_reasons_first"]
    )
    assert golds["paper1_deep_gold"]["bridges_matched"] == 1
    assert golds["damage_without_finding"] > 0
    assert stats["dedup"]["clusters_spanning_bridges"] == 1
    assert stats["split"]["duplicate_clusters_crossing_splits"] == 0
    split_of = {r["record_id"]: r["split"] for r in build.read_jsonl_gz(built / "splits.jsonl.gz")}
    by_bridge: dict[str, set[str]] = {}
    first_photo: dict[str, str] = {}
    for gold in build.read_jsonl_gz(built / "golds.jsonl.gz"):
        by_bridge.setdefault(gold["bridge_id"], set()).add(split_of[gold["record_id"]])
        if gold["photo"].endswith("/0000.jpg"):
            first_photo[gold["bridge_id"]] = gold["record_id"]
    held_out = {"val", "calib", "test_id"}
    assert all(len(splits) == 1 or splits <= held_out for splits in by_bridge.values())
    ids = {(b["office"], b["index"]): b["id"] for b in _bridges()}
    assert by_bridge[ids["01", 11]] == {"test_id"}
    twins = (by_bridge[ids["01", 0]], by_bridge[ids["01", 1]])
    assert twins[0] == twins[1] == {"train"} or (twins[0] | twins[1]) <= held_out
    duplicates = (first_photo[ids["01", 3]], first_photo[ids["01", 4]])
    assert split_of[duplicates[0]] == split_of[duplicates[1]]
    assert by_bridge[ids["02", 0]] == by_bridge[ids["02", 1]] == {"test_temporal"}
    assert by_bridge[ids["11", 1]] == {"test_ood_office"}
    assert ids["01", 10] not in by_bridge
    shares = stats["split"]["office_shares"]
    assert set(shares) == {"01", "03"}
    for row in shares.values():
        total = sum(row[split] for split in ("train", "val", "calib", "test_id"))
        assert total == pytest.approx(1, abs=1e-3)
    assert shares["01"]["deep_gold_unit_photos"] > 0
    composition = stats["split"]["held_out_composition"]
    assert list(composition) == ["val", "calib", "test_id_held_out", "test_id"]
    held_out_photos = sum(composition[name]["photos"] for name in ("val", "calib"))
    held_out_photos += composition["test_id_held_out"]["photos"]
    assert held_out_photos > 0
    audit = stats["split"]["near_duplicate_audit"]
    assert "train" not in audit
    assert (
        audit["test_temporal"]["photos"] == stats["split"]["by_split"]["test_temporal"]["photos"]
    )


def test_exported_rows_are_self_contained_with_full_meta(built: Path) -> None:
    export = built / "export"
    stats = _stats(built)
    unit_of = {r["record_id"]: r["unit"] for r in build.read_jsonl_gz(built / "splits.jsonl.gz")}
    clusters_of_unit: dict[str, set[str]] = defaultdict(set)
    twins = {salted_digest(SALT, "bridge", b["id"])[:16]: b["index"] for b in _bridges()[:2]}
    twin_clusters: dict[int, set[str]] = defaultdict(set)
    progression_of = {
        g["record_id"]: g["progression"] for g in build.read_jsonl_gz(built / "golds.jsonl.gz")
    }
    pm_progressions: Counter[tuple[str | None, str | None]] = Counter()
    for rows_file in sorted(export.glob("*/*.jsonl")):
        for row in _rows(rows_file):
            image, meta = row["images"][0], row["meta"]
            assert not Path(image).is_absolute()
            assert (rows_file.parent / image).is_file()
            assert len(row["id"]) == build.ID_LENGTH
            assert list(meta) == list(build.META_FIELDS)
            assert "progression" in meta
            assert meta["progression"] == progression_of[row["id"]]
            if rows_file.name == "rows.jsonl":
                pm_progressions[meta["progression_source"], meta["progression"]] += 1
            assert (row["target"] is None) is (not meta["has_finding"])
            assert (meta["train_nn_dhash_bits"] is None) is (meta["split"] == "train")
            clusters_of_unit[unit_of[row["id"]]].add(meta["cluster"])
            if meta["bridge"] in twins:
                twin_clusters[twins[meta["bridge"]]].add(meta["cluster"])
            if meta["eval_core"] and meta["split"] == "test_temporal":
                assert meta["inspection_year"] == 2025
            if rows_file.name == "sft.jsonl":
                assert row["target"] == row["messages"][-1]["content"]
                assert row["target"] is not None
                assert "板厚減少" not in row["target"]
    assert all(len(clusters) == 1 for clusters in clusters_of_unit.values())
    assert pm_progressions["memo", "no_change"] > 0
    assert twin_clusters[0] == twin_clusters[1]
    assert len(twin_clusters[0]) == 1
    rows_targets = [row["target"] or "" for row in _rows(export / "train" / "rows.jsonl")]
    assert any("板厚減少" in target for target in rows_targets)
    sft = stats["export"]["sft_self_score"]
    assert sum(summary["excluded_hard_rule_targets"] for summary in sft.values()) > 0
    for split, summary in sft.items():
        assert summary["at_maximum"] == summary["rows"], split
    for sums in export.glob("*/shards/" + SUMS_FILE):
        for line in sums.read_text(encoding="utf-8").splitlines():
            digest, name = line.split("  ")
            assert file_sha256(sums.parent / name) == digest
            with tarfile.open(sums.parent / name) as archive:
                assert all(member.startswith("images/") for member in archive.getnames())


def test_card_holds_aggregates_and_verifiable_checksums_only(built: Path, tmp_path: Path) -> None:
    card = tmp_path / "card"
    for line in (card / "split_manifest.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ")
        assert file_sha256(built / "export" / name) == digest
    text = "".join(
        (card / name).read_text(encoding="utf-8") for name in ("DATA_CARD.md", "summary.json")
    )
    assert "rows per file" in text
    assert "meta.inspection_year == 2025" in text
    assert "val / calib / test_id composition" in text
    assert all(f"`{key}`" in text for key in build.META_FIELDS)
    for bridge in _bridges():
        assert bridge["id"] not in text
        assert bridge["name"] not in text
