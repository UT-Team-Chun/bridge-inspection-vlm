r"""Build the inspection-VLM dataset v1 from the extracted records (R-2 steps 5-10).

    cd ml && PYTHONPATH=src:../alg uv run --group dev \\
        python -m cgm_ml.datasets.inspection_vlm all --workers 12

Inputs: ``data/derived/inspection_vlm/v1/{records,raw}/`` written by
``alg/sandbox/ryota/s_20261009_inspection_vlm_extract.py``, and the photos under
``data/250119_関東診断業務の成果控えMDB``. Each step reads the previous step's outputs under
``data/derived/inspection_vlm/v1/`` (gitignored), so steps can be re-run one at a time:

  golds   QC (alg ``qc.label_quality``) and one gold record per photo     -> golds.jsonl.gz
  dedup   SHA-1 + dHash of every gold photo, duplicate clusters          -> photo_hashes.jsonl.gz
  split   site groups + clusters -> units -> rule splits, office-banded train / held-out
          units, held-out photos -> val/calib/test_id, eval-core,
          near-duplicate audit against train                             -> splits.jsonl.gz
  cache   per-split JPEG images (<= 1280 px), tar shards + SHA256SUMS     -> export/<split>/
  export  ms-swift rows per split, SFT targets verified by the scorer     -> export/<split>/*.jsonl
  card    data card: aggregates and hashed ids only                      -> docs/research/...

Layout of ``export/<split>/``:

- ``rows.jsonl``: every record of the split, PM prompt + gold + ``target`` (the reference
  output, null without a finding; for train: the RL pool);
- ``sft.jsonl`` (train and val): SFT rows with targets;
- ``images/<hh>/<hash>.jpg``: referenced relative to the rows file's directory;
- ``shards/``: ``images-NNNNN.tar`` (holding ``images/...``) and ``SHA256SUMS``, to stage a split
  on its own.

``eval_core`` is a split directory of its own with copies of its images. Hashed ids use the salt
in ``SALT`` (gitignored).
"""

import argparse
import gzip
import json
import re
import secrets
import shutil
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np

from alg.core.inspection_record.members import MemberClass
from alg.core.inspection_record.memo import NO_DAMAGE_FINDING, build_finding_target, parse_memo
from alg.core.inspection_record.qc import (
    LabelInput,
    label_quality,
    progression_from_degrees,
    secondary_types,
)
from alg.core.inspection_record.schema import DEGREES, Progression, Setting
from alg.core.inspection_record.splits import (
    POOL_SHARES,
    TEMPORAL_YEAR,
    Bridge,
    EvalCandidate,
    PoolPhoto,
    Split,
    UnitFacts,
    assign_splits,
    degree_bucket,
    join_units,
    rule_split,
    salted_digest,
    salted_fraction,
    sample_eval_core,
    site_groups,
)
from alg.core.inspection_record.taxonomy import NO_DAMAGE, Material, is_severe, normalized_severity
from cgm_ml.datasets.image_cache import (
    LONG_SIDE,
    cache_image,
    file_sha256,
    image_size,
    write_shards,
)
from cgm_ml.datasets.inspection_export import (
    DatasetRecord,
    build_row,
    hard_rule_breaks,
    sft_setting,
    summarize_scores,
    verify_target,
)
from cgm_ml.datasets.photo_hash import (
    MAX_HAMMING,
    NEAR_DUPLICATE_BITS,
    duplicate_clusters,
    nearest_dhash_bits,
    photo_fingerprint,
)

REPO = Path(__file__).resolve().parents[4]
ROOT = REPO / "data/derived/inspection_vlm/v1"
PHOTO_ROOT = REPO / "data/250119_関東診断業務の成果控えMDB"
CARD_DIR = REPO / "docs/research/measurements/20261023_inspection_vlm_dataset_v1"
DEEP_GOLD_DIR = REPO / "docs/research/measurements/20260519_deep_gold"

LAST_VALID_INSPECTION_YEAR = 2026
EVAL_CORE = "eval_core"
EVAL_CORE_SIZES: dict[Split, int] = {
    Split.TEST_ID: 3000,
    Split.TEST_OOD: 1000,
    Split.TEST_TEMPORAL: 1000,
}
SFT_SPLITS = (Split.TRAIN, Split.VAL)
SFT_NO_DAMAGE_SHARE = 0.25
ID_LENGTH = 16
IMAGE_HASH_LENGTH = 20
AUDIT_BITS = (4, 8)
COMPOSITION_FIELDS = (
    "photos",
    "bridges",
    "offices",
    "no_damage_share",
    "severe_share",
    "diagnosis",
    "degrees",
    "materials",
)
"""Thresholds reported by the near-duplicate audit (summed horizontal + vertical dHash bits)."""
META_FIELDS: dict[str, str] = {
    "split": "split of the photo (eval_core rows keep their test split)",
    "office": "two-digit office code",
    "inspection_year": "year of the periodic inspection",
    "has_finding": "the record has a finding (a non-null target)",
    "is_hard_negative": "no damage, recorded under a specific damage type (degree a)",
    "eval_core": "the photo is in eval-core",
    "paper1_deep_gold": "a Paper-1 deep-gold bridge",
    "window_flag": "shot date vs inspection window",
    "progression_source": "memo, degrees or null",
    "progression": "the record's own progression label (new, progressed, no_change, repaired) "
    "or null, whatever the row's setting",
    "cluster": "salted hash of the split unit (bootstrap cluster)",
    "bridge": "salted hash of the bridge id",
    "member": "canonical member name shown in the prompt, or null",
    "previous_degree": "previous inspection's degree of the same damage row, or null",
    "previous_note": "previous inspection's note of the same damage row, or null",
    "train_nn_dhash_bits": "min over train photos of the summed horizontal + vertical dHash "
    "distance (0-128); null in train",
}
"""Keys of every row's ``meta``. The model never sees them; only messages and images are input."""


# --- io ------------------------------------------------------------------------------------------


def read_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]], *, compress: bool = False) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if compress else open
    count = 0
    with opener(path, "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def load_salt(root: Path) -> str:
    path = root / "SALT"
    if not path.exists():
        path.write_text(secrets.token_hex(16), encoding="utf-8")
    return path.read_text(encoding="utf-8").strip()


def update_stats(root: Path, step: str, stats: dict[str, Any]) -> None:
    path = root / "stats_build.json"
    current = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    current[step] = stats
    current["updated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    path.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_ymd(value: object) -> date | None:
    text = "" if value is None else str(value).strip()
    if not re.fullmatch(r"\d{8}", text):
        return None
    try:
        return date(int(text[:4]), int(text[4:6]), int(text[6:]))
    except ValueError:
        return None


def offices(root: Path) -> list[str]:
    return sorted(p.name for p in (root / "raw").iterdir() if p.is_dir() and p.name.isdigit())


def image_path(image_hash: str) -> str:
    """Path of a record's image relative to its split directory."""
    return f"images/{image_hash[:2]}/{image_hash}.jpg"


# --- step: golds ---------------------------------------------------------------------------------


def deep_gold_bridges(root: Path) -> tuple[set[str], int]:
    """Bridge ids of the Paper-1 deep-gold PDFs (office from the path, name from the file name)."""
    wanted: list[tuple[str, str]] = []
    for path in sorted(DEEP_GOLD_DIR.glob("2025*.json")):
        pdf = Path(json.loads(path.read_text(encoding="utf-8"))["_meta"]["pdf_path"])
        office = next(part[:2] for part in pdf.parts if re.fullmatch(r"\d{2}[^\d_].*", part))
        name = pdf.stem.split(" ", 1)[1].rsplit(" ", 1)[0]
        wanted.append((office, unicodedata.normalize("NFKC", name)))
    found: set[str] = set()
    for office, name in wanted:
        for row in read_jsonl_gz(root / "raw" / office / "karte_bridge.jsonl.gz"):
            if unicodedata.normalize("NFKC", row.get("名称") or "") == name:
                found.add(row["橋梁管理番号"])
    return found, len(wanted)


def previous_note(memo: str, year: int | None, previous_degree: str | None) -> str | None:
    """Observable text of the previous inspection's note on the same photo, if any."""
    if previous_degree is None:
        return None
    if previous_degree == "a":
        return NO_DAMAGE_FINDING
    earlier = parse_memo(memo, current_year=year).previous_text
    if not earlier:
        return None
    return build_finding_target(parse_memo(earlier), no_damage=False)


def _severity(item: tuple[dict[str, Any], dict[str, Any], Any]) -> float:
    record, _, quality = item
    if record["damage_type"] == NO_DAMAGE:
        return -1.0
    return normalized_severity(record["damage_type"], quality.label_degree)


@dataclass(frozen=True)
class GoldContext:
    """Per-office lookups that every gold record of the office needs."""

    office: str
    diagnosis: dict[str, str | None]
    deep_gold: frozenset[str]
    salt: str


def make_gold(
    context: GoldContext, photo: str, rows: list[tuple[dict[str, Any], dict[str, Any], Any]]
) -> dict[str, Any]:
    """Build the gold record of one photo: the most severe kept row is primary."""
    office, salt = context.office, context.salt
    primary, raw, quality = max(rows, key=_severity)
    others = [record for record, _, _ in rows if record is not primary]
    code_lines = [(c, d) for c, d in primary["code_lines"]]
    code_lines += [(c, d) for record in others for c, d in record["code_lines"]]
    extra = [record["damage_type"] for record in others]
    secondary = secondary_types(code_lines, primary["damage_type"], extra)
    previous = primary["previous_degree"] if primary["previous_degree"] in DEGREES else None
    noted = Progression(primary["progression"]) if primary["progression"] else None
    derived = None if noted else progression_from_degrees(previous or "", quality.label_degree)
    progression = noted or derived
    bridge_id = primary["bridge_id"]
    return {
        "record_id": salted_digest(salt, "record", office, bridge_id, photo)[:ID_LENGTH],
        "image_hash": salted_digest(salt, "image", bridge_id, primary["filename"])[
            :IMAGE_HASH_LENGTH
        ],
        "photo": photo,
        "office": office,
        "bridge_id": bridge_id,
        "inspection_year": primary["inspection_year"],
        "diagnosis": context.diagnosis.get(bridge_id),
        "member": primary["member_name"],
        "member_class": primary["member_class"],
        "material": primary["material"],
        "damage_type": primary["damage_type"],
        "degree": quality.label_degree,
        "secondary": list(secondary),
        "finding": primary["finding"],
        "has_finding": primary["finding"] is not None,
        "is_hard_negative": primary["is_hard_negative"],
        "previous_degree": previous,
        "previous_note": previous_note(
            raw.get("メモ") or "", primary["inspection_year"], previous
        ),
        "progression": progression.value if progression else None,
        "progression_source": "memo" if noted else ("degrees" if derived else None),
        "window_flag": quality.window_flag.value,
        "days_outside_window": quality.days_outside_window,
        "rows": len(rows),
        "paper1_deep_gold": bridge_id in context.deep_gold,
    }


def _label_input(record: dict[str, Any], window: dict[str, Any], *, excluded: bool) -> LabelInput:
    start, end = (
        parse_ymd(window.get("定期点検年月日_開始")),
        parse_ymd(window.get("定期点検年月日_完了")),
    )
    return LabelInput(
        damage_type=record["damage_type"],
        degree=record["degree"],
        material=Material(record["material"]) if record["material"] else None,
        member_class=MemberClass(record["member_class"]) if record["member_class"] else None,
        shot_date=parse_ymd(record["shot_date"]),
        window=(start, end) if start and end else None,
        excluded_bridge=excluded,
    )


def region_of(root: Path) -> str | None:
    """The region a root holds when it is not the main (Kanto) dataset: its ``REGION`` file,
    written by the extraction of another region's deliverables."""
    path = root / "REGION"
    return path.read_text(encoding="utf-8").strip() if path.exists() else None


def step_golds(root: Path, salt: str) -> dict[str, Any]:
    # the Paper-1 deep gold names Kanto's bridges: another region's root has none
    region = region_of(root)
    deep_gold, deep_gold_wanted = deep_gold_bridges(root) if region is None else (set(), 0)
    counts: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    first_reason: Counter[str] = Counter()
    flags: Counter[str] = Counter()
    excluded_bridges: set[str] = set()
    golds: list[dict[str, Any]] = []
    for office in offices(root):
        records = read_jsonl_gz(root / "records" / f"{office}.jsonl.gz")
        memos = read_jsonl_gz(root / "raw" / office / "dat016.jsonl.gz")
        windows = {
            r["橋梁管理番号"]: r
            for r in read_jsonl_gz(root / "raw" / office / "dat011_dates.jsonl.gz")
        }
        diagnosis = {
            r["橋梁管理番号"]: r.get("診断の区分")
            for r in read_jsonl_gz(root / "raw" / office / "dat021.jsonl.gz")
        }
        by_photo: dict[str, list[tuple[dict[str, Any], dict[str, Any], Any]]] = defaultdict(list)
        for record, raw in zip(records, memos, strict=True):
            if (record["bridge_id"], record["serial"]) != (raw["橋梁管理番号"], raw["連番"]):
                msg = f"records and raw dat016 of office {office} are not aligned"
                raise ValueError(msg)
            counts["dat016_rows"] += 1
            if not (record["main_task"] and record["photo_status"] == "resolved"):
                continue
            counts["main_task_rows"] += 1
            window = windows.get(record["bridge_id"], {})
            inspected = parse_ymd(window.get("点検年月日"))
            excluded = inspected is not None and inspected.year > LAST_VALID_INSPECTION_YEAR
            if excluded:
                excluded_bridges.add(record["bridge_id"])
            quality = label_quality(_label_input(record, window, excluded=excluded))
            reasons.update(reason.value for reason in quality.reasons)
            flags[quality.window_flag.value] += 1
            if quality.reasons:
                first_reason[quality.reasons[0].value] += 1
                continue
            counts["kept_rows"] += 1
            by_photo[record["photo"]].append((record, raw, quality))
        context = GoldContext(office, diagnosis, frozenset(deep_gold), salt)
        golds.extend(make_gold(context, photo, rows) for photo, rows in by_photo.items())
    write_jsonl(root / "golds.jsonl.gz", golds, compress=True)
    no_damage = [g for g in golds if g["damage_type"] == NO_DAMAGE]
    damage = [g for g in golds if g["damage_type"] != NO_DAMAGE]
    return {
        "decisions": {
            "drop": "G1 (degree), G3 (material), G4 (member class); shot > 400 days outside "
            "the inspection window; bridges with an inspection year after 2026",
            "relabel": "no damage -> degree a (G2)",
            "keep_without_finding": "damage rows without a finding stay for labels "
            "(has_finding=False), never as SFT targets",
            "secondary": "code-line types (not primary, not no damage, canonical, <= 2, "
            "in order), "
            "then other damage rows of the photo",
            "progression": "the note's progression wording, else derived from the degree change",
        },
        **dict(counts),
        "drop_reasons_all": dict(reasons.most_common()),
        "drop_reasons_first": dict(first_reason.most_common()),
        "window_flags_main_rows": dict(flags.most_common()),
        "excluded_bridges": len(excluded_bridges),
        "photos": len(golds),
        "multi_row_photos": sum(1 for g in golds if g["rows"] > 1),
        "no_damage": len(no_damage),
        "hard_negatives": sum(1 for g in no_damage if g["is_hard_negative"]),
        "damage": len(damage),
        "damage_with_finding": sum(1 for g in damage if g["has_finding"]),
        "damage_without_finding": sum(1 for g in damage if not g["has_finding"]),
        "with_secondary": sum(1 for g in golds if g["secondary"]),
        "previous_degree_known": sum(1 for g in golds if g["previous_degree"]),
        "previous_note_known": sum(1 for g in golds if g["previous_note"]),
        "progression_sources": dict(Counter(g["progression_source"] for g in golds)),
        "paper1_deep_gold": {
            "pdfs": deep_gold_wanted,
            "bridges_matched": len(deep_gold),
            "photos": sum(1 for g in golds if g["paper1_deep_gold"]),
        },
    }


# --- step: dedup ---------------------------------------------------------------------------------


def _cluster_summary(clusters: list[list[int]], golds: list[dict[str, Any]]) -> dict[str, int]:
    sizes = [len(c) for c in clusters]
    return {
        "clusters": len(clusters),
        "photos_in_clusters": sum(sizes),
        "largest_cluster": max(sizes, default=0),
        "clusters_spanning_bridges": sum(
            1 for c in clusters if len({golds[i]["bridge_id"] for i in c}) > 1
        ),
        "bridges_in_largest_cluster": len(
            {golds[i]["bridge_id"] for i in max(clusters, key=len, default=[])}
        ),
    }


def step_dedup(root: Path, workers: int, photo_root: Path | None = None) -> dict[str, Any]:
    golds = read_jsonl_gz(root / "golds.jsonl.gz")
    paths = [(photo_root or PHOTO_ROOT) / g["photo"] for g in golds]
    with ProcessPoolExecutor(workers) as pool:
        fingerprints = list(pool.map(photo_fingerprint, paths, chunksize=64))
    sha1s = [sha1 for sha1, _, _ in fingerprints]
    horizontal = [value for _, value, _ in fingerprints]
    vertical = [value for _, _, value in fingerprints]
    first_rule = duplicate_clusters(sha1s, horizontal, max_distance=MAX_HAMMING)
    clusters = duplicate_clusters(sha1s, horizontal, vertical, max_distance=NEAR_DUPLICATE_BITS)
    write_jsonl(
        root / "photo_hashes.jsonl.gz",
        (
            {
                "record_id": g["record_id"],
                "sha1": sha1,
                "dhash": f"{h:016x}",
                "dhash_vertical": f"{v:016x}",
            }
            for g, (sha1, h, v) in zip(golds, fingerprints, strict=True)
        ),
        compress=True,
    )
    cluster_rows = [[golds[i]["record_id"] for i in cluster] for cluster in clusters]
    write_jsonl(
        root / "duplicate_clusters.jsonl.gz", ({"records": c} for c in cluster_rows), compress=True
    )
    exact = Counter(sha1s)
    return {
        "photos": len(golds),
        "exact_duplicate_groups": sum(1 for n in exact.values() if n > 1),
        "photos_with_an_exact_duplicate": sum(n for n in exact.values() if n > 1),
        "rule": "SHA-1 equal, or horizontal and vertical 64-bit dHashes both within "
        f"{NEAR_DUPLICATE_BITS} bits (0 = identical), single linkage; horizontal dHash within 5 "
        "alone chained unrelated photos (see first_rule_horizontal_dhash_within_5)",
        **_cluster_summary(clusters, golds),
        "first_rule_horizontal_dhash_within_5": _cluster_summary(first_rule, golds),
    }


# --- step: split ---------------------------------------------------------------------------------


def _bridges(root: Path, bridge_ids: set[str]) -> list[Bridge]:
    bridges = []
    for office in offices(root):
        for row in read_jsonl_gz(root / "raw" / office / "karte_bridge.jsonl.gz"):
            if row["橋梁管理番号"] not in bridge_ids:
                continue
            try:
                location = (float(row["北緯"]), float(row["東経"]))
            except (TypeError, ValueError):
                location = None
            bridges.append(Bridge(row["橋梁管理番号"], office, row.get("名称") or "", location))
    return bridges


def _distribution(golds: Iterable[dict[str, Any]]) -> dict[str, Any]:
    golds = list(golds)
    return {
        "photos": len(golds),
        "bridges": len({g["bridge_id"] for g in golds}),
        "offices": dict(sorted(Counter(g["office"] for g in golds).items())),
        "inspection_years": dict(
            sorted(Counter(str(g["inspection_year"]) for g in golds).items())
        ),
        "materials": dict(Counter(g["material"] or "unknown" for g in golds).most_common()),
        "diagnosis": dict(sorted(Counter(g["diagnosis"] or "unknown" for g in golds).items())),
        "damage_types": dict(Counter(g["damage_type"] for g in golds).most_common()),
        "degrees": dict(sorted(Counter(g["degree"] for g in golds).items())),
        "no_damage_share": round(
            sum(g["damage_type"] == NO_DAMAGE for g in golds) / max(1, len(golds)), 4
        ),
        "hard_negatives": sum(1 for g in golds if g["is_hard_negative"]),
        "with_finding": sum(1 for g in golds if g["has_finding"]),
        "severe": sum(1 for g in golds if is_severe(g["damage_type"], g["degree"])),
    }


def _office_shares(
    golds: list[dict[str, Any]],
    ruled: dict[str, Split | None],
    unit_of: dict[str, str],
    split_of: dict[str, Split],
) -> dict[str, dict[str, Any]]:
    """Per office: photos of the hash pool and their split shares; deep-gold photos apart."""
    pool: dict[str, Counter[str]] = defaultdict(Counter)
    deep_gold: Counter[str] = Counter()
    for g in golds:
        rule = ruled[unit_of[g["bridge_id"]]]
        if rule is None:
            pool[g["office"]][split_of[g["record_id"]].value] += 1
        elif rule is Split.TEST_ID:
            deep_gold[g["office"]] += 1
    shares: dict[str, dict[str, Any]] = {}
    for office in sorted(set(pool) | set(deep_gold)):
        total = sum(pool[office].values())
        shares[office] = {
            "hash_pool_photos": total,
            **{
                split.value: round(pool[office][split.value] / total, 4) if total else None
                for split, _ in POOL_SHARES
            },
            "deep_gold_unit_photos": deep_gold[office],
        }
    return shares


def _shares(counts: Counter[str], total: int) -> dict[str, float]:
    return {key: round(n / total, 3) for key, n in sorted(counts.items())}


def _composition(golds: list[dict[str, Any]]) -> dict[str, Any]:
    """Photo counts and composition shares of a set of gold records."""
    total = len(golds)
    if not total:
        return {"photos": 0}
    return {
        "photos": total,
        "bridges": len({g["bridge_id"] for g in golds}),
        "offices": _shares(Counter(g["office"] for g in golds), total),
        "no_damage_share": round(sum(g["damage_type"] == NO_DAMAGE for g in golds) / total, 3),
        "severe_share": round(
            sum(is_severe(g["damage_type"], g["degree"]) for g in golds) / total, 3
        ),
        "diagnosis": _shares(Counter(g["diagnosis"] or "unknown" for g in golds), total),
        "degrees": _shares(Counter(g["degree"] for g in golds), total),
        "materials": _shares(Counter(g["material"] or "unknown" for g in golds), total),
    }


def _held_out_composition(
    golds: list[dict[str, Any]],
    ruled: dict[str, Split | None],
    unit_of: dict[str, str],
    split_of: dict[str, Split],
) -> dict[str, dict[str, Any]]:
    """val, calib and test_id side by side; test_id both held-out only and as a whole."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for g in golds:
        split = split_of[g["record_id"]]
        if split in (Split.VAL, Split.CALIB, Split.TEST_ID):
            groups[split.value].append(g)
            if split is Split.TEST_ID and ruled[unit_of[g["bridge_id"]]] is None:
                groups["test_id_held_out"].append(g)
    order = (Split.VAL.value, Split.CALIB.value, "test_id_held_out", Split.TEST_ID.value)
    return {name: _composition(groups[name]) for name in order}


def _train_nearest_bits(
    root: Path, golds: list[dict[str, Any]], split_of: dict[str, Split]
) -> dict[str, int]:
    """Audit: per photo outside train, the summed dHash distance to its nearest train photo."""
    hashes = {
        row["record_id"]: (int(row["dhash"], 16), int(row["dhash_vertical"], 16))
        for row in read_jsonl_gz(root / "photo_hashes.jsonl.gz")
    }

    def arrays(ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.array([hashes[i][0] for i in ids], dtype=np.uint64),
            np.array([hashes[i][1] for i in ids], dtype=np.uint64),
        )

    train = [g["record_id"] for g in golds if split_of[g["record_id"]] is Split.TRAIN]
    others = [g["record_id"] for g in golds if split_of[g["record_id"]] is not Split.TRAIN]
    nearest = nearest_dhash_bits(arrays(others), arrays(train))
    return dict(zip(others, nearest.tolist(), strict=True))


def _audit_summary(
    golds: list[dict[str, Any]],
    split_of: dict[str, Split],
    eval_core: set[str],
    nearest: dict[str, int],
) -> dict[str, dict[str, int]]:
    values: dict[str, list[int]] = defaultdict(list)
    for g in golds:
        record_id = g["record_id"]
        if record_id in nearest:
            values[split_of[record_id].value].append(nearest[record_id])
            if record_id in eval_core:
                values[EVAL_CORE].append(nearest[record_id])
    return {
        name: {
            "photos": len(bits),
            **{f"le_{limit}_bits": sum(1 for b in bits if b <= limit) for limit in AUDIT_BITS},
            "min_bits": min(bits),
        }
        for name, bits in sorted(values.items())
    }


def _units(
    root: Path, golds: list[dict[str, Any]], bridge_ids: set[str] | None = None
) -> tuple[dict[str, str], list[list[str]]]:
    """Bridge id -> unit (site groups joined by duplicate clusters), and the clusters.

    Site groups are formed over ``bridge_ids`` (default: the golds' bridges).
    """
    index = {g["record_id"]: g for g in golds}
    clusters = [row["records"] for row in read_jsonl_gz(root / "duplicate_clusters.jsonl.gz")]
    ids = bridge_ids if bridge_ids is not None else {g["bridge_id"] for g in golds}
    site_of = site_groups(_bridges(root, ids | {g["bridge_id"] for g in golds}))
    unit_of = join_units(site_of, ([index[r]["bridge_id"] for r in c] for c in clusters))
    return unit_of, clusters


def step_split_held_out(root: Path, salt: str) -> dict[str, Any]:
    """Every photo of a region the models never trained on to ``test_region``, with its unit.

    Units are formed as the main split forms them (site groups joined by duplicate clusters);
    there is no train, val, calib or evaluation core.
    """
    golds = read_jsonl_gz(root / "golds.jsonl.gz")
    # site groups from every karte bridge, so a bridge without copied photos still chains the
    # 300 m rule, as every Kanto bridge with photos did in the main split
    every_bridge = {
        row["橋梁管理番号"]
        for office in offices(root)
        for row in read_jsonl_gz(root / "raw" / office / "karte_bridge.jsonl.gz")
    }
    unit_of, clusters = _units(root, golds, every_bridge)
    write_jsonl(
        root / "splits.jsonl.gz",
        (
            {
                "record_id": g["record_id"],
                "split": Split.TEST_REGION.value,
                "eval_core": False,
                "unit": salted_digest(salt, "unit", unit_of[g["bridge_id"]])[:ID_LENGTH],
                "train_nn_dhash_bits": None,
            }
            for g in golds
        ),
        compress=True,
    )
    return {
        "rule": "held-out region: every photo in test_region; unit = site group (name stem "
        "within an office, or karte coordinates <= 300 m) joined by duplicate clusters",
        "units": len({unit_of[g["bridge_id"]] for g in golds}),
        "duplicate_clusters": len(clusters),
        "by_split": {Split.TEST_REGION.value: _distribution(golds)},
    }


def step_split(root: Path, salt: str) -> dict[str, Any]:
    golds = read_jsonl_gz(root / "golds.jsonl.gz")
    index = {g["record_id"]: g for g in golds}
    unit_of, clusters = _units(root, golds)
    site_of = site_groups(_bridges(root, {g["bridge_id"] for g in golds}))
    unit_photos: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for g in golds:
        unit_photos[unit_of[g["bridge_id"]]].append(g)
    facts = {
        unit: UnitFacts(
            offices=frozenset(g["office"] for g in members),
            years=frozenset(g["inspection_year"] for g in members if g["inspection_year"]),
            deep_gold=any(g["paper1_deep_gold"] for g in members),
        )
        for unit, members in unit_photos.items()
    }
    ruled = {unit: rule_split(unit_facts) for unit, unit_facts in facts.items()}
    cluster_key = {record: f"cluster:{min(c)}" for c in clusters for record in c}
    photos = [
        PoolPhoto(
            g["record_id"],
            unit_of[g["bridge_id"]],
            g["office"],
            cluster_key.get(g["record_id"], f"record:{g['record_id']}"),
        )
        for g in golds
    ]
    split_of = assign_splits(photos, facts, salt)
    eval_core: set[str] = set()
    for split, size in EVAL_CORE_SIZES.items():
        candidates = [
            EvalCandidate(
                g["record_id"],
                g["bridge_id"],
                f"{g['damage_type']}|{degree_bucket(g['damage_type'], g['degree'])}",
                is_severe(g["damage_type"], g["degree"]),
            )
            for g in golds
            if split_of[g["record_id"]] is split
            and (split is not Split.TEST_TEMPORAL or g["inspection_year"] == TEMPORAL_YEAR)
        ]
        eval_core.update(sample_eval_core(candidates, size, salt))
    nearest = _train_nearest_bits(root, golds, split_of)
    write_jsonl(
        root / "splits.jsonl.gz",
        (
            {
                "record_id": g["record_id"],
                "split": split_of[g["record_id"]].value,
                "eval_core": g["record_id"] in eval_core,
                "unit": salted_digest(salt, "unit", unit_of[g["bridge_id"]])[:ID_LENGTH],
                "train_nn_dhash_bits": nearest.get(g["record_id"]),
            }
            for g in golds
        ),
        compress=True,
    )
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for g in golds:
        by_split[split_of[g["record_id"]].value].append(g)
    crossing = sum(1 for c in clusters if len({split_of[r] for r in c}) > 1)
    mixed_years = sum(
        1 for members in unit_photos.values() if len({g["inspection_year"] for g in members}) > 1
    )
    return {
        "rule": "unit = site group (name stem within an office, or karte coordinates <= 300 m) "
        "joined by duplicate clusters; deep gold -> test_id (whole unit), office 11/12 -> "
        "test_ood_office, any 2025 inspection -> test_temporal; the other units (hash pool) per "
        "office stratum (the unit's primary office: most photos, ties to the smallest code), in "
        "salted-hash order to the train (75%) or held-out (25%) band by the midpoint of their "
        "photos; held-out photos to val/calib/test_id (20/20/60) by a salted hash of their "
        "duplicate cluster (or record id), so val, calib and held-out test_id are exchangeable "
        "and disjoint from train at the site level",
        "site_groups": len(set(site_of.values())),
        "units": len(unit_photos),
        "hash_pool_units": sum(1 for rule in ruled.values() if rule is None),
        "held_out_units": len(
            {
                unit_of[g["bridge_id"]]
                for g in golds
                if ruled[unit_of[g["bridge_id"]]] is None
                and split_of[g["record_id"]] is not Split.TRAIN
            }
        ),
        "held_out_composition": _held_out_composition(golds, ruled, unit_of, split_of),
        "units_mixing_inspection_years": mixed_years,
        "duplicate_clusters_crossing_splits": crossing,
        "by_split": {split: _distribution(rows) for split, rows in sorted(by_split.items())},
        "office_shares": _office_shares(golds, ruled, unit_of, split_of),
        "near_duplicate_audit": _audit_summary(golds, split_of, eval_core, nearest),
        EVAL_CORE: _distribution(g for g in golds if g["record_id"] in eval_core)
        | {
            "by_split": dict(sorted(Counter(split_of[r].value for r in eval_core).items())),
            "test_temporal_inspected_2025": sum(
                1
                for r in eval_core
                if split_of[r] is Split.TEST_TEMPORAL and index[r]["inspection_year"] == 2025
            ),
            "max_photos_per_bridge": max(
                Counter(index[r]["bridge_id"] for r in eval_core).values(), default=0
            ),
        },
    }


# --- step: cache ---------------------------------------------------------------------------------


def _cache_job(job: tuple[Path, Path]) -> None:
    source, target = job
    temporary = target.with_name(f".{target.name}.tmp")
    cache_image(source, temporary)
    temporary.replace(target)


def _load_assignments(root: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Golds and, per record id, its row of splits.jsonl.gz."""
    golds = read_jsonl_gz(root / "golds.jsonl.gz")
    return golds, {row["record_id"]: row for row in read_jsonl_gz(root / "splits.jsonl.gz")}


def step_cache(root: Path, workers: int, photo_root: Path | None = None) -> dict[str, Any]:
    golds, assignments = _load_assignments(root)
    split_of = {record_id: row["split"] for record_id, row in assignments.items()}
    eval_core = {record_id for record_id, row in assignments.items() if row["eval_core"]}
    export = root / "export"
    cached = [export / split_of[g["record_id"]] / image_path(g["image_hash"]) for g in golds]
    jobs = [
        ((photo_root or PHOTO_ROOT) / g["photo"], target)
        for g, target in zip(golds, cached, strict=True)
        if not target.exists()
    ]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(_cache_job, jobs, chunksize=32))
        sizes = list(pool.map(image_size, cached, chunksize=512))
    expected: dict[str, set[str]] = defaultdict(set)
    for g in golds:
        expected[split_of[g["record_id"]]].add(image_path(g["image_hash"]))
        if g["record_id"] in eval_core:
            expected[EVAL_CORE].add(image_path(g["image_hash"]))
            source = export / split_of[g["record_id"]] / image_path(g["image_hash"])
            target = export / EVAL_CORE / image_path(g["image_hash"])
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    shard_stats = {}
    for split, names in sorted(expected.items()):
        split_dir = export / split
        stale = [
            path
            for path in (split_dir / "images").rglob("*")
            if path.is_file() and path.relative_to(split_dir).as_posix() not in names
        ]
        for path in stale:
            path.unlink()
        shutil.rmtree(split_dir / "shards", ignore_errors=True)
        images = [split_dir / name for name in sorted(names)]
        shards = write_shards(
            [(path, path.relative_to(split_dir).as_posix()) for path in images],
            split_dir / "shards",
        )
        shard_stats[split] = {
            "images": len(images),
            "bytes": sum(path.stat().st_size for path in images),
            "shards": len(shards),
            "stale_removed": len(stale),
        }
    return {
        "rule": "EXIF transpose, long side <= 1280 px (never enlarged), JPEG quality 92, "
        "EXIF dropped; names = salted hash of (bridge, file name); ~250 MB tar shards per split",
        "images": len(cached),
        "written_now": len(jobs),
        "at_long_side_limit": sum(1 for size in sizes if max(size) == LONG_SIDE),
        "per_split": shard_stats,
    }


# --- step: export --------------------------------------------------------------------------------


def dataset_record(g: dict[str, Any], meta: dict[str, object]) -> DatasetRecord:
    return DatasetRecord(
        record_id=g["record_id"],
        image=image_path(g["image_hash"]),
        damage_type=g["damage_type"],
        degree=g["degree"],
        secondary=tuple(g["secondary"]),
        finding=g["finding"],
        member=g["member"],
        member_class=MemberClass(g["member_class"]) if g["member_class"] else None,
        material=Material(g["material"]) if g["material"] else None,
        previous_degree=g["previous_degree"],
        previous_note=g["previous_note"],
        progression=Progression(g["progression"]) if g["progression"] else None,
        meta=meta,
    )


def _meta(g: dict[str, Any], assignment: dict[str, Any], salt: str) -> dict[str, object]:
    meta: dict[str, object] = {
        "split": assignment["split"],
        "office": g["office"],
        "inspection_year": g["inspection_year"],
        "has_finding": g["has_finding"],
        "is_hard_negative": g["is_hard_negative"],
        "eval_core": assignment["eval_core"],
        "paper1_deep_gold": g["paper1_deep_gold"],
        "window_flag": g["window_flag"],
        "progression_source": g["progression_source"],
        "progression": g["progression"],
        "cluster": assignment["unit"],
        "bridge": salted_digest(salt, "bridge", g["bridge_id"])[:ID_LENGTH],
        "member": g["member"] or None,
        "previous_degree": g["previous_degree"],
        "previous_note": g["previous_note"],
        "train_nn_dhash_bits": assignment["train_nn_dhash_bits"],
    }
    return {key: meta[key] for key in META_FIELDS}


def sft_records(records: list[DatasetRecord], salt: str) -> list[DatasetRecord]:
    """SFT rows: records with a finding; plain no-damage photos thinned to a 25% share."""
    with_finding = [r for r in records if r.finding is not None]
    plain = {
        r.record_id
        for r in with_finding
        if r.damage_type == NO_DAMAGE and not r.meta["is_hard_negative"]
    }
    kept_fixed = len(with_finding) - len(plain)
    hard = sum(
        1 for r in with_finding if r.damage_type == NO_DAMAGE and r.meta["is_hard_negative"]
    )
    wanted = (SFT_NO_DAMAGE_SHARE * kept_fixed - hard) / (1 - SFT_NO_DAMAGE_SHARE)
    keep_rate = min(1.0, max(0.0, wanted / len(plain))) if plain else 0.0
    return [
        r
        for r in with_finding
        if r.record_id not in plain
        or salted_fraction(salt, "sft_no_damage", r.record_id) < keep_rate
    ]


def _sft_split(
    records: list[DatasetRecord], salt: str
) -> tuple[list[dict[str, object]], dict[str, Any]]:
    """SFT rows of a split (no target breaking a hard rule) and their self-check."""
    candidates = [r for r in records if r.finding is not None]
    rows = {r.record_id: build_row(r, sft_setting(r, salt), with_target=True) for r in candidates}
    scores = {record_id: verify_target(row) for record_id, row in rows.items()}
    breaks = {record_id: hard_rule_breaks(score) for record_id, score in scores.items()}
    chosen = sft_records([r for r in candidates if not breaks[r.record_id]], salt)
    kept = [rows[r.record_id] for r in chosen]
    summary = summarize_scores([scores[r.record_id] for r in chosen])
    summary["excluded_hard_rule_targets"] = sum(1 for rules in breaks.values() if rules)
    summary["excluded_by_rule"] = dict(
        Counter(rule for rules in breaks.values() for rule in rules).most_common()
    )
    summary["examples_below_maximum"] = [
        r.record_id for r in chosen if scores[r.record_id].total < 1.0 - 1e-9
    ][:20]
    return kept, summary


def step_export(root: Path, salt: str) -> dict[str, Any]:
    golds, assignments = _load_assignments(root)
    export = root / "export"
    by_split: dict[str, list[DatasetRecord]] = defaultdict(list)
    core: list[DatasetRecord] = []
    for g in golds:
        assignment = assignments[g["record_id"]]
        record = dataset_record(g, _meta(g, assignment, salt))
        by_split[assignment["split"]].append(record)
        if assignment["eval_core"]:
            core.append(record)
    files: dict[str, int] = {}
    for split, records in sorted([*by_split.items(), (EVAL_CORE, core)]):
        prompts = (build_row(record, Setting.PM, with_target=False) for record in records)
        files[f"{split}/rows.jsonl"] = write_jsonl(export / split / "rows.jsonl", prompts)
    verification: dict[str, Any] = {}
    settings: dict[str, dict[str, int]] = {}
    for split in (s.value for s in SFT_SPLITS):
        rows, verification[split] = _sft_split(by_split[split], salt)
        files[f"{split}/sft.jsonl"] = write_jsonl(export / split / "sft.jsonl", rows)
        settings[split] = dict(Counter(str(row["setting"]) for row in rows))
    return {
        "layout": "export/<split>/{rows.jsonl,sft.jsonl,images/<hh>/<hash>.jpg,shards/}; "
        "image paths are relative to the rows file's directory; every row has `target` (the "
        "reference output, the SFT assistant text; null without a finding), never shown to the "
        "model",
        "rows_per_file": files,
        "sft_settings": settings,
        "sft_self_score": verification,
        "sft_rule": "records with a finding whose target breaks no hard rule (G1-G5; those "
        "records stay in rows.jsonl); plain no-damage thinned to a 25% share (hard negatives "
        "kept); member line dropped 20% (setting P), else previous record added 30% when known "
        "(setting PMR)",
        "meta_keys": list(META_FIELDS),
    }


# --- step: card ----------------------------------------------------------------------------------


def _manifest_files(export: Path) -> Iterator[Path]:
    yield from sorted(export.glob("ids/*.txt"))
    yield from sorted(export.glob("*/*.jsonl"))
    yield from sorted(export.glob("*/shards/SHA256SUMS"))


def step_card(root: Path) -> dict[str, Any]:
    stats = json.loads((root / "stats_build.json").read_text(encoding="utf-8"))
    export = root / "export"
    by_split: dict[str, list[str]] = defaultdict(list)
    for row in read_jsonl_gz(root / "splits.jsonl.gz"):
        by_split[row["split"]].append(row["record_id"])
        if row["eval_core"]:
            by_split[EVAL_CORE].append(row["record_id"])
    (export / "ids").mkdir(parents=True, exist_ok=True)
    for split, ids in by_split.items():
        (export / "ids" / f"{split}.txt").write_text(
            "".join(f"{i}\n" for i in sorted(ids)), encoding="utf-8"
        )
    lines = [
        f"{file_sha256(path)}  {path.relative_to(export).as_posix()}"
        for path in _manifest_files(export)
    ]
    CARD_DIR.mkdir(parents=True, exist_ok=True)
    (CARD_DIR / "split_manifest.sha256").write_text(
        "".join(f"{line}\n" for line in lines), encoding="utf-8"
    )
    summary = {
        "dataset": "inspection_vlm v1 (OES 2027)",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "golds": stats.get("golds"),
        "dedup": stats.get("dedup"),
        "split": stats.get("split"),
        "cache": stats.get("cache"),
        "export": stats.get("export"),
    }
    (CARD_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (CARD_DIR / "DATA_CARD.md").write_text(render_card(summary), encoding="utf-8")
    return {"card_dir": str(CARD_DIR.relative_to(REPO)), "manifest_lines": len(lines)}


def _table(rows: list[list[object]], header: list[str]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return out


def render_card(summary: dict[str, Any]) -> str:
    golds, split, export = summary["golds"], summary["split"], summary["export"]
    dedup = summary["dedup"]
    by_split = split["by_split"]
    groups = split["held_out_composition"]
    order = [s.value for s in Split]
    temporal_2025 = by_split["test_temporal"]["inspection_years"].get("2025", 0)
    lines = [
        "# Data card: inspection_vlm v1 (OES 2027)",
        "",
        f"Generated {summary['generated_at']} by `ml/src/cgm_ml/datasets/inspection_vlm.py` "
        "from the "
        "12-office MDB records extracted by "
        "`alg/sandbox/ryota/s_20261009_inspection_vlm_extract.py`. "
        "Aggregated numbers and hashed ids only: no photos, no names, no raw bridge ids or folder "
        "names. Record and image ids are HMAC-SHA256 with a private salt.",
        "",
        "## Task",
        "",
        "Photo (+ member and material, + previous record) -> JSON with finding, damage type, "
        "degree, secondary types (and progression). Labels are the inspectors' official records "
        "(MLIT periodic bridge inspection, Kanto, 2024-25 inspections).",
        "",
        "## Decisions",
        "",
        *[f"- {key}: {value}" for key, value in golds["decisions"].items()],
        f"- split: {split['rule']}",
        f"- SFT: {export['sft_rule']}",
        "",
        "## Counts",
        "",
        f"- main-task rows {golds['main_task_rows']}, kept {golds['kept_rows']}; drops (first "
        f"reason) {golds['drop_reasons_first']}",
        f"- photos {golds['photos']}: damage {golds['damage']} (with finding "
        f"{golds['damage_with_finding']}), no damage {golds['no_damage']} (hard negatives "
        f"{golds['hard_negatives']})",
        f"- site groups {split['site_groups']}, units {split['units']}, duplicate clusters "
        f"crossing splits {split['duplicate_clusters_crossing_splits']}",
        "",
        *_table(
            [
                [
                    s,
                    by_split[s]["photos"],
                    by_split[s]["bridges"],
                    by_split[s]["inspection_years"],
                    by_split[s]["no_damage_share"],
                    by_split[s]["with_finding"],
                    by_split[s]["severe"],
                    by_split[s]["diagnosis"],
                ]
                for s in order
                if s in by_split
            ],
            [
                "split",
                "photos",
                "bridges",
                "inspection years",
                "NON share",
                "with finding",
                "severe",
                "diagnosis",
            ],
        ),
        "",
        f"eval-core: {split[EVAL_CORE]['photos']} photos {split[EVAL_CORE]['by_split']}, at most "
        f"{split[EVAL_CORE]['max_photos_per_bridge']} per bridge; its test_temporal part is "
        "drawn from 2025 inspections only "
        f"({split[EVAL_CORE]['test_temporal_inspected_2025']} photos).",
        "",
        f"test_temporal: {split['units_mixing_inspection_years']} units mix 2024 and 2025 "
        "inspections and a unit never crosses splits, so their 2024 photos sit in test_temporal. "
        "The primary test_temporal number is the `meta.inspection_year == 2025` subset "
        f"({temporal_2025} photos); the full split ({by_split['test_temporal']['photos']} photos) "
        "is reported as well. test_id is used as is (deep-gold units go to test_id whatever "
        "their inspection years).",
        "",
        "### Office shares of the hash pool",
        "",
        f"{split['hash_pool_units']} hash-pool units are banded per office stratum (the unit's "
        f"primary office) into train (75%) and held-out (25%; {split['held_out_units']} units); "
        "held-out photos go to val / calib / test_id 20 / 20 / 60 by duplicate cluster, so "
        "val, calib and test_id share held-out sites but never a site with train. Shares are of "
        "each office's hash-pool photos; deep-gold units are forced into test_id and counted "
        "apart.",
        "",
        *_table(
            [
                [
                    office,
                    row["hash_pool_photos"],
                    *(row[s.value] for s, _ in POOL_SHARES),
                    row["deep_gold_unit_photos"],
                ]
                for office, row in split["office_shares"].items()
            ],
            ["office", "hash-pool photos", *(s.value for s, _ in POOL_SHARES), "deep-gold"],
        ),
        "",
        "### val / calib / test_id composition",
        "",
        "Shares of photos. test_id_held_out is test_id without the deep-gold units (the part "
        "exchangeable with calib); test_id is the whole split.",
        "",
        *_table(
            [
                [field, *(groups[name].get(field, "") for name in groups)]
                for field in COMPOSITION_FIELDS
            ],
            ["", *groups],
        ),
        "",
        "### Distributions per split",
        "",
        *_table(
            [
                [
                    s,
                    by_split[s]["offices"],
                    by_split[s]["materials"],
                    by_split[s]["degrees"],
                    dict(list(by_split[s]["damage_types"].items())[:5]),
                ]
                for s in order
                if s in by_split
            ],
            ["split", "offices", "materials", "degrees", "top damage types"],
        ),
        "",
        "## Duplicates",
        "",
        f"- rule: {dedup['rule']}",
        f"- exact duplicate groups {dedup['exact_duplicate_groups']}; clusters "
        f"{dedup['clusters']} ({dedup['photos_in_clusters']} photos, largest "
        f"{dedup['largest_cluster']}, {dedup['clusters_spanning_bridges']} spanning bridges)",
        "- first rule (horizontal dHash within 5 alone): "
        f"{dedup['first_rule_horizontal_dhash_within_5']}",
        "",
        "### Near-duplicate audit against train",
        "",
        "An audit only (computed after the split, it changes no split): for each photo outside "
        "train, `meta.train_nn_dhash_bits` = min over train photos of popcount(h XOR h') + "
        "popcount(v XOR v') (horizontal and vertical 64-bit dHashes, 0-128). Dropping the photos "
        "at or below a threshold gives a near-duplicate-free sensitivity subset.",
        "",
        *_table(
            [
                [
                    name,
                    row["photos"],
                    *(row[f"le_{limit}_bits"] for limit in AUDIT_BITS),
                    row["min_bits"],
                ]
                for name, row in split["near_duplicate_audit"].items()
            ],
            ["split", "photos", *(f"<= {limit} bits" for limit in AUDIT_BITS), "min bits"],
        ),
        "",
        "## Files",
        "",
        f"- {export['layout']}",
        f"- rows per file: {export['rows_per_file']}",
        "- staging a split: copy `<split>/*.jsonl` and `<split>/shards/`, run `sha256sum -c "
        "SHA256SUMS` in `shards/`, then `tar -xf` every shard inside `<split>/`.",
        "- `split_manifest.sha256` (`sha256sum -c` format, paths relative to the export root): "
        "the hashed record ids of every split (`ids/<split>.txt`), every rows file and every "
        "shard `SHA256SUMS`.",
        "- row columns: `id` (hashed record id), `messages`, `images`, `gold`, `setting`, "
        "`target`, `meta`; the model sees only `messages` and `images`.",
        "- `meta` keys (every row has all of them; values may be null):",
        *[f"  - `{key}`: {description}" for key, description in META_FIELDS.items()],
        "",
        "## SFT self-check",
        "",
        "Every SFT target is scored against its own gold with the reward function. Targets "
        "that break a hard rule (G1-G5) are left out of sft.jsonl (their records stay in "
        "rows.jsonl): "
        + ", ".join(
            f"{s} {v['excluded_hard_rule_targets']} ("
            + ", ".join(f"{rule} {n}" for rule, n in v["excluded_by_rule"].items())
            + ")"
            for s, v in export["sft_self_score"].items()
        )
        + ". All other targets are kept, also below the maximum (real inspector text).",
        "",
        *[
            f"- {s}: {json.dumps(v, ensure_ascii=False)}"
            for s, v in export["sft_self_score"].items()
        ],
        "",
    ]
    return "\n".join(lines)


# --- main ----------------------------------------------------------------------------------------

STEPS = ("golds", "dedup", "split", "cache", "export", "card")


def run(
    step: str, root: Path, workers: int, photo_root: Path | None = None, *, held_out: bool = False
) -> None:
    salt = load_salt(root)
    if step == "golds":
        update_stats(root, step, step_golds(root, salt))
    elif step == "dedup":
        update_stats(root, step, step_dedup(root, workers, photo_root))
    elif step == "split":
        if held_out != (region_of(root) is not None):
            msg = (f"{root}: --held-out-region is for another region's root (a REGION file), "
                   "and such a root takes no other split")  # fmt: skip
            raise SystemExit(msg)
        split = step_split_held_out(root, salt) if held_out else step_split(root, salt)
        update_stats(root, step, split)
    elif step == "cache":
        update_stats(root, step, step_cache(root, workers, photo_root))
    elif step == "export":
        update_stats(root, step, step_export(root, salt))
    else:
        update_stats(root, step, step_card(root))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("step", choices=(*STEPS, "all"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--photo-root", type=Path, default=None,
                        help="the deliverables' folder the records' photo paths start from "
                             "(default: Kanto's)")  # fmt: skip
    parser.add_argument("--held-out-region", action="store_true",
                        help="every photo to test_region (a region never trained on, e.g. Chubu)")  # fmt: skip
    args = parser.parse_args()
    for step in STEPS if args.step == "all" else (args.step,):
        if step == "card" and args.root.resolve() != ROOT.resolve():
            print("[inspection_vlm] card: skipped (it writes the main dataset's card)")
            continue
        print(f"[inspection_vlm] {step} ...", flush=True)
        run(step, args.root, args.workers, args.photo_root, held_out=args.held_out_region)
    print(f"[inspection_vlm] stats: {args.root / 'stats_build.json'}")


if __name__ == "__main__":
    main()
