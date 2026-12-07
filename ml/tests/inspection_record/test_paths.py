"""Tests for photo-path resolution of inspection records (pure, no file system)."""

import unicodedata
from pathlib import PurePath, PurePosixPath

import pytest

from alg.core.inspection_record.paths import (
    RecordTable,
    bridge_folders,
    bridge_id_of_folder,
    candidate_photo_paths,
    is_main_task_photo,
    photo_index,
    photo_key,
    resolve_photo,
)

BRIDGE = PurePosixPath("Image/9999999S00130000架空高架橋Gランプ")


@pytest.mark.parametrize(
    ("table", "kubun", "expected"),
    [
        (RecordTable.CURRENT, "0", True),
        (RecordTable.CURRENT, " 0 ", True),
        (RecordTable.CURRENT, "1", False),
        (RecordTable.PREVIOUS, "0", False),
    ],
)
def test_is_main_task_photo(table: RecordTable, kubun: str, expected: bool) -> None:
    assert is_main_task_photo(table, kubun) is expected


@pytest.mark.parametrize(
    ("folder", "expected"),
    [
        ("9999999S00100000架空高架橋内廻り", "9999999S00100000"),
        ("A999999999990019999号99.9kp(外回り)", "A999999999990019"),
        ("架空高架橋", None),
        ("9999999S", None),
    ],
)
def test_bridge_id_of_folder(folder: str, expected: str | None) -> None:
    assert bridge_id_of_folder(folder) == expected


def test_bridge_folders_maps_ids_and_skips_other_names() -> None:
    folders = bridge_folders(["9999999S00100000架空高架橋内廻り", ".DS_Store"])
    assert folders == {"9999999S00100000": "9999999S00100000架空高架橋内廻り"}


def test_bridge_folders_rejects_two_folders_for_one_bridge() -> None:
    with pytest.raises(ValueError, match="9999999S00100000"):
        bridge_folders(["9999999S00100000橋A", "9999999S00100000橋B"])


@pytest.mark.parametrize(
    ("filename", "kubun", "table", "expected"),
    [
        ("0001.jpg", "0", RecordTable.CURRENT, ["06_SONSHOUPHOTO/0001.jpg"]),
        (
            " 架空G210330060002.JPG ",
            "1",
            RecordTable.CURRENT,
            [
                "06_SONSHOUPHOTO/01_ZENKAI/架空G210330060002.JPG",
                "06_SONSHOUPHOTOZ/架空G210330060002.JPG",
            ],
        ),
        (
            "x.jpg",
            "3",
            RecordTable.CURRENT,
            ["06_SONSHOUPHOTO/03_KEIKA/x.jpg", "06_SONSHOUPHOTOZ/x.jpg"],
        ),
        ("x.jpg", "1", RecordTable.PREVIOUS, ["06_SONSHOUPHOTOZ/x.jpg"]),
        ("x.jpg", "9", RecordTable.CURRENT, []),
        ("  ", "0", RecordTable.CURRENT, []),
    ],
)
def test_candidate_photo_paths(
    filename: str, kubun: str, table: RecordTable, expected: list[str]
) -> None:
    candidates = candidate_photo_paths(BRIDGE, filename, kubun, table=table)
    assert [str(path.relative_to(BRIDGE)) for path in candidates] == expected


def test_candidate_photo_paths_defaults_to_the_current_table() -> None:
    assert candidate_photo_paths(BRIDGE, "0001.jpg", "0") == (
        BRIDGE / "06_SONSHOUPHOTO" / "0001.jpg",
    )


def test_photo_key_ignores_normalization_and_case() -> None:
    nfd = unicodedata.normalize("NFD", "架空Gランプ0002.JPG")
    assert nfd != "架空Gランプ0002.JPG"
    assert photo_key(nfd) == photo_key("架空Gランプ0002.jpg")


def test_resolve_photo_returns_the_on_disk_spelling_of_the_first_hit() -> None:
    on_disk = unicodedata.normalize("NFD", "架空Gランプ0002.jpg")
    listings: dict[PurePath, dict[str, str]] = {
        BRIDGE / "06_SONSHOUPHOTOZ": photo_index([on_disk, "other.jpg"]),
    }
    candidates = candidate_photo_paths(BRIDGE, "架空Gランプ0002.JPG", "1")

    found = resolve_photo(candidates, lambda directory: listings.get(directory, {}))

    assert found == BRIDGE / "06_SONSHOUPHOTOZ" / on_disk


def test_resolve_photo_returns_none_when_nothing_matches() -> None:
    assert resolve_photo(candidate_photo_paths(BRIDGE, "0001.jpg", "0"), lambda _: {}) is None
