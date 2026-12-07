"""Photo paths of inspection records in the delivered MDB folder tree (pure, no I/O).

Each office delivers one folder per bridge, ``02_MDB/定期点検/Image/{管理番号}{橋名}/``. A
record's ``ファイル名`` is only unique inside its bridge folder (0001.jpg repeats across bridges),
so the bridge folder is part of every photo key. Where a photo lives depends on the record table
and on its 写真区分 (docs/paper/oes2027_plan.md, R-2 step 3):

- dat016 (this cycle's records): 写真区分 0 -> ``06_SONSHOUPHOTO/``; 1 -> ``01_ZENKAI/``, a
  previous-cycle photo that carries the CURRENT record's labels (excluded from the main task);
  2, 3, 4 -> ``02_SYOUSAI/``, ``03_KEIKA/``, ``04_SHINDAN/``. These sub-folders sit inside
  ``06_SONSHOUPHOTO/``, and their photos were also copied to ``06_SONSHOUPHOTOZ/``.
- las016 (the previous cycle's records): ``06_SONSHOUPHOTOZ/``.

File names on disk mix NFD and NFC and upper- and lower-case extensions, while the records hold
NFC names. Lookups therefore compare ``photo_key`` (NFC, case-folded). macOS hides the problem
because APFS lookups ignore normalization and case; Linux does not.
"""

import re
import unicodedata
from collections.abc import Callable, Iterable, Mapping
from enum import Enum
from pathlib import PurePath

CURRENT_PHOTO_DIR = "06_SONSHOUPHOTO"
PREVIOUS_PHOTO_DIR = "06_SONSHOUPHOTOZ"
MAIN_TASK_KUBUN = "0"
KUBUN_SUBDIRS: dict[str, str] = {
    "1": "01_ZENKAI",
    "2": "02_SYOUSAI",
    "3": "03_KEIKA",
    "4": "04_SHINDAN",
}
"""写真区分 other than 0 -> sub-folder of ``06_SONSHOUPHOTO/``."""

BRIDGE_ID_PATTERN = re.compile(r"[0-9A-Z]{16}")
"""橋梁管理番号: the 16 characters every bridge folder name starts with."""


class RecordTable(str, Enum):
    """Record table a photo row comes from."""

    CURRENT = "dat016"
    PREVIOUS = "las016"


def is_main_task_photo(table: RecordTable, kubun: str) -> bool:
    """Return True for photos of the main task: this cycle's records with 写真区分 0."""
    return table is RecordTable.CURRENT and kubun.strip() == MAIN_TASK_KUBUN


def bridge_id_of_folder(folder_name: str) -> str | None:
    """Return the 橋梁管理番号 a bridge folder name ``{管理番号}{橋名}`` starts with."""
    match = BRIDGE_ID_PATTERN.match(folder_name)
    return match.group(0) if match else None


def bridge_folders(folder_names: Iterable[str]) -> dict[str, str]:
    """Map 橋梁管理番号 -> bridge folder name; names that do not start with an id are skipped.

    Raises ValueError when two folders carry the same id, because photos could then be
    attributed to the wrong bridge.
    """
    folders: dict[str, str] = {}
    for name in folder_names:
        bridge_id = bridge_id_of_folder(name)
        if bridge_id is None:
            continue
        if bridge_id in folders:
            msg = f"two folders for bridge {bridge_id}: {folders[bridge_id]!r} and {name!r}"
            raise ValueError(msg)
        folders[bridge_id] = name
    return folders


def candidate_photo_paths(
    bridge_dir: PurePath,
    filename: str,
    kubun: str,
    *,
    table: RecordTable = RecordTable.CURRENT,
) -> tuple[PurePath, ...]:
    """Where a record's photo may live inside its bridge folder, most likely first.

    Empty for a blank file name (rows without a photo) and for an unknown 写真区分.
    """
    name = filename.strip()
    if not name:
        return ()
    if table is RecordTable.PREVIOUS:
        return (bridge_dir / PREVIOUS_PHOTO_DIR / name,)
    code = kubun.strip()
    if code == MAIN_TASK_KUBUN:
        return (bridge_dir / CURRENT_PHOTO_DIR / name,)
    subdir = KUBUN_SUBDIRS.get(code)
    if subdir is None:
        return ()
    return (bridge_dir / CURRENT_PHOTO_DIR / subdir / name, bridge_dir / PREVIOUS_PHOTO_DIR / name)


def photo_key(name: str) -> str:
    """Comparison key of a file name: NFC and case-folded."""
    return unicodedata.normalize("NFC", name).casefold()


def photo_index(names: Iterable[str]) -> dict[str, str]:
    """Map ``photo_key`` -> file name for the entries of one directory."""
    return {photo_key(name): name for name in names}


def resolve_photo(
    candidates: Iterable[PurePath],
    directory_index: Callable[[PurePath], Mapping[str, str]],
) -> PurePath | None:
    """Return the first candidate that exists, spelled as on disk, or None.

    ``directory_index`` returns the ``photo_index`` of a directory (empty when it does not
    exist); the caller owns the I/O and its caching.
    """
    for candidate in candidates:
        name = directory_index(candidate.parent).get(photo_key(candidate.name))
        if name is not None:
            return candidate.parent / name
    return None
