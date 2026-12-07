"""Training-image cache (docs/paper/oes2027_plan.md, R-2 step 8).

Each photo is EXIF-transposed, shrunk so its long side is at most 1280 px (never enlarged) and
re-encoded as JPEG quality 92; re-encoding also drops all EXIF metadata (camera, time, GPS). The
cached files are named by the caller (a salted hash of bridge and file name) and packed into tar
shards of about 250 MB with a ``SHA256SUMS`` file, for transfer to Miyabi. Shards are reproducible:
members are sorted and carry fixed ownership and timestamps.
"""

import hashlib
import tarfile
from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageOps

LONG_SIDE = 1280
JPEG_QUALITY = 92
SHARD_BYTES = 250 * 1024 * 1024
SUMS_FILE = "SHA256SUMS"
_CHUNK = 1 << 20


def cache_image(
    source: Path, target: Path, long_side: int = LONG_SIDE, quality: int = JPEG_QUALITY
) -> tuple[int, int]:
    """Write the cached JPEG of ``source`` to ``target``; return its (width, height)."""
    with Image.open(source) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    if max(image.size) > long_side:
        image.thumbnail((long_side, long_side), Image.Resampling.LANCZOS)
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target, "JPEG", quality=quality, optimize=True)
    return image.size


def image_size(path: Path) -> tuple[int, int]:
    """(width, height) of an image file, read from its header only."""
    with Image.open(path) as image:
        return image.size


def file_sha256(path: Path) -> str:
    """Hex SHA-256 of a file's bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _normalized(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.mtime = 0
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.mode = 0o644
    return info


def write_shards(
    files: Sequence[tuple[Path, str]], out_dir: Path, shard_bytes: int = SHARD_BYTES
) -> list[Path]:
    """Pack (path, name in archive) pairs into tar shards of about ``shard_bytes``.

    Files are added in name order; a shard is closed before it would exceed ``shard_bytes``
    (a single larger file gets a shard of its own). Writes ``SHA256SUMS`` next to the shards and
    returns the shard paths.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    shards: list[Path] = []
    archive: tarfile.TarFile | None = None
    size = 0
    for path, name in sorted(files, key=lambda item: item[1]):
        file_size = path.stat().st_size
        if archive is None or (size and size + file_size > shard_bytes):
            if archive is not None:
                archive.close()
            shards.append(out_dir / f"images-{len(shards):05d}.tar")
            archive = tarfile.open(shards[-1], "w", format=tarfile.USTAR_FORMAT)  # noqa: SIM115
            size = 0
        archive.add(path, arcname=name, filter=_normalized)
        size += file_size
    if archive is not None:
        archive.close()
    sums = "".join(f"{file_sha256(shard)}  {shard.name}\n" for shard in shards)
    (out_dir / SUMS_FILE).write_text(sums, encoding="utf-8")
    return shards
