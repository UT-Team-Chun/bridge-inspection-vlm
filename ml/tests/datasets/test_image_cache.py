"""Training-image cache: resizing, EXIF handling and reproducible tar shards."""

import tarfile
from pathlib import Path

from PIL import Image

from cgm_ml.datasets.image_cache import (
    SUMS_FILE,
    cache_image,
    file_sha256,
    image_size,
    write_shards,
)


def test_large_photo_is_turned_upright_shrunk_and_stripped_of_exif(tmp_path: Path) -> None:
    source = tmp_path / "big.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # displayed rotated by 90 degrees
    Image.new("RGB", (3000, 2000), (10, 20, 30)).save(source, exif=exif)
    target = tmp_path / "out" / "c.jpg"
    width, height = cache_image(source, target)
    assert (max(width, height), width < height) == (1280, True)
    assert image_size(target) == (width, height)
    with Image.open(target) as cached:
        assert cached.size == (width, height)
        assert not cached.getexif()


def test_small_photo_keeps_its_size(tmp_path: Path) -> None:
    source = tmp_path / "small.jpg"
    Image.new("RGB", (640, 480), (200, 10, 10)).save(source)
    assert cache_image(source, tmp_path / "s.jpg") == (640, 480)


def _files(tmp_path: Path, sizes: list[int]) -> list[tuple[Path, str]]:
    files = []
    for index, size in enumerate(sizes):
        path = tmp_path / "src" / f"{index}.bin"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes([index]) * size)
        files.append((path, f"images/{index:02d}.bin"))
    return files


def test_shards_split_by_size_and_are_reproducible(tmp_path: Path) -> None:
    files = _files(tmp_path, [1000, 1000, 1000, 5000, 1000])
    first = write_shards(files, tmp_path / "a", shard_bytes=2500)
    second = write_shards(list(reversed(files)), tmp_path / "b", shard_bytes=2500)
    members = []
    for shard in first:
        with tarfile.open(shard) as archive:
            members.append(archive.getnames())
            assert {info.mtime for info in archive.getmembers()} == {0}
    assert members == [
        ["images/00.bin", "images/01.bin"],
        ["images/02.bin"],
        ["images/03.bin"],
        ["images/04.bin"],
    ]
    assert [p.read_bytes() for p in first] == [p.read_bytes() for p in second]
    sums = (tmp_path / "a" / SUMS_FILE).read_text(encoding="utf-8").splitlines()
    assert sums == [f"{file_sha256(p)}  {p.name}" for p in first]


def test_no_files_no_shards(tmp_path: Path) -> None:
    assert write_shards([], tmp_path / "empty") == []
    assert (tmp_path / "empty" / SUMS_FILE).read_text(encoding="utf-8") == ""
