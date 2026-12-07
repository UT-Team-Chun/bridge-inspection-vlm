"""Exact and near-duplicate detection of dataset photos."""

import hashlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from cgm_ml.datasets.photo_hash import (
    duplicate_clusters,
    dhash,
    file_sha1,
    hamming,
    nearest_dhash_bits,
    photo_fingerprint,
)


def _photo(path: Path, seed: int, quality: int = 92) -> Path:
    image = Image.new("RGB", (320, 240), (seed * 30 % 256, 90, 140))
    draw = ImageDraw.Draw(image)
    for i in range(8):
        top = (seed * 17 + i * 23) % 200
        draw.rectangle((i * 40, top, i * 40 + 30, 240), fill=((seed * 53 + i * 31) % 256, 40, 200))
    image.save(path, quality=quality)
    return path


def test_file_sha1(tmp_path: Path) -> None:
    path = tmp_path / "x.bin"
    path.write_bytes(b"abc")
    assert file_sha1(path) == hashlib.sha1(b"abc").hexdigest()  # noqa: S324


def test_reencoded_photo_is_a_near_duplicate_and_another_photo_is_not(tmp_path: Path) -> None:
    sha_a, h_a, v_a = photo_fingerprint(_photo(tmp_path / "a.jpg", 1, quality=95))
    sha_b, h_b, v_b = photo_fingerprint(_photo(tmp_path / "b.jpg", 1, quality=60))
    _, h_c, v_c = photo_fingerprint(_photo(tmp_path / "c.jpg", 7))
    assert sha_a != sha_b
    assert max(hamming(h_a, h_b), hamming(v_a, v_b)) <= 1
    assert max(hamming(h_a, h_c), hamming(v_a, v_c)) > 5


def test_flat_image_and_gradients() -> None:
    assert dhash(Image.new("L", (50, 50), 128)) == 0
    rows = Image.linear_gradient("L")  # dark at the top, bright at the bottom
    assert dhash(rows, vertical=True) == 0
    assert dhash(rows.transpose(Image.Transpose.FLIP_TOP_BOTTOM), vertical=True) == (1 << 64) - 1


def test_duplicate_clusters_join_exact_and_near_duplicates() -> None:
    sha1s = ["s1", "s2", "s1", "s4", "s5", "s6"]
    hashes = [0, 0b111, 1 << 63, (1 << 64) - 1, (1 << 64) - 1 - 0b11111, 0b111111 << 20]
    assert duplicate_clusters(sha1s, hashes) == [[0, 1, 2], [3, 4]]
    assert duplicate_clusters([], []) == []


def test_the_vertical_hash_must_confirm_a_near_duplicate() -> None:
    sha1s = ["a", "b", "c"]
    horizontal = [0, 0b1, 0b10]
    vertical = [0, 0b1, (1 << 64) - 1]
    assert duplicate_clusters(sha1s, horizontal, vertical, max_distance=1) == [[0, 1]]


def test_nearest_dhash_bits_sums_both_hashes_over_chunks() -> None:
    ref_h = np.array([0, (1 << 64) - 1], dtype=np.uint64)
    ref_v = np.array([0, 0b1111], dtype=np.uint64)
    query_h = np.array([0b1, (1 << 64) - 1, 0b111, 1 << 63], dtype=np.uint64)
    query_v = np.array([0b1, 0b1111, 0, 1 << 62], dtype=np.uint64)
    expected = [
        min(
            hamming(int(h), int(rh)) + hamming(int(v), int(rv))
            for rh, rv in zip(ref_h, ref_v, strict=True)
        )
        for h, v in zip(query_h, query_v, strict=True)
    ]
    nearest = nearest_dhash_bits((query_h, query_v), (ref_h, ref_v), chunk=3)
    assert nearest.tolist() == expected == [2, 0, 3, 2]
    with pytest.raises(ValueError, match="no reference"):
        nearest_dhash_bits((query_h, query_v), (ref_h[:0], ref_v[:0]))
