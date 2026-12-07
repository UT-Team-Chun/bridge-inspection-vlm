"""Exact and near-duplicate photos: SHA-1 of the file and 64-bit difference hashes (dHash).

Candidate pairs are photos whose horizontal dHashes differ in at most ``max_distance`` (<= 5)
bits: splitting the 64 bits into 6 bands, two such hashes agree exactly on at least one band
(pigeonhole), so only photos that share a band value are compared. Clusters are single-linkage
(union-find) over exact duplicates and near-duplicate pairs (docs/paper/oes2027_plan.md, R-2
step 6).

A horizontal dHash alone does not separate inspection photos: low-texture, vignetted concrete
surfaces share gradient patterns, and at 5 bits single linkage chained 19,241 of the 141,430 gold
photos (655 bridges) into one cluster. A near duplicate therefore also needs a vertical dHash (top
vs bottom comparisons). Sampled cross-bridge pairs were the same photo in 7 of 8 cases when both
hashes were identical, and different photos in nearly all cases at 1 or 2 bits, so the dataset
uses ``NEAR_DUPLICATE_BITS`` = 0.

``nearest_dhash_bits`` is an audit on top of the split, never an input to it: for each photo
outside train, the smallest summed horizontal + vertical dHash distance to any train photo. Photos
far from every train photo form a near-duplicate-free sensitivity subset.
"""

import hashlib
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

HASH_BITS = 64
MAX_HAMMING = 5
"""The distance first specified (horizontal dHash only); kept for comparison."""
NEAR_DUPLICATE_BITS = 0
"""Distance used for the dataset: the horizontal and the vertical dHash are both identical."""
BANDS: tuple[tuple[int, int], ...] = ((0, 11), (11, 22), (22, 33), (33, 44), (44, 54), (54, 64))
"""Bit ranges of the 6 bands (MAX_HAMMING + 1 bands make the pigeonhole argument work)."""

AUDIT_CHUNK = 128
"""Query photos compared at once by ``nearest_dhash_bits`` (2 x 128 x references x 8 bytes)."""

_CHUNK = 1 << 20


def file_sha1(path: Path) -> str:
    """Hex SHA-1 of a file's bytes."""
    digest = hashlib.sha1()  # noqa: S324 (duplicate detection, not security)
    with path.open("rb") as f:
        while chunk := f.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def dhash(image: Image.Image, *, vertical: bool = False) -> int:
    """64-bit difference hash of a grayscale thumbnail.

    Horizontal: 9x8 pixels, one bit per left-right comparison. Vertical: 8x9 pixels, one bit per
    top-bottom comparison.
    """
    width, height = (8, 9) if vertical else (9, 8)
    pixels = image.convert("L").resize((width, height), Image.Resampling.LANCZOS).tobytes()
    step = 8 if vertical else 1
    bits = 0
    for row in range(8):
        for col in range(8):
            first = row * width + col
            bits = (bits << 1) | int(pixels[first] > pixels[first + step])
    return bits


def photo_fingerprint(path: Path) -> tuple[str, int, int]:
    """(SHA-1, horizontal dHash, vertical dHash) of a photo.

    JPEGs are decoded at reduced size; the EXIF orientation is applied first.
    """
    with Image.open(path) as image:
        image.draft("L", (64, 64))
        upright = ImageOps.exif_transpose(image)
        return file_sha1(path), dhash(upright), dhash(upright, vertical=True)


def hamming(a: int, b: int) -> int:
    """Count the differing bits."""
    return (a ^ b).bit_count()


def _band(value: int, start: int, end: int) -> int:
    return (value >> (HASH_BITS - end)) & ((1 << (end - start)) - 1)


class _Forest:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, index: int) -> int:
        root = index
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[index] != root:
            self.parent[index], index = root, self.parent[index]
        return root

    def union(self, a: int, b: int) -> None:
        root_a, root_b = self.find(a), self.find(b)
        if root_a != root_b:
            self.parent[max(root_a, root_b)] = min(root_a, root_b)


def duplicate_clusters(
    sha1s: Sequence[str],
    hashes: Sequence[int],
    confirm: Sequence[int] | None = None,
    max_distance: int = MAX_HAMMING,
) -> list[list[int]]:
    """Clusters (index lists of at least 2, sorted) of exact or near-duplicate photos.

    A near-duplicate pair has ``hashes`` within ``max_distance`` bits and, when ``confirm`` (the
    vertical dHashes) is given, ``confirm`` within ``max_distance`` too.
    """
    forest = _Forest(len(hashes))
    first_with_sha: dict[str, int] = {}
    for index, sha1 in enumerate(sha1s):
        forest.union(first_with_sha.setdefault(sha1, index), index)
    values = np.array(hashes, dtype=np.uint64)
    confirmations = np.array(confirm if confirm is not None else hashes, dtype=np.uint64)
    for start, end in BANDS:
        buckets: dict[int, list[int]] = defaultdict(list)
        for index, value in enumerate(hashes):
            buckets[_band(value, start, end)].append(index)
        for members in buckets.values():
            subset, checks = values[members], confirmations[members]
            for position in range(len(members) - 1):
                near = np.bitwise_count(subset[position + 1 :] ^ subset[position]) <= max_distance
                near &= np.bitwise_count(checks[position + 1 :] ^ checks[position]) <= max_distance
                for offset in np.flatnonzero(near):
                    forest.union(members[position], members[position + 1 + int(offset)])
    groups: dict[int, list[int]] = defaultdict(list)
    for index in range(len(hashes)):
        groups[forest.find(index)].append(index)
    return sorted((sorted(g) for g in groups.values() if len(g) > 1), key=lambda g: g[0])


def nearest_dhash_bits(
    queries: tuple[np.ndarray, np.ndarray],
    references: tuple[np.ndarray, np.ndarray],
    chunk: int = AUDIT_CHUNK,
) -> np.ndarray:
    """Per query photo, min over reference photos of popcount(h ^ h') + popcount(v ^ v').

    ``queries`` and ``references`` are (horizontal, vertical) dHash arrays of dtype uint64. The
    result is uint8 (0-128). Raises ValueError without reference photos.
    """
    query_h, query_v = queries
    reference_h, reference_v = references
    if len(reference_h) == 0:
        msg = "no reference photos to compare against"
        raise ValueError(msg)
    nearest = np.empty(len(query_h), dtype=np.uint8)
    for start in range(0, len(query_h), chunk):
        stop = start + chunk
        bits = np.bitwise_count(query_h[start:stop, None] ^ reference_h[None, :])
        bits += np.bitwise_count(query_v[start:stop, None] ^ reference_v[None, :])
        nearest[start:stop] = bits.min(axis=1)
    return nearest
