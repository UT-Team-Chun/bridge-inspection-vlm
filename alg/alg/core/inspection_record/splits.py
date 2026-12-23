"""Deterministic dataset splits by site (docs/paper/oes2027_plan.md, R-2 step 7).

- Site groups join the bridges of one site: the same NFKC name stem within an office (the
  name without (上り)/(下り), 側道, ランプ, 歩道, 内回り/外回り, ...), or karte coordinates
  within 300 m.
- Units join site groups that share (near-)duplicate photos, and every unit goes to exactly one
  split, so neither a site nor a duplicate cluster crosses splits.
- A unit holding a Paper-1 deep-gold bridge goes to test-ID whole; else one with a bridge of
  office 11 or 12 to test-OOD-office; else one with a bridge inspected in 2025 to test-temporal.
- The other units (the hash pool) are banded per office: a unit's stratum is its primary office
  (most photos; ties to the smallest code), and within a stratum the units in salted-hash order
  each take the band (train 75%, held-out 25% of the stratum's photos) holding the midpoint of
  their photos.
- Photos of held-out units go to val / calib / test-ID (20 / 20 / 60, i.e. 5 / 5 / 15 of the pool)
  by a salted hash of their duplicate cluster, or of the photo when it has no duplicate. Val,
  calib and the held-out part of test-ID are thus exchangeable, and all three are disjoint from
  train at the site level (they share held-out sites with each other).
- eval-core is drawn per test split, stratified by damage type x degree bucket, with at most 60
  photos per bridge and every severe case of a rare stratum.

All randomness is a salted HMAC-SHA256 of stable keys, so splits are reproducible by whoever holds
the salt and opaque to everyone else.
"""

import hashlib
import hmac
import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

from alg.core.inspection_record.taxonomy import NO_DAMAGE

SITE_RADIUS_M = 300.0
EARTH_RADIUS_M = 6_371_000.0
OOD_OFFICES = frozenset({"11", "12"})
TEMPORAL_YEAR = 2025
EVAL_CORE_BRIDGE_CAP = 60
RARE_STRATUM_MAX = 30


class Split(str, Enum):
    """Dataset splits."""

    TRAIN = "train"
    VAL = "val"
    CALIB = "calib"
    TEST_ID = "test_id"
    TEST_TEMPORAL = "test_temporal"
    TEST_OOD = "test_ood_office"
    TEST_REGION = "test_region"  # every photo of a region the models never trained on (Chubu)


class Band(str, Enum):
    """Unit-level bands of the hash pool."""

    TRAIN = "train"
    HELD_OUT = "held_out"


UNIT_BANDS: tuple[tuple[Band, float], ...] = ((Band.TRAIN, 0.75), (Band.HELD_OUT, 0.25))
"""Photo shares of the bands within each office stratum of the hash pool (offices 01-10, 2024)."""

HELD_OUT_SPLITS: tuple[tuple[Split, float], ...] = (
    (Split.VAL, 0.20),
    (Split.CALIB, 0.20),
    (Split.TEST_ID, 0.60),
)
"""Photo shares inside the held-out band."""

POOL_SHARES: tuple[tuple[Split, float], ...] = (
    (Split.TRAIN, UNIT_BANDS[0][1]),
    *((split, UNIT_BANDS[1][1] * share) for split, share in HELD_OUT_SPLITS),
)
"""Expected photo shares of the hash pool: train 75, val 5, calib 5, test-ID 15 (%)."""


def salted_digest(salt: str, *parts: str) -> str:
    """Hex HMAC-SHA256 of the parts (joined with a separator that does not occur in them)."""
    return hmac.new(salt.encode(), "|".join(parts).encode(), hashlib.sha256).hexdigest()


def salted_fraction(salt: str, *parts: str) -> float:
    """Return a reproducible number in [0, 1) derived from the salted digest."""
    return int(salted_digest(salt, *parts)[:13], 16) / 16**13


_NAME_QUALIFIERS = re.compile(
    r"\([^)]*\)|[・\s]?[A-Z]?ランプ部?|側道|歩道|上り線|下り線|上り|下り|内回り|外回り|内廻り|外廻り"
)


def name_stem(name: str) -> str:
    """Bridge name without direction, ramp, side-road and other qualifiers (NFKC)."""
    text = _NAME_QUALIFIERS.sub("", unicodedata.normalize("NFKC", name))
    return re.sub(r"橋+", "橋", text).strip()


def distance_m(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Great-circle distance between two (latitude, longitude) points in metres."""
    lat1, lon1 = map(math.radians, a)
    lat2, lon2 = map(math.radians, b)
    h = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(h))


class UnionFind:
    """Union-find over string keys; the smallest key of a set is its root."""

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}

    def find(self, key: str) -> str:
        """Root of the key's set (the key is added on first sight)."""
        self._parent.setdefault(key, key)
        root = key
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[key] != root:
            self._parent[key], key = root, self._parent[key]
        return root

    def union(self, a: str, b: str) -> None:
        """Merge the sets of two keys."""
        root_a, root_b = self.find(a), self.find(b)
        if root_a != root_b:
            low, high = sorted((root_a, root_b))
            self._parent[high] = low


@dataclass(frozen=True)
class Bridge:
    """A bridge as the site grouping sees it."""

    bridge_id: str
    office: str
    name: str
    location: tuple[float, float] | None = None


def site_groups(bridges: Sequence[Bridge], radius_m: float = SITE_RADIUS_M) -> dict[str, str]:
    """Map bridge id -> site group key (the smallest bridge id of the group)."""
    forest = UnionFind()
    by_stem: dict[tuple[str, str], str] = {}
    for bridge in bridges:
        forest.find(bridge.bridge_id)
        stem = name_stem(bridge.name)
        if not stem:
            continue
        first = by_stem.setdefault((bridge.office, stem), bridge.bridge_id)
        forest.union(first, bridge.bridge_id)
    located = [(b.bridge_id, b.location) for b in bridges if b.location is not None]
    for index, (id_a, location_a) in enumerate(located):
        for id_b, location_b in located[index + 1 :]:
            if distance_m(location_a, location_b) <= radius_m:
                forest.union(id_a, id_b)
    return {bridge.bridge_id: forest.find(bridge.bridge_id) for bridge in bridges}


def join_units(site_of: dict[str, str], clusters: Iterable[Iterable[str]]) -> dict[str, str]:
    """Join site groups whose bridges share a duplicate cluster; map bridge id -> unit key.

    ``clusters`` lists, per duplicate cluster, the bridge ids of its photos.
    """
    forest = UnionFind()
    for site in site_of.values():
        forest.find(site)
    for cluster in clusters:
        sites = sorted({site_of[bridge_id] for bridge_id in cluster})
        for other in sites[1:]:
            forest.union(sites[0], other)
    return {bridge_id: forest.find(site) for bridge_id, site in site_of.items()}


@dataclass(frozen=True)
class UnitFacts:
    """What the split rules need to know about the bridges of a unit."""

    offices: frozenset[str]
    years: frozenset[int]
    deep_gold: bool = False


def rule_split(facts: UnitFacts) -> Split | None:
    """Split forced by a rule: deep gold, then OOD office, then temporal; else None."""
    if facts.deep_gold:
        return Split.TEST_ID
    if facts.offices & OOD_OFFICES:
        return Split.TEST_OOD
    if TEMPORAL_YEAR in facts.years:
        return Split.TEST_TEMPORAL
    return None


def _band_index(fraction: float, shares: Sequence[float]) -> int:
    """Index of the share range (cumulative shares, in order) that holds ``fraction``."""
    cumulative = 0.0
    for index, share in enumerate(shares[:-1]):
        cumulative += share
        if fraction < cumulative:
            return index
    return len(shares) - 1


def assign_bands(unit_sizes: Mapping[str, int], salt: str) -> dict[str, Band]:
    """Assign units to the train or the held-out band so that photo shares follow UNIT_BANDS.

    Units are ordered by a salted hash; each takes the band whose share range contains the
    midpoint of its photos in that order, so whole units stay together and the photo shares
    match the targets up to the size of one unit.
    """
    total = sum(unit_sizes.values())
    shares = [share for _, share in UNIT_BANDS]
    assigned: dict[str, Band] = {}
    before = 0
    for unit in sorted(unit_sizes, key=lambda key: salted_digest(salt, "split", key)):
        midpoint = (before + unit_sizes[unit] / 2) / total
        before += unit_sizes[unit]
        assigned[unit] = UNIT_BANDS[_band_index(midpoint, shares)][0]
    return assigned


def primary_office(office_photos: Mapping[str, int]) -> str:
    """Return the office holding most of a unit's photos (ties: the smallest office code)."""
    return min(office_photos, key=lambda office: (-office_photos[office], office))


def assign_stratified_bands(
    unit_sizes: Mapping[str, int], unit_strata: Mapping[str, str], salt: str
) -> dict[str, Band]:
    """Run ``assign_bands`` within each stratum (a unit's primary office) on its own.

    Every stratum gets the UNIT_BANDS photo shares up to the size of one of its units, and a
    stratum's assignment does not depend on the units of the other strata.
    """
    strata: dict[str, dict[str, int]] = defaultdict(dict)
    for unit, size in unit_sizes.items():
        strata[unit_strata[unit]][unit] = size
    assigned: dict[str, Band] = {}
    for members in strata.values():
        assigned.update(assign_bands(members, salt))
    return assigned


def held_out_split(key: str, salt: str) -> Split:
    """Return val, calib or test-ID for a held-out photo from a salted hash of its key."""
    fraction = salted_fraction(salt, "held_out", key)
    return HELD_OUT_SPLITS[_band_index(fraction, [share for _, share in HELD_OUT_SPLITS])][0]


@dataclass(frozen=True)
class PoolPhoto:
    """A photo as the split assignment sees it."""

    record_id: str
    unit: str
    office: str
    key: str
    """Duplicate-cluster key: photos sharing it always share a split (alone: its record id)."""


def assign_splits(
    photos: Sequence[PoolPhoto], facts: Mapping[str, UnitFacts], salt: str
) -> dict[str, Split]:
    """Map record id -> split for every photo (``facts`` holds every unit of the photos).

    Rule units go whole to their split. The other units are banded per office stratum (train or
    held-out); held-out photos go to val / calib / test-ID by their key (``held_out_split``).
    """
    ruled = {unit: rule_split(unit_facts) for unit, unit_facts in facts.items()}
    pool: dict[str, Counter[str]] = defaultdict(Counter)
    for photo in photos:
        if ruled[photo.unit] is None:
            pool[photo.unit][photo.office] += 1
    bands = assign_stratified_bands(
        {unit: sum(offices.values()) for unit, offices in pool.items()},
        {unit: primary_office(offices) for unit, offices in pool.items()},
        salt,
    )
    assigned: dict[str, Split] = {}
    for photo in photos:
        rule = ruled[photo.unit]
        if rule is None:
            band = bands[photo.unit]
            rule = Split.TRAIN if band is Band.TRAIN else held_out_split(photo.key, salt)
        assigned[photo.record_id] = rule
    return assigned


def degree_bucket(damage_type: str, degree: str) -> str:
    """Coarse degree for stratification: none (no damage), low (b, c) or high (d, e)."""
    if damage_type == NO_DAMAGE:
        return "none"
    return "high" if degree in ("d", "e") else "low"


@dataclass(frozen=True)
class EvalCandidate:
    """A record that may enter eval-core."""

    record_id: str
    bridge_id: str
    stratum: str
    severe: bool


def _quotas(sizes: dict[str, int], total: int) -> dict[str, int]:
    """Share ``total`` among strata in proportion to the square root of their sizes."""
    weights = {stratum: math.sqrt(size) for stratum, size in sizes.items()}
    norm = sum(weights.values())
    return {
        stratum: min(sizes[stratum], math.ceil(total * weight / norm))
        for stratum, weight in weights.items()
    }


class _Picker:
    """Records chosen so far, with the per-bridge count that the cap applies to."""

    def __init__(self, bridge_cap: int) -> None:
        self.bridge_cap = bridge_cap
        self.chosen: dict[str, EvalCandidate] = {}
        self.per_bridge: dict[str, int] = defaultdict(int)

    def take(self, candidate: EvalCandidate, *, capped: bool) -> bool:
        """Choose a candidate unless already chosen or its bridge is full (when capped)."""
        if candidate.record_id in self.chosen:
            return False
        if capped and self.per_bridge[candidate.bridge_id] >= self.bridge_cap:
            return False
        self.chosen[candidate.record_id] = candidate
        self.per_bridge[candidate.bridge_id] += 1
        return True

    def fill(self, members: Iterable[EvalCandidate], quota: int, total: int) -> None:
        """Take members in order until the stratum quota or the total is reached."""
        members = list(members)
        taken = sum(1 for c in members if c.record_id in self.chosen)
        for candidate in members:
            if taken >= quota or len(self.chosen) >= total:
                return
            taken += self.take(candidate, capped=True)


def sample_eval_core(
    candidates: Sequence[EvalCandidate],
    total: int,
    salt: str,
    *,
    bridge_cap: int = EVAL_CORE_BRIDGE_CAP,
    rare_max: int = RARE_STRATUM_MAX,
) -> list[str]:
    """Pick about ``total`` record ids, stratified, at most ``bridge_cap`` per bridge.

    Severe records of strata with at most ``rare_max`` candidates are all taken first. The rest
    of each stratum is taken in salted-hash order up to a square-root-proportional quota, then
    any shortfall is filled from all candidates in hash order. The result is sorted by hash.
    """

    def order(record_id: str) -> str:
        return salted_digest(salt, "eval_core", record_id)

    ordered = sorted(candidates, key=lambda c: order(c.record_id))
    by_stratum: dict[str, list[EvalCandidate]] = defaultdict(list)
    for candidate in ordered:
        by_stratum[candidate.stratum].append(candidate)
    picker = _Picker(bridge_cap)
    for members in by_stratum.values():
        if len(members) <= rare_max:
            for candidate in members:
                if candidate.severe:
                    picker.take(candidate, capped=False)
    sizes = {stratum: len(members) for stratum, members in by_stratum.items()}
    quotas = _quotas(sizes, max(0, total - len(picker.chosen)))
    for stratum, members in by_stratum.items():
        picker.fill(members, quotas[stratum], total)
    picker.fill(ordered, total, total)
    return sorted(picker.chosen, key=order)
