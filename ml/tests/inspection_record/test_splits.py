"""Tests for site groups, split assignment and eval-core sampling."""

from collections import Counter, defaultdict

import pytest

from alg.core.inspection_record.splits import (
    HELD_OUT_SPLITS,
    POOL_SHARES,
    UNIT_BANDS,
    Band,
    Bridge,
    EvalCandidate,
    PoolPhoto,
    Split,
    UnionFind,
    UnitFacts,
    assign_bands,
    assign_splits,
    assign_stratified_bands,
    degree_bucket,
    distance_m,
    held_out_split,
    join_units,
    name_stem,
    primary_office,
    rule_split,
    salted_digest,
    salted_fraction,
    sample_eval_core,
    site_groups,
)
from alg.core.inspection_record.taxonomy import NO_DAMAGE

SALT = "test-salt"


def test_salted_hashes_are_reproducible_and_salt_dependent() -> None:
    assert salted_digest(SALT, "a", "b") == salted_digest(SALT, "a", "b")
    assert salted_digest(SALT, "a", "b") != salted_digest("other", "a", "b")
    assert 0.0 <= salted_fraction(SALT, "x") < 1.0


@pytest.mark.parametrize(
    ("name", "stem"),
    [
        ("架空橋側道橋(上り)", "架空橋"),
        ("架空高架ランプ橋（下り）", "架空高架橋"),  # noqa: RUF001 (full-width input on purpose)
        ("架空高架橋内廻り", "架空高架橋"),
        ("架空川橋・Gランプ部", "架空川橋"),
        ("架空新橋側道水路BOX(上り)(特溝)", "架空新橋水路BOX"),
        ("(上り)", ""),
    ],
)
def test_name_stem(name: str, stem: str) -> None:
    assert name_stem(name) == stem


def test_distance() -> None:
    assert distance_m((35.0, 139.0), (35.0, 139.0)) == 0.0
    assert distance_m((35.0, 139.0), (35.002, 139.0)) == pytest.approx(222.4, abs=0.5)


def test_union_find_uses_the_smallest_key_as_root() -> None:
    forest = UnionFind()
    forest.union("c", "b")
    forest.union("b", "a")
    forest.union("c", "a")
    assert {forest.find(k) for k in "abc"} == {"a"}
    assert forest.find("z") == "z"


def test_site_groups_by_name_stem_and_distance() -> None:
    bridges = [
        Bridge("B1", "01", "架空橋側道橋(上り)", (36.0, 140.0)),
        Bridge("B2", "01", "架空橋側道橋(下り)", None),
        Bridge("B3", "02", "架空橋", (36.5, 140.5)),
        Bridge("B4", "02", "別の架空橋", (36.0015, 140.0)),
        Bridge("B5", "03", "(上り)", None),
        Bridge("B6", "03", "(下り)", None),
    ]
    groups = site_groups(bridges)
    assert groups["B1"] == groups["B2"] == groups["B4"] == "B1"
    assert groups["B3"] == "B3"
    assert groups["B5"] != groups["B6"]


def test_join_units_merges_sites_that_share_a_duplicate_cluster() -> None:
    site_of = {"B1": "B1", "B2": "B1", "B3": "B3", "B4": "B4"}
    units = join_units(site_of, [["B3", "B2"], ["B4"]])
    assert units == {"B1": "B1", "B2": "B1", "B3": "B1", "B4": "B4"}


@pytest.mark.parametrize(
    ("facts", "split"),
    [
        (UnitFacts(frozenset({"11", "01"}), frozenset({2025}), deep_gold=True), Split.TEST_ID),
        (UnitFacts(frozenset({"12", "01"}), frozenset({2025})), Split.TEST_OOD),
        (UnitFacts(frozenset({"01"}), frozenset({2024, 2025})), Split.TEST_TEMPORAL),
        (UnitFacts(frozenset({"01"}), frozenset({2024})), None),
    ],
)
def test_rule_split(facts: UnitFacts, split: Split | None) -> None:
    assert rule_split(facts) is split


def test_pool_shares_are_the_bands_times_the_held_out_shares() -> None:
    assert [split for split, _ in POOL_SHARES] == [
        Split.TRAIN,
        Split.VAL,
        Split.CALIB,
        Split.TEST_ID,
    ]
    assert [share for _, share in POOL_SHARES] == pytest.approx([0.75, 0.05, 0.05, 0.15])


def test_bands_follow_the_photo_shares_and_keep_units_whole() -> None:
    sizes = {f"unit{i}": 1 + (i * 37) % 200 for i in range(400)}
    bands = assign_bands(sizes, SALT)
    total = sum(sizes.values())
    train = sum(sizes[unit] for unit, band in bands.items() if band is Band.TRAIN)
    assert train / total == pytest.approx(0.75, abs=0.01)
    assert assign_bands(sizes, SALT) == bands
    assert assign_bands({}, SALT) == {}


def test_primary_office_takes_the_most_photos_and_breaks_ties_by_code() -> None:
    assert primary_office({"03": 5, "01": 2}) == "03"
    assert primary_office({"04": 3, "02": 3, "05": 1}) == "02"


def _stratified_units(count: int) -> tuple[dict[str, int], dict[str, str]]:
    sizes = {f"unit{i}": 1 + (i * 37) % 120 for i in range(count)}
    strata = {unit: ("01", "02", "03")[i % 3] for i, unit in enumerate(sizes)}
    return sizes, strata


def test_stratified_bands_keep_each_office_within_one_unit_of_the_shares() -> None:
    sizes, strata = _stratified_units(600)
    bands = assign_stratified_bands(sizes, strata, SALT)
    for office in ("01", "02", "03"):
        units = [unit for unit in sizes if strata[unit] == office]
        total = sum(sizes[unit] for unit in units)
        largest = max(sizes[unit] for unit in units)
        for band, share in UNIT_BANDS:
            photos = sum(sizes[unit] for unit in units if bands[unit] is band)
            assert abs(photos - share * total) <= largest, (office, band)


def test_strata_are_banded_independently_and_deterministically() -> None:
    sizes, strata = _stratified_units(300)
    bands = assign_stratified_bands(sizes, strata, SALT)
    office_01 = {unit: size for unit, size in sizes.items() if strata[unit] == "01"}
    expected_01 = {unit: bands[unit] for unit in office_01}
    assert assign_bands(office_01, SALT) == expected_01
    extra = {f"extra{i}": 50 for i in range(40)}
    grown = assign_stratified_bands(sizes | extra, strata | dict.fromkeys(extra, "02"), SALT)
    assert {unit: grown[unit] for unit in office_01} == expected_01
    reordered = dict(reversed(list(sizes.items())))
    assert assign_stratified_bands(reordered, strata, SALT) == bands


def test_held_out_split_is_a_function_of_the_key() -> None:
    assert held_out_split("cluster:x", SALT) is held_out_split("cluster:x", SALT)
    splits = Counter(held_out_split(f"record:{i}", SALT) for i in range(20000))
    for split, share in HELD_OUT_SPLITS:
        assert splits[split] / 20000 == pytest.approx(share, abs=0.01)


RULE_UNITS = {
    "deep": UnitFacts(frozenset({"01"}), frozenset({2024}), deep_gold=True),
    "ood": UnitFacts(frozenset({"11"}), frozenset({2024})),
    "temporal": UnitFacts(frozenset({"02"}), frozenset({2024, 2025})),
}


def _pool(units: int) -> tuple[list[PoolPhoto], dict[str, UnitFacts]]:
    """Units of 1-120 photos in three offices; every fourth triple of photos is a cluster."""
    photos: list[PoolPhoto] = []
    facts = dict(RULE_UNITS)
    for index in range(units):
        unit, office = f"unit{index}", ("01", "02", "03")[index % 3]
        facts[unit] = UnitFacts(frozenset({office}), frozenset({2024}))
        for p in range(1 + (index * 37) % 120):
            record = f"{unit}/{p}"
            key = f"cluster:{unit}/{p // 3}" if (p // 3) % 4 == 0 else f"record:{record}"
            photos.append(PoolPhoto(record, unit, office, key))
    for unit, unit_facts in RULE_UNITS.items():
        office = min(unit_facts.offices)
        photos += [PoolPhoto(f"{unit}/{p}", unit, office, f"record:{unit}/{p}") for p in range(50)]
    return photos, facts


def test_assign_splits_keeps_rules_whole_and_clusters_together() -> None:
    photos, facts = _pool(600)
    split_of = assign_splits(photos, facts, SALT)
    assert assign_splits(list(reversed(photos)), facts, SALT) == split_of
    by_key: dict[str, set[Split]] = defaultdict(set)
    by_unit: dict[str, set[Split]] = defaultdict(set)
    for photo in photos:
        by_key[photo.key].add(split_of[photo.record_id])
        by_unit[photo.unit].add(split_of[photo.record_id])
    assert all(len(splits) == 1 for splits in by_key.values())
    assert by_unit["deep"] == {Split.TEST_ID}
    assert by_unit["ood"] == {Split.TEST_OOD}
    assert by_unit["temporal"] == {Split.TEST_TEMPORAL}
    assert all(splits == {Split.TRAIN} or Split.TRAIN not in splits for splits in by_unit.values())


def test_held_out_photos_split_20_20_60() -> None:
    photos, facts = _pool(600)
    split_of = assign_splits(photos, facts, SALT)
    held_out = Counter(
        split_of[photo.record_id]
        for photo in photos
        if photo.unit not in RULE_UNITS and split_of[photo.record_id] is not Split.TRAIN
    )
    total = sum(held_out.values())
    pool = sum(1 for photo in photos if photo.unit not in RULE_UNITS)
    assert total / pool == pytest.approx(0.25, abs=0.01)
    for split, share in HELD_OUT_SPLITS:
        assert held_out[split] / total == pytest.approx(share, abs=0.02), split


@pytest.mark.parametrize(
    ("damage_type", "degree", "bucket"),
    [(NO_DAMAGE, "a", "none"), ("腐食", "b", "low"), ("腐食", "c", "low"), ("うき", "e", "high")],
)
def test_degree_bucket(damage_type: str, degree: str, bucket: str) -> None:
    assert degree_bucket(damage_type, degree) == bucket


def _candidates() -> list[EvalCandidate]:
    common = [
        EvalCandidate(f"c{i}", f"bridge{i % 3}", "腐食|low", severe=False) for i in range(300)
    ]
    other = [EvalCandidate(f"o{i}", "bridge9", "ひびわれ|high", severe=True) for i in range(80)]
    rare = [EvalCandidate(f"r{i}", "bridge0", "破断|high", severe=True) for i in range(5)]
    rare_mild = [EvalCandidate("m0", "bridge5", "亀裂|low", severe=False)]
    return common + other + rare + rare_mild


def test_eval_core_keeps_rare_severe_cases_and_caps_bridges() -> None:
    chosen = sample_eval_core(_candidates(), 60, SALT, bridge_cap=10, rare_max=5)
    by_kind = Counter(record_id[0] for record_id in chosen)
    # bridge0 holds the 5 rare severe cases plus 5 common ones; bridges 1, 2 and 9 hit the cap.
    assert by_kind == {"c": 25, "o": 10, "r": 5, "m": 1}
    assert chosen == sample_eval_core(_candidates(), 60, SALT, bridge_cap=10, rare_max=5)


def test_eval_core_fills_up_to_the_total() -> None:
    chosen = sample_eval_core(_candidates(), 200, SALT, bridge_cap=200)
    assert len(chosen) == 200


def test_eval_core_always_keeps_rare_severe_cases() -> None:
    assert set(sample_eval_core(_candidates(), 3, SALT)) == {f"r{i}" for i in range(5)}
