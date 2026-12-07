"""Tests for the MLIT damage taxonomy (valid degrees, families, under-calls)."""

import pytest

from alg.core.inspection_record.taxonomy import (
    DAMAGE_TYPES,
    NO_DAMAGE,
    OUTPUT_TYPE_VOCABULARY,
    PHOTO_OBSERVABLE_TYPES,
    Family,
    Material,
    canonical_type,
    family_of,
    is_severe,
    is_undercall,
    is_valid_degree,
    material_compatible,
    normalized_severity,
    resolve_record_type,
    same_family,
    spec_for,
)

# --- table invariants ---


def test_there_are_26_types_with_codes_01_to_26() -> None:
    assert [spec.code for spec in DAMAGE_TYPES] == [f"{i:02d}" for i in range(1, 27)]


def test_every_type_scale_is_an_ascending_subset_of_a_to_e() -> None:
    for spec in DAMAGE_TYPES:
        assert spec.degrees[0] == "a"
        assert list(spec.degrees) == sorted(spec.degrees)
        assert set(spec.degrees) <= {"a", "b", "c", "d", "e"}


def test_severe_and_undercall_grades_lie_on_the_type_scale() -> None:
    for spec in DAMAGE_TYPES:
        assert spec.severe_degrees <= set(spec.degrees)
        assert spec.undercall_degrees <= set(spec.degrees)
        assert not spec.severe_degrees & spec.undercall_degrees


def test_output_vocabulary_excludes_sound_and_includes_no_damage() -> None:
    assert "異常な音・振動" not in PHOTO_OBSERVABLE_TYPES
    assert NO_DAMAGE in OUTPUT_TYPE_VOCABULARY
    assert len(OUTPUT_TYPE_VOCABULARY) == 26


# --- canonical_type ---


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("01", "腐食"),
        ("1", "腐食"),
        (" 26 ", "洗掘"),
        ("ひび割れ", "ひびわれ"),
        ("床版ひび割れ", "床版ひびわれ"),
        ("はく離・鉄筋露出", "剥離・鉄筋露出"),
        ("剥離･鉄筋露出", "剥離・鉄筋露出"),
        ("浮き", "うき"),
        ("NON", NO_DAMAGE),
        ("98", NO_DAMAGE),
        ("損傷なし", NO_DAMAGE),
        ("漏水・遊離石灰", "漏水・遊離石灰"),
    ],
)
def test_canonical_type_maps_codes_and_variants(value: str, expected: str) -> None:
    assert canonical_type(value) == expected


@pytest.mark.parametrize("value", ["", "  ", "27", "99", "錆び", "その他（任意）"])  # noqa: RUF001 (full-width input on purpose)
def test_canonical_type_returns_none_for_unknown_or_unresolved(value: str) -> None:
    assert canonical_type(value) is None


# --- resolve_record_type ---


@pytest.mark.parametrize(
    ("code_or_name", "degree", "expected"),
    [
        ("99", "a", NO_DAMAGE),
        ("99", "c", None),
        ("その他（任意）", "a", NO_DAMAGE),  # noqa: RUF001 (full-width input on purpose)
        ("その他（任意）", "e", None),  # noqa: RUF001 (full-width input on purpose)
        ("02", "a", NO_DAMAGE),
        ("21", "e", None),
        ("01", "d", "腐食"),
        ("ひび割れ", "C", "ひびわれ"),
        ("NON", "a", NO_DAMAGE),
        ("錆び", "d", None),
    ],
)
def test_resolve_record_type_applies_dataset_rules(
    code_or_name: str, degree: str, expected: str | None
) -> None:
    assert resolve_record_type(code_or_name, degree) == expected


# --- validity and severity ---


@pytest.mark.parametrize(
    ("damage_type", "degree", "expected"),
    [
        ("腐食", "b", True),
        ("亀裂", "b", False),
        ("うき", "c", False),
        (NO_DAMAGE, "a", True),
        (NO_DAMAGE, "c", False),
        ("錆び", "a", False),
    ],
)
def test_is_valid_degree(damage_type: str, degree: str, expected: bool) -> None:
    assert is_valid_degree(damage_type, degree) is expected


@pytest.mark.parametrize(
    ("damage_type", "degree", "expected"),
    [
        ("腐食", "a", 0.0),
        ("腐食", "c", 0.5),
        ("腐食", "e", 1.0),
        ("亀裂", "c", 0.5),
        ("剥離・鉄筋露出", "c", 1 / 3),
        ("うき", "e", 1.0),
        (NO_DAMAGE, "a", 0.0),
    ],
)
def test_normalized_severity(damage_type: str, degree: str, expected: float) -> None:
    assert normalized_severity(damage_type, degree) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("damage_type", "degree"), [(NO_DAMAGE, "c"), ("亀裂", "b"), ("錆び", "a")]
)
def test_normalized_severity_rejects_invalid_pairs(damage_type: str, degree: str) -> None:
    with pytest.raises(ValueError, match=r"must have degree a|invalid"):
        normalized_severity(damage_type, degree)


# --- families ---


def test_family_lookup() -> None:
    assert family_of("腐食") is Family.CORROSION
    assert family_of(NO_DAMAGE) is Family.NONE
    assert family_of("錆び") is None


def test_same_family() -> None:
    assert same_family("腐食", "防食機能の劣化")
    assert same_family("ひびわれ", "床版ひびわれ")
    assert not same_family("腐食", "ひびわれ")
    assert not same_family("錆び", "錆び")


# --- severe and under-call ---


@pytest.mark.parametrize(
    ("damage_type", "degree", "expected"),
    [
        ("腐食", "d", True),
        ("腐食", "c", False),
        ("亀裂", "c", True),
        ("防食機能の劣化", "e", False),
        ("錆び", "e", False),
    ],
)
def test_is_severe(damage_type: str, degree: str, expected: bool) -> None:
    assert is_severe(damage_type, degree) is expected


@pytest.mark.parametrize(
    ("gold", "pred", "expected"),
    [
        (("腐食", "d"), (NO_DAMAGE, "a"), True),
        (("腐食", "d"), ("ひびわれ", "e"), True),
        (("腐食", "d"), ("腐食", "c"), True),
        (("腐食", "d"), ("腐食", "d"), False),
        (("腐食", "d"), ("防食機能の劣化", "e"), False),
        (("腐食", "b"), (NO_DAMAGE, "a"), False),
        (("ひびわれ", "d"), ("ひびわれ", "c"), False),
        (("ひびわれ", "d"), ("床版ひびわれ", "b"), True),
        (("剥離・鉄筋露出", "d"), ("剥離・鉄筋露出", "c"), True),
        (("うき", "e"), ("剥離・鉄筋露出", "e"), False),
    ],
)
def test_is_undercall(gold: tuple[str, str], pred: tuple[str, str], expected: bool) -> None:
    assert is_undercall(*gold, *pred) is expected


# --- material compatibility (candidate rule G3) ---


@pytest.mark.parametrize(
    ("damage_type", "material", "expected"),
    [
        ("腐食", Material.STEEL, True),
        ("腐食", Material.CONCRETE, False),
        ("ひびわれ", Material.STEEL, False),
        ("遊間の異常", Material.CONCRETE, True),
        ("腐食", Material.OTHER, True),
        (NO_DAMAGE, Material.STEEL, True),
    ],
)
def test_material_compatible(damage_type: str, material: Material, expected: bool) -> None:
    assert material_compatible(damage_type, material) is expected


def test_spec_for_returns_none_for_no_damage() -> None:
    assert spec_for(NO_DAMAGE) is None
    spec = spec_for("洗掘")
    assert spec is not None
    assert spec.code == "26"
