"""Damage taxonomy of the MLIT bridge periodic inspection manual, as used for labels and rewards.

Single source of truth for the OES 2027 study (docs/paper/oes2027_plan.md, R-1):

- the 26 damage types (codes 01-26) and their canonical names,
- the degree grades (a-e) each type can take, in ascending severity,
- the partial-credit families used by the type reward,
- which gold grades are severe and which predicted grades count as an under-call,
- candidate material-compatibility rules (hard or soft is decided from data later).

The valid-degree sets were reproduced from the 2024-25 Kanto records (about 20 exceptions in
roughly 103k typed rows). Everything here is pure data plus pure functions, so the module can be
imported by the reward plugin on the GPU nodes without any heavy dependency.
"""

import unicodedata
from dataclasses import dataclass
from enum import Enum

NO_DAMAGE = "損傷なし"
"""Canonical label for a photo whose record says there is no damage (NON)."""

NO_DAMAGE_DEGREE = "a"
"""A photo without damage always carries degree a (rule G2)."""

NO_DAMAGE_CODE = "98"
"""Code the MDB records use for "NON" (no damage on the photographed element)."""

OTHER_OPTIONAL_CODE = "99"
"""Code 99 "その他(任意)": degree a means no damage; any other degree drops the row."""

OTHER_OPTIONAL_NAME = "その他(任意)"
"""NFKC form of the code-99 name, for rows that carry the name instead of the code."""


class Material(str, Enum):
    """Coarse member material used by the material-compatibility rule (G3)."""

    STEEL = "鋼"
    CONCRETE = "コンクリート"
    OTHER = "その他"


class Family(str, Enum):
    """Partial-credit families: a prediction in the gold's family earns half the type reward."""

    CORROSION = "corrosion"
    STEEL_CRACK = "steel_crack"
    CONCRETE_CRACK = "concrete_crack"
    SPALLING = "spalling"
    WATER = "water"
    DEFORMATION = "deformation"
    SURFACE = "surface"
    BEARING = "bearing"
    OTHER = "other"
    LOOSENING = "loosening"
    SOUND = "sound"
    NONE = "none"


@dataclass(frozen=True)
class DamageTypeSpec:
    """One damage type of the manual.

    ``degrees`` lists the valid grades in ascending severity. ``severe_degrees`` are the gold
    grades whose miss is safety-relevant (empty for serviceability-only types), and
    ``undercall_degrees`` are the predicted grades of the same family that count as an
    under-call of such a severe gold grade.
    """

    code: str
    name: str
    degrees: tuple[str, ...]
    family: Family
    severe_degrees: frozenset[str] = frozenset()
    undercall_degrees: frozenset[str] = frozenset()
    materials: frozenset[Material] | None = None
    photo_observable: bool = True


_ABCDE = ("a", "b", "c", "d", "e")
_ACDE = ("a", "c", "d", "e")
_ACE = ("a", "c", "e")
_AE = ("a", "e")
_STEEL = frozenset({Material.STEEL})
_CONCRETE = frozenset({Material.CONCRETE})
_SEVERE_E = frozenset({"e"})
_UNDER_AC = frozenset({"a", "c"})
_UNDER_A = frozenset({"a"})

DAMAGE_TYPES: tuple[DamageTypeSpec, ...] = (
    DamageTypeSpec(
        "01",
        "腐食",
        _ABCDE,
        Family.CORROSION,
        frozenset({"d", "e"}),
        frozenset({"a", "b", "c"}),
        _STEEL,
    ),
    DamageTypeSpec(
        "02",
        "亀裂",
        _ACE,
        Family.STEEL_CRACK,
        frozenset({"c", "e"}),
        frozenset({"a"}),
        _STEEL,
    ),
    DamageTypeSpec("03", "ゆるみ・脱落", _ACE, Family.LOOSENING, _SEVERE_E, _UNDER_AC, _STEEL),
    DamageTypeSpec("04", "破断", _AE, Family.STEEL_CRACK, _SEVERE_E, _UNDER_A, _STEEL),
    DamageTypeSpec("05", "防食機能の劣化", _ACDE, Family.CORROSION, materials=_STEEL),
    DamageTypeSpec(
        "06",
        "ひびわれ",
        _ABCDE,
        Family.CONCRETE_CRACK,
        frozenset({"d", "e"}),
        frozenset({"a", "b"}),
        _CONCRETE,
    ),
    DamageTypeSpec(
        "07",
        "剥離・鉄筋露出",
        _ACDE,
        Family.SPALLING,
        frozenset({"d", "e"}),
        frozenset({"a", "c"}),
        _CONCRETE,
    ),
    DamageTypeSpec("08", "漏水・遊離石灰", _ACDE, Family.WATER, _SEVERE_E, _UNDER_AC, _CONCRETE),
    DamageTypeSpec("09", "抜け落ち", _AE, Family.SPALLING, _SEVERE_E, _UNDER_A),
    DamageTypeSpec("10", "補修・補強材の損傷", _ACE, Family.OTHER),
    DamageTypeSpec(
        "11",
        "床版ひびわれ",
        _ABCDE,
        Family.CONCRETE_CRACK,
        frozenset({"d", "e"}),
        frozenset({"a", "b"}),
        _CONCRETE,
    ),
    DamageTypeSpec("12", "うき", _AE, Family.SPALLING, _SEVERE_E, _UNDER_A, _CONCRETE),
    DamageTypeSpec("13", "遊間の異常", _ACE, Family.SURFACE),
    DamageTypeSpec("14", "路面の凹凸", _ACE, Family.SURFACE),
    DamageTypeSpec("15", "舗装の異常", _ACE, Family.SURFACE),
    DamageTypeSpec("16", "支承部の機能障害", _AE, Family.BEARING, _SEVERE_E, _UNDER_A),
    DamageTypeSpec("17", "その他", _AE, Family.OTHER),
    DamageTypeSpec("18", "定着部の異常", _ACE, Family.BEARING, _SEVERE_E, _UNDER_AC),
    DamageTypeSpec("19", "変色・劣化", _AE, Family.WATER),
    DamageTypeSpec("20", "漏水・滞水", _AE, Family.WATER),
    DamageTypeSpec("21", "異常な音・振動", _AE, Family.SOUND, photo_observable=False),
    DamageTypeSpec("22", "異常なたわみ", _AE, Family.DEFORMATION, _SEVERE_E, _UNDER_A),
    DamageTypeSpec("23", "変形・欠損", _ACE, Family.DEFORMATION, _SEVERE_E, _UNDER_AC),
    DamageTypeSpec("24", "土砂詰まり", _AE, Family.BEARING),
    DamageTypeSpec("25", "沈下・移動・傾斜", _AE, Family.DEFORMATION, _SEVERE_E, _UNDER_A),
    DamageTypeSpec("26", "洗掘", _ACE, Family.DEFORMATION, _SEVERE_E, _UNDER_AC),
)

_BY_NAME: dict[str, DamageTypeSpec] = {spec.name: spec for spec in DAMAGE_TYPES}
_BY_CODE: dict[str, DamageTypeSpec] = {spec.code: spec for spec in DAMAGE_TYPES}

# Spelling variants seen in records, applied after NFKC normalization.
_NAME_VARIANTS: dict[str, str] = {
    "ひび割れ": "ひびわれ",
    "床版ひび割れ": "床版ひびわれ",
    "はく離・鉄筋露出": "剥離・鉄筋露出",
    "剥離･鉄筋露出": "剥離・鉄筋露出",
    "浮き": "うき",
    "緩み・脱落": "ゆるみ・脱落",
    "損傷無し": NO_DAMAGE,
    "NON": NO_DAMAGE,
    "なし": NO_DAMAGE,
}

PHOTO_OBSERVABLE_TYPES: tuple[str, ...] = tuple(
    spec.name for spec in DAMAGE_TYPES if spec.photo_observable
)
"""Damage types a model may output (code 21 cannot be seen in a photo)."""

OUTPUT_TYPE_VOCABULARY: tuple[str, ...] = (*PHOTO_OBSERVABLE_TYPES, NO_DAMAGE)
"""Closed vocabulary of ``damage_type`` values a model output may contain."""


def normalize_text(value: str) -> str:
    """NFKC-normalize and strip whitespace (full-width spaces included)."""
    return unicodedata.normalize("NFKC", value).strip()


def spec_for(damage_type: str) -> DamageTypeSpec | None:
    """Return the spec of a canonical damage-type name, or None (also for NO_DAMAGE)."""
    return _BY_NAME.get(damage_type)


def canonical_type(value: str) -> str | None:
    """Map a code ("01", "1"; "98" is no damage) or a name variant to the canonical type name.

    Returns NO_DAMAGE for no-damage spellings and None for unknown values or code 99, which
    needs the degree to resolve (see ``resolve_record_type``).
    """
    text = normalize_text(value)
    if not text:
        return None
    if text.isdigit():
        code = text.zfill(2)
        if code == NO_DAMAGE_CODE:
            return NO_DAMAGE
        spec = _BY_CODE.get(code)
        return spec.name if spec is not None else None
    text = _NAME_VARIANTS.get(text, text)
    if text == NO_DAMAGE or text in _BY_NAME:
        return text
    return None


def resolve_record_type(code_or_name: str, degree: str) -> str | None:
    """Canonical type of an inspection record row, applying the dataset rules.

    - code 99 "その他(任意)": degree a means no damage, any other degree drops the row (None)
    - a typed row with degree a is a checked-and-negative finding: it becomes NO_DAMAGE
      (the caller flags it as a hard negative)
    - code 21 (not photo-observable) drops the row
    """
    text = normalize_text(code_or_name)
    grade = normalize_text(degree).lower()
    if text == OTHER_OPTIONAL_NAME or (text.isdigit() and text.zfill(2) == OTHER_OPTIONAL_CODE):
        return NO_DAMAGE if grade == NO_DAMAGE_DEGREE else None
    name = canonical_type(text)
    if name is None or name == NO_DAMAGE:
        return name
    spec = _BY_NAME[name]
    if not spec.photo_observable:
        return None
    if grade == NO_DAMAGE_DEGREE:
        return NO_DAMAGE
    return name


def is_valid_degree(damage_type: str, degree: str) -> bool:
    """Rules G1 and G2: the degree must be on the type's scale; no damage means degree a."""
    if damage_type == NO_DAMAGE:
        return degree == NO_DAMAGE_DEGREE
    spec = spec_for(damage_type)
    return spec is not None and degree in spec.degrees


def normalized_severity(damage_type: str, degree: str) -> float:
    """Position of the degree on the type's scale, in [0, 1] (no damage is 0).

    Raises ValueError for an invalid (type, degree) pair.
    """
    if damage_type == NO_DAMAGE:
        if degree != NO_DAMAGE_DEGREE:
            msg = f"no-damage records must have degree a, got {degree!r}"
            raise ValueError(msg)
        return 0.0
    spec = spec_for(damage_type)
    if spec is None or degree not in spec.degrees:
        msg = f"invalid (type, degree) pair: ({damage_type!r}, {degree!r})"
        raise ValueError(msg)
    return spec.degrees.index(degree) / (len(spec.degrees) - 1)


def family_of(damage_type: str) -> Family | None:
    """Family of a canonical type (Family.NONE for no damage, None if unknown)."""
    if damage_type == NO_DAMAGE:
        return Family.NONE
    spec = spec_for(damage_type)
    return spec.family if spec is not None else None


def same_family(type_a: str, type_b: str) -> bool:
    """Return True when both canonical types are known and belong to the same family."""
    family_a = family_of(type_a)
    return family_a is not None and family_a == family_of(type_b)


def is_severe(damage_type: str, degree: str) -> bool:
    """Return True when a gold (type, degree) is safety-relevant."""
    spec = spec_for(damage_type)
    return spec is not None and degree in spec.severe_degrees


def is_undercall(gold_type: str, gold_degree: str, pred_type: str, pred_degree: str) -> bool:
    """Severe under-call: the gold is severe and the prediction misses it.

    A miss is a prediction of no damage, a type outside the gold's family, or a grade in the
    gold type's under-call set (the gold type's grade scale is used for same-family types).
    Non-severe gold records never produce an under-call.
    """
    if not is_severe(gold_type, gold_degree):
        return False
    if pred_type == NO_DAMAGE or not same_family(gold_type, pred_type):
        return True
    spec = _BY_NAME[gold_type]
    return pred_degree in spec.undercall_degrees


def material_compatible(damage_type: str, material: Material) -> bool:
    """Candidate rule G3: steel-only and concrete-only types must match the member material.

    Types without a material restriction, and the OTHER material, are always compatible.
    """
    spec = spec_for(damage_type)
    if spec is None or spec.materials is None or material is Material.OTHER:
        return True
    return material in spec.materials
