"""Rule-based extraction of atomic facts from a Japanese finding sentence.

Used by the text-label consistency checks of the reward (R_cons) and by the atomic-fact
evaluation (docs/paper/oes2027_plan.md, R-4 d). The term tables were calibrated on the gold
findings of the 2024-25 Kanto records (inspectors' notes vs the structured columns of the same
rows; see ``s_20261009_inspection_vlm_build.py``).

Matching is longest-first with masking, so "錆汁" is not also read as "錆", "床版ひびわれ" not as a
second "ひびわれ", and "抜け落ち" not as "抜け". On top of the plain term table:

- context rules: a generic damage word takes an extra meaning when the finding names its
  context, e.g. ひびわれ in a pavement finding is 舗装の異常, うき on a repair sheet is
  補修・補強材の損傷;
- negated mentions (遊離石灰は見られない, 漏水等の損傷は確認されなかった) are dropped;
- a term qualifying the main damage (遊離石灰を伴うひびわれ) is marked as accompanying;
- a member named as the source or the location of something (伸縮装置からの漏水, 橋脚上の支承)
  is not taken as the member the finding is about.
"""

import re
from dataclasses import dataclass

from alg.core.inspection_record.members import MEMBER_TERMS, MemberClass
from alg.core.inspection_record.schema import Progression
from alg.core.inspection_record.taxonomy import NO_DAMAGE, normalize_text

_CORROSION = ("腐食",)
_COATING = ("防食機能の劣化",)
_CRACK = ("ひびわれ", "床版ひびわれ")
_SPALLING = ("剥離・鉄筋露出",)
_LEAKAGE = ("漏水・遊離石灰", "漏水・滞水")
_REPAIR = ("補修・補強材の損傷",)
_DEFORMATION = ("変形・欠損",)
_SURFACE = ("路面の凹凸",)

# Surface term -> canonical damage types it can denote.
DAMAGE_TERMS: dict[str, tuple[str, ...]] = {
    "腐食": _CORROSION,
    "発錆": _CORROSION,
    "さび": _CORROSION,
    "サビ": _CORROSION,
    "錆": _CORROSION,
    "うき錆": _CORROSION,
    "孔食": _CORROSION,
    "減肉": _CORROSION,
    "板厚減少": _CORROSION,
    "腐食欠損": _CORROSION,
    "断面減少": _CORROSION,
    "錆汁": ("漏水・遊離石灰",),
    "亀裂": ("亀裂",),
    "き裂": ("亀裂",),
    "塗膜割れ": ("亀裂",),
    "塗膜われ": ("亀裂",),
    "塗膜の割れ": ("亀裂",),
    "ゆるみ": ("ゆるみ・脱落",),
    "緩み": ("ゆるみ・脱落",),
    "脱落": ("ゆるみ・脱落",),
    "欠落": ("ゆるみ・脱落",),
    "破断": ("破断",),
    "防食機能の劣化": _COATING,
    "塗装の劣化": _COATING,
    "塗膜の劣化": _COATING,
    "塗膜劣化": _COATING,
    "塗装劣化": _COATING,
    "塗膜剥離": _COATING,
    "塗膜の剥離": _COATING,
    "塗装剥離": _COATING,
    "塗装の剥離": _COATING,
    "塗膜のはがれ": _COATING,
    "塗膜の剥がれ": _COATING,
    "塗装のはがれ": _COATING,
    "塗装の剥がれ": _COATING,
    "塗膜の変色": _COATING,
    "塗装の変色": _COATING,
    "白亜化": _COATING,
    "チョーキング": _COATING,
    "変退色": (*_COATING, "変色・劣化"),
    "ひびわれ": _CRACK,
    "ひび割れ": _CRACK,
    "クラック": _CRACK,
    "床版ひびわれ": ("床版ひびわれ",),
    "剥離": _SPALLING,
    "はく離": _SPALLING,
    "鉄筋露出": _SPALLING,
    "鉄筋が露出": _SPALLING,
    "露筋": _SPALLING,
    "露出": _SPALLING,
    "剥落": _SPALLING,
    "はく落": _SPALLING,
    "剥がれ": _SPALLING,
    "はがれ": _SPALLING,
    "すりへり": _SPALLING,
    "すり減り": _SPALLING,
    "浸食": _SPALLING,
    "遊離石灰": ("漏水・遊離石灰",),
    "エフロレッセンス": ("漏水・遊離石灰",),
    "漏水": _LEAKAGE,
    "伝い水": _LEAKAGE,
    "滴り水": _LEAKAGE,
    "滞水": ("漏水・滞水",),
    "湛水": ("漏水・滞水",),
    "水たまり": ("漏水・滞水",),
    "抜け落ち": ("抜け落ち",),
    "補修・補強材の損傷": _REPAIR,
    "補修材の損傷": _REPAIR,
    "補強材の損傷": _REPAIR,
    "補修材の劣化": _REPAIR,
    "補強材の劣化": _REPAIR,
    "うき": ("うき",),
    "浮き": ("うき",),
    "遊間": ("遊間の異常",),
    "隙間": ("遊間の異常", *_SURFACE),
    "凹凸": _SURFACE,
    "段差": _SURFACE,
    "轍掘れ": (*_SURFACE, "舗装の異常"),
    "わだち": (*_SURFACE, "舗装の異常"),
    "ポットホール": ("舗装の異常",),
    "舗装の異常": ("舗装の異常",),
    "機能障害": ("支承部の機能障害",),
    "定着部の異常": ("定着部の異常",),
    "変色": ("変色・劣化",),
    "退色": ("変色・劣化",),
    "劣化": ("変色・劣化",),
    "たわみ": ("異常なたわみ",),
    "変形": _DEFORMATION,
    "欠損": _DEFORMATION,
    "破損": _DEFORMATION,
    "裂け": _DEFORMATION,
    "へこみ": _DEFORMATION,
    "凹み": _DEFORMATION,
    "曲がり": _DEFORMATION,
    "接触跡": _DEFORMATION,
    "土砂詰まり": ("土砂詰まり",),
    "土砂の堆積": ("土砂詰まり",),
    "堆積": ("土砂詰まり",),
    "沈下": ("沈下・移動・傾斜",),
    "傾斜": ("沈下・移動・傾斜",),
    "洗掘": ("洗掘",),
}


@dataclass(frozen=True)
class ContextRule:
    """Generic damage terms that also denote ``types`` when ``context`` occurs in the finding."""

    context: re.Pattern[str]
    terms: frozenset[str]
    types: tuple[str, ...]


_GENERIC_DEFECTS = frozenset(
    {"ひびわれ", "ひび割れ", "クラック", "剥離", "はく離", "うき", "浮き", "欠損", "変形", "破損"}
)
CONTEXT_RULES: tuple[ContextRule, ...] = (
    ContextRule(
        re.compile(r"舗装|路面|アスファルト"),
        _GENERIC_DEFECTS | {"凹凸", "段差", "隙間"},
        ("舗装の異常", *_SURFACE),
    ),
    ContextRule(
        re.compile(
            r"補修|補強|当て板|あて板|鋼板|炭素繊維|シート|被膜|被覆|塗装面|断面修復|剥落防止|FRP|樹脂"
        ),
        _GENERIC_DEFECTS
        | {"腐食", "錆", "さび", "サビ", "発錆", "劣化", "脱落", "破断", "亀裂", "露出", "剥落"}
        | {"剥がれ", "はがれ"},
        _REPAIR,
    ),
    ContextRule(
        re.compile(r"定着部|定着具|PC鋼材"),
        _GENERIC_DEFECTS | {"遊離石灰", "錆汁", "漏水", "腐食", "錆", "露出", "剥落"},
        ("定着部の異常",),
    ),
)
"""Context-dependent readings of generic damage words."""

UNNAMED_TYPES: frozenset[str] = frozenset({"その他"})
"""Types without surface terms: その他 covers whatever the manual does not name, so a finding is
taken to name it whatever it says."""

NO_DAMAGE_PHRASES: tuple[str, ...] = (
    "損傷なし",
    "損傷無し",
    "損傷はない",
    "損傷は無い",
    "損傷は見られない",
    "損傷は認められない",
    "損傷が見られない",
    "異常なし",
    "異常無し",
    "異常は見られない",
    "異常は認められない",
    "変状なし",
    "変状は見られない",
    "健全",
)

# Checked in this order: the first matching class wins.
PROGRESSION_PATTERNS: tuple[tuple[Progression, re.Pattern[str]], ...] = (
    (Progression.REPAIRED, re.compile(r"補修(され|済|により|後)|対策済")),
    (Progression.NEW, re.compile(r"新たに|新規|新しく")),
    (
        Progression.NO_CHANGE,
        re.compile(
            r"(進行|進展|変化)(は|が)(見られない|認められない|ない)"
            r"|(進行|進展)していない|変化なし|変わらない"
        ),
    ),
    (Progression.PROGRESSED, re.compile(r"進行|進展|拡大")),
)

PROGRESSION_RULES: tuple[tuple[Progression, re.Pattern[str]], ...] = (
    (Progression.PROGRESSED, re.compile(r"再劣化|再発")),
    (Progression.REPAIRED, PROGRESSION_PATTERNS[0][1]),
    (Progression.REPAIRED, re.compile(r"撤去済")),
    (Progression.NEW, PROGRESSION_PATTERNS[1][1]),
    (Progression.NEW, re.compile(r"前回(?:点検)?(?:で|に|の)?記録(?:なし|無し|がない)")),
    (Progression.NO_CHANGE, re.compile(r"(?:進行|進展|変化)\s*(?:なし|無し)")),
    (Progression.PROGRESSED, re.compile(r"(?:進行|進展)\s*(?:あり|有り)")),
    (Progression.NO_CHANGE, PROGRESSION_PATTERNS[2][1]),
    (Progression.PROGRESSED, PROGRESSION_PATTERNS[3][1]),
)
"""Ordered rules used for findings and memos: specific wording (再劣化, 進行無し) wins first."""

NUMBER_PATTERN = re.compile(r"\d+(?:\.\d+)?")

_NEGATED = re.compile(
    r"(?:等|など)?(?:の損傷)?(?:は|が|も)?"
    r"(?:見られ(?:ない|なかった|ず)|認められ(?:ない|なかった|ず)"
    r"|確認(?:され|でき)(?:ない|なかった|ず)|ない|無い|なし|無し)"
)
"""Read right after a damage term: the term is denied (遊離石灰は見られない)."""

_ACCOMPANYING = re.compile(r"(?:\([^)]*\))?(?:の(?:滲出|析出|発生|付着))?(?:を伴う|から|による)")
"""Read right after a damage term: the term only qualifies, sources or causes the main damage
(遊離石灰を伴うひびわれ, ひびわれから遊離石灰, 漏水による腐食)."""

_NOT_THE_SUBJECT = re.compile(r"から|上の|上に|上部の")
"""Read right after a member term: the member is a source or a location (伸縮装置からの漏水)."""


@dataclass(frozen=True)
class FindingFacts:
    """Atomic facts read from one finding.

    ``term_types`` (the types each damage term can denote in this finding) and ``accompanying``
    (whether the term only qualifies the main damage) are aligned with ``damage_terms``.
    """

    damage_terms: tuple[str, ...]
    damage_types: frozenset[str]
    member_classes: frozenset[MemberClass]
    says_no_damage: bool
    progression: Progression | None
    numbers: frozenset[str]
    term_types: tuple[frozenset[str], ...] = ()
    accompanying: tuple[bool, ...] = ()


def _matches(text: str, terms: list[str]) -> list[tuple[str, int]]:
    """Return (term, start) pairs found in ``text``, longest first, masking matched characters."""
    chars = list(text)
    found: list[tuple[str, int]] = []
    for term in sorted(terms, key=len, reverse=True):
        masked = "".join(chars)
        start = masked.find(term)
        while start >= 0:
            found.append((term, start))
            for index in range(start, start + len(term)):
                chars[index] = "\0"
            masked = "".join(chars)
            start = masked.find(term)
    return found


def _term_types(term: str, text: str) -> frozenset[str]:
    types = set(DAMAGE_TERMS[term])
    for rule in CONTEXT_RULES:
        if term in rule.terms and rule.context.search(text):
            types.update(rule.types)
    return frozenset(types)


def extract_facts(finding: str) -> FindingFacts:
    """Extract damage types, member classes, no-damage wording, progression and numbers."""
    text = normalize_text(finding)
    damage = [
        (term, start + len(term))
        for term, start in _matches(text, list(DAMAGE_TERMS))
        if not _NEGATED.match(text, start + len(term))
    ]
    term_types = tuple(_term_types(term, text) for term, _ in damage)
    members = [
        term
        for term, start in _matches(text, list(MEMBER_TERMS))
        if not _NOT_THE_SUBJECT.match(text, start + len(term))
    ]
    progression = next(
        (label for label, pattern in PROGRESSION_RULES if pattern.search(text)), None
    )
    return FindingFacts(
        damage_terms=tuple(term for term, _ in damage),
        damage_types=frozenset(t for types in term_types for t in types),
        member_classes=frozenset(MEMBER_TERMS[term] for term in members),
        says_no_damage=any(phrase in text for phrase in NO_DAMAGE_PHRASES),
        progression=progression,
        numbers=frozenset(NUMBER_PATTERN.findall(text)),
        term_types=term_types,
        accompanying=tuple(bool(_ACCOMPANYING.match(text, end)) for _, end in damage),
    )


def mentions_type(facts: FindingFacts, damage_type: str) -> bool:
    """Return True when the finding names the damage type (or says no damage for NO_DAMAGE).

    A type without surface terms (``UNNAMED_TYPES``) is always taken as named.
    """
    if damage_type == NO_DAMAGE:
        return facts.says_no_damage or not facts.damage_types
    return damage_type in UNNAMED_TYPES or damage_type in facts.damage_types
