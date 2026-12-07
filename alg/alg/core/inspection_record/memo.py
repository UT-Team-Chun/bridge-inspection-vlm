"""Parsing of the inspectors' メモ (finding notes) and the gold findings built from them.

A dat016 note mixes, in a layout that differs by consultant (docs/paper/oes2027_plan.md, R-1 and
R-2 step 4):

- section markers for the current inspection (【今回点検(R6)記載内容】, R6年度記載内容:),
  earlier inspections (【R1年度記載内容】, 【前回点検(H31)記載内容】) and the change since then
  (【損傷進行状況】),
- code lines: circled damage code, optional name and pattern, degree and an optional revision
  (⑥ひびわれ-c(中小), ①(大小)-d, ⑫うき-e[400x200mm], ①腐食-d(大小)→b(小小)),
- element ids (Ss0101, Mg0104R, Sw16901~17101) and member headers,
- cross-references to other photos (写真525の近景, 前回写真-110),
- measurements ([W=0.2mm], 幅0.3mm,L=450mm, 200x550mm, パターン1) and notes (※...),
- progression wording (【進行なし】, 新規損傷, 前回点検時より損傷の進行は見られない。),
- the narrative sentences, which are what a gold finding keeps.

``parse_memo`` splits a note into these parts, ``build_finding_target`` turns them into the
observable-only gold finding, and ``classify_progression`` labels progression wording. Text is
NFKC-normalized with the circled numbers protected (NFKC would turn ⑥ into 6).
"""

import re
import unicodedata
from dataclasses import dataclass, field
from enum import Enum

from alg.core.inspection_record.facts import PROGRESSION_RULES
from alg.core.inspection_record.schema import Progression
from alg.core.inspection_record.taxonomy import NO_DAMAGE

NO_DAMAGE_FINDING = f"{NO_DAMAGE}。"
"""Gold finding of a photo without damage."""

CIRCLED_CODES: dict[str, str] = {chr(0x2460 + i): f"{i + 1:02d}" for i in range(20)} | {
    chr(0x3251 + i): f"{i + 21:02d}" for i in range(6)
}
"""Circled number of a code line -> damage code ("01".."26")."""

_PROTECT = str.maketrans({c: chr(0xE000 + i) for i, c in enumerate(CIRCLED_CODES)})
_RESTORE = str.maketrans({chr(0xE000 + i): c for i, c in enumerate(CIRCLED_CODES)})

_CIRCLED = "".join(CIRCLED_CODES)
_DASHES = r"\-\u2010\u2212\u30fc\u2015\u2500"
_CODE = re.compile(
    rf"(?P<circled>[{_CIRCLED}])\s*(?P<name>[^\s{_DASHES}()\[\]\d{_CIRCLED}]*)\s*"
    rf"(?:\([^)]*\)\s*)?[{_DASHES}]\s*(?P<degree>[a-eA-E])(?![A-Za-z])"
    rf"(?:\s*\([^)]*\))?(?:\s*[→⇒]\s*[{_DASHES}]?\s*(?P<revised>[a-eA-E])(?![A-Za-z]))?"
)
_ELEMENT_ID = re.compile(r"(?<![A-Za-z])[A-Z][a-z]\d{4,6}[A-Z]?(?![a-z])")
_CROSS_REFERENCE = re.compile(
    r"^(?P<previous>前回)?写真(?:番号)?\s*[-\u2010\u2212\u30fc:]?\s*(?P<number>\d+)\s*の?\s*"
    r"(?P<relation>近景|遠景|全景|近接|接写|拡大|別角度|計測状況|状況|詳細)?"
)
_SECTION = re.compile(
    r"^(?:【+(?P<bracketed>[^【】]{0,24}記載(?:内容)?)】|(?P<plain>[^【】:]{0,20}記載内容)\s*(?::|$))"
    r"\s*(?P<rest>.*)$"
)
_PROGRESS_SECTION = re.compile(
    r"^(?:【(?:損傷の?)?進行状況】|(?:損傷の?)?進行状況\s*(?::|$))\s*(?P<rest>.*)$"
)
_OTHER_SECTION = re.compile(r"^【第三者点検範囲】\s*(?P<rest>.*)$")
_YEAR = re.compile(r"(?P<western>(?:19|20)\d{2})|(?P<era>R|H|令和|平成)\s*(?P<year>\d{1,2}|元)")
_NO_DAMAGE_LINE = re.compile(
    r"^(?:損傷(?:なし|無し|は(?:見られ|認められ)ない)|健全|異常(?:なし|無し))"
)
_PROGRESSION_MARKER = re.compile(r"^(?:新規損傷|新規|(?:損傷の?)?進行(?:なし|無し|あり|有り))$")
_ADMIN = re.compile(r"変更し|見直し|要領改訂|要素番号|部材番号")
_PREDICATE = re.compile(
    r"見られ|みられ|認められ|確認(?:され|でき|した)|発生|生じ|して(?:いる|おり)|ている|ていた"
    r"|である|であり|あり|ある|ない|無い|状態|散見|点在"
)
_FRAGMENT_END = re.compile(r"[にのがをはでと、]$")
_JAPANESE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")
_BULLET = re.compile(r"^[・*\s]+")

_BRACKETS = re.compile(r"\[[^\]]*\]|<[^>]*>|\([^)]*\d[^)]*\)|\([大中小]{2}\)")
_UNIT = r"(?:mm|cm|m)"
_INLINE_MEASURE = re.compile(
    rf"(?:(?:最大)?(?:幅|W|w|L|長さ|深さ|段差|延長|間隔)\s*[=:]?\s*\d+(?:\.\d+)?\s*{_UNIT}?"
    rf"(?:\s*[~,、]\s*)?)+の?"
)
_DIMENSIONS = re.compile(
    rf"\d+(?:\.\d+)?\s*{_UNIT}?(?:\s*[x\u00d7*]\s*\d+(?:\.\d+)?\s*{_UNIT}?)+(?:程度)?の?"
)
_WIDTH = re.compile(rf"\d+(?:\.\d+)?\s*{_UNIT}\s*(?:の|[,、])")
_LABEL = r"(?:[A-Z]{1,3}\d+|[A-Z][a-z]\d{1,3})+[A-Z]?"
_LOCATION_LABEL = re.compile(
    rf"(?<![A-Za-z0-9]){_LABEL}(?:[-~](?:{_LABEL}|\d+))*(?:間|側(?!壁))?の?"
)
"""Support, girder and member labels (A1, P9L, A2G25, St6, G1-G2間, P8側の): not visible."""

_PROGRESSION_RULES = PROGRESSION_RULES


class Section(str, Enum):
    """Part of a note a line belongs to."""

    CURRENT = "current"
    PREVIOUS = "previous"
    PROGRESS = "progress"
    OTHER = "other"


@dataclass(frozen=True)
class CodeLine:
    """One code line: damage code, written name, degree in force and the revised-from degree."""

    code: str
    name: str
    degree: str
    previous_degree: str | None = None


@dataclass(frozen=True)
class CrossReference:
    """A reference to another photo, e.g. 写真525の近景 or 前回写真-110."""

    photo_number: int
    relation: str
    previous_cycle: bool


@dataclass(frozen=True)
class ParsedMemo:
    """A note split into its parts. Narrative and lists cover the current inspection only."""

    narrative: tuple[str, ...] = ()
    code_lines: tuple[CodeLine, ...] = ()
    element_ids: tuple[str, ...] = ()
    headers: tuple[str, ...] = ()
    cross_references: tuple[CrossReference, ...] = ()
    measurements: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    progression_statements: tuple[str, ...] = ()
    previous_text: str = ""
    says_no_damage: bool = False
    has_sections: bool = False


@dataclass
class _Builder:
    narrative: list[str] = field(default_factory=list)
    code_lines: list[CodeLine] = field(default_factory=list)
    element_ids: list[str] = field(default_factory=list)
    headers: list[str] = field(default_factory=list)
    cross_references: list[CrossReference] = field(default_factory=list)
    measurements: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    progression: list[str] = field(default_factory=list)
    previous: list[str] = field(default_factory=list)
    says_no_damage: bool = False
    pending: str = ""

    def flush(self) -> None:
        """Split the collected narrative text into sentences and sort them."""
        text, self.pending = self.pending, ""
        for piece in re.split(r"(?<=。)", text):
            sentence = piece.strip()
            if not sentence:
                continue
            if _ADMIN.search(sentence):
                self.notes.append(sentence)
            elif "前回" in sentence or classify_progression(sentence) is not None:
                self.progression.append(sentence)
            else:
                self.narrative.append(sentence)


def normalize_memo(text: str) -> str:
    """NFKC-normalize a note, keeping the circled code numbers."""
    return unicodedata.normalize("NFKC", text.translate(_PROTECT)).translate(_RESTORE)


def _section_year(text: str) -> int | None:
    """Western year of a section marker (2019年度, R1, H31, 令和元年), or None."""
    match = _YEAR.search(text)
    if match is None:
        return None
    if match["western"]:
        return int(match["western"])
    year = 1 if match["year"] == "元" else int(match["year"])
    return (2018 if match["era"] in {"R", "令和"} else 1988) + year


def _section_of(marker: str, reference_year: int | None) -> Section:
    if "今回" in marker:
        return Section.CURRENT
    if "前回" in marker:
        return Section.PREVIOUS
    year = _section_year(marker)
    if year is None or reference_year is None or year >= reference_year - 1:
        return Section.CURRENT
    return Section.PREVIOUS


def _split_marker(line: str, reference_year: int | None) -> tuple[Section, str] | None:
    """Return (section, rest of the line) when the line starts with a section marker."""
    match = _SECTION.match(line)
    if match is not None:
        marker = match["bracketed"] or match["plain"]
        return _section_of(marker, reference_year), match["rest"].strip()
    match = _PROGRESS_SECTION.match(line)
    if match is not None:
        return Section.PROGRESS, match["rest"].strip()
    match = _OTHER_SECTION.match(line)
    if match is not None:
        return Section.OTHER, match["rest"].strip()
    return None


def _code_lines(line: str) -> list[CodeLine]:
    found = []
    for match in _CODE.finditer(line):
        degree = match["degree"].lower()
        revised = match["revised"]
        found.append(
            CodeLine(
                code=CIRCLED_CODES[match["circled"]],
                name=match["name"],
                degree=revised.lower() if revised else degree,
                previous_degree=degree if revised else None,
            )
        )
    return found


def _is_narrative(text: str) -> bool:
    return bool(_JAPANESE.search(text)) and (text.endswith("。") or bool(_PREDICATE.search(text)))


class _LineKind(Enum):
    NARRATIVE = "narrative"
    NO_DAMAGE = "no_damage"
    PROGRESSION = "progression"
    NOTE = "note"
    MEASUREMENT = "measurement"
    HEADER = "header"


def _line_kind(line: str) -> _LineKind:  # noqa: PLR0911
    """Kind of a current-section line that holds no code line and no cross-reference."""
    if _NO_DAMAGE_LINE.match(line):
        return _LineKind.NO_DAMAGE
    if _PROGRESSION_MARKER.match(line):
        return _LineKind.PROGRESSION
    if line.startswith("※"):
        return _LineKind.NOTE
    if line.startswith("【"):
        if classify_progression(line) is not None:
            return _LineKind.PROGRESSION
        return _LineKind.HEADER
    if _ELEMENT_ID.search(line) and not _is_narrative(line):
        return _LineKind.HEADER
    if _is_narrative(line) or (_JAPANESE.search(line) and _FRAGMENT_END.search(line)):
        return _LineKind.NARRATIVE
    if re.search(r"\d|パターン|分類", line):
        return _LineKind.MEASUREMENT
    return _LineKind.HEADER


def _take_code_lines(builder: _Builder, line: str) -> str | None:
    """Collect the code lines of a line; return what is left to classify, or None."""
    codes = _code_lines(line)
    if not codes:
        return line
    builder.code_lines.extend(codes)
    rest = _CODE.sub("", line).strip()
    if not _is_narrative(rest) or _ELEMENT_ID.search(rest):
        builder.flush()
        return None
    return rest


def _add_current_line(builder: _Builder, raw_line: str) -> None:
    """Sort one non-empty line of the current section into the builder."""
    line = _take_code_lines(builder, raw_line)
    if line is None:
        return
    builder.element_ids.extend(_ELEMENT_ID.findall(line))
    cross = _CROSS_REFERENCE.match(line)
    if cross is not None:
        builder.flush()
        builder.cross_references.append(
            CrossReference(
                photo_number=int(cross["number"]),
                relation=cross["relation"] or "",
                previous_cycle=cross["previous"] is not None,
            )
        )
        return
    kind = _line_kind(line)
    if kind is _LineKind.NARRATIVE:
        builder.pending += line
        if line.endswith("。"):
            builder.flush()
        return
    builder.flush()
    if kind is _LineKind.NO_DAMAGE:
        builder.says_no_damage = True
    elif kind is _LineKind.PROGRESSION:
        builder.progression.append(line)
    elif kind is _LineKind.NOTE:
        builder.notes.append(line)
        if classify_progression(line) is not None:
            builder.progression.append(line)
    elif kind is _LineKind.MEASUREMENT:
        builder.measurements.append(line)
    else:
        builder.headers.append(line)


def _add_line(builder: _Builder, section: Section, line: str) -> None:
    if section is Section.CURRENT:
        _add_current_line(builder, line)
    elif section is Section.PREVIOUS:
        builder.previous.append(line)
    elif section is Section.PROGRESS:
        builder.progression.append(line)
    else:
        builder.notes.append(line)


def _marker_year(line: str) -> int | None:
    match = _SECTION.match(line)
    return _section_year(match["bracketed"] or match["plain"]) if match else None


def parse_memo(memo: str, *, current_year: int | None = None) -> ParsedMemo:
    """Split a note into its parts.

    ``current_year`` (Western calendar) decides which dated section is the current one; without
    it the latest year written in the note is taken. A dated section counts as current when its
    year is at most one year before the reference (fiscal years straddle calendar years).
    """
    lines = [_BULLET.sub("", line).strip() for line in normalize_memo(memo).splitlines()]
    years = [year for year in map(_marker_year, lines) if year is not None]
    reference_year = current_year if current_year is not None else max(years, default=None)

    builder = _Builder()
    section = Section.CURRENT
    has_sections = False
    for raw_line in lines:
        line = raw_line
        marker = _split_marker(line, reference_year)
        if marker is not None:
            builder.flush()
            section, line = marker
            has_sections = True
        if not line:
            builder.flush()
            continue
        _add_line(builder, section, line)
    builder.flush()
    return ParsedMemo(
        narrative=tuple(builder.narrative),
        code_lines=tuple(builder.code_lines),
        element_ids=tuple(builder.element_ids),
        headers=tuple(builder.headers),
        cross_references=tuple(builder.cross_references),
        measurements=tuple(builder.measurements),
        notes=tuple(builder.notes),
        progression_statements=tuple(builder.progression),
        previous_text="\n".join(builder.previous),
        says_no_damage=builder.says_no_damage,
        has_sections=has_sections,
    )


def observable_text(sentence: str) -> str:
    """Remove what a photo cannot show from a narrative sentence.

    Measurements, bracketed annotations, element ids and support or girder labels (A1, P9L,
    G1-G2間) are removed; the observation itself stays.
    """
    text = _BRACKETS.sub("", sentence)
    for pattern in (_INLINE_MEASURE, _DIMENSIONS, _WIDTH, _ELEMENT_ID, _LOCATION_LABEL):
        text = pattern.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"、\s*(?=[、。])", "", text)
    return re.sub(r"^[、\s]+", "", text)


def build_finding_target(
    parsed: ParsedMemo,
    *,
    no_damage: bool,
    inherited: str | None = None,
) -> str | None:
    """Return the observable-only gold finding, or None when the note has no usable narrative.

    A photo without damage gets ``NO_DAMAGE_FINDING``. Otherwise the current narrative is kept
    with measurements, ids and progression sentences removed. ``inherited`` (the finding of a
    cross-referenced photo of the same member and type, chosen by the caller) is used when the
    note itself has no narrative.
    """
    if no_damage:
        return NO_DAMAGE_FINDING
    sentences = [s for s in (observable_text(x) for x in parsed.narrative) if s]
    if sentences:
        return "".join(s if s.endswith("。") else f"{s}。" for s in sentences)
    return inherited


def classify_progression(text: str) -> Progression | None:
    """Label progression wording (new, progressed, no change, repaired), or None."""
    normalized = normalize_memo(text)
    for label, pattern in _PROGRESSION_RULES:
        if pattern.search(normalized):
            return label
    return None
