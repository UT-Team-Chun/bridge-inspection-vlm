"""Output contract of the inspection-record model and its parser (the format gate).

The model answers with one JSON object whose keys depend on the input setting
(docs/paper/oes2027_plan.md, R-1). ``parse_completion`` is shared by the RL reward (strict mode:
exact keys in the fixed order, nothing outside the object) and by evaluation of baselines
(lenient mode: the outermost ``{...}`` is extracted and key order is not enforced).
"""

import json
from dataclasses import dataclass
from enum import Enum

from alg.core.inspection_record.taxonomy import NO_DAMAGE, OUTPUT_TYPE_VOCABULARY

DEGREES: tuple[str, ...] = ("a", "b", "c", "d", "e")
MAX_SECONDARY = 2


class Setting(str, Enum):
    """Input setting of a row.

    Photo only, + member, + previous record, + previous photo; PMV: two photographs of one damage
    taken at one inspection, + member.
    """

    P = "P"
    PM = "PM"
    PMR = "PMR"
    PMRP = "PMRP"
    PMV = "PMV"


class Progression(str, Enum):
    """Change since the previous inspection (settings with a previous record only)."""

    NEW = "new"
    PROGRESSED = "progressed"
    NO_CHANGE = "no_change"
    REPAIRED = "repaired"


OUTPUT_KEYS: dict[Setting, tuple[str, ...]] = {
    Setting.P: ("finding", "member", "damage_type", "degree", "secondary"),
    Setting.PM: ("finding", "damage_type", "degree", "secondary"),
    Setting.PMR: ("finding", "damage_type", "degree", "secondary", "progression"),
    Setting.PMRP: ("finding", "damage_type", "degree", "secondary", "progression"),
    Setting.PMV: ("finding", "damage_type", "degree", "secondary"),
}
"""Required keys per setting, in the order the model must write them (finding first)."""


class FormatError(str, Enum):
    """Why a completion failed the format gate."""

    NOT_JSON = "not_json"
    EXTRA_TEXT = "extra_text"
    NOT_OBJECT = "not_object"
    MISSING_KEY = "missing_key"
    EXTRA_KEY = "extra_key"
    KEY_ORDER = "key_order"
    EMPTY_FINDING = "empty_finding"
    BAD_TYPE = "bad_type"
    BAD_DEGREE = "bad_degree"
    BAD_SECONDARY = "bad_secondary"
    BAD_MEMBER = "bad_member"
    BAD_PROGRESSION = "bad_progression"


@dataclass(frozen=True)
class ParsedOutput:
    """A completion that passed the format gate. Values are canonical."""

    finding: str
    damage_type: str
    degree: str
    secondary: tuple[str, ...]
    member: str | None = None
    progression: Progression | None = None


@dataclass(frozen=True)
class ParseResult:
    """Either a parsed output or the first format error found."""

    output: ParsedOutput | None
    error: FormatError | None = None

    @property
    def ok(self) -> bool:
        return self.output is not None


def _fail(error: FormatError) -> ParseResult:
    return ParseResult(output=None, error=error)


def _load_object(text: str, *, strict: bool) -> tuple[object, FormatError | None]:
    body = text.strip()
    if not strict:
        start, end = body.find("{"), body.rfind("}")
        if start < 0 or end <= start:
            return None, FormatError.NOT_JSON
        body = body[start : end + 1]
    try:
        value, end_index = json.JSONDecoder().raw_decode(body)
    except json.JSONDecodeError:
        return None, FormatError.NOT_JSON
    if body[end_index:].strip():
        return None, FormatError.EXTRA_TEXT
    return value, None


def _check_keys(keys: list[str], setting: Setting, *, strict: bool) -> FormatError | None:
    expected = OUTPUT_KEYS[setting]
    if any(key not in keys for key in expected):
        return FormatError.MISSING_KEY
    if any(key not in expected for key in keys):
        return FormatError.EXTRA_KEY
    if strict and tuple(keys) != expected:
        return FormatError.KEY_ORDER
    return None


def _parse_secondary(value: object, primary: str) -> tuple[str, ...] | None:
    if not isinstance(value, list) or len(value) > MAX_SECONDARY:
        return None
    allowed = set(OUTPUT_TYPE_VOCABULARY) - {NO_DAMAGE, primary}
    if not all(isinstance(item, str) and item in allowed for item in value):
        return None
    if len(set(value)) != len(value):
        return None
    return tuple(value)


def _validate_core(value: dict[str, object]) -> FormatError | None:
    finding = value["finding"]
    if not isinstance(finding, str) or not finding.strip():
        return FormatError.EMPTY_FINDING
    if value["damage_type"] not in OUTPUT_TYPE_VOCABULARY:
        return FormatError.BAD_TYPE
    if value["degree"] not in DEGREES:
        return FormatError.BAD_DEGREE
    return None


def _parse_member(
    value: dict[str, object], member_vocabulary: frozenset[str] | None
) -> tuple[str | None, FormatError | None]:
    if "member" not in value:
        return None, None
    member = value["member"]
    if not isinstance(member, str) or not member.strip():
        return None, FormatError.BAD_MEMBER
    if member_vocabulary is not None and member not in member_vocabulary:
        return None, FormatError.BAD_MEMBER
    return member, None


def _parse_progression(value: dict[str, object]) -> tuple[Progression | None, FormatError | None]:
    if "progression" not in value:
        return None, None
    try:
        return Progression(value["progression"]), None
    except ValueError:
        return None, FormatError.BAD_PROGRESSION


def parse_completion(
    text: str,
    setting: Setting,
    *,
    strict: bool = True,
    member_vocabulary: frozenset[str] | None = None,
) -> ParseResult:
    """Parse a model completion into canonical values, or report the first format error.

    Strict mode is the RL format gate: the completion must be exactly one JSON object (only
    surrounding whitespace allowed) with exactly the setting's keys in the fixed order.
    Lenient mode is for evaluating baselines that wrap the object in prose or code fences.
    ``member_vocabulary`` restricts the ``member`` value in the photo-only setting.
    """
    value, error = _load_object(text, strict=strict)
    if error is None and not isinstance(value, dict):
        error = FormatError.NOT_OBJECT
    if error is not None or not isinstance(value, dict):
        return _fail(error or FormatError.NOT_OBJECT)
    error = _check_keys(list(value), setting, strict=strict) or _validate_core(value)
    if error is not None:
        return _fail(error)
    secondary = _parse_secondary(value["secondary"], str(value["damage_type"]))
    if secondary is None:
        return _fail(FormatError.BAD_SECONDARY)
    member, member_error = _parse_member(value, member_vocabulary)
    progression, progression_error = _parse_progression(value)
    if member_error is not None or progression_error is not None:
        return _fail(member_error or progression_error or FormatError.BAD_MEMBER)
    return ParseResult(
        output=ParsedOutput(
            finding=str(value["finding"]).strip(),
            damage_type=str(value["damage_type"]),
            degree=str(value["degree"]),
            secondary=secondary,
            member=member,
            progression=progression,
        )
    )


def render_output(output: ParsedOutput, setting: Setting) -> str:
    """Serialize an output in the canonical key order (used to build SFT targets)."""
    fields: dict[str, object] = {
        "finding": output.finding,
        "member": output.member,
        "damage_type": output.damage_type,
        "degree": output.degree,
        "secondary": list(output.secondary),
        "progression": output.progression.value if output.progression is not None else None,
    }
    ordered = {key: fields[key] for key in OUTPUT_KEYS[setting]}
    return json.dumps(ordered, ensure_ascii=False)
