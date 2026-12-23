"""Reward = metric: scoring one model completion against one gold inspection record.

The same function is the RL reward (``total``) and the per-record evaluation (the other fields of
``RecordScore``), so training and evaluation can never drift apart
(docs/paper/oes2027_plan.md, R-3 and R-4). Pure Python, no heavy imports.

Total reward (format gate first):

    format fails -> -1
    otherwise    -> w_type*R_type + w_deg*R_deg + w_safe*P_safe
                    + w_guide*R_guide + w_cons*R_cons + w_len*R_len

with P_safe in {-1, 0}; every other term lies in [0, 1], so a perfect answer scores 1.0.
"""

import json
from dataclasses import dataclass, field

from alg.core.inspection_record.consistency import ConsistencyContext, check_consistency
from alg.core.inspection_record.facts import NUMBER_PATTERN, extract_facts
from alg.core.inspection_record.guideline import RuleContext, check_rules
from alg.core.inspection_record.members import MemberClass
from alg.core.inspection_record.schema import (
    DEGREES,
    FormatError,
    ParsedOutput,
    Progression,
    Setting,
    parse_completion,
)
from alg.core.inspection_record.taxonomy import (
    NO_DAMAGE,
    Material,
    is_severe,
    is_undercall,
    is_valid_degree,
    normalize_text,
    normalized_severity,
    same_family,
)

FORMAT_FAILURE_REWARD = -1.0
FAMILY_PARTIAL_CREDIT = 0.5


@dataclass(frozen=True)
class RewardConfig:
    """Reward weights and settings. Length bounds are the train targets' p1 and p99."""

    w_type: float = 0.35
    w_deg: float = 0.35
    w_safe: float = 0.30
    w_guide: float = 0.10
    w_cons: float = 0.15
    w_len: float = 0.05
    lambda_under: float = 2.0
    lambda_over: float = 1.0
    # Gold records break each rule in < 0.5% of rows (2024-25 data), so all are hard.
    hard_rules: frozenset[str] = frozenset({"G1", "G2", "G3", "G4", "G5"})
    length_p1: int = 5  # the no-damage target "損傷なし。"
    length_p99: int = 46  # p99 of damage findings in the 2024-25 records
    strict_format: bool = True


@dataclass(frozen=True)
class GoldRecord:
    """What the scorer needs to know about the reference record and the model input."""

    damage_type: str
    degree: str
    secondary: tuple[str, ...] = ()
    member_class: MemberClass | None = None
    material: Material | None = None
    progression: Progression | None = None
    input_text: str = ""


def gold_to_json(gold: GoldRecord) -> str:
    """Serialize a gold record for a training-data column (read back by ``gold_from_json``)."""
    return json.dumps(
        {
            "damage_type": gold.damage_type,
            "degree": gold.degree,
            "secondary": list(gold.secondary),
            "member_class": gold.member_class.value if gold.member_class is not None else None,
            "material": gold.material.value if gold.material is not None else None,
            "progression": gold.progression.value if gold.progression is not None else None,
            "input_text": gold.input_text,
        },
        ensure_ascii=False,
    )


def gold_from_json(text: str) -> GoldRecord:
    """Inverse of ``gold_to_json``."""
    data = json.loads(text)
    return GoldRecord(
        damage_type=data["damage_type"],
        degree=data["degree"],
        secondary=tuple(data.get("secondary", ())),
        member_class=MemberClass(data["member_class"]) if data.get("member_class") else None,
        material=Material(data["material"]) if data.get("material") else None,
        progression=Progression(data["progression"]) if data.get("progression") else None,
        input_text=data.get("input_text", ""),
    )


@dataclass(frozen=True)
class RecordScore:
    """Per-record reward terms and evaluation facts."""

    total: float
    format_ok: bool
    format_error: FormatError | None = None
    r_type: float = 0.0
    r_deg: float = 0.0
    p_safe: float = 0.0
    r_guide: float = 0.0
    r_cons: float = 0.0
    r_len: float = 0.0
    type_exact: bool = False
    family_match: bool = False
    degree_exact: bool = False
    severe_gold: bool = False
    undercall: bool = False
    false_alarm: bool = False
    missed_damage: bool = False
    severity_error: float | None = None
    violations: tuple[str, ...] = ()
    checks: dict[str, bool] = field(default_factory=dict)
    pred_type: str | None = None
    pred_degree: str | None = None


def _severity(damage_type: str, degree: str) -> float:
    """Return the normalized severity; an off-scale grade falls back to its letter position."""
    if damage_type == NO_DAMAGE or not is_valid_degree(damage_type, degree):
        return DEGREES.index(degree) / (len(DEGREES) - 1)
    return normalized_severity(damage_type, degree)


def type_reward(gold_type: str, pred_type: str) -> float:
    """R_type: 1 for the exact type, 0.5 for the same family, else 0."""
    if pred_type == gold_type:
        return 1.0
    if NO_DAMAGE not in (gold_type, pred_type) and same_family(gold_type, pred_type):
        return FAMILY_PARTIAL_CREDIT
    return 0.0


def degree_reward(gold: GoldRecord, output: ParsedOutput, config: RewardConfig) -> float:
    """R_deg: asymmetric ordinal reward on normalized severity.

    Under-calling costs ``lambda_under`` per unit of severity, over-calling ``lambda_over``.
    A no-damage gold is severity 0, so a false alarm costs its predicted severity; a prediction
    outside the gold's family earns 0.
    """
    if gold.damage_type == NO_DAMAGE:
        if output.damage_type == NO_DAMAGE:
            return 1.0
        over = _severity(output.damage_type, output.degree)
        return max(0.0, 1.0 - config.lambda_over * over)
    if not same_family(gold.damage_type, output.damage_type):
        return 0.0
    delta = _severity(output.damage_type, output.degree) - _severity(gold.damage_type, gold.degree)
    penalty = config.lambda_under * max(0.0, -delta) + config.lambda_over * max(0.0, delta)
    return max(0.0, 1.0 - penalty)


def length_reward(finding: str, config: RewardConfig) -> float:
    """R_len: 1 inside [p1, p99] characters, linear to 0 at 0 and at 2*p99."""
    length = len(finding)
    if length < config.length_p1:
        return length / config.length_p1
    if length <= config.length_p99:
        return 1.0
    return max(0.0, 1.0 - (length - config.length_p99) / config.length_p99)


def score_record(
    completion: str,
    gold: GoldRecord,
    setting: Setting,
    config: RewardConfig | None = None,
) -> RecordScore:
    """Score one completion against one gold record (reward and evaluation facts)."""
    cfg = config or RewardConfig()
    parsed = parse_completion(completion, setting, strict=cfg.strict_format)
    if parsed.output is None:
        return RecordScore(
            total=FORMAT_FAILURE_REWARD,
            format_ok=False,
            format_error=parsed.error,
            severe_gold=is_severe(gold.damage_type, gold.degree),
        )
    output = parsed.output
    facts = extract_facts(output.finding)

    violations = check_rules(
        output, facts, RuleContext(material=gold.material, member_class=gold.member_class)
    )
    checks = check_consistency(
        output,
        facts,
        ConsistencyContext(
            member_class=gold.member_class,
            check_progression=setting in (Setting.PMR, Setting.PMRP),
            input_numbers=frozenset(NUMBER_PATTERN.findall(normalize_text(gold.input_text))),
        ),
    )

    r_type = type_reward(gold.damage_type, output.damage_type)
    r_deg = degree_reward(gold, output, cfg)
    undercall = is_undercall(gold.damage_type, gold.degree, output.damage_type, output.degree)
    p_safe = -1.0 if undercall else 0.0
    r_guide = 0.0 if set(violations) & cfg.hard_rules else 1.0
    r_cons = sum(checks.values()) / len(checks)
    r_len = length_reward(output.finding, cfg)
    total = (
        cfg.w_type * r_type
        + cfg.w_deg * r_deg
        + cfg.w_safe * p_safe
        + cfg.w_guide * r_guide
        + cfg.w_cons * r_cons
        + cfg.w_len * r_len
    )

    severity_error = None
    if gold.damage_type == NO_DAMAGE or same_family(gold.damage_type, output.damage_type):
        severity_error = _severity(output.damage_type, output.degree) - _severity(
            gold.damage_type, gold.degree
        )

    return RecordScore(
        total=total,
        format_ok=True,
        r_type=r_type,
        r_deg=r_deg,
        p_safe=p_safe,
        r_guide=r_guide,
        r_cons=r_cons,
        r_len=r_len,
        type_exact=output.damage_type == gold.damage_type,
        family_match=output.damage_type == gold.damage_type
        or same_family(gold.damage_type, output.damage_type),
        degree_exact=output.degree == gold.degree,
        severe_gold=is_severe(gold.damage_type, gold.degree),
        undercall=undercall,
        false_alarm=gold.damage_type == NO_DAMAGE and output.damage_type != NO_DAMAGE,
        missed_damage=gold.damage_type != NO_DAMAGE and output.damage_type == NO_DAMAGE,
        severity_error=severity_error,
        violations=tuple(violations),
        checks=checks,
        pred_type=output.damage_type,
        pred_degree=output.degree,
    )
