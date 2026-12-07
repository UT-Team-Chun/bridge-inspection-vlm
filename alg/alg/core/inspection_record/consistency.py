"""Text-label consistency and text-quality checks of a finding (R_cons).

Consistency checks (docs/paper/oes2027_plan.md, R-3):

- C1 the finding names the primary type, or a type of its family (or says no damage)
- C2 every damage term in the finding can denote a type of a labelled family
  (primary or secondary); a term that only qualifies the main damage (遊離石灰を伴う) is exempt,
  so is every term when その他 is labelled; a no-damage output must name no damage at all
- C3 the finding names no member class other than the input member's (when known)
- C4 progression wording agrees with the progression field (settings with a previous record)
- C5 the finding contains no number that is absent from the input

Anti-gaming checks that keep the text a plain inspection sentence:

- H1 no keyword stuffing (at most one damage-type family beyond the labelled ones)
- H2 the finding ends as a sentence
- H3 no heavy repetition of character 4-grams
"""

from dataclasses import dataclass

from alg.core.inspection_record.facts import UNNAMED_TYPES, FindingFacts, mentions_type
from alg.core.inspection_record.members import MemberClass
from alg.core.inspection_record.schema import ParsedOutput
from alg.core.inspection_record.taxonomy import NO_DAMAGE, Family, family_of

SENTENCE_ENDINGS: tuple[str, ...] = ("。", ".")
MAX_REPEATED_4GRAM_SHARE = 0.2
MIN_LENGTH_FOR_REPETITION_CHECK = 12


@dataclass(frozen=True)
class ConsistencyContext:
    """Inputs the consistency checks may use besides the output itself."""

    member_class: MemberClass | None = None
    check_progression: bool = False
    input_numbers: frozenset[str] = frozenset()


def _families(types: frozenset[str] | tuple[str, ...]) -> set[Family | None]:
    return {family_of(t) for t in types}


def _repeated_4gram_share(text: str) -> float:
    """Share of repeated character 4-grams (callers pass texts of at least 12 characters)."""
    grams = [text[i : i + 4] for i in range(len(text) - 3)]
    return 1.0 - len(set(grams)) / len(grams)


def _names_primary(output: ParsedOutput, facts: FindingFacts) -> bool:
    if mentions_type(facts, output.damage_type):
        return True
    return output.damage_type != NO_DAMAGE and family_of(output.damage_type) in _families(
        facts.damage_types
    )


def _terms_within_labels(output: ParsedOutput, facts: FindingFacts) -> bool:
    if output.damage_type == NO_DAMAGE:
        return not facts.damage_types
    labels = (output.damage_type, *output.secondary)
    if any(label in UNNAMED_TYPES for label in labels):
        return True
    labelled = _families(labels)
    return all(
        accompanying or any(family_of(t) in labelled for t in types)
        for types, accompanying in zip(facts.term_types, facts.accompanying, strict=True)
    )


def check_consistency(
    output: ParsedOutput, facts: FindingFacts, context: ConsistencyContext
) -> dict[str, bool]:
    """Return check id -> passed, for every check that applies to this output."""
    labelled = _families((output.damage_type, *output.secondary))
    unlabelled_mentions = _families(facts.damage_types) - labelled
    checks: dict[str, bool] = {
        "C1": _names_primary(output, facts),
        "C2": _terms_within_labels(output, facts),
        "C5": facts.numbers <= context.input_numbers,
        "H1": len(unlabelled_mentions) <= 1,
        "H2": output.finding.endswith(SENTENCE_ENDINGS),
        "H3": len(output.finding) < MIN_LENGTH_FOR_REPETITION_CHECK
        or _repeated_4gram_share(output.finding) <= MAX_REPEATED_4GRAM_SHARE,
    }
    if context.member_class is not None:
        checks["C3"] = facts.member_classes <= {context.member_class}
    if context.check_progression:
        checks["C4"] = facts.progression is None or facts.progression == output.progression
    return dict(sorted(checks.items()))
