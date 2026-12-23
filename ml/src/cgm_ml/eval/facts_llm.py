"""LLM fact extractor and its validation against the inspectors' own records (R-4 (d)).

    python -m cgm_ml.eval.facts_llm --items val/rows.jsonl --base-url URL --model NAME \
        --cache DIR --out facts_llm_validation.json [--n 2000]

The second of the two fact extractors. The first, ``alg.core.inspection_record.facts``, is rule
based and part of the reward; this one is not, so it can also watch the reward for Goodhart
effects. It reads a finding and returns, as JSON, only what the text states: the members, the
damage types present (canonical vocabulary), the progression and the numbers. Text only, through
the judge's cached client.

Validation uses the inspectors' records: each gold finding comes with its row's own labels.

* type precision: extracted types of a labelled family (primary or secondary);
* type recall: the primary type extracted (a finding about no damage: nothing extracted);
* member precision: extracted member classes equal to the input member's class;
* member recall: the input member's class extracted, over the findings that name a member;
* progression accuracy over the rows whose progression comes from the inspector's note.

The rule-based extractor is scored the same way on the same rows (a term counts as correct when
any type it can denote is of a labelled family, as in C2). A fact type is used in the paper only
if its precision is >= 0.95 and its recall >= 0.90 (pre-registration §6).
"""

import argparse
import json
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from alg.core.inspection_record.facts import extract_facts
from alg.core.inspection_record.members import MEMBER_TERMS, MemberClass, member_class_of
from alg.core.inspection_record.schema import Progression, Setting, parse_completion
from alg.core.inspection_record.scoring import gold_from_json
from alg.core.inspection_record.taxonomy import (
    NO_DAMAGE,
    PHOTO_OBSERVABLE_TYPES,
    canonical_type,
    family_of,
)
from cgm_ml.eval.judge import (
    BudgetReached,
    Judge,
    JudgeCache,
    JudgeParseError,
    QuotaExhausted,
    add_api_arguments,
    config_from,
    json_object,
    run_parallel,
    spend,
)
from cgm_ml.eval.judge_meta import reference_text, wilson

FACTS_PROMPT_VERSION = "facts-v1-20261009"
PRECISION_MIN = 0.95
RECALL_MIN = 0.90
SYSTEM_PROMPT = (
    "あなたは橋梁点検の所見文から事実を抜き出す係です。"
    "書かれていることだけを抜き出し、推測で補わないでください。"
)


def facts_messages(finding: str) -> list[dict[str, str]]:
    vocabulary = "、".join(PHOTO_OBSERVABLE_TYPES)
    user = "\n".join(
        [
            "## 所見",
            finding.strip(),
            "",
            "次のキーの JSON 1 つだけで答えてください。",
            "- members: 所見に書かれた部材名の一覧（書かれたとおり。無ければ []）",
            f"- damage_types: 所見が「ある」と述べている損傷の種類の一覧。次から選ぶ: {vocabulary}",
            "- progression: 前回点検からの変化（new / progressed / no_change / repaired）。"
            "書かれていなければ null",
            "- numbers: 所見に書かれた数値（単位つき、書かれたとおり）",
            "「見られない」「なし」のように無いと述べた損傷は damage_types に入れないでください。",
        ]
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


@dataclass(frozen=True)
class LlmFacts:
    """What the LLM read from one finding, mapped to the canonical vocabularies."""

    damage_types: frozenset[str]
    member_classes: frozenset[MemberClass]
    progression: Progression | None
    numbers: tuple[str, ...]
    unknown: tuple[str, ...] = ()  # names that map to no canonical type or member class


def _strings(value: Any, key: str) -> list[str]:  # noqa: ANN401 - parsed JSON
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(v, str | int | float) for v in value):
        raise JudgeParseError(f"{key}: {value!r} is not a list of strings")
    return [str(v).strip() for v in value if str(v).strip()]


def parse_facts(text: str) -> LlmFacts:
    value = json_object(text)
    types: set[str] = set()
    members: set[MemberClass] = set()
    unknown: list[str] = []
    for name in _strings(value.get("damage_types"), "damage_types"):
        canonical = canonical_type(name)
        if canonical is None or canonical == NO_DAMAGE:
            unknown.append(name)
        else:
            types.add(canonical)
    for name in _strings(value.get("members"), "members"):
        member = member_class_of(name)
        if member is None:
            unknown.append(name)
        else:
            members.add(member)
    raw = value.get("progression")
    try:
        progression = Progression(raw) if raw not in (None, "", "null") else None
    except ValueError:
        raise JudgeParseError(f"progression: {raw!r}") from None
    return LlmFacts(
        damage_types=frozenset(types),
        member_classes=frozenset(members),
        progression=progression,
        numbers=tuple(_strings(value.get("numbers"), "numbers")),
        unknown=tuple(unknown),
    )


def extract(judge: Judge, finding: str) -> LlmFacts:
    return parse_facts(judge.complete(facts_messages(finding)))


# ---------------------------------------------------------------------------------- validation
@dataclass(frozen=True)
class GoldFinding:
    """A gold finding with the labels of its own row."""

    id: str
    finding: str
    damage_type: str
    secondary: tuple[str, ...]
    member_class: MemberClass | None
    progression: Progression | None  # only when the inspector's note states it


@dataclass(frozen=True)
class Tally:
    """Counts behind one extractor's precision and recall on one row."""

    types_extracted: int
    types_correct: int
    primary_found: bool
    members_extracted: int
    members_correct: int
    member_found: bool | None  # None: the finding names no member
    progression_correct: bool | None  # None: no stated progression to compare with


def gold_findings(rows: Iterable[Mapping[str, Any]]) -> list[GoldFinding]:
    out = []
    for row in rows:
        reference = reference_text(row)
        if reference is None:
            continue
        parsed = parse_completion(reference, Setting(row["setting"]), strict=False).output
        if parsed is None:
            continue
        gold = gold_from_json(row["gold"])
        stated = (row.get("meta") or {}).get("progression_source") == "memo"
        out.append(
            GoldFinding(
                id=str(row["id"]),
                finding=parsed.finding,
                damage_type=gold.damage_type,
                secondary=gold.secondary,
                member_class=gold.member_class,
                progression=gold.progression if stated else None,
            )
        )
    return out


def _names_a_member(finding: str) -> bool:
    return any(term in finding for term in MEMBER_TERMS)


def tally(
    gold: GoldFinding,
    types: Sequence[frozenset[str]],
    members: frozenset[MemberClass],
    progression: Progression | None,
) -> Tally:
    """``types``: per extracted item, the types it can denote (one for the LLM, several for a
    rule term); it is correct when any of them is of a labelled family."""
    labelled = {family_of(t) for t in (gold.damage_type, *gold.secondary) if t != NO_DAMAGE}
    found = set().union(*types) if types else set()
    if gold.damage_type == NO_DAMAGE:
        primary = not found
    else:
        primary = gold.damage_type in found
    names_member = _names_a_member(gold.finding) and gold.member_class is not None
    return Tally(
        types_extracted=len(types),
        types_correct=sum(any(family_of(t) in labelled for t in item) for item in types),
        primary_found=primary,
        members_extracted=len(members),
        members_correct=sum(m == gold.member_class for m in members),
        member_found=(gold.member_class in members) if names_member else None,
        progression_correct=(
            None if gold.progression is None else progression is gold.progression
        ),
    )


def rule_tally(gold: GoldFinding) -> Tally:
    facts = extract_facts(gold.finding)
    terms = list(facts.term_types) or [frozenset({t}) for t in facts.damage_types]
    return tally(gold, terms, facts.member_classes, facts.progression)


def llm_tally(gold: GoldFinding, facts: LlmFacts) -> Tally:
    types = [frozenset({t}) for t in sorted(facts.damage_types)]
    return tally(gold, types, facts.member_classes, facts.progression)


def _ratio(hits: int, n: int) -> dict[str, float | int]:
    low, high = wilson(hits, n)
    return {"n": n, "rate": hits / n if n else float("nan"), "low": low, "high": high}


def summarize(tallies: Sequence[Tally]) -> dict[str, Any]:
    members = [t for t in tallies if t.member_found is not None]
    stated = [t for t in tallies if t.progression_correct is not None]
    out: dict[str, Any] = {
        "rows": len(tallies),
        "type_precision": _ratio(
            sum(t.types_correct for t in tallies), sum(t.types_extracted for t in tallies)
        ),
        "type_recall": _ratio(sum(t.primary_found for t in tallies), len(tallies)),
        "member_precision": _ratio(
            sum(t.members_correct for t in tallies), sum(t.members_extracted for t in tallies)
        ),
        "member_recall": _ratio(sum(bool(t.member_found) for t in members), len(members)),
        "progression_accuracy": _ratio(
            sum(bool(t.progression_correct) for t in stated), len(stated)
        ),
    }
    out["passes"] = {
        fact: out[f"{fact}_precision"]["rate"] >= PRECISION_MIN
        and out[f"{fact}_recall"]["rate"] >= RECALL_MIN
        for fact in ("type", "member")
    }
    return out


def validate(
    judge: Judge, rows: Sequence[Mapping[str, Any]], *, n: int, seed: int, workers: int
) -> dict[str, Any]:
    golds = gold_findings(rows)
    random.Random(seed).shuffle(golds)
    golds = golds[:n]

    def run_one(gold: GoldFinding) -> tuple[GoldFinding, LlmFacts | None, str | None]:
        try:
            return gold, extract(judge, gold.finding), None
        except JudgeParseError as exc:
            return gold, None, str(exc)

    results = run_parallel(run_one, golds, workers)
    parsed = [(g, f) for g, f, _ in results if f is not None]
    return {
        "prompt_version": FACTS_PROMPT_VERSION,
        "n": len(golds),
        "unparsed": sum(error is not None for _, _, error in results),
        "unknown_names": sum(len(f.unknown) for _, f in parsed),
        "llm": summarize([llm_tally(g, f) for g, f in parsed]),
        "rule": summarize([rule_tally(g) for g, _ in parsed]),
        "thresholds": {"precision": PRECISION_MIN, "recall": RECALL_MIN},
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--items", type=Path, required=True, help="rows with gold and target")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=256)
    add_api_arguments(parser)
    args = parser.parse_args(argv)
    lines = args.items.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    judge = Judge(config_from(args, max_tokens=args.max_tokens), cache=JudgeCache(args.cache))
    try:
        report = validate(judge, rows, n=args.n, seed=args.seed, workers=args.workers)
    except (BudgetReached, QuotaExhausted) as exc:
        print(f"stopped: {exc}; the cached replies are kept, so a rerun resumes")
        raise SystemExit(4 if isinstance(exc, BudgetReached) else 3) from None
    report.update({"model": args.model, "provider": args.provider, **spend(judge)})
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
