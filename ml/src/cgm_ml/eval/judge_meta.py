"""Meta-evaluate a judge with controlled corruptions (docs/paper/oes2027_plan.md R-4 (e)).

    python -m cgm_ml.eval.judge_meta --items rows.jsonl [--candidates outputs.jsonl] \
        --base-url URL --model NAME --cache DIR --out judge_meta.json [--protocol rubric]

Each base record is corrupted once per kind (``alg.core.inspection_record.perturb``) and judged
against the reference (the row's ``target``, the inspector's record) together with its
corruption. The base is the reference itself unless ``--candidates`` gives model outputs: then
only outputs whose damage type and degree equal the gold's are used, so the judge compares
differently worded records. That is the paper's setting; reference-as-base is a smoke check,
since the base then matches the reference verbatim. Base and corruption are both rendered in the
canonical key order, so formatting never tells them apart.

A dimension is trusted when every corruption aimed at it passes and no control of it moves it;
``overall`` must pass every corruption. The paraphrase (the same content in other words) controls
every dimension; the filler (a sentence about the inspection added) controls type, degree, member
and progression only, since a statement the reference lacks is content for faithfulness and so for
overall (pre-registration change log, 2026-10-21); its rates are reported on every dimension. Pairwise: the base wins in >= 0.90 of the items
in each order and the two orders agree in >= 0.90; the control moves a dimension when both orders
prefer the same side. Rubric: the base scores strictly higher in >= 0.90 of the items; the control
moves a dimension when the scores differ. The control may move a dimension in at most 0.10 of the
items, and every rate needs at least ``MIN_N`` items.
"""

import argparse
import json
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from alg.core.inspection_record.perturb import Corruption, corrupt
from alg.core.inspection_record.schema import (
    ParsedOutput,
    Setting,
    parse_completion,
    render_output,
)
from alg.core.inspection_record.scoring import gold_from_json
from cgm_ml.eval.judge import (
    DIMENSIONS,
    JUDGE_PROMPT_VERSION,
    BothOrders,
    BudgetReached,
    Judge,
    JudgeCache,
    JudgeParseError,
    QuotaExhausted,
    add_api_arguments,
    config_from,
    run_parallel,
    spend,
)
from cgm_ml.eval.score import read_outputs

TARGETS: dict[Corruption, str] = {
    Corruption.TYPE_SAME_FAMILY: "type",
    Corruption.TYPE_OTHER_FAMILY: "type",
    Corruption.DEGREE_FLIP: "degree",
    Corruption.MEMBER_SWAP: "member",
    Corruption.PROGRESSION_FLIP: "progression",
    Corruption.PROGRESSION_DROP: "progression",
    Corruption.ADD_FALSE_DAMAGE: "faithfulness",
}
CONTROLS: dict[Corruption, tuple[str, ...]] = {
    Corruption.PARAPHRASE: DIMENSIONS,
    Corruption.FILLER: ("type", "degree", "member", "progression"),
}
PASS_RATE = 0.90
MAX_MOVED = 0.10
MIN_N = 30
Z_95 = 1.959964


@dataclass(frozen=True)
class MetaCase:
    """One base record and one corruption of it (texts as the judge sees them)."""

    id: str
    kind: Corruption
    context: str
    reference: str
    base: str
    corrupted: str


@dataclass(frozen=True)
class MetaResult:
    """The judge's answers for one case (pairwise: x = base, y = corrupted)."""

    case: MetaCase
    pair: BothOrders | None = None
    base_scores: dict[str, int | None] | None = None
    corrupted_scores: dict[str, int | None] | None = None
    error: str | None = None


def reference_text(row: Mapping[str, Any]) -> str | None:
    """The inspector's record: the ``target`` column, else an SFT row's assistant message."""
    if row.get("target"):
        return str(row["target"])
    messages = row.get("messages") or []
    if messages and messages[-1].get("role") == "assistant":
        return str(messages[-1]["content"])
    return None


def _base(
    row: Mapping[str, Any], candidates: Mapping[str, str] | None
) -> tuple[str, str, ParsedOutput, Setting] | None:
    reference = reference_text(row)
    if reference is None:
        return None
    setting = Setting(row["setting"])
    gold = parse_completion(reference, setting, strict=False).output
    if gold is None:
        return None
    context = gold_from_json(row["gold"]).input_text
    if candidates is None:
        return context, reference, gold, setting
    output = parse_completion(candidates.get(str(row["id"]), ""), setting, strict=False).output
    if output is None or (output.damage_type, output.degree) != (gold.damage_type, gold.degree):
        return None
    return context, reference, output, setting


def build_cases(
    rows: Sequence[Mapping[str, Any]],
    candidates: Mapping[str, str] | None = None,
    *,
    n: int = 1000,
    seed: int = 0,
    kinds: Sequence[Corruption] = tuple(Corruption),
) -> list[MetaCase]:
    """Up to ``n`` usable base records (a seeded sample), each with every applicable kind."""
    order = list(rows)
    random.Random(seed).shuffle(order)
    cases: list[MetaCase] = []
    used = 0
    for row in order:
        if used >= n:
            break
        found = _base(row, candidates)
        if found is None:
            continue
        context, reference, base, setting = found
        used += 1
        base_text = render_output(base, setting)
        for kind in kinds:
            bad = corrupt(base, kind, seed=seed)
            if bad is None or render_output(bad, setting) == base_text:
                continue
            cases.append(
                MetaCase(
                    id=str(row["id"]),
                    kind=kind,
                    context=context,
                    reference=reference,
                    base=base_text,
                    corrupted=render_output(bad, setting),
                )
            )
    return cases


def judge_pairwise(judge: Judge, case: MetaCase) -> MetaResult:
    pair = judge.pairwise_both(case.context, case.reference, case.base, case.corrupted)
    return MetaResult(case, pair=pair, error="; ".join(pair.errors) or None)


def judge_rubric(judge: Judge, case: MetaCase) -> MetaResult:
    try:  # the base's scores are cached across the kinds of one record
        base = judge.rubric(case.context, case.reference, case.base)
        bad = judge.rubric(case.context, case.reference, case.corrupted)
    except JudgeParseError as exc:
        return MetaResult(case, error=str(exc))
    return MetaResult(case, base_scores=base, corrupted_scores=bad)


# ---------------------------------------------------------------------------------- summaries
def wilson(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a proportion (NaN, NaN when n == 0)."""
    if n == 0:
        return math.nan, math.nan
    p = successes / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, center - half), min(1.0, center + half)


def _rate(flags: Sequence[bool]) -> dict[str, float | int]:
    n = len(flags)
    hits = sum(flags)
    low, high = wilson(hits, n)
    return {"n": n, "rate": hits / n if n else math.nan, "low": low, "high": high}


def _pairwise_dimension(results: Sequence[MetaResult], dimension: str) -> dict[str, Any]:
    pairs = [
        r.pair
        for r in results
        if r.pair is not None and r.pair.x_first is not None and r.pair.y_first is not None
    ]
    first = [p.x_first[dimension] == "x" for p in pairs if p.x_first is not None]
    second = [p.y_first[dimension] == "x" for p in pairs if p.y_first is not None]
    agree = [p.agreed(dimension) != "inconsistent" for p in pairs]
    moved = [p.agreed(dimension) in ("x", "y") for p in pairs]
    out: dict[str, Any] = {
        "base_wins_base_first": _rate(first),
        "base_wins_base_second": _rate(second),
        "orders_agree": _rate(agree),
        "moved": _rate(moved),
    }
    out["pass"] = (
        len(pairs) >= MIN_N
        and min(out["base_wins_base_first"]["rate"], out["base_wins_base_second"]["rate"])
        >= PASS_RATE
        and out["orders_agree"]["rate"] >= PASS_RATE
    )
    return out


def _rubric_dimension(results: Sequence[MetaResult], dimension: str) -> dict[str, Any]:
    scored = [
        (r.base_scores[dimension], r.corrupted_scores[dimension])
        for r in results
        if r.base_scores is not None and r.corrupted_scores is not None
    ]
    pairs = [(b, c) for b, c in scored if b is not None or c is not None]
    higher = [b is not None and (c is None or b > c) for b, c in pairs]
    moved = [b != c for b, c in pairs]
    out: dict[str, Any] = {"base_higher": _rate(higher), "moved": _rate(moved)}
    out["pass"] = len(pairs) >= MIN_N and out["base_higher"]["rate"] >= PASS_RATE
    return out


def summarize(results: Sequence[MetaResult], protocol: str) -> dict[str, Any]:
    """Per kind and dimension: the rates, their Wilson intervals, pass flags; the trusted set."""
    per_dimension: Callable[[Sequence[MetaResult], str], dict[str, Any]] = (
        _pairwise_dimension if protocol == "pairwise" else _rubric_dimension
    )
    by_kind: dict[Corruption, list[MetaResult]] = {}
    for result in results:
        by_kind.setdefault(result.case.kind, []).append(result)
    kinds: dict[str, Any] = {}
    for kind, members in sorted(by_kind.items(), key=lambda item: item[0].value):
        dims = DIMENSIONS if kind in CONTROLS else (TARGETS[kind], "overall")
        kinds[kind.value] = {
            "items": len(members),
            "errors": sum(r.error is not None for r in members),
            "dimensions": {d: per_dimension(members, d) for d in dims},
        }
    trusted: list[str] = []
    untested: list[str] = []
    for dimension in DIMENSIONS:
        aimed = [
            kinds[k.value]["dimensions"][dimension]
            for k in TARGETS
            if k.value in kinds and (TARGETS[k] == dimension or dimension == "overall")
        ]
        steady = [
            kinds.get(control.value, {}).get("dimensions", {}).get(dimension)
            for control, controlled in CONTROLS.items()
            if dimension in controlled
        ]
        if not aimed or any(entry is None for entry in steady):
            untested.append(dimension)
            continue
        still = all(
            entry["moved"]["n"] >= MIN_N and entry["moved"]["rate"] <= MAX_MOVED
            for entry in steady
            if entry is not None
        )
        if still and all(entry["pass"] for entry in aimed):
            trusted.append(dimension)
    return {
        "protocol": protocol,
        "thresholds": {
            "pass_rate": PASS_RATE,
            "max_moved": MAX_MOVED,
            "min_n": MIN_N,
        },
        "controls": {control.value: list(dims) for control, dims in CONTROLS.items()},
        "kinds": kinds,
        "trusted": trusted,
        "untested": untested,
    }


def _record(result: MetaResult) -> dict[str, Any]:
    case = result.case
    return {
        "id": case.id,
        "kind": case.kind.value,
        "x_first": result.pair.x_first if result.pair else None,
        "y_first": result.pair.y_first if result.pair else None,
        "base_scores": result.base_scores,
        "corrupted_scores": result.corrupted_scores,
        "error": result.error,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--items", type=Path, required=True, help="rows with gold and target")
    parser.add_argument("--candidates", type=Path, default=None, help="batch outputs.jsonl")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--records", type=Path, default=None, help="per-case answers (JSONL)")
    parser.add_argument("--protocol", choices=("pairwise", "rubric"), default="pairwise")
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=256)
    add_api_arguments(parser)
    args = parser.parse_args(argv)
    rows = [
        json.loads(line)
        for line in args.items.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    candidates = read_outputs(args.candidates) if args.candidates else None
    cases = build_cases(rows, candidates, n=args.n, seed=args.seed)
    judge = Judge(config_from(args, max_tokens=args.max_tokens), cache=JudgeCache(args.cache))
    run_one = judge_pairwise if args.protocol == "pairwise" else judge_rubric
    try:
        results = run_parallel(lambda case: run_one(judge, case), cases, args.workers)
    except (BudgetReached, QuotaExhausted) as exc:
        print(f"stopped: {exc}; the cached replies are kept, so a rerun resumes")
        raise SystemExit(4 if isinstance(exc, BudgetReached) else 3) from None
    summary = summarize(results, args.protocol)
    summary.update(
        {
            "judge": {
                "model": args.model,
                "provider": args.provider,
                "prompt_version": JUDGE_PROMPT_VERSION,
            },
            "base": "candidates" if candidates is not None else "reference",
            "cases": len(cases),
            **spend(judge),
        }
    )
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.records is not None:
        with args.records.open("w", encoding="utf-8") as f:
            for result in results:
                f.write(json.dumps(_record(result), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
