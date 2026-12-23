"""Who rates what in the expert study (docs/paper/oes2027_plan.md, section E).

A *task* is one eval-core item shown with the records of two systems. Items are drawn round-robin
over strata (damage type x degree) in a seeded order, each item at most once, with the system
pairs balanced (in turn while every pair is open to the items; with ``distinct``, a pair whose two
records read the same on an item is not shown there). Every task goes to one rater, and
``overlap`` of them to a second rater as well (inter-rater agreement). Tasks are dealt so that each
rater gets about as many tasks of every pair, and as many in all (a rater is never confounded with
a pair). Each rater also gets:

* ``duplicate`` of their own tasks again, with A and B swapped, in the second half of their rows
  and at least ``MIN_DUPLICATE_GAP`` rows after the original (intra-rater consistency);
* ``attention`` extra rows that pair an inspector's record with a copy whose content was changed
  (``alg...perturb``), so the answer is known.

Sides are randomised per row and rows are shuffled per rater, then split into workbooks of at most
``per_file`` rows. Everything is seeded. The key (systems behind A and B, the kind of row, the
answer of an attention check) is a separate JSONL that stays with the study owner; a workbook shows
row numbers only.
"""

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from alg.core.training.enums import Rating, ReasonTag
from cgm_ml.expert.workbook import Answer, RatingItem

ORIGINAL = "original"
CORRUPTED = "corrupted"
TIE = "同程度"
MIN_DUPLICATE_GAP = 10  # rows between an item and its swapped twin


@dataclass(frozen=True)
class Candidate:
    """An item with the record each system wrote, already rendered for the rater."""

    item_id: str
    image: Path
    context: str
    stratum: str
    records: Mapping[str, str]


@dataclass(frozen=True)
class KeyRow:
    """What the study owner knows about one workbook row."""

    workbook: str
    row: int
    rater: str
    item_id: str
    kind: str  # main | overlap | duplicate | attention
    system_a: str
    system_b: str
    expected: str | None = None  # attention checks: "A" or "B", the untouched record


@dataclass
class StudyPlan:
    """Workbook rows per file stem, and the key."""

    workbooks: dict[str, list[RatingItem]] = field(default_factory=dict)
    key: list[KeyRow] = field(default_factory=list)


@dataclass(frozen=True)
class _Row:
    candidate: Candidate
    kind: str
    first: str  # system shown as A
    second: str  # system shown as B
    expected: str | None = None


def _order(seed: int, *parts: str) -> str:
    return hashlib.sha256("|".join((str(seed), *parts)).encode()).hexdigest()


def _open(candidate: Candidate, pair: tuple[str, str], distinct: bool) -> bool:
    if not all(system in candidate.records for system in pair):
        return False
    return not distinct or candidate.records[pair[0]] != candidate.records[pair[1]]


def choose_tasks(
    candidates: Sequence[Candidate],
    pairs: Sequence[tuple[str, str]],
    n_tasks: int,
    seed: int,
    *,
    distinct: bool = False,
) -> list[tuple[Candidate, tuple[str, str]]]:
    """Up to ``n_tasks`` (item, pair): strata in turn, each item once, pairs balanced.

    A pair is open to an item that has both systems' records (with ``distinct``, two records that
    differ: identical ones leave the rater nothing to choose). Each pair gets an equal share of the
    tasks (the first pairs one more when they do not divide evenly). An item goes to the open pair
    with the fewest tasks so far, ties in turn, so pairs open to every item simply take turns; an
    item whose open pairs are all full waits, and waiting items fill the tasks a pair could not.
    """
    if not pairs:
        return []
    by_stratum: dict[str, list[Candidate]] = defaultdict(list)
    for candidate in sorted(candidates, key=lambda c: _order(seed, "item", c.item_id)):
        by_stratum[candidate.stratum].append(candidate)
    strata = sorted(by_stratum, key=lambda s: _order(seed, "stratum", s))
    interleaved: list[Candidate] = []
    for depth in range(max((len(v) for v in by_stratum.values()), default=0)):
        interleaved.extend(by_stratum[s][depth] for s in strata if depth < len(by_stratum[s]))
    quota = [n_tasks // len(pairs) + (i < n_tasks % len(pairs)) for i in range(len(pairs))]
    counts = [0] * len(pairs)
    tasks: list[tuple[Candidate, tuple[str, str]]] = []
    waiting: list[tuple[Candidate, list[int]]] = []
    turn = 0
    for candidate in interleaved:
        if len(tasks) >= n_tasks:
            break
        in_turn = [(turn + step) % len(pairs) for step in range(len(pairs))]
        options = [i for i in in_turn if _open(candidate, pairs[i], distinct)]
        free = [i for i in options if counts[i] < quota[i]]
        if not free:
            if options:
                waiting.append((candidate, options))
            continue
        pick = min(free, key=lambda i: counts[i])  # the first of the least filled: in turn
        tasks.append((candidate, pairs[pick]))
        counts[pick] += 1
        turn = (pick + 1) % len(pairs)
    for candidate, options in waiting:
        if len(tasks) >= n_tasks:
            break
        pick = min(options, key=lambda i: counts[i])
        tasks.append((candidate, pairs[pick]))
        counts[pick] += 1
    return tasks


def _sides(rng: random.Random, x: str, y: str) -> tuple[str, str]:
    return (x, y) if rng.random() < 0.5 else (y, x)  # noqa: PLR2004 - a fair coin


def _deal(
    tasks: Sequence[tuple[Candidate, tuple[str, str]]],
    raters: Sequence[str],
    rng: random.Random,
    load: Counter[str],
) -> list[str]:
    """A rater per task, so that each rater gets as many tasks of every pair and in all as can be
    dealt evenly: a pair's tasks split equally, its remainder going round the raters least loaded
    first (``load``: rows so far, updated; ties at random), and each task to a rater with the most
    of the pair's share left (ties at random)."""
    per_pair = Counter(pair for _, pair in tasks)
    order = sorted(rng.sample(list(raters), len(raters)), key=lambda r: load[r])
    share: Counter[tuple[str, tuple[str, str]]] = Counter()
    turn = 0
    for pair, n in per_pair.items():
        for rater in raters:
            share[rater, pair] = n // len(raters)
        for _ in range(n % len(raters)):
            share[order[turn % len(order)], pair] += 1
            turn += 1
    out = []
    for _, pair in tasks:
        most = max(share[r, pair] for r in raters)
        rater = rng.choice([r for r in raters if share[r, pair] == most])
        share[rater, pair] -= 1
        load[rater] += 1
        out.append(rater)
    return out


def _second(
    tasks: Sequence[tuple[Candidate, tuple[str, str]]],
    owners: Sequence[str],
    raters: Sequence[str],
    rng: random.Random,
    load: Counter[str],
) -> list[str]:
    """A second rater per task, never its owner: the fewest second looks at the pair so far, then
    the fewest rows (``load``, updated), then at random."""
    per_pair: Counter[tuple[str, tuple[str, str]]] = Counter()
    out = []
    for (_, pair), owner in zip(tasks, owners, strict=True):
        options = [r for r in raters if r != owner]
        least = min((per_pair[r, pair], load[r]) for r in options)
        rater = rng.choice([r for r in options if (per_pair[r, pair], load[r]) == least])
        per_pair[rater, pair] += 1
        load[rater] += 1
        out.append(rater)
    return out


def plan_study(
    candidates: Sequence[Candidate],
    pairs: Sequence[tuple[str, str]],
    raters: Sequence[str],
    *,
    n_tasks: int,
    attention_pool: Sequence[Candidate] = (),
    overlap: float = 0.2,
    duplicate: float = 0.05,
    attention: float = 0.05,
    per_file: int = 45,
    seed: int = 0,
    distinct: bool = False,
) -> StudyPlan:
    """Assign tasks to raters and lay out their workbooks (see the module docstring).

    ``attention_pool`` items hold exactly the systems ``original`` and ``corrupted``.
    """
    if len(raters) < 2:  # noqa: PLR2004 - overlap needs a second rater
        raise ValueError("the study needs at least two raters")
    if len(set(raters)) != len(raters):
        raise ValueError(f"a rater is named twice: {list(raters)}")
    rng = random.Random(_order(seed, "plan"))
    dealer = random.Random(_order(seed, "raters"))
    tasks = choose_tasks(candidates, pairs, n_tasks, seed, distinct=distinct)
    load: Counter[str] = Counter()
    shared = round(overlap * len(tasks))  # the first tasks also go to a second rater
    first = _deal(tasks[:shared], raters, dealer, load)  # alone, so their owners are even too
    owners = first + _deal(tasks[shared:], raters, dealer, load)
    seconds = _second(tasks[:shared], first, raters, dealer, load)
    rows: dict[str, list[_Row]] = {rater: [] for rater in raters}
    for (candidate, (x, y)), rater in zip(tasks, owners, strict=True):
        rows[rater].append(_Row(candidate, "main", *_sides(rng, x, y)))
    for (candidate, (x, y)), rater in zip(tasks[:shared], seconds, strict=True):
        rows[rater].append(_Row(candidate, "overlap", *_sides(rng, x, y)))
    pool = sorted(attention_pool, key=lambda c: _order(seed, "attention", c.item_id))
    plan = StudyPlan()
    for rater in raters:
        own = rows[rater]
        n_checks = math.ceil(attention * len(own)) if attention > 0 else 0
        for _ in range(min(n_checks, len(pool))):
            check = pool.pop(0)
            first, second = _sides(rng, ORIGINAL, CORRUPTED)
            expected = "A" if first == ORIGINAL else "B"
            own.append(_Row(check, "attention", first, second, expected))
        rng.shuffle(own)
        half = len(own) // 2
        mains = [r for r in own[:half] if r.kind == "main"]
        n_dup = min(len(mains), math.ceil(duplicate * len(own))) if duplicate > 0 else 0
        for original in rng.sample(mains, n_dup):
            twin = _Row(original.candidate, "duplicate", original.second, original.first)
            earliest = min(len(own), max(half + 1, own.index(original) + MIN_DUPLICATE_GAP))
            own.insert(rng.randint(earliest, len(own)), twin)
        _lay_out(plan, rater, own, per_file)
    return plan


def _lay_out(plan: StudyPlan, rater: str, own: Sequence[_Row], per_file: int) -> None:
    for start in range(0, len(own), per_file):
        stem = f"{rater}_{start // per_file + 1:02d}"
        items = []
        for offset, row in enumerate(own[start : start + per_file], start=1):
            c = row.candidate
            items.append(
                RatingItem(
                    item_id=str(offset),
                    image=c.image,
                    context=c.context,
                    record_a=c.records[row.first],
                    record_b=c.records[row.second],
                )
            )
            plan.key.append(
                KeyRow(
                    stem, offset, rater, c.item_id, row.kind, row.first, row.second, row.expected
                )
            )
        plan.workbooks[stem] = items


def write_key(key: Sequence[KeyRow], path: Path) -> None:
    path.write_text(
        "".join(json.dumps(asdict(k), ensure_ascii=False) + "\n" for k in key), encoding="utf-8"
    )


def read_key(path: Path) -> list[KeyRow]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [KeyRow(**json.loads(line)) for line in lines if line.strip()]


# ---------------------------------------------------------------------------------- collect
@dataclass(frozen=True)
class Judgment:
    """One answered row, with A and B mapped back to the systems."""

    rater: str
    item_id: str
    kind: str
    winner: str | None  # a system, "tie", or None when unanswered
    ratings: dict[str, Rating | None]
    problems: dict[str, ReasonTag | None]
    attention_passed: bool | None
    complete: bool
    problem_labels: dict[str, str | None] = field(default_factory=dict)  # Q4 as picked
    comment: str | None = None


def collect(key: Sequence[KeyRow], answers: Mapping[str, Sequence[Answer]]) -> list[Judgment]:
    """Join the answers (per workbook stem, as ``read_workbook`` returns them) with the key.

    A key row without an answer row (a deleted row, a missing file) raises ValueError.
    """
    by_row = {(stem, a.item_id): a for stem, rows in answers.items() for a in rows}
    out = []
    for k in key:
        answer = by_row.get((k.workbook, str(k.row)))
        if answer is None:
            raise ValueError(f"no answer row for {k.workbook} No {k.row}")
        sides = {"A": k.system_a, "B": k.system_b}
        winner = "tie" if answer.preference == TIE else sides.get(answer.preference or "", None)
        out.append(
            Judgment(
                rater=k.rater,
                item_id=k.item_id,
                kind=k.kind,
                winner=winner,
                ratings={k.system_a: answer.rating_a, k.system_b: answer.rating_b},
                problems={k.system_a: answer.problem_a, k.system_b: answer.problem_b},
                attention_passed=(None if k.expected is None else answer.preference == k.expected),
                complete=answer.complete,
                problem_labels={
                    k.system_a: answer.problem_label_a,
                    k.system_b: answer.problem_label_b,
                },
                comment=answer.comment,
            )
        )
    return out
