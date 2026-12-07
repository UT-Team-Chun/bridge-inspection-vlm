r"""What the experts said (docs/paper/oes2027_plan.md, section E; pre-registration §6).

    cd ml && PYTHONPATH=src:../alg uv run --offline python -m cgm_ml.expert.analysis \\
        --key STUDY/key.jsonl --answers RETURNED --out ../docs/research/measurements/oes2027_expert \\
        [--judge ../data/derived/inspection_vlm/v1/eval/h5/test_records.json] \\
        [--metrics ../docs/research/measurements/oes2027_progress/test_id/metrics.json] \\
        [--without-rater R1] [--items ../data/derived/inspection_vlm/v1/export/eval_core/rows.jsonl]

Every workbook in ``--answers`` (``<stem>.xlsx``, named as handed out) is read with
``read_workbook`` and joined with the key (``collect``). A workbook not yet returned is listed and
left out; a file the key does not know stops the analysis. The pairs' order (which system is the
"first" of a pair) is the manifest's (``manifest.json`` beside the key, as ``cgm_ml.expert.study``
writes it), else alphabetical.

- **Preferences** come from the main and overlap rows: the swapped duplicates (consistency) and the
  attention checks are left out, and so are unanswered rows. Per pair: each system's wins, the ties,
  and the second system's win rate among the decided judgments (ties left out). When the study left
  out items whose two records read the same (``skip_identical``), every number is about the items
  where they differ; the manifest's counts of those items are reported beside them.
- **Bradley-Terry**: every system's strength from the same judgments, a tie half a win for each;
  the maximum-likelihood estimate by the MM algorithm (Hunter 2004), scaled to sum to 1.
- Intervals are 95% percentile bootstrap intervals over items: an item's judgments are resampled
  together, within each pair (the design fixed the items per pair), B = ``--n-boot``.
- **Raters**: Krippendorff's alpha on the items two raters judged (overlap rows), nominal for the
  preference (first system / second / tie; all pairs pooled, and per pair) and ordinal for the
  usability (accept < revise < reject; a unit is one record of one item). Per rater: the share of
  duplicates given the same preference after the A/B swap (and the same usability to both
  records), and the attention checks passed among those answered. Raters who fail attention checks
  are reported, not dropped.
- **Usability**: per system, the shares of accept / revise / reject and the problems named (Q4 as
  picked, so その他 counts as a problem of its own).
- **Comments**: every free-text comment, with its row unblinded (rater, row, the two systems, the
  preference and the two ratings).
- **Sensitivity**: the preferences, Bradley-Terry and Kendall's tau again on fewer rows: without
  each rater of ``--without-rater`` (the pilot's rater, who saw the pilot's reveal before rating),
  and without the bridges a rater knows: a comment with ``FAMILIAR`` (the quick reference asks a
  rater to write 見覚えあり beside a bridge they or a colleague inspected) leaves out that rater's
  rows of the same bridge (``--items``, the study's rows.jsonl, gives each item's bridge; without
  it, the rows of the same item).
- **Automatic evaluation**: Kendall's tau-b between the systems' order by Bradley-Terry and their
  order by each automatic metric (``--metrics``: a ``cgm_ml.eval.progress`` metrics.json, read for
  E1's and E7's greedy answers and E14's deployed selection, or ``{metric: {system: value}}``;
  oriented so that +1 is the same order), with its spread over the bootstrap replicates of the
  strengths; and Cohen's kappa between the experts' and an LLM judge's preferences on the same item
  and pair (``--judge``: H5's per-photograph records, ``cgm_ml.eval.h5 --records``, read for one
  judge and dimension, where undecided and identical count as a tie; or a JSONL of
  ``{item_id, system_a, system_b, winner}`` with winner a system, "tie" or null).

Writes ``analysis.json`` and ``analysis.md``.
"""

import argparse
import datetime
import json
import math
from collections import Counter, defaultdict
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from alg.core.training.enums import Rating, ReasonTag
from cgm_ml.expert.assignment import Judgment, KeyRow, collect, read_key
from cgm_ml.expert.workbook import (
    FAMILIAR,
    NO_PROBLEM,
    PROBLEM_CHOICES,
    USABILITY_CHOICES,
    Answer,
    read_workbook,
)

COMPARED = ("main", "overlap")  # the rows whose preferences are analysed
TIE = "tie"
FIRST, SECOND = "first", "second"
RATING_ORDER: tuple[Rating, ...] = (Rating.ACCEPT, Rating.REVISE, Rating.REJECT)
RATING_LABELS: dict[Rating, str] = {r: s for s, r in USABILITY_CHOICES.items()}
RATING_TEXT: dict[str, str] = {r.value: s for r, s in RATING_LABELS.items()}
PROBLEM_LABELS: dict[ReasonTag, str] = {t: s for s, t in PROBLEM_CHOICES.items() if t is not None}
OTHER_TAG = "other"  # Q4's その他, which has no ReasonTag
DEFAULT_METRICS = ("type_accuracy", "type_macro_f1", "degree_qwk", "severe_undercall_rate")
LOWER_IS_BETTER = frozenset({"severe_undercall_rate", "false_alarm_rate", "rule_violation_rate"})
# study system -> (its id in a progress metrics.json, "greedy" or "selection" (the deployed record))
METRIC_SYSTEMS: dict[str, tuple[str, str]] = {
    "E1": ("E1", "greedy"),
    "E7": ("E7", "greedy"),
    "E14": ("E14-600", "selection"),
}
H5_PAIR = frozenset(("E7", "E14"))
H5_OUTCOMES = {"E14": "E14", "E7": "E7", "undecided": TIE, "identical": TIE}
LEVEL = 0.95

Pair = tuple[str, str]


@dataclass(frozen=True)
class Rated:
    """One returned key row: who saw which pair on which side, and what they answered."""

    key: KeyRow
    judgment: Judgment

    @property
    def systems(self) -> frozenset[str]:
        return frozenset((self.key.system_a, self.key.system_b))


# ------------------------------------------------------------------------------------- reading
def read_answers(
    directory: Path, key: Sequence[KeyRow]
) -> tuple[dict[str, list[Answer]], list[str]]:
    """The returned workbooks by stem, and the key's workbooks not (yet) returned."""
    stems = {k.workbook for k in key}
    files = sorted(p for p in directory.glob("*.xlsx") if not p.name.startswith("~$"))
    unknown = [p.name for p in files if p.stem not in stems]
    if unknown:
        msg = f"workbooks the key does not know (name them as handed out): {unknown}"
        raise ValueError(msg)
    answers = {p.stem: read_workbook(p) for p in files}
    return answers, sorted(stems - set(answers))


def rated_rows(key: Sequence[KeyRow], answers: Mapping[str, Sequence[Answer]]) -> list[Rated]:
    """The key rows of the returned workbooks, joined with their answers (``collect``)."""
    returned = [k for k in key if k.workbook in answers]
    return [Rated(k, j) for k, j in zip(returned, collect(returned, answers), strict=True)]


def study_pairs(rated: Sequence[Rated], order: Iterable[Sequence[str]] = ()) -> list[Pair]:
    """The compared pairs: in ``order`` (the manifest's) where it names them, else alphabetical."""
    seen = {r.systems for r in rated if r.key.kind in COMPARED}
    pairs: list[Pair] = [(str(x), str(y)) for x, y in order if frozenset((x, y)) in seen]
    named = {frozenset(p) for p in pairs}
    rest = sorted(tuple(sorted(s)) for s in seen if s not in named)
    return pairs + [(x, y) for x, y in rest]


def label(pair: Pair) -> str:
    return f"{pair[0]} vs {pair[1]}"


def coded(winner: str | None, pair: Pair) -> str | None:
    """A preference relative to its pair: first, second or tie (None when unanswered)."""
    if winner is None:
        return None
    if winner == TIE:
        return TIE
    if winner not in pair:
        msg = f"{winner!r} is not one of {pair}"
        raise ValueError(msg)
    return FIRST if winner == pair[0] else SECOND


def _compared(rated: Sequence[Rated], pair: Pair) -> list[Rated]:
    return [r for r in rated if r.key.kind in COMPARED and r.systems == frozenset(pair)]


# ----------------------------------------------------------------------------------- statistics
def bt_strengths(
    wins: NDArray[np.float64], *, max_iter: int = 10_000, tol: float = 1e-10
) -> NDArray[np.float64]:
    """Bradley-Terry strengths (summing to 1) from ``wins[..., i, j]``, the times i was preferred
    to j (a tie counted as half a win for each): the maximum-likelihood estimate by Hunter's (2004)
    MM algorithm. Leading axes are replicates. A system never compared is NaN; one that never won
    goes to 0, as the likelihood does."""
    wins = np.asarray(wins, dtype=float)
    games = wins + np.swapaxes(wins, -1, -2)
    won, played = wins.sum(axis=-1), games.sum(axis=-1)
    strengths = np.where(played > 0, 1.0, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        strengths = strengths / np.nansum(strengths, axis=-1, keepdims=True)
        for _ in range(max_iter):
            together = strengths[..., :, None] + strengths[..., None, :]
            denominator = np.where(games > 0, games / together, 0.0).sum(axis=-1)
            updated = np.where(played > 0, won / denominator, np.nan)
            updated = updated / np.nansum(updated, axis=-1, keepdims=True)
            change = np.abs(updated - strengths)
            strengths = updated
            if not np.any(change > tol):  # NaN (never compared) counts as settled
                break
    return strengths


def krippendorff_alpha(
    units: Iterable[Sequence[Hashable | None]], *, levels: Sequence[Hashable] | None = None
) -> float:
    """Krippendorff's alpha: nominal, or ordinal when ``levels`` orders the values (lowest first).

    A unit holds the values its raters gave (None: not given); a unit with fewer than two values
    cannot be paired and is left out. NaN when the paired values do not vary.
    """
    pairable = [[v for v in unit if v is not None] for unit in units]
    pairable = [unit for unit in pairable if len(unit) >= 2]  # noqa: PLR2004 - a pair of values
    values = {v for unit in pairable for v in unit}
    categories = list(levels) if levels is not None else sorted(values, key=str)
    if not values <= set(categories):
        msg = f"values outside the levels: {sorted(values - set(categories), key=str)}"
        raise ValueError(msg)
    index = {c: i for i, c in enumerate(categories)}
    coincidences = np.zeros((len(categories), len(categories)))
    for unit in pairable:
        for a, first in enumerate(unit):
            for b, second in enumerate(unit):
                if a != b:
                    coincidences[index[first], index[second]] += 1.0 / (len(unit) - 1)
    marginals = coincidences.sum(axis=1)
    total = marginals.sum()
    if levels is None:
        delta = 1.0 - np.eye(len(categories))
    else:  # (n_c + ... + n_k - (n_c + n_k) / 2)^2 between levels c <= k
        cumulative = np.concatenate([[0.0], np.cumsum(marginals)])
        grid = np.arange(len(categories))
        low, high = np.minimum.outer(grid, grid), np.maximum.outer(grid, grid)
        delta = (
            cumulative[high + 1] - cumulative[low] - (marginals[low] + marginals[high]) / 2
        ) ** 2
    expected = (np.outer(marginals, marginals) * delta).sum()
    if total < 2 or expected == 0:  # noqa: PLR2004
        return math.nan
    return float(1.0 - (total - 1) * (coincidences * delta).sum() / expected)


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Cohen's kappa of two raters' labels on the same units (NaN without units or variation)."""
    if len(a) != len(b):
        msg = "both raters must label the same units"
        raise ValueError(msg)
    if not a:
        return math.nan
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / len(a)
    count_a, count_b = Counter(a), Counter(b)
    expected = sum(count_a[c] * count_b[c] for c in count_a) / len(a) ** 2
    return math.nan if expected == 1 else (observed - expected) / (1 - expected)


def kendall_tau_b(x: Sequence[float], y: Sequence[float]) -> float:
    """Kendall's tau-b (ties in either order accounted for); NaN when an order is all ties."""
    if len(x) != len(y):
        msg = "both orders must rank the same systems"
        raise ValueError(msg)
    concordant = discordant = tied_x = tied_y = 0
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            dx, dy = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
            tied_x += dx == 0
            tied_y += dy == 0
            concordant += dx * dy > 0
            discordant += dx * dy < 0
    n_pairs = len(x) * (len(x) - 1) / 2
    denominator = math.sqrt((n_pairs - tied_x) * (n_pairs - tied_y))
    return (concordant - discordant) / denominator if denominator else math.nan


def _interval(estimate: float, replicates: NDArray[np.float64]) -> dict[str, float]:
    finite = replicates[np.isfinite(replicates)]
    tail = (1 - LEVEL) / 2
    low, high = np.quantile(finite, [tail, 1 - tail]) if finite.size else (math.nan, math.nan)
    return {"estimate": float(estimate), "low": float(low), "high": float(high)}


# ------------------------------------------------------------------------------- preferences
@dataclass(frozen=True)
class Tally:
    """One pair's decided judgments per item ([first wins, second wins, ties]) and their weights
    in each bootstrap replicate (items resampled within the pair)."""

    pair: Pair
    items: list[str]
    counts: NDArray[np.float64]  # (items, 3)
    weights: NDArray[np.int64]  # (replicates, items)
    unanswered: int


def tallies(
    rated: Sequence[Rated], pairs: Sequence[Pair], *, n_boot: int, seed: int
) -> list[Tally]:
    """Every pair's decided judgments per item, with bootstrap weights drawn within the pair."""
    rng = np.random.default_rng(seed)
    out = []
    for pair in pairs:
        rows = _compared(rated, pair)
        items = sorted({r.key.item_id for r in rows})
        index = {item: i for i, item in enumerate(items)}
        counts = np.zeros((len(items), 3))
        for r in rows:
            code = coded(r.judgment.winner, pair)
            if code is not None:
                counts[index[r.key.item_id], (FIRST, SECOND, TIE).index(code)] += 1
        n = len(items)
        weights = (
            rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot)
            if n
            else np.zeros((n_boot, 0), dtype=np.int64)
        )
        unanswered = sum(r.judgment.winner is None for r in rows)
        out.append(Tally(pair, items, counts, weights, unanswered))
    return out


def preferences(counts: Sequence[Tally]) -> dict[str, Any]:
    """Per pair: wins, ties, and the second system's win rate among the decided judgments."""
    out = {}
    for t in counts:
        total = t.counts.sum(axis=0)
        replicates = t.weights @ t.counts
        with np.errstate(divide="ignore", invalid="ignore"):
            rates = replicates[:, 1] / (replicates[:, 0] + replicates[:, 1])
        decided = total[0] + total[1]
        out[label(t.pair)] = {
            "first": t.pair[0],
            "second": t.pair[1],
            "items": len(t.items),
            "judgments": int(total.sum()),
            "unanswered": t.unanswered,
            "wins": {t.pair[0]: int(total[0]), t.pair[1]: int(total[1])},
            "ties": int(total[2]),
            "second_win_rate": _interval(total[1] / decided if decided else math.nan, rates),
        }
    return out


def bradley_terry(
    counts: Sequence[Tally], systems: Sequence[str]
) -> tuple[dict[str, Any], NDArray[np.float64]]:
    """Strengths with intervals, and their bootstrap replicates (replicates x systems)."""
    index = {s: i for i, s in enumerate(systems)}
    n_boot = counts[0].weights.shape[0] if counts else 0
    wins = np.zeros((len(systems), len(systems)))
    replicate_wins = np.zeros((n_boot, len(systems), len(systems)))
    for t in counts:
        i, j = index[t.pair[0]], index[t.pair[1]]
        for target, c in ((wins, t.counts.sum(axis=0)), (replicate_wins, t.weights @ t.counts)):
            target[..., i, j] += c[..., 0] + c[..., 2] / 2
            target[..., j, i] += c[..., 1] + c[..., 2] / 2
    point = bt_strengths(wins)
    replicates = bt_strengths(replicate_wins)
    strengths = {s: _interval(point[i], replicates[:, i]) for s, i in index.items()}
    order = sorted(
        (s for s in systems if math.isfinite(point[index[s]])), key=lambda s: -point[index[s]]
    )
    report = {"strengths": strengths, "order": order, "judgments": int(wins.sum())}
    return report, replicates


# ----------------------------------------------------------------------------------- raters
def _by_item(rows: Iterable[Rated]) -> dict[str, list[Rated]]:
    out: dict[str, list[Rated]] = defaultdict(list)
    for r in rows:
        out[r.key.item_id].append(r)
    return out


def inter_rater(rated: Sequence[Rated], pairs: Sequence[Pair]) -> dict[str, Any]:
    """Krippendorff's alpha on the items two (or more) raters judged."""
    preference_units: dict[str, list[list[str | None]]] = {}
    usability_units: list[list[Rating | None]] = []
    agreed = []
    for pair in pairs:
        units = []
        for rows in _by_item(_compared(rated, pair)).values():
            if len({r.key.rater for r in rows}) < 2:  # noqa: PLR2004 - overlap: two raters
                continue
            unit = [coded(r.judgment.winner, pair) for r in rows]
            units.append(unit)
            given = [c for c in unit if c is not None]
            if len(given) >= 2:  # noqa: PLR2004
                agreed.append(len(set(given)) == 1)
            usability_units += [[r.judgment.ratings.get(s) for r in rows] for s in pair]
        preference_units[label(pair)] = units
    pooled = [u for units in preference_units.values() for u in units]
    return {
        "items": len(pooled),
        "preference": {
            "alpha_nominal": krippendorff_alpha(pooled),
            "agreement": float(np.mean(agreed)) if agreed else math.nan,
            "by_pair": {
                name: {"items": len(units), "alpha_nominal": krippendorff_alpha(units)}
                for name, units in preference_units.items()
            },
        },
        "usability": {
            "units": len(usability_units),
            "alpha_ordinal": krippendorff_alpha(usability_units, levels=RATING_ORDER),
        },
    }


def _share(flags: Sequence[bool]) -> float:
    return float(np.mean(flags)) if flags else math.nan


def intra_rater(rated: Sequence[Rated]) -> dict[str, Any]:
    """Per rater: duplicates given the same preference (and usability) as the first time."""
    first = {(r.key.rater, r.key.item_id): r.judgment for r in rated if r.key.kind == "main"}
    same: dict[str, list[bool]] = defaultdict(list)
    same_use: dict[str, list[bool]] = defaultdict(list)
    for r in rated:
        if r.key.kind != "duplicate" or (r.key.rater, r.key.item_id) not in first:
            continue
        before, after = first[r.key.rater, r.key.item_id], r.judgment
        if before.winner is not None and after.winner is not None:
            same[r.key.rater].append(before.winner == after.winner)
        ratings = [before.ratings.get(s) for s in r.systems] + [
            after.ratings.get(s) for s in r.systems
        ]
        if None not in ratings:
            same_use[r.key.rater].append(
                all(before.ratings[s] == after.ratings[s] for s in r.systems)
            )
    raters = sorted(set(same) | set(same_use))
    by_rater = {
        rater: {
            "pairs": len(same[rater]),
            "same_preference": _share(same[rater]),
            "same_usability": _share(same_use[rater]),
        }
        for rater in raters
    }
    every = [x for rater in raters for x in same[rater]]
    every_use = [x for rater in raters for x in same_use[rater]]
    return {
        "pairs": len(every),
        "same_preference": _share(every),
        "same_usability": _share(every_use),
        "by_rater": by_rater,
    }


def attention_checks(rated: Sequence[Rated]) -> dict[str, Any]:
    """Per rater: attention checks shown, answered and passed (the untouched record chosen)."""
    rows: dict[str, list[Judgment]] = defaultdict(list)
    for r in rated:
        if r.key.kind == "attention":
            rows[r.key.rater].append(r.judgment)

    def summary(judgments: Sequence[Judgment]) -> dict[str, Any]:
        answered = [j for j in judgments if j.winner is not None]
        passed = sum(bool(j.attention_passed) for j in answered)
        return {
            "rows": len(judgments),
            "answered": len(answered),
            "passed": passed,
            "pass_rate": passed / len(answered) if answered else math.nan,
        }

    every = [j for judgments in rows.values() for j in judgments]
    return {**summary(every), "by_rater": {rater: summary(rows[rater]) for rater in sorted(rows)}}


# -------------------------------------------------------------------------------- usability
def _problem(judgment: Judgment, system: str) -> tuple[str, str] | None:
    """(tag, label) of the problem named for a system's record; その他 has the tag "other"."""
    tag, picked = judgment.problems.get(system), judgment.problem_labels.get(system)
    label = picked if picked is not None else (PROBLEM_LABELS[tag] if tag is not None else None)
    if label is None or label == NO_PROBLEM:
        return None
    return (tag.value if tag is not None else OTHER_TAG, label)


def usability(rated: Sequence[Rated], systems: Sequence[str]) -> dict[str, Any]:
    """Per system: how its records were rated, and the problems named."""
    out = {}
    for system in systems:
        rows = [r.judgment for r in rated if r.key.kind in COMPARED and system in r.systems]
        ratings = Counter(j.ratings[system] for j in rows if j.ratings.get(system) is not None)
        problems = Counter(p for j in rows if (p := _problem(j, system)) is not None)
        n = sum(ratings.values())
        out[system] = {
            "rated": n,
            "counts": {r.value: ratings[r] for r in RATING_ORDER},
            "shares": {r.value: ratings[r] / n if n else math.nan for r in RATING_ORDER},
            "problems": [
                {"tag": tag, "label": name, "n": c} for (tag, name), c in problems.most_common()
            ],
        }
    return out


def comments(rated: Sequence[Rated]) -> list[dict[str, Any]]:
    """Every free-text comment (all kinds of rows), with its row unblinded."""
    out = []
    for r in rated:
        text = (r.judgment.comment or "").strip()
        if not text:
            continue
        k = r.key
        out.append({
            "rater": k.rater,
            "workbook": k.workbook,
            "row": k.row,
            "item_id": k.item_id,
            "kind": k.kind,
            "system_a": k.system_a,
            "system_b": k.system_b,
            "winner": r.judgment.winner,
            "ratings": {s: (v.value if v is not None else None) for s, v in r.judgment.ratings.items()},
            "problems": {s: r.judgment.problem_labels.get(s) for s in (k.system_a, k.system_b)},
            "comment": text,
        })  # fmt: skip
    return out


# ------------------------------------------------------------------- automatic evaluation
def metric_values(
    report: Mapping[str, Any],
    metric: str,
    systems: Mapping[str, tuple[str, str]] = METRIC_SYSTEMS,
) -> dict[str, float]:
    """Each study system's value of ``metric``: from a progress metrics.json (the greedy answers,
    or ``selection``: the deployed record), else from ``{metric: {system: value}}``."""
    if isinstance(report.get("systems"), list):
        by_id = {str(s["id"]): s for s in report["systems"]}
        values: dict[str, Any] = {}
        for system, (source, mode) in systems.items():
            entry = by_id.get(source, {})
            block = (
                entry.get("greedy", {})
                if mode == "greedy"
                else entry.get("selection", {}).get("metrics", {})
            )
            values[system] = block.get(metric)
    else:
        values = dict(report.get(metric) or {})
    out = {}
    for system, value in values.items():
        number = value.get("estimate") if isinstance(value, Mapping) else value
        if isinstance(number, int | float) and math.isfinite(number):
            out[system] = float(number)
    return out


def order_agreement(
    bt: Mapping[str, Any],
    replicates: NDArray[np.float64],
    systems: Sequence[str],
    values: Mapping[str, float],
    *,
    higher_is_better: bool = True,
) -> dict[str, Any]:
    """Kendall's tau-b between the Bradley-Terry order and a metric's (oriented: +1 = same)."""
    strengths = {s: bt["strengths"][s]["estimate"] for s in systems}
    shared = [s for s in systems if s in values and math.isfinite(strengths[s])]
    out: dict[str, Any] = {
        "systems": shared,
        "values": {s: values[s] for s in shared},
        "higher_is_better": higher_is_better,
    }
    if len(shared) < 2:  # noqa: PLR2004
        return {**out, "tau": math.nan}
    oriented = [values[s] if higher_is_better else -values[s] for s in shared]
    columns = [systems.index(s) for s in shared]
    taus = np.array(
        [
            kendall_tau_b(list(rep[columns]), oriented)
            for rep in replicates
            if np.all(np.isfinite(rep[columns]))
        ]
    )
    tau = kendall_tau_b([strengths[s] for s in shared], oriented)
    return {
        **out,
        "tau": tau,
        "replicates": _interval(tau, taus),
        "share_tau_1": float(np.mean(taus == 1)) if taus.size else math.nan,
    }


def read_judge(
    path: Path, *, name: str | None = None, dimension: str = "overall"
) -> dict[tuple[str, frozenset[str]], str]:
    """``(item, pair) -> winner`` (a system or "tie") from an LLM judge.

    A ``.jsonl`` holds ``{item_id, system_a, system_b, winner}`` rows (winner a system, "tie", or
    null: no verdict, left out). Anything else is H5's per-photograph records
    (``{item: {judge: {dimension: E14 | E7 | undecided | identical}}}``, E14's deployed record
    against E7's greedy one) read for judge ``name`` (default: the first one listed, H5's primary
    judge in the shipped configs) on ``dimension``; undecided and identical count as a tie.
    """
    text = path.read_text(encoding="utf-8")
    out: dict[tuple[str, frozenset[str]], str] = {}
    if path.suffix == ".jsonl":
        for line in text.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            pair = frozenset((str(row["system_a"]), str(row["system_b"])))
            winner = row.get("winner")
            if winner is None:
                continue
            if winner != TIE and winner not in pair:
                msg = f"{path.name}: winner {winner!r} is not one of {sorted(pair)}"
                raise ValueError(msg)
            out[str(row["item_id"]), pair] = str(winner)
        return out
    records = json.loads(text)
    if name is None:
        name = next((next(iter(judges)) for judges in records.values() if judges), None)
    for item_id, judges in records.items():
        outcome = (judges.get(name) or {}).get(dimension)
        if outcome in H5_OUTCOMES:
            out[str(item_id), H5_PAIR] = H5_OUTCOMES[outcome]
    return out


def judge_agreement(
    rated: Sequence[Rated], pairs: Sequence[Pair], judge: Mapping[tuple[str, frozenset[str]], str]
) -> dict[str, Any]:
    """Cohen's kappa between each expert judgment and the judge's verdict on its item and pair."""
    every: list[tuple[str, str]] = []
    by_pair: dict[str, dict[str, Any]] = {}
    for pair in pairs:
        codes = []
        for r in _compared(rated, pair):
            verdict = judge.get((r.key.item_id, frozenset(pair)))
            expert = coded(r.judgment.winner, pair)
            if verdict is not None and expert is not None:
                codes.append((expert, str(coded(verdict, pair))))
        if codes:
            experts, judges = zip(*codes, strict=True)
            by_pair[label(pair)] = {
                "judgments": len(codes),
                "kappa": cohen_kappa(experts, judges),
                "agreement": _share([a == b for a, b in codes]),
            }
        every += codes
    experts, judges = (list(x) for x in zip(*every, strict=True)) if every else ([], [])
    table = {
        e: {j: sum(c == (e, j) for c in every) for j in (FIRST, SECOND, TIE)}
        for e in (FIRST, SECOND, TIE)
    }
    return {
        "judgments": len(every),
        "kappa": cohen_kappa(experts, judges),
        "agreement": _share([a == b for a, b in every]),
        "table": table,
        "by_pair": by_pair,
    }


# ----------------------------------------------------------------------------------- report
def _kendall(
    bt: Mapping[str, Any],
    replicates: NDArray[np.float64],
    systems: Sequence[str],
    metrics: Mapping[str, Any],
    metric_names: Sequence[str],
    metric_systems: Mapping[str, tuple[str, str]],
) -> dict[str, Any]:
    return {
        name: order_agreement(
            bt,
            replicates,
            systems,
            metric_values(metrics, name, metric_systems),
            higher_is_better=name not in LOWER_IS_BETTER,
        )
        for name in metric_names
    }


# ------------------------------------------------------------------------------- sensitivity
def read_bridges(path: Path) -> dict[str, str]:
    """Item id -> bridge (``meta.bridge``) of an items file (the study's rows.jsonl)."""
    out = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            bridge = (row.get("meta") or {}).get("bridge")
            if bridge:
                out[str(row["id"])] = str(bridge)
    return out


def familiar_rows(
    rated: Sequence[Rated], bridges: Mapping[str, str] | None = None
) -> tuple[set[tuple[str, int]], int]:
    """The rows (workbook, row) of bridges their rater knows, and how many comments said so.

    A comment with ``FAMILIAR`` marks its rater's rows of the same bridge (``bridges``: item ->
    bridge), or of the same item when the item's bridge is not known.
    """
    table = bridges or {}

    def place(r: Rated) -> str:
        return table.get(r.key.item_id, r.key.item_id)

    marked = [r for r in rated if FAMILIAR in (r.judgment.comment or "")]
    known = {(r.key.rater, place(r)) for r in marked}
    rows = {(r.key.workbook, r.key.row) for r in rated if (r.key.rater, place(r)) in known}
    return rows, len(marked)


def sensitivity(  # noqa: PLR0913 - the analysis's own options, passed through
    rated: Sequence[Rated],
    pairs: Sequence[Pair],
    *,
    without_raters: Sequence[str] = (),
    bridges: Mapping[str, str] | None = None,
    n_boot: int = 10_000,
    seed: int = 0,
    metrics: Mapping[str, Any] | None = None,
    metric_names: Sequence[str] = DEFAULT_METRICS,
    metric_systems: Mapping[str, tuple[str, str]] = METRIC_SYSTEMS,
) -> dict[str, Any]:
    """The preferences, Bradley-Terry and (with ``metrics``) Kendall's tau again on fewer rows:
    without each rater of ``without_raters``, and without the bridges a rater knows."""
    systems = list(dict.fromkeys(s for pair in pairs for s in pair))
    known, marked = familiar_rows(rated, bridges)
    subsets: dict[str, tuple[list[Rated], dict[str, Any]]] = {
        f"without_{rater}": ([r for r in rated if r.key.rater != rater], {"rater": rater})
        for rater in without_raters
    }
    subsets["without_familiar"] = (
        [r for r in rated if (r.key.workbook, r.key.row) not in known],
        {"marked": marked, "by_bridge": bridges is not None},
    )
    out: dict[str, Any] = {}
    for name, (rows, about) in subsets.items():
        counts = tallies(rows, pairs, n_boot=n_boot, seed=seed)
        bt, replicates = bradley_terry(counts, systems)
        entry: dict[str, Any] = {
            **about,
            "left_out": len(rated) - len(rows),
            "pairs": preferences(counts),
            "bradley_terry": bt,
        }
        if metrics is not None:
            entry["kendall"] = _kendall(
                bt, replicates, systems, metrics, metric_names, metric_systems
            )
        out[name] = entry
    return out


def analyse(  # noqa: PLR0913 - every option of the command line
    rated: Sequence[Rated],
    pairs: Sequence[Pair],
    *,
    n_boot: int = 10_000,
    seed: int = 0,
    judge: Mapping[tuple[str, frozenset[str]], str] | None = None,
    metrics: Mapping[str, Any] | None = None,
    metric_names: Sequence[str] = DEFAULT_METRICS,
    metric_systems: Mapping[str, tuple[str, str]] = METRIC_SYSTEMS,
    without_raters: Sequence[str] = (),
    bridges: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Everything of the module docstring, for the rows of the returned workbooks."""
    systems = list(dict.fromkeys(s for pair in pairs for s in pair))
    counts = tallies(rated, pairs, n_boot=n_boot, seed=seed)
    bt, replicates = bradley_terry(counts, systems)
    kinds = Counter(r.key.kind for r in rated)
    report: dict[str, Any] = {
        "rows": {
            "returned": len(rated),
            "by_kind": dict(sorted(kinds.items())),
            "complete": sum(r.judgment.complete for r in rated),
            "unanswered": sum(r.judgment.winner is None for r in rated),
        },
        "pairs": preferences(counts),
        "bradley_terry": bt,
        "raters": {
            "inter": inter_rater(rated, pairs),
            "intra": intra_rater(rated),
            "attention": attention_checks(rated),
        },
        "usability": usability(rated, systems),
        "comments": comments(rated),
        "sensitivity": sensitivity(
            rated,
            pairs,
            without_raters=without_raters,
            bridges=bridges,
            n_boot=n_boot,
            seed=seed,
            metrics=metrics,
            metric_names=metric_names,
            metric_systems=metric_systems,
        ),
    }
    automatic: dict[str, Any] = {}
    if metrics is not None:
        automatic["kendall"] = _kendall(
            bt, replicates, systems, metrics, metric_names, metric_systems
        )
    if judge is not None:
        automatic["judge"] = judge_agreement(rated, pairs, judge)
    if automatic:
        report["automatic"] = automatic
    return report


def _fmt(x: float | None, digits: int = 3) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{digits}f}"


def _ci(interval: Mapping[str, float]) -> str:
    return f"{_fmt(interval['estimate'])}（{_fmt(interval['low'])}–{_fmt(interval['high'])}）"


def render(report: Mapping[str, Any]) -> str:
    """A short Japanese summary of ``analysis.json``."""
    rows, raters = report["rows"], report["raters"]
    lines = [f"# {report['title']}", "", f"> {report['provenance']}", ""]
    if report["workbooks"]["missing"]:
        lines += [
            f"未回収のファイル：{'、'.join(report['workbooks']['missing'])}（除いて集計）。",
            "",
        ]
    lines += [f"回答の行 {rows['returned']:,}（すべて答えた行 {rows['complete']:,}、Q1 が空の行 "
              f"{rows['unanswered']:,}）。比べるのは本番と重ねた行で、同じ人への再提示と注意力の確認は除く。", "",
              "## 一対比較（Q1）", "",
              "| 組 | 項目 | 前の系の勝ち | 後の系の勝ち | 同程度 | 後の系の勝率（95% 区間） |",
              "|---|---|---|---|---|---|"]  # fmt: skip
    for name, p in report["pairs"].items():
        wins = p["wins"]
        lines.append(f"| {name} | {p['items']} | {p['first']} {wins[p['first']]} | "
                     f"{p['second']} {wins[p['second']]} | {p['ties']} | "
                     f"{p['second']} {_ci(p['second_win_rate'])} |")  # fmt: skip
    left_out = report.get("identical_left_out") or {}
    if left_out:
        lines += ["", "記録が同じため出さなかった項目（両方の記録がある項目のうち。勝率と強さは記録が違う項目での値）："
                  + "、".join(f"{name} {p['identical']:,} / {p['both']:,}" for name, p in left_out.items())
                  + "。"]  # fmt: skip
    bt = report["bradley_terry"]
    lines += ["", "## Bradley–Terry の強さ（合計 1、同程度は双方に半勝、95% 区間）", "",
              "| 系 | 強さ |", "|---|---|"]  # fmt: skip
    lines += [f"| {s} | {_ci(bt['strengths'][s])} |" for s in bt["order"]]
    inter, intra, attention = raters["inter"], raters["intra"], raters["attention"]
    lines += ["", "## 評価者", "",
              f"- 評価者間（2 人が見た {inter['items']} 項目）：Q1 の α（名義）= "
              f"{_fmt(inter['preference']['alpha_nominal'])}、一致率 {_fmt(inter['preference']['agreement'])}；"
              f"使いやすさの α（順序）= {_fmt(inter['usability']['alpha_ordinal'])}。",
              f"- 同じ人の一貫性（A・B を入れ替えた再提示 {intra['pairs']} 件）：同じ選択 "
              f"{_fmt(intra['same_preference'])}、同じ使いやすさ {_fmt(intra['same_usability'])}。",
              f"- 注意力の確認：答えた {attention['answered']} 件のうち {attention['passed']} 件で正解（"
              + "、".join(f"{rater} {a['passed']}/{a['answered']}"
                         for rater, a in attention["by_rater"].items()) + "）。", "",
              "## 使いやすさ（Q2・Q3）", "",
              "| 系 | 件数 | " + " | ".join(RATING_LABELS[r] for r in RATING_ORDER) + " | 主な問題（Q4） |",
              "|---|---|---|---|---|---|"]  # fmt: skip
    for system, u in report["usability"].items():
        problems = "、".join(f"{p['label']} {p['n']}" for p in u["problems"]) or "—"
        shares = " | ".join(_fmt(u["shares"][r.value]) for r in RATING_ORDER)
        lines.append(f"| {system} | {u['rated']} | {shares} | {problems} |")
    automatic = report.get("automatic", {})
    if automatic:
        lines += ["", "## 自動評価との一致", ""]
    for name, k in automatic.get("kendall", {}).items():
        if len(k["systems"]) < 2:  # noqa: PLR2004
            lines.append(f"- {name}：比べられる系が 2 つ未満")
            continue
        lines.append(f"- {name}：Bradley–Terry の順位との Kendall τ = {_fmt(k['tau'], 2)}"
                     f"（{'、'.join(k['systems'])}。強さの bootstrap で τ = 1 の割合 "
                     f"{_fmt(k['share_tau_1'], 2)}）")  # fmt: skip
    if "judge" in automatic:
        j = automatic["judge"]
        lines.append(f"- LLM 判定者との一致（同じ項目と組の {j['judgments']} 件）：Cohen の κ = "
                     f"{_fmt(j['kappa'])}、一致率 {_fmt(j['agreement'])}")  # fmt: skip
    lines += _render_sensitivity(report.get("sensitivity") or {})
    notes = report.get("comments") or []
    if notes:
        lines += ["", f"## コメント（{len(notes)} 件、A・B を系に戻したもの）", ""]
    for c in notes:
        a, b = c["system_a"], c["system_b"]
        rating = "・".join(f"{s} {RATING_TEXT.get(c['ratings'].get(s), '—')}" for s in (a, b))
        text = " / ".join(part.strip() for part in c["comment"].splitlines() if part.strip())
        lines.append(f"- {c['workbook']} No {c['row']}（{c['kind']}、A {a}・B {b}、Q1 "
                     f"{c['winner'] or '—'}、{rating}）：{text}")  # fmt: skip
    return "\n".join(lines) + "\n"


def _render_sensitivity(blocks: Mapping[str, Any]) -> list[str]:
    """The sensitivity section of ``render``: one table row per subset that left rows out."""
    if not blocks:
        return []
    lines = ["", "## 感度分析（一部の行を除いた同じ比較）", ""]
    familiar = blocks.get("without_familiar")
    if familiar is not None and not familiar["left_out"]:
        lines += [f"コメントに「{FAMILIAR}」と書かれた行は無かった。", ""]
    shown = {name: b for name, b in blocks.items() if b["left_out"]}
    if not shown:
        return lines
    pair_names = list(next(iter(shown.values()))["pairs"])
    lines += [
        "| 除いた行 | 行数 | "
        + " | ".join(f"{name}：後の系の勝率" for name in pair_names)
        + " | Bradley–Terry の順 |",
        "|---|---|" + "---|" * len(pair_names) + "---|",
    ]
    whats = {}
    for name, b in shown.items():
        if "rater" in b:
            whats[name] = f"{b['rater']} の行"
        else:
            scope = "同じ橋" if b["by_bridge"] else "同じ項目"
            whats[name] = f"見覚えのある橋（コメント {b['marked']} 件と、その評価者の{scope}の行）"
        rates = " | ".join(
            f"{p['second']} {_ci(p['second_win_rate'])}" for p in b["pairs"].values()
        )
        order = " > ".join(b["bradley_terry"]["order"])
        lines.append(f"| {whats[name]} | {b['left_out']} | {rates} | {order} |")
    for name, b in shown.items():
        taus = "、".join(
            f"{metric} {_fmt(k['tau'], 2)}" for metric, k in (b.get("kendall") or {}).items()
        )
        if taus:
            lines.append(f"- {whats[name]}を除いた Kendall τ：{taus}")
    return lines


def _metric_systems(overrides: Sequence[str]) -> dict[str, tuple[str, str]]:
    systems = dict(METRIC_SYSTEMS)
    for entry in overrides:
        system, _, target = entry.partition("=")
        source, _, mode = target.partition(":")
        if not system or not source or mode not in ("", "greedy", "selection"):
            msg = f"--metric-system {entry!r}: use SYSTEM=ID[:greedy|:selection]"
            raise ValueError(msg)
        systems[system] = (source, mode or "greedy")
    return systems


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--answers", type=Path, required=True, help="the returned workbooks")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="default: manifest.json beside the key")
    parser.add_argument("--judge", type=Path, help="H5 records (JSON) or judgments (JSONL)")
    parser.add_argument("--judge-name", help="the judge in H5 records (default: the first)")
    parser.add_argument("--judge-dimension", default="overall")
    parser.add_argument("--metrics", type=Path, help="a progress metrics.json")
    parser.add_argument("--metric", action="append", help=f"default: {', '.join(DEFAULT_METRICS)}")
    parser.add_argument(
        "--metric-system",
        action="append",
        default=[],
        metavar="SYSTEM=ID[:MODE]",
        help="where a system's metric is (default: E1=E1, E7=E7, E14=E14-600:selection)",
    )
    parser.add_argument(
        "--without-rater",
        action="append",
        default=[],
        metavar="RATER",
        help="repeat the comparisons without this rater's rows (the pilot's rater)",
    )
    parser.add_argument(
        "--items", type=Path, help="the study's rows.jsonl: a known bridge leaves out all its rows"
    )
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    key = read_key(args.key)
    unknown = sorted(set(args.without_rater) - {k.rater for k in key})
    if unknown:
        parser.error(f"--without-rater: the key has no rater {unknown}")
    manifest_path = args.manifest or args.key.parent / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    )
    answers, missing = read_answers(args.answers, key)
    rated = rated_rows(key, answers)
    pairs = study_pairs(rated, manifest.get("pairs", ()))
    judge = None
    if args.judge is not None:
        judge = read_judge(args.judge, name=args.judge_name, dimension=args.judge_dimension)
    metrics = None
    if args.metrics is not None:
        metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    report = analyse(
        rated,
        pairs,
        n_boot=args.n_boot,
        seed=args.seed,
        judge=judge,
        metrics=metrics,
        metric_names=args.metric or DEFAULT_METRICS,
        metric_systems=_metric_systems(args.metric_system),
        without_raters=args.without_rater,
        bridges=read_bridges(args.items) if args.items is not None else None,
    )
    when = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M")
    report = {
        "title": f"{manifest.get('title', '専門家評価')}：分析",
        "provenance": f"{when} に `python -m cgm_ml.expert.analysis`（鍵 `{args.key.name}`、"
        f"B = {args.n_boot:,}、seed {args.seed}）で作成。",
        "workbooks": {"returned": sorted(answers), "missing": missing},
        "pair_order": [list(p) for p in pairs],
        "identical_left_out": (
            manifest.get("pair_population", {})
            if manifest.get("design", {}).get("skip_identical")
            else {}
        ),
        **report,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "analysis.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    (args.out / "analysis.md").write_text(render(report), encoding="utf-8")
    print(f"wrote {args.out / 'analysis.json'} and analysis.md")


if __name__ == "__main__":
    main()
