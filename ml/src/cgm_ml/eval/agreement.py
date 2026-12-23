r"""Do models fail on the same photographs, and where? The JSCE paper's J1-J3 (pre-registration).

    cd ml && PYTHONPATH=src:../alg uv run --group dev \\
        python -m cgm_ml.eval.agreement --config configs/jsce_val.yaml \\
        --out ../docs/research/measurements/jsce/val

The config names groups of systems scored on the same photographs (e.g. four base models before
training and the same four after SFT), a baseline in the last group and the equivalence margin:

- **J1**: each system of the last group against the baseline (paired, same photographs): the
  difference in damage-type accuracy and in grade QWK with its 90% interval; equivalent when the
  interval lies within +/- margin (two one-sided tests at 5%).
- **J2**: whether a photograph's damage type is right, for each system. Per group: agreement of
  every pair (Cohen's kappa) and its mean, how many systems are wrong on a photograph, the share of
  photographs all of them get wrong against the share if they erred independently (the product of
  their error rates), and how often those all-wrong photographs get the same wrong answer. Across
  groups: the mean kappa of the last group minus that of the first, with its interval. Also, per
  system, the share of the photographs it gets wrong that all the others get wrong too (all wrong
  over its error rate): unlike the ratio to independence, it does not grow as the error rates fall
  (added 2026-10-24 after the co-author's review, pre-registration change log).
- **J3**: for each system of the last group, recall per damage type (types with at least
  ``min_support`` photographs), accuracy per member class and by whether the grade changed since
  the previous inspection, and the most frequent confusions. Also where a reviewer would look: the
  answers sorted by how often they are wrong (``review_order`` in the config fixes the order, e.g.
  from val for the test split; otherwise it comes from these photographs, an optimistic look), and
  for the first m answers the share of records reviewed and the share of the type errors caught.
- **Findings** (A8): on the photographs with damage, how often a system's written finding is the
  inspector's, character for character, and their character 3-gram F-score, for every system; and
  how many of the inspectors' findings are the one-sentence form "<member>に<damage>が見られる。"
  (added 2026-10-24: why the exact matches are many).
- **The records' own variation**: on the photographs whose previous grade is known, the grade
  agreement with the record (exact and QWK) of copying the previous grade and of each system of the
  last group answering from the photograph alone; and the same on those whose finding states no
  progression, where copying is the inspector agreeing with their earlier self, the human ceiling of
  ``cgm_ml.eval.baselines`` (descriptive, added 2026-10-21 before any test result). Again without
  the photographs graded a (no damage) both times, which agree trivially (added 2026-10-24).

Every interval comes from the cluster bootstrap over the photographs' sites (``meta.cluster``),
from per-site counts: the correctness pattern of all systems on a photograph is one of 2^k cells,
so every J2 statistic is a function of the per-site cell counts. Writes ``agreement.json`` and
``agreement.md``. Test outputs stay sealed until G4: point the config at val outputs until then.
"""

import argparse
import dataclasses
import itertools
import json
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

from alg.core.inspection_record.schema import DEGREES, Progression, Setting, parse_completion
from alg.core.inspection_record.taxonomy import NO_DAMAGE, family_of
from cgm_ml.eval.score import ScoredRow, metric_matrices, read_outputs, score_rows
from cgm_ml.eval.statistics import (
    Interval,
    accuracy,
    bootstrap_metric,
    confusion_by_cluster,
    paired_bootstrap,
    quadratic_weighted_kappa,
)

INVALID = "<invalid>"
# The inspectors' usual finding, one sentence: "<member>に<damage>が見られる。"
FINDING_TEMPLATE = re.compile(r"^[^。、]{1,15}に[^。]{1,25}が見られる。$")


@dataclass(frozen=True)
class Config:
    """Groups of systems (id -> outputs) on the same items, the J1 baseline and margin."""

    title: str
    items: Path
    groups: dict[str, dict[str, Path]]
    labels: dict[str, str]
    baseline: str
    margin: float = 0.02
    n_boot: int = 10_000
    min_support: int = 50
    review_order: tuple[str, ...] = ()


def load_config(path: Path) -> Config:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = (path.parent / raw.get("root", ".")).resolve()
    groups = {
        g: {sid: root / out for sid, out in systems.items()}
        for g, systems in raw["groups"].items()
    }
    ids = [sid for systems in groups.values() for sid in systems]
    if len(set(ids)) != len(ids):
        msg = f"a system id appears twice: {ids}"
        raise ValueError(msg)
    last = list(groups)[-1]
    if raw["baseline"] not in groups[last]:
        msg = f"baseline {raw['baseline']} is not in the last group ({last})"
        raise ValueError(msg)
    return Config(
        title=raw["title"],
        items=root / raw["items"],
        groups=groups,
        labels={sid: raw.get("labels", {}).get(sid, sid) for sid in ids},
        baseline=raw["baseline"],
        margin=float(raw.get("margin", 0.02)),
        n_boot=int(raw.get("n_boot", 10_000)),
        min_support=int(raw.get("min_support", 50)),
        review_order=tuple(raw.get("review_order", ())),
    )


def predicted_type(row: ScoredRow) -> str:
    return (row.score.pred_type if row.score.format_ok else None) or INVALID


def type_correct(rows: Sequence[ScoredRow]) -> NDArray[np.bool_]:
    return np.array([predicted_type(r) == r.gold_type for r in rows])


# --- J2: correctness patterns ------------------------------------------------------------------


def pattern_counts(
    correct: NDArray[np.bool_], clusters: Sequence[str]
) -> tuple[list[str], NDArray[np.float64]]:
    """Per-site counts of the 2^k correctness patterns, shape (sites, 1, 2^k).

    ``correct`` is (systems, photographs); bit i of a pattern is set when system i is wrong.
    """
    k, n = correct.shape
    cells = (~correct).astype(np.int64).T @ (1 << np.arange(k))
    names = sorted(set(clusters))
    index = {c: i for i, c in enumerate(names)}
    counts = np.zeros((len(names), 1, 2**k))
    for cell, c in zip(cells, clusters, strict=True):
        counts[index[c], 0, cell] += 1
    return names, counts


def _wrong(k: int, i: int) -> NDArray[np.bool_]:
    """Which of the 2^k cells have system i wrong."""
    return (np.arange(2**k) >> i) & 1 == 1


def error_rate(i: int, k: int) -> Callable[[NDArray[np.float64]], float]:
    def metric(m: NDArray[np.float64]) -> float:
        c = m.reshape(-1)
        return float(c[_wrong(k, i)].sum() / c.sum()) if c.sum() else float("nan")

    return metric


def kappa(i: int, j: int, k: int) -> Callable[[NDArray[np.float64]], float]:
    """Cohen's kappa of two systems' correctness, from the pooled cell counts."""

    def metric(m: NDArray[np.float64]) -> float:
        c = m.reshape(-1)
        total = c.sum()
        if not total:
            return float("nan")
        wi, wj = _wrong(k, i), _wrong(k, j)
        agree = c[wi == wj].sum() / total
        pi, pj = c[wi].sum() / total, c[wj].sum() / total
        expected = pi * pj + (1 - pi) * (1 - pj)
        return float((agree - expected) / (1 - expected)) if expected < 1 else float("nan")

    return metric


def mean_kappa(members: Sequence[int], k: int) -> Callable[[NDArray[np.float64]], float]:
    pairs = [kappa(i, j, k) for i, j in itertools.combinations(members, 2)]
    return lambda m: float(np.mean([p(m) for p in pairs]))


def all_wrong(members: Sequence[int], k: int) -> Callable[[NDArray[np.float64]], float]:
    """Share of photographs that every system of ``members`` gets wrong."""

    def metric(m: NDArray[np.float64]) -> float:
        c = m.reshape(-1)
        cells = np.all([_wrong(k, i) for i in members], axis=0)
        return float(c[cells].sum() / c.sum()) if c.sum() else float("nan")

    return metric


def independent_all_wrong(
    members: Sequence[int], k: int
) -> Callable[[NDArray[np.float64]], float]:
    """The share all of ``members`` would get wrong if each erred independently at its own rate."""
    rates = [error_rate(i, k) for i in members]
    return lambda m: float(np.prod([r(m) for r in rates]))


def all_wrong_given_wrong(
    members: Sequence[int], i: int, k: int
) -> Callable[[NDArray[np.float64]], float]:
    """Of the photographs system ``i`` gets wrong, the share every system of ``members`` gets wrong."""
    every, rate = all_wrong(members, k), error_rate(i, k)

    def metric(m: NDArray[np.float64]) -> float:
        r = rate(m)
        return float(every(m) / r) if r else float("nan")

    return metric


def _as_dict(interval: Interval) -> dict[str, float]:
    return {"estimate": interval.estimate, "low": interval.low, "high": interval.high}


def _per_site(values: Sequence[Sequence[float]], clusters: Sequence[str]) -> NDArray[np.float64]:
    """Per-site sums of per-photograph rows of numbers, shape (sites, 1, width)."""
    names = sorted(set(clusters))
    index = {c: i for i, c in enumerate(names)}
    out = np.zeros((len(names), 1, len(values[0]) if values else 0))
    for row, c in zip(values, clusters, strict=True):
        out[index[c], 0] += row
    return out


def _ratio(m: NDArray[np.float64]) -> float:
    """The first column over the second (e.g. right answers over photographs)."""
    a, b = m.reshape(-1)[:2]
    return float(a / b) if b else float("nan")


def group_agreement(
    scored: Mapping[str, Sequence[ScoredRow]], clusters: Sequence[str], n_boot: int, seed: int = 0
) -> dict[str, Any]:
    """J2 for one group of systems on the same photographs."""
    ids = list(scored)
    k = len(ids)
    correct = np.stack([type_correct(scored[s]) for s in ids])
    _, counts = pattern_counts(correct, clusters)
    every = list(range(k))

    def interval(metric: Callable[[NDArray[np.float64]], float]) -> dict[str, float]:
        return _as_dict(bootstrap_metric(counts, metric, n_boot=n_boot, seed=seed))

    n_wrong = (~correct).sum(axis=0)
    preds = [[predicted_type(r) for r in scored[s]] for s in ids]
    all_wrong_photos = np.flatnonzero(n_wrong == k)
    same = [len({preds[i][p] for i in every}) == 1 for p in range(correct.shape[1])]
    same_counts = _per_site(  # [same wrong answer, all wrong] per photograph
        [
            [float(n_wrong[p] == k and same[p]), float(n_wrong[p] == k)]
            for p in range(correct.shape[1])
        ],
        clusters,
    )
    return {
        "systems": ids,
        "type_accuracy": {
            s: interval(lambda m, i=i: 1 - error_rate(i, k)(m)) for i, s in enumerate(ids)
        },
        "kappa": {
            f"{ids[i]}|{ids[j]}": interval(kappa(i, j, k))
            for i, j in itertools.combinations(every, 2)
        },
        "mean_kappa": interval(mean_kappa(every, k)),
        "n_wrong": {str(w): int((n_wrong == w).sum()) for w in range(k + 1)},
        "all_wrong": interval(all_wrong(every, k)),
        "independent_all_wrong": interval(independent_all_wrong(every, k)),
        "all_wrong_given_wrong": {
            "systems": {
                s: interval(all_wrong_given_wrong(every, i, k)) for i, s in enumerate(ids)
            },
            "mean": interval(
                lambda m: float(np.mean([all_wrong_given_wrong(every, i, k)(m) for i in every]))
            ),
        },
        "all_wrong_same_answer": _as_dict(
            bootstrap_metric(same_counts, _ratio, n_boot=n_boot, seed=seed)
        )
        if len(all_wrong_photos)
        else None,
    }


def kappa_difference(
    first: Mapping[str, Sequence[ScoredRow]],
    last: Mapping[str, Sequence[ScoredRow]],
    clusters: Sequence[str],
    n_boot: int,
    seed: int = 0,
) -> dict[str, float]:
    """Mean kappa of the last group minus that of the first, on the same resampled sites."""
    ids = [*first, *last]
    k = len(ids)
    correct = np.stack([type_correct({**first, **last}[s]) for s in ids])
    _, counts = pattern_counts(correct, clusters)
    a, b = list(range(len(first))), list(range(len(first), k))
    first_k, last_k = mean_kappa(a, k), mean_kappa(b, k)
    return _as_dict(
        bootstrap_metric(counts, lambda m: last_k(m) - first_k(m), n_boot=n_boot, seed=seed)
    )


# --- J1: equivalence against the baseline ------------------------------------------------------


def equivalence(
    base: Sequence[ScoredRow],
    other: Sequence[ScoredRow],
    margin: float,
    n_boot: int,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired differences (other - base) in type accuracy and QWK, 90% intervals, TOST at margin."""
    base_m, labels = metric_matrices(base)
    other_m, _ = metric_matrices(other, labels)
    out: dict[str, Any] = {}
    for name, fn in (("type_accuracy", accuracy), ("degree_qwk", quadratic_weighted_kappa)):
        cmp = paired_bootstrap(
            base_m[name][0], other_m[name][0], fn, n_boot=n_boot, alpha=0.10, seed=seed
        )
        d = _as_dict(cmp.difference)
        out[name] = d | {"equivalent": bool(-margin < d["low"] and d["high"] < margin)}
    return out


# --- J3: where the errors are -------------------------------------------------------------------


def _group_rates(
    correct: NDArray[np.bool_],
    keys: Sequence[str],
    clusters: Sequence[str],
    n_boot: int,
    seed: int,
) -> dict[str, dict[str, Any]]:
    """Accuracy within each key (e.g. a damage type), with its interval and its photographs."""
    out = {}
    for key in sorted(set(keys), key=lambda x: (-keys.count(x), x)):
        inside = [kk == key for kk in keys]
        per_site = _per_site([[float(c and i), float(i)] for c, i in zip(correct, inside, strict=True)],
                             clusters)  # fmt: skip
        out[key] = _as_dict(bootstrap_metric(per_site, _ratio, n_boot=n_boot, seed=seed)) | {
            "n": int(sum(inside))
        }
    return out


def error_locations(
    scored: Mapping[str, Sequence[ScoredRow]],
    items: Sequence[Mapping[str, Any]],
    clusters: Sequence[str],
    min_support: int,
    n_boot: int,
    seed: int = 0,
) -> dict[str, Any]:
    """J3: per damage type, member class and grade change, for each system; the top confusions."""
    first = next(iter(scored.values()))
    gold_types = [r.gold_type for r in first]
    common = {t for t, n in Counter(gold_types).items() if n >= min_support}
    golds = [json.loads(it["gold"]) for it in items]
    members = [g.get("member_class") or "?" for g in golds]
    change = []
    for it, g in zip(items, golds, strict=True):
        previous = it.get("meta", {}).get("previous_degree")
        change.append("no previous record" if previous is None else
                      ("grade kept" if previous == g["degree"] else "grade changed"))  # fmt: skip
    out: dict[str, Any] = {"by_type": {}, "by_member": {}, "by_change": {}, "confusions": {}}
    for sid, rows in scored.items():
        correct = type_correct(rows)
        keep = [t in common for t in gold_types]
        types = [t for t, kk in zip(gold_types, keep, strict=True) if kk]
        out["by_type"][sid] = _group_rates(correct[keep], types,
                                           [c for c, kk in zip(clusters, keep, strict=True) if kk],
                                           n_boot, seed)  # fmt: skip
        out["by_member"][sid] = _group_rates(correct, members, clusters, n_boot, seed)
        out["by_change"][sid] = _group_rates(correct, change, clusters, n_boot, seed)
    pooled: Counter[tuple[str, str]] = Counter()
    for rows in scored.values():
        pooled.update(
            (r.gold_type, predicted_type(r)) for r in rows if predicted_type(r) != r.gold_type
        )
    n_errors = sum(pooled.values())
    same_family = sum(
        n for (g, p), n in pooled.items() if p != INVALID and family_of(p) == family_of(g)
    )
    out["confusions"] = {
        "errors_per_system": n_errors / len(scored),
        "involving_no_damage": sum(n for (g, p), n in pooled.items() if NO_DAMAGE in (g, p))
        / max(n_errors, 1),
        "within_family": same_family / max(n_errors, 1),
        "top": [
            {"gold": g, "predicted": p, "per_system": n / len(scored)}
            for (g, p), n in pooled.most_common(15)
        ],
    }
    return out


def review_curve(
    scored: Mapping[str, Sequence[ScoredRow]], order: Sequence[str] = ()
) -> dict[str, Any]:
    """Reviewing the records whose answer is among the first m answers of ``order``.

    Without ``order``, the answers are sorted by their pooled error rate on these photographs
    (most often wrong first). For each m: the share of records reviewed and of type errors caught,
    averaged over the systems.
    """
    rows = [r for rs in scored.values() for r in rs]
    if not order:
        answered = Counter(predicted_type(r) for r in rows)
        wrong = Counter(predicted_type(r) for r in rows if predicted_type(r) != r.gold_type)
        order = sorted(answered, key=lambda t: (-wrong[t] / answered[t], t))
    errors = sum(predicted_type(r) != r.gold_type for r in rows)
    points, chosen = [], set()
    for answer in order:
        chosen.add(answer)
        reviewed = [r for r in rows if predicted_type(r) in chosen]
        caught = sum(predicted_type(r) != r.gold_type for r in reviewed)
        points.append({"answer": answer, "reviewed": len(reviewed) / len(rows),
                       "caught": caught / max(errors, 1)})  # fmt: skip
    return {"order": list(order), "points": points}


def _char_f(hyp: str, ref: str, n: int = 3) -> float:
    def grams(text: str) -> Counter[str]:
        return Counter(text[i : i + n] for i in range(max(0, len(text) - n + 1)))

    h, r = grams(hyp), grams(ref)
    if not h or not r:
        return float(hyp == ref)
    overlap = sum((h & r).values())
    return 0.0 if not overlap else 2 * overlap / (sum(h.values()) + sum(r.values()))


def findings(
    outputs: Mapping[str, Mapping[str, str]],
    items: Sequence[Mapping[str, Any]],
    clusters: Sequence[str],
    n_boot: int,
    seed: int = 0,
) -> dict[str, Any]:
    """A8: each system's finding against the inspector's, on the photographs with damage."""
    keep = [
        i
        for i, it in enumerate(items)
        if it.get("target") and json.loads(it["gold"])["damage_type"] != NO_DAMAGE
    ]
    references = [json.loads(items[i]["target"])["finding"].replace(" ", "") for i in keep]
    sites = [clusters[i] for i in keep]
    out: dict[str, Any] = {
        "n": len(keep),
        "reference_length": float(np.mean([len(r) for r in references])),
        "reference_template": float(
            np.mean([bool(FINDING_TEMPLATE.match(r)) for r in references])
        ),
    }
    for sid, answers in outputs.items():
        texts = []
        for i in keep:
            it = items[i]
            parsed = parse_completion(
                answers.get(it["id"], ""), Setting(it["setting"]), strict=False
            )
            texts.append(
                (parsed.output.finding if parsed.ok and parsed.output else "").replace(" ", "")
            )
        same = _per_site(
            [[float(t == r), 1.0] for t, r in zip(texts, references, strict=True)], sites
        )
        score = _per_site(
            [[_char_f(t, r), 1.0] for t, r in zip(texts, references, strict=True)], sites
        )
        out[sid] = {
            "exact": _as_dict(bootstrap_metric(same, _ratio, n_boot=n_boot, seed=seed)),
            "char_f": _as_dict(bootstrap_metric(score, _ratio, n_boot=n_boot, seed=seed)),
            "length": float(np.mean([len(t) for t in texts])),
        }
    return out


# --- the records' own variation: the human ceiling on the same photographs ----------------------


def _grade(row: ScoredRow) -> int:
    """The answered grade as ``score.metric_matrices`` counts it (no damage or no answer: a)."""
    pred_type = row.score.pred_type if row.score.format_ok else None
    if pred_type in (None, NO_DAMAGE) or row.score.pred_degree not in DEGREES:
        return 0
    return DEGREES.index(row.score.pred_degree)


def _grade_agreement(
    gold: Sequence[int], answer: Sequence[int], clusters: Sequence[str], n_boot: int, seed: int
) -> dict[str, Any]:
    _, cm = confusion_by_cluster(gold, answer, clusters, n_labels=len(DEGREES))
    return {
        "exact": _as_dict(bootstrap_metric(cm, accuracy, n_boot=n_boot, seed=seed)),
        "qwk": _as_dict(bootstrap_metric(cm, quadratic_weighted_kappa, n_boot=n_boot, seed=seed)),
    }


def records_ceiling(
    last: Mapping[str, Sequence[ScoredRow]],
    items: Sequence[Mapping[str, Any]],
    clusters: Sequence[str],
    n_boot: int,
    seed: int = 0,
) -> dict[str, Any]:
    """Grade agreement with the record where the previous grade is known: copying it, and each
    system from the photograph alone; again where the finding states no progression (the human
    ceiling: copying is then the inspector agreeing with their earlier self)."""
    subsets: dict[str, list[int]] = {
        "with_previous": [],
        "with_previous_damage": [],  # without the photographs graded a both times
        "stated_no_progression": [],
    }
    reference = next(iter(last.values()))
    for i, item in enumerate(items):
        meta = item.get("meta") or {}
        if meta.get("previous_degree") not in DEGREES:
            continue
        subsets["with_previous"].append(i)
        if not (meta["previous_degree"] == "a" and reference[i].gold_degree == "a"):
            subsets["with_previous_damage"].append(i)
        stated = meta.get("progression_source") == "memo"  # the inspector's own words
        if stated and meta.get("progression") == Progression.NO_CHANGE.value:
            subsets["stated_no_progression"].append(i)
    out: dict[str, Any] = {}
    for name, index in subsets.items():
        if not index:
            out[name] = {"n": 0}
            continue
        sites = [clusters[i] for i in index]
        gold = [DEGREES.index(reference[i].gold_degree) for i in index]
        previous = [DEGREES.index(items[i]["meta"]["previous_degree"]) for i in index]
        out[name] = {
            "n": len(index),
            "n_sites": len(set(sites)),
            "copy_previous": _grade_agreement(gold, previous, sites, n_boot, seed),
            "systems": {
                sid: _grade_agreement(gold, [_grade(rows[i]) for i in index], sites, n_boot, seed)
                for sid, rows in last.items()
            },
        }
    return out


# --- report ---------------------------------------------------------------------------------------


def _fmt(d: Mapping[str, float] | None, digits: int = 3) -> str:
    if not d:
        return "—"
    return f"{d['estimate']:.{digits}f} ({d['low']:.{digits}f}–{d['high']:.{digits}f})"


def render(config: Config, report: Mapping[str, Any]) -> str:
    lab = config.labels
    lines = [f"# {config.title}", "", f"> {report['provenance']}",
             "> 括弧は現場単位の cluster bootstrap の区間（J1 は 90%、ほかは 95%）。正誤は損傷の種類が当たったかどうか。",
             ""]  # fmt: skip
    last = list(config.groups)[-1]
    lines += [f"## J1：{last}の各モデルと {lab[config.baseline]} の差（同じ写真の対、同等の幅 ±{config.margin}）", "",
              "| モデル | 種類の正答率の差 | 同等 | 程度 QWK の差 | 同等 |", "|---|---|---|---|---|"]  # fmt: skip
    for sid, eq in report["J1"].items():
        ta, qw = eq["type_accuracy"], eq["degree_qwk"]
        lines.append(f"| {lab[sid]} | {ta['estimate']:+.3f} [{ta['low']:+.3f}, {ta['high']:+.3f}] | "
                     f"{'はい' if ta['equivalent'] else 'いいえ'} | {qw['estimate']:+.3f} [{qw['low']:+.3f}, "
                     f"{qw['high']:+.3f}] | {'はい' if qw['equivalent'] else 'いいえ'} |")  # fmt: skip
    lines += ["", "## J2：誤りの重なり", ""]
    lines += ["| 群 | 正誤の κ の平均 | 全モデルが誤る写真 | 独立なら | 全モデルが誤る写真で同じ誤り | 1 つが誤った写真で全モデルが誤る割合（平均） |",
              "|---|---|---|---|---|---|"]  # fmt: skip
    for g, a in report["J2"]["groups"].items():
        given = (a.get("all_wrong_given_wrong") or {}).get("mean")
        lines.append(f"| {g} | {_fmt(a['mean_kappa'])} | {_fmt(a['all_wrong'])} | "
                     f"{_fmt(a['independent_all_wrong'], 4)} | {_fmt(a['all_wrong_same_answer'])} | {_fmt(given)} |")  # fmt: skip
    d = report["J2"]["mean_kappa_difference"]
    lines += ["", f"κ の平均の差（{last} − {list(config.groups)[0]}）：{_fmt(d)}", ""]
    for g, a in report["J2"]["groups"].items():
        lines += [f"### {g}：組ごとの κ と、誤ったモデルの数", "", "| 組 | κ |", "|---|---|"]
        for pair, v in a["kappa"].items():
            x, y = pair.split("|")
            lines.append(f"| {lab[x]} と {lab[y]} | {_fmt(v)} |")
        lines += [
            "",
            "誤ったモデルの数（写真の枚数）："
            + "、".join(f"{w} 個 {n}" for w, n in a["n_wrong"].items()),
            "",
        ]
    j3 = report["J3"]
    systems = list(j3["by_type"])
    for title, key in (("損傷の種類ごとの再現率", "by_type"), ("部材ごとの正答率", "by_member"),
                       ("前回からの程度の変化ごとの正答率", "by_change")):  # fmt: skip
        keys = list(j3[key][systems[0]])
        lines += [f"## J3：{title}（{last}）", "",
                  "| | 枚数 | " + " | ".join(lab[s] for s in systems) + " |",
                  "|---|---|" + "---|" * len(systems)]  # fmt: skip
        for kk in keys:
            n = j3[key][systems[0]][kk]["n"]
            lines.append(
                f"| {kk} | {n} | " + " | ".join(_fmt(j3[key][s][kk]) for s in systems) + " |"
            )
        lines.append("")
    c = j3["confusions"]
    lines += [f"## J3：主な取り違え（{last}、1 モデルあたりの枚数）", "",
              f"種類の誤りは 1 モデルあたり {c['errors_per_system']:.1f} 枚。うち「損傷なし」が絡むもの "
              f"{c['involving_no_damage']:.3f}。", "", "| 正解 → 答え | 枚数 |", "|---|---|"]  # fmt: skip
    lines += [f"| {t['gold']} → {t['predicted']} | {t['per_system']:.1f} |" for t in c["top"]]
    review = report["review"]
    lines += ["", f"## J3：確かめる記録を答えで絞る（{last}、4 モデルの平均）", "",
              "答えの順は " + ("設定の review_order" if config.review_order else "この写真での誤りやすさ（楽観的）") + "。",
              "", "| 答え（ここまでを確かめる） | 確かめる記録 | 拾える誤り |", "|---|---|---|"]  # fmt: skip
    lines += [
        f"| {p['answer']} | {p['reviewed']:.3f} | {p['caught']:.3f} |"
        for p in review["points"][:10]
    ]
    records = report.get("records") or {}
    if records.get("with_previous", {}).get("n"):
        lines += ["", f"## 記録の揺れとの対応（{last}、程度の一致）", "",
                  "前回の程度を写した場合と、各モデルが写真だけから答えた場合の、記録の程度との一致。"
                  "「進行なし」の写真では、前回の程度を写すことが点検員自身の一致（人の上限）にあたる。", "",
                  "| 写真 | 枚数 | 指標 | 前回の程度を写す | " + " | ".join(lab[s] for s in systems) + " |",
                  "|---|---|---|---|" + "---|" * len(systems)]  # fmt: skip
        for name, title in (("with_previous", "前回の程度が分かる"),
                            ("with_previous_damage", "前回の程度が分かる（前回も今回も a を除く）"),
                            ("stated_no_progression", "所見に「進行なし」")):  # fmt: skip
            part = records.get(name, {})
            if not part.get("n"):
                continue
            for metric, mname in (("qwk", "QWK"), ("exact", "完全一致")):
                lines.append(f"| {title} | {part['n']} | {mname} | {_fmt(part['copy_previous'][metric])} | "
                             + " | ".join(_fmt(part["systems"][s][metric]) for s in systems) + " |")  # fmt: skip
    f = report["findings"]
    lines += ["", f"## 所見の文（損傷のある写真 {f['n']} 枚、点検員の文は平均 {f['reference_length']:.1f} 字）", "",
              "| モデル | 点検員の文と完全に一致 | 文字 3-gram の F 値 | 平均の長さ（字） |", "|---|---|---|---|"]  # fmt: skip
    for sid, v in f.items():
        if isinstance(v, dict):
            lines.append(
                f"| {sid} | {_fmt(v['exact'])} | {_fmt(v['char_f'])} | {v['length']:.1f} |"
            )
    return "\n".join(lines) + "\n"


def evaluate(config: Config, provenance: str = "") -> dict[str, Any]:
    items = [json.loads(line) for line in config.items.read_text(encoding="utf-8").splitlines()]
    clusters = [str(it.get("meta", {}).get("cluster", it["id"])) for it in items]
    outputs = {
        sid: read_outputs(path)
        for systems in config.groups.values()
        for sid, path in systems.items()
    }
    scored = {
        g: {sid: score_rows(items, outputs[sid]) for sid in systems}
        for g, systems in config.groups.items()
    }
    names = list(scored)
    last = scored[names[-1]]
    report: dict[str, Any] = {"title": config.title, "provenance": provenance, "n": len(items)}
    report["J1"] = {
        sid: equivalence(last[config.baseline], rows, config.margin, config.n_boot)
        for sid, rows in last.items()
        if sid != config.baseline
    }
    report["J2"] = {
        "groups": {g: group_agreement(s, clusters, config.n_boot) for g, s in scored.items()},
        "mean_kappa_difference": kappa_difference(scored[names[0]], last, clusters, config.n_boot)
        if len(names) > 1
        else None,
    }
    report["J3"] = error_locations(last, items, clusters, config.min_support, config.n_boot)
    report["review"] = review_curve(last, config.review_order)
    report["findings"] = findings(outputs, items, clusters, config.n_boot)
    report["records"] = records_ceiling(last, items, clusters, config.n_boot)
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, help="overrides the config's n_boot")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.n_boot:
        config = dataclasses.replace(config, n_boot=args.n_boot)
    stamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M")
    provenance = f"{stamp} に `python -m cgm_ml.eval.agreement`（設定 `{args.config.name}`、B = {config.n_boot:,}）で作成。"
    report = evaluate(config, provenance)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "agreement.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    (args.out / "agreement.md").write_text(render(config, report), encoding="utf-8")
    print(f"wrote {args.out / 'agreement.md'}")


if __name__ == "__main__":
    main()
