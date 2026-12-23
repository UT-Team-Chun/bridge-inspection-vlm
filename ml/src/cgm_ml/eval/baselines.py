"""E0 baselines and the human ceiling (docs/paper/oes2027_plan.md R-4 (c), R-5 E0). CPU only.

    python -m cgm_ml.eval.baselines prior --train train/rows.jsonl --items test/rows.jsonl \
        --out e0_prior/outputs.jsonl
    python -m cgm_ml.eval.baselines knn --train train/rows.jsonl --items test/rows.jsonl \
        --neighbors knn_test.jsonl --out e0_knn/outputs.jsonl
    python -m cgm_ml.eval.baselines ceiling --items test/rows.jsonl --out ceiling.json

``prior`` writes completions in the batch-inference format, so ``cgm_ml.eval.score`` scores them
like any model. Per member class and material (the PM inputs), it predicts the most frequent
(damage type, degree) of the train rows, falling back to the member class and then to all rows,
with a template finding. It is the non-visual floor: what knowing the member alone is worth.

``knn`` votes among the records of the photo's nearest training photos (the neighbours E4 shows the
model, ``cgm_ml.infer.embed knn``; pre-registration change log 2026-10-23): the most frequent damage
type among them, then the most frequent degree among the neighbours with that type, ties going to
the nearer neighbour; the same template finding. No language model is involved, so it tells how much
of E4's gain copying the retrieved records alone would give.

``ceiling`` estimates how well two inspectors agree on the degree, from the previous inspection of
the same damage row (``meta.previous_degree``):

* over every row with a previous degree: the "copy the previous record" baseline of setting PMR;
* over the rows whose note says the damage has not progressed (``progression_source == "memo"``,
  the inspector's own words): the degree should not have changed, so a disagreement is labelling
  noise. Rows whose progression was derived from the degree change are left out (circular);
* over the rows with a previous degree, without those graded a (no damage) both times, which agree
  trivially and are many (added 2026-10-24 after the co-author's review, pre-registration change
  log);
* for the pairs whose grade changed: how many moved one step on the damage type's own scale (亀裂
  runs a, c, e, so c to e is one step). A row graded a now carries no damage type, so its scale is
  not known and it is counted apart.

Assumptions, stated with the number in the paper: the current inspector may anchor on the
previous degree (agreement is then optimistic), and the noise is symmetric.
"""

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from alg.core.inspection_record.memo import NO_DAMAGE_FINDING
from alg.core.inspection_record.schema import (
    DEGREES,
    ParsedOutput,
    Progression,
    Setting,
    render_output,
)
from alg.core.inspection_record.scoring import GoldRecord, gold_from_json
from alg.core.inspection_record.taxonomy import NO_DAMAGE, spec_for
from cgm_ml.eval.statistics import (
    Interval,
    accuracy,
    bootstrap_metric,
    confusion_by_cluster,
    quadratic_weighted_kappa,
)

PRIOR_TEMPLATE = "{member}に{damage_type}が見られる。"
Label = tuple[str, str]  # (damage type, degree)


def _mode(counts: Counter[Label]) -> Label:
    """The most frequent label; ties go to the first in sorted order (deterministic)."""
    return max(sorted(counts), key=counts.__getitem__)


def _inputs(gold: GoldRecord) -> tuple[str, str]:
    member = gold.member_class.value if gold.member_class is not None else ""
    material = gold.material.value if gold.material is not None else ""
    return member, material


@dataclass(frozen=True)
class PriorModel:
    """Most frequent label per (member class, material), per member class, and overall."""

    by_member_material: dict[tuple[str, str], Label]
    by_member: dict[str, Label]
    overall: Label

    def label(self, gold: GoldRecord) -> Label:
        member, material = _inputs(gold)
        if (member, material) in self.by_member_material:
            return self.by_member_material[member, material]
        return self.by_member.get(member, self.overall)


def fit_prior(rows: Iterable[Mapping[str, Any]]) -> PriorModel:
    by_pair: dict[tuple[str, str], Counter[Label]] = defaultdict(Counter)
    by_member: dict[str, Counter[Label]] = defaultdict(Counter)
    overall: Counter[Label] = Counter()
    for row in rows:
        gold = gold_from_json(row["gold"])
        member, material = _inputs(gold)
        label = (gold.damage_type, gold.degree)
        by_pair[member, material][label] += 1
        by_member[member][label] += 1
        overall[label] += 1
    if not overall:
        raise ValueError("no train rows")
    return PriorModel(
        by_member_material={key: _mode(c) for key, c in by_pair.items()},
        by_member={key: _mode(c) for key, c in by_member.items()},
        overall=_mode(overall),
    )


def prior_completion(model: PriorModel, row: Mapping[str, Any]) -> str:
    """The prior's record for one row, rendered in the row's setting."""
    return record_completion(row, model.label(gold_from_json(row["gold"])))


def knn_label(neighbours: Sequence[Label]) -> Label:
    """The neighbours' majority type, then that type's majority degree (ties: the nearer first)."""
    if not neighbours:
        raise ValueError("no neighbours")
    types = Counter(t for t, _ in neighbours)
    top = max(types.values())
    damage_type = next(t for t, _ in neighbours if types[t] == top)
    degrees = Counter(d for t, d in neighbours if t == damage_type)
    top = max(degrees.values())
    degree = next(d for t, d in neighbours if t == damage_type and degrees[d] == top)
    return damage_type, degree


def record_completion(row: Mapping[str, Any], label: Label) -> str:
    """A record with ``label`` and the template finding, rendered in the row's setting."""
    gold = gold_from_json(row["gold"])
    damage_type, degree = label
    member = str((row.get("meta") or {}).get("member") or "") or _inputs(gold)[0] or "部材"
    finding = (
        NO_DAMAGE_FINDING
        if damage_type == NO_DAMAGE
        else PRIOR_TEMPLATE.format(member=member, damage_type=damage_type)
    )
    setting = Setting(row["setting"])
    output = ParsedOutput(
        finding=finding,
        damage_type=damage_type,
        degree=degree,
        secondary=(),
        member=member if setting is Setting.P else None,
        progression=Progression.NO_CHANGE if setting in (Setting.PMR, Setting.PMRP) else None,
    )
    return render_output(output, setting)


# ---------------------------------------------------------------------------------- ceiling
def _as_dict(interval: Interval) -> dict[str, float]:
    return {"estimate": interval.estimate, "low": interval.low, "high": interval.high}


def _agreement(pairs: Sequence[tuple[int, int, str]], *, n_boot: int, seed: int) -> dict[str, Any]:
    if not pairs:
        return {"n": 0, "n_clusters": 0}
    current, previous, clusters = zip(*pairs, strict=True)
    _, cm = confusion_by_cluster(current, previous, clusters, n_labels=len(DEGREES))
    pooled = cm.sum(axis=0)
    return {
        "n": len(pairs),
        "n_clusters": len(set(clusters)),
        "exact_agreement": _as_dict(bootstrap_metric(cm, accuracy, n_boot=n_boot, seed=seed)),
        "qwk": _as_dict(bootstrap_metric(cm, quadratic_weighted_kappa, n_boot=n_boot, seed=seed)),
        "confusion_current_by_previous": pooled.astype(int).tolist(),
    }


def grade_steps(damage_type: str, current: str, previous: str) -> int | None:
    """Steps between two grades on the damage type's own scale (亀裂: a, c, e, so c to e is one);
    None when the type has no scale (no damage) or a grade is off it."""
    spec = spec_for(damage_type)
    if spec is None or current not in spec.degrees or previous not in spec.degrees:
        return None
    return abs(spec.degrees.index(current) - spec.degrees.index(previous))


def _changes(steps: Sequence[int | None]) -> dict[str, int]:
    """Of the pairs whose grade changed: how many have a known scale, how many moved one step."""
    known = [s for s in steps if s is not None]
    return {
        "changed": len(steps),
        "scale_known": len(known),
        "one_step": sum(s == 1 for s in known),
    }


def ceiling(
    rows: Iterable[Mapping[str, Any]], *, n_boot: int = 10_000, seed: int = 0
) -> dict[str, Any]:
    """Degree agreement between the previous and the current inspection (see the module doc)."""
    every: list[tuple[int, int, str]] = []
    unchanged: list[tuple[int, int, str]] = []
    steps: dict[str, list[int | None]] = {"copy_previous": [], "stated_no_progression": []}
    for row in rows:
        meta = row.get("meta") or {}
        previous = meta.get("previous_degree")
        if previous not in DEGREES:
            continue
        gold = gold_from_json(row["gold"])
        pair = (DEGREES.index(gold.degree), DEGREES.index(previous), str(meta.get("cluster")))
        step = grade_steps(gold.damage_type, gold.degree, previous)
        every.append(pair)
        if gold.degree != previous:
            steps["copy_previous"].append(step)
        # the record's own label (meta) whatever the setting; a PM row's gold carries none
        progression = meta.get("progression") or (gold.progression and gold.progression.value)
        stated = meta.get("progression_source") == "memo"
        if stated and progression == Progression.NO_CHANGE.value:
            unchanged.append(pair)
            if gold.degree != previous:
                steps["stated_no_progression"].append(step)
    damage = [p for p in every if p[:2] != (0, 0)]  # not a (no damage) at both inspections
    return {
        "degrees": list(DEGREES),
        "copy_previous": _agreement(every, n_boot=n_boot, seed=seed),
        "copy_previous_with_damage": _agreement(damage, n_boot=n_boot, seed=seed),
        "stated_no_progression": _agreement(unchanged, n_boot=n_boot, seed=seed),
        "grade_changes": {name: _changes(s) for name, s in steps.items()},
    }


# ---------------------------------------------------------------------------------- CLI
def _read_rows(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    prior = sub.add_parser("prior", help="per-member prior with a template finding")
    prior.add_argument("--train", type=Path, required=True)
    prior.add_argument("--items", type=Path, required=True)
    prior.add_argument("--out", type=Path, required=True, help="outputs.jsonl")
    knn = sub.add_parser("knn", help="majority record of the nearest training photos")
    knn.add_argument("--train", type=Path, required=True)
    knn.add_argument("--items", type=Path, required=True)
    knn.add_argument("--neighbors", type=Path, required=True, help="cgm_ml.infer.embed knn output")
    knn.add_argument("--out", type=Path, required=True, help="outputs.jsonl")
    ceil = sub.add_parser("ceiling", help="previous vs current degree agreement")
    ceil.add_argument("--items", type=Path, required=True)
    ceil.add_argument("--out", type=Path, required=True)
    ceil.add_argument("--n-boot", type=int, default=10_000)
    ceil.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "prior":
        model = fit_prior(_read_rows(args.train))
        with args.out.open("w", encoding="utf-8") as f:
            for row in _read_rows(args.items):
                record = {"id": row["id"], "completions": [prior_completion(model, row)]}
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return
    if args.command == "knn":
        labels = {}
        for row in _read_rows(args.train):
            gold = gold_from_json(row["gold"])
            labels[str(row["id"])] = (gold.damage_type, gold.degree)
        neighbours = {str(r["id"]): r["neighbors"] for r in _read_rows(args.neighbors)}
        with args.out.open("w", encoding="utf-8") as f:
            for row in _read_rows(args.items):
                label = knn_label([labels[i] for i in neighbours[str(row["id"])]])
                record = {"id": row["id"], "completions": [record_completion(row, label)]}
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return
    report = ceiling(_read_rows(args.items), n_boot=args.n_boot, seed=args.seed)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
