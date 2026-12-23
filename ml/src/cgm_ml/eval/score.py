"""Score batch-inference outputs against the gold records and aggregate with cluster CIs.

    python -m cgm_ml.eval.score --items rows.jsonl --outputs outputs.jsonl --out metrics.json

Each row is scored with the same ``score_record`` used as the RL reward (lenient parsing, so
baselines that wrap their JSON are still read; strict format validity is reported separately).
Metrics (docs/paper/oes2027_plan.md, R-4): type accuracy, family accuracy, type macro-F1 (types
with enough gold support), end-to-end degree QWK (no damage or unreadable = a), within-one-grade
accuracy, severe under-call rate (SUR), false-alarm rates, rule-violation rate, consistency pass
rates, mean reward. Intervals are cluster-bootstrap percentiles over ``meta.cluster`` (site group).
"""

import argparse
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from alg.core.inspection_record.schema import DEGREES, Setting, parse_completion
from alg.core.inspection_record.scoring import (
    RecordScore,
    RewardConfig,
    gold_from_json,
    score_record,
)
from alg.core.inspection_record.taxonomy import NO_DAMAGE, OUTPUT_TYPE_VOCABULARY, family_of
from cgm_ml.eval.statistics import (
    Interval,
    accuracy,
    bootstrap_metric,
    confusion_by_cluster,
    macro_f1,
    quadratic_weighted_kappa,
)

INVALID = "<invalid>"
TYPE_LABELS: tuple[str, ...] = (*OUTPUT_TYPE_VOCABULARY, INVALID)
MIN_TYPE_SUPPORT = 50
LENIENT = RewardConfig(strict_format=False)


@dataclass(frozen=True)
class ScoredRow:
    """One evaluated item."""

    id: str
    cluster: str
    gold_type: str
    gold_degree: str
    strict_ok: bool
    score: RecordScore


def score_rows(
    items: Sequence[dict[str, Any]], outputs: dict[str, str], config: RewardConfig = LENIENT
) -> list[ScoredRow]:
    """Score the first completion of each item (missing output = empty completion)."""
    scored = []
    for item in items:
        gold = gold_from_json(item["gold"])
        setting = Setting(item["setting"])
        completion = outputs.get(item["id"], "")
        scored.append(
            ScoredRow(
                id=item["id"],
                cluster=str(item.get("meta", {}).get("cluster", item["id"])),
                gold_type=gold.damage_type,
                gold_degree=gold.degree,
                strict_ok=parse_completion(completion, setting, strict=True).ok,
                score=score_record(completion, gold, setting, config),
            )
        )
    return scored


def _rate(cm: np.ndarray) -> float:
    """Share of events: ``cm`` is a 1x2 matrix [[non-events, events]] pooled over clusters."""
    total = cm.sum()
    return float(cm[0, 1] / total) if total else float("nan")


def _binary_cm(rows: Sequence[ScoredRow], event: list[bool], include: list[bool]) -> np.ndarray:
    chosen = [i for i, keep in enumerate(include) if keep]
    _, cm = confusion_by_cluster(
        [0] * len(chosen),
        [int(event[i]) for i in chosen],
        [rows[i].cluster for i in chosen],
        n_labels=2,
    )
    return cm


def _as_dict(interval: Interval) -> dict[str, float]:
    return {"estimate": interval.estimate, "low": interval.low, "high": interval.high}


MetricFn = Callable[[np.ndarray], float]


def metric_matrices(
    rows: Sequence[ScoredRow], f1_labels: Sequence[int] | None = None
) -> tuple[dict[str, tuple[np.ndarray, MetricFn]], list[int]]:
    """Per-cluster matrices and the metric computed from each; also the macro-F1 type labels.

    ``f1_labels`` (indices into TYPE_LABELS) defaults to the types with at least
    MIN_TYPE_SUPPORT gold photos, so two systems compared on the same rows share it.
    """
    type_index = {name: i for i, name in enumerate(TYPE_LABELS)}
    clusters = [r.cluster for r in rows]
    pred_types = [(r.score.pred_type if r.score.format_ok else None) or INVALID for r in rows]
    _, type_cm = confusion_by_cluster(
        [type_index[r.gold_type] for r in rows],
        [type_index[p] for p in pred_types],
        clusters,
        n_labels=len(TYPE_LABELS),
    )
    if f1_labels is None:
        support = type_cm.sum(axis=(0, 2))
        f1_labels = [
            i for i, n in enumerate(support) if n >= MIN_TYPE_SUPPORT and i != type_index[INVALID]
        ]
    labels = list(f1_labels)

    def degree_of(pred_type: str | None, pred_degree: str | None) -> int:
        if pred_type in (None, NO_DAMAGE) or pred_degree not in DEGREES:
            return 0
        return DEGREES.index(pred_degree)

    gold_deg = [DEGREES.index(r.gold_degree) for r in rows]
    pred_deg = [degree_of(r.score.pred_type, r.score.pred_degree) for r in rows]
    _, degree_cm = confusion_by_cluster(gold_deg, pred_deg, clusters, n_labels=len(DEGREES))
    family_hit = [
        r.score.format_ok and family_of(r.gold_type) == family_of(r.score.pred_type or "")
        for r in rows
    ]
    within_one = [abs(g - p) <= 1 for g, p in zip(gold_deg, pred_deg, strict=True)]
    everyone = [True] * len(rows)
    severe = [r.score.severe_gold for r in rows]
    no_damage = [r.gold_type == NO_DAMAGE for r in rows]
    undercall = [
        r.score.undercall or (r.score.severe_gold and not r.score.format_ok) for r in rows
    ]
    false_alarm = [r.score.false_alarm for r in rows]
    violated = [bool(r.score.violations) for r in rows]
    matrices: dict[str, tuple[np.ndarray, MetricFn]] = {
        "type_accuracy": (type_cm, accuracy),
        "type_macro_f1": (type_cm, lambda cm: macro_f1(cm, labels)),
        "family_accuracy": (_binary_cm(rows, family_hit, everyone), _rate),
        "degree_qwk": (degree_cm, quadratic_weighted_kappa),
        "degree_within_one": (_binary_cm(rows, within_one, everyone), _rate),
        "severe_undercall_rate": (_binary_cm(rows, undercall, severe), _rate),
        "false_alarm_rate": (_binary_cm(rows, false_alarm, no_damage), _rate),
        "rule_violation_rate": (_binary_cm(rows, violated, everyone), _rate),
    }
    return matrices, labels


def aggregate(rows: Sequence[ScoredRow], *, n_boot: int = 10_000, seed: int = 0) -> dict[str, Any]:
    """Metrics with cluster-bootstrap intervals."""
    matrices, f1_labels = metric_matrices(rows)
    metrics: dict[str, Any] = {"n": len(rows), "n_clusters": len({r.cluster for r in rows})}
    for name, (cm, metric) in matrices.items():
        metrics[name] = _as_dict(bootstrap_metric(cm, metric, n_boot=n_boot, seed=seed))
        if name == "type_macro_f1":
            metrics["type_macro_f1_labels"] = [TYPE_LABELS[i] for i in f1_labels]
    metrics.update(
        {
            "strict_format_rate": float(np.mean([r.strict_ok for r in rows])) if rows else None,
            "lenient_format_rate": (
                float(np.mean([r.score.format_ok for r in rows])) if rows else None
            ),
            "mean_reward": float(np.mean([r.score.total for r in rows])) if rows else None,
            "n_severe": int(sum(r.score.severe_gold for r in rows)),
            "n_no_damage": int(sum(r.gold_type == NO_DAMAGE for r in rows)),
        }
    )
    checks: dict[str, list[bool]] = {}
    for r in rows:
        for name, passed in r.score.checks.items():
            checks.setdefault(name, []).append(passed)
    metrics["consistency_pass"] = {name: float(np.mean(v)) for name, v in sorted(checks.items())}
    return metrics


def read_outputs(path: Path) -> dict[str, str]:
    """Map item id -> first completion from a batch ``outputs.jsonl``."""
    outputs = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        completions = record.get("completions") or [""]
        outputs[str(record["id"])] = completions[0]
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--records", type=Path, default=None)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    items = [json.loads(line) for line in args.items.read_text(encoding="utf-8").splitlines()]
    rows = score_rows(items, read_outputs(args.outputs))
    metrics = aggregate(rows, n_boot=args.n_boot, seed=args.seed)
    args.out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.records is not None:
        with args.records.open("w", encoding="utf-8") as f:
            for r in rows:
                record = {
                    "id": r.id,
                    "gold_type": r.gold_type,
                    "gold_degree": r.gold_degree,
                    "pred_type": r.score.pred_type,
                    "pred_degree": r.score.pred_degree,
                    "total": r.score.total,
                    "undercall": r.score.undercall,
                    "violations": list(r.score.violations),
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {k: v for k, v in metrics.items() if k != "type_macro_f1_labels"}, ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
