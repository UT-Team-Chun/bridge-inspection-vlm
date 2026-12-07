"""False alarms at a matched miss rate: two systems' selection curves compared (pre-registration H3).

Each system's answers for every threshold k (``sample_select``) trace a curve of the severe-miss
rate (SUR) against the false-alarm rate. Lowering k can only fix misses and only add false alarms
(``sample_select.select``), so both rates move monotonically along the curve, and mixing two
neighbouring thresholds at random reaches any point on the segment between them. The false-alarm
rate at a target SUR is read off that piecewise-linear curve: a target at or above the greedy SUR
needs no override (the greedy false-alarm rate); a target below the curve's lowest SUR is out of
reach (NaN).

The paired cluster bootstrap resamples the same clusters for both systems and rebuilds both curves
in each replicate (``statistics.cluster_weights``).

    python -m cgm_ml.eval.matched --items test/rows.jsonl \\
        --a-greedy e7/outputs.jsonl --a-samples e7_n8/outputs.jsonl \\
        --b-greedy e14/outputs.jsonl --b-samples e14_n8/outputs.jsonl \\
        --target 0.15 --names E7 E14 --out fa_at_sur.json [--n-boot 10000]
"""

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from alg.core.inspection_record.taxonomy import NO_DAMAGE
from cgm_ml.eval.sample_select import read_samples, selections
from cgm_ml.eval.score import read_outputs, score_rows
from cgm_ml.eval.statistics import cluster_weights

Array = NDArray[np.float64]


@dataclass(frozen=True)
class CurveCounts:
    """Per-cluster counts behind one system's curve; thresholds run from greedy (N + 1) down to 1."""

    ks: list[int]
    severe: Array  # (clusters,) severe photos
    no_damage: Array  # (clusters,) undamaged photos
    missed: Array  # (thresholds, clusters) severe photos answered with a miss
    false_alarms: Array  # (thresholds, clusters) undamaged photos called damaged


def curve_counts(
    items: Sequence[Mapping[str, Any]],
    greedy: Mapping[str, str],
    samples: Mapping[str, Sequence[str]],
    clusters: Sequence[str],
) -> CurveCounts:
    """Score the selected answers at every threshold, counted per cluster (in ``clusters`` order)."""
    index = {name: i for i, name in enumerate(clusters)}
    n = max((len(v) for v in samples.values()), default=0)
    ks = list(range(n + 1, 0, -1))
    severe, no_damage = np.zeros(len(clusters)), np.zeros(len(clusters))
    missed, false_alarms = np.zeros((len(ks), len(clusters))), np.zeros((len(ks), len(clusters)))
    for j, k in enumerate(ks):
        for row in score_rows([dict(i) for i in items], selections(items, greedy, samples, k)):
            c = index[row.cluster]
            if row.score.severe_gold:  # SUR's event, as in score.metric_matrices
                severe[c] += j == 0
                missed[j, c] += row.score.undercall or not row.score.format_ok
            if row.gold_type == NO_DAMAGE:
                no_damage[c] += j == 0
                false_alarms[j, c] += row.score.false_alarm
    return CurveCounts(ks, severe, no_damage, missed, false_alarms)


def rates(counts: CurveCounts, weights: NDArray[np.int64]) -> tuple[Array, Array]:
    """SUR and false-alarm rate per threshold for each row of cluster ``weights`` (B, clusters)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        sur = (weights @ counts.missed.T) / (weights @ counts.severe)[:, None]
        fa = (weights @ counts.false_alarms.T) / (weights @ counts.no_damage)[:, None]
    return sur, fa


def fa_at_sur(sur: Sequence[float], fa: Sequence[float], target: float) -> float:
    """False-alarm rate where the curve (greedy first, k falling) reaches SUR ``target``."""
    if not sur or math.isnan(sur[0]):
        return float("nan")
    if target >= sur[0]:
        return float(fa[0])
    for j in range(1, len(sur)):
        if sur[j] <= target:
            t = (sur[j - 1] - target) / (sur[j - 1] - sur[j])
            return float(fa[j - 1] + t * (fa[j] - fa[j - 1]))
    return float("nan")


def fa_at_sur_interval(
    counts: CurveCounts,
    target: float,
    *,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """One system's false-alarm rate at SUR ``target``, with a cluster-bootstrap interval."""
    sur, fa = rates(counts, np.ones((1, len(counts.severe)), dtype=np.int64))
    estimate = fa_at_sur(list(sur[0]), list(fa[0]), target)
    sur_b, fa_b = rates(counts, cluster_weights(len(counts.severe), n_boot, seed))
    values = np.array([fa_at_sur(list(sur_b[i]), list(fa_b[i]), target) for i in range(n_boot)])
    finite = values[np.isfinite(values)]
    low, high = (
        np.quantile(finite, [alpha / 2, 1 - alpha / 2]) if finite.size else (np.nan, np.nan)
    )
    return {
        "estimate": estimate,
        "low": float(low),
        "high": float(high),
        "unreachable_share": float(1 - finite.size / n_boot),
    }


def compare_at_sur(
    a: CurveCounts,
    b: CurveCounts,
    target: float,
    *,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    """B's false-alarm rate minus A's at SUR ``target``, with a paired cluster bootstrap."""
    if a.severe.shape != b.severe.shape or a.ks != b.ks:
        msg = "both systems must be counted on the same clusters and thresholds"
        raise ValueError(msg)
    full = np.ones((1, len(a.severe)), dtype=np.int64)
    curves = {}
    for name, counts in (("a", a), ("b", b)):
        sur, fa = rates(counts, full)
        curves[name] = {
            "fa_at_target": fa_at_sur(list(sur[0]), list(fa[0]), target),
            "curve": [
                {"k": k, "severe_undercall_rate": float(s), "false_alarm_rate": float(f)}
                for k, s, f in zip(counts.ks, sur[0], fa[0], strict=True)
            ],
        }
    weights = cluster_weights(len(a.severe), n_boot, seed)
    sur_a, fa_a = rates(a, weights)
    sur_b, fa_b = rates(b, weights)
    diffs = np.array(
        [
            fa_at_sur(list(sur_b[i]), list(fa_b[i]), target)
            - fa_at_sur(list(sur_a[i]), list(fa_a[i]), target)
            for i in range(n_boot)
        ]
    )
    finite = diffs[np.isfinite(diffs)]
    if finite.size:
        low, high = np.quantile(finite, [alpha / 2, 1 - alpha / 2])
        p_value = min(1.0, 2 * min((finite <= 0).mean(), (finite >= 0).mean()))
    else:
        low = high = p_value = float("nan")
    return {
        "target_sur": target,
        "a": curves["a"],
        "b": curves["b"],
        "difference": {
            "estimate": curves["b"]["fa_at_target"] - curves["a"]["fa_at_target"],
            "low": float(low),
            "high": float(high),
        },
        "p_value": float(p_value),
        "unreachable_share": float(1 - finite.size / n_boot),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--items", type=Path, required=True)
    for side in ("a", "b"):
        parser.add_argument(f"--{side}-greedy", type=Path, required=True)
        parser.add_argument(f"--{side}-samples", type=Path, required=True)
    parser.add_argument("--target", type=float, required=True, help="the matched SUR")
    parser.add_argument("--names", nargs=2, default=["A", "B"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    lines = args.items.read_text(encoding="utf-8").splitlines()
    items = [json.loads(line) for line in lines if line.strip()]
    clusters = sorted({str(item.get("meta", {}).get("cluster", item["id"])) for item in items})
    counts = [
        curve_counts(items, read_outputs(greedy), read_samples(samples), clusters)
        for greedy, samples in ((args.a_greedy, args.a_samples), (args.b_greedy, args.b_samples))
    ]
    result = compare_at_sur(*counts, args.target, n_boot=args.n_boot, seed=args.seed)
    report = {"names": {"a": args.names[0], "b": args.names[1]}, "n": len(items), **result}
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    d = result["difference"]
    print(
        f"false alarms at SUR {args.target:.3f}: {args.names[0]} {result['a']['fa_at_target']:.3f}  "
        f"{args.names[1]} {result['b']['fa_at_target']:.3f}  diff {d['estimate']:+.3f} "
        f"[{d['low']:+.3f}, {d['high']:+.3f}]  p={result['p_value']:.4f}  "
        f"unreachable {result['unreachable_share']:.3f}"
    )


if __name__ == "__main__":
    main()
