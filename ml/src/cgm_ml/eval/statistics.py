"""Cluster-bootstrap statistics for the evaluation protocol (docs/paper/oes2027_plan.md, R-4 i).

Photos of one bridge (site group) are correlated, so confidence intervals resample whole clusters.
Every metric is computed from a confusion matrix, so a bootstrap replicate is a cluster-weighted
sum of per-cluster confusion matrices: fast enough for 10,000 replicates over ~16k photos.

Paired comparisons (system A vs B on the same items) reuse the same cluster weights for both
systems; the two-sided p-value is the bootstrap share of differences on the wrong side of zero,
doubled. The ratio B / A gets its own interval, and against a margin (e.g. "B cuts A's miss rate by
20% or more": B / A < 0.8) a one-sided p-value, the share of replicate ratios at or above the
margin. Multiple comparisons use Holm (primary family) or Benjamini-Hochberg (secondary).
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Matrix = NDArray[np.float64]
MetricFn = Callable[[Matrix], float]


def confusion_by_cluster(
    y_true: Sequence[int], y_pred: Sequence[int], clusters: Sequence[str], n_labels: int
) -> tuple[list[str], Matrix]:
    """Per-cluster confusion matrices, shape (clusters, n_labels, n_labels) [true, pred]."""
    names = sorted(set(clusters))
    index = {name: i for i, name in enumerate(names)}
    counts = np.zeros((len(names), n_labels, n_labels))
    for t, p, c in zip(y_true, y_pred, clusters, strict=True):
        counts[index[c], t, p] += 1
    return names, counts


def accuracy(cm: Matrix) -> float:
    """Share of the diagonal."""
    total = cm.sum()
    return float(np.trace(cm) / total) if total else float("nan")


def macro_f1(cm: Matrix, labels: Sequence[int] | None = None) -> float:
    """Unweighted mean F1 over ``labels`` (default: labels present in the gold)."""
    support = cm.sum(axis=1)
    chosen = list(labels) if labels is not None else [i for i in range(len(cm)) if support[i] > 0]
    scores = []
    for i in chosen:
        tp = cm[i, i]
        precision_den = cm[:, i].sum()
        recall_den = support[i]
        precision = tp / precision_den if precision_den else 0.0
        recall = tp / recall_den if recall_den else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return float(np.mean(scores)) if scores else float("nan")


def quadratic_weighted_kappa(cm: Matrix) -> float:
    """Cohen's kappa with quadratic weights from a confusion matrix of ordinal labels."""
    n = len(cm)
    total = cm.sum()
    if total == 0:
        return float("nan")
    grid = np.arange(n)
    weights = (grid[:, None] - grid[None, :]) ** 2 / max(1, (n - 1) ** 2)
    expected = np.outer(cm.sum(axis=1), cm.sum(axis=0)) / total
    denominator = (weights * expected).sum()
    if denominator == 0:
        return 1.0
    return float(1.0 - (weights * cm).sum() / denominator)


@dataclass(frozen=True)
class Interval:
    """Point estimate with a percentile bootstrap interval."""

    estimate: float
    low: float
    high: float


_NAN_INTERVAL = Interval(float("nan"), float("nan"), float("nan"))


@dataclass(frozen=True)
class PairedComparison:
    """Difference B - A with its interval and two-sided bootstrap p-value; also the ratio B / A.

    ``ratio_p_value`` is the one-sided p-value for B / A below the ``ratio_margin`` asked for.
    """

    difference: Interval
    p_value: float
    ratio: Interval = _NAN_INTERVAL
    ratio_p_value: float = float("nan")


def cluster_weights(n_clusters: int, n_boot: int, seed: int) -> NDArray[np.int64]:
    """Multinomial cluster counts for each replicate, shape (n_boot, n_clusters)."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters), size=n_boot)


def _replicates(
    per_cluster: Matrix, weights: NDArray[np.int64], metric: MetricFn
) -> NDArray[np.float64]:
    pooled = np.einsum("bc,cij->bij", weights, per_cluster)
    return np.array([metric(m) for m in pooled])


def _interval(estimate: float, samples: NDArray[np.float64], alpha: float) -> Interval:
    finite = samples[np.isfinite(samples)]
    low, high = (
        np.quantile(finite, [alpha / 2, 1 - alpha / 2]) if finite.size else (np.nan, np.nan)
    )
    return Interval(estimate=estimate, low=float(low), high=float(high))


def bootstrap_metric(
    per_cluster: Matrix,
    metric: MetricFn,
    *,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Interval:
    """Metric on the pooled matrix with a cluster-bootstrap percentile interval (NaN if empty)."""
    if per_cluster.shape[0] == 0:
        return Interval(estimate=float("nan"), low=float("nan"), high=float("nan"))
    weights = cluster_weights(per_cluster.shape[0], n_boot, seed)
    return _interval(
        metric(per_cluster.sum(axis=0)), _replicates(per_cluster, weights, metric), alpha
    )


def paired_bootstrap(
    per_cluster_a: Matrix,
    per_cluster_b: Matrix,
    metric: MetricFn,
    *,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
    ratio_margin: float | None = None,
) -> PairedComparison:
    """Compare B against A on the same items and clusters (same resampled clusters for both)."""
    if per_cluster_a.shape != per_cluster_b.shape:
        msg = "both systems must be scored on the same clusters and labels"
        raise ValueError(msg)
    if per_cluster_a.shape[0] == 0:  # nothing to compare (e.g. no severe case in the items)
        nan = float("nan")
        return PairedComparison(difference=Interval(nan, nan, nan), p_value=nan)
    weights = cluster_weights(per_cluster_a.shape[0], n_boot, seed)
    replicates_a = _replicates(per_cluster_a, weights, metric)
    replicates_b = _replicates(per_cluster_b, weights, metric)
    diffs = replicates_b - replicates_a
    point_a, point_b = metric(per_cluster_a.sum(axis=0)), metric(per_cluster_b.sum(axis=0))
    finite = diffs[np.isfinite(diffs)]
    tail = min((finite <= 0).mean(), (finite >= 0).mean()) if finite.size else np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = replicates_b / replicates_a
        ratio = float(np.float64(point_b) / np.float64(point_a))
    finite_ratios = ratios[np.isfinite(ratios)]
    ratio_p = (
        float((finite_ratios >= ratio_margin).mean())
        if ratio_margin is not None and finite_ratios.size
        else float("nan")
    )
    return PairedComparison(
        difference=_interval(point_b - point_a, diffs, alpha),
        p_value=float(min(1.0, 2 * tail)),
        ratio=_interval(ratio, ratios, alpha),
        ratio_p_value=ratio_p,
    )


def metric_replicates(
    per_cluster: Matrix, metric: MetricFn, *, n_boot: int = 10_000, seed: int = 0
) -> tuple[float, NDArray[np.float64]]:
    """The metric on all items and on each cluster-bootstrap replicate (e.g. for a one-sided p)."""
    if per_cluster.shape[0] == 0:
        return float("nan"), np.full(n_boot, np.nan)
    weights = cluster_weights(per_cluster.shape[0], n_boot, seed)
    return float(metric(per_cluster.sum(axis=0))), _replicates(per_cluster, weights, metric)


def paired_replicates(
    per_cluster_a: Matrix,
    per_cluster_b: Matrix,
    metric: MetricFn,
    *,
    n_boot: int = 10_000,
    seed: int = 0,
) -> tuple[float, NDArray[np.float64]]:
    """B - A on all items and on each cluster-bootstrap replicate (same clusters for both), for
    statistics built from two differences on different items (e.g. a gain kept on another split)."""
    if per_cluster_a.shape != per_cluster_b.shape:
        msg = "both systems must be scored on the same clusters and labels"
        raise ValueError(msg)
    weights = cluster_weights(per_cluster_a.shape[0], n_boot, seed)
    diffs = _replicates(per_cluster_b, weights, metric) - _replicates(
        per_cluster_a, weights, metric
    )
    point = metric(per_cluster_b.sum(axis=0)) - metric(per_cluster_a.sum(axis=0))
    return float(point), diffs


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p_values[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg adjusted p-values (same order as the input)."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i], reverse=True)
    adjusted = [0.0] * m
    running = 1.0
    for position, i in enumerate(order):
        rank = m - position
        running = min(running, p_values[i] * m / rank)
        adjusted[i] = running
    return adjusted
