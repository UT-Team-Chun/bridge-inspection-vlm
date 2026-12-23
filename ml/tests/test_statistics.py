"""Tests for the cluster-bootstrap statistics."""

import numpy as np
import pytest

from cgm_ml.eval.statistics import (
    accuracy,
    benjamini_hochberg,
    bootstrap_metric,
    cluster_weights,
    confusion_by_cluster,
    holm,
    macro_f1,
    paired_bootstrap,
    paired_replicates,
    quadratic_weighted_kappa,
)


def test_confusion_by_cluster_shapes_and_counts() -> None:
    names, cm = confusion_by_cluster([0, 1, 1], [0, 1, 0], ["b", "a", "a"], n_labels=2)
    assert names == ["a", "b"]
    assert cm.shape == (2, 2, 2)
    assert cm[0, 1, 1] == 1
    assert cm[0, 1, 0] == 1
    assert cm[1, 0, 0] == 1


def test_accuracy_and_macro_f1() -> None:
    cm = np.array([[3.0, 1.0], [0.0, 2.0]])
    assert accuracy(cm) == pytest.approx(5 / 6)
    f1_0 = 2 * (3 / 3) * (3 / 4) / (3 / 3 + 3 / 4)
    f1_1 = 2 * (2 / 3) * (2 / 2) / (2 / 3 + 2 / 2)
    assert macro_f1(cm) == pytest.approx((f1_0 + f1_1) / 2)
    assert macro_f1(cm, labels=[1]) == pytest.approx(f1_1)
    assert np.isnan(accuracy(np.zeros((2, 2))))
    assert np.isnan(macro_f1(np.zeros((2, 2))))
    assert macro_f1(np.array([[0.0, 2.0], [0.0, 0.0]])) == 0.0


def test_qwk_known_values() -> None:
    assert quadratic_weighted_kappa(np.diag([5.0, 5.0, 5.0])) == pytest.approx(1.0)
    reversed_cm = np.array([[0.0, 0.0, 5.0], [0.0, 5.0, 0.0], [5.0, 0.0, 0.0]])
    assert quadratic_weighted_kappa(reversed_cm) == pytest.approx(-1.0)
    assert np.isnan(quadratic_weighted_kappa(np.zeros((3, 3))))
    assert quadratic_weighted_kappa(np.array([[4.0]])) == 1.0


def test_qwk_matches_direct_formula() -> None:
    rng = np.random.default_rng(1)
    true = rng.integers(0, 5, 400)
    pred = np.clip(true + rng.integers(-1, 2, 400), 0, 4)
    cm = np.zeros((5, 5))
    for t, p in zip(true, pred, strict=True):
        cm[t, p] += 1
    w = (np.subtract.outer(np.arange(5), np.arange(5)) ** 2) / 16
    expected_cm = np.outer(cm.sum(1), cm.sum(0)) / cm.sum()
    direct = 1 - (w * cm).sum() / (w * expected_cm).sum()
    assert quadratic_weighted_kappa(cm) == pytest.approx(direct)


def test_cluster_weights_sum_to_cluster_count() -> None:
    weights = cluster_weights(7, 50, seed=3)
    assert weights.shape == (50, 7)
    assert (weights.sum(axis=1) == 7).all()


def test_bootstrap_interval_contains_estimate() -> None:
    rng = np.random.default_rng(0)
    clusters = [f"c{i // 10}" for i in range(400)]
    true = rng.integers(0, 2, 400)
    pred = np.where(rng.random(400) < 0.8, true, 1 - true)
    _, cm = confusion_by_cluster(true.tolist(), pred.tolist(), clusters, 2)
    interval = bootstrap_metric(cm, accuracy, n_boot=500, seed=1)
    assert interval.low <= interval.estimate <= interval.high
    assert 0.7 < interval.estimate < 0.9


def test_paired_bootstrap_detects_a_real_gain_and_not_a_null() -> None:
    rng = np.random.default_rng(2)
    clusters = [f"c{i // 8}" for i in range(800)]
    true = rng.integers(0, 2, 800)
    weak = np.where(rng.random(800) < 0.6, true, 1 - true)
    strong = np.where(rng.random(800) < 0.9, true, 1 - true)
    _, cm_weak = confusion_by_cluster(true.tolist(), weak.tolist(), clusters, 2)
    _, cm_strong = confusion_by_cluster(true.tolist(), strong.tolist(), clusters, 2)
    gain = paired_bootstrap(cm_weak, cm_strong, accuracy, n_boot=500, seed=0)
    assert gain.difference.estimate > 0.2
    assert gain.p_value < 0.01
    same = paired_bootstrap(cm_weak, cm_weak, accuracy, n_boot=200, seed=0)
    assert same.difference.estimate == 0.0
    assert same.p_value == 1.0
    with pytest.raises(ValueError, match="same clusters"):
        paired_bootstrap(cm_weak, cm_weak[:3], accuracy, n_boot=10)


def test_paired_bootstrap_ratio_and_its_margin_test() -> None:
    rng = np.random.default_rng(3)
    clusters = [f"c{i // 8}" for i in range(800)]
    true = rng.integers(0, 2, 800)
    weak = np.where(rng.random(800) < 0.6, true, 1 - true)
    strong = np.where(rng.random(800) < 0.9, true, 1 - true)
    _, cm_weak = confusion_by_cluster(true.tolist(), weak.tolist(), clusters, 2)
    _, cm_strong = confusion_by_cluster(true.tolist(), strong.tolist(), clusters, 2)
    worse = paired_bootstrap(cm_strong, cm_weak, accuracy, n_boot=500, seed=0, ratio_margin=0.8)
    expected = accuracy(cm_weak.sum(axis=0)) / accuracy(cm_strong.sum(axis=0))
    assert worse.ratio.estimate == pytest.approx(expected)
    assert worse.ratio.low <= worse.ratio.estimate <= worse.ratio.high
    assert worse.ratio.high < 0.8 and worse.ratio_p_value < 0.01  # B / A clearly below 0.8
    better = paired_bootstrap(cm_weak, cm_strong, accuracy, n_boot=200, seed=0, ratio_margin=0.8)
    assert better.ratio_p_value == 1.0
    assert np.isnan(paired_bootstrap(cm_weak, cm_strong, accuracy, n_boot=20).ratio_p_value)


def test_holm_and_bh_known_values() -> None:
    p = [0.01, 0.04, 0.03, 0.005]
    assert holm(p) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert benjamini_hochberg(p) == pytest.approx([0.02, 0.04, 0.04, 0.02])
    assert holm([0.9, 0.8]) == [1.0, 1.0]


def test_bootstrap_of_an_empty_subset_is_nan() -> None:
    interval = bootstrap_metric(np.zeros((0, 2, 2)), accuracy, n_boot=10)
    assert np.isnan(interval.estimate)
    assert np.isnan(interval.low)


def test_paired_bootstrap_with_no_clusters_is_nan() -> None:
    empty = np.zeros((0, 2, 2))
    result = paired_bootstrap(empty, empty, accuracy, n_boot=10)
    assert np.isnan(result.difference.estimate) and np.isnan(result.p_value)


def test_paired_replicates_agree_with_the_paired_bootstrap() -> None:
    rng = np.random.default_rng(3)
    clusters = [f"c{i // 8}" for i in range(400)]
    true = rng.integers(0, 2, 400)
    weak = np.where(rng.random(400) < 0.6, true, 1 - true)
    strong = np.where(rng.random(400) < 0.9, true, 1 - true)
    _, cm_weak = confusion_by_cluster(true.tolist(), weak.tolist(), clusters, 2)
    _, cm_strong = confusion_by_cluster(true.tolist(), strong.tolist(), clusters, 2)
    point, diffs = paired_replicates(cm_weak, cm_strong, accuracy, n_boot=300, seed=4)
    whole = paired_bootstrap(cm_weak, cm_strong, accuracy, n_boot=300, seed=4)
    assert point == pytest.approx(whole.difference.estimate) and diffs.shape == (300,)
    low, high = np.quantile(diffs, [0.025, 0.975])
    assert low == pytest.approx(whole.difference.low) and high == pytest.approx(
        whole.difference.high
    )
    with pytest.raises(ValueError, match="same clusters"):
        paired_replicates(cm_weak, cm_weak[:3], accuracy, n_boot=10)
