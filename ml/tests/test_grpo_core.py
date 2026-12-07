"""Tests for the GRPO bookkeeping of cgm_ml.train.grpo_hf (ms-swift's rules, without torch)."""

import statistics

import pytest

from cgm_ml.infer.batch_core import cut_at_stop
from cgm_ml.train.grpo_core import (
    ADVANTAGE_EPS,
    MAX_RESAMPLE_TIMES,
    advantages,
    chunked,
    completion_tokens,
    group_std,
    groups_of,
    pick_groups,
    resample_indices,
    varying_groups,
)


def test_group_std_is_the_unbiased_one() -> None:
    values = [0.2, 0.9, 0.4, 0.4]
    assert group_std(values) == pytest.approx(statistics.stdev(values))
    assert group_std([0.7]) == 0.0
    assert group_std([0.5, 0.5, 0.5]) == 0.0


def test_advantages_are_normalized_within_each_group() -> None:
    rewards = [1.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.5]
    out = advantages(rewards, 4)
    std = statistics.stdev(rewards[:4])  # 0.5
    assert out[:4] == pytest.approx([(r - 0.25) / (std + ADVANTAGE_EPS) for r in rewards[:4]])
    assert out[4:] == [0.0, 0.0, 0.0, 0.0]  # no spread: no signal
    assert sum(out[:4]) == pytest.approx(0.0)


def test_groups_must_split_evenly() -> None:
    assert groups_of([1, 2, 3, 4], 2) == [[1, 2], [3, 4]]
    with pytest.raises(ValueError, match="groups of 3"):
        groups_of([1, 2, 3, 4], 3)


def test_dynamic_sampling_keeps_groups_that_vary_in_order() -> None:
    assert varying_groups([1.0, 0.0, 0.3, 0.3], 2) == [True, False]
    varying = [[True, False, True], [False, True]]
    assert pick_groups(varying, 2) == [(0, 0), (0, 2)]
    assert pick_groups(varying, 3) == [(0, 0), (0, 2), (1, 1)]
    assert pick_groups(varying, 4) is None  # too few: sample another batch or fall back
    assert MAX_RESAMPLE_TIMES == 3


def test_resampled_rows_depend_only_on_the_step() -> None:
    first = resample_indices(1000, 16, 42, step=7, attempt=1)
    assert first == resample_indices(1000, 16, 42, step=7, attempt=1)  # a resumed run agrees
    assert len(set(first)) == 16 and all(0 <= i < 1000 for i in first)
    assert first != resample_indices(1000, 16, 42, step=7, attempt=2)
    assert first != resample_indices(1000, 16, 42, step=8, attempt=1)


def test_dapo_normalizer_counts_every_completion_token() -> None:
    assert completion_tokens([40, 256, 3]) == 299  # cut-off completions count too
    assert completion_tokens([]) == 1


def test_cut_at_stop_keeps_the_stop_token() -> None:
    assert cut_at_stop([5, 7, 2, 0, 0], {2, 3}) == ([5, 7, 2], True)
    assert cut_at_stop([3, 0], {2, 3}) == ([3], True)
    assert cut_at_stop([5, 7, 9], {2, 3}) == ([5, 7, 9], False)  # ran into the token limit


def test_chunked_keeps_the_order_and_every_item() -> None:
    rows = list(range(16))
    assert chunked(rows, 16) == [rows]
    assert chunked(rows, 4) == [rows[0:4], rows[4:8], rows[8:12], rows[12:16]]
    assert [x for piece in chunked(rows, 5) for x in piece] == rows
    with pytest.raises(ValueError, match="< 1"):
        chunked(rows, 0)
