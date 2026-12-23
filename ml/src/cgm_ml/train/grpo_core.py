"""GRPO bookkeeping that needs no GPU: group statistics, advantages, dynamic sampling.

``cgm_ml.train.grpo_hf`` trains a model ms-swift does not run (LLM-jp-4-VL-9B) with the recipe of
ms-swift's GRPO runs (E14, E15, E22, E23). These are ms-swift 4.5.3's rules, re-written without
torch so they are tested on the Mac:

- the reward of a completion is the sum of its weighted terms (``cgm_ml.rewards``, weights of one);
- advantages (``swift.rl_core.advantage.compute_advantages``, ``advantage_estimator`` grpo,
  ``scale_rewards`` group): the reward minus its group's mean, divided by the group's standard
  deviation (unbiased, as ``torch.std``) plus 1e-4;
- dynamic sampling (``GRPOTrainer._dynamic_sampling``, DAPO): the groups whose rewards do not
  vary (std 0) are dropped, and more batches of prompts are sampled until enough groups vary;
  ms-swift looks at the first batch and at most two more (``max_resample_times`` 3: the third
  resample is generated but never looked at). If they still fall short, the step trains on the
  first batch as it was.
"""

import math
import random
from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")

ADVANTAGE_EPS = 1e-4  # swift.rl_core.advantage.compute_advantages
MAX_RESAMPLE_TIMES = 3  # grpo.pbs --max_resample_times


def group_std(values: Sequence[float]) -> float:
    """Unbiased standard deviation (``torch.std``'s default); 0 for fewer than two values."""
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))


def groups_of(values: Sequence[float], k: int) -> list[list[float]]:
    """Consecutive groups of ``k`` (a prompt's completions are generated next to each other)."""
    if k < 1 or len(values) % k:
        msg = f"{len(values)} values do not split into groups of {k}"
        raise ValueError(msg)
    return [list(values[i : i + k]) for i in range(0, len(values), k)]


def advantages(rewards: Sequence[float], k: int) -> list[float]:
    """GRPO advantages: (reward - group mean) / (group std + 1e-4)."""
    out: list[float] = []
    for group in groups_of(rewards, k):
        mean = sum(group) / len(group)
        std = group_std(group)
        out.extend((r - mean) / (std + ADVANTAGE_EPS) for r in group)
    return out


def varying_groups(rewards: Sequence[float], k: int) -> list[bool]:
    """Whether each group's rewards vary (std > 0), the groups dynamic sampling keeps."""
    return [group_std(group) > 0 for group in groups_of(rewards, k)]


def pick_groups(varying: Sequence[Sequence[bool]], want: int) -> list[tuple[int, int]] | None:
    """The first ``want`` varying groups over the batches so far, as (batch, group), or None.

    ``varying[b][g]`` says whether group ``g`` of batch ``b`` varies. Groups are taken in order:
    the first batch's, then the resampled batches' (ms-swift keeps them in that order).
    """
    picked = [(b, g) for b, batch in enumerate(varying) for g, ok in enumerate(batch) if ok]
    return picked[:want] if len(picked) >= want else None


def resample_indices(n_rows: int, count: int, seed: int, step: int, attempt: int) -> list[int]:
    """Rows for a resampled batch: ``count`` distinct rows, fixed by (seed, step, attempt).

    ms-swift draws them from a second shuffled pass over the dataset; drawing them from the
    step instead needs no iterator state, so a resumed run samples the same rows.
    """
    rng = random.Random(f"{seed}:{step}:{attempt}")  # noqa: S311 - sampling, not security
    return rng.sample(range(n_rows), count)


def completion_tokens(lengths: Sequence[int]) -> int:
    """DAPO's normalizer: the completion tokens of the whole generation batch.

    ms-swift counts every completion, cut-off ones too (``num_items_in_batch``, before the
    overlong filter removes them from the loss).
    """
    return max(1, sum(lengths))


def chunked(items: Sequence[T], size: int) -> list[Sequence[T]]:
    """``items`` in consecutive pieces of at most ``size`` (generation on a smaller GPU)."""
    if size < 1:
        msg = f"chunk size {size} < 1"
        raise ValueError(msg)
    return [items[i : i + size] for i in range(0, len(items), size)]
