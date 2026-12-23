"""The parts of the prompt parity check that need no model."""

import pytest

pytest.importorskip("swift")  # the module imports ms-swift, installed only on the GPU sites

from cgm_ml.infer.prompt_parity import first_difference, training_sequence  # noqa: E402


class FakeTemplate:
    def encode(self, row: dict) -> dict:
        return {"input_ids": [1, 2, 3, 4, 5], "labels": [-100, -100, -100, 4, 5]}


def test_the_training_sequence_and_where_its_loss_starts() -> None:
    assert training_sequence(FakeTemplate(), {}) == ([1, 2, 3, 4, 5], 3)


def test_first_difference() -> None:
    assert first_difference([1, 2, 3], [1, 2, 3]) is None
    assert first_difference([1, 2, 3], [1, 9, 3]) == 1
    assert first_difference([1, 2], [1, 2, 3]) == 2
