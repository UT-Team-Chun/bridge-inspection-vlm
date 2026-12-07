"""The Gemma 4 image-feature patch: a tuple for transformers' forward, a tensor after ``.to``."""

from types import SimpleNamespace
from typing import Any

from cgm_ml.gemma4_patch import apply, make_image_features, wants_gemma4_patch


class FakeTensor:
    def __init__(self, rows: list[int]) -> None:
        self.rows = rows
        self.moved: tuple = ()

    def to(self, *args: Any, **kwargs: Any) -> "FakeTensor":  # noqa: ANN401
        self.moved = (args, kwargs)
        return self


class FakeTorch:
    @staticmethod
    def cat(parts: tuple, dim: int) -> FakeTensor:
        assert dim == 0
        return FakeTensor([row for part in parts for row in part.rows])


class Model:
    def get_image_features(self, pixel_values: Any, positions: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        return SimpleNamespace(pooler_output=(FakeTensor([1, 2]), FakeTensor([3])))


def test_the_features_stay_a_tuple_and_concatenate_on_to() -> None:
    class Patched(Model):
        pass

    assert apply(Patched, FakeTorch) is True
    assert apply(Patched, FakeTorch) is False  # once
    features = Patched().get_image_features(None, None, return_dict=True).pooler_output
    assert (
        isinstance(features, tuple) and len(features) == 2
    )  # transformers' torch.cat still works
    moved = features.to("cuda:0", "bf16")  # ms-swift 4.5.3's forward
    assert moved.rows == [1, 2, 3]
    assert moved.moved == (("cuda:0", "bf16"), {})


def test_a_tensor_output_is_left_alone() -> None:
    class Single(Model):
        def get_image_features(self, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            return SimpleNamespace(pooler_output=FakeTensor([7]))

    apply(Single, FakeTorch)
    assert Single().get_image_features(None, None).pooler_output.rows == [7]
    assert issubclass(make_image_features(FakeTorch), tuple)


def test_only_gemma4_processes_are_patched() -> None:
    assert wants_gemma4_patch(["sft.py", "--model_type", "gemma4"])
    assert wants_gemma4_patch(["rlhf.py", "--model_type=gemma4"])
    assert not wants_gemma4_patch(["sft.py", "--model_type", "qwen3_5"])
