"""ms-swift 4.5.3's Gemma 4 forward on transformers 5.16: per-image features that also concatenate.

transformers 5.16's ``Gemma4Model.get_image_features`` returns ``pooler_output`` as a tuple of
per-image tensors (``torch.split``) and its own ``forward`` concatenates them
(``torch.cat(image_features, dim=0)``). ms-swift 4.5.3 replaces that forward with one written for a
single tensor, which calls ``image_features.to(device, dtype)`` and failed at the first SFT step
(Gemma 4 smoke 3557216, 2026-10-15: "'tuple' object has no attribute 'to'").

``apply`` wraps ``get_image_features`` so ``pooler_output`` is an ``ImageFeatures``: still the tuple
transformers' forward concatenates, and a ``.to`` that concatenates first, as ms-swift's forward
needs. Only Gemma 4 runs are patched (``wants_gemma4_patch``).
"""

from collections.abc import Callable, Sequence
from typing import Any

PATCHED = "cgm_image_features"


def make_image_features(torch: Any) -> type:  # noqa: ANN401
    """The tuple subclass, bound to ``torch`` (passed in, so the module imports without it)."""

    class ImageFeatures(tuple):
        """Per-image features; ``.to`` concatenates them along the token axis first."""

        __slots__ = ()

        def to(self, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            return torch.cat(tuple(self), dim=0).to(*args, **kwargs)

    return ImageFeatures


def wrap_get_image_features(original: Callable[..., Any], torch: Any) -> Callable[..., Any]:  # noqa: ANN401
    image_features = make_image_features(torch)

    def get_image_features(self: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        out = original(self, *args, **kwargs)
        pooled = getattr(out, "pooler_output", None)
        if isinstance(pooled, (tuple, list)) and not isinstance(pooled, image_features):
            out.pooler_output = image_features(pooled)
        return out

    setattr(get_image_features, PATCHED, True)
    return get_image_features


def apply(model_cls: type, torch: Any) -> bool:  # noqa: ANN401
    """Patch ``model_cls.get_image_features`` once; True if it was patched now."""
    current = model_cls.get_image_features  # type: ignore[attr-defined]
    if getattr(current, PATCHED, False):
        return False
    model_cls.get_image_features = wrap_get_image_features(current, torch)  # type: ignore[attr-defined]
    return True


def wants_gemma4_patch(argv: Sequence[str]) -> bool:
    """True for an ms-swift process that trains a Gemma 4 model (``--model_type gemma4``)."""
    args = list(argv)
    if "--model_type=gemma4" in args:
        return True
    return any(a == "--model_type" and b == "gemma4" for a, b in zip(args, args[1:], strict=False))
