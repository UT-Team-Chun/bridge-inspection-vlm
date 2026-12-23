"""LLM-jp-4-VL's remote model class on transformers 5: ``post_init()`` after its ``__init__``.

The class (``modeling_llmjpvl.LLMjpVLModel``, loaded with trust_remote_code) was written for
transformers 4.57 and never calls ``post_init()``. transformers 5 relies on it: ``from_pretrained``
reads ``all_tied_weights_keys``, which ``post_init()`` sets, and failed without it (job 3559401,
2026-10-15: "'LLMjpVLModel' object has no attribute 'all_tied_weights_keys'"). ``with_post_init``
wraps the class's ``__init__`` once. Framework-free, so it is tested on the Mac.
"""

import functools
import json
from pathlib import Path
from typing import Any

PATCHED = "_cgm_post_init"


def with_post_init(cls: type) -> type:
    """Make ``cls(...)`` end with ``self.post_init()``, as transformers 5 models do (once)."""
    if getattr(cls, PATCHED, False):
        return cls
    original = cls.__init__

    @functools.wraps(original)
    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        original(self, *args, **kwargs)
        self.post_init()

    cls.__init__ = __init__  # type: ignore[misc]
    setattr(cls, PATCHED, True)
    return cls


def auto_model_reference(model_dir: str | Path) -> str:
    """The remote class of ``AutoModel`` in the checkpoint's ``config.json`` (``auto_map``)."""
    config = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    return str(config["auto_map"]["AutoModel"])
