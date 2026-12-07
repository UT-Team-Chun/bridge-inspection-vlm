"""Weights & Biases in this project: metrics, configs and text only, never photos or weights.

The MLIT photos may not leave Miyabi and the onprem-k8s on-prem nodes (docs/paper/oes2027_plan.md A-0),
but ms-swift's GRPO trainer attaches every prompt's photo to the completion table it sends to W&B
(``wandb.Image``). ``block_media`` replaces wandb's media types with a stub that yields None, so
a table cell stays empty and nothing but text and numbers is uploaded. The swift plugin calls it on
import, which covers every ``swift sft`` / ``swift rlhf`` process of this project.

``safe_env`` gives the run settings their safe defaults (explicit values win):

* ``WANDB_LOG_MODEL=false``: no checkpoints or merged weights as artifacts;
* ``WANDB_CONSOLE=off``: no stdout/stderr capture;
* ``WANDB_DISABLE_CODE=true``: no source snapshot;
* ``WANDB_ERROR_REPORTING=false``: no crash reports to W&B;
* ``WANDB_PROJECT=civil-graph-model-oes2027``.
"""

import os
from collections.abc import MutableMapping
from types import ModuleType
from typing import Any

PROJECT = "civil-graph-model-oes2027"
MEDIA_TYPES: tuple[str, ...] = ("Image", "Video", "Audio", "Object3D", "Molecule", "Html")
SAFE_DEFAULTS: dict[str, str] = {
    "WANDB_PROJECT": PROJECT,
    "WANDB_LOG_MODEL": "false",
    "WANDB_CONSOLE": "off",
    "WANDB_DISABLE_CODE": "true",
    "WANDB_SILENT": "true",
    "WANDB_ERROR_REPORTING": "false",
}


class BlockedMedia:
    """Stands in for ``wandb.Image`` and the other media types: constructing one yields None, so a
    table cell or logged value is simply empty and no pixels are ever read into wandb."""

    def __new__(cls, *args: Any, **kwargs: Any) -> None:  # type: ignore[misc]  # noqa: ANN401
        return None


def block_media(wandb: ModuleType) -> None:
    """Make ``wandb.Image`` (and every other media type) unable to carry any data."""
    for name in MEDIA_TYPES:
        if hasattr(wandb, name):
            setattr(wandb, name, BlockedMedia)
    wandb.cgm_media_blocked = True  # type: ignore[attr-defined]


def safe_env(environ: MutableMapping[str, str] | None = None) -> None:
    env = os.environ if environ is None else environ
    for key, value in SAFE_DEFAULTS.items():
        env.setdefault(key, value)
