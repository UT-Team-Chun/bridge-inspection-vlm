"""The W&B guard: no media can be built, and the run settings default to safe values."""

from types import ModuleType

from cgm_ml.wandb_guard import MEDIA_TYPES, PROJECT, block_media, safe_env


def fake_wandb() -> ModuleType:
    module = ModuleType("wandb")
    for name in ("Image", "Video", "Table"):

        class Media:
            def __init__(self, data: object) -> None:
                self.data = data

        setattr(module, name, Media)
    return module


def test_media_types_yield_nothing_and_tables_are_untouched() -> None:
    wandb = fake_wandb()
    table = wandb.Table
    block_media(wandb)
    pixels = object()
    assert wandb.Image(pixels) is None
    assert wandb.Video(pixels, fps=4) is None
    assert wandb.Table is table  # text and numbers still go through
    assert wandb.cgm_media_blocked is True
    assert {"Image", "Video", "Audio"} <= set(MEDIA_TYPES)
    assert not hasattr(wandb, "Audio")  # only what the module has is replaced


def test_safe_env_sets_defaults_and_keeps_explicit_values() -> None:
    env = {"WANDB_PROJECT": "other", "WANDB_CONSOLE": "wrap"}
    safe_env(env)
    assert env["WANDB_PROJECT"] == "other" and env["WANDB_CONSOLE"] == "wrap"
    assert env["WANDB_LOG_MODEL"] == "false" and env["WANDB_DISABLE_CODE"] == "true"
    assert env["WANDB_ERROR_REPORTING"] == "false"
    fresh: dict[str, str] = {}
    safe_env(fresh)
    assert fresh["WANDB_PROJECT"] == PROJECT == "civil-graph-model-oes2027"
