"""The model view: every file linked, the two configs copied with the image budget set."""

import json
from pathlib import Path

import pytest

from cgm_ml.model_view import (
    make_view,
    patched_model_config,
    patched_processor_config,
    retarget,
)

CONFIG = {
    "image_processor": {
        "max_soft_tokens": 280,
        "image_seq_length": 280,
        "patch_size": 16,
        "pooling_kernel_size": 3,
    },
    "video_processor": {"max_soft_tokens": 70},
    "image_seq_length": 280,
    "processor_class": "Gemma4Processor",
}
MODEL = {
    "model_type": "gemma4",
    "vision_config": {"default_output_length": 280, "patch_size": 16, "pooling_kernel_size": 3},
}


def snapshot(tmp_path: Path) -> Path:
    src = tmp_path / "snap"
    src.mkdir()
    (src / "processor_config.json").write_text(json.dumps(CONFIG))
    (src / "config.json").write_text(json.dumps(MODEL))
    (src / "model-00001-of-00002.safetensors").write_bytes(b"weights")
    return src


def test_the_view_links_the_weights_and_sets_the_budget_in_both_configs(tmp_path: Path) -> None:
    src = snapshot(tmp_path)
    out = tmp_path / "view"
    record = make_view(src, out, 1120)
    assert (out / "model-00001-of-00002.safetensors").is_symlink()
    assert (out / "model-00001-of-00002.safetensors").read_bytes() == b"weights"
    for name in ("processor_config.json", "config.json"):
        assert not (out / name).is_symlink()
    processor = json.loads((out / "processor_config.json").read_text())
    assert processor["image_processor"]["max_soft_tokens"] == 1120
    assert processor["image_processor"]["image_seq_length"] == 1120
    assert processor["image_seq_length"] == 1120
    assert processor["video_processor"] == {"max_soft_tokens": 70}  # video left alone
    model = json.loads((out / "config.json").read_text())
    assert model["vision_config"]["default_output_length"] == 1120  # vLLM's image budget
    assert model["model_type"] == "gemma4"
    assert json.loads((src / "processor_config.json").read_text()) == CONFIG  # source untouched
    assert json.loads((src / "config.json").read_text()) == MODEL
    assert record["processor_config"]["max_soft_tokens"] == [280, 1120]
    assert record["config"]["max_soft_tokens"] == [280, 1120]
    assert json.loads((out / "VIEW.json").read_text())["linked"] == [
        "model-00001-of-00002.safetensors",
    ]


def test_retarget_fixes_an_old_view_without_writing_through_its_links(tmp_path: Path) -> None:
    src = snapshot(tmp_path)
    old = tmp_path / "old"  # a view from before config.json was patched: config.json a link
    old.mkdir()
    (old / "config.json").symlink_to(src / "config.json")
    old_processor = (
        CONFIG
        | {  # what the first version wrote: the inner image_seq_length left at 280
            "image_processor": CONFIG["image_processor"] | {"max_soft_tokens": 1120},
            "image_seq_length": 1120,
        }
    )
    (old / "processor_config.json").write_text(json.dumps(old_processor))
    (old / "VIEW.json").write_text(
        json.dumps(
            {"linked": ["config.json"], "processor_config": {"max_soft_tokens": [280, 1120]}}
        )
    )
    record = retarget(old, 1120)
    assert not (old / "config.json").is_symlink()
    assert (
        json.loads((old / "config.json").read_text())["vision_config"]["default_output_length"]
        == 1120
    )
    assert json.loads((src / "config.json").read_text()) == MODEL  # the snapshot untouched
    processor = json.loads((old / "processor_config.json").read_text())
    assert processor["image_processor"]["image_seq_length"] == 1120
    assert record["config"]["max_soft_tokens"] == [280, 1120]
    assert record["processor_config"]["max_soft_tokens"] == [280, 1120]
    assert record["linked"] == []


def test_only_supported_budgets_and_a_fresh_directory(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="one of"):
        patched_processor_config(CONFIG, 1024)
    with pytest.raises(ValueError, match="no image_processor"):
        patched_processor_config({"image_processor": {}}, 1120)
    with pytest.raises(ValueError, match="no vision_config"):
        patched_model_config({"vision_config": {}}, 1120)
    src = snapshot(tmp_path)
    (tmp_path / "view").mkdir()
    with pytest.raises(FileExistsError):
        make_view(src, tmp_path / "view", 1120)
