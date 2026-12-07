"""Tests for resharding a safetensors checkpoint (needs torch and safetensors; skipped without them).

uv run --group dev --with torch --with safetensors pytest tests/test_reshard.py
"""

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from safetensors.torch import load_file, save_file  # noqa: E402

from cgm_ml.reshard import plan_shards, reshard  # noqa: E402


def test_plan_shards_keeps_order_and_puts_a_big_tensor_alone() -> None:
    sizes = [("a", 3), ("b", 3), ("c", 9), ("d", 1), ("e", 1)]
    assert plan_shards(sizes, 6) == [["a", "b"], ["c"], ["d", "e"]]


def test_reshard_copies_every_tensor_unchanged(tmp_path: Path) -> None:
    torch.manual_seed(0)
    first = {f"layer.{i}.weight": torch.randn(64, 64).to(torch.bfloat16) for i in range(6)}
    second = {"head.weight": torch.randn(64, 32).to(torch.bfloat16)}
    src = tmp_path / "src"
    src.mkdir()
    save_file(first, str(src / "model-00001-of-00002.safetensors"), metadata={"format": "pt"})
    save_file(second, str(src / "model-00002-of-00002.safetensors"), metadata={"format": "pt"})
    weight_map = {k: "model-00001-of-00002.safetensors" for k in first}
    weight_map |= {k: "model-00002-of-00002.safetensors" for k in second}
    (src / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 1}, "weight_map": weight_map})
    )
    (src / "config.json").write_text('{"model_type": "gemma4"}')
    out = tmp_path / "out"
    record = reshard(src, out, max_shard_gb=64 * 64 * 2 * 2 / 2**30)  # two 64x64 bf16 per shard
    assert len(record["shards"]) == 4  # 2 + 2 + 2 + the head
    index = json.loads((out / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"]) == set(weight_map)
    merged = {}
    for shard in sorted(set(index["weight_map"].values())):
        merged |= load_file(str(out / shard))
    for name, tensor in (first | second).items():
        assert torch.equal(merged[name], tensor)
    assert (out / "config.json").read_text() == '{"model_type": "gemma4"}'
    assert not (out / "config.json").is_symlink()
    with pytest.raises(FileExistsError):
        reshard(src, out, max_shard_gb=5)
