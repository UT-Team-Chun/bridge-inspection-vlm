"""Tests for the shard-by-shard LoRA merge (needs torch and safetensors; skipped without them).

uv run --group dev --with torch --with safetensors --with peft pytest tests/test_merge_lora.py
"""

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from safetensors.torch import load_file, save_file  # noqa: E402

from cgm_ml.merge_lora import lora_scaling, merge  # noqa: E402

Q = "model.language_model.layers.0.self_attn.q_proj"
V = "model.language_model.layers.1.self_attn.v_proj"
NORM = "model.language_model.layers.0.input_layernorm"


def _base(tmp_path: Path) -> tuple[Path, dict[str, object]]:
    torch.manual_seed(0)
    weights = {
        f"{Q}.weight": torch.randn(12, 8).to(torch.bfloat16),
        f"{NORM}.weight": torch.randn(8).to(torch.bfloat16),
        f"{V}.weight": torch.randn(6, 8).to(torch.bfloat16),
    }
    base = tmp_path / "base"
    base.mkdir()
    shards = {"model-00001-of-00002.safetensors": [f"{Q}.weight", f"{NORM}.weight"],
              "model-00002-of-00002.safetensors": [f"{V}.weight"]}  # fmt: skip
    weight_map = {}
    for shard, names in shards.items():
        save_file({n: weights[n] for n in names}, str(base / shard), metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(names, shard))
    (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    (base / "config.json").write_text('{"model_type": "toy"}')
    (base / "tokenizer.json").write_text("{}")
    (base / "CGM_VERIFIED.json").write_text('{"repo": "toy/base", "revision": "abc"}')
    (base / "SHA256SUMS").write_text("x  y\n")
    return base, weights


def _adapter(tmp_path: Path, **config: object) -> tuple[Path, dict[str, object]]:
    torch.manual_seed(1)
    tensors = {
        f"base_model.model.{Q}.lora_A.weight": torch.randn(4, 8),
        f"base_model.model.{Q}.lora_B.weight": torch.randn(12, 4),
        f"base_model.model.{V}.lora_A.weight": torch.randn(4, 8),
        f"base_model.model.{V}.lora_B.weight": torch.randn(6, 4),
    }
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    save_file(tensors, str(adapter / "adapter_model.safetensors"))
    cfg = {"r": 4, "lora_alpha": 8.0, "use_rslora": False, "use_dora": False, **config}
    (adapter / "adapter_config.json").write_text(json.dumps(cfg))
    return adapter, tensors


def test_merge_writes_peft_arithmetic_shard_by_shard(tmp_path: Path) -> None:
    base, weights = _base(tmp_path)
    adapter, lora = _adapter(tmp_path)
    out = tmp_path / "merged"
    record = merge(base, adapter, out, delete_base=True, device="cpu")
    assert record["modules"] == 2 and record["scaling"] == 2.0
    assert record["base_repo"] == "toy/base" and record["base_revision"] == "abc"
    merged = {**load_file(str(out / "model-00001-of-00002.safetensors")),
              **load_file(str(out / "model-00002-of-00002.safetensors"))}  # fmt: skip
    a, b = lora[f"base_model.model.{Q}.lora_A.weight"], lora[f"base_model.model.{Q}.lora_B.weight"]
    expected = (weights[f"{Q}.weight"].float() + (b @ a) * 2.0).to(torch.bfloat16)
    assert merged[f"{Q}.weight"].dtype == torch.bfloat16
    assert torch.equal(merged[f"{Q}.weight"], expected)
    assert torch.equal(merged[f"{NORM}.weight"], weights[f"{NORM}.weight"])  # not adapted
    assert not list(base.glob("*.safetensors"))  # --delete-base freed each shard
    names = {p.name for p in out.iterdir()}
    assert {
        "config.json",
        "tokenizer.json",
        "model.safetensors.index.json",
        "MERGED.json",
    } <= names
    assert "CGM_VERIFIED.json" not in names  # the merge is not the Hub's file set
    listed = {line.split()[1] for line in (out / "SHA256SUMS").read_text().splitlines()}
    assert listed == names - {"SHA256SUMS", "MERGED.json"}
    assert not (tmp_path / "merged.partial").exists()


def test_merge_equals_peft_merge_and_unload(tmp_path: Path) -> None:
    peft = pytest.importorskip("peft")
    base, weights = _base(tmp_path)
    adapter, lora = _adapter(tmp_path)
    merge(base, adapter, tmp_path / "ours", device="cpu")
    ours = load_file(str(tmp_path / "ours" / "model-00001-of-00002.safetensors"))

    class Attn(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = torch.nn.Linear(8, 12, bias=False)

    toy = torch.nn.Module()
    toy.attn = Attn().to(torch.bfloat16)
    toy.attn.q_proj.weight.data = weights[f"{Q}.weight"].clone()
    cfg = peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"], lora_dropout=0.0)
    wrapped = peft.get_peft_model(toy, cfg)
    layer = wrapped.base_model.model.attn.q_proj
    layer.lora_A["default"].weight.data = lora[f"base_model.model.{Q}.lora_A.weight"].clone()
    layer.lora_B["default"].weight.data = lora[f"base_model.model.{Q}.lora_B.weight"].clone()
    reference = wrapped.merge_and_unload().attn.q_proj.weight
    assert torch.equal(ours[f"{Q}.weight"], reference)


def test_refuses_what_a_plain_merge_cannot_reproduce(tmp_path: Path) -> None:
    assert lora_scaling({"r": 64, "lora_alpha": 128}) == 2.0
    assert lora_scaling({"r": 64, "lora_alpha": 128, "use_rslora": True}) == 16.0
    for bad in ({"use_dora": True}, {"modules_to_save": ["lm_head"]}, {"bias": "all"}):
        with pytest.raises(ValueError):
            lora_scaling({"r": 4, "lora_alpha": 8, **bad})
    base, _ = _base(tmp_path)
    adapter, lora = _adapter(tmp_path)
    tensors = {k.replace("layers.1", "layers.9"): v for k, v in lora.items()}
    save_file(tensors, str(adapter / "adapter_model.safetensors"))
    with pytest.raises(ValueError, match="not in the base"):
        merge(base, adapter, tmp_path / "out")
