import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
Image = pytest.importorskip("PIL.Image")

from cgm_ml.infer.embed import embed, image_features, knn  # noqa: E402


def test_image_features_takes_the_pooled_output_or_the_tensor() -> None:
    tensor = object()
    assert image_features(SimpleNamespace(pooler_output=tensor, last_hidden_state=1)) is tensor
    assert image_features(tensor) is tensor
    assert image_features((tensor, 1)) is tensor


def _photos(tmp_path: Path, shades: list[int]) -> Path:
    rows = tmp_path / "rows.jsonl"
    with rows.open("w") as f:
        for i, shade in enumerate(shades):
            Image.new("RGB", (8, 8), (shade, 0, 255 - shade)).save(tmp_path / f"{i}.png")
            f.write(json.dumps({"id": f"p{i}", "images": [f"{i}.png"]}) + "\n")
    return rows


class _Processor:
    def __call__(self, images, return_tensors):  # noqa: ANN001, ANN204, ARG002
        pixels = torch.tensor(np.asarray(images), dtype=torch.float32).permute(2, 0, 1) / 255
        return {"pixel_values": pixels[None]}


class _Model:
    def to(self, device):  # noqa: ANN001, ANN202, ARG002
        return self

    def eval(self):  # noqa: ANN202
        return self

    def get_image_features(self, pixel_values):  # noqa: ANN001, ANN202
        # transformers 5 returns an output object, as SigLIP 2 does on Miyabi
        return SimpleNamespace(pooler_output=pixel_values.mean(dim=(2, 3)))


def test_embed_writes_unit_features_and_knn_finds_the_nearest(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        transformers.AutoProcessor, "from_pretrained", lambda *a, **k: _Processor()
    )
    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", lambda *a, **k: _Model())
    train = tmp_path / "train"
    query = tmp_path / "query"
    train.mkdir()
    query.mkdir()
    embed("siglip", _photos(train, [0, 120, 250]), tmp_path / "train.npz", 2, 0, device="cpu")
    embed("siglip", _photos(query, [240, 10]), tmp_path / "query.npz", 2, 0, device="cpu")

    saved = np.load(tmp_path / "train.npz")
    assert saved["ids"].tolist() == ["p0", "p1", "p2"]
    assert np.allclose(np.linalg.norm(saved["feats"].astype(np.float32), axis=1), 1, atol=1e-2)

    out = tmp_path / "knn.jsonl"
    knn(tmp_path / "query.npz", tmp_path / "train.npz", 2, out, device="cpu")
    found = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["id"] for r in found] == ["p0", "p1"]
    assert found[0]["neighbors"][0] == "p2"  # the reddest query is nearest the reddest photo
    assert found[1]["neighbors"][0] == "p0"
    assert len(found[0]["scores"]) == 2
