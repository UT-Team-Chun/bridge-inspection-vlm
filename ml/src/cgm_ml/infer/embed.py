"""Image embeddings and the nearest training photos, for E4 (pre-registration change log, 2026-10-22).

    python -m cgm_ml.infer.embed embed --model DIR --rows train/rows.jsonl --out train.npz
    python -m cgm_ml.infer.embed knn --query val.npz --index train.npz --k 8 --out knn_val.jsonl

``embed`` runs a SigLIP 2 image tower (``EMBED_MODEL``, fixed before any test run) over the rows'
first image at the model's own preprocessing and keeps the L2-normalized image features. ``knn``
returns, for every query photo, the ``k`` training photos with the largest cosine similarity. The
index holds training photos only, so a photo's own record (and its site's) cannot be among them:
training and evaluation sites are disjoint (``alg.core.inspection_record.splits``).
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

EMBED_MODEL = "google/siglip2-so400m-patch14-384"


def image_features(out):  # noqa: ANN001, ANN201 - a tensor or a transformers output
    """The image embeddings from ``get_image_features``: transformers 5 returns an output object
    whose ``pooler_output`` holds them (it returned the tensor itself before)."""
    pooled = getattr(out, "pooler_output", None)
    if pooled is not None:
        return pooled
    return out[0] if isinstance(out, (tuple, list)) else out


def _rows(path: Path) -> tuple[list[str], list[str]]:
    from cgm_ml.infer.batch_core import load_rows  # light; the GPU imports stay in embed()

    rows = load_rows(path)
    return [str(r["id"]) for r in rows], [r["images"][0] for r in rows]


class Photos:
    """The rows' photographs as the model's pixel values (a map-style dataset). At module level so
    that DataLoader workers can be spawned (macOS) as well as forked. ``transform`` names one of
    ``cgm_ml.datasets.equalise.TRANSFORMS`` (S6), applied before the model's own preprocessing."""

    def __init__(self, paths: Sequence[str], processor, transform: str = "raw") -> None:  # noqa: ANN001
        from cgm_ml.datasets.equalise import TRANSFORMS

        if transform not in TRANSFORMS:
            raise ValueError(f"unknown transform {transform!r}: {sorted(TRANSFORMS)}")
        self.paths, self.processor, self.transform = list(paths), processor, transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):  # noqa: ANN204
        from PIL import Image

        from cgm_ml.datasets.equalise import TRANSFORMS

        image = TRANSFORMS[self.transform](Image.open(self.paths[i]))
        return self.processor(images=image, return_tensors="pt")["pixel_values"][0]


def embed(
    model_dir: str,
    rows: Path,
    out: Path,
    batch_size: int,
    workers: int,
    device: str = "cuda",
    dtype: str = "bfloat16",
    transform: str = "raw",
) -> None:
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModel, AutoProcessor

    ids, paths = _rows(rows)
    processor = AutoProcessor.from_pretrained(model_dir)
    torch_dtype = getattr(torch, dtype)
    model = AutoModel.from_pretrained(model_dir, dtype=torch_dtype).to(device).eval()
    photos = Photos(paths, processor, transform)
    loader = DataLoader(photos, batch_size=batch_size, num_workers=workers)
    chunks = []
    with torch.inference_mode():
        for pixels in loader:
            result = model.get_image_features(pixel_values=pixels.to(device, torch_dtype))
            feats = torch.nn.functional.normalize(image_features(result).float(), dim=-1)
            chunks.append(feats.cpu().numpy().astype(np.float16))
    np.savez(out, ids=np.array(ids), feats=np.concatenate(chunks), transform=np.array(transform))
    print(f"wrote {out} ({len(ids)} photos, dim {chunks[0].shape[1]}, transform {transform})")


def knn(
    query: Path, index: Path, k: int, out: Path, chunk: int = 4096, device: str = "cuda"
) -> None:
    import torch

    q, x = np.load(query), np.load(index)
    xi = torch.from_numpy(x["feats"].astype(np.float32)).to(device)
    index_ids = x["ids"]
    qf = q["feats"].astype(np.float32)
    with out.open("w", encoding="utf-8") as f:
        for start in range(0, len(qf), chunk):
            sims = torch.from_numpy(qf[start : start + chunk]).to(device) @ xi.T
            top = torch.topk(sims, k, dim=1)
            for row, (scores, idx) in enumerate(zip(top.values.tolist(), top.indices.tolist())):
                record = {
                    "id": str(q["ids"][start + row]),
                    "neighbors": [str(index_ids[i]) for i in idx],
                    "scores": [round(s, 4) for s in scores],
                }
                f.write(json.dumps(record) + "\n")
    print(f"wrote {out} ({len(qf)} queries, k={k})")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed")
    e.add_argument("--model", required=True)
    e.add_argument("--rows", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--batch-size", type=int, default=128)
    e.add_argument("--workers", type=int, default=16)
    e.add_argument("--device", default="cuda", help="cuda on the clusters, mps on the Mac")
    e.add_argument("--dtype", default="bfloat16", help="float16 is faster on mps")
    e.add_argument("--transform", default="raw", help="raw | eq | eqd (cgm_ml.datasets.equalise)")
    n = sub.add_parser("knn")
    n.add_argument("--query", type=Path, required=True)
    n.add_argument("--index", type=Path, required=True)
    n.add_argument("--k", type=int, default=8)
    n.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.cmd == "embed":
        embed(args.model, args.rows, args.out, args.batch_size, args.workers, args.device,
              args.dtype, args.transform)  # fmt: skip
    else:
        knn(args.query, args.index, args.k, args.out)


if __name__ == "__main__":
    main()
