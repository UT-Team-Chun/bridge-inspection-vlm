"""Row helpers shared by the entry points: image paths in exported rows are relative.

Exports write ``images`` relative to the rows file's directory, so the same rows work on the Mac,
on Miyabi and inside onprem-k8s pods (where the data are staged under a different root). Entry points
resolve them against the rows file before use.

A run on part of the rows (the E6 SFT pilot uses 20%) keeps the rows whose id hashes below the
fraction, so the subset is the same on every machine and for every chained job:

    python -m cgm_ml.datasets.rows count train/sft.jsonl --fraction 0.2
    python -m cgm_ml.datasets.rows resolve train/rows.jsonl /tmp/rows.resolved.jsonl  # for swift rlhf
"""

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def resolve_row_images(row: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    """Return the row with every relative image path made absolute against ``base_dir``."""
    images = row.get("images")
    if not images:
        return row
    resolved = [str(p) if Path(p).is_absolute() else str((base_dir / p).resolve()) for p in images]
    return {**row, "images": resolved}


def keep_fraction(row_id: str, fraction: float, seed: int = 0) -> bool:
    """Whether a row belongs to the seeded ``fraction`` subset (stable: a hash of its id)."""
    if fraction >= 1:
        return True
    digest = hashlib.sha256(f"{seed}:{row_id}".encode()).hexdigest()
    return int(digest[:13], 16) / 16**13 < fraction


def _rows(src: Path, fraction: float, seed: int) -> list[dict[str, Any]]:
    with src.open(encoding="utf-8") as reader:
        rows = [json.loads(line) for line in reader if line.strip()]
    return [row for row in rows if keep_fraction(str(row.get("id", "")), fraction, seed)]


def write_resolved_rows(src: Path, dst: Path, *, fraction: float = 1.0, seed: int = 0) -> Path:
    """Copy a rows JSONL with absolute image paths (for trainers that read paths verbatim),
    keeping the seeded ``fraction`` subset."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    base = src.resolve().parent
    with dst.open("w", encoding="utf-8") as writer:
        for row in _rows(src, fraction, seed):
            writer.write(json.dumps(resolve_row_images(row, base), ensure_ascii=False) + "\n")
    return dst


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    count = sub.add_parser("count", help="print the number of rows in the subset")
    count.add_argument("rows", type=Path)
    resolve = sub.add_parser("resolve", help="write the subset with absolute image paths")
    resolve.add_argument("rows", type=Path)
    resolve.add_argument("out", type=Path)
    for command in (count, resolve):
        command.add_argument("--fraction", type=float, default=1.0)
        command.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.command == "resolve":
        out = write_resolved_rows(args.rows, args.out, fraction=args.fraction, seed=args.seed)
        print(out)
        return
    print(len(_rows(args.rows, args.fraction, args.seed)))


if __name__ == "__main__":
    main()
