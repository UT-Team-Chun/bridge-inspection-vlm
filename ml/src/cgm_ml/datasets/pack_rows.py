r"""Pack a rows file and every image it names into tar shards with ``SHA256SUMS``.

    cd ml && PYTHONPATH=src:../alg uv run --group analysis python -m cgm_ml.datasets.pack_rows \
        --rows ../data/derived/inspection_vlm/chubu_v1/export/test_region/rows_all.jsonl \
        --out ../data/derived/inspection_vlm/chubu_v1/export/test_region/shards_all

For a job whose rows were extended after the export (the Chubu ``rows_all.jsonl`` with Kanto's
reproduction rows): the shards hold the rows file under its own name and each image at the path
the rows give (relative to the rows file's folder), so unpacking them in one folder reproduces
what the job reads. Every image must exist. Prints counts.
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from cgm_ml.datasets.image_cache import write_shards


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    folder = args.rows.parent
    rows = [json.loads(x) for x in args.rows.read_text(encoding="utf-8").splitlines() if x]
    names = sorted({name for r in rows for name in r["images"]})
    missing = [n for n in names if not (folder / n).is_file()]
    if missing:
        msg = f"{len(missing)} images named by {args.rows} are missing, e.g. {missing[0]}"
        raise SystemExit(msg)
    files = [(args.rows, args.rows.name), *((folder / n, n) for n in names)]
    shards = write_shards(files, args.out)
    print(json.dumps({"rows": len(rows), "images": len(names), "shards": len(shards)}))


if __name__ == "__main__":
    main()
