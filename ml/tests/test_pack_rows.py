"""Packing a rows file with the images it names."""

import json
import tarfile
from pathlib import Path

import pytest

from cgm_ml.datasets.pack_rows import main


def test_pack_rows_with_its_images(tmp_path: Path) -> None:
    (tmp_path / "images/kanto/ab").mkdir(parents=True)
    (tmp_path / "images/ab").mkdir(parents=True)
    (tmp_path / "images/ab/x.jpg").write_bytes(b"x")
    (tmp_path / "images/kanto/ab/y.jpg").write_bytes(b"y")
    rows = [
        {"id": "1", "images": ["images/ab/x.jpg"]},
        {"id": "cur:k", "images": ["images/kanto/ab/y.jpg"]},
    ]
    (tmp_path / "rows_all.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    main(["--rows", str(tmp_path / "rows_all.jsonl"), "--out", str(tmp_path / "shards")])
    names = set()
    for shard in (tmp_path / "shards").glob("images-*.tar"):
        with tarfile.open(shard) as tar:
            names |= set(tar.getnames())
    assert names == {"rows_all.jsonl", "images/ab/x.jpg", "images/kanto/ab/y.jpg"}
    assert (tmp_path / "shards/SHA256SUMS").is_file()
    rows.append({"id": "2", "images": ["images/zz/missing.jpg"]})
    (tmp_path / "rows_all.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(SystemExit):
        main(["--rows", str(tmp_path / "rows_all.jsonl"), "--out", str(tmp_path / "shards2")])
