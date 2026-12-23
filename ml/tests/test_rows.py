"""Row helpers: relative image paths and the stable seeded subset."""

import json
from pathlib import Path

import pytest

from cgm_ml.datasets.rows import keep_fraction, main, resolve_row_images, write_resolved_rows


def write_rows(path: Path, n: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"id": f"r{i}", "images": [f"images/{i}.jpg"]} for i in range(n)]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + "\n", encoding="utf-8")
    return path


def test_keep_fraction_is_stable_and_close_to_the_fraction() -> None:
    kept = [keep_fraction(f"r{i}", 0.2) for i in range(5000)]
    assert 0.18 < sum(kept) / len(kept) < 0.22
    assert kept == [keep_fraction(f"r{i}", 0.2) for i in range(5000)]
    assert kept != [keep_fraction(f"r{i}", 0.2, seed=1) for i in range(5000)]
    assert all(keep_fraction(f"r{i}", 1.0) for i in range(10))
    assert not any(keep_fraction(f"r{i}", 0.0) for i in range(10))


def test_write_resolved_rows_keeps_the_subset_with_absolute_images(tmp_path: Path) -> None:
    src = write_rows(tmp_path / "export" / "train" / "sft.jsonl", 200)
    out = write_resolved_rows(src, tmp_path / "out" / "resolved.jsonl", fraction=0.25, seed=3)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert rows == [
        {**r, "images": [str((src.parent / r["images"][0]).resolve())]}
        for r in (json.loads(line) for line in src.read_text().splitlines() if line)
        if keep_fraction(r["id"], 0.25, 3)
    ]
    assert 30 < len(rows) < 70


def test_count_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = write_rows(tmp_path / "rows.jsonl", 100)
    main(["count", str(src)])
    main(["count", str(src), "--fraction", "0.5", "--seed", "2"])
    whole, half = (int(x) for x in capsys.readouterr().out.split())
    assert whole == 100 and half == sum(keep_fraction(f"r{i}", 0.5, 2) for i in range(100))


def test_rows_without_images_are_left_alone() -> None:
    row = {"id": "x", "messages": []}
    assert resolve_row_images(row, Path("/data")) is row


def test_resolve_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = write_rows(tmp_path / "export" / "rows.jsonl", 10)
    out = tmp_path / "run" / "rows.resolved.jsonl"
    main(["resolve", str(src), str(out), "--fraction", "1.0"])
    assert capsys.readouterr().out.strip() == str(out)
    first = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    assert Path(first["images"][0]).is_absolute()
    assert first["images"][0] == str((src.parent / "images" / "0.jpg").resolve())
