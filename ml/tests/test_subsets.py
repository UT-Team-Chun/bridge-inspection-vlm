"""Tests for the nested site subsets of the training rows (cgm_ml.datasets.subsets)."""

import json
from collections import Counter
from pathlib import Path

import pytest

from cgm_ml.datasets.subsets import nested_subsets, site_offices, site_order, write_subsets


def _rows() -> list[dict]:
    """Two offices: A with 8 sites, B with 4; site sizes 1 to 3 rows."""
    rows = []
    for office, n_sites in (("A", 8), ("B", 4)):
        for s in range(n_sites):
            for j in range(1 + s % 3):
                meta = {"cluster": f"{office}{s}", "office": office, "bridge": f"{office}{s // 2}"}
                rows.append({"id": f"{office}{s}-{j}", "setting": "PM", "meta": meta})
    return rows


def test_every_office_is_spread_evenly_along_the_order() -> None:
    order = site_order(site_offices(_rows()), "seed")
    assert sorted(order) == sorted({r["meta"]["cluster"] for r in _rows()})
    for m in (3, 6, 9, 12):  # any prefix takes A and B in proportion (8 : 4), give or take one
        counts = Counter(site[0] for site in order[:m])
        assert abs(counts["A"] - 2 * m / 3) <= 1 and abs(counts["B"] - m / 3) <= 1
    assert order == site_order(site_offices(_rows()), "seed")  # the same seed, the same order
    assert order != site_order(site_offices(_rows()), "other seed")


def test_subsets_are_nested_and_count_sites() -> None:
    order = site_order(site_offices(_rows()), "seed")
    subsets = nested_subsets(order, [0.25, 0.5, 1.0])
    assert [len(subsets[f]) for f in (0.25, 0.5, 1.0)] == [3, 6, 12]
    assert subsets[0.25] < subsets[0.5] < subsets[1.0]
    assert len(nested_subsets(order, [0.01])[0.01]) == 1  # never empty
    with pytest.raises(ValueError, match="fractions"):
        nested_subsets(order, [0.0])


def test_a_site_belongs_to_the_office_of_most_of_its_rows() -> None:
    rows = [{"meta": {"cluster": "s", "office": o}} for o in ("02", "01", "02")]
    assert site_offices(rows) == {"s": "02"}


def test_write_subsets_keeps_whole_sites_and_the_row_order(tmp_path: Path) -> None:
    path = tmp_path / "sft.jsonl"
    rows = _rows()
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    manifest = write_subsets(path, [0.5, 0.25], "seed")
    assert [s["fraction"] for s in manifest["subsets"]] == [0.25, 0.5]
    assert manifest["source"]["rows"] == len(rows) and manifest["source"]["sites"] == 12
    half = [json.loads(line) for line in (tmp_path / "sft_sites50.jsonl").read_text().splitlines()]
    sites = {r["meta"]["cluster"] for r in half}
    assert len(sites) == 6 and manifest["subsets"][1]["rows"] == len(half)
    assert half == [r for r in rows if r["meta"]["cluster"] in sites]  # whole sites, in order
    saved = json.loads((tmp_path / "sft_sites.json").read_text(encoding="utf-8"))
    assert saved == manifest and saved["subsets"][0]["file"] == "sft_sites25.jsonl"
