r"""Nested subsets of the training sites, for how accuracy grows with the records (JSCE paper, A6).

    cd ml && PYTHONPATH=src:../alg uv run --group dev \\
        python -m cgm_ml.datasets.subsets ../data/derived/inspection_vlm/v1/export/train/sft.jsonl \\
        --fractions 0.05 0.1 0.25 0.5 --seed jsce-a6-v1

A road administrator adds records site by site, and photographs of one site are alike, so the
subsets take whole sites (``meta.cluster``, the unit of the splits), not rows. The sites are put in
one seeded order that spreads every office evenly along it: within an office the sites are
shuffled, and the i-th of an office's n sites gets the position (i + u) / n, with u a seeded offset
per office. Sorting all sites by position, any first m sites come from the offices in proportion to
their sizes, and the subset for a fraction f is the first round(f x sites) of the order. So the
subsets are nested (each holds the smaller ones), and they stay the same for the same seed and
rows. Sites differ in size (93 rows at the median, 2,979 at most), so the rows do not follow f
exactly: the manifest gives each subset's rows, sites and bridges, and the learning curve is drawn
against the rows.

Writes ``<stem>_sitesNN.jsonl`` next to the input (NN = the fraction in percent; the rows in the
input's order) and ``<stem>_sites.json``, the manifest with the counts and sha256 of every file.
"""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def site_offices(rows: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """Each site's office (the office of most of its rows; ties go to the smaller code)."""
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        counts[row["meta"]["cluster"]][row["meta"]["office"]] += 1
    return {
        site: min(c.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        for site, c in sorted(counts.items())
    }


def site_order(offices: Mapping[str, str], seed: str) -> list[str]:
    """All sites in one order that spreads every office evenly along it (see the module doc)."""
    by_office: dict[str, list[str]] = defaultdict(list)
    for site, office in sorted(offices.items()):
        by_office[office].append(site)
    rng = random.Random(seed)  # noqa: S311 - sampling, not security
    keyed: list[tuple[float, str, str]] = []
    for office in sorted(by_office):
        sites = by_office[office]
        rng.shuffle(sites)
        offset = rng.random()
        keyed += [((i + offset) / len(sites), office, site) for i, site in enumerate(sites)]
    return [site for _, _, site in sorted(keyed)]


def nested_subsets(order: Sequence[str], fractions: Sequence[float]) -> dict[float, set[str]]:
    """The first round(f x sites) sites of ``order`` for each fraction f (at least one site)."""
    if any(not 0 < f <= 1 for f in fractions):
        msg = f"fractions must lie in (0, 1]: {list(fractions)}"
        raise ValueError(msg)
    return {f: set(order[: max(1, round(f * len(order)))]) for f in fractions}


def describe(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Rows, sites, bridges and offices of a set of rows, and its rows per setting."""
    return {
        "rows": len(rows),
        "sites": len({r["meta"]["cluster"] for r in rows}),
        "bridges": len({r["meta"]["bridge"] for r in rows}),
        "offices": sorted({r["meta"]["office"] for r in rows}),
        "settings": dict(sorted(Counter(r["setting"] for r in rows).items())),
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_subsets(path: Path, fractions: Sequence[float], seed: str) -> dict[str, Any]:
    """Write the subsets of ``path`` and their manifest; returns the manifest."""
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    order = site_order(site_offices(rows), seed)
    manifest: dict[str, Any] = {
        "source": {"file": path.name, "sha256": _sha256(path), **describe(rows)},
        "seed": seed,
        "unit": "meta.cluster (site)",
        "subsets": [],
    }
    for fraction, sites in sorted(nested_subsets(order, fractions).items()):
        keep = [i for i, r in enumerate(rows) if r["meta"]["cluster"] in sites]
        out = path.with_name(f"{path.stem}_sites{round(100 * fraction):02d}.jsonl")
        out.write_text("".join(lines[i] + "\n" for i in keep), encoding="utf-8")
        entry = {"fraction": fraction, "file": out.name, "sha256": _sha256(out)}
        manifest["subsets"].append(entry | describe([rows[i] for i in keep]))
    (path.with_name(f"{path.stem}_sites.json")).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    return manifest


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("rows", type=Path, help="the SFT rows (sft.jsonl)")
    parser.add_argument("--fractions", type=float, nargs="+", required=True)
    parser.add_argument("--seed", required=True)
    args = parser.parse_args(argv)
    manifest = write_subsets(args.rows, args.fractions, args.seed)
    for s in manifest["subsets"]:
        print(f"{s['file']}: {s['rows']} rows, {s['sites']} sites, {s['bridges']} bridges, "
              f"{len(s['offices'])} offices")  # fmt: skip


if __name__ == "__main__":
    main()
