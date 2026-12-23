"""Paired comparison of two systems on the same items (docs/paper/oes2027_plan.md R-4 (i)).

    python -m cgm_ml.eval.compare --items val/rows.jsonl --a e1/outputs.jsonl --b e6/outputs.jsonl \
        --names E1 E6 --out e6_vs_e1.json [--n-boot 10000]

Both systems are scored with ``cgm_ml.eval.score`` on the same rows. For each metric the
difference B - A gets a percentile interval and a two-sided p-value from a cluster bootstrap that
resamples the same clusters for both systems (``statistics.paired_bootstrap``). Type macro-F1 uses
one label set for both (the types with enough gold support). Each metric also gets the ratio B / A
with its interval and, with ``--ratio-margin``, the one-sided p-value for B / A below the margin
(pre-registration H2: SUR cut by 20% or more is ``--ratio-margin 0.8``). Multiple-comparison
corrections are left to the analysis that chooses the family of tests (pre-registration §5).

``--items-b`` scores B on its own rows: the same photos asked another way, e.g. with the previous
inspection's record (PMR) against PM. A is then restricted to B's ids, so both systems cover the
same photos and clusters.
"""

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from cgm_ml.eval.score import metric_matrices, read_outputs, score_rows
from cgm_ml.eval.statistics import paired_bootstrap


def compare(
    items: Sequence[Mapping[str, Any]],
    outputs_a: Mapping[str, str],
    outputs_b: Mapping[str, str],
    *,
    items_b: Sequence[Mapping[str, Any]] | None = None,
    n_boot: int = 10_000,
    seed: int = 0,
    ratio_margin: float | None = None,
) -> dict[str, Any]:
    """``{metric: {a, b, difference, p_value, ratio, ratio_p_value}}`` for B against A.

    With ``items_b``, B is scored on those rows; they must be the same photos as ``items``.
    """
    rows_a = score_rows([dict(item) for item in items], dict(outputs_a))
    if items_b is not None and [str(i["id"]) for i in items_b] != [str(i["id"]) for i in items]:
        msg = "items_b must hold the same ids as items, in the same order"
        raise ValueError(msg)
    rows_b = score_rows([dict(item) for item in items_b or items], dict(outputs_b))
    matrices_a, labels = metric_matrices(rows_a)
    matrices_b, _ = metric_matrices(rows_b, labels)
    out: dict[str, Any] = {}
    for name, (cm_a, metric) in matrices_a.items():
        cm_b, _ = matrices_b[name]
        result = paired_bootstrap(
            cm_a, cm_b, metric, n_boot=n_boot, seed=seed, ratio_margin=ratio_margin
        )
        out[name] = {
            "a": metric(cm_a.sum(axis=0)),
            "b": metric(cm_b.sum(axis=0)),
            "difference": {
                "estimate": result.difference.estimate,
                "low": result.difference.low,
                "high": result.difference.high,
            },
            "p_value": result.p_value,
            "ratio": {
                "estimate": result.ratio.estimate,
                "low": result.ratio.low,
                "high": result.ratio.high,
            },
        }
        if ratio_margin is not None:
            out[name]["ratio_p_value"] = {"margin": ratio_margin, "p": result.ratio_p_value}
    return out


def _read_rows(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--a", type=Path, required=True, help="outputs.jsonl of the baseline")
    parser.add_argument("--b", type=Path, required=True, help="outputs.jsonl of the system")
    parser.add_argument("--items-b", type=Path, help="B's own rows for the same photos")
    parser.add_argument("--names", nargs=2, default=["A", "B"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ratio-margin", type=float, help="one-sided p for B / A below this")
    args = parser.parse_args(argv)
    items = _read_rows(args.items)
    items_b = _read_rows(args.items_b) if args.items_b else None
    if items_b is not None:
        by_id = {str(item["id"]): item for item in items}
        items = [by_id[str(item["id"])] for item in items_b]
    result = compare(
        items,
        read_outputs(args.a),
        read_outputs(args.b),
        items_b=items_b,
        n_boot=args.n_boot,
        seed=args.seed,
        ratio_margin=args.ratio_margin,
    )
    report = {"a": args.names[0], "b": args.names[1], "n": len(items), "metrics": result}
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, entry in result.items():
        d, r = entry["difference"], entry["ratio"]
        margin = entry.get("ratio_p_value")
        print(
            f"{name:22s} {args.names[0]} {entry['a']:.3f}  {args.names[1]} {entry['b']:.3f}  "
            f"diff {d['estimate']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]  p={entry['p_value']:.4f}"
            f"  ratio {r['estimate']:.3f} [{r['low']:.3f}, {r['high']:.3f}]"
            + (f"  p(<{margin['margin']:g})={margin['p']:.4f}" if margin else "")
        )


if __name__ == "__main__":
    main()
