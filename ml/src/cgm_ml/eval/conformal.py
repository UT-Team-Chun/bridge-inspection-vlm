"""Conformal risk control of the records accepted without review (pre-registration H7, exploratory).

    cd ml && PYTHONPATH=src:../alg uv run python -m cgm_ml.eval.conformal \\
        --config configs/conformal_val.yaml --out ../docs/research/measurements/oes2027_conformal/val

The procedure, fixed before the test split is seen (pre-registration §7, G4 condition 5):

- The record a system writes is its deployed answer: the 8-sample selection at calib's k (§4.1).
- Its confidence is the share of its 8 samples that give the record's own (damage type, grade); an
  unreadable record has confidence 0. A record whose confidence is at least ``lam`` is accepted as
  written; the others go to an inspector.
- The loss of a photograph is 1 when its record is accepted and is a severe miss (the gold damage is
  severe and the record misses it or cannot be read, as SUR counts it), else 0. It does not grow as
  ``lam`` rises, and it is bounded by 1.
- Conformal risk control (Angelopoulos et al., ICLR 2024) picks on calib the lowest ``lam`` on the grid
  0, 1/8, ..., 1 whose bound ``(n / (n + 1)) R_calib(lam) + 1 / (n + 1)`` is at most ``alpha``; with
  none, nothing is accepted. Then the expected loss on exchangeable photographs is at most alpha.
- ``alpha = 0.005``: at most 0.5% of the photographs are severe damage accepted unreviewed.
- On the evaluation set: each system's accepted share and realized risk with cluster-bootstrap
  intervals, and E14's accepted share minus E7's, paired on the same photographs (described, no test).
- Beside the main alpha, the same at alpha 0.25%, 1% and 2% (described): on val the comparison turns
  with alpha (E14's confident misses), so the curve is shown, fixed before the test split is seen.
"""

import argparse
import datetime
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from alg.core.inspection_record.schema import Setting, parse_completion
from cgm_ml.eval.sample_select import read_samples, selections
from cgm_ml.eval.score import read_outputs, score_rows
from cgm_ml.eval.statistics import cluster_weights

ALPHA = 0.005
ALPHAS = (0.0025, 0.005, 0.01, 0.02)  # the main alpha and, described beside it, the curve
GRID = tuple(i / 8 for i in range(9))
NONE_ACCEPTED = 2.0  # a threshold no confidence reaches


def _call(text: str, setting: Setting) -> tuple[str, str] | None:
    out = parse_completion(text, setting, strict=False).output
    return None if out is None else (out.damage_type, out.degree)


def confidence(record: str, samples: Sequence[str], setting: Setting) -> float:
    """The share of the samples that give the record's own (damage type, grade)."""
    own = _call(record, setting)
    if own is None or not samples:
        return 0.0
    return sum(_call(s, setting) == own for s in samples) / len(samples)


def photo_table(items: Sequence[Mapping[str, Any]], greedy: Mapping[str, str],
                samples: Mapping[str, Sequence[str]], k: int) -> dict[str, np.ndarray]:  # fmt: skip
    """Per photograph: the record's confidence, whether it is a severe miss, and its cluster."""
    records = selections(items, greedy, samples, k)
    rows = score_rows([dict(i) for i in items], records)
    conf = np.array([
        confidence(records[str(i["id"])], samples.get(str(i["id"]), []), Setting(i["setting"]))
        for i in items
    ])  # fmt: skip
    miss = np.array([r.score.severe_gold and (r.score.undercall or not r.score.format_ok)
                     for r in rows], dtype=float)  # fmt: skip
    return {"confidence": conf, "severe_miss": miss,
            "cluster": np.array([str(i["meta"]["cluster"]) for i in items])}  # fmt: skip


def crc_threshold(conf: np.ndarray, miss: np.ndarray, alpha: float = ALPHA) -> float:
    """The lowest grid threshold whose conformal bound on the accepted-miss risk is at most alpha."""
    n = len(conf)
    for lam in GRID:
        risk = float(np.mean((conf >= lam) * miss)) if n else 1.0
        if n / (n + 1) * risk + 1 / (n + 1) <= alpha:
            return lam
    return NONE_ACCEPTED


def _by_cluster(values: np.ndarray, clusters: np.ndarray, names: Sequence[str]) -> np.ndarray:
    index = {c: j for j, c in enumerate(names)}
    out = np.zeros(len(names))
    np.add.at(out, [index[c] for c in clusters], values)
    return out


def evaluate(tables: Mapping[str, dict[str, np.ndarray]], lams: Mapping[str, float],
             n_boot: int, seed: int = 0) -> dict[str, Any]:  # fmt: skip
    """Accepted share and realized risk per system, and E14 - E7 in accepted share (paired)."""
    first = next(iter(tables.values()))
    names = sorted(set(first["cluster"]))
    photos = _by_cluster(np.ones(len(first["cluster"])), first["cluster"], names)
    weights = cluster_weights(len(names), n_boot, seed)
    out: dict[str, Any] = {}
    shares = {}
    for system, t in tables.items():
        accepted = (t["confidence"] >= lams[system]).astype(float)
        acc_c = _by_cluster(accepted, t["cluster"], names)
        risk_c = _by_cluster(accepted * t["severe_miss"], t["cluster"], names)
        boot_n = weights @ photos
        share_reps, risk_reps = weights @ acc_c / boot_n, weights @ risk_c / boot_n
        shares[system] = share_reps
        out[system] = {
            "threshold": lams[system],
            "accepted_share": _est(acc_c.sum() / photos.sum(), share_reps),
            "accepted_severe_miss_risk": _est(risk_c.sum() / photos.sum(), risk_reps),
        }
    if {"E7", "E14"} <= set(tables):
        diff = shares["E14"] - shares["E7"]
        point = out["E14"]["accepted_share"]["estimate"] - out["E7"]["accepted_share"]["estimate"]
        out["E14_minus_E7_accepted_share"] = _est(point, diff)
    return out


def _est(point: float, reps: np.ndarray) -> dict[str, float]:
    low, high = np.quantile(reps[np.isfinite(reps)], [0.025, 0.975])
    return {"estimate": float(point), "low": float(low), "high": float(high)}


def run(config: Mapping[str, Any], root: Path) -> dict[str, Any]:
    calib_items = _rows(root / config["items"]["calib"])
    eval_items = _rows(root / config["items"]["eval"])
    alpha = float(config.get("alpha", ALPHA))
    n_boot = int(config.get("n_boot", 10_000))
    calib_tables, tables, ks = {}, {}, {}
    for system, spec in config["systems"].items():
        k = spec["k"] if isinstance(spec["k"], int) else int(
            json.loads((root / spec["k"]).read_text(encoding="utf-8"))["k"])  # fmt: skip
        ks[system] = k
        calib_tables[system] = photo_table(calib_items, read_outputs(root / spec["calib"]["greedy"]),
                                           read_samples(root / spec["calib"]["samples"]), k)  # fmt: skip
        tables[system] = photo_table(eval_items, read_outputs(root / spec["eval"]["greedy"]),
                                     read_samples(root / spec["eval"]["samples"]), k)  # fmt: skip
    by_alpha = {}
    for a in sorted({alpha, *ALPHAS}):
        lams = {
            s: crc_threshold(t["confidence"], t["severe_miss"], a) for s, t in calib_tables.items()
        }
        by_alpha[f"{a:g}"] = {
            "calib": {s: {"k": ks[s], "threshold": lams[s],
                          "calib_accepted_share": float(np.mean(calib_tables[s]["confidence"] >= lams[s]))}
                      for s in calib_tables},
            "evaluation": evaluate(tables, lams, n_boot),
        }  # fmt: skip
    return {"alpha": alpha, "main": by_alpha[f"{alpha:g}"], "by_alpha": by_alpha}


def _rows(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = (args.config.parent / config.get("root", ".")).resolve()
    result = run(config, root)
    when = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M")
    result["provenance"] = (
        f"{when} に `python -m cgm_ml.eval.conformal`（設定 `{args.config.name}`）で作成。"
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "conformal.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n",
                                             encoding="utf-8")  # fmt: skip
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
