"""Calibration and the reach of automation from the 8 samples (plan R-4 (h); added after gate G4,
pre-registration change log 2026-10-22). Described, not tested; no new inference.

    cd ml && PYTHONPATH=src:../alg uv run python -m cgm_ml.eval.calibration \\
        --config configs/calibration_test.yaml --out ../docs/research/measurements/oes2027_calibration/test

Per photograph, from a system's greedy answer and its 8 samples at temperature 1:

- confidence in the type: the share of the samples that give the greedy answer's damage type; in the
  record: the share that give its (damage type, grade). An unreadable greedy answer has confidence 0
  and is wrong.
- the greedy answer is right in type when its type is the recorded one (no damage included), right in
  the record when both type and grade are; it is a severe miss as SUR counts it.

Measures, each with a site-clustered bootstrap interval and, for E14 - E7, a paired one:

- ECE over 10 equal-width bins of the confidence against being right, and the Brier score (type, and
  type with grade);
- risk-coverage: accepting the photographs whose type confidence is at least t, for t = 1, 7/8, ...,
  0, the coverage (share accepted) and two risks among the accepted, the type error rate and the share
  that are severe misses; AURC = sum over the 9 steps of risk x coverage gained (ties accepted
  together), for both risks.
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
from cgm_ml.eval.sample_select import read_samples
from cgm_ml.eval.score import read_outputs, score_rows
from cgm_ml.eval.statistics import cluster_weights

GRID = tuple(i / 8 for i in range(8, -1, -1))  # 1, 7/8, ..., 0: thresholds in accepting order
BINS = 10


def _parsed(text: str, setting: Setting) -> tuple[str, str] | None:
    out = parse_completion(text, setting, strict=False).output
    return None if out is None else (out.damage_type, out.degree)


def photo_table(items: Sequence[Mapping[str, Any]], greedy: Mapping[str, str],
                samples: Mapping[str, Sequence[str]]) -> dict[str, np.ndarray]:  # fmt: skip
    """Per photograph: confidences, rightness, severe miss and cluster."""
    rows = score_rows([dict(i) for i in items], dict(greedy))
    conf_type, conf_rec = [], []
    for item in items:
        setting = Setting(item["setting"])
        own = _parsed(greedy.get(str(item["id"]), ""), setting)
        calls = [_parsed(s, setting) for s in samples.get(str(item["id"]), [])]
        if own is None or not calls:
            conf_type.append(0.0)
            conf_rec.append(0.0)
            continue
        conf_type.append(sum(c is not None and c[0] == own[0] for c in calls) / len(calls))
        conf_rec.append(sum(c == own for c in calls) / len(calls))
    right_type = np.array([r.score.format_ok and r.score.type_exact for r in rows], dtype=float)
    right_rec = np.array(
        [r.score.format_ok and r.score.type_exact and r.score.degree_exact for r in rows],
        dtype=float,
    )
    miss = np.array(
        [r.score.severe_gold and (r.score.undercall or not r.score.format_ok) for r in rows],
        dtype=float,
    )
    return {
        "conf_type": np.array(conf_type),
        "conf_record": np.array(conf_rec),
        "right_type": right_type,
        "right_record": right_rec,
        "severe_miss": miss,
        "cluster": np.array([str(i["meta"]["cluster"]) for i in items]),
    }


def _sums(t: Mapping[str, np.ndarray], names: Sequence[str]) -> dict[str, np.ndarray]:
    """Per-cluster sums of every quantity the measures are ratios of (clusters x columns)."""
    index = {c: j for j, c in enumerate(names)}
    rows = np.array([index[c] for c in t["cluster"]])
    cols: dict[str, np.ndarray] = {"n": np.ones(len(rows))}
    for key, conf, right in (("type", t["conf_type"], t["right_type"]),
                             ("record", t["conf_record"], t["right_record"])):  # fmt: skip
        cols[f"brier_{key}"] = (conf - right) ** 2
        b = np.minimum((conf * BINS).astype(int), BINS - 1)
        for k in range(BINS):
            inside = (b == k).astype(float)
            cols[f"{key}_bin{k}_n"] = inside
            cols[f"{key}_bin{k}_conf"] = inside * conf
            cols[f"{key}_bin{k}_right"] = inside * right
    for j, lam in enumerate(GRID):
        acc = (t["conf_type"] >= lam - 1e-9).astype(float)
        cols[f"acc{j}"] = acc
        cols[f"acc{j}_err"] = acc * (1 - t["right_type"])
        cols[f"acc{j}_miss"] = acc * t["severe_miss"]
    out = {}
    for key, values in cols.items():
        s = np.zeros(len(names))
        np.add.at(s, rows, values)
        out[key] = s
    return out


def measures(sums: Mapping[str, np.ndarray]) -> dict[str, float]:
    """The measures from (possibly bootstrap-weighted) totals: a dict of floats."""
    n = sums["n"]
    out: dict[str, float] = {}
    for key in ("type", "record"):
        out[f"brier_{key}"] = sums[f"brier_{key}"] / n
        ece = 0.0
        for k in range(BINS):
            m = sums[f"{key}_bin{k}_n"]
            if m > 0:
                ece += (
                    m / n * abs(sums[f"{key}_bin{k}_conf"] / m - sums[f"{key}_bin{k}_right"] / m)
                )
        out[f"ece_{key}"] = ece
    aurc_err = aurc_miss = 0.0
    prev = 0.0
    for j in range(len(GRID)):
        cov = sums[f"acc{j}"] / n
        acc = sums[f"acc{j}"]
        risk_err = sums[f"acc{j}_err"] / acc if acc > 0 else 0.0
        risk_miss = sums[f"acc{j}_miss"] / acc if acc > 0 else 0.0
        out[f"coverage@{j}"], out[f"risk_type@{j}"], out[f"risk_miss@{j}"] = (
            cov,
            risk_err,
            risk_miss,
        )
        aurc_err += risk_err * (cov - prev)
        aurc_miss += risk_miss * (cov - prev)
        prev = cov
    out["aurc_type"], out["aurc_miss"] = aurc_err, aurc_miss
    return out


def _interval(point: float, reps: np.ndarray) -> dict[str, float]:
    low, high = np.quantile(reps[np.isfinite(reps)], [0.025, 0.975])
    return {"estimate": float(point), "low": float(low), "high": float(high)}


def evaluate(tables: Mapping[str, Mapping[str, np.ndarray]], n_boot: int,
             seed: int = 0) -> dict[str, Any]:  # fmt: skip
    """Every system's measures with intervals, and E14 - E7 paired on the same sites."""
    first = next(iter(tables.values()))
    names = sorted(set(first["cluster"]))
    weights = cluster_weights(len(names), n_boot, seed)
    points, reps = {}, {}
    for system, t in tables.items():
        sums = _sums(t, names)
        points[system] = measures({k: float(v.sum()) for k, v in sums.items()})
        boot = {k: weights @ v for k, v in sums.items()}
        replicates = [measures({k: float(boot[k][b]) for k in boot}) for b in range(n_boot)]
        reps[system] = {m: np.array([r[m] for r in replicates]) for m in points[system]}
    out: dict[str, Any] = {
        s: {m: _interval(points[s][m], reps[s][m]) for m in points[s]} for s in tables
    }
    if {"E7", "E14"} <= set(tables):
        out["E14_minus_E7"] = {
            m: _interval(points["E14"][m] - points["E7"][m], reps["E14"][m] - reps["E7"][m])
            for m in points["E7"]
        }
    out["grid"] = list(GRID)
    out["photos"] = len(first["cluster"])
    return out


def _rows(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def run(config: Mapping[str, Any], root: Path) -> dict[str, Any]:
    n_boot = int(config.get("n_boot", 2000))
    result: dict[str, Any] = {"n_boot": n_boot}
    for split, spec in config["splits"].items():
        items = _rows(root / spec["items"])
        tables = {
            system: photo_table(
                items, read_outputs(root / paths["greedy"]), read_samples(root / paths["samples"])
            )  # fmt: skip
            for system, paths in spec["systems"].items()
        }
        result[split] = evaluate(tables, n_boot)
    return result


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
        f"{when} に `python -m cgm_ml.eval.calibration`（設定 `{args.config.name}`）で作成。"
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "calibration.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(
        json.dumps({k: v for k, v in result.items() if k != "provenance"}, ensure_ascii=False)[
            :2000
        ]
    )


if __name__ == "__main__":
    main()
