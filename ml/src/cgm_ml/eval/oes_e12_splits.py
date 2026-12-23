r"""E12 (SFT+RFT), the deployed system by section 8 item 1, on the temporal and out-of-office sets.

    render_jobs.py script --project ml --node cpu-node --root national/repo --no-secret \
        -- -m cgm_ml.eval.oes_e12_splits --config configs/oes_e12_splits.yaml \
           --out ../docs/research/measurements/oes2027_review/e12_splits.json

The OES pre-registration's change log of 2026-12-02 fixed this before the inference ran: E12's
greedy answers and eight samples on test-tmp and test-ood, k from calib (section 4.1), described
without a test. For each split (temporal: its 2025 inspections, as H6; out-of-office):

- absolute metrics (type accuracy, macro-F1, QWK, severe under-call rate, false alarms) of E12
  greedy and with the selection, with cluster-bootstrap intervals (``score.aggregate``), and
  whether the selection's under-call rate stayed within the target;
- H6's statistic for E12 with the selection: the QWK and macro-F1 gains over E1 and the cut in
  severe under-calls against E7's greedy answers, each against half the in-distribution gain
  (``gain - KEEP * gain_id``, independent bootstraps of the two splits, one-sided share of
  replicates at or below 0), as ``hypotheses.h6`` computes it for E7 and E14.

H6's decision (E14, registered) is not changed.
"""

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from cgm_ml.eval.hypotheses import KEEP, Data, load_config, temporal_main
from cgm_ml.eval.score import aggregate, metric_matrices, score_rows
from cgm_ml.eval.statistics import paired_replicates

SYSTEM = "E12"
METRICS = ("type_accuracy", "type_macro_f1", "degree_qwk", "severe_undercall_rate",
           "false_alarm_rate")  # fmt: skip
GAINS = {  # name: (system A, system B, metric, sign); the gain is sign * (B - A)
    "qwk": ("E1", "E12+selection", "degree_qwk", 1.0),
    "macro_f1": ("E1", "E12+selection", "type_macro_f1", 1.0),
    "sur_cut": ("E7", "E12+selection", "severe_undercall_rate", -1.0),
}


def answers(data: Data, system: str, split: str) -> dict[str, str]:
    if system.endswith("+selection"):
        return data.selected(system.removesuffix("+selection"), split)
    return data.greedy(system, split)


def gain(
    data: Data, items: Sequence[Mapping[str, Any]], split: str, name: str, seed: int
) -> tuple[float, np.ndarray]:
    a, b, metric, sign = GAINS[name]
    rows_a = score_rows([dict(i) for i in items], answers(data, a, split))
    rows_b = score_rows([dict(i) for i in items], answers(data, b, split))
    matrices_a, labels = metric_matrices(rows_a)
    matrices_b, _ = metric_matrices(rows_b, labels)
    (cm_a, fn), (cm_b, _) = matrices_a[metric], matrices_b[metric]
    point, reps = paired_replicates(cm_a, cm_b, fn, n_boot=data.n_boot, seed=seed)
    return sign * point, sign * reps


def splits(data: Data) -> dict[str, Any]:
    base = {name: gain(data, data.rows["id"], "id", name, seed=0) for name in GAINS}
    out: dict[str, Any] = {"k": data.k[SYSTEM]["id"], "target_sur": data.target_sur}
    for split in ("temporal", "ood"):
        items = (temporal_main(data.rows[split], data.temporal_year) if split == "temporal"
                 else data.rows[split])  # fmt: skip
        entry: dict[str, Any] = {"photos": len(items)}
        for mode in ("greedy", "selection"):
            system = SYSTEM if mode == "greedy" else f"{SYSTEM}+selection"
            agg = aggregate(score_rows([dict(i) for i in items], answers(data, system, split)),
                            n_boot=data.n_boot)  # fmt: skip
            entry[mode] = {m: agg[m] for m in METRICS}
            entry[mode]["clusters"] = agg["n_clusters"]
        entry["selection"]["sur_within_target"] = (
            entry["selection"]["severe_undercall_rate"]["estimate"] <= data.target_sur
        )
        for name in GAINS:
            g, reps = gain(data, items, split, name, seed=1)
            g_id, reps_id = base[name]
            stat = reps - KEEP * reps_id
            finite = stat[np.isfinite(stat)]
            entry[f"kept:{name}"] = {
                "gain_id": g_id,
                "gain": g,
                "kept": g / g_id if g_id else float("nan"),
                "statistic": g - KEEP * g_id,
                "p": float((finite <= 0).mean()) if finite.size else float("nan"),
            }
        out[split] = entry
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        msg = f"refused: {args.out} exists; this runs once"
        raise SystemExit(msg)
    report = splits(Data.from_config(load_config(args.config)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for split in ("temporal", "ood"):
        s = report[split]["selection"]
        print(split, "E12+selection SUR", round(s["severe_undercall_rate"]["estimate"], 3),
              "FA", round(s["false_alarm_rate"]["estimate"], 3),
              {k: round(v["kept"], 2) for k, v in report[split].items() if k.startswith("kept:")})  # fmt: skip
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
