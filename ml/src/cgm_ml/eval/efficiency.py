"""Compute and energy of training and inference from the jobs' own records (plan R-4 (j) and the
deployment section; added after gate G4, pre-registration change log 2026-10-22). Described only.

    cd ml && PYTHONPATH=src:../alg uv run python -m cgm_ml.eval.efficiency \\
        --config configs/efficiency.yaml --out ../docs/research/measurements/oes2027_efficiency

Every GPU job writes ``gpu_1hz.csv`` (nvidia-smi once a second: timestamp, power in W, memory in
MiB): Miyabi's batch jobs and, since 2026-10-22, onprem-k8s's. A job's hours run from its first sample to
its last and each sample's power counts for one second, as the Miyabi runs index counts it
(``infra/miyabi/collect_runs.py`` ``gpu_record``). A row of the config names either Miyabi jobs (summarised in the runs index,
``infra/miyabi/collect_runs.py``) or local ``gpu_1hz.csv`` files, and the photographs or steps
they processed; the report gives GPU hours, kWh, and per 1,000 photographs (inference) or per run
(training) — model loading included, as a deployment would pay it.
"""

import argparse
import csv
import datetime
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

SMI_TIME = "%Y/%m/%d %H:%M:%S.%f"  # nvidia-smi's timestamp, as in collect_runs.py


def gpu_log(path: Path) -> dict[str, float]:
    """Hours, energy (Wh) and peak memory (MiB) of one ``gpu_1hz.csv`` (each sample = 1 s)."""
    stamps, joules, peak = [], 0.0, 0.0
    with path.open(encoding="utf-8", errors="replace") as f:
        for row in csv.reader(f):
            if len(row) < 3:  # noqa: PLR2004 - timestamp, power, memory
                continue
            try:
                stamp = datetime.datetime.strptime(row[0].strip(), SMI_TIME)
                power = float(row[1].strip().split()[0])
                memory = float(row[2].strip().split()[0])
            except (ValueError, IndexError):
                continue
            stamps.append(stamp.timestamp())
            joules += power
            peak = max(peak, memory)
    hours = (stamps[-1] - stamps[0]) / 3600 if len(stamps) > 1 else 0.0
    return {"hours": hours, "energy_wh": joules / 3600, "max_memory_mib": peak}


def _from_index(index: Mapping[str, Any], jobs: Sequence[str | int]) -> list[dict[str, float]]:
    by_job = {str(j["job"]): j for j in index["jobs"]}
    out = []
    for job in jobs:
        record = by_job.get(str(job))
        if record is None or not record.get("gpu"):
            raise ValueError(f"job {job}: not in the runs index or without a GPU record")
        g = record["gpu"]
        out.append({"hours": g["hours"], "energy_wh": g["energy_wh"],
                    "max_memory_mib": g["max_memory_mib"]})  # fmt: skip
    return out


def row_totals(
    row: Mapping[str, Any], index: Mapping[str, Any] | None, root: Path
) -> dict[str, Any]:
    parts = _from_index(index or {"jobs": []}, row.get("jobs", []))
    parts += [gpu_log(root / p) for p in row.get("logs", [])]
    if not parts:
        raise ValueError(f"{row.get('label')}: no jobs and no logs")
    hours = sum(p["hours"] for p in parts)
    kwh = sum(p["energy_wh"] for p in parts) / 1000
    out: dict[str, Any] = {
        "id": row.get("id", ""),
        "label": row["label"],
        "gpu": row.get("gpu", ""),
        "jobs": len(parts),
        "gpu_hours": round(hours, 2),
        "kwh": round(kwh, 2),
        "max_memory_gib": round(max(p["max_memory_mib"] for p in parts) / 1024, 1),
    }
    if row.get("photos"):
        photos = int(row["photos"])
        out["photos"] = photos
        out["photos_per_s"] = round(photos / (hours * 3600), 2) if hours else None
        out["wh_per_1000_photos"] = round(kwh * 1e6 / photos, 1)
    if row.get("steps"):
        out["steps"] = int(row["steps"])
    return out


def run(config: Mapping[str, Any], root: Path) -> dict[str, Any]:
    index = None
    if config.get("index"):
        index = json.loads((root / config["index"]).read_text(encoding="utf-8"))
    return {
        part: [row_totals(row, index, root) for row in config.get(part, [])]
        for part in ("inference", "training")
    }


def render(result: Mapping[str, Any]) -> str:
    lines = ["# 計算と電力量（ジョブの gpu_1hz.csv から）", ""]
    lines += ["## 推論", "", "| 系 | GPU | 写真 | GPU 時間 | kWh | 1,000 枚あたり Wh | 枚/秒 |",
              "|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in result["inference"]:
        lines.append(
            f"| {r['label']} | {r['gpu']} | {r.get('photos', '')} | {r['gpu_hours']} | {r['kwh']} | "
            f"{r.get('wh_per_1000_photos', '')} | {r.get('photos_per_s', '')} |"
        )
    lines += ["", "## 学習", "", "| 系 | GPU | step | GPU 時間 | kWh | 最大メモリ（GiB） |",
              "|---|---|---|---|---|---|"]  # fmt: skip
    for r in result["training"]:
        lines.append(
            f"| {r['label']} | {r['gpu']} | {r.get('steps', '')} | {r['gpu_hours']} | {r['kwh']} | "
            f"{r['max_memory_gib']} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = (args.config.parent / config.get("root", ".")).resolve()
    result = run(config, root)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "efficiency.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    (args.out / "efficiency.md").write_text(render(result), encoding="utf-8")
    print(render(result))


if __name__ == "__main__":
    main()
