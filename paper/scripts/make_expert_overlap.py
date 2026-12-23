r"""How far the expert study's records also cover RFT with selection (E12), and the study's counts.

    cd ml && PYTHONPATH=src:../alg uv run --offline python \
        ../docs/paper/paper_oes2027/scripts/make_expert_overlap.py

The study (configs/expert_study.yaml, cgm_ml.expert.study) shows E1 and E7 greedy, E14 with
selection and the inspector's record. E12 was not among them, so this script rebuilds the study's
candidate pool and counts how often E12's deployed record (the selection from its eight test-ID
samples at the k fixed on calibration) reads exactly as a record the raters saw.

- ``manifest``: the study's candidate photographs, its rows per kind and how many candidates had
  identical E7--inspector and E7--E14 records (those pairs were never shown), checked against the
  rebuilt pool.
- ``rft_selection``: on the candidates, E12's record identical (as rendered for the raters) to
  E7's, E14's, either, or any of E7, E14 and the inspector's; on eval-core's test-ID rows, E12's
  (type, grade) identical to E7's or E14's; on the 200 main tasks, E12's record identical to one
  of the two records shown.
- ``loso_calibration``: validation, calibration and the in-distribution test share site units, so
  for each test site unit the threshold k is chosen again (``choose_k`` at alpha = 0.15) on
  calibration without that unit's photographs and applied to that unit's test photographs. Per
  system (E7, E12, E14 with selection): on how many units this k equals the reported one, and the
  test SUR, false alarms and type accuracy of the site-disjoint choice against the reported ones
  (percentage points). Also the site units calibration shares with each other split (none with the
  temporal and out-of-office sets, by construction).

Writes docs/research/measurements/oes2027_expert/rft_overlap.json.
"""

import argparse
import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from alg.core.inspection_record.schema import ParsedOutput, Setting, parse_completion
from alg.core.training.enums import Rating
from cgm_ml.eval.sample_select import choose_k, point_metrics, read_samples, selections
from cgm_ml.eval.score import read_outputs, score_rows
from cgm_ml.expert.analysis import COMPARED, rated_rows, read_answers
from cgm_ml.expert.assignment import read_key
from cgm_ml.expert.study import (
    INSPECTOR,
    build_candidates,
    load_config,
    load_items,
    rendered,
    system_outputs,
)

REPO = Path(__file__).resolve().parents[4]
CONFIG = REPO / "ml/configs/expert_study.yaml"
STUDY = REPO / "data/derived/inspection_vlm/v1/expert/study"
OUT = REPO / "docs/research/measurements/oes2027_expert/rft_overlap.json"
E12_GREEDY = "eval/test-e12p2-id/outputs.jsonl"
E12_SAMPLES = "eval/test-e8-e12p2-id-n8/outputs.jsonl"
E12_K = "eval/e8_e12p2sfinal_calib_n8/select_v2/operating_point.json"
# Leave-one-site-out calibration (pre-registration §5's rule, alpha = 0.15): each system's greedy
# answers and eight samples on calibration and on the in-distribution test, and the operating point
# the paper reports (configs/calibration.yaml and configs/conformal_test.yaml use the same files).
ALPHA = 0.15
LOSO_SYSTEMS: dict[str, dict[str, str]] = {
    "E7": {
        "calib_greedy": "eval/e7p2_stepfinal_calib/outputs.jsonl",
        "calib_samples": "eval/e8_e7p2sfinal_calib_n8/outputs.jsonl",
        "test_greedy": "eval/test-e7p2-id/outputs.jsonl",
        "test_samples": "eval/test-e8-e7p2-id-n8/outputs.jsonl",
        "k": "eval/e8_e7p2sfinal_calib_n8/select_v2/operating_point.json",
    },
    "E12": {
        "calib_greedy": "eval/e12p2_stepfinal_calib/outputs.jsonl",
        "calib_samples": "eval/e8_e12p2sfinal_calib_n8/outputs.jsonl",
        "test_greedy": E12_GREEDY,
        "test_samples": E12_SAMPLES,
        "k": E12_K,
    },
    "E14": {
        "calib_greedy": "eval/e14p2_step600_calib/outputs.jsonl",
        "calib_samples": "eval/e8_e14p2s600_calib_n8/outputs.jsonl",
        "test_greedy": "eval/test-e14p2-id/outputs.jsonl",
        "test_samples": "eval/test-e8-e14p2-id-n8/outputs.jsonl",
        "k": "eval/e8_e14p2s600_calib_n8/select_v2/operating_point.json",
    },
}
LOSO_METRICS = ("severe_undercall_rate", "false_alarm_rate", "type_accuracy")
SPLITS_SHARING_UNITS = ("train", "val", "test_id", "test_temporal", "test_ood_office")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def share(count: int, total: int) -> dict[str, Any]:
    return {"count": count, "total": total, "share": round(count / total, 4) if total else None}


def parsed(text: str | None, setting: Setting) -> ParsedOutput | None:
    return parse_completion(text, setting, strict=False).output if text else None


def type_grade(output: ParsedOutput | None) -> tuple[str, str] | None:
    return None if output is None else (output.damage_type, output.degree)


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def site(row: Mapping[str, Any]) -> str:
    return str(row["meta"]["cluster"])


def loso_system(
    root: Path, paths: Mapping[str, str], calib: list[dict[str, Any]], test: list[dict[str, Any]]
) -> dict[str, Any]:
    """One system's leave-one-site-out k per test site unit and the test metrics it gives."""
    reported = json.loads((root / paths["k"]).read_text(encoding="utf-8"))
    reported_k = int(reported["k"])
    greedy, samples = read_outputs(root / paths["calib_greedy"]), read_samples(
        root / paths["calib_samples"]
    )
    n = max(len(v) for v in samples.values())
    # Per k, severe calibration photographs and their misses per site unit: the severe under-call
    # rate of cgm_ml.eval.score (an invalid answer on a severe photograph counts as a miss).
    severe: dict[int, Counter[str]] = {}
    missed: dict[int, Counter[str]] = {}
    for k in range(n + 1, 0, -1):
        scored = score_rows(calib, selections(calib, greedy, samples, k))
        hit = [r for r in scored if r.score.severe_gold]
        severe[k] = Counter(r.cluster for r in hit)
        missed[k] = Counter(r.cluster for r in hit if r.score.undercall or not r.score.format_ok)

    def curve(left_out: str | None) -> list[dict[str, float]]:
        return [
            {
                "k": k,
                "severe_undercall_rate": (missed[k].total() - missed[k][left_out or ""])
                / (severe[k].total() - severe[k][left_out or ""]),
            }
            for k in severe
        ]

    # The full calibration split must give the reported operating point.
    full = next(p for p in curve(None) if p["k"] == reported_k)
    if choose_k(curve(None), ALPHA) != reported_k or not math.isclose(
        full["severe_undercall_rate"], reported["severe_undercall_rate"], abs_tol=1e-12
    ):
        msg = f"calibration does not reproduce the operating point {paths['k']}"
        raise ValueError(msg)

    test_sites = sorted({site(r) for r in test})
    k_by_site = {s: choose_k(curve(s), ALPHA) for s in test_sites}
    test_greedy = read_outputs(root / paths["test_greedy"])
    test_samples = read_samples(root / paths["test_samples"])
    by_k = {
        k: selections(test, test_greedy, test_samples, k)
        for k in {reported_k, *k_by_site.values()}
    }
    loso_outputs = {str(r["id"]): by_k[k_by_site[site(r)]][str(r["id"])] for r in test}
    at_reported = point_metrics(test, by_k[reported_k])
    at_loso = point_metrics(test, loso_outputs)
    diff_pp = {m: 100 * (at_loso[m] - at_reported[m]) for m in LOSO_METRICS}
    return {
        "k": reported_k,
        "same_sites": sum(k == reported_k for k in k_by_site.values()),
        "k_counts": {str(k): c for k, c in sorted(Counter(k_by_site.values()).items())},
        "changed_sites": {s: k for s, k in k_by_site.items() if k != reported_k},
        "test_reported": {m: round(v, 4) for m, v in at_reported.items()},
        "test_loso": {m: round(v, 4) for m, v in at_loso.items()},
        "diff_pp": {m: round(v, 3) for m, v in diff_pp.items()},
        "max_abs_pp": max(abs(v) for v in diff_pp.values()),
    }


def loso_calibration(root: Path) -> dict[str, Any]:
    """Leave-one-site-out threshold choice on calibration, applied to the left-out test site."""
    calib = read_rows(root / "export/calib/rows.jsonl")
    test = read_rows(root / "export/test_id/rows.jsonl")
    calib_sites = {site(r) for r in calib}
    test_sites = {site(r) for r in test}
    shared = {
        split: len(calib_sites & {site(r) for r in read_rows(root / f"export/{split}/rows.jsonl")})
        for split in SPLITS_SHARING_UNITS
    }
    systems = {name: loso_system(root, paths, calib, test) for name, paths in LOSO_SYSTEMS.items()}
    max_pp = max(s["max_abs_pp"] for s in systems.values())
    for s in systems.values():
        s["max_abs_pp"] = round(s["max_abs_pp"], 3)
    return {
        "alpha": ALPHA,
        "calib_sites": len(calib_sites),
        "test_sites": len(test_sites),
        "test_sites_in_calib": len(test_sites & calib_sites),
        "calib_units_shared_with": shared,
        "systems": systems,
        "max_abs_pp_E7_E12_E14": round(max_pp, 3),
        "inputs": {
            name: {key: {"path": p, "sha256": sha256(root / p)} for key, p in paths.items()}
            for name, paths in LOSO_SYSTEMS.items()
        },
    }


def overlap(config_path: Path, study_dir: Path) -> dict[str, Any]:
    config = load_config(config_path)
    root = config.root
    study_manifest = json.loads((study_dir / "manifest.json").read_text(encoding="utf-8"))
    key = [json.loads(line) for line in (study_dir / "key.jsonl").read_text().splitlines() if line]

    rows = load_items(config.study)
    setting = {str(r["id"]): Setting(r["setting"]) for r in rows}
    outputs = system_outputs(config.study, rows)
    pool = build_candidates(rows, outputs)
    by_id = {c.item_id: c for c in pool.candidates}

    # The rebuilt pool must be the one the study was drawn from.
    identical = {
        name: sum(
            c.records[x] == c.records[y]
            for c in pool.candidates
            if x in c.records and y in c.records
        )
        for name, (x, y) in {"E7_inspector": ("E7", INSPECTOR), "E7_E14": ("E7", "E14")}.items()
    }
    population = study_manifest["pair_population"]
    expected = {
        "candidates": study_manifest["items"]["candidates"],
        "E7_inspector": population["E7 vs inspector"]["identical"],
        "E7_E14": population["E7 vs E14"]["identical"],
    }
    found = {"candidates": len(pool.candidates), **identical}
    if found != expected:
        msg = f"the rebuilt pool differs from the study's manifest: {found} != {expected}"
        raise ValueError(msg)

    k = int(json.loads((root / E12_K).read_text(encoding="utf-8"))["k"])
    e12 = selections(rows, read_outputs(root / E12_GREEDY), read_samples(root / E12_SAMPLES), k)

    # Candidates: E12's record as the raters would have read it.
    e12_record: dict[str, str | None] = {}
    for c in pool.candidates:
        output = parsed(e12.get(c.item_id), setting[c.item_id])
        e12_record[c.item_id] = None if output is None else rendered(output)

    def same(c: Any, system: str) -> bool:  # noqa: ANN401 - a Candidate
        record = e12_record[c.item_id]
        return record is not None and c.records.get(system) == record

    n = len(pool.candidates)
    e7 = sum(same(c, "E7") for c in pool.candidates)
    e14 = sum(same(c, "E14") for c in pool.candidates)
    either = sum(same(c, "E7") or same(c, "E14") for c in pool.candidates)
    any_shown = sum(any(same(c, s) for s in ("E7", "E14", INSPECTOR)) for c in pool.candidates)

    # Eval-core rows: E12's (type, grade) against E7's greedy and E14's selected answer.
    tg = 0
    for r in rows:
        item_id = str(r["id"])
        mine = type_grade(parsed(e12.get(item_id), setting[item_id]))
        if mine is None:
            continue
        others = {
            type_grade(parsed(outputs[s].get(item_id), setting[item_id])) for s in ("E7", "E14")
        }
        tg += mine in others

    # Main tasks: E12's record identical to one of the two records the rater saw.
    main = [k_row for k_row in key if k_row["kind"] == "main"]
    shown = sum(
        same(by_id[k_row["item_id"]], k_row["system_a"])
        or same(by_id[k_row["item_id"]], k_row["system_b"])
        for k_row in main
    )

    kinds: Mapping[str, int] = study_manifest["kinds"]
    key_objs = read_key(study_dir / "key.jsonl")
    ans, _ = read_answers(study_dir / "returned", key_objs)
    pair_order = [tuple(p) for p in study_manifest["pairs"]]
    pair_Lookup = {frozenset(p): f"{p[0]} vs {p[1]}" for p in pair_order}
    by_pair: dict[str, dict[str, list[Rating]]] = {}
    for r_row in rated_rows(key_objs, ans):
        if r_row.key.kind not in COMPARED:
            continue
        pname = pair_Lookup[frozenset((r_row.key.system_a, r_row.key.system_b))]
        for sys_name, u_val in r_row.judgment.ratings.items():
            if u_val is not None:
                by_pair.setdefault(pname, {}).setdefault(sys_name, []).append(u_val)
    paired_usability: dict[str, dict[str, Any]] = {}
    for pname, sys_map in by_pair.items():
        paired_usability[pname] = {}
        for sys_name, vals in sys_map.items():
            total_u = len(vals)
            acc = sum(v is Rating.ACCEPT for v in vals)
            rev = sum(v is Rating.REVISE for v in vals)
            rej = sum(v is Rating.REJECT for v in vals)
            paired_usability[pname][sys_name] = {
                "rated": total_u,
                "accept": round(acc / total_u, 4),
                "revise": round(rev / total_u, 4),
                "reject": round(rej / total_u, 4),
                "usable": round((acc + rev) / total_u, 4),
            }

    return {
        "manifest": {
            "candidates": len(pool.candidates),
            "main": kinds["main"],
            "overlap": kinds["overlap"],
            "duplicate": kinds["duplicate"],
            "attention": kinds["attention"],
            "rows": study_manifest["rows"],
            "identical_E7_inspector": identical["E7_inspector"],
            "identical_E7_E14": identical["E7_E14"],
            "identical_E7_E14_share": round(identical["E7_E14"] / len(pool.candidates), 4),
            "diff_E7_E14_share": round(1.0 - identical["E7_E14"] / len(pool.candidates), 4),
        },
        "paired_usability": paired_usability,
        "rft_selection": {
            "system": "E12",
            "k": k,
            "candidates": n,
            "exact_record_E7": share(e7, n),
            "exact_record_E14": share(e14, n),
            "exact_record_E7_or_E14": share(either, n),
            "exact_record_any": share(any_shown, n),
            "eval_core_rows": len(rows),
            "type_grade_E7_or_E14": share(tg, len(rows)),
            "rated_main_shown": share(shown, len(main)),
        },
        "loso_calibration": loso_calibration(root),
        "inputs": {
            "config_sha256": sha256(config_path),
            "manifest_sha256": sha256(study_dir / "manifest.json"),
            "key_sha256": sha256(study_dir / "key.jsonl"),
            "E12_greedy": {"path": E12_GREEDY, "sha256": sha256(root / E12_GREEDY)},
            "E12_samples": {"path": E12_SAMPLES, "sha256": sha256(root / E12_SAMPLES)},
            "E12_k": {"path": E12_K, "sha256": sha256(root / E12_K)},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    report = overlap(args.config.resolve(), args.study.resolve())
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    loso = {k: v for k, v in report["loso_calibration"].items() if k != "inputs"}
    print(json.dumps({k: report[k] for k in ("manifest", "rft_selection")} | {"loso": loso}, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
