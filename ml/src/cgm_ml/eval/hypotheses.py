"""The pre-registered decisions H1-H8 on one evaluation set, with the registered families of tests.

    cd ml && PYTHONPATH=src:../alg uv run python -m cgm_ml.eval.hypotheses \\
        --config configs/hypotheses_val.yaml --out ../docs/research/measurements/oes2027_hypotheses/val

docs/research/2026-10-22_oes2027_preregistration.md §5 fixes each test; this applies them as written:

- H1: E7 against E1 on test-ID, degree QWK and type macro-F1 (paired cluster bootstrap, two-sided p;
  the gain must be positive; "clear" when QWK gains 0.10 or more).
- H2: E14 with the selection (calib's k) against E7's greedy answers on test-ID: the SUR ratio below
  0.8 (one-sided p, the share of replicate ratios at or above 0.8), and non-inferiority: type
  accuracy's and QWK's lower bounds above -0.01, false alarms' upper bound below +0.01 (95%).
  H1's two tests and H2's ratio are the primary family (Holm).
- H3: false alarms at SUR 0.15 (``cgm_ml.eval.matched``), E14 against E7 (lower), E11 and E12
  (two-sided). A comparison whose replicates cannot reach the target more than 5% of the time is
  not decided (§4.1).
- H4: E15 against E14 at 300 steps: false alarms at SUR 0.15 and the greedy SUR (two-sided).
- H6: the gains of H1 (QWK and macro-F1 over E1) and of H2 (the cut in E7's greedy SUR) kept on OOD
  and on temporal (its 2025 inspections, §2): kept at least half, tested one-sided on
  ``gain_split - gain_ID / 2`` with independent cluster bootstraps of the two splits (different
  photographs). E14 keeps calib's (ID) k.
- H8: E7 with the previous record (PMR) against E7 without it (PM) on the test-ID photographs that
  have one: SUR lower and QWK higher (two-sided). E14 with PMR and calib's PMR k is described only.
- H3, H4, H6 and H8 (and H5, from its own analysis, when given) are the secondary family
  (Benjamini-Hochberg). A test that is not decided stays out of its family.
- Sensitivity (§2): H1 and H2 again without the photographs within 8 bits (dHash) of a train photo.

H5 (the judge, ``cgm_ml.eval.h5``; given with ``--h5 h5.json``) and H7 (conformal) come from their
own analyses. Writes decisions.json and
decisions.md. The test configuration differs from the val one only in its paths (G4 condition 4).
"""

import argparse
import datetime
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from cgm_ml.eval.compare import compare
from cgm_ml.eval.matched import compare_at_sur, curve_counts
from cgm_ml.eval.sample_select import read_samples, selections
from cgm_ml.eval.score import metric_matrices, read_outputs, score_rows
from cgm_ml.eval.statistics import benjamini_hochberg, holm, paired_replicates

LEVEL = 0.05
SUR_MARGIN = 0.8
NI_LOWER = {"type_accuracy": -0.01, "degree_qwk": -0.01}
NI_UPPER = {"false_alarm_rate": 0.01}
CLEAR_QWK = 0.10
KEEP = 0.5
DUP_BITS = 8
UNREACHABLE = 0.05
TEMPORAL_YEAR = 2025


@dataclass(frozen=True)
class System:
    greedy: dict[str, Path]
    samples: dict[str, Path] = field(default_factory=dict)
    k: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class Config:
    title: str
    items: dict[str, Path]
    systems: dict[str, System]
    n_boot: int = 10_000
    target_sur: float = 0.15
    temporal_year: int = TEMPORAL_YEAR  # the val dry run, which has no 2025 photo, sets 2024
    note: str = ""


def load_config(path: Path) -> Config:
    """The config; a system's k is a number or the path of calib's ``operating_point.json``."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = (path.parent / raw.get("root", ".")).resolve()

    def k_of(value: int | str) -> int:
        if isinstance(value, int):
            return value
        return int(json.loads((root / value).read_text(encoding="utf-8"))["k"])

    systems = {
        name: System(
            {split: root / p for split, p in spec["greedy"].items()},
            {split: root / p for split, p in (spec.get("samples") or {}).items()},
            {split: k_of(k) for split, k in (spec.get("k") or {}).items()},
        )
        for name, spec in raw["systems"].items()
    }
    return Config(
        title=raw["title"],
        items={split: root / p for split, p in raw["items"].items()},
        systems=systems,
        n_boot=int(raw.get("n_boot", 10_000)),
        target_sur=float(raw.get("target_sur", 0.15)),
        temporal_year=int(raw.get("temporal_year", TEMPORAL_YEAR)),
        note=str(raw.get("note", "")),
    )


def read_rows(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


@dataclass
class Data:
    """The rows of each split and each system's answers, read once."""

    rows: dict[str, list[dict[str, Any]]]
    greedy_answers: Callable[[str, str], dict[str, str]]
    sample_answers: Callable[[str, str], dict[str, list[str]]]
    k: dict[str, dict[str, int]]
    n_boot: int = 10_000
    target_sur: float = 0.15
    temporal_year: int = TEMPORAL_YEAR
    _cache: dict[tuple[str, str, str], Any] = field(default_factory=dict)

    @classmethod
    def from_config(cls, config: Config) -> "Data":
        return cls(
            rows={split: read_rows(path) for split, path in config.items.items()},
            greedy_answers=lambda s, split: read_outputs(config.systems[s].greedy[split]),
            sample_answers=lambda s, split: read_samples(config.systems[s].samples[split]),
            k={name: dict(s.k) for name, s in config.systems.items()},
            n_boot=config.n_boot,
            target_sur=config.target_sur,
            temporal_year=config.temporal_year,
        )

    def _cached(self, kind: str, system: str, split: str, make: Callable[[], Any]) -> Any:  # noqa: ANN401
        key = (kind, system, split)
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    def greedy(self, system: str, split: str) -> dict[str, str]:
        return self._cached("g", system, split, lambda: self.greedy_answers(system, split))

    def samples(self, system: str, split: str) -> dict[str, list[str]]:
        return self._cached("s", system, split, lambda: self.sample_answers(system, split))

    def selected(self, system: str, split: str) -> dict[str, str]:
        """The 8-sample selection at the system's k for this split (calib's, §4.1)."""
        return self._cached("k", system, split, lambda: selections(
            self.rows[split], self.greedy(system, split), self.samples(system, split),
            self.k[system][split]))  # fmt: skip


def _difference(entry: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "a": entry["a"],
        "b": entry["b"],
        "difference": dict(entry["difference"]),
        "p": entry["p_value"],
    }


def _clusters(items: Sequence[Mapping[str, Any]]) -> list[str]:
    return sorted({str(item["meta"]["cluster"]) for item in items})


def temporal_main(
    items: Sequence[Mapping[str, Any]], year: int = TEMPORAL_YEAR
) -> list[dict[str, Any]]:
    """The temporal split's main number is its 2025 inspections (§2)."""
    return [dict(i) for i in items if (i.get("meta") or {}).get("inspection_year") == year]


def without_near_duplicates(items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Drop the photographs within DUP_BITS of a train photograph (dHash), for the sensitivity."""
    out = []
    for item in items:
        bits = (item.get("meta") or {}).get("train_nn_dhash_bits")
        if bits is None or bits > DUP_BITS:
            out.append(dict(item))
    return out


def h1(data: Data, items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    r = compare(items, data.greedy("E1", "id"), data.greedy("E7", "id"), n_boot=data.n_boot)
    return {m: _difference(r[m]) for m in ("degree_qwk", "type_macro_f1")}


def h2(data: Data, items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    r = compare(items, data.greedy("E7", "id"), data.selected("E14", "id"), n_boot=data.n_boot,
                ratio_margin=SUR_MARGIN)  # fmt: skip
    sur = r["severe_undercall_rate"]
    out: dict[str, Any] = {
        "sur": {
            "a": sur["a"],
            "b": sur["b"],
            "ratio": dict(sur["ratio"]),
            "p": sur["ratio_p_value"]["p"],
            "margin": SUR_MARGIN,
        },  # fmt: skip
        "non_inferiority": {},
    }
    for metric, bound in NI_LOWER.items():
        d = r[metric]["difference"]
        out["non_inferiority"][metric] = {"difference": dict(d), "lower_bound_above": bound,
                                          "holds": d["low"] > bound}  # fmt: skip
    for metric, bound in NI_UPPER.items():
        d = r[metric]["difference"]
        out["non_inferiority"][metric] = {"difference": dict(d), "upper_bound_below": bound,
                                          "holds": d["high"] < bound}  # fmt: skip
    return out


def _at_sur(data: Data, a: str, b: str) -> dict[str, Any]:
    items = data.rows["id"]
    clusters = _clusters(items)

    def counts(system: str) -> Any:  # noqa: ANN401
        return curve_counts(items, data.greedy(system, "id"), data.samples(system, "id"), clusters)

    r = compare_at_sur(counts(a), counts(b), data.target_sur, n_boot=data.n_boot)
    return {
        "a": r["a"]["fa_at_target"],
        "b": r["b"]["fa_at_target"],
        "difference": dict(r["difference"]),
        "p": r["p_value"],
        "unreachable_share": r["unreachable_share"],
        "decided": r["unreachable_share"] <= UNREACHABLE and not math.isnan(r["p_value"]),
    }


def h3(data: Data) -> dict[str, Any]:
    return {f"E14-{other}": _at_sur(data, other, "E14") for other in ("E7", "E11", "E12")}


def h4(data: Data) -> dict[str, Any]:
    sur = compare(data.rows["id"], data.greedy("E14-300", "id"), data.greedy("E15", "id"),
                  n_boot=data.n_boot)["severe_undercall_rate"]  # fmt: skip
    return {"fa_at_sur": _at_sur(data, "E14-300", "E15"), "greedy_sur": _difference(sur)}


GAINS = {  # name: (system A, system B, metric, sign); the gain is sign * (B - A)
    "qwk": ("E1", "E7", "degree_qwk", 1.0),
    "macro_f1": ("E1", "E7", "type_macro_f1", 1.0),
    "sur_cut": ("E7", "E14+selection", "severe_undercall_rate", -1.0),
}


def _answers(data: Data, system: str, split: str) -> dict[str, str]:
    if system.endswith("+selection"):
        return data.selected(system.removesuffix("+selection"), split)
    return data.greedy(system, split)


def _gain(data: Data, items: Sequence[Mapping[str, Any]], split: str, name: str,
          seed: int) -> tuple[float, np.ndarray]:  # fmt: skip
    a, b, metric, sign = GAINS[name]
    rows_a = score_rows([dict(i) for i in items], _answers(data, a, split))
    rows_b = score_rows([dict(i) for i in items], _answers(data, b, split))
    matrices_a, labels = metric_matrices(rows_a)
    matrices_b, _ = metric_matrices(rows_b, labels)
    (cm_a, fn), (cm_b, _) = matrices_a[metric], matrices_b[metric]
    point, reps = paired_replicates(cm_a, cm_b, fn, n_boot=data.n_boot, seed=seed)
    return sign * point, sign * reps


def h6(data: Data) -> dict[str, Any]:
    base = {name: _gain(data, data.rows["id"], "id", name, seed=0) for name in GAINS}
    out: dict[str, Any] = {}
    for split in ("ood", "temporal"):
        items = (temporal_main(data.rows[split], data.temporal_year) if split == "temporal"
                 else data.rows[split])  # fmt: skip
        for name in GAINS:
            gain, reps = _gain(data, items, split, name, seed=1)
            gain_id, reps_id = base[name]
            stat = reps - KEEP * reps_id
            finite = stat[np.isfinite(stat)]
            out[f"{split}:{name}"] = {
                "gain_id": gain_id,
                "gain": gain,
                "kept": gain / gain_id if gain_id else float("nan"),
                "statistic": gain - KEEP * gain_id,
                "p": float((finite <= 0).mean()) if finite.size else float("nan"),
                "photos": len(items),
                "decided": bool(finite.size),
            }
        if split == "temporal":  # the whole split, described beside the main number
            out["temporal_all_years"] = {
                name: _gain(data, data.rows[split], split, name, seed=1)[0] for name in GAINS
            }
    return out


def h8(data: Data) -> dict[str, Any]:
    pmr = data.rows["id_pmr"]
    by_id = {str(i["id"]): i for i in data.rows["id"]}
    pm = [by_id[str(i["id"])] for i in pmr]  # the same photographs without the previous record
    r = compare(pm, data.greedy("E7", "id"), data.greedy("E7", "id_pmr"), items_b=pmr,
                n_boot=data.n_boot)  # fmt: skip
    d = compare(pm, data.selected("E14", "id"), data.selected("E14", "id_pmr"), items_b=pmr,
                n_boot=data.n_boot)  # fmt: skip
    return {
        "sur": _difference(r["severe_undercall_rate"]),
        "qwk": _difference(r["degree_qwk"]),
        "photos": len(pmr),
        "e14_pmr_selection_described": {
            m: _difference(d[m])
            for m in ("severe_undercall_rate", "false_alarm_rate", "type_accuracy", "degree_qwk")
        },
    }


@dataclass(frozen=True)
class Check:
    hypothesis: str
    name: str
    p: float
    direction: str  # "higher", "lower" or "either": what the hypothesis needs of B - A
    estimate: float
    decided: bool = True


def _direction_ok(test: Check) -> bool:
    return {"higher": test.estimate > 0, "lower": test.estimate < 0, "either": True}[
        test.direction
    ]


def families(results: Mapping[str, Any], h5: Sequence[Check] = ()) -> dict[str, Any]:
    """Holm over the primary family, BH over the secondary one, and each test's decision."""
    primary = [
        Check("H1", "degree_qwk", results["H1"]["degree_qwk"]["p"], "higher",
             results["H1"]["degree_qwk"]["difference"]["estimate"]),
        Check("H1", "type_macro_f1", results["H1"]["type_macro_f1"]["p"], "higher",
             results["H1"]["type_macro_f1"]["difference"]["estimate"]),
        Check("H2", "sur_ratio_below_0.8", results["H2"]["sur"]["p"], "lower",
             results["H2"]["sur"]["ratio"]["estimate"] - SUR_MARGIN),
    ]  # fmt: skip
    secondary = [
        Check("H3", key, v["p"], "lower" if key == "E14-E7" else "either",
             v["difference"]["estimate"], v["decided"])
        for key, v in results["H3"].items()
    ]  # fmt: skip
    h4 = results["H4"]
    secondary += [
        Check("H4", "fa_at_sur", h4["fa_at_sur"]["p"], "either",
             h4["fa_at_sur"]["difference"]["estimate"], h4["fa_at_sur"]["decided"]),
        Check("H4", "greedy_sur", h4["greedy_sur"]["p"], "either",
             h4["greedy_sur"]["difference"]["estimate"]),
    ]  # fmt: skip
    secondary += [
        Check("H6", key, v["p"], "higher", v["statistic"], v["decided"])
        for key, v in results["H6"].items() if ":" in key
    ]  # fmt: skip
    h8 = results["H8"]
    secondary += [
        Check("H8", "sur", h8["sur"]["p"], "lower", h8["sur"]["difference"]["estimate"]),
        Check("H8", "qwk", h8["qwk"]["p"], "higher", h8["qwk"]["difference"]["estimate"]),
    ]  # fmt: skip
    secondary += list(h5)

    def adjust(tests: list[Check], method: Callable[[Sequence[float]], list[float]]) -> list[dict]:
        decided = [t for t in tests if t.decided and not math.isnan(t.p)]
        adjusted = dict(zip(map(id, decided), method([t.p for t in decided]), strict=True))
        out = []
        for t in tests:
            q = adjusted.get(id(t))
            passed = q is not None and q < LEVEL and _direction_ok(t)
            out.append({"hypothesis": t.hypothesis, "test": t.name, "p": t.p, "adjusted_p": q,
                        "direction": t.direction, "estimate": t.estimate, "decided": q is not None,
                        "significant_in_its_direction": passed})  # fmt: skip
        return out

    primary_rows = adjust(primary, holm)
    h1_pass = all(r["significant_in_its_direction"] for r in primary_rows[:2])
    h2_pass = primary_rows[2]["significant_in_its_direction"] and all(
        v["holds"] for v in results["H2"]["non_inferiority"].values()
    )
    return {
        "primary": primary_rows,
        "secondary": adjust(secondary, benjamini_hochberg),
        "H1": {"passes": h1_pass,
               "clear": results["H1"]["degree_qwk"]["difference"]["estimate"] >= CLEAR_QWK},
        "H2": {"passes": h2_pass},
        "H5": "from its own analysis" if h5 else "not given (H5 is reported as not done or apart)",
        "H7": "exploratory, from its own analysis",
    }  # fmt: skip


def h5_checks(path: Path | None) -> list[Check]:
    """H5's test from ``cgm_ml.eval.h5``'s report: one check, or none when H5 was not decided."""
    if path is None:
        return []
    test = json.loads(path.read_text(encoding="utf-8"))["test"]
    if not test.get("decided"):
        return []
    c = test["check"]
    return [Check(c["hypothesis"], c["name"], float(c["p"]), c["direction"], float(c["estimate"]))]


def run(data: Data, h5: Sequence[Check] = ()) -> dict[str, Any]:
    results: dict[str, Any] = {
        "H1": h1(data, data.rows["id"]),
        "H2": h2(data, data.rows["id"]),
        "H3": h3(data),
        "H4": h4(data),
        "H6": h6(data),
        "H8": h8(data),
    }
    nodup = without_near_duplicates(data.rows["id"])
    results["sensitivity_near_duplicates"] = {
        "photos": len(nodup),
        "of": len(data.rows["id"]),
        "H1": h1(data, nodup),
        "H2": h2(data, nodup),
    }
    results["decisions"] = families(results, h5)
    return results


def _fmt(x: float | None, digits: int = 3) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.{digits}f}"


def render(config: Config, results: Mapping[str, Any], provenance: str) -> str:
    d = results["decisions"]
    lines = [f"# {config.title}", "", f"> {provenance}", ""]
    if config.note:
        lines += [f"> {config.note}", ""]
    lines += [
        f"- H1（主）：{'通った' if d['H1']['passes'] else '通らなかった'}"
        f"（QWK の差 {_fmt(results['H1']['degree_qwk']['difference']['estimate'])}、"
        f"「明確」{'に当たる' if d['H1']['clear'] else 'には届かない'}）",
        f"- H2（主）：{'通った' if d['H2']['passes'] else '通らなかった'}"
        f"（SUR の比 {results['H2']['sur']['ratio']['estimate']:.3f}、非劣性 "
        + "・".join(
            f"{m} {'可' if v['holds'] else '否'}"
            for m, v in results["H2"]["non_inferiority"].items()
        )
        + "）",  # fmt: skip
        "",
        "| 族 | 仮説 | 検定 | 推定 | p | 補正後の p | 向き | 判定 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for family, rows in (("主（Holm）", d["primary"]), ("副（BH）", d["secondary"])):
        for r in rows:
            verdict = ("有意" if r["significant_in_its_direction"] else "有意でない") \
                if r["decided"] else "判定しない"  # fmt: skip
            adjusted = "—" if r["adjusted_p"] is None else f"{r['adjusted_p']:.4f}"
            lines.append(f"| {family} | {r['hypothesis']} | {r['test']} | {_fmt(r['estimate'])} | "
                         f"{r['p']:.4f} | {adjusted} | {r['direction']} | {verdict} |")  # fmt: skip
    s = results["sensitivity_near_duplicates"]
    lines += [
        "",
        "推定は B − A（B が後に名を挙げた系。E14-E7 なら E14 − E7）。H2 だけは SUR の比 − 0.8"
        "（負なら比が 0.8 より小さい）、H6 は（その split での向上）−（ID での向上の半分）。",
    ]
    lines += ["", f"- 感度分析（train との dHash が {DUP_BITS} ビット以下の写真を除く、"
              f"{s['photos']:,} / {s['of']:,} 枚）：H1 の QWK の差 "
              f"{_fmt(s['H1']['degree_qwk']['difference']['estimate'])}（p {s['H1']['degree_qwk']['p']:.4f}）、"
              f"H2 の SUR の比 {s['H2']['sur']['ratio']['estimate']:.3f}（p {s['H2']['sur']['p']:.4f}）",
              f"- H5：{d['H5']}。H7：{d['H7']}。"]  # fmt: skip
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, help="overrides the config's n_boot")
    parser.add_argument("--h5", type=Path, help="h5.json of cgm_ml.eval.h5 (H5 joins the family)")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    data = Data.from_config(config)
    if args.n_boot:
        data.n_boot = args.n_boot
    results = run(data, h5_checks(args.h5))
    when = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M")
    provenance = (f"{when} に `python -m cgm_ml.eval.hypotheses`（設定 `{args.config.name}`、"
                  f"B = {data.n_boot:,}）で作成。")  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "decisions.json").write_text(
        json.dumps({"title": config.title, "provenance": provenance, **results},
                   ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")  # fmt: skip
    (args.out / "decisions.md").write_text(render(config, results, provenance), encoding="utf-8")
    print(f"wrote {args.out / 'decisions.json'} and decisions.md")


if __name__ == "__main__":
    main()
