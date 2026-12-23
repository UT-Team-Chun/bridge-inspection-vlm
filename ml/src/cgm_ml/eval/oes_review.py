r"""Post-review analyses of the OES test split (pre-registration change log, 2026-12-02, written before they ran).

    render_jobs.py script --project ml --node cpu-node --root national/repo --no-secret \
        -- -m cgm_ml.eval.oes_review --config configs/oes_review_test.yaml \
           --decisions ../docs/research/measurements/oes2027_hypotheses/test/decisions.json \
           --out ../docs/research/measurements/oes2027_review/review.json

``docs/research/2026-10-22_oes2027_preregistration.md`` (change log of 2026-12-02) fixes five parts:

- ``section8``: section 8 item 1 ("if H2 passes with offline DPO or RFT, make it the main system"),
  applied with H2's procedure (``hypotheses.h2``'s comparison) to each system of ``H2_SYSTEMS``
  with the selection at its calib k, against E7's greedy answers on test-ID: the SUR ratio below
  ``SUR_MARGIN`` by the one-sided bootstrap p, and the three non-inferiority bounds. The ratio's p is
  also given with Holm over the primary family (H1's two p, from ``--decisions``).
- ``damage``: per system and mode (greedy; selection at calib k), type accuracy on photographs
  recorded with a damage and recorded undamaged, and the damage miss rate (a photograph recorded
  with a damage answered "no damage") overall and by recorded grade, each with a cluster bootstrap
  interval, and the paired difference against E7's greedy answers.
- ``two_sided``: the two-sided selection (``two_sided``), (k, m) chosen on calib (``choose_km``);
  test-ID metrics and paired differences against E14 with the registered selection.
- ``splits``: absolute metrics on OOD and on temporal (its 2025 inspections) for E1 and E7 greedy,
  E7 and E14 with the selection at calib's (ID) k, and E14 greedy; whether SUR stayed within the
  target there.
- ``clusters``: site clusters per split.

Every interval is a site-cluster bootstrap (B from the config, seed 0). Nothing here decides a
hypothesis of H1-H8.
"""

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from alg.core.inspection_record.schema import Setting, parse_completion
from alg.core.inspection_record.scoring import gold_from_json, score_record
from alg.core.inspection_record.taxonomy import NO_DAMAGE, is_severe
from cgm_ml.eval.compare import compare
from cgm_ml.eval.hypotheses import LEVEL, NI_LOWER, NI_UPPER, SUR_MARGIN, temporal_main
from cgm_ml.eval.sample_select import (
    calls_severe,
    choose_k,
    point_metrics,
    read_samples,
    select,
    selections,
)
from cgm_ml.eval.score import aggregate, read_outputs, score_rows
from cgm_ml.eval.statistics import cluster_weights, holm

H2_SYSTEMS = ("E11", "E12")
DAMAGE_SYSTEMS = ("E7", "E11", "E12", "E14", "E14-s2", "E15")
TWO_SIDED_SYSTEMS = ("E7", "E11", "E12", "E14")
SPLIT_SYSTEMS = (("E1", "greedy"), ("E7", "greedy"), ("E7", "selection"), ("E14", "greedy"),
                 ("E14", "selection"))  # fmt: skip
KS = range(1, 9)
MS = (*range(1, 9), None)  # None: never answer "no damage" (the registered one-sided rule)
METRICS = ("type_accuracy", "degree_qwk", "severe_undercall_rate", "false_alarm_rate")


@dataclass(frozen=True)
class Config:
    root: Path
    n_boot: int
    target_sur: float
    items: dict[str, Path]
    greedy: dict[str, dict[str, Path]]
    samples: dict[str, dict[str, Path]]
    k: dict[str, int]


def load_config(path: Path) -> Config:
    """The config; a system's ``k`` is calib's ``operating_point.json`` or its ``curve.json`` (the
    registered rule, ``choose_k``, applied to it)."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = (path.parent / raw["root"]).resolve()
    target = float(raw.get("target_sur", 0.15))

    def k_of(rel: str) -> int:
        data = json.loads((root / rel).read_text(encoding="utf-8"))
        return int(data["k"]) if isinstance(data, dict) else choose_k(data, target)

    systems = raw["systems"]
    return Config(
        root=root,
        n_boot=int(raw.get("n_boot", 10_000)),
        target_sur=target,
        items={split: root / rel for split, rel in raw["items"].items()},
        greedy={s: {sp: root / p for sp, p in v["greedy"].items()} for s, v in systems.items()},
        samples={
            s: {sp: root / p for sp, p in (v.get("samples") or {}).items()}
            for s, v in systems.items()
        },  # fmt: skip
        k={s: k_of(v["k"]) for s, v in systems.items() if v.get("k")},
    )


def read_rows(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def says_no_damage(text: str, setting: Setting) -> bool:
    out = parse_completion(text, setting, strict=False).output
    return out is not None and out.damage_type == NO_DAMAGE


def names_damage(text: str, setting: Setting) -> bool:
    out = parse_completion(text, setting, strict=False).output
    return out is not None and out.damage_type != NO_DAMAGE


def recorded_damaged(item: Mapping[str, Any]) -> bool:
    return gold_from_json(item["gold"]).damage_type != NO_DAMAGE


def recorded_severe(item: Mapping[str, Any]) -> bool:
    g = gold_from_json(item["gold"])
    return is_severe(g.damage_type, g.degree)


def two_sided(greedy: str, samples: Sequence[str], setting: Setting, k: int, m: int | None) -> str:
    """A non-severe greedy answer that names a damage becomes the first "no damage" sample when at
    least ``m`` samples answer "no damage" (``None``: never); then the registered severe upgrade at
    ``k`` (``sample_select.select``), so a severe answer is never removed."""
    if m is not None and not calls_severe(greedy, setting) and names_damage(greedy, setting):
        no_damage = [s for s in samples if says_no_damage(s, setting)]
        if len(no_damage) >= m:
            greedy = no_damage[0]
    return select(greedy, samples, setting, k)


@dataclass(frozen=True)
class _Parsed:
    """What ``two_sided`` needs of one item, parsed once (calibration's fast path)."""

    greedy: str
    severe: bool
    upgrade: str | None  # the registered rule's severe sample, if any sample is severe
    n_severe: int
    no_damage: str | None
    n_no_damage: int
    names_damage: bool


def _parse(item: Mapping[str, Any], greedy: str, samples: Sequence[str]) -> _Parsed:
    setting = Setting(item["setting"])
    severe = calls_severe(greedy, setting)
    n_severe = sum(calls_severe(s, setting) for s in samples)
    no_damage = [s for s in samples if says_no_damage(s, setting)]
    upgrade = select(greedy, samples, setting, 1) if not severe and n_severe else None
    return _Parsed(greedy, severe, upgrade, n_severe, no_damage[0] if no_damage else None,
                   len(no_damage), names_damage(greedy, setting))  # fmt: skip


def _answer(p: _Parsed, k: int, m: int | None) -> str:
    """``two_sided`` from the parsed item: equal to it for every (k, m) (tested)."""
    if p.severe:
        return p.greedy
    if p.n_severe >= k and p.upgrade is not None:
        return p.upgrade
    if m is not None and p.names_damage and p.n_no_damage >= m and p.no_damage is not None:
        return p.no_damage
    return p.greedy


def choose_km(
    items: Sequence[Mapping[str, Any]],
    greedy: Mapping[str, str],
    samples: Mapping[str, Sequence[str]],
    target: float,
) -> dict[str, Any]:
    """(k, m) on calib: among pairs with SUR at most ``target``, the lowest false-alarm rate, then
    the highest type accuracy, then the largest k, then the largest m ("never" counts as the
    largest); without such a pair, the lowest SUR (then the lowest false-alarm rate). Returns the
    choice and the whole grid."""
    parsed = {str(i["id"]): _parse(i, greedy.get(str(i["id"]), ""), samples.get(str(i["id"]), []))
              for i in items}  # fmt: skip
    grid = []
    for k in KS:
        for m in MS:
            outputs = {i: _answer(p, k, m) for i, p in parsed.items()}
            grid.append({"k": k, "m": m, **point_metrics(items, outputs)})

    def m_rank(m: int | None) -> int:
        return 9 if m is None else m

    within = [g for g in grid if g["severe_undercall_rate"] <= target]
    if within:
        best = min(within, key=lambda g: (g["false_alarm_rate"], -g["type_accuracy"],
                                          -g["k"], -m_rank(g["m"])))  # fmt: skip
    else:
        best = min(grid, key=lambda g: (g["severe_undercall_rate"], g["false_alarm_rate"]))
    return {"k": best["k"], "m": best["m"], "reached_target": bool(within), "calib": best,
            "grid": grid}  # fmt: skip


def _clusters(items: Sequence[Mapping[str, Any]]) -> list[str]:
    return [str((i.get("meta") or {}).get("cluster", i["id"])) for i in items]


def rate_pair(
    items: Sequence[Mapping[str, Any]],
    event_a: Sequence[bool],
    event_b: Sequence[bool],
    n_boot: int,
    seed: int = 0,
) -> dict[str, Any]:
    """Rates of two event indicators over the same items, and their difference (b - a), with a
    site-cluster bootstrap."""
    clusters = _clusters(items)
    names = sorted(set(clusters))
    index = {c: j for j, c in enumerate(names)}
    n = np.zeros(len(names))
    a = np.zeros(len(names))
    b = np.zeros(len(names))
    for c, ea, eb in zip(clusters, event_a, event_b, strict=True):
        n[index[c]] += 1
        a[index[c]] += ea
        b[index[c]] += eb
    if not n.sum():
        nan = {"estimate": float("nan"), "low": float("nan"), "high": float("nan")}
        return {"n": 0, "a": nan, "b": nan, "difference": nan}
    w = cluster_weights(len(names), n_boot, seed)
    with np.errstate(invalid="ignore", divide="ignore"):
        ra, rb = (w @ a) / (w @ n), (w @ b) / (w @ n)

    def interval(estimate: float, draws: np.ndarray) -> dict[str, float]:
        d = draws[np.isfinite(draws)]
        return {"estimate": estimate, "low": float(np.quantile(d, 0.025)),
                "high": float(np.quantile(d, 0.975))}  # fmt: skip

    pa, pb = float(a.sum() / n.sum()), float(b.sum() / n.sum())
    return {"n": int(n.sum()), "count_a": int(a.sum()), "count_b": int(b.sum()),
            "a": interval(pa, ra), "b": interval(pb, rb),
            "difference": interval(pb - pa, rb - ra)}  # fmt: skip


class Answers:
    """Each system's answers on each split, read once; the selection at calib's k."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.rows = {split: read_rows(path) for split, path in config.items.items()}
        self._greedy: dict[tuple[str, str], dict[str, str]] = {}
        self._samples: dict[tuple[str, str], dict[str, list[str]]] = {}

    def greedy(self, system: str, split: str) -> dict[str, str]:
        key = (system, split)
        if key not in self._greedy:
            self._greedy[key] = read_outputs(self.config.greedy[system][split])
        return self._greedy[key]

    def samples(self, system: str, split: str) -> dict[str, list[str]]:
        key = (system, split)
        if key not in self._samples:
            self._samples[key] = read_samples(self.config.samples[system][split])
        return self._samples[key]

    def answers(
        self, system: str, mode: str, split: str, items: Sequence[Mapping[str, Any]]
    ) -> dict[str, str]:
        if mode == "greedy":
            return self.greedy(system, split)
        return selections(items, self.greedy(system, split), self.samples(system, split),
                          self.config.k[system])  # fmt: skip


def section8(answers: Answers, decisions: Mapping[str, Any]) -> dict[str, Any]:
    """H2's procedure on each offline system with the selection at its calib k (see the module)."""
    items = answers.rows["id"]
    base = answers.greedy("E7", "id")
    h1_p = [float(decisions["H1"][m]["p"]) for m in ("degree_qwk", "type_macro_f1")]
    out: dict[str, Any] = {}
    for system in H2_SYSTEMS:
        selected = answers.answers(system, "selection", "id", items)
        r = compare(items, base, selected, n_boot=answers.config.n_boot, ratio_margin=SUR_MARGIN)
        sur = r["severe_undercall_rate"]
        p = float(sur["ratio_p_value"]["p"])
        entry: dict[str, Any] = {
            "k": answers.config.k[system],
            "sur": {
                "a": sur["a"],
                "b": sur["b"],
                "ratio": dict(sur["ratio"]),
                "p": p,
                "p_holm_primary": holm([*h1_p, p])[-1],
                "margin": SUR_MARGIN,
            },  # fmt: skip
            "non_inferiority": {},
        }
        # as H2's decision: Holm-adjusted p below LEVEL in the primary family, the ratio below 0.8
        entry["sur"]["holds"] = (
            entry["sur"]["p_holm_primary"] < LEVEL and sur["ratio"]["estimate"] < SUR_MARGIN
        )
        for metric, bound in NI_LOWER.items():
            d = r[metric]["difference"]
            entry["non_inferiority"][metric] = {"difference": dict(d), "lower_bound_above": bound,
                                                "holds": d["low"] > bound}  # fmt: skip
        for metric, bound in NI_UPPER.items():
            d = r[metric]["difference"]
            entry["non_inferiority"][metric] = {"difference": dict(d), "upper_bound_below": bound,
                                                "holds": d["high"] < bound}  # fmt: skip
        entry["all_four"] = entry["sur"]["holds"] and all(
            v["holds"] for v in entry["non_inferiority"].values()
        )
        out[system] = entry
    passing = [s for s in H2_SYSTEMS if out[s]["all_four"]]
    out["main_system"] = (
        min(passing, key=lambda s: out[s]["sur"]["ratio"]["estimate"]) if passing else None
    )
    return out


def damage(answers: Answers) -> dict[str, Any]:
    """Type accuracy and damage-miss decomposition across all damaged, severe, non-severe, and
    undamaged photographs (against E7 greedy, plus selection comparisons against E7 selection)."""
    items = answers.rows["id"]
    n_boot = answers.config.n_boot
    damaged = [i for i in items if recorded_damaged(i)]
    severe = [i for i in damaged if recorded_severe(i)]
    non_severe = [i for i in damaged if not recorded_severe(i)]
    split = {"damaged": damaged, "undamaged": [i for i in items if not recorded_damaged(i)],
             "severe": severe, "non_severe": non_severe}  # fmt: skip
    base = answers.greedy("E7", "id")
    grades = sorted({gold_from_json(i["gold"]).degree for i in damaged})

    def misses(outputs: Mapping[str, str], rows: Sequence[Mapping[str, Any]]) -> list[bool]:
        return [says_no_damage(outputs.get(str(i["id"]), ""), Setting(i["setting"])) for i in rows]

    out: dict[str, Any] = {"n": {k: len(v) for k, v in split.items()}, "systems": {},
                           "vs_e7_selection": {}}  # fmt: skip
    for system in DAMAGE_SYSTEMS:
        modes = ("greedy", "selection") if system in answers.config.k else ("greedy",)
        for mode in modes:
            outputs = answers.answers(system, mode, "id", items)
            entry: dict[str, Any] = {}
            for part, rows in split.items():
                r = compare(rows, base, outputs, n_boot=n_boot)["type_accuracy"]
                entry[f"type_accuracy_{part}"] = {"e7_greedy": r["a"], "value": r["b"],
                                                  "difference": dict(r["difference"])}  # fmt: skip
            entry["damage_miss"] = rate_pair(damaged, misses(base, damaged),
                                             misses(outputs, damaged), n_boot)  # fmt: skip
            entry["damage_miss_severe"] = rate_pair(severe, misses(base, severe),
                                                    misses(outputs, severe), n_boot)  # fmt: skip
            entry["damage_miss_non_severe"] = rate_pair(non_severe, misses(base, non_severe),
                                                        misses(outputs, non_severe), n_boot)  # fmt: skip
            entry["damage_miss_by_grade"] = {}
            for g in grades:
                rows = [i for i in damaged if gold_from_json(i["gold"]).degree == g]
                entry["damage_miss_by_grade"][g] = rate_pair(rows, misses(base, rows),
                                                             misses(outputs, rows), n_boot)  # fmt: skip
            out["systems"][f"{system} {mode}"] = entry

    if "E7" in answers.config.k:
        e7_sel = answers.answers("E7", "selection", "id", items)
        for system in DAMAGE_SYSTEMS:
            if system == "E7" or system not in answers.config.k:
                continue
            outputs = answers.answers(system, "selection", "id", items)
            dm_all = rate_pair(damaged, misses(e7_sel, damaged), misses(outputs, damaged), n_boot)
            dm_sev = rate_pair(severe, misses(e7_sel, severe), misses(outputs, severe), n_boot)
            dm_non = rate_pair(non_severe, misses(e7_sel, non_severe),
                               misses(outputs, non_severe), n_boot)  # fmt: skip
            delta_all = dm_all["count_b"] - dm_all["count_a"]
            delta_non = dm_non["count_b"] - dm_non["count_a"]
            share_non = float(delta_non / delta_all) if delta_all > 0 else float("nan")
            ta_sev = compare(severe, e7_sel, outputs, n_boot=n_boot)["type_accuracy"]
            ta_non = compare(non_severe, e7_sel, outputs, n_boot=n_boot)["type_accuracy"]
            out["vs_e7_selection"][system] = {
                "damage_miss": dm_all,
                "damage_miss_severe": dm_sev,
                "damage_miss_non_severe": dm_non,
                "extra_misses_total": delta_all,
                "extra_misses_severe": dm_sev["count_b"] - dm_sev["count_a"],
                "extra_misses_non_severe": delta_non,
                "non_severe_share_of_extra_misses": share_non,
                "type_accuracy_severe": {"e7_selection": ta_sev["a"], "value": ta_sev["b"],
                                         "difference": dict(ta_sev["difference"])},
                "type_accuracy_non_severe": {"e7_selection": ta_non["a"], "value": ta_non["b"],
                                             "difference": dict(ta_non["difference"])},
            }
    return out


def offline_pool(answers: Answers) -> dict[str, Any]:
    """Aggregate class balance and label agreement of the offline post-training pool (E11/E12)."""
    e11_dir = answers.config.root / "e11"
    rows_path = e11_dir / "rows_e11.jsonl"
    rft_path = e11_dir / "pref" / "rft.jsonl"
    dpo_path = e11_dir / "pref" / "dpo.jsonl"
    if not (rows_path.is_file() and rft_path.is_file() and dpo_path.is_file()):
        return {}
    prompts = read_rows(rows_path)
    prompts_undmg = sum(not recorded_damaged(r) for r in prompts)
    rft_rows = read_rows(rft_path)
    rft_undmg, rft_exact_t, rft_exact_td = 0, 0, 0
    for r in rft_rows:
        g = gold_from_json(r["gold"])
        ans = json.loads(r["messages"][-1]["content"])
        if ans.get("damage_type") == NO_DAMAGE:
            rft_undmg += 1
        if ans.get("damage_type") == g.damage_type:
            rft_exact_t += 1
            if ans.get("degree") == g.degree:
                rft_exact_td += 1
    dpo_rows = read_rows(dpo_path)
    dpo_undmg = sum(
        json.loads(r["messages"][-1]["content"]).get("damage_type") == NO_DAMAGE for r in dpo_rows
    )
    return {
        "prompts": len(prompts),
        "prompts_undamaged": prompts_undmg,
        "prompts_undamaged_rate": prompts_undmg / len(prompts),
        "rft_rows": len(rft_rows),
        "rft_undamaged": rft_undmg,
        "rft_undamaged_rate": rft_undmg / len(rft_rows),
        "rft_exact_type": rft_exact_t,
        "rft_exact_type_rate": rft_exact_t / len(rft_rows),
        "rft_exact_type_degree": rft_exact_td,
        "rft_exact_type_degree_rate": rft_exact_td / len(rft_rows),
        "dpo_pairs": len(dpo_rows),
        "dpo_chosen_undamaged": dpo_undmg,
        "dpo_chosen_undamaged_rate": dpo_undmg / len(dpo_rows),
    }


def error_redistribution(answers: Answers) -> dict[str, Any]:
    """Four-way error decomposition on test-ID comparing selection systems against E7 selection:
    (1) severe -> no damage, (2) severe -> sub-severe grade or wrong family,
    (3) non-severe -> no damage, and (4) undamaged -> false alarm."""
    if "E7" not in answers.config.k:
        return {}
    items = answers.rows["id"]
    n_boot = answers.config.n_boot
    undamaged = [i for i in items if not recorded_damaged(i)]
    damaged = [i for i in items if recorded_damaged(i)]
    severe = [i for i in damaged if recorded_severe(i)]
    non_severe = [i for i in damaged if not recorded_severe(i)]

    def flags(outputs: Mapping[str, str], rows: Sequence[Mapping[str, Any]]) -> dict[str, list[bool]]:
        no_dmg, other_uc, fa = [], [], []
        for i in rows:
            g = gold_from_json(i["gold"])
            s = score_record(outputs.get(str(i["id"]), ""), g, Setting(i["setting"]))
            no_dmg.append(bool(s.missed_damage))
            other_uc.append(bool(s.undercall and not s.missed_damage))
            fa.append(bool(s.false_alarm))
        return {"no_damage": no_dmg, "other_undercall": other_uc, "false_alarm": fa}

    e7_sel = answers.answers("E7", "selection", "id", items)
    base_sev = flags(e7_sel, severe)
    base_non = flags(e7_sel, non_severe)
    base_und = flags(e7_sel, undamaged)
    out: dict[str, Any] = {
        "n": {"severe": len(severe), "non_severe": len(non_severe), "undamaged": len(undamaged)},
        "vs_e7_selection": {},
        "k2_to_k1": {},
    }
    for system in DAMAGE_SYSTEMS:
        if system not in answers.config.k:
            continue
        k2_out = selections(items, answers.greedy(system, "id"), answers.samples(system, "id"), 2)
        k1_out = selections(items, answers.greedy(system, "id"), answers.samples(system, "id"), 1)
        uc2 = sum(
            score_record(k2_out.get(str(i["id"]), ""), gold_from_json(i["gold"]), Setting(i["setting"])).undercall
            for i in severe
        )
        uc1 = sum(
            score_record(k1_out.get(str(i["id"]), ""), gold_from_json(i["gold"]), Setting(i["setting"])).undercall
            for i in severe
        )
        fa2 = sum(
            score_record(k2_out.get(str(i["id"]), ""), gold_from_json(i["gold"]), Setting(i["setting"])).false_alarm
            for i in undamaged
        )
        fa1 = sum(
            score_record(k1_out.get(str(i["id"]), ""), gold_from_json(i["gold"]), Setting(i["setting"])).false_alarm
            for i in undamaged
        )
        d_miss = int(uc2 - uc1)
        d_fa = int(fa1 - fa2)
        out["k2_to_k1"][system] = {
            "avoided_severe_undercalls": d_miss,
            "extra_false_alarms": d_fa,
            "false_alarms_per_avoided_undercall": (d_fa / d_miss) if d_miss > 0 else float("nan"),
        }
        if system == "E7":
            continue
        sys_out = answers.answers(system, "selection", "id", items)
        f_sev = flags(sys_out, severe)
        f_non = flags(sys_out, non_severe)
        f_und = flags(sys_out, undamaged)
        r_sev_nd = rate_pair(severe, base_sev["no_damage"], f_sev["no_damage"], n_boot)
        r_sev_oth = rate_pair(severe, base_sev["other_undercall"], f_sev["other_undercall"], n_boot)
        r_non_nd = rate_pair(non_severe, base_non["no_damage"], f_non["no_damage"], n_boot)
        r_und_fa = rate_pair(undamaged, base_und["false_alarm"], f_und["false_alarm"], n_boot)
        out["vs_e7_selection"][system] = {
            "severe_no_damage": {**r_sev_nd, "delta_count": r_sev_nd["count_b"] - r_sev_nd["count_a"]},
            "severe_other_undercall": {
                **r_sev_oth,
                "delta_count": r_sev_oth["count_b"] - r_sev_oth["count_a"],
            },
            "non_severe_no_damage": {
                **r_non_nd,
                "delta_count": r_non_nd["count_b"] - r_non_nd["count_a"],
            },
            "undamaged_false_alarm": {
                **r_und_fa,
                "delta_count": r_und_fa["count_b"] - r_und_fa["count_a"],
            },
        }
    return out


def two_sided_part(answers: Answers) -> dict[str, Any]:
    """The two-sided selection per system, (k, m) from calib, against E14 with the registered
    selection on test-ID."""
    items, calib = answers.rows["id"], answers.rows["calib"]
    n_boot = answers.config.n_boot
    reference = answers.answers("E14", "selection", "id", items)
    out: dict[str, Any] = {}
    for system in TWO_SIDED_SYSTEMS:
        chosen = choose_km(calib, answers.greedy(system, "calib"), answers.samples(system, "calib"),
                           answers.config.target_sur)  # fmt: skip
        greedy, samples = answers.greedy(system, "id"), answers.samples(system, "id")
        outputs = {str(i["id"]): two_sided(greedy.get(str(i["id"]), ""),
                                           samples.get(str(i["id"]), []),
                                           Setting(i["setting"]), chosen["k"], chosen["m"])
                   for i in items}  # fmt: skip
        r = compare(items, reference, outputs, n_boot=n_boot)
        damaged = [i for i in items if recorded_damaged(i)]
        undamaged = [i for i in items if not recorded_damaged(i)]
        out[system] = {
            "k": chosen["k"],
            "m": chosen["m"],
            "reached_target_on_calib": chosen["reached_target"],
            "calib": chosen["calib"],
            "grid": chosen["grid"],
            "test": {
                m: {
                    "e14_selection": r[m]["a"],
                    "value": r[m]["b"],
                    "difference": dict(r[m]["difference"]),
                }
                for m in METRICS
            },  # fmt: skip
            "type_accuracy_damaged": compare(damaged, reference, outputs, n_boot=n_boot)[
                "type_accuracy"
            ]["b"],  # fmt: skip
            "type_accuracy_undamaged": compare(undamaged, reference, outputs, n_boot=n_boot)[
                "type_accuracy"
            ]["b"],  # fmt: skip
        }
    return out


def splits(answers: Answers) -> dict[str, Any]:
    """Absolute metrics on OOD and temporal (its 2025 inspections) with calib's (ID) k."""
    out: dict[str, Any] = {}
    for split in ("ood", "temporal"):
        items = answers.rows[split]
        if split == "temporal":
            items = temporal_main(items)
        out[split] = {"n": len(items), "clusters": len(set(_clusters(items))), "systems": {}}
        for system, mode in SPLIT_SYSTEMS:
            outputs = answers.answers(system, mode, split, items)
            agg = aggregate(score_rows([dict(i) for i in items], dict(outputs)),
                            n_boot=answers.config.n_boot)  # fmt: skip
            entry = {m: agg[m] for m in METRICS}
            if mode == "selection":
                entry["k"] = answers.config.k[system]
                entry["sur_within_target"] = (
                    agg["severe_undercall_rate"]["estimate"] <= answers.config.target_sur
                )
            out[split]["systems"][f"{system} {mode}"] = entry
    return out


def clusters(answers: Answers) -> dict[str, int]:
    out = {split: len(set(_clusters(rows))) for split, rows in answers.rows.items()}
    out["temporal_2025"] = len(set(_clusters(temporal_main(answers.rows["temporal"]))))
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True, help="H1-H8's decisions.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parts", nargs="*",
                        default=["section8", "damage", "two_sided", "splits", "clusters",
                                 "offline_pool", "error_redistribution"])  # fmt: skip
    args = parser.parse_args(argv)
    if args.out.exists():
        msg = f"refused: {args.out} exists; these analyses run once"
        raise SystemExit(msg)
    answers = Answers(load_config(args.config))
    decisions = json.loads(args.decisions.read_text(encoding="utf-8"))
    run = {"section8": lambda: section8(answers, decisions), "damage": lambda: damage(answers),
           "two_sided": lambda: two_sided_part(answers), "splits": lambda: splits(answers),
           "clusters": lambda: clusters(answers), "offline_pool": lambda: offline_pool(answers),
           "error_redistribution": lambda: error_redistribution(answers)}  # fmt: skip
    report: dict[str, Any] = {"n_boot": answers.config.n_boot,
                              "target_sur": answers.config.target_sur,
                              "k": answers.config.k}  # fmt: skip
    for part in args.parts:
        report[part] = run[part]()
        print(part, "done", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    s8 = report.get("section8")
    if s8:
        for system in H2_SYSTEMS:
            e = s8[system]
            print(system, "k", e["k"], "SUR ratio", round(e["sur"]["ratio"]["estimate"], 3),
                  "all four:", e["all_four"])  # fmt: skip
        print("main system by section 8 item 1:", s8["main_system"])
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
