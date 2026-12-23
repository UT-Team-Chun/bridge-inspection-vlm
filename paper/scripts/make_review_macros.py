"""Macros for the post-review analyses (cgm_ml.eval.oes_review; change log of 2026-12-02).

    python3 scripts/make_review_macros.py ../../research/measurements/oes2027_review/review.json \
        generated/review.tex [decisions.json rl_models.json [e12_splits.json]]

Every number is \\res{review}{<group>}{<key>} (numbers.tex: \\RV{<group>}{<key>}):

- ``s8`` (section 8 item 1, H2's procedure): ``<E11|E12>@k``, ``@sur@a@pct``, ``@sur@b@pct``,
  ``@ratio`` (``@lo``, ``@hi``), ``@p`` (Holm in the primary family), ``@type@pp`` (``@pplo``,
  ``@pphi``), ``@qwk@abs`` (``@lo``, ``@hi``), ``@fa@pp`` (``@ppabs``, ``@pplo``, ``@pphi``);
  ``main@name``.
- ``dmg`` (damaged and undamaged photographs): ``<system>-<greedy|sel>@typed@pct`` (damaged),
  ``@typed@pp`` (``@pplo``, ``@pphi``) against SFT greedy, ``@typeu@pct`` (undamaged),
  ``@typeu@pp``, ``@miss@pct`` (damage miss), ``@miss@pp`` (``@pplo``, ``@pphi``);
  ``n@damaged``, ``n@undamaged``; ``<system>-greedy@miss@<grade>@pct``.
- ``two`` (two-sided selection): ``<system>@k``, ``@m``, ``@sur@pct``, ``@fa@pct``, ``@type@pct``,
  ``@qwk``, ``@typed@pct``, ``@typeu@pct``, ``@fa@pp`` (``@pplo``, ``@pphi``) and ``@sur@pp``
  against RL with the registered selection; ``ref@sur@pct``, ``ref@fa@pct``.
- ``split`` (absolute OOD and temporal): ``<ood|temporal>@<system>-<greedy|sel>@<metric>``
  (``type@pct``, ``qwk``, ``sur@pct``, ``fa@pct``), ``<split>@photos``, ``<split>@clusters``.
- ``clusters``: ``id``, ``calib``, ``ood``, ``temporal``.
- ``pmr`` (from H1-H8's decisions.json, H8's described block): RL with selection with and without
  the previous record at their calib k, ``sur@a@pct``, ``sur@b@pct``, ``sur@pp`` (``@pplo``,
  ``@pphi``).
- ``keep`` (from rl_models.json): ``rl@count`` RL models, ``rl@fallback@count`` of them whose
  type-keeping k is the smallest because no k met alpha on calibration, ``alpha``.
- ``e12`` (from e12_splits.json, ``cgm_ml.eval.oes_e12_splits``; skipped while the file is absent):
  ``k``; ``<temporal|ood>@<greedy|sel>@<type@pct|f1|qwk|sur@pct|fa@pct>``, ``<split>@photos``,
  ``<split>@within`` (yes/no: the selection's under-call rate within the target),
  ``<split>@kept@<qwk|macro_f1|sur_cut>@pct`` (share of the in-distribution gain kept) and ``@p``.
"""

import json
import math
import sys
from pathlib import Path
from typing import Any


def num(value: float, digits: int = 3) -> str:
    return "--" if value is None or math.isnan(value) else f"{value:.{digits}f}"


def signed(value: float, digits: int = 1) -> str:
    if value is None or math.isnan(value):
        return "--"
    if round(value, digits) == 0:
        return f"${0:.{digits}f}$"
    return f"${value:+.{digits}f}$"


def pct(value: float) -> str:
    return num(value * 100, 1)


def name(entry: str) -> str:
    system, mode = entry.split(" ")
    return f"{system}-{'sel' if mode == 'selection' else 'greedy'}"


def section8(report: dict[str, Any], out: dict[str, str]) -> None:
    s8 = report["section8"]
    for system in ("E11", "E12"):
        e = s8[system]
        r, ni = e["sur"], e["non_inferiority"]
        t, q, f = ni["type_accuracy"]["difference"], ni["degree_qwk"]["difference"], \
            ni["false_alarm_rate"]["difference"]  # fmt: skip
        out |= {
            f"s8@{system}@k": str(e["k"]),
            f"s8@{system}@sur@a@pct": pct(r["a"]),
            f"s8@{system}@sur@b@pct": pct(r["b"]),
            f"s8@{system}@ratio": num(r["ratio"]["estimate"], 2),
            f"s8@{system}@ratio@lo": num(r["ratio"]["low"], 2),
            f"s8@{system}@ratio@hi": num(r["ratio"]["high"], 2),
            f"s8@{system}@p": num(r["p_holm_primary"], 4),
            f"s8@{system}@type@pp": signed(t["estimate"] * 100),
            f"s8@{system}@type@pplo": signed(t["low"] * 100),
            f"s8@{system}@type@pphi": signed(t["high"] * 100),
            f"s8@{system}@qwk@abs": signed(q["estimate"], 3),
            f"s8@{system}@qwk@lo": signed(q["low"], 3),
            f"s8@{system}@qwk@hi": signed(q["high"], 3),
            f"s8@{system}@fa@pp": signed(f["estimate"] * 100),
            f"s8@{system}@fa@ppabs": num(abs(f["estimate"]) * 100, 1),
            f"s8@{system}@fa@pplo": signed(f["low"] * 100),
            f"s8@{system}@fa@pphi": signed(f["high"] * 100),
            f"s8@{system}@all": "yes" if e["all_four"] else "no",
        }
    out["s8@main@name"] = str(s8["main_system"])


def damage(report: dict[str, Any], out: dict[str, str]) -> None:
    d = report["damage"]
    out |= {"dmg@n@damaged": f"{d['n']['damaged']:,}", "dmg@n@undamaged": f"{d['n']['undamaged']:,}"}
    if "severe" in d["n"]:
        out |= {"dmg@n@severe": f"{d['n']['severe']:,}",
                "dmg@n@nonsevere": f"{d['n']['non_severe']:,}"}  # fmt: skip
    for entry, e in d["systems"].items():
        key = f"dmg@{name(entry)}"
        td, tu, m = e["type_accuracy_damaged"], e["type_accuracy_undamaged"], e["damage_miss"]
        out |= {
            f"{key}@typed@pct": pct(td["value"]),
            f"{key}@typed@pp": signed(td["difference"]["estimate"] * 100),
            f"{key}@typed@pplo": signed(td["difference"]["low"] * 100),
            f"{key}@typed@pphi": signed(td["difference"]["high"] * 100),
            f"{key}@typeu@pct": pct(tu["value"]),
            f"{key}@typeu@pp": signed(tu["difference"]["estimate"] * 100),
            f"{key}@miss@pct": pct(m["b"]["estimate"]),
            f"{key}@miss@pp": signed(m["difference"]["estimate"] * 100),
            f"{key}@miss@pplo": signed(m["difference"]["low"] * 100),
            f"{key}@miss@pphi": signed(m["difference"]["high"] * 100),
        }
        if "type_accuracy_severe" in e:
            ts, tn = e["type_accuracy_severe"], e["type_accuracy_non_severe"]
            ms, mn = e["damage_miss_severe"], e["damage_miss_non_severe"]
            out |= {
                f"{key}@typesev@pct": pct(ts["value"]),
                f"{key}@typesev@pp": signed(ts["difference"]["estimate"] * 100),
                f"{key}@typenonsev@pct": pct(tn["value"]),
                f"{key}@misssev@pct": pct(ms["b"]["estimate"]),
                f"{key}@misssev@count": f"{ms['count_b']:,}",
                f"{key}@missnonsev@pct": pct(mn["b"]["estimate"]),
                f"{key}@missnonsev@count": f"{mn['count_b']:,}",
            }
        for grade, g in e["damage_miss_by_grade"].items():
            out[f"{key}@miss@{grade}@pct"] = pct(g["b"]["estimate"])
    for sys_id, v in d.get("vs_e7_selection", {}).items():
        key = f"dmg@vssel@{sys_id}"
        ms, mn, ts = v["damage_miss_severe"], v["damage_miss_non_severe"], v["type_accuracy_severe"]
        out |= {
            f"{key}@extra@all": f"{v['extra_misses_total']:,}",
            f"{key}@extra@sev": f"{v['extra_misses_severe']:,}",
            f"{key}@extra@nonsev": f"{v['extra_misses_non_severe']:,}",
            f"{key}@nonsev@share@pct": pct(v["non_severe_share_of_extra_misses"]),
            f"{key}@misssev@pp": signed(ms["difference"]["estimate"] * 100),
            f"{key}@misssev@pplo": signed(ms["difference"]["low"] * 100),
            f"{key}@misssev@pphi": signed(ms["difference"]["high"] * 100),
            f"{key}@missnonsev@pp": signed(mn["difference"]["estimate"] * 100),
            f"{key}@missnonsev@pplo": signed(mn["difference"]["low"] * 100),
            f"{key}@missnonsev@pphi": signed(mn["difference"]["high"] * 100),
            f"{key}@typesev@pp": signed(ts["difference"]["estimate"] * 100),
            f"{key}@typesev@pplo": signed(ts["difference"]["low"] * 100),
            f"{key}@typesev@pphi": signed(ts["difference"]["high"] * 100),
        }


def error_redistribution_macros(report: dict[str, Any], out: dict[str, str]) -> None:
    er = report.get("error_redistribution") or {}
    if not er:
        return
    buckets = (
        ("severe_no_damage", "sevnd"),
        ("severe_other_undercall", "sevoth"),
        ("non_severe_no_damage", "nonnd"),
        ("undamaged_false_alarm", "fa"),
    )
    for sys_id, v in er.get("vs_e7_selection", {}).items():
        for field, short in buckets:
            b = v[field]
            key = f"err@{sys_id}@{short}"
            dc = int(b["delta_count"])
            out |= {
                f"{key}@a@count": f"{b['count_a']:,}",
                f"{key}@b@count": f"{b['count_b']:,}",
                f"{key}@delta@abs": f"{abs(dc):,}",
                f"{key}@delta@signed": f"${dc:+,}$" if dc != 0 else "$0$",
                f"{key}@a@pct": pct(b["a"]["estimate"]),
                f"{key}@b@pct": pct(b["b"]["estimate"]),
                f"{key}@pp": signed(b["difference"]["estimate"] * 100),
                f"{key}@ppabs": num(abs(b["difference"]["estimate"]) * 100, 1),
                f"{key}@pplo": signed(b["difference"]["low"] * 100),
                f"{key}@pphi": signed(b["difference"]["high"] * 100),
            }
    k21 = er.get("k2_to_k1") or {}
    for sys_id, v in k21.items():
        out |= {
            f"k21@{sys_id}@dmiss": f"{v['avoided_severe_undercalls']:,}",
            f"k21@{sys_id}@dfa": f"{v['extra_false_alarms']:,}",
            f"k21@{sys_id}@ratio": num(v["false_alarms_per_avoided_undercall"], 2),
        }
    if "E7" in k21 and "E14" in k21:
        r7 = k21["E7"]["false_alarms_per_avoided_undercall"]
        r14 = k21["E14"]["false_alarms_per_avoided_undercall"]
        if r7 > 0:
            out["k21@E14_vs_E7@relcut@pct"] = num((1.0 - r14 / r7) * 100, 0)


def offline_pool_macros(report: dict[str, Any], out: dict[str, str]) -> None:
    p = report.get("offline_pool") or {}
    if not p:
        return
    out |= {
        "pool@prompts": f"{p['prompts']:,}",
        "pool@prompts@undmg@pct": pct(p["prompts_undamaged_rate"]),
        "pool@rft@rows": f"{p['rft_rows']:,}",
        "pool@rft@undmg@pct": pct(p["rft_undamaged_rate"]),
        "pool@rft@exact_t@pct": pct(p["rft_exact_type_rate"]),
        "pool@rft@exact_td@pct": pct(p["rft_exact_type_degree_rate"]),
        "pool@dpo@pairs": f"{p['dpo_pairs']:,}",
        "pool@dpo@undmg@pct": pct(p["dpo_chosen_undamaged_rate"]),
    }


def two_sided(report: dict[str, Any], out: dict[str, str]) -> None:
    for system, e in report["two_sided"].items():
        t = e["test"]
        key = f"two@{system}"
        out |= {
            f"{key}@k": str(e["k"]),
            f"{key}@m": "--" if e["m"] is None else str(e["m"]),
            f"{key}@sur@pct": pct(t["severe_undercall_rate"]["value"]),
            f"{key}@fa@pct": pct(t["false_alarm_rate"]["value"]),
            f"{key}@type@pct": pct(t["type_accuracy"]["value"]),
            f"{key}@qwk": num(t["degree_qwk"]["value"], 3),
            f"{key}@typed@pct": pct(e["type_accuracy_damaged"]),
            f"{key}@typeu@pct": pct(e["type_accuracy_undamaged"]),
            f"{key}@fa@pp": signed(t["false_alarm_rate"]["difference"]["estimate"] * 100),
            f"{key}@fa@pplo": signed(t["false_alarm_rate"]["difference"]["low"] * 100),
            f"{key}@fa@pphi": signed(t["false_alarm_rate"]["difference"]["high"] * 100),
            f"{key}@sur@pp": signed(t["severe_undercall_rate"]["difference"]["estimate"] * 100),
        }
        out["two@ref@sur@pct"] = pct(t["severe_undercall_rate"]["e14_selection"])
        out["two@ref@fa@pct"] = pct(t["false_alarm_rate"]["e14_selection"])


def splits(report: dict[str, Any], out: dict[str, str]) -> None:
    metrics = {"type_accuracy": "type@pct", "degree_qwk": "qwk", "severe_undercall_rate": "sur@pct",
               "false_alarm_rate": "fa@pct"}  # fmt: skip
    for split, e in report["splits"].items():
        out[f"split@{split}@photos"] = f"{e['n']:,}"
        out[f"split@{split}@clusters"] = str(e["clusters"])
        for entry, v in e["systems"].items():
            for metric, suffix in metrics.items():
                value = v[metric]["estimate"]
                text = num(value, 2) if suffix == "qwk" else pct(value)
                out[f"split@{split}@{name(entry)}@{suffix}"] = text


def pmr_and_keep(decisions: dict[str, Any], rl_models: dict[str, Any], out: dict[str, str]) -> None:
    s = decisions["H8"]["e14_pmr_selection_described"]["severe_undercall_rate"]
    out |= {"pmr@sur@a@pct": pct(s["a"]), "pmr@sur@b@pct": pct(s["b"]),
            "pmr@sur@pp": signed(s["difference"]["estimate"] * 100),
            "pmr@sur@pplo": signed(s["difference"]["low"] * 100),
            "pmr@sur@pphi": signed(s["difference"]["high"] * 100)}  # fmt: skip
    alpha = float(rl_models["alpha"])
    rl, fallback = 0, 0
    for model in rl_models["models"]:
        for system, sel in model["selection"].items():
            if not (system.endswith("-RL") or system == "E14"):
                continue
            rl += 1
            keep = sel["keep_type"]
            within = [p for p in keep["calib_curve"] if p["severe_undercall_rate"] <= alpha]
            fallback += not within
    out |= {"keep@rl@count": str(rl), "keep@rl@fallback@count": str(fallback),
            "keep@alpha": num(alpha, 2)}  # fmt: skip


def e12_splits(report: dict[str, Any], out: dict[str, str]) -> None:
    metrics = {"type_accuracy": "type@pct", "type_macro_f1": "f1", "degree_qwk": "qwk",
               "severe_undercall_rate": "sur@pct", "false_alarm_rate": "fa@pct"}  # fmt: skip
    out["e12@k"] = str(report["k"])
    for split in ("temporal", "ood"):
        e = report[split]
        out[f"e12@{split}@photos"] = f"{e['photos']:,}"
        out[f"e12@{split}@within"] = "yes" if e["selection"]["sur_within_target"] else "no"
        for mode, short in (("greedy", "greedy"), ("selection", "sel")):
            for metric, suffix in metrics.items():
                value = e[mode][metric]["estimate"]
                text = pct(value) if suffix.endswith("@pct") else num(value, 2)
                out[f"e12@{split}@{short}@{suffix}"] = text
        for gain in ("qwk", "macro_f1", "sur_cut"):
            g = e[f"kept:{gain}"]
            out[f"e12@{split}@kept@{gain}@pct"] = pct(g["kept"])
            out[f"e12@{split}@kept@{gain}@p"] = num(g["p"], 3)


def main() -> None:
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    report = json.loads(source.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    section8(report, out)
    damage(report, out)
    offline_pool_macros(report, out)
    error_redistribution_macros(report, out)
    two_sided(report, out)
    splits(report, out)
    out |= {f"clusters@{k}": str(v) for k, v in report["clusters"].items()}
    if len(sys.argv) > 4:
        pmr_and_keep(json.loads(Path(sys.argv[3]).read_text(encoding="utf-8")),
                     json.loads(Path(sys.argv[4]).read_text(encoding="utf-8")), out)  # fmt: skip
    if len(sys.argv) > 5 and Path(sys.argv[5]).is_file():
        e12_splits(json.loads(Path(sys.argv[5]).read_text(encoding="utf-8")), out)
    lines = ["% Generated by scripts/make_review_macros.py from oes2027_review/review.json; do not edit.",
             "\\makeatletter"]  # fmt: skip
    for key, text in sorted(out.items()):
        group, rest = key.split("@", 1)
        lines.append(f"\\@namedef{{res@review@{group}@{rest}}}{{{text}}}")
    lines.append("\\makeatother")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(out)} macros to {target}")


if __name__ == "__main__":
    main()
