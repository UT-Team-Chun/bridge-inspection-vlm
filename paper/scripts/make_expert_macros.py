"""Macros for the expert rating study (cgm_ml.expert.analysis's analysis.json).

    python3 scripts/make_expert_macros.py ../../research/measurements/oes2027_expert/analysis.json \
        generated/expert.tex [../../research/measurements/oes2027_expert/rft_overlap.json]

Every number is \\res{expert}{<group>}{<key>} (numbers.tex: \\EX{<group>}{<key>}). Pair names such as
"E7 vs E14" become "E7-vs-E14".

- ``pair``: ``<pair>@items``, ``@judgments``, ``@ties``, ``@wins@<system>``, ``@rate`` (the second
  system's win rate, ``@lo``, ``@hi``; ``@pct`` versions), ``@first``, ``@second``.
- ``bt``: ``<system>@est`` (``@lo``, ``@hi``), ``order`` (systems, strongest first), ``judgments``.
- ``raters``: ``alpha`` (nominal, preferences), ``agreement@pct``, ``alpha_usability`` (ordinal),
  ``intra@pref@pct``, ``intra@use@pct``, ``attention@pct``, ``items``.
- ``use``: ``<system>@accept@pct``, ``@revise@pct``, ``@reject@pct``, ``@usable@pct`` (accept plus
  revise), ``@rated``.
- ``auto`` (when the report has them): ``tau@<metric>`` (``@lo``, ``@hi``, ``@share1@pct``: the
  replicates with tau 1), ``judge@agree@pct``, ``judge@kappa``, ``judge@judgments``.
- ``rows``: ``returned``, ``complete``, ``unanswered``.
- ``manifest`` and ``rft`` (from the optional third argument, scripts/make_expert_overlap.py's
  rft_overlap.json): ``manifest@sample`` (eval-core's test-ID photographs), ``@candidates``,
  ``@skip@E7-vs-inspector``, ``@skip@E7-vs-E14``, ``@main``, ``@overlap``, ``@duplicate``,
  ``@attention``; ``rft@record@either@count``, ``rft@record@either@pct``, ``rft@record@E7@pct``,
  ``rft@record@E14@pct``, ``rft@typegrade@either@pct`` (over the sample),
  ``rft@main@shown@count``, ``rft@main@shown@pct``.
- ``loso`` (the overlap report's ``loso_calibration``): ``test_sites`` (the in-distribution test's
  site units), ``<system>@same_sites`` (units whose leave-one-site-out k equals the reported one),
  ``<system>@max_pp`` and ``max_pp_main`` (the largest change in test SUR, false alarms or type
  accuracy, for one system and over E7, E12 and E14; percentage points rounded up to one decimal,
  so that "at most" never understates).
"""

import json
import math
import sys
from pathlib import Path
from typing import Any


def num(value: Any, digits: int = 2) -> str:  # noqa: ANN401 - JSON values
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "--"
    return f"{float(value):.{digits}f}"


def pct(value: Any) -> str:  # noqa: ANN401
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "--"
    return f"{float(value) * 100:.1f}"


DISPLAY_NAMES = {
    "inspector": "the inspector's record",
    "E7": "SFT",
    "E14": "RL with selection",
    "E1": "the zero-shot model",
}


def key(name: str) -> str:
    return name.replace(" ", "-")


def display_order(order: list[str]) -> str:
    return " $>$ ".join(DISPLAY_NAMES.get(s, s) for s in order)


def interval(prefix: str, q: dict[str, Any], out: dict[str, str], digits: int = 2) -> None:
    out[prefix] = num(q.get("estimate"), digits)
    out[f"{prefix}@lo"] = num(q.get("low"), digits)
    out[f"{prefix}@hi"] = num(q.get("high"), digits)
    out[f"{prefix}@pct"] = pct(q.get("estimate"))
    out[f"{prefix}@pctlo"] = pct(q.get("low"))
    out[f"{prefix}@pcthi"] = pct(q.get("high"))


def macros(report: dict[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    rows = report.get("rows", {})
    out |= {f"rows@{k}": str(rows.get(k, "--")) for k in ("returned", "complete", "unanswered")}
    for name, p in report.get("pairs", {}).items():
        k = f"pair@{key(name)}"
        out |= {f"{k}@items": str(p["items"]), f"{k}@judgments": str(p["judgments"]),
                f"{k}@ties": str(p["ties"]), f"{k}@first": p["first"], f"{k}@second": p["second"]}  # fmt: skip
        for system, wins in p["wins"].items():
            out[f"{k}@wins@{key(system)}"] = str(wins)
        interval(f"{k}@rate", p["second_win_rate"], out)
    bt = report.get("bradley_terry", {})
    for system, q in bt.get("strengths", {}).items():
        interval(f"bt@{key(system)}@est", q, out)
    out["bt@order"] = display_order(bt.get("order", []))
    out["bt@judgments"] = str(bt.get("judgments", "--"))
    sens = report.get("sensitivity", {})
    for sname, sblock in sens.items():
        sk = key(sname.replace("_", "-"))
        out[f"sens@{sk}@left_out"] = str(sblock.get("left_out", "--"))
        if "bradley_terry" in sblock:
            out[f"sens@{sk}@order"] = display_order(sblock["bradley_terry"].get("order", []))
        for pname, p in sblock.get("pairs", {}).items():
            interval(f"sens@{sk}@{key(pname)}@rate", p["second_win_rate"], out)
    inter = report.get("raters", {}).get("inter", {})
    intra = report.get("raters", {}).get("intra", {})
    attention = report.get("raters", {}).get("attention", {})
    out |= {
        "raters@items": str(inter.get("items", "--")),
        "raters@alpha": num(inter.get("preference", {}).get("alpha_nominal")),
        "raters@agreement@pct": pct(inter.get("preference", {}).get("agreement")),
        "raters@alpha_usability": num(inter.get("usability", {}).get("alpha_ordinal")),
        "raters@intra@pref@pct": pct(intra.get("same_preference")),
        "raters@intra@use@pct": pct(intra.get("same_usability")),
        "raters@attention@pct": pct(attention.get("pass_rate")),
    }
    for system, u in report.get("usability", {}).items():
        k = f"use@{key(system)}"
        out[f"{k}@rated"] = str(u["rated"])
        for level in ("accept", "revise", "reject"):
            out[f"{k}@{level}@pct"] = pct(u["shares"].get(level))
        usable = (u["shares"].get("accept", 0.0) or 0.0) + (u["shares"].get("revise", 0.0) or 0.0)
        out[f"{k}@usable@pct"] = pct(usable)
    automatic = report.get("automatic", {})
    for metric, t in automatic.get("kendall", {}).items():
        k = f"auto@tau@{key(metric)}"
        out[k] = num(t.get("tau"))
        if isinstance(t.get("replicates"), dict):
            out[f"{k}@lo"] = num(t["replicates"].get("low"))
            out[f"{k}@hi"] = num(t["replicates"].get("high"))
        out[f"{k}@share1@pct"] = pct(t.get("share_tau_1"))
    judge = automatic.get("judge")
    if isinstance(judge, dict) and "agreement" in judge:
        out["auto@judge@agree@pct"] = pct(judge["agreement"])
        out["auto@judge@kappa"] = num(judge.get("kappa"))
        out["auto@judge@judgments"] = str(judge.get("judgments", "--"))
    return out


def overlap_macros(report: dict[str, Any]) -> dict[str, str]:
    """The study's counts and RFT's coverage (make_expert_overlap.py)."""
    m, r = report["manifest"], report["rft_selection"]
    out = {
        "manifest@sample": f"{r['eval_core_rows']:,}",
        "manifest@candidates": f"{m['candidates']:,}",
        "manifest@skip@E7-vs-inspector": f"{m['identical_E7_inspector']:,}",
        "manifest@skip@E7-vs-E14": f"{m['identical_E7_E14']:,}",
        "manifest@same@E7-vs-E14@pct": pct(m.get("identical_E7_E14_share")),
        "manifest@diff@E7-vs-E14@pct": pct(m.get("diff_E7_E14_share")),
        "manifest@main": str(m["main"]),
        "manifest@overlap": str(m["overlap"]),
        "manifest@duplicate": str(m["duplicate"]),
        "manifest@attention": str(m["attention"]),
        "rft@record@either@count": f"{r['exact_record_E7_or_E14']['count']:,}",
        "rft@record@either@pct": pct(r["exact_record_E7_or_E14"]["share"]),
        "rft@record@E7@pct": pct(r["exact_record_E7"]["share"]),
        "rft@record@E14@pct": pct(r["exact_record_E14"]["share"]),
        "rft@typegrade@either@pct": pct(r["type_grade_E7_or_E14"]["share"]),
        "rft@main@shown@count": str(r["rated_main_shown"]["count"]),
        "rft@main@shown@pct": pct(r["rated_main_shown"]["share"]),
    }
    for pname, sys_map in report.get("paired_usability", {}).items():
        pk = key(pname)
        for sys_name, u in sys_map.items():
            sk = key(sys_name)
            for level in ("accept", "revise", "reject", "usable"):
                out[f"pairuse@{pk}@{sk}@{level}@pct"] = pct(u.get(level))
    loso = report.get("loso_calibration")
    if loso:
        out["loso@test_sites"] = str(loso["test_sites"])
        for system, s in loso["systems"].items():
            out[f"loso@{system}@same_sites"] = str(s["same_sites"])
            out[f"loso@{system}@max_pp"] = ceil1(s["max_abs_pp"])
        out["loso@max_pp_main"] = ceil1(loso["max_abs_pp_E7_E12_E14"])
    return out


def ceil1(value: float) -> str:
    """Percentage points rounded up to one decimal (an upper bound must not understate)."""
    return f"{math.ceil(round(float(value) * 10, 6)) / 10:.1f}"


def main() -> None:
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    out = macros(json.loads(source.read_text(encoding="utf-8")))
    if len(sys.argv) > 3 and Path(sys.argv[3]).exists():  # noqa: PLR2004 - the optional overlap
        out |= overlap_macros(json.loads(Path(sys.argv[3]).read_text(encoding="utf-8")))
    lines = ["% Generated by scripts/make_expert_macros.py from the expert analysis; do not edit.",
             "\\makeatletter"]  # fmt: skip
    for k, text in sorted(out.items()):
        group, rest = k.split("@", 1)
        lines.append(f"\\@namedef{{res@expert@{group}@{rest}}}{{{text}}}")
    lines.append("\\makeatother")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(out)} macros to {target}")


if __name__ == "__main__":
    main()
