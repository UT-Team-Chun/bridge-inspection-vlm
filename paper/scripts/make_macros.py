"""LaTeX macros for the paper's numbers, from a progress report (``cgm_ml.eval.progress``).

    python3 docs/paper/paper_oes2027/scripts/make_macros.py \\
        docs/research/measurements/oes2027_progress/val/metrics.json val \\
        docs/paper/paper_oes2027/generated/results_val.tex

Every result in the paper is ``\\res{<split>}{<system>}{<key>}`` (defined in main.tex), so the
numbers follow the report and switching ``\\resplit`` from val to the test split swaps them all.
Keys of a system (its id in the progress config, e.g. ``E7`` or ``E14-300``):

- ``<metric>``: greedy estimate, 3 decimals (``type_accuracy``, ``type_macro_f1``, ``degree_qwk``,
  ``degree_within_one``, ``severe_undercall_rate``, ``false_alarm_rate``, ``rule_violation_rate``),
  with ``<metric>@lo`` / ``@hi`` (95% interval), ``@pct`` / ``@pctlo`` / ``@pcthi`` (percent);
- ``sel@<metric>`` and so on: the same at the selection's operating point, ``sel@k`` its k;
- ``fa_at_alpha`` (+ ``@lo``, ``@hi``, ``@pct``...): false alarms at SUR = alpha on the curve;
- ``diff@<metric>``, ``sel@diff@<metric>``, ``diff@fa_at_alpha``: paired differences against the
  group's baseline, signed in math mode, with ``@lo`` / ``@hi``, ``@pp`` (percentage points),
  ``@abs`` / ``@ppabs`` (unsigned, for "lowers ... by"),
  ``@p`` and, for metric differences, the ratio to the baseline (``@ratio``, ``@ratiolo/hi``);
- ``n``: photos. ``meta@alpha`` and ``meta@nboot`` describe the report.

The closed models at reasoning effort high (2026-10-21) also make a pseudo-system ``CLOSED``:
``<metric>@min`` / ``@max`` and ``<metric>@pct@min`` / ``@pct@max`` over the five, and the one with
the best type accuracy on the split as ``best@name`` with its values ``best@<metric>`` (and
``@pct``), so that a range or "the best of them" follows the split rather than being typed.

On the test split the hypothesis reports add three more pseudo-systems (``--hypotheses``, ``--h5``,
``--conformal``), so that the decisions are quoted from the analyses that made them:

- ``HYP`` from ``cgm_ml.eval.hypotheses`` (B = 10,000): ``H1@qwk`` / ``H1@f1`` (signed, ``@lo``,
  ``@hi``, ``@a``, ``@b``); ``H2@ratio`` (``@lo``, ``@hi``), ``H2@sur@a@pct`` / ``@b@pct`` and the
  non-inferiority terms ``H2@type`` / ``H2@qwk`` / ``H2@fa`` (``@pp``, ``@pplo``, ``@pphi`` or
  ``@lo``, ``@hi``; ``@margin``, ``@holds``); ``H3@<baseline>`` (``@pp``..., ``@a@pct``,
  ``@b@pct``); ``H4@greedy_sur`` and ``H4@fa_at_sur@unreachable@pct``; ``H6@<split>@<metric>@kept@pct``
  and ``H6@kept@pct@min``; ``H8@sur`` / ``H8@qwk``; ``sens@photos``, ``sens@H1@qwk``, ``sens@H2@ratio``;
  and ``<hypothesis>@passed`` (yes / no);
- ``H5`` from ``cgm_ml.eval.h5``: ``photos``, ``identical``, ``<judge>@<dimension>@rate`` (``@lo``,
  ``@hi``, ``@p``) for ``primary``, ``second`` and ``greedy``, and the facts' rates in percent;
- ``H7`` from ``cgm_ml.eval.conformal``: ``a<alpha in percent>@<system>@accepted@pct`` and
  ``@risk@pct`` (``@pctlo``, ``@pcthi``), e.g. ``a0.5@E14@accepted@pct``.

Two descriptive reports added after G4 (any split) make two more:

- ``CAL`` from ``cgm_ml.eval.calibration``: ``<split>@<system>@<metric>`` for ``ece_type``,
  ``brier_type``, ``ece_record``, ``brier_record``, ``aurc_type``, ``aurc_miss`` and the coverage
  at full agreement ``coverage@0`` (3 decimals, ``@lo``, ``@hi``, ``@pct``...), and the same under
  ``<split>@E14_minus_E7@...`` signed (``@pp``...); ``<split>@photos``;
- ``EFF`` from ``cgm_ml.eval.efficiency``: ``<row id>@<field>`` for each row with an ``id``
  (``gpu_hours``, ``kwh``, ``wh_per_1000_photos``, ``photos_per_s``, ``max_memory_gib``);
- ``SAME`` from ``cgm_ml.eval.same_answers``: ``<pair id>@label@pct`` (same type and grade),
  ``@text@pct`` (same answer) and ``@changed@pct`` (type or grade changed), in percent.

The checks of the change log of 2026-10-24 (``--rl-models``, ``cgm_ml.eval.rl_models``) make
``RLM``: for each RL system against its own SFT, ``<rl id>@<metric>`` (greedy, signed, ``@pp``...)
and ``<rl id>@fa_at_sur`` (``@pp``..., ``@a@pct``, ``@b@pct``, ``@unreachable@pct``, ``@decided``);
over the same 300-step GRPO on the four base models, ``range@<metric>@pp@min`` / ``@max`` and
``@ppabs@min`` / ``@max`` (and ``range@fa_at_sur@pphi@max``, the interval bound closest to 0);
for the selections against the same model's SFT greedy answers,
``sel@<system>@<keep_type|plain>@k``, ``@ratio`` (``@lo``, ``@hi``), ``@type`` / ``@qwk`` / ``@fa``
(signed, ``@pp``...) and ``@meets`` (H2's four conditions, yes / no), and the counts
``sel@rl@keep_type@meets@count`` (of ``sel@rl@count``) and ``sel@sft@meets@count``.
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any

CLOSED = {  # id in the progress config -> the name the paper uses
    "GPT61-high": "GPT-6.1 Sol",
    "ASTRA": "GPT-6 Astra",
    "OPUS": "Claude Opus 5.5",
    "FABLE": "Claude Fable 5.1",
    "ARGON": "Gemini 4 Argon",
}
METRICS = (
    "type_accuracy",
    "type_macro_f1",
    "family_accuracy",
    "degree_qwk",
    "degree_within_one",
    "severe_undercall_rate",
    "false_alarm_rate",
    "rule_violation_rate",
)


def _num(value: float, digits: int = 3) -> str:
    return "--" if value is None or math.isnan(value) else f"{value:.{digits}f}"


def _signed(value: float, digits: int = 3) -> str:
    if value is None or math.isnan(value):
        return "--"
    if round(value, digits) == 0:
        return f"${0:.{digits}f}$"  # no "-0.0"
    return f"${value:+.{digits}f}$"


def _interval(prefix: str, metric: dict[str, float]) -> dict[str, str]:
    out = {}
    for suffix, field in (("", "estimate"), ("@lo", "low"), ("@hi", "high")):
        value = metric.get(field, math.nan)
        out[prefix + suffix] = _num(value)
        out[prefix + ("@pct" if not suffix else f"@pct{suffix[1:]}")] = _num(100 * value, 1)
    return out


def _difference(prefix: str, entry: dict[str, Any]) -> dict[str, str]:
    d = entry["difference"]
    out = {}
    for suffix, field in (("", "estimate"), ("@lo", "low"), ("@hi", "high")):
        out[prefix + suffix] = _signed(d[field])
        out[prefix + ("@pp" if not suffix else f"@pp{suffix[1:]}")] = _signed(100 * d[field], 1)
    out[prefix + "@abs"] = _num(abs(d["estimate"]))  # for "lowers ... by X"
    out[prefix + "@ppabs"] = _num(abs(100 * d["estimate"]), 1)
    if "p_value" in entry:
        out[prefix + "@p"] = _num(entry["p_value"], 4)
    ratio = entry.get("ratio")
    if ratio:
        for suffix, field in (("@ratio", "estimate"), ("@ratiolo", "low"), ("@ratiohi", "high")):
            out[prefix + suffix] = _num(ratio[field], 2)
    return out


def macros(report: dict[str, Any]) -> dict[str, dict[str, str]]:
    """``{system id: {key: text}}`` for every system of the report."""
    out: dict[str, dict[str, str]] = {}
    for system in report["systems"]:
        keys: dict[str, str] = {"n": f"{system['n']:,}"}
        strict = system["greedy"].get("strict_format_rate")
        if strict is not None:
            keys["strict_format_rate@pct"] = _num(100 * strict, 1)
        for metric in METRICS:
            if isinstance(system["greedy"].get(metric), dict):
                keys |= _interval(metric, system["greedy"][metric])
        selection = system.get("selection")
        if selection:
            keys["sel@k"] = str(selection["k"])
            for metric in METRICS:
                if isinstance(selection["metrics"].get(metric), dict):
                    keys |= _interval(f"sel@{metric}", selection["metrics"][metric])
            keys |= _interval("fa_at_alpha", selection["fa_at_alpha"])
        paired = system.get("paired", {})
        for mode, prefix in (("greedy", "diff@"), ("selection", "sel@diff@")):
            for metric, entry in paired.get(mode, {}).items():
                keys |= _difference(prefix + metric, entry)
        if "fa_at_alpha" in paired:
            keys |= _difference("diff@fa_at_alpha", paired["fa_at_alpha"])
        out[system["id"]] = keys
    return out


def closed_macros(report: dict[str, Any]) -> dict[str, str]:
    """The ``CLOSED`` keys (empty unless every closed model is in the report)."""
    by_id = {s["id"]: s for s in report["systems"]}
    if not all(i in by_id for i in CLOSED):
        return {}
    keys: dict[str, str] = {"count": str(len(CLOSED))}
    for metric in METRICS:
        values = [by_id[i]["greedy"].get(metric, {}).get("estimate") for i in CLOSED]
        if any(v is None for v in values):
            continue
        keys[f"{metric}@min"], keys[f"{metric}@max"] = _num(min(values)), _num(max(values))
        keys[f"{metric}@pct@min"] = _num(100 * min(values), 1)
        keys[f"{metric}@pct@max"] = _num(100 * max(values), 1)
    best = max(CLOSED, key=lambda i: by_id[i]["greedy"]["type_accuracy"]["estimate"])
    keys["best@name"] = CLOSED[best]
    for metric in METRICS:
        if isinstance(by_id[best]["greedy"].get(metric), dict):
            keys |= _interval(f"best@{metric}", by_id[best]["greedy"][metric])
    strict = by_id[best]["greedy"].get("strict_format_rate")
    if strict is not None:
        keys["best@strict_format_rate@pct"] = _num(100 * strict, 1)
    return keys


def _estimate(prefix: str, value: dict[str, float], digits: int = 3) -> dict[str, str]:
    """A signed difference with its interval, and the same in percentage points."""
    out = {}
    for suffix, field in (("", "estimate"), ("@lo", "low"), ("@hi", "high")):
        out[prefix + suffix] = _signed(value[field], digits)
        out[prefix + ("@pp" if not suffix else f"@pp{suffix[1:]}")] = _signed(100 * value[field], 1)
    out[prefix + "@abs"] = _num(abs(value["estimate"]), digits)
    out[prefix + "@ppabs"] = _num(abs(100 * value["estimate"]), 1)
    return out


def _rate(prefix: str, value: dict[str, float]) -> dict[str, str]:
    out = {}
    for suffix, field in (("", "estimate"), ("@lo", "low"), ("@hi", "high")):
        out[prefix + suffix] = _num(value[field])
        out[prefix + ("@pct" if not suffix else f"@pct{suffix[1:]}")] = _num(100 * value[field], 1)
    return out


def _yes(flag: bool) -> str:
    return "yes" if flag else "no"


def hypothesis_macros(decisions: dict[str, Any]) -> dict[str, str]:
    """The ``HYP`` keys from the hypotheses report (``cgm_ml.eval.hypotheses``)."""
    keys: dict[str, str] = {}
    for test, name in (("degree_qwk", "qwk"), ("type_macro_f1", "f1")):
        entry = decisions["H1"][test]
        keys |= _estimate(f"H1@{name}", entry["difference"])
        keys[f"H1@{name}@a"], keys[f"H1@{name}@b"] = _num(entry["a"]), _num(entry["b"])
    sur = decisions["H2"]["sur"]
    keys["H2@sur@a@pct"], keys["H2@sur@b@pct"] = _num(100 * sur["a"], 1), _num(100 * sur["b"], 1)
    for suffix, field in (("", "estimate"), ("@lo", "low"), ("@hi", "high")):
        keys["H2@ratio" + suffix] = _num(sur["ratio"][field], 2)
    keys["H2@ratio@margin"] = _num(sur["margin"], 1)
    for test, name in (("type_accuracy", "type"), ("degree_qwk", "qwk"), ("false_alarm_rate", "fa")):
        entry = decisions["H2"]["non_inferiority"][test]
        keys |= _estimate(f"H2@{name}", entry["difference"])
        margin = entry.get("lower_bound_above", entry.get("upper_bound_below"))
        keys[f"H2@{name}@margin"] = _signed(margin, 2)
        keys[f"H2@{name}@margin@pp"] = _signed(100 * margin, 1)
        keys[f"H2@{name}@holds"] = _yes(entry["holds"])
    for comparison, entry in decisions["H3"].items():
        baseline = comparison.split("-", 1)[1]  # "E14-E7" -> "E7"
        keys |= _estimate(f"H3@{baseline}", entry["difference"])
        keys[f"H3@{baseline}@a@pct"] = _num(100 * entry["a"], 1)
        keys[f"H3@{baseline}@b@pct"] = _num(100 * entry["b"], 1)
        keys[f"H3@{baseline}@relcut@pct"] = _num(100 * (1 - entry["b"] / entry["a"]), 0)
    h4 = decisions["H4"]
    keys |= _estimate("H4@greedy_sur", h4["greedy_sur"]["difference"])
    keys["H4@greedy_sur@a@pct"] = _num(100 * h4["greedy_sur"]["a"], 1)
    keys["H4@greedy_sur@b@pct"] = _num(100 * h4["greedy_sur"]["b"], 1)
    keys |= _estimate("H4@fa_at_sur", h4["fa_at_sur"]["difference"])
    keys["H4@fa_at_sur@unreachable@pct"] = _num(100 * h4["fa_at_sur"]["unreachable_share"], 1)
    kept = []
    for test, entry in decisions["H6"].items():
        if "kept" not in entry:
            continue  # the all-years description
        split, metric = test.split(":")
        keys[f"H6@{split}@{metric}@kept@pct"] = _num(100 * entry["kept"], 0)
        keys[f"H6@{split}@photos"] = f"{entry['photos']:,}"
        kept.append(entry["kept"])
    keys["H6@kept@pct@min"] = _num(100 * min(kept), 0)
    for test in ("sur", "qwk"):
        keys |= _estimate(f"H8@{test}", decisions["H8"][test]["difference"])
    keys["H8@photos"] = f"{decisions['H8']['photos']:,}"
    sensitivity = decisions["sensitivity_near_duplicates"]
    keys["sens@photos"] = f"{sensitivity['photos']:,}"
    keys |= _estimate("sens@H1@qwk", sensitivity["H1"]["degree_qwk"]["difference"])
    keys["sens@H2@ratio"] = _num(sensitivity["H2"]["sur"]["ratio"]["estimate"], 2)
    passed: dict[str, bool] = {}
    for row in decisions["decisions"]["primary"] + decisions["decisions"]["secondary"]:
        if row["decided"]:
            ok = row["significant_in_its_direction"]
            passed[row["hypothesis"]] = passed.get(row["hypothesis"], True) and ok
    passed["H2"] = passed.get("H2", False) and all(
        e["holds"] for e in decisions["H2"]["non_inferiority"].values()
    )
    for hypothesis, ok in passed.items():
        keys[f"{hypothesis}@passed"] = _yes(ok)
    return keys


def h5_macros(h5: dict[str, Any]) -> dict[str, str]:
    """The ``H5`` keys from the judges' report (``cgm_ml.eval.h5``)."""
    keys = {"photos": f"{h5['photos']:,}", "e14_k": str(h5["e14_k"])}
    judges = list(h5["judges"].values())
    primary = next(j for j in judges if j.get("primary"))
    second = next(j for j in judges if not j.get("primary"))
    for role, judge in (("primary", primary), ("second", second), ("greedy", h5.get("greedy"))):
        if not judge:
            continue
        for dimension, entry in judge["dimensions"].items():
            keys |= _rate(f"{role}@{dimension}@rate", entry["win_rate"])
            keys[f"{role}@{dimension}@p"] = _num(entry["p_one_sided"], 3)
            keys[f"{role}@{dimension}@decided"] = f"{entry['E14'] + entry['E7']:,}"
        keys[f"{role}@identical"] = f"{judge['dimensions']['overall']['identical']:,}"
    for name in ("unsupported_type", "off_label"):
        entry = h5["facts"][name]
        keys[f"facts@{name}@E7@pct"] = _num(100 * entry["E7"], 1)
        keys[f"facts@{name}@E14@pct"] = _num(100 * entry["E14"], 1)
        keys |= _estimate(f"facts@{name}", entry["difference"])
    return keys


def conformal_macros(conformal: dict[str, Any]) -> dict[str, str]:
    """The ``H7`` keys from the conformal report (``cgm_ml.eval.conformal``)."""
    keys = {"alpha@pct": f"{100 * conformal['alpha']:g}"}
    for alpha, entry in conformal["by_alpha"].items():
        tag = f"a{100 * float(alpha):g}"
        for system, values in entry["evaluation"].items():
            if "accepted_share" not in values:
                continue  # the difference
            keys |= _rate(f"{tag}@{system}@accepted", values["accepted_share"])
            keys |= _rate(f"{tag}@{system}@risk", values["accepted_severe_miss_risk"])
    return keys


CALIBRATION_METRICS = (
    "ece_type", "brier_type", "ece_record", "brier_record", "aurc_type", "aurc_miss", "coverage@0",
)  # fmt: skip


def calibration_macros(calibration: dict[str, Any]) -> dict[str, str]:
    """The ``CAL`` keys from the calibration report (``cgm_ml.eval.calibration``)."""
    keys: dict[str, str] = {}
    for split, systems in calibration.items():
        if not isinstance(systems, dict) or "photos" not in systems:
            continue  # n_boot, provenance
        keys[f"{split}@photos"] = f"{systems['photos']:,}"
        for system, values in systems.items():
            if not isinstance(values, dict) or system == "grid":
                continue
            for metric in CALIBRATION_METRICS:
                if metric not in values:
                    continue
                prefix = f"{split}@{system}@{metric}"
                if system.endswith("_minus_E7"):
                    keys |= _estimate(prefix, values[metric])
                else:
                    keys |= _rate(prefix, values[metric])
    return keys


EFFICIENCY_FIELDS = (
    ("gpu_hours", 1), ("kwh", 1), ("wh_per_1000_photos", 1), ("photos_per_s", 2),
    ("max_memory_gib", 1),
)  # fmt: skip


def efficiency_macros(efficiency: dict[str, Any]) -> dict[str, str]:
    """The ``EFF`` keys from the efficiency report (``cgm_ml.eval.efficiency``)."""
    keys: dict[str, str] = {}
    for part in ("inference", "training"):
        for row in efficiency.get(part, []):
            if not row.get("id"):
                continue
            for field, digits in EFFICIENCY_FIELDS:
                if row.get(field) is not None:
                    keys[f"{row['id']}@{field}"] = f"{row[field]:,.{digits}f}"
    return keys


def same_macros(same: dict[str, Any]) -> dict[str, str]:
    """The ``SAME`` keys from the same-answers report (``cgm_ml.eval.same_answers``)."""
    keys: dict[str, str] = {}
    for pair, entry in same["pairs"].items():
        keys[f"{pair}@label@pct"] = _num(100 * entry["identical_label"], 1)
        keys[f"{pair}@text@pct"] = _num(100 * entry["identical_text"], 1)
        keys[f"{pair}@changed@pct"] = _num(100 * (1 - entry["identical_label"]), 1)
    return keys


RL_300 = ("E14-300", "G4-RL", "Q35-RL", "LJ-RL")  # the same 300-step GRPO on each base model
H2_TERMS = (("type_accuracy", "type"), ("degree_qwk", "qwk"), ("false_alarm_rate", "fa"))


def rl_models_macros(report: dict[str, Any]) -> dict[str, str]:
    """The ``RLM`` keys from the per-model RL report (``cgm_ml.eval.rl_models``)."""
    keys: dict[str, str] = {}
    ranges: dict[str, list[float]] = {}
    for model in report["models"]:
        for rl in model["rl"]:
            sid = rl["system"]
            entries = {**{m: e["difference"] for m, e in rl["greedy"].items()},
                       "fa_at_sur": rl["fa_at_sur"]["difference"]}  # fmt: skip
            for metric, difference in entries.items():
                keys |= _estimate(f"{sid}@{metric}", difference)
                if sid in RL_300:
                    ranges.setdefault(metric, []).append(difference["estimate"])
            f = rl["fa_at_sur"]
            keys[f"{sid}@fa_at_sur@a@pct"] = _num(100 * f["a"], 1)
            keys[f"{sid}@fa_at_sur@b@pct"] = _num(100 * f["b"], 1)
            keys[f"{sid}@fa_at_sur@unreachable@pct"] = _num(100 * f["unreachable_share"], 1)
            keys[f"{sid}@fa_at_sur@decided"] = _yes(f["decided"])
            if sid in RL_300:
                ranges.setdefault("fa_at_sur@high", []).append(f["difference"]["high"])
        for system, rules in model["selection"].items():
            for rule in ("keep_type", "plain"):
                if rule not in rules:
                    continue
                test, prefix = rules[rule]["test"], f"sel@{system}@{rule}"
                keys[f"{prefix}@k"] = str(rules[rule]["k"])
                for suffix, field in (("", "estimate"), ("@lo", "low"), ("@hi", "high")):
                    keys[f"{prefix}@ratio{suffix}"] = _num(test["sur"]["ratio"][field], 2)
                for metric, name in H2_TERMS:
                    keys |= _estimate(f"{prefix}@{name}",
                                      test["non_inferiority"][metric]["difference"])  # fmt: skip
                keys[f"{prefix}@meets"] = _yes(test["meets_h2_conditions"])
    for metric, values in ranges.items():
        if metric == "fa_at_sur@high":
            keys["range@fa_at_sur@pphi@max"] = _signed(100 * max(values), 1)
            continue
        keys[f"range@{metric}@pp@min"] = _signed(100 * min(values), 1)
        keys[f"range@{metric}@pp@max"] = _signed(100 * max(values), 1)
        absolute = [abs(100 * v) for v in values]
        keys[f"range@{metric}@ppabs@min"] = _num(min(absolute), 1)
        keys[f"range@{metric}@ppabs@max"] = _num(max(absolute), 1)
    selections = [(system, rules) for m in report["models"] for system, rules in m["selection"].items()]
    sft = {m["sft"] for m in report["models"]}
    keys["sel@rl@count"] = str(sum(system not in sft for system, _ in selections))
    keys["sel@rl@keep_type@meets@count"] = str(sum(
        rules["keep_type"]["test"]["meets_h2_conditions"]
        for system, rules in selections if system not in sft))  # fmt: skip
    keys["sel@sft@meets@count"] = str(sum(
        rules[rule]["test"]["meets_h2_conditions"]
        for system, rules in selections if system in sft for rule in ("keep_type", "plain")
        if rule in rules))  # fmt: skip
    return keys


def render(report: dict[str, Any], split: str, extra: dict[str, dict[str, str]] | None = None) -> str:
    lines = [
        f"% Generated by scripts/make_macros.py from the progress report ({split}); do not edit.",
        f"% {report.get('provenance', '')}",
        "\\makeatletter",
        f"\\@namedef{{res@{split}@meta@alpha}}{{{report['alpha']}}}",
        f"\\@namedef{{res@{split}@meta@nboot}}{{{report['n_boot']:,}}}",
    ]
    systems = {**macros(report), "CLOSED": closed_macros(report), **(extra or {})}
    for system, keys in systems.items():
        for key, text in keys.items():
            lines.append(f"\\@namedef{{res@{split}@{system}@{key}}}{{{text}}}")
    lines.append("\\makeatother")
    return "\n".join(lines) + "\n"


def _load(path: Path | None) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("metrics", type=Path, help="the progress report's metrics.json")
    parser.add_argument("split")
    parser.add_argument("out", type=Path)
    parser.add_argument("--hypotheses", type=Path, help="decisions.json (cgm_ml.eval.hypotheses)")
    parser.add_argument("--h5", type=Path, help="h5.json (cgm_ml.eval.h5)")
    parser.add_argument("--conformal", type=Path, help="conformal.json (cgm_ml.eval.conformal)")
    parser.add_argument("--calibration", type=Path, help="calibration.json (cgm_ml.eval.calibration)")
    parser.add_argument("--efficiency", type=Path, help="efficiency.json (cgm_ml.eval.efficiency)")
    parser.add_argument("--same", type=Path, help="same_answers.json (cgm_ml.eval.same_answers)")
    parser.add_argument("--rl-models", type=Path, help="rl_models.json (cgm_ml.eval.rl_models)")
    args = parser.parse_args()
    report = _load(args.metrics)
    extra: dict[str, dict[str, str]] = {}
    if args.hypotheses:
        extra["HYP"] = hypothesis_macros(_load(args.hypotheses))
    if args.h5:
        extra["H5"] = h5_macros(_load(args.h5))
    if args.conformal:
        extra["H7"] = conformal_macros(_load(args.conformal))
    if args.calibration:
        extra["CAL"] = calibration_macros(_load(args.calibration))
    if args.efficiency:
        extra["EFF"] = efficiency_macros(_load(args.efficiency))
    if args.same:
        extra["SAME"] = same_macros(_load(args.same))
    if args.rl_models:
        extra["RLM"] = rl_models_macros(_load(args.rl_models))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(report, args.split, extra), encoding="utf-8")
    count = sum(len(k) for k in macros(report).values()) + sum(len(k) for k in extra.values())
    print(f"wrote {args.out} ({count} values)")


if __name__ == "__main__":
    main()
