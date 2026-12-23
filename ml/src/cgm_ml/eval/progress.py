"""How the systems compare on one split: a table and figures to re-run as new runs land.

    cd ml && PYTHONPATH=src:../alg uv run --group report \\
        python -m cgm_ml.eval.progress --config configs/progress_val.yaml \\
        --out ../docs/research/measurements/oes2027_progress/val

The config (``configs/progress_val.yaml``) lists the systems with their greedy outputs and, when
sampled, their N answers per photo. For each system the report gives:

- the greedy metrics with cluster-bootstrap 95% intervals (``score.aggregate``);
- for a sampled system, the selection curve (``sample_select``, rule v2, k = N + 1 .. 1), its
  operating point (the k in the config, else the largest k whose SUR on these photos is at most
  ``alpha``) with intervals, and the false-alarm rate at SUR = ``alpha`` read off the curve, with
  its interval (``matched``);
- against the group's ``baselines`` system (e.g. E7, greedy): paired differences on the same photos
  (``compare.compare``, ``matched.compare_at_sur``). The intervals of each system alone overlap
  even where these paired differences are clear, so read differences from this table;
- with ``stages`` (the same training stages on several base models: zero-shot, SFT, SFT+RL), the
  value at each stage and the effect of each step, the later stage against the earlier one on the
  same photos (greedy against greedy, and the false alarms at SUR = ``alpha`` between the two
  selection curves when both have samples), drawn in ``stage_values.png`` and ``stage_effects.png``.

Choosing k on the photos it is reported on flatters the selection slightly; the pre-registered k
comes from calib (§4.1), so give ``k:`` once calib has chosen it. A system in another setting (PMR)
is scored on its own rows, and ``restrict_to: PMR`` scores a PM system on the same photos. Writes
``table.md``, ``metrics.json``, one PNG per entry of ``figures`` (metrics along the listed
systems) and ``selection_curves.png``. Test outputs stay sealed until G4 (pre-registration §7):
point the config at val or calib outputs only.
"""

import argparse
import dataclasses
import datetime
import json
import math
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from cgm_ml.eval.compare import compare
from cgm_ml.eval.matched import (
    CurveCounts,
    compare_at_sur,
    curve_counts,
    fa_at_sur_interval,
    rates,
)
from cgm_ml.eval.sample_select import choose_k, read_samples, selections
from cgm_ml.eval.score import aggregate, read_outputs, score_rows

# (key in score.aggregate, table header, figure title)
GREEDY_COLUMNS = (
    ("type_accuracy", "種類の正答率", "Damage-type accuracy"),
    ("type_macro_f1", "種類 macro-F1", "Damage-type macro-F1"),
    ("degree_qwk", "程度 QWK", "Grade agreement (QWK)"),
    ("degree_within_one", "±1 段", "Grade within one"),
    ("severe_undercall_rate", "SUR（重大な見逃し）", "Severe under-call rate (SUR)"),
    ("false_alarm_rate", "誤警報", "False alarms on undamaged photos"),
    ("rule_violation_rate", "要領違反", "Manual-rule violations"),
)
SELECTION_COLUMNS = ("severe_undercall_rate", "false_alarm_rate", "type_accuracy", "degree_qwk")
FIGURE_PANELS = (
    "type_accuracy",
    "type_macro_f1",
    "degree_qwk",
    "severe_undercall_rate",
    "false_alarm_rate",
    "fa_at_alpha",
)
# A bar figure compares systems side by side on their greedy answers (zero-shot models have no
# 8 samples, so manual-rule violations take the selection panel's place).
BAR_PANELS = (
    "type_accuracy",
    "type_macro_f1",
    "degree_qwk",
    "severe_undercall_rate",
    "false_alarm_rate",
    "rule_violation_rate",
)
FIGURE_KINDS = ("lines", "bars", "dots")
# A dot figure has one colour per group (block), in order, and Japanese labels as in table.md: the
# first of these fonts that is installed draws them.
DOT_COLORS = ("0.45", "C4", "C0", "C1", "C2", "C3")
JAPANESE_FONTS = ("Hiragino Sans", "Hiragino Kaku Gothic Pro", "Noto Sans CJK JP", "IPAexGothic")
LOWER_IS_BETTER = {
    "severe_undercall_rate",
    "false_alarm_rate",
    "rule_violation_rate",
    "fa_at_alpha",
}
DIFF_COLUMNS = (
    ("type_accuracy", "種類の正答率"),
    ("degree_qwk", "程度 QWK"),
    ("severe_undercall_rate", "SUR（重大な見逃し）"),
    ("false_alarm_rate", "誤警報"),
)
STAGE_COLUMNS = (
    ("type_accuracy", "種類の正答率"),
    ("type_macro_f1", "種類 macro-F1"),
    ("degree_qwk", "程度 QWK"),
    ("severe_undercall_rate", "SUR（重大な見逃し）"),
    ("false_alarm_rate", "誤警報"),
)
STAGE_PANELS = (*(key for key, _ in STAGE_COLUMNS), "fa_at_alpha")
STAGE_COLORS = ("0.6", "C0", "C1", "C2", "C4")


@dataclass(frozen=True)
class System:
    """One row of the report."""

    id: str
    label: str
    outputs: Path
    samples: Path | None = None
    setting: str = "PM"
    restrict_to: str | None = None
    k: int | None = None
    group: str = "main"


@dataclass(frozen=True)
class Figure:
    """Metrics along ``x`` (system ids, in order), with other systems as reference lines.

    ``kind: lines`` (default) joins the systems as stages (zero-shot, SFT, RL steps) and adds the
    8-sample selection; ``kind: bars`` sets them side by side, greedy only (e.g. base models);
    ``kind: dots`` lists many systems top to bottom, a block per group, with the selection beside
    the greedy value (e.g. every system before training, after SFT and after RL).
    """

    name: str
    title: str
    x: list[str]
    references: list[str] = field(default_factory=list)
    kind: str = "lines"


@dataclass(frozen=True)
class StageRow:
    """One base model: its system at each stage (None where that stage has no run)."""

    label: str
    systems: list[str | None]


@dataclass(frozen=True)
class Stages:
    """The same training stages on several base models (e.g. zero-shot, SFT, SFT+RL).

    ``effects`` names each step (``names[i - 1]`` to ``names[i]``). A step's effect is the later
    stage against the earlier one on the same photos: greedy against greedy, and the false alarms at
    SUR = alpha between the two selection curves when both stages have samples. ``references``
    (e.g. a closed model) are drawn as lines; ``note`` goes under the tables (why a stage is empty).
    """

    names: list[str]
    effects: list[str]
    rows: list[StageRow]
    references: list[str] = field(default_factory=list)
    note: str = ""


@dataclass(frozen=True)
class Config:
    """What to compare, and how the figures are laid out."""

    title: str
    items: dict[str, Path]
    systems: list[System]
    alpha: float = 0.15
    n_boot: int = 2000
    figures: list[Figure] = field(default_factory=list)
    curves: list[str] = field(default_factory=list)
    groups: dict[str, str] = field(default_factory=dict)
    baselines: dict[str, str] = field(default_factory=dict)
    stages: Stages | None = None


@dataclass
class Scored:
    """What a system's paired comparisons need (kept in memory, not written)."""

    items: list[dict[str, Any]]
    greedy: dict[str, str]
    chosen: dict[str, str] | None = None
    counts: CurveCounts | None = None


def load_config(path: Path) -> Config:
    """Read the YAML config; paths are relative to its ``root`` (itself relative to the file)."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = (path.parent / raw.get("root", ".")).resolve()
    systems = []
    for entry in raw["systems"]:
        entry = dict(entry)
        entry["outputs"] = root / entry["outputs"]
        if entry.get("samples"):
            entry["samples"] = root / entry["samples"]
        systems.append(System(**entry))
    ids = [s.id for s in systems]
    if len(set(ids)) != len(ids):
        msg = f"duplicate system ids in {path}"
        raise ValueError(msg)
    figures = [Figure(**entry) for entry in raw.get("figures", [])]
    for figure in figures:
        if figure.kind not in FIGURE_KINDS:
            msg = f"figure {figure.name}: kind {figure.kind!r} is not one of {FIGURE_KINDS}"
            raise ValueError(msg)
    named = [i for f in figures for i in f.x + f.references] + list(raw.get("curves", []))
    named += list(raw.get("baselines", {}).values())
    stages = _load_stages(raw["stages"]) if raw.get("stages") else None
    if stages is not None:
        named += [i for row in stages.rows for i in row.systems if i is not None]
        named += stages.references
    unknown = set(named) - set(ids)
    if unknown:
        msg = f"unknown system ids in {path}: {sorted(unknown)}"
        raise ValueError(msg)
    return Config(
        title=raw["title"],
        items={name: root / rel for name, rel in raw["items"].items()},
        systems=systems,
        alpha=float(raw.get("alpha", 0.15)),
        n_boot=int(raw.get("n_boot", 2000)),
        figures=figures,
        curves=list(raw.get("curves", [])),
        groups=dict(raw.get("groups", {})),
        baselines=dict(raw.get("baselines", {})),
        stages=stages,
    )


def _load_stages(raw: Mapping[str, Any]) -> Stages:
    stages = Stages(
        names=list(raw["names"]),
        effects=list(raw["effects"]),
        rows=[StageRow(label=r["label"], systems=list(r["systems"])) for r in raw["rows"]],
        references=list(raw.get("references", [])),
        note=str(raw.get("note", "")),
    )
    if len(stages.effects) != len(stages.names) - 1:
        msg = f"stages: {len(stages.names)} stages need {len(stages.names) - 1} effects"
        raise ValueError(msg)
    for row in stages.rows:
        if len(row.systems) != len(stages.names):
            msg = f"stages row {row.label}: {len(row.systems)} systems for {len(stages.names)} stages"
            raise ValueError(msg)
    return stages


def _read_rows(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def evaluate(
    system: System, items_by_setting: Mapping[str, list[dict[str, Any]]], alpha: float, n_boot: int
) -> tuple[dict[str, Any], Scored]:
    """Greedy metrics, and for a sampled system its selection curve and operating point."""
    items = items_by_setting[system.setting]
    if system.restrict_to:
        keep = {str(row["id"]) for row in items_by_setting[system.restrict_to]}
        items = [row for row in items if str(row["id"]) in keep]
    greedy = read_outputs(system.outputs)
    result: dict[str, Any] = {
        "id": system.id,
        "label": system.label,
        "group": system.group,
        "setting": system.setting,
        "n": len(items),
        "greedy": aggregate(score_rows(items, greedy), n_boot=n_boot),
    }
    scored = Scored(items=items, greedy=greedy)
    if system.samples is None:
        return result, scored
    samples = read_samples(system.samples)
    clusters = sorted({str(i.get("meta", {}).get("cluster", i["id"])) for i in items})
    counts = curve_counts(items, greedy, samples, clusters)
    sur, fa = rates(counts, np.ones((1, len(clusters)), dtype=np.int64))
    curve = [
        {"k": k, "severe_undercall_rate": float(s), "false_alarm_rate": float(f)}
        for k, s, f in zip(counts.ks, sur[0], fa[0], strict=True)
    ]
    k = system.k if system.k is not None else choose_k(curve, alpha)
    chosen = selections(items, greedy, samples, k)
    result["selection"] = {
        "k": k,
        "k_source": "config" if system.k is not None else f"largest k with SUR <= {alpha}",
        "metrics": aggregate(score_rows(items, chosen), n_boot=n_boot),
        "curve": curve,
        "fa_at_alpha": fa_at_sur_interval(counts, alpha, n_boot=n_boot),
    }
    scored.chosen, scored.counts = chosen, counts
    return result, scored


def paired(
    base: Scored,
    other: Scored,
    alpha: float,
    n_boot: int,
    *,
    itself: bool = False,
    columns: Sequence[tuple[str, str]] = DIFF_COLUMNS,
    selection: bool = True,
) -> dict[str, Any]:
    """``other`` against ``base``'s greedy answers on the same photos (and curves, if sampled).

    With ``itself`` (``other`` is ``base``) only the selection is compared, with the greedy answers.
    ``selection=False`` leaves out ``other``'s selected answers (a step between stages compares
    greedy with greedy, and the curves).
    """
    same = [str(i["id"]) for i in base.items] == [str(i["id"]) for i in other.items]
    if not same:
        msg = "paired comparisons need the same photos in the same order"
        raise ValueError(msg)

    def diff(outputs: Mapping[str, str]) -> dict[str, Any]:  # noqa: E306
        result = compare(base.items, base.greedy, outputs, items_b=other.items, n_boot=n_boot)
        return {key: result[key] for key, _ in columns}

    out: dict[str, Any] = {} if itself else {"greedy": diff(other.greedy)}
    if selection and other.chosen is not None:
        out["selection"] = diff(other.chosen)
    if other.counts is not None and base.counts is not None and not itself:
        out["fa_at_alpha"] = compare_at_sur(base.counts, other.counts, alpha, n_boot=n_boot)
    return out


def stage_effects(
    stages: Stages, cache: Mapping[str, Scored], alpha: float, n_boot: int
) -> dict[str, Any]:
    """Each row's steps: the later stage against the earlier one (None where a stage is empty)."""
    rows = []
    for row in stages.rows:
        steps: list[dict[str, Any] | None] = []
        for i, effect in enumerate(stages.effects, start=1):
            before, after = row.systems[i - 1], row.systems[i]
            if before is None or after is None:
                steps.append(None)
                continue
            p = paired(cache[before], cache[after], alpha, n_boot, columns=STAGE_COLUMNS,
                       selection=False)  # fmt: skip
            steps.append({"effect": effect, "from": before, "to": after, **p})
        rows.append({"label": row.label, "systems": list(row.systems), "steps": steps})
    return {"names": list(stages.names), "effects": list(stages.effects), "rows": rows}


def _cell(metric: Mapping[str, float] | None) -> str:
    if metric is None or metric.get("estimate") is None or math.isnan(metric["estimate"]):
        return "—"
    return f"{metric['estimate']:.3f} ({metric['low']:.2f}–{metric['high']:.2f})"


def _point(value: float | None) -> str:
    return "—" if value is None or math.isnan(value) else f"{value:.3f}"


def render_table(
    config: Config,
    results: Sequence[Mapping[str, Any]],
    provenance: str,
    stage_report: Mapping[str, Any] | None = None,
) -> str:
    """Markdown: the stages first (with ``stages``), then per group greedy metrics and selection."""
    lines = [
        f"# {config.title}",
        "",
        f"> {provenance}",
        f"> 括弧は現場単位の cluster bootstrap の 95% 区間（B = {config.n_boot:,}）。"
        "SUR は重大な損傷の写真のうち見逃した割合、誤警報は損傷なしの写真で損傷ありと言った割合。",
        "",
    ]
    if config.stages is not None and stage_report is not None:
        lines += _stage_tables(config, {r["id"]: r for r in results}, stage_report)
    for group in dict.fromkeys(r["group"] for r in results):
        rows = [r for r in results if r["group"] == group]
        n_photos = "・".join(f"{n:,}" for n in sorted({r["n"] for r in rows}))
        lines += [
            f"## {config.groups.get(group, group)}（{n_photos} 枚）",
            "",
            "### 1 本で答える（貪欲法）",
            "",
            "| 系 | "
            + " | ".join(header for _, header, _ in GREEDY_COLUMNS)
            + " | 書式（厳密） |",
            "|---|" + "---|" * (len(GREEDY_COLUMNS) + 1),
        ]
        for r in rows:
            g = r["greedy"]
            cells = [_cell(g.get(key)) for key, _, _ in GREEDY_COLUMNS]
            fmt = _point(g["strict_format_rate"])
            lines.append(f"| {r['label']} | " + " | ".join(cells) + f" | {fmt} |")
        sampled = [r for r in rows if "selection" in r]
        if sampled:
            lines += [
                "",
                f"### 8 本からの選択（規則 v2。k は SUR ≤ {config.alpha} の最大、または設定の値）",
                "",
                "| 系 | k | SUR（重大な見逃し） | 誤警報 | 種類の正答率 | 程度 QWK "
                f"| SUR {config.alpha} での誤警報 |",
                "|---|---|---|---|---|---|---|",
            ]
            for r in sampled:
                s = r["selection"]
                k = f"{s['k']}" + ("" if s["k_source"] == "config" else "*")
                cells = [_cell(s["metrics"].get(key)) for key in SELECTION_COLUMNS]
                cells.append(_cell(s["fa_at_alpha"]))
                lines.append(f"| {r['label']} | {k} | " + " | ".join(cells) + " |")
            lines += [
                "",
                "\\* k をこの表の写真そのもので選んだ（少し甘い）。事前登録の k は calib で決める。"
                f"「SUR {config.alpha} での誤警報」は、k = 9〜1 の点を結んだ折れ線で読んだ値。",
            ]
        lines += _paired_table(config, rows)
        lines.append("")
    return "\n".join(lines)


def _diff_cell(entry: Mapping[str, Any] | None) -> str:
    if entry is None:
        return "—"
    d = entry["difference"]
    if d["estimate"] is None or math.isnan(d["estimate"]):
        return "—"
    clear = d["low"] > 0 or d["high"] < 0
    return f"{d['estimate']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]" + ("**" if clear else "")


def _paired_table(config: Config, rows: Sequence[Mapping[str, Any]]) -> list[str]:
    compared = [r for r in rows if "paired" in r]
    if not compared:
        return []
    base = compared[0]["paired"]["baseline_label"]
    lines = [
        "",
        f"### {base}（貪欲法）との差：同じ写真での対の比較",
        "",
        "| 系 | 答え方 | "
        + " | ".join(header for _, header in DIFF_COLUMNS)
        + f" | SUR {config.alpha} での誤警報 |",
        "|---|---|" + "---|" * (len(DIFF_COLUMNS) + 1),
    ]
    for r in compared:
        p = r["paired"]
        for mode, name in (
            ("greedy", "貪欲法"),
            ("selection", f"選択（k={r.get('selection', {}).get('k')}）"),
        ):
            if mode not in p:
                continue
            cells = [_diff_cell(p[mode].get(key)) for key, _ in DIFF_COLUMNS]
            cells.append(_diff_cell(p.get("fa_at_alpha")) if mode == "selection" else "")
            lines.append(f"| {r['label']} | {name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"差は（系 − {base} の貪欲法）。括弧は対の cluster bootstrap の 95% 区間で、"
        "** は区間が 0 を含まない。"
        f"「SUR {config.alpha} での誤警報」だけは、両方の選択の曲線どうしの差。",
    ]
    return lines


def _stage_tables(
    config: Config, by_id: Mapping[str, Mapping[str, Any]], report: Mapping[str, Any]
) -> list[str]:
    """The value at each stage, then each step's effect with its paired interval."""
    stages = config.stages
    assert stages is not None  # noqa: S101 - render_table checks it
    fa = f"SUR {config.alpha} での誤警報"
    header = " | ".join(h for _, h in STAGE_COLUMNS) + f" | {fa} |"
    rule = "|---|---|" + "---|" * (len(STAGE_COLUMNS) + 1)
    empty = " | ".join(["—"] * (len(STAGE_COLUMNS) + 1))
    sids = [i for row in stages.rows for i in row.systems if i is not None]
    n_photos = "・".join(f"{n:,}" for n in sorted({by_id[i]["n"] for i in sids}))
    lines = [
        f"## 段階ごとの値と効果：{' → '.join(stages.names)}（{n_photos} 枚）",
        "",
        f"### 各段階の値（貪欲法。「{fa}」だけは 8 本からの選択の曲線で読んだ値）",
        "",
        "| 土台 | 段階 | " + header,
        rule,
    ]
    for row in stages.rows:
        for j, (name, sid) in enumerate(zip(stages.names, row.systems, strict=True)):
            first = row.label if j == 0 else ""
            if sid is None:
                lines.append(f"| {first} | {name} | {empty} |")
                continue
            r = by_id[sid]
            cells = [_point_of(_metric(r, "greedy", key)) for key, _ in STAGE_COLUMNS]
            cells.append(_point_of(_metric(r, "", "fa_at_alpha")))
            lines.append(f"| {first} | {name}（{r['label']}） | " + " | ".join(cells) + " |")
    lines += [
        "",
        "### 効果：前の段階との差（同じ写真での対の比較）",
        "",
        "| 土台 | 効果 | " + header,
        rule,
    ]
    for row in report["rows"]:
        for j, (effect, step) in enumerate(zip(report["effects"], row["steps"], strict=True)):
            first = row["label"] if j == 0 else ""
            name = f"{effect}（{stages.names[j]} → {stages.names[j + 1]}）"
            if step is None:
                lines.append(f"| {first} | {name} | {empty} |")
                continue
            cells = [_diff_cell(step["greedy"].get(key)) for key, _ in STAGE_COLUMNS]
            cells.append(_diff_cell(step.get("fa_at_alpha")))
            lines.append(f"| {first} | {name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "差は（後の段階 − 前の段階）で、どちらも貪欲法の答え。括弧は対の cluster bootstrap の "
        "95% 区間で、** は区間が 0 を含まない。SUR と誤警報は負が改善。"
        f"「{fa}」は両方の 8 本からの選択の曲線どうしの差で、8 本の無い段階（学習前）との差は —。",
    ]
    if stages.note:
        lines += ["", stages.note]
    lines.append("")
    return lines


def _point_of(metric: Mapping[str, float] | None) -> str:
    return "—" if metric is None else f"{metric['estimate']:.3f}"


def _provenance(config_path: Path) -> str:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=config_path.parent,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        sha = "unknown"
    today = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M")
    return (
        f"{today} に `python -m cgm_ml.eval.progress`（commit {sha}、設定 `{config_path.name}`）"
        "で作成。"
    )


def _metric(result: Mapping[str, Any], mode: str, key: str) -> dict[str, float] | None:
    """``{estimate, low, high}`` of one metric, or None when the system lacks it."""
    if mode == "selection" or key == "fa_at_alpha":
        if "selection" not in result:
            return None
        if key == "fa_at_alpha":
            metric = result["selection"]["fa_at_alpha"]
        else:
            metric = result["selection"]["metrics"].get(key)
    else:
        metric = result["greedy"].get(key)
    if not isinstance(metric, Mapping) or math.isnan(metric.get("estimate", math.nan)):
        return None
    return dict(metric)


def _titles(alpha: float) -> dict[str, str]:
    titles = {key: title for key, _, title in GREEDY_COLUMNS}
    titles["fa_at_alpha"] = f"False alarms at SUR = {alpha} (8 samples)"
    return {k: v + (" ↓" if k in LOWER_IS_BETTER else " ↑") for k, v in titles.items()}


def _bar_figure(
    plt: Any,  # noqa: ANN401
    config: Config,
    figure: Figure,
    by_id: Mapping[str, Mapping[str, Any]],
    titles: Mapping[str, str],
    out_dir: Path,
) -> Path:
    """The systems side by side on each greedy metric, 95% intervals, references as lines."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    xs = list(range(len(figure.x)))
    colors = [f"C{i}" for i in xs]
    for ax, key in zip(axes.flat, BAR_PANELS, strict=True):
        metrics = [_metric(by_id[sid], "greedy", key) for sid in figure.x]
        heights = [m["estimate"] if m else 0.0 for m in metrics]
        low = [m["estimate"] - m["low"] if m else 0.0 for m in metrics]
        high = [m["high"] - m["estimate"] if m else 0.0 for m in metrics]
        ax.bar(xs, heights, yerr=[low, high], color=colors, capsize=4, alpha=0.85)
        for x, m in zip(xs, metrics, strict=True):
            if m is not None:
                ax.annotate(f"{m['estimate']:.2f}", (x, m["high"]), textcoords="offset points",
                            xytext=(0, 3), ha="center", fontsize=8)  # fmt: skip
        for i, sid in enumerate(figure.references):
            m = _metric(by_id[sid], "greedy", key)
            if m is not None:
                ax.axhline(m["estimate"], linestyle=":", linewidth=1.5, color=f"C{len(xs) + i}",
                           label=f"{by_id[sid]['label']} (reference)")  # fmt: skip
        ax.set_title(titles[key], fontsize=11)
        ax.set_xticks(xs, [by_id[i]["label"] for i in figure.x], rotation=30, ha="right",
                      fontsize=8)  # fmt: skip
        ax.set_ylim(0, 1.08)
        ax.grid(axis="y", alpha=0.3)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="outside lower center", fontsize=9)
    fig.suptitle(f"{config.title}: {figure.title}\n95% cluster-bootstrap intervals of each system "
                 "alone (paired differences are in table.md); greedy answers")  # fmt: skip
    path = out_dir / f"{figure.name}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _dot_figure(
    plt: Any,  # noqa: ANN401
    config: Config,
    figure: Figure,
    by_id: Mapping[str, Mapping[str, Any]],
    out_dir: Path,
) -> Path:
    """Many systems top to bottom, a block per group (headed by its name in ``groups``), one panel
    per greedy metric: the greedy value as a dot with its 95% interval, the selection from 8 (where
    sampled) as an open square just below it, the references as dashed lines."""
    rows: list[tuple[str, str, str | None]] = []  # (label, group, system id; None: a heading)
    for sid in figure.x:
        group = by_id[sid]["group"]
        if not rows or rows[-1][1] != group:
            rows.append((config.groups.get(group, group), group, None))
        selection = by_id[sid].get("selection")
        star = "*" if selection and selection["k_source"] != "config" else ""
        rows.append((by_id[sid]["label"] + star, group, sid))
    blocks = list(dict.fromkeys(group for _, group, _ in rows))
    colors = {group: DOT_COLORS[i % len(DOT_COLORS)] for i, group in enumerate(blocks)}
    titles = {key: header + (" ↓" if key in LOWER_IS_BETTER else " ↑")
              for key, header, _ in GREEDY_COLUMNS}  # fmt: skip
    fig, axes = plt.subplots(1, len(BAR_PANELS), sharey=True, constrained_layout=True,
                             figsize=(2.7 * len(BAR_PANELS) + 3.5, 1.8 + 0.27 * len(rows)))  # fmt: skip
    for ax, key in zip(axes, BAR_PANELS, strict=True):
        for y, (_, group, sid) in enumerate(rows):
            if sid is None:
                ax.axhspan(y - 0.5, y + 0.5, color=colors[group], alpha=0.12, linewidth=0)
                continue
            for mode, shift, marker, size in (
                ("greedy", 0.0, "o", 5),
                ("selection", 0.36, "s", 4),
            ):
                m = _metric(by_id[sid], mode, key)
                if m is None:
                    continue
                color = colors[group]
                ax.errorbar(m["estimate"], y + shift, capsize=2, linewidth=1.0,
                            xerr=[[m["estimate"] - m["low"]], [m["high"] - m["estimate"]]],
                            fmt=marker, markersize=size, color=color,
                            markerfacecolor=color if mode == "greedy" else "white")  # fmt: skip
                ax.annotate(f"{m['estimate']:.2f}", (m["high"], y + shift), xytext=(3, 0),
                            textcoords="offset points", va="center", fontsize=6.5, color=color)  # fmt: skip
        for sid in figure.references:
            m = _metric(by_id[sid], "greedy", key)
            if m is not None:
                ax.axvline(m["estimate"], linestyle="--", linewidth=1, color="0.3")
        ax.set_title(titles[key], fontsize=10)
        ax.set_xlim(0, 1.12)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.grid(axis="x", alpha=0.3)
    axes[0].set_yticks(range(len(rows)), [label for label, _, _ in rows], fontsize=8)
    axes[0].set_ylim(len(rows) - 0.3, -0.7)  # the first row at the top
    for tick, (_, group, sid) in zip(axes[0].get_yticklabels(), rows, strict=True):
        if sid is None:
            tick.set_fontweight("bold")
            tick.set_color(colors[group])
    references = "、".join(by_id[sid]["label"] for sid in figure.references)
    handles = [
        axes[0].plot([], [], "o", color="0.3", markersize=5)[0],
        axes[0].plot([], [], "s", color="0.3", markerfacecolor="white", markersize=4)[0],
        axes[0].plot([], [], "--", color="0.3", linewidth=1)[0],
    ]
    labels = ["貪欲法（1 本）。横の線は 95% 区間",
              "8 本から選択（k は calib で決めた値。* は val で選んだ k）",
              f"{references}（貪欲法）"]  # fmt: skip
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=9)
    n_photos = "・".join(f"{n:,}" for n in sorted({by_id[sid]["n"] for sid in figure.x}))
    fig.suptitle(f"{config.title}：{figure.title}（{n_photos} 枚）\n"
                 "区間は各系だけの現場単位の cluster bootstrap。系どうしの差は table.md の対の比較で読む",
                 fontsize=11)  # fmt: skip
    path = out_dir / f"{figure.name}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _no_run(ax: Any, x: float, rotation: int = 0) -> None:  # noqa: ANN401
    """Mark a stage without a run, just above the bottom of the panel."""
    ax.annotate("no run", (x, 0.02), xycoords=("data", "axes fraction"), ha="center",
                va="bottom", rotation=rotation, fontsize=8, color="0.45")  # fmt: skip


def _unique_legend(fig: Any, axes: Any, ncol: int | None = None) -> None:  # noqa: ANN401
    handles, labels = [], []
    for ax in axes.flat:  # one legend for the figure, each entry once
        for h, lab in zip(*ax.get_legend_handles_labels(), strict=True):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    if handles:
        fig.legend(handles, labels, loc="outside lower center", ncol=ncol or len(labels),
                   fontsize=9)  # fmt: skip


def _stage_value_figure(
    plt: Any,  # noqa: ANN401
    config: Config,
    by_id: Mapping[str, Mapping[str, Any]],
    titles: Mapping[str, str],
    out_dir: Path,
) -> Path:
    """Each metric by base model, one bar per stage (95% intervals of each system alone)."""
    stages = config.stages
    assert stages is not None  # noqa: S101 - write_figures checks it
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5), constrained_layout=True)
    xs = np.arange(len(stages.rows))
    width = 0.8 / len(stages.names)
    for ax, key in zip(axes.flat, STAGE_PANELS, strict=True):
        mode = "" if key == "fa_at_alpha" else "greedy"
        for j, name in enumerate(stages.names):
            for x, row in zip(xs - 0.4 + width * (j + 0.5), stages.rows, strict=True):
                sid = row.systems[j]
                if sid is None:
                    _no_run(ax, x, rotation=90)
                    continue
                m = _metric(by_id[sid], mode, key)
                if m is None:  # e.g. a zero-shot model has no samples, so no curve
                    continue
                ax.bar(x, m["estimate"], width,
                       yerr=[[m["estimate"] - m["low"]], [m["high"] - m["estimate"]]],
                       color=STAGE_COLORS[j % len(STAGE_COLORS)], capsize=3, label=name)  # fmt: skip
                ax.annotate(f"{m['estimate']:.2f}", (x, m["high"]), xytext=(0, 2),
                            textcoords="offset points", ha="center", fontsize=7)  # fmt: skip
        if mode:
            for i, sid in enumerate(stages.references):
                m = _metric(by_id[sid], "greedy", key)
                if m is not None:
                    ax.axhline(m["estimate"], linestyle=":", linewidth=1.5, color=f"C{5 + i}",
                               label=f"{by_id[sid]['label']} (zero-shot, reference)")  # fmt: skip
        ax.set_title(titles[key], fontsize=11)
        ax.set_xticks(xs, [row.label for row in stages.rows], fontsize=9)
        ax.set_ylim(0, 1.08)
        ax.grid(axis="y", alpha=0.3)
    _unique_legend(fig, axes)
    fig.suptitle(f"{config.title}: {' → '.join(stages.names)} on each base model\n"
                 "95% cluster-bootstrap intervals of each system alone (the paired effects are in "
                 "stage_effects.png); greedy answers, last panel from 8 samples")  # fmt: skip
    path = out_dir / "stage_values.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _stage_effect_figure(
    plt: Any,  # noqa: ANN401
    config: Config,
    report: Mapping[str, Any],
    titles: Mapping[str, str],
    out_dir: Path,
) -> Path:
    """Each step's effect by base model: paired difference and interval, one block per step."""
    n_effects = len(report["effects"])
    fig, axes = plt.subplots(2 * n_effects, 3, figsize=(15, 8.6 * n_effects),
                             constrained_layout=True, squeeze=False)  # fmt: skip
    xs = np.arange(len(report["rows"]))
    for e, effect in enumerate(report["effects"]):
        for p, key in enumerate(STAGE_PANELS):
            ax = axes[2 * e + p // 3, p % 3]
            ax.set_title(f"{effect}: {titles[key]}", fontsize=10)
            diffs = []
            for row in report["rows"]:
                step = row["steps"][e]
                entry = None
                if step is not None:
                    entry = step.get(key) if key == "fa_at_alpha" else step["greedy"].get(key)
                d = None if entry is None else entry["difference"]
                ok = d is not None and d["estimate"] is not None and not math.isnan(d["estimate"])
                diffs.append(d if ok else None)
            if not any(diffs):  # e.g. curves before SFT: the zero-shot stage has no samples
                ax.text(0.5, 0.5, "no pair of stages with 8 samples", transform=ax.transAxes,
                        ha="center", va="center", fontsize=9, color="0.45")  # fmt: skip
                ax.set_axis_off()
                continue
            for x, d in zip(xs, diffs, strict=True):
                if d is None:
                    _no_run(ax, x)
                    continue
                clear = d["low"] > 0 or d["high"] < 0
                better = (d["estimate"] < 0) == (key in LOWER_IS_BETTER)
                color = ("tab:green" if better else "tab:red") if clear else "0.65"
                ax.bar(x, d["estimate"], 0.6, color=color, alpha=0.9, capsize=4,
                       yerr=[[d["estimate"] - d["low"]], [d["high"] - d["estimate"]]])  # fmt: skip
                up = d["estimate"] >= 0
                ax.annotate(f"{d['estimate']:+.3f}", (x, d["high"] if up else d["low"]),
                            xytext=(0, 3 if up else -11), textcoords="offset points",
                            ha="center", fontsize=8)  # fmt: skip
            ax.axhline(0, color="0.2", linewidth=0.8)
            ax.set_xticks(xs, [row["label"] for row in report["rows"]], fontsize=8)
            ax.margins(y=0.2)
            ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"{config.title}: the effect of each step on each base model\n"
                 "paired difference (later − earlier stage) on the same photos, with its 95% "
                 "cluster-bootstrap interval\ngreen / red = clearly better / worse (the interval "
                 "excludes 0), grey = not clear; the scales differ between panels")  # fmt: skip
    path = out_dir / "stage_effects.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def curve_styles(config: Config, ids: Sequence[str]) -> dict[str, tuple[str, str]]:
    """Colour and line style of each selection curve.

    With ``stages``, a base model's systems share one colour, so its SFT and SFT+RL curves pair up:
    dashed for its earlier stages, solid for its last. The other systems follow in their own colours.
    """
    styles: dict[str, tuple[str, str]] = {}
    rows = config.stages.rows if config.stages is not None else []
    for i, row in enumerate(rows):
        present = [s for s in row.systems if s is not None and s in ids]
        for j, sid in enumerate(present):
            styles.setdefault(sid, (f"C{i}", "-" if j == len(present) - 1 else "--"))
    n = len(rows)
    for sid in ids:
        if sid not in styles:
            styles[sid] = (f"C{n}", "-")
            n += 1
    return styles


def write_figures(
    config: Config,
    results: Sequence[Mapping[str, Any]],
    out_dir: Path,
    stage_report: Mapping[str, Any] | None = None,
) -> list[Path]:
    """One PNG per ``figures`` entry, the stage figures (with ``stages``), selection_curves.png."""
    import matplotlib  # noqa: PLC0415 - only the report needs it (dependency group "report")

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from matplotlib import font_manager  # noqa: PLC0415

    by_id = {r["id"]: r for r in results}
    titles = _titles(config.alpha)
    installed = {font.name for font in font_manager.fontManager.ttflist}
    japanese = [name for name in JAPANESE_FONTS if name in installed][:1]
    # Latin text as before; Japanese labels (stage names, groups) fall back to a Japanese font
    matplotlib.rcParams["font.family"] = ["DejaVu Sans", *japanese]
    written = []
    if config.stages is not None and stage_report is not None:
        written.append(_stage_value_figure(plt, config, by_id, titles, out_dir))
        written.append(_stage_effect_figure(plt, config, stage_report, titles, out_dir))
    for figure in config.figures:
        if figure.kind == "bars":
            written.append(_bar_figure(plt, config, figure, by_id, titles, out_dir))
            continue
        if figure.kind == "dots":
            with plt.rc_context({"font.family": [*japanese, "sans-serif"]}):
                written.append(_dot_figure(plt, config, figure, by_id, out_dir))
            continue
        fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
        xs = list(range(len(figure.x)))
        for ax, key in zip(axes.flat, FIGURE_PANELS, strict=True):
            series = (("greedy", "-o", "C0", 0.0, "greedy"),
                      ("selection", "--s", "C1", 0.12, f"selection from 8 (k at SUR ≤ {config.alpha})"))  # fmt: skip
            for mode, style, color, shift, label in series:
                if key == "fa_at_alpha" and mode == "greedy":
                    continue
                points = [
                    (x, m)
                    for x, sid in zip(xs, figure.x, strict=True)
                    if (m := _metric(by_id[sid], mode, key)) is not None
                ]
                if not points:
                    continue
                ax.errorbar(
                    [x + shift for x, _ in points],
                    [m["estimate"] for _, m in points],
                    yerr=[
                        [m["estimate"] - m["low"] for _, m in points],
                        [m["high"] - m["estimate"] for _, m in points],
                    ],
                    fmt=style,
                    color=color,
                    capsize=3,
                    label=label,
                )
            for i, sid in enumerate(figure.references):
                ref = by_id[sid]
                m = _metric(ref, "greedy", key) if key != "fa_at_alpha" else _metric(ref, "", key)
                if m is not None:
                    ax.axhline(m["estimate"], linestyle=":", linewidth=1.5, color=f"C{i + 2}",
                               label=f"{ref['label']} (reference)")  # fmt: skip
            ax.set_title(titles[key], fontsize=11)
            ax.set_xticks(xs, [by_id[i]["label"] for i in figure.x], rotation=30, ha="right",
                          fontsize=8)  # fmt: skip
            ax.grid(alpha=0.3)
        handles, labels = [], []
        for ax in axes.flat:  # one legend for the figure, each entry once
            for h, lab in zip(*ax.get_legend_handles_labels(), strict=True):
                if lab not in labels:
                    handles.append(h)
                    labels.append(lab)
        fig.legend(handles, labels, loc="outside lower center", ncol=min(5, len(labels)),
                   fontsize=9)  # fmt: skip
        fig.suptitle(f"{config.title}: {figure.title}\n95% cluster-bootstrap intervals of each "
                     "system alone (paired differences, much tighter, are in table.md); "
                     "references: greedy, or their own curve in the last panel")  # fmt: skip
        path = out_dir / f"{figure.name}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path)
    curves = [by_id[i] for i in config.curves if "selection" in by_id[i]]
    if curves:
        fig, ax = plt.subplots(figsize=(7.5, 6), constrained_layout=True)
        styles = curve_styles(config, [r["id"] for r in curves])
        for r in curves:
            curve = r["selection"]["curve"]
            sur = [p["severe_undercall_rate"] for p in curve]
            fa = [p["false_alarm_rate"] for p in curve]
            color, linestyle = styles[r["id"]]
            ax.plot(sur, fa, marker="o", markersize=3, color=color, linestyle=linestyle,
                    label=r["label"])  # fmt: skip
            ax.plot(sur[0], fa[0], "o", markersize=9, color=color)
        ax.axvline(config.alpha, linestyle="--", linewidth=1, color="0.4")
        ax.text(config.alpha, 1.0, f" SUR = {config.alpha}", transform=ax.get_xaxis_transform(),
                va="top", fontsize=8, color="0.3")  # fmt: skip
        ax.set_xlabel("Severe under-call rate (SUR)")
        ax.set_ylabel("False alarms on undamaged photos")
        ax.set_title(f"{config.title}: selection from 8 samples\n"
                     "large dot = greedy (k = 9), then k = 8 ... 1 leftwards; lower left is better",
                     fontsize=10)  # fmt: skip
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        path = out_dir / "selection_curves.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path)
    return written


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, help="overrides the config's n_boot")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.n_boot is not None:
        config = dataclasses.replace(config, n_boot=args.n_boot)
    items = {name: _read_rows(path) for name, path in config.items.items()}
    results, cache = [], {}
    for system in config.systems:
        result, cache[system.id] = evaluate(system, items, config.alpha, config.n_boot)
        results.append(result)
        print(f"scored {system.id}", flush=True)
    by_id = {r["id"]: r for r in results}
    for group, base_id in config.baselines.items():
        for r in results:
            itself = r["id"] == base_id
            if r["group"] != group or (itself and "selection" not in r):
                continue
            r["paired"] = {
                "baseline": base_id,
                "baseline_label": by_id[base_id]["label"],
                **paired(
                    cache[base_id], cache[r["id"]], config.alpha, config.n_boot, itself=itself
                ),
            }
        print(f"paired comparisons against {base_id}", flush=True)
    stage_report = None
    if config.stages is not None:
        stage_report = stage_effects(config.stages, cache, config.alpha, config.n_boot)
        print("stage effects", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    provenance = _provenance(args.config)
    (args.out / "table.md").write_text(
        render_table(config, results, provenance, stage_report) + "\n", encoding="utf-8"
    )
    report = {
        "title": config.title,
        "alpha": config.alpha,
        "n_boot": config.n_boot,
        "provenance": provenance,
        "systems": results,
    }
    if stage_report is not None:
        report["stages"] = stage_report
    (args.out / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    written = [] if args.no_figures else write_figures(config, results, args.out, stage_report)
    for path in [args.out / "table.md", args.out / "metrics.json", *written]:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
