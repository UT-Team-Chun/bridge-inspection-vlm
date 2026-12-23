"""Figures for the paper, from a progress report (``cgm_ml.eval.progress``), as vector PDFs.

    cd ml && uv run --group report python ../docs/paper/paper_oes2027/scripts/make_figures.py \\
        ../docs/research/measurements/oes2027_progress/val/metrics.json \\
        ../docs/paper/paper_oes2027/figures --systems E7 E11 E12 E14-600

fig_curves.pdf: severe under-call rate against false alarms as k runs from 9 (greedy) to 1, one
line per system, sized for the LNCS text width (12.2 cm). The labels come from LABELS below so the
figure speaks the paper's language (SFT, +DPO, ...), not the experiment ids. With
``--base-models`` (the base-model comparison's report, ``ml/configs/base_models_test_id.yaml``) a
second panel sets each base model's SFT (dashed) against its SFT+GRPO at 300 steps (solid).
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

LABELS = {
    "E7": "SFT",
    "E11": "SFT + DPO",
    "E12": "SFT + RFT",
    "E14-150": "SFT + GRPO (150 steps)",
    "E14-300": "SFT + GRPO (300 steps)",
    "E14-600": "SFT + GRPO",
}
# Okabe-Ito colours, each with its own marker and line style so that the curves stay apart in
# grey print and for colour-blind readers; the method the paper is about (GRPO) is drawn
# strongest. (K-Dense scientific-visualization guidance: colour is never the only cue.)
STYLE = {  # id -> (colour, marker, line style, line width); colours match Fig. 1 (fig_overview)
    "E7": ("#0072B2", "o", (0, (4, 1.5)), 0.9),
    "E11": ("#E69F00", "^", (0, (1, 1)), 0.9),
    "E12": ("#009E73", "v", (0, (5, 1, 1, 1)), 0.9),
    "E14-150": ("#56B4E9", "D", "-", 0.9),
    "E14-300": ("#CC79A7", "D", "-", 0.9),
    "E14-600": ("#D55E00", "s", "-", 1.4),
}
# Panel (b): one colour and marker per base model; dashed SFT, solid SFT+GRPO (300 steps).
BASE_MODELS = (  # label, SFT id, RL id, colour, marker
    ("Qwen3.8-27B", "E7", "E14-300", "#D55E00", "s"),
    ("Gemma 4 31B", "G4-SFT", "G4-RL", "#56B4E9", "o"),
    ("Qwen3.5-9B", "Q35-SFT", "Q35-RL", "#000000", "D"),
    ("LLM-jp-4-VL-9B", "LJ-SFT", "LJ-RL", "#CC79A7", "^"),
)
TEXT_WIDTH_IN = 12.2 / 2.54  # LNCS text width; the figure is set at 100% of it
LM = "/usr/local/texlive/2024/texmf-dist/fonts/opentype/public/lm/lmroman10-regular.otf"


def body_font() -> str:
    """The paper's own text face (Latin Modern Roman, lualatex's default) when TeX Live has it."""
    from matplotlib import font_manager

    path = Path(LM)
    if not path.exists():
        return "serif"
    font_manager.fontManager.addfont(str(path))
    return font_manager.FontProperties(fname=str(path)).get_name()


def _curve(system: dict) -> tuple[list[float], list[float]]:
    curve = system["selection"]["curve"]
    return ([100 * p["severe_undercall_rate"] for p in curve],
            [100 * p["false_alarm_rate"] for p in curve])  # fmt: skip


def _plot(ax, sur, fa, color, marker, dash, width, label) -> None:  # noqa: ANN001
    ax.plot(sur, fa, linestyle=dash, color=color, marker=marker, markersize=3.2,
            markeredgewidth=0, linewidth=width, label=label)  # fmt: skip
    # k = 9 is the greedy answer: a larger, outlined marker
    ax.plot(sur[0], fa[0], marker=marker, markersize=6, color=color, markeredgecolor="black",
            markeredgewidth=0.6, linestyle="none", zorder=3)  # fmt: skip


def _matched(ax, alpha: float, label: str | None, *, left: bool = False) -> None:
    ax.axvline(100 * alpha, color="0.55", linestyle=(0, (3, 2)), linewidth=0.7, zorder=0)
    if label:
        ax.annotate(label, xy=(100 * alpha, 1.0),
                    xycoords=("data", "axes fraction"),
                    xytext=(-3 if left else 3, -2),
                    textcoords="offset points",
                    ha="right" if left else "left",
                    va="top", fontsize=6.8, color="0.38")  # fmt: skip


def _annotate_gain(ax, by_id: dict, alpha: float) -> None:  # noqa: ANN001
    sft = by_id.get("E7", {}).get("selection", {}).get("fa_at_alpha", {})
    rl = by_id.get("E14-600", {}).get("selection", {}).get("fa_at_alpha", {})
    if not (isinstance(sft, dict) and isinstance(rl, dict)):
        return
    y_sft = 100 * sft["estimate"]
    y_rl = 100 * rl["estimate"]
    x = 100 * alpha
    rel = round(100 * (1.0 - y_rl / y_sft))
    color = STYLE["E14-600"][0]
    ax.annotate(
        "",
        xy=(x, y_rl),
        xytext=(x, y_sft),
        arrowprops={
            "arrowstyle": "-|>,head_length=0.32,head_width=0.18",
            "color": color,
            "lw": 1.05,
            "shrinkA": 1.0,
            "shrinkB": 1.0,
        },
        zorder=5,
    )
    ax.plot([x - 0.22, x + 0.22], [y_sft, y_sft], color=color, linewidth=0.9, zorder=5)
    ax.annotate(
        f"\u2212{rel}% FA\n({y_sft:.1f}\u2192{y_rl:.1f}%)",
        xy=(x, y_sft),
        xytext=(2.8, 2.5),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=6.6,
        color=color,
        linespacing=1.08,
        zorder=5,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("metrics", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--systems", nargs="+", default=["E7", "E11", "E12", "E14-600"])
    parser.add_argument("--base-models", type=Path, help="report with the base models' curves")
    parser.add_argument("--height", type=float, default=1.45, help="inches, at final size")
    args = parser.parse_args()
    report = json.loads(args.metrics.read_text(encoding="utf-8"))
    by_id = {s["id"]: s for s in report["systems"]}
    alpha = report["alpha"]
    plt.rcParams.update({
        "font.family": body_font(), "mathtext.fontset": "cm", "font.size": 8,
        "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "xtick.direction": "out", "ytick.direction": "out",
        "pdf.fonttype": 42, "savefig.facecolor": "white",
    })  # fmt: skip
    if args.base_models is None:
        fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, args.height), layout="constrained")
        axes = [ax]
    else:
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=(TEXT_WIDTH_IN, args.height),
                                 layout="constrained")  # fmt: skip
    ax = axes[0]
    two_panel = args.base_models is not None
    _matched(ax, alpha, label=f"{100 * alpha:g}% target" if two_panel else "matched miss rate", left=two_panel)
    lows = []
    highs = []
    for sid in args.systems:
        sur, fa = _curve(by_id[sid])
        lows.append(min(fa))
        highs.append(max(fa))
        color, marker, dash, width = STYLE.get(sid, ("0.3", "o", "-", 0.9))
        _plot(ax, sur, fa, color, marker, dash, width, LABELS.get(sid, sid))
    if args.base_models is None:
        # the legend sits right of the axes so that it never covers a curve
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, handlelength=2.8,
                  borderaxespad=0.0, labelspacing=0.45)  # fmt: skip
    else:
        ax.set_title("(a) Qwen3.8-27B", fontsize=8, loc="left")
        ax.legend(loc="upper right", frameon=False, handlelength=1.95, borderaxespad=0.1,
                  labelspacing=0.22, fontsize=7.2, ncol=1)  # fmt: skip
        base = {s["id"]: s for s in json.loads(args.base_models.read_text("utf-8"))["systems"]}
        bx = axes[1]
        _matched(bx, alpha, label=f"{100 * alpha:g}% target", left=True)
        for label, sft, rl, color, marker in BASE_MODELS:
            for sid, dash, width in ((sft, (0, (4, 1.5)), 0.9), (rl, "-", 1.2)):
                sur, fa = _curve(base[sid])
                lows.append(min(fa))
                highs.append(max(fa))
                _plot(bx, sur, fa, color, marker, dash, width, label if sid == rl else None)
        bx.set_title("(b) Four base models (dashed: SFT)", fontsize=8, loc="left")
        bx.legend(loc="upper right", frameon=False, handlelength=2.0, borderaxespad=0.1,
                  labelspacing=0.22, fontsize=7.2)  # fmt: skip
        bx.set_xlabel("Severe under-call rate (%)")
        bx.xaxis.set_major_locator(MultipleLocator(5))
    ax.set_xlabel("Severe under-call rate (%)")
    ax.set_ylabel("False alarms (%)")
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.yaxis.set_major_locator(MultipleLocator(5))
    top = max(20.2, max(highs) + 2.4) if args.base_models is not None else None
    ax.set_ylim(min(4.0, min(lows) - 1.0), top)
    if "E7" in by_id and "E14-600" in by_id:
        _annotate_gain(ax, by_id, alpha)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "fig_curves.pdf"
    fig.savefig(out, metadata={"CreationDate": None})  # no timestamp: same data, same bytes
    fig.savefig(out.with_suffix(".png"), dpi=602)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
