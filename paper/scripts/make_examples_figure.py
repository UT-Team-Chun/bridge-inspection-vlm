r"""Fig. 3: two in-distribution test photographs, the inspector's record and each system's answer.

    cd ml && uv run --group report python ../docs/paper/paper_oes2027/scripts/make_examples_figure.py

For each photograph the script reads its row (export/test_id/rows.jsonl) and the systems' test-ID
outputs, applies the selection rule (cgm_ml.eval.sample_select.select) at each system's calibrated
k, scores every answer with the reward's own scorer and stops unless each (damage type, grade) and
each verdict drawn in the figure is what the files give. Selection from samples is shown for SFT
as well as for RFT and RL, so that the figure separates what selection does (a) from what
post-training on the verifiable reward does (b).

The photographs are rebuilt from their pixels only (RGB, longest side at most 720 px), so no EXIF
or other metadata reaches the figure. They are embedded in figures/fig_examples.pdf, whose text
stays vector; figures/fig_examples.png is a 200-dpi preview. No image file is written. The script
also checks that no two texts overlap and that nothing is clipped at the figure's edge.

The two photographs were chosen by eye among eval-core's test-ID photographs for having no
inspection blackboard; the paper's caption says that they illustrate and are not representative.
"""

import argparse
import json
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "alg"))  # alg is not a dependency of ml/

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

from alg.core.inspection_record.schema import Setting, parse_completion  # noqa: E402
from alg.core.inspection_record.scoring import gold_from_json, score_record  # noqa: E402
from cgm_ml.eval.sample_select import read_samples, select  # noqa: E402
from cgm_ml.eval.score import LENIENT, read_outputs  # noqa: E402

ROOT = REPO / "data/derived/inspection_vlm/v1"
OUT_DIR = REPO / "docs/paper/paper_oes2027/figures"
ROWS = ROOT / "export/test_id/rows.jsonl"
MAX_SIDE = 720  # px, longest side of the embedded photographs
TEXT_WIDTH_IN = 12.2 / 2.54  # LNCS text width; the figure is set at 100% of it
LM = Path("/usr/local/texlive/2024/texmf-dist/fonts/opentype/public/lm")
MARK_FONT = "DejaVu Sans"  # Latin Modern has no check or cross glyphs

# System -> (greedy outputs, eight samples, operating point with the calibrated k); test-ID.
SYSTEMS: dict[str, tuple[str, str | None, str | None]] = {
    "E1": ("eval/test-e1p2-id/outputs.jsonl", None, None),
    "E7": ("eval/test-e7p2-id/outputs.jsonl", None, None),
    "E7+sel": (
        "eval/test-e7p2-id/outputs.jsonl",
        "eval/test-e8-e7p2-id-n8/outputs.jsonl",
        "eval/e8_e7p2sfinal_calib_n8/select_v2/operating_point.json",
    ),
    "E12": ("eval/test-e12p2-id/outputs.jsonl", None, None),
    "E12+sel": (
        "eval/test-e12p2-id/outputs.jsonl",
        "eval/test-e8-e12p2-id-n8/outputs.jsonl",
        "eval/e8_e12p2sfinal_calib_n8/select_v2/operating_point.json",
    ),
    "E14": ("eval/test-e14p2-id/outputs.jsonl", None, None),
    "E14+sel": (
        "eval/test-e14p2-id/outputs.jsonl",
        "eval/test-e8-e14p2-id-n8/outputs.jsonl",
        "eval/e8_e14p2s600_calib_n8/select_v2/operating_point.json",
    ),
}
# The calibrated k the paper reports (Table 2); checked against the operating points.
K = {"E7+sel": 2, "E12+sel": 2, "E14+sel": 1}
# Rows of the figure: label and the systems it stands for (all must give the same answer).
FIGURE_ROWS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Zero-shot", ("E1",)),
    ("SFT", ("E7",)),
    ("SFT + Sel.", ("E7+sel",)),
    ("RFT/RL + Sel.", ("E12+sel", "E14+sel")),
)
ROW_LABELS: dict[str, str] = {}  # label as drawn, when it differs from FIGURE_ROWS
ENGLISH = {
    "腐食": "Corrosion",
    "損傷なし": "No damage",
    "漏水・遊離石灰": "Efflorescence",  # leakage with efflorescence
    "漏水・滞水": "Leakage",  # leakage or ponding
}


@dataclass(frozen=True)
class Example:
    item_id: str
    title: str
    # (damage type, grade) per system, as stated in the paper; the script stops if a file differs
    expected: dict[str, tuple[str, str]]
    x_center: float = 0.5  # horizontal centre of the crop, as a share of the photograph's width


EXAMPLES = (
    Example(
        "3d0d7a4e507fde8a",
        "(a) Avoiding a severe under-call (steel stringer)",
        {
            "record": ("腐食", "d"),
            "E1": ("腐食", "c"),
            "E7": ("腐食", "b"),
            "E7+sel": ("腐食", "d"),
            "E12": ("腐食", "b"),
            "E12+sel": ("腐食", "d"),
            "E14": ("腐食", "b"),
            "E14+sel": ("腐食", "d"),
        },
        x_center=0.45,  # the stiffener and the corroded flange
    ),
    Example(
        "2b448f4262927323",
        "(b) Suppressing a false alarm (concrete main girder)",
        {
            "record": ("損傷なし", "a"),
            "E1": ("漏水・遊離石灰", "b"),
            "E7": ("漏水・滞水", "e"),
            "E7+sel": ("漏水・滞水", "e"),
            "E12": ("損傷なし", "a"),
            "E12+sel": ("損傷なし", "a"),
            "E14": ("損傷なし", "a"),
            "E14+sel": ("損傷なし", "a"),
        },
        x_center=0.53,  # the middle girder and its surface streaks
    ),
)

GREEN, RED, INK = "#009E73", "#D55E00", "#111111"  # Okabe-Ito


@dataclass(frozen=True)
class Answer:
    damage_type: str
    grade: str
    correct: bool
    miss: bool
    false_alarm: bool
    off_scale: bool


def body_font() -> str:
    """The paper's text face (Latin Modern Roman, lualatex's default), regular, bold, italic."""
    for name in ("lmroman10-regular.otf", "lmroman10-bold.otf", "lmroman10-italic.otf"):
        font_manager.fontManager.addfont(str(LM / name))
    return font_manager.FontProperties(fname=str(LM / "lmroman10-regular.otf")).get_name()


def read_items(ids: set[str]) -> dict[str, dict]:
    found: dict[str, dict] = {}
    with ROWS.open(encoding="utf-8") as f:
        for line in f:
            if any(f'"{i}"' in line[:60] for i in ids):
                row = json.loads(line)
                if row["id"] in ids:
                    found[row["id"]] = row
    if set(found) != ids:
        msg = f"rows not found: {sorted(ids - set(found))}"
        raise ValueError(msg)
    return found


def answers(items: dict[str, dict]) -> dict[str, dict[str, Answer]]:
    """Each system's answer on each photograph, scored against the record."""
    out: dict[str, dict[str, Answer]] = {i: {} for i in items}
    cache: dict[str, dict] = {}
    for system, (greedy_path, samples_path, k_path) in SYSTEMS.items():
        greedy = cache.setdefault(greedy_path, read_outputs(ROOT / greedy_path))
        samples = cache.setdefault(samples_path, read_samples(ROOT / samples_path)) if samples_path else None
        k = None
        if k_path:
            k = int(json.loads((ROOT / k_path).read_text(encoding="utf-8"))["k"])
            if k != K[system]:
                msg = f"{system}: calibrated k {k} is not the paper's {K[system]}"
                raise ValueError(msg)
        for item_id, row in items.items():
            setting = Setting(row["setting"])
            text = greedy[item_id] if samples is None else select(greedy[item_id], samples[item_id], setting, k)
            parsed = parse_completion(text, setting, strict=False).output
            if parsed is None:
                msg = f"{system} on {item_id}: the answer does not parse"
                raise ValueError(msg)
            gold = gold_from_json(row["gold"])
            score = score_record(text, gold, setting, LENIENT)
            out[item_id][system] = Answer(
                damage_type=parsed.damage_type,
                grade=parsed.degree,
                correct=(parsed.damage_type, parsed.degree) == (gold.damage_type, gold.degree),
                miss=score.undercall,
                false_alarm=score.false_alarm,
                off_scale="G1" in score.violations,
            )
    return out


def check(examples: tuple[Example, ...], items: dict[str, dict], got: dict[str, dict[str, Answer]]) -> None:
    for ex in examples:
        target = json.loads(items[ex.item_id]["target"])
        record = (target["damage_type"], target["degree"])
        if record != ex.expected["record"]:
            msg = f"{ex.item_id}: record {record} != {ex.expected['record']}"
            raise ValueError(msg)
        for system, want in ex.expected.items():
            if system == "record":
                continue
            a = got[ex.item_id][system]
            if (a.damage_type, a.grade) != want:
                msg = f"{ex.item_id} {system}: {(a.damage_type, a.grade)} != {want}"
                raise ValueError(msg)
        for label, systems in FIGURE_ROWS:
            shown = {(got[ex.item_id][s].damage_type, got[ex.item_id][s].grade) for s in systems}
            if len(shown) != 1:
                msg = f"{ex.item_id}: the systems of row {label!r} differ: {shown}"
                raise ValueError(msg)


def photo(path: Path) -> np.ndarray:
    """Pixels only: RGB, longest side at most MAX_SIDE; no EXIF, ICC or JFIF data survives."""
    with Image.open(path) as im:
        rgb = im.convert("RGB")
    rgb.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    return np.asarray(rgb).copy()


def crop_to(arr: np.ndarray, aspect: float, x_center: float) -> np.ndarray:
    """Crop the width to ``aspect`` (width / height) around ``x_center`` (0..1); never pads."""
    h, w = arr.shape[:2]
    new_w = min(w, round(h * aspect))
    left = int(np.clip(round(x_center * w - new_w / 2), 0, w - new_w))
    return arr[:, left : left + new_w]


def draw(examples: tuple[Example, ...], items: dict[str, dict], got: dict, height: float,
         labels: dict[str, str]) -> plt.Figure:  # fmt: skip
    """Two panels side by side: the photograph at the left, the record and the answers at its right.

    The text columns are measured first; the photograph takes the width that is left and is cropped
    (in width only, about its centre) to the height under the panel title.
    """
    family = body_font()
    plt.rcParams.update({"font.family": family, "pdf.fonttype": 42, "savefig.facecolor": "white"})
    width = TEXT_WIDTH_IN
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    gap, title_h, bottom, inner, right = 0.14, 0.2, 0.012, 0.075, 0.02
    size, title_size = 6.8, 7.0
    panel_w = (width - gap) / 2

    def measure(text: str, **kw: object) -> float:
        t = ax.text(0, 0, text, **kw)
        w = _width(fig, t)
        t.remove()
        return w

    mark_kw = {"fontsize": size, "fontfamily": MARK_FONT, "fontweight": "bold"}
    label_w = max(measure(labels.get(lab, lab), fontsize=size) for lab, _ in FIGURE_ROWS)
    label_w = max(label_w, measure("Record", fontsize=size, fontweight="bold"))
    mark_w = max(measure(m, **mark_kw) for m in ("\u2713", "\u2717"))
    answer_w = 0.0
    for ex in examples:
        for _, systems in FIGURE_ROWS:
            a = got[ex.item_id][systems[0]]
            text = f"{ENGLISH[a.damage_type]}, {a.grade}" + ("\u2020" if a.off_scale else "")
            answer_w = max(answer_w, measure(text, fontsize=size, fontweight="bold" if a.correct else "normal"))
    block_w = label_w + 0.05 + mark_w + 0.035 + answer_w
    photo_w = panel_w - inner - block_w - right
    for n, ex in enumerate(examples):
        x0 = n * (panel_w + gap)
        top = height - title_h
        ax.text(x0, height - 0.01, ex.title, fontsize=title_size, va="top", ha="left", color=INK)
        ph_h = top - bottom
        arr = crop_to(photo(ROOT / "export/test_id" / items[ex.item_id]["images"][0]), photo_w / ph_h, ex.x_center)
        shown_w = ph_h * arr.shape[1] / arr.shape[0]
        ax.imshow(arr, extent=(x0, x0 + shown_w, bottom, top), interpolation="none", zorder=1)
        ax.add_patch(Rectangle((x0, bottom), shown_w, ph_h, fill=False, linewidth=0.5,
                               edgecolor=INK, zorder=2))  # fmt: skip
        tx = x0 + shown_w + inner
        mark_x = tx + label_w + 0.05
        ans_x = mark_x + mark_w + 0.035
        pitch = ph_h / (1 + len(FIGURE_ROWS))
        y = top - pitch / 2
        target = json.loads(items[ex.item_id]["target"])
        record = f"{ENGLISH[target['damage_type']]}, {target['degree']}"
        ax.text(tx, y, "Record", fontsize=size, fontweight="bold", va="center", color=INK)
        ax.text(ans_x, y, record, fontsize=size, fontweight="bold", va="center", color=INK)
        ax.plot([tx, x0 + panel_w - right], [y - pitch / 2] * 2, color="0.55", linewidth=0.45)
        for label, systems in FIGURE_ROWS:
            y -= pitch
            a = got[ex.item_id][systems[0]]
            answer = f"{ENGLISH[a.damage_type]}, {a.grade}" + ("\u2020" if a.off_scale else "")
            ok = a.correct
            ax.text(tx, y, labels.get(label, label), fontsize=size, va="center", color=INK)
            ax.text(mark_x, y, "\u2713" if ok else "\u2717", va="center", color=GREEN if ok else RED,
                    **mark_kw)  # fmt: skip
            ax.text(ans_x, y, answer, fontsize=size, va="center", color=INK if ok else RED,
                    fontweight="bold" if ok else "normal")  # fmt: skip
    return fig


def _width(fig: plt.Figure, text: matplotlib.text.Text) -> float:
    return text.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi


def layout_check(fig: plt.Figure) -> None:
    """No text outside the figure, over another text or over a photograph."""
    renderer = fig.canvas.get_renderer()
    fig_box = fig.bbox
    texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_text() and t.get_visible()]
    boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in texts]
    images = [im.get_window_extent(renderer) for im in fig.findobj(matplotlib.image.AxesImage)]
    pad = 0.5  # px at the figure's dpi
    problems = []
    for name, b in boxes:
        if b.x0 < fig_box.x0 - pad or b.y0 < fig_box.y0 - pad or b.x1 > fig_box.x1 + pad or b.y1 > fig_box.y1 + pad:  # fmt: skip
            problems.append(f"clipped: {name!r}")
        problems += [f"over a photograph: {name!r}" for im in images if b.overlaps(im)]
    for i, (n1, b1) in enumerate(boxes):
        for n2, b2 in boxes[i + 1 :]:
            if b1.overlaps(b2) and min(b1.x1, b2.x1) - max(b1.x0, b2.x0) > pad and min(b1.y1, b2.y1) - max(b1.y0, b2.y0) > pad:  # fmt: skip
                problems.append(f"overlap: {n1!r} / {n2!r}")
    if problems:
        raise ValueError("layout: " + "; ".join(problems))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--height", type=float, default=1.03, help="inches, at final size")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--debug-png", type=Path, help="also write this preview when a check fails")
    args = parser.parse_args()
    items = read_items({ex.item_id for ex in EXAMPLES})
    got = answers(items)
    check(EXAMPLES, items, got)
    for ex in EXAMPLES:
        row = ", ".join(f"{s}={got[ex.item_id][s].damage_type} {got[ex.item_id][s].grade}" for s in SYSTEMS)
        print(f"{ex.item_id} record={ex.expected['record'][0]} {ex.expected['record'][1]}: {row}")
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a missing glyph is an error, not a box in print
        fig = draw(EXAMPLES, items, got, args.height, ROW_LABELS)
        fig.canvas.draw()
        try:
            layout_check(fig)
        except ValueError:
            if args.debug_png:
                fig.savefig(args.debug_png, dpi=200)
            raise
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out = args.out_dir / "fig_examples.pdf"
        fig.savefig(out, metadata={"CreationDate": None})  # no timestamp: same data, same bytes
        for im in fig.findobj(matplotlib.image.AxesImage):
            im.set_interpolation("antialiased")  # the preview is resampled; the PDF keeps the pixels
        fig.savefig(out.with_suffix(".png"), dpi=200)
    print(f"wrote {out} and {out.with_suffix('.png').name}")


if __name__ == "__main__":
    main()
