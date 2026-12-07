"""Expert rating workbooks (docs/paper/oes2027_plan.md, section E): pick-only, protected Excel.

Each row shows one photo, its context and two blinded inspection records A and B. Raters only pick
from dropdowns (Q1 which is more appropriate, Q2/Q3 usability of A/B, Q4 main problem of A/B); the
sheet is protected so only those cells can change (no accidental row deletion), the answer cells
are yellow, filled rows turn green and a counter shows how many are left. A second sheet holds the
quick reference. The answer key (which system is A or B) is never written into the workbook.

Answers map onto the existing contracts: usability -> ``Rating`` (accept / revise / reject),
problem -> ``ReasonTag``. A problem's own label is kept as well, so その他, which has no tag, is
not read as なし.

After the pilot (2026-11-19, pre-registration change log): Q4 gained 位置の記載なし and 数量・寸法の
記載なし, the two problems the pilot's rater had no choice for (location twice, picked as 部材;
quantities twice, in the comments), and the quick reference gained the manual's grades for 防食機能の劣化 and its rules that
separate 漏水・遊離石灰 from 漏水・滞水 and 変色・劣化 from その他 (condensed from appendix 3 of the
July 2024 manual, as ``cgm_ml.prompt_variants.MANUAL_GUIDE``).
"""

import io
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openpyxl import Workbook, load_workbook
from openpyxl.drawing.image import Image as XlImage
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Font, PatternFill, Protection
from openpyxl.worksheet.datavalidation import DataValidation
from PIL import Image

from alg.core.training.enums import Rating, ReasonTag

PREFERENCE_CHOICES: tuple[str, ...] = ("A", "B", "同程度")
USABILITY_CHOICES: dict[str, Rating] = {
    "そのまま使える": Rating.ACCEPT,
    "少し直せば使える": Rating.REVISE,
    "使えない": Rating.REJECT,
}
NO_PROBLEM, OTHER_PROBLEM = "なし", "その他"
PROBLEM_CHOICES: dict[str, ReasonTag | None] = {
    NO_PROBLEM: None,
    "損傷の種類": ReasonTag.WRONG_DAMAGE_TYPE,
    "程度": ReasonTag.WRONG_SEVERITY,
    "部材": ReasonTag.WRONG_COMPONENT,
    "位置の記載なし": ReasonTag.MISSING_LOCATION,
    "数量・寸法の記載なし": ReasonTag.MISSING_QUANTITY,
    "写真に無い損傷": ReasonTag.HALLUCINATED_DAMAGE,
    "見落とし": ReasonTag.MISSING_DAMAGE,
    "用語・表現": ReasonTag.NON_STANDARD_TERM,
    OTHER_PROBLEM: None,
}
HEADERS: tuple[str, ...] = (
    "No",
    "写真",
    "部材・前回点検",
    "記録 A",
    "記録 B",
    "Q1 点検記録として適切なのは",
    "Q2 A の使いやすさ",
    "Q3 B の使いやすさ",
    "Q4 A の主な問題（任意）",
    "Q4 B の主な問題（任意）",
    "コメント（任意）",
)
WIDTHS: tuple[int, ...] = (6, 46, 22, 42, 42, 16, 18, 18, 18, 18, 24)
THUMB_SIZE = (320, 240)
ROW_HEIGHT_PT = 185
DONE_FILL = PatternFill("solid", fgColor="E2F0D9")
INPUT_FILL = PatternFill("solid", fgColor="FFF2CC")
HEADER_FILL = PatternFill("solid", fgColor="D9E1F2")
# A rater who knows a bridge (inspected by them or a colleague) writes 見覚えあり in the comment;
# the analysis repeats its main comparisons without those rows (cgm_ml.expert.analysis).
FAMILIAR = "見覚え"
REFERENCE_LINES: tuple[str, ...] = (
    "使い方",
    "・各行の写真と、A・B 2 つの点検記録を見比べ、黄色のセルのプルダウンから選んでください（入力は選ぶだけです。答えた行は緑になります）。",
    "・Q1 は点検記録として適切な方、Q2・Q3 は A・B それぞれをそのまま使えるかです。",
    "・記録は写真 1 枚ごとの点検の記録です。「所見」は点検調書の損傷写真に添える損傷の説明（場所・状態・数量など）で、健全性の診断の所見ではありません。",
    "・Q4 は、Q2・Q3 で「少し直せば使える」「使えない」としたときだけ、主な問題を 1 つ選んでください。問題が複数あるときは最も大きいものを選び、ほかはコメントに書いてください。",
    "・Q4 の「位置の記載なし」は損傷の場所が記録から分からないとき、「数量・寸法の記載なし」は幅・長さ・深さなど記録に要る値が無いときです。",
    "・どちらの記録が AI か人かは伏せてあります。1 行 2〜3 分が目安です。途中で保存して構いません。",
    "・同じ問をほかの評価者にも出していることがあります。全員が終わるまで、問の中身はほかの方と相談しないでください。",
    f"・ご自身や同僚が点検した橋だと気づいた行は、コメント欄に「{FAMILIAR}あり」と書いてください。",
    "・写真は国土交通省関東地方整備局から研究用にお借りしているものです。ファイルを複製したり、ほかの人に渡したりしないでください。",
    "",
    "損傷程度の目安（国土交通省 橋梁定期点検要領（令和 6 年 7 月）付録 3 の要約）",
    "・a：損傷なし　b〜e：損傷の大きさの区分（e が最も大きい）。種類によって使う区分が違います（例：腐食は a〜e、うきは a・e）。",
    "・腐食：d・e は板厚の減少を伴うもの　・ひびわれ：d・e は幅が大きいもの　・剥離・鉄筋露出：d・e は鉄筋が露出しているもの　・うき：e はうきがあるもの",
    "・防食機能の劣化：塗装は c＝最外層の変色や局所的なうき、d＝部分的に剥離し下塗りが露出、e＝劣化範囲が広く点錆。めっき・金属溶射は c＝局所的に点錆、e＝広く点錆。"
    "耐候性鋼材は c＝錆の大きさ 1〜5 mm、d＝5〜25 mm のうろこ状、e＝層状剥離。板厚の減少を伴わない軽微な錆はこちら、伴うものは腐食。",
    "・漏水・遊離石灰：c＝漏水（錆汁や遊離石灰はほとんどない）、d＝遊離石灰、e＝著しい漏水や遊離石灰（つらら状など）、又は泥や錆汁の混入。",
    "・漏水・滞水：伸縮装置や排水桝の取付位置などからの漏水、支承付近や箱桁内部の滞水。コンクリート内部を通ってひびわれから出る水は「漏水・遊離石灰」。",
    "・変色・劣化：材料そのものの変色や劣化（コンクリートの乳白色・黄色っぽい変色、ゴムやプラスチックの硬化・ひびわれ）。塗装の変色は対象外。"
    "汚れ、表面を伝う水による析出物、すすなど外から付いたものは「その他」。",
)


@dataclass(frozen=True)
class RatingItem:
    """One row as the rater sees it (no system names)."""

    item_id: str
    image: Path
    context: str
    record_a: str
    record_b: str


def render_record(output: dict[str, Any]) -> str:
    """Show a model or inspector record as the rater reads it."""
    return f"損傷: {output['damage_type']}（程度 {output['degree']}）\n所見: {output['finding']}"


def thumbnail(path: Path) -> io.BytesIO:
    with Image.open(path) as img:
        thumb = img.convert("RGB")
        thumb.thumbnail(THUMB_SIZE)
        buffer = io.BytesIO()
        thumb.save(buffer, format="JPEG", quality=85)
    buffer.seek(0)
    return buffer


def _validation(choices: Sequence[str], cells: str) -> DataValidation:
    rule = DataValidation(
        type="list",
        formula1='"' + ",".join(choices) + '"',
        allow_blank=True,
        showErrorMessage=True,
        errorTitle="選択肢から選んでください",
        error="プルダウンの中から選んでください。",
    )
    rule.add(cells)
    return rule


def build_workbook(items: Sequence[RatingItem], path: Path, *, title: str) -> Path:
    """Write one rating workbook (protected, pick-only) and return its path."""
    wb = Workbook()
    ws = wb.active
    ws.title = "評価"
    ws.append(list(HEADERS))
    for column, width in enumerate(WIDTHS, start=1):
        ws.column_dimensions[ws.cell(row=1, column=column).column_letter].width = width
        header = ws.cell(row=1, column=column)
        header.font = Font(bold=True, size=12)
        header.fill = HEADER_FILL
        header.alignment = Alignment(wrap_text=True, vertical="center")
    ws.freeze_panes = "C2"
    last = len(items) + 1
    for row, item in enumerate(items, start=2):
        values = [item.item_id, None, item.context, item.record_a, item.record_b]
        for column, value in enumerate(values, start=1):
            cell = ws.cell(row=row, column=column, value=value)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            cell.font = Font(size=12)
        picture = XlImage(thumbnail(item.image))
        ws.add_image(picture, f"B{row}")
        ws.row_dimensions[row].height = ROW_HEIGHT_PT
        for column in range(6, len(HEADERS) + 1):
            cell = ws.cell(row=row, column=column)
            cell.protection = Protection(locked=False)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            cell.font = Font(size=12)
            cell.fill = INPUT_FILL
    ws.add_data_validation(_validation(PREFERENCE_CHOICES, f"F2:F{last}"))
    ws.add_data_validation(_validation(tuple(USABILITY_CHOICES), f"G2:H{last}"))
    ws.add_data_validation(_validation(tuple(PROBLEM_CHOICES), f"I2:J{last}"))
    ws.conditional_formatting.add(
        f"A2:K{last}", FormulaRule(formula=['AND($F2<>"",$G2<>"",$H2<>"")'], fill=DONE_FILL)
    )
    ws["M1"] = "残りの件数"
    ws["M2"] = f'=SUMPRODUCT(--((F2:F{last}="")+(G2:G{last}="")+(H2:H{last}="")>0))'
    ws["M1"].font = Font(bold=True, size=12)
    ws.protection.sheet = True
    reference = wb.create_sheet("早見表")
    reference.column_dimensions["A"].width = 130
    reference.append([title])
    reference["A1"].font = Font(bold=True, size=14)
    for line in REFERENCE_LINES:
        reference.append([line])
        reference.cell(row=reference.max_row, column=1).alignment = Alignment(
            wrap_text=True, vertical="top"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path


@dataclass(frozen=True)
class Answer:
    """One rated row, mapped onto the data contracts."""

    item_id: str
    preference: str | None
    rating_a: Rating | None
    rating_b: Rating | None
    problem_a: ReasonTag | None
    problem_b: ReasonTag | None
    comment: str | None
    complete: bool
    problem_label_a: str | None = None  # the choice as picked (その他 has no tag)
    problem_label_b: str | None = None


def read_workbook(path: Path) -> list[Answer]:
    """Read the answers back; anything outside the dropdown lists raises ValueError."""
    ws = load_workbook(path)["評価"]
    answers = []
    for values in ws.iter_rows(min_row=2, max_col=len(HEADERS), values_only=True):
        if values[0] is None:
            continue
        preference, usable_a, usable_b, problem_a, problem_b, comment = values[5:11]
        for value, allowed in (
            (preference, PREFERENCE_CHOICES),
            (usable_a, USABILITY_CHOICES),
            (usable_b, USABILITY_CHOICES),
            (problem_a, PROBLEM_CHOICES),
            (problem_b, PROBLEM_CHOICES),
        ):
            if value is not None and value not in allowed:
                msg = f"{path.name} item {values[0]}: unexpected answer {value!r}"
                raise ValueError(msg)
        answers.append(
            Answer(
                item_id=str(values[0]),
                preference=preference,
                rating_a=USABILITY_CHOICES.get(usable_a) if usable_a else None,
                rating_b=USABILITY_CHOICES.get(usable_b) if usable_b else None,
                problem_a=PROBLEM_CHOICES.get(problem_a) if problem_a else None,
                problem_b=PROBLEM_CHOICES.get(problem_b) if problem_b else None,
                comment=None if comment is None else str(comment),
                complete=None not in (preference, usable_a, usable_b),
                problem_label_a=problem_a,
                problem_label_b=problem_b,
            )
        )
    return answers
