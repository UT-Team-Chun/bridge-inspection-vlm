"""Tests for parsing inspectors' notes (メモ) and building gold finding targets."""

import pytest

from alg.core.inspection_record.memo import (
    NO_DAMAGE_FINDING,
    CodeLine,
    CrossReference,
    ParsedMemo,
    build_finding_target,
    classify_progression,
    normalize_memo,
    observable_text,
    parse_memo,
)
from alg.core.inspection_record.schema import Progression

# --- normalization ---


def test_normalize_keeps_circled_numbers_and_folds_widths() -> None:
    assert normalize_memo("⑥ﾊﾟﾀｰﾝ１㉓") == "⑥パターン1㉓"


# --- code lines ---


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("⑫うき-e［400mm×200mm］", CodeLine("12", "うき", "e")),  # noqa: RUF001
        ("①(大小)-d", CodeLine("01", "", "d")),
        ("⑥ひびわれ(小小)-b(0.1mm,L=200mm)", CodeLine("06", "ひびわれ", "b")),
        ("①腐食-d(大小)→b(小小)", CodeLine("01", "腐食", "b", "d")),
        ("㉓-c→e", CodeLine("23", "", "e", "c")),
        ("⑥ひびわれ－D", CodeLine("06", "ひびわれ", "d")),  # noqa: RUF001
        ("⑤防食機能の劣化ーe", CodeLine("05", "防食機能の劣化", "e")),
    ],
)
def test_code_line_forms(line: str, expected: CodeLine) -> None:
    assert parse_memo(line).code_lines == (expected,)


def test_several_code_lines_on_one_line() -> None:
    parsed = parse_memo("①腐食-b ⑤防食機能の劣化-e")
    assert [cl.code for cl in parsed.code_lines] == ["01", "05"]


def test_code_line_keeps_a_narrative_remainder_without_ids() -> None:
    parsed = parse_memo("②亀裂-eローラーカバーの亀裂が見られる。")
    assert parsed.code_lines == (CodeLine("02", "亀裂", "e"),)
    assert parsed.narrative == ("ローラーカバーの亀裂が見られる。",)


def test_code_line_drops_a_remainder_with_element_ids() -> None:
    parsed = parse_memo("支承本体Bh0101②亀裂-eローラーカバーの亀裂が見られる。")
    assert parsed.code_lines == (CodeLine("02", "亀裂", "e"),)
    assert parsed.narrative == ()


# --- sections ---


def test_dated_sections_split_current_previous_and_progress() -> None:
    memo = (
        "【R1年度記載内容】\r\n横桁に剥離が見られる。\r\n⑦剥離・鉄筋露出-d\r\n\r\n"
        "【今回点検(R6)記載内容】\r\n横桁に剥離、補強材の劣化が見られる。\r\n"
        "⑩補修・補強材の損傷-e(分類3)\r\n\r\n"
        "【損傷進行状況】\r\n前回点検時より損傷の進行は見られない。"
    )
    parsed = parse_memo(memo)
    assert parsed.has_sections
    assert parsed.narrative == ("横桁に剥離、補強材の劣化が見られる。",)
    assert parsed.code_lines == (CodeLine("10", "補修・補強材の損傷", "e"),)
    assert parsed.previous_text == "横桁に剥離が見られる。\n⑦剥離・鉄筋露出-d"
    assert parsed.progression_statements == ("前回点検時より損傷の進行は見られない。",)


def test_plain_year_markers_take_the_latest_year_as_current() -> None:
    parsed = parse_memo("R1年度記載内容:\r\n⑥ひびわれ-c\r\nR6年度記載内容:\r\n⑥ひびわれ-d")
    assert parsed.code_lines == (CodeLine("06", "ひびわれ", "d"),)
    assert parsed.previous_text == "⑥ひびわれ-c"


@pytest.mark.parametrize(
    ("memo", "current_year", "is_current"),
    [
        ("【R1年度記載内容】\r\n主桁に腐食が見られる。", 2024, False),
        ("【R1年度記載内容】\r\n主桁に腐食が見られる。", None, True),
        ("【2019年度記載】\r\n主桁に腐食が見られる。", 2024, False),
        ("【令和元年度記載内容】\r\n主桁に腐食が見られる。", 2024, False),
        ("【平成31年度記載内容】\r\n主桁に腐食が見られる。", 2020, True),
        ("【H30年度記載内容】\r\n主桁に腐食が見られる。", 2024, False),
        ("【前回記載内容】\r\n主桁に腐食が見られる。", None, False),
        ("【今回記載内容】\r\n主桁に腐食が見られる。", 2024, True),
        ("【記載内容】\r\n主桁に腐食が見られる。", 2024, True),
    ],
)
def test_which_dated_section_is_current(
    memo: str, current_year: int | None, is_current: bool
) -> None:
    parsed = parse_memo(memo, current_year=current_year)
    assert (parsed.narrative == ("主桁に腐食が見られる。",)) is is_current
    assert (parsed.previous_text == "主桁に腐食が見られる。") is not is_current


def test_marker_and_content_on_one_line() -> None:
    parsed = parse_memo("主桁に腐食が見られる。\r\n【損傷進行状況】新規損傷")
    assert parsed.progression_statements == ("新規損傷",)


def test_plain_progress_marker() -> None:
    parsed = parse_memo("損傷の進行状況:前回点検から変化なし")
    assert parsed.progression_statements == ("前回点検から変化なし",)


def test_third_party_section_goes_to_notes() -> None:
    parsed = parse_memo("主桁にうきが見られる。\r\n【第三者点検範囲】\r\nたたき落としを行った。")
    assert parsed.narrative == ("主桁にうきが見られる。",)
    assert parsed.notes == ("たたき落としを行った。",)


# --- line kinds of the current section ---


def test_cross_references() -> None:
    parsed = parse_memo("写真番号224の近接写真。\r\n前回写真-110")
    assert parsed.cross_references == (
        CrossReference(224, "近接", previous_cycle=False),
        CrossReference(110, "", previous_cycle=True),
    )
    assert parsed.narrative == ()


@pytest.mark.parametrize("line", ["損傷なし", "損傷なし。", "健全(損傷程度a)", "異常無し"])
def test_no_damage_lines(line: str) -> None:
    parsed = parse_memo(line)
    assert parsed.says_no_damage
    assert parsed.narrative == ()


def test_progression_markers_notes_headers_and_measurements() -> None:
    memo = (
        "新規損傷\r\n【進行無し】\r\n【関連損傷】\r\n※乾燥状態\r\n"
        "※前回(R1)点検から、大きな進展は認められない。\r\n"
        "・床版 Ds0302\r\n要素写真\r\nW=0.25mm\r\nﾊﾟﾀｰﾝ1"
    )
    parsed = parse_memo(memo)
    assert parsed.progression_statements == (
        "新規損傷",
        "【進行無し】",
        "※前回(R1)点検から、大きな進展は認められない。",
    )
    assert parsed.notes == ("※乾燥状態", "※前回(R1)点検から、大きな進展は認められない。")
    assert parsed.headers == ("【関連損傷】", "床版 Ds0302", "要素写真")
    assert parsed.element_ids == ("Ds0302",)
    assert parsed.measurements == ("W=0.25mm", "パターン1")
    assert parsed.narrative == ()


def test_split_sentence_lines_are_joined() -> None:
    parsed = parse_memo("高欄の防護ネット留めネジに\r\n脱落が見られる。")
    assert parsed.narrative == ("高欄の防護ネット留めネジに脱落が見られる。",)


def test_unterminated_sentence_ends_at_a_blank_line() -> None:
    parsed = parse_memo("主桁にひびわれが見られる\r\n\r\n⑥ひびわれ-c")
    assert parsed.narrative == ("主桁にひびわれが見られる",)


def test_progression_and_administrative_sentences_leave_the_narrative() -> None:
    memo = (
        "主桁に剥離が見られる。前回点検時より損傷の進行は見られない。"
        "要素番号をMg0101→Mg0102に変更した。損傷は進行している。"
    )
    parsed = parse_memo(memo)
    assert parsed.narrative == ("主桁に剥離が見られる。",)
    assert parsed.progression_statements == (
        "前回点検時より損傷の進行は見られない。",
        "損傷は進行している。",
    )
    assert parsed.notes == ("要素番号をMg0101→Mg0102に変更した。",)


def test_empty_note() -> None:
    assert parse_memo("") == ParsedMemo()


# --- gold findings ---


def test_no_damage_target() -> None:
    assert build_finding_target(parse_memo("Mg0101"), no_damage=True) == NO_DAMAGE_FINDING


def test_target_keeps_the_observation_only() -> None:
    memo = (
        "P35橋脚柱部・壁部に、ひびわれ[0.3mm,L=500mm]が見られる。\r\n"
        "⑥ひびわれ(中小)-c\r\n地覆に幅0.3mm,L=450mmのひびわれが見られる"
    )
    target = build_finding_target(parse_memo(memo), no_damage=False)
    assert target == "橋脚柱部・壁部に、ひびわれが見られる。地覆にひびわれが見られる。"


def test_inherited_target_is_used_only_without_own_narrative() -> None:
    inherited = "主桁に腐食が見られる。"
    own = parse_memo("横桁に腐食が見られる。")
    assert build_finding_target(own, no_damage=False, inherited=inherited) == own.narrative[0]
    cross = parse_memo("写真525の近景")
    assert build_finding_target(cross, no_damage=False, inherited=inherited) == inherited
    assert build_finding_target(cross, no_damage=False) is None


def test_narrative_that_cleans_to_nothing_gives_no_target() -> None:
    assert build_finding_target(ParsedMemo(narrative=("A1",)), no_damage=False) is None


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        ("剥離・鉄筋露出(350×150×20mm)が見られる。", "剥離・鉄筋露出が見られる。"),  # noqa: RUF001
        ("沓座モルタルに200×200×80mmの欠損が見られる。", "沓座モルタルに欠損が見られる。"),  # noqa: RUF001
        ("沓座に0.1mm,間隔=100mmのひびわれが見られる。", "沓座にひびわれが見られる。"),
        ("主桁Mg0101に腐食(大小)が見られる。<notfall>", "主桁に腐食が見られる。"),
        ("G1-G2間の床版に、、遊離石灰が見られる。", "床版に、遊離石灰が見られる。"),
        ("P8側の主桁にうきが見られる。", "主桁にうきが見られる。"),
        ("A1側壁に漏水が見られる。", "側壁に漏水が見られる。"),
        ("A2G25支承本体に腐食が見られる。", "支承本体に腐食が見られる。"),
        ("床版に1方向ひびわれが見られる。", "床版に1方向ひびわれが見られる。"),
        ("、[手前:終点側]", ""),
    ],
)
def test_observable_text(sentence: str, expected: str) -> None:
    assert observable_text(sentence) == expected


# --- progression ---


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("【補修後再劣化】", Progression.PROGRESSED),
        ("鉄筋露出は補修済みである。", Progression.REPAIRED),
        ("【撤去済】", Progression.REPAIRED),
        ("新たにひびわれが発生している。", Progression.NEW),
        ("【新規損傷】", Progression.NEW),
        ("【前回点検で記録なし】", Progression.NEW),
        ("【進行無し】", Progression.NO_CHANGE),
        ("進行なし", Progression.NO_CHANGE),
        ("【進行有り】", Progression.PROGRESSED),
        ("前回点検時より損傷の進行は見られない。", Progression.NO_CHANGE),
        ("前回点検より段差に若干の進行が見られる。", Progression.PROGRESSED),
        ("主桁に腐食が見られる。", None),
    ],
)
def test_classify_progression(text: str, expected: Progression | None) -> None:
    assert classify_progression(text) is expected
