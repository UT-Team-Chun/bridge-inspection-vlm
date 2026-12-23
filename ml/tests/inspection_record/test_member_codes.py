"""Tests for the member-type code table (code -> canonical name -> member class)."""

import pytest

from alg.core.inspection_record.members import (
    MEMBER_CODES,
    MemberClass,
    member_class_of,
    member_code,
)
from alg.core.inspection_record.taxonomy import normalize_text


def test_the_table_covers_63_codes_and_all_12_classes() -> None:
    assert len(MEMBER_CODES) == 63
    assert {spec.member_class for spec in MEMBER_CODES.values()} == set(MemberClass)


def test_names_are_canonical_nfkc_strings() -> None:
    for spec in MEMBER_CODES.values():
        assert spec.name
        assert spec.name == normalize_text(spec.name)


def test_code_classes_agree_with_the_term_table_where_it_knows_the_name() -> None:
    for code, spec in MEMBER_CODES.items():
        by_term = member_class_of(spec.name)
        assert by_term is None or by_term is spec.member_class, code


@pytest.mark.parametrize(
    ("code", "name", "member_class"),
    [
        ("Mg", "主桁", MemberClass.MAIN_GIRDER),
        (" Ct ", "頂版", MemberClass.DECK),
        ("Ba", "アンカーボルト", MemberClass.BEARING),
        ("Pw", "柱部・壁部", MemberClass.PIER),
        ("Lj", "縦断方向連結部(プレキャスト)", MemberClass.JOINT),
    ],
)
def test_member_code(code: str, name: str, member_class: MemberClass) -> None:
    spec = member_code(code)
    assert spec is not None
    assert (spec.name, spec.member_class) == (name, member_class)


@pytest.mark.parametrize("code", ["  ", "", "Zz"])
def test_blank_and_unknown_codes_have_no_entry(code: str) -> None:
    assert member_code(code) is None
