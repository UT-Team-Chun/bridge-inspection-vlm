"""Member (部材) classes and the surface terms that name them in findings.

Twelve coarse classes (docs/paper/oes2027_plan.md, R-1). ``member_class_of`` maps names through
the term table, which is also what the text-consistency check uses; ``MEMBER_CODES`` maps the
部材種別Ｃ codes of the MDB records (63 codes in the 2024-25 Kanto data) to their canonical name
and class.
"""

from dataclasses import dataclass
from enum import Enum

from alg.core.inspection_record.taxonomy import normalize_text


class MemberClass(str, Enum):
    """Coarse member classes used for compatibility and consistency checks."""

    MAIN_GIRDER = "主桁・主構"
    DECK = "床版"
    SECONDARY = "横桁・縦桁・対傾構・横構"
    BEARING = "支承部"
    UNSEATING = "落橋防止"
    ABUTMENT = "橋台"
    PIER = "橋脚"
    FOUNDATION = "基礎"
    JOINT = "伸縮装置"
    ROADWAY = "路上・防護柵・高欄・地覆"
    DRAINAGE = "排水"
    OTHER = "添架物・その他"


# Longest terms are matched first, so specific terms win over their substrings.
MEMBER_TERMS: dict[str, MemberClass] = {
    "主桁": MemberClass.MAIN_GIRDER,
    "主構": MemberClass.MAIN_GIRDER,
    "床版": MemberClass.DECK,
    "横桁": MemberClass.SECONDARY,
    "縦桁": MemberClass.SECONDARY,
    "対傾構": MemberClass.SECONDARY,
    "横構": MemberClass.SECONDARY,
    "支承": MemberClass.BEARING,
    "沓座": MemberClass.BEARING,
    "落橋防止": MemberClass.UNSEATING,
    "橋台": MemberClass.ABUTMENT,
    "胸壁": MemberClass.ABUTMENT,
    "竪壁": MemberClass.ABUTMENT,
    "翼壁": MemberClass.ABUTMENT,
    "橋脚": MemberClass.PIER,
    "基礎": MemberClass.FOUNDATION,
    "フーチング": MemberClass.FOUNDATION,
    "伸縮装置": MemberClass.JOINT,
    "伸縮継手": MemberClass.JOINT,
    "防護柵": MemberClass.ROADWAY,
    "高欄": MemberClass.ROADWAY,
    "地覆": MemberClass.ROADWAY,
    "縁石": MemberClass.ROADWAY,
    "舗装": MemberClass.ROADWAY,
    "排水ます": MemberClass.DRAINAGE,
    "排水管": MemberClass.DRAINAGE,
    "排水": MemberClass.DRAINAGE,
    "添架物": MemberClass.OTHER,
    "照明": MemberClass.OTHER,
    "標識": MemberClass.OTHER,
}


def member_class_of(name: str) -> MemberClass | None:
    """Map a member name (from a record or a model output) to its class.

    The longest term contained in the name decides; None when no term matches.
    """
    text = normalize_text(name)
    for term in sorted(MEMBER_TERMS, key=len, reverse=True):
        if term in text:
            return MEMBER_TERMS[term]
    return None


@dataclass(frozen=True)
class MemberCode:
    """Canonical (NFKC) name and class of one 部材種別Ｃ code."""

    name: str
    member_class: MemberClass


# Box-culvert (溝橋) parts are classed by function: top slab -> deck, side walls -> abutment,
# inner walls -> pier, bottom slab -> foundation, segment joints -> joint.
MEMBER_CODES: dict[str, MemberCode] = {
    "Mg": MemberCode("主桁", MemberClass.MAIN_GIRDER),
    "Gb": MemberCode("主桁ゲルバー部", MemberClass.MAIN_GIRDER),
    "Bt": MemberCode("主構トラス 上・下弦材", MemberClass.MAIN_GIRDER),
    "Dt": MemberCode("主構トラス 斜材・垂直材", MemberClass.MAIN_GIRDER),
    "Pt": MemberCode("主構トラス 橋門構", MemberClass.MAIN_GIRDER),
    "Pp": MemberCode("格点", MemberClass.MAIN_GIRDER),
    "Ar": MemberCode("アーチ アーチリブ", MemberClass.MAIN_GIRDER),
    "Sa": MemberCode("アーチ 補剛桁", MemberClass.MAIN_GIRDER),
    "Ca": MemberCode("アーチ 支柱", MemberClass.MAIN_GIRDER),
    "Ha": MemberCode("アーチ 吊り材", MemberClass.MAIN_GIRDER),
    "Rg": MemberCode("ラーメン 主構(桁)", MemberClass.MAIN_GIRDER),
    "Rp": MemberCode("ラーメン 主構(脚)", MemberClass.MAIN_GIRDER),
    "Cn": MemberCode("PC定着部", MemberClass.MAIN_GIRDER),
    "Co": MemberCode("外ケーブル", MemberClass.MAIN_GIRDER),
    "Ds": MemberCode("床版", MemberClass.DECK),
    "Ct": MemberCode("頂版", MemberClass.DECK),
    "Cr": MemberCode("横桁", MemberClass.SECONDARY),
    "St": MemberCode("縦桁", MemberClass.SECONDARY),
    "Cf": MemberCode("対傾構", MemberClass.SECONDARY),
    "Ll": MemberCode("下横構", MemberClass.SECONDARY),
    "Lu": MemberCode("上横構", MemberClass.SECONDARY),
    "Bh": MemberCode("支承本体", MemberClass.BEARING),
    "Ba": MemberCode("アンカーボルト", MemberClass.BEARING),
    "Bm": MemberCode("沓座モルタル", MemberClass.BEARING),
    "Bc": MemberCode("台座コンクリート", MemberClass.BEARING),
    "Bx": MemberCode("支承部その他", MemberClass.BEARING),
    "Ss": MemberCode("落橋防止構造", MemberClass.UNSEATING),
    "Sf": MemberCode("落橋防止システム", MemberClass.UNSEATING),
    "Sd": MemberCode("横変位拘束構造", MemberClass.UNSEATING),
    "Se": MemberCode("落橋防止その他", MemberClass.UNSEATING),
    "Ac": MemberCode("竪壁", MemberClass.ABUTMENT),
    "Ap": MemberCode("胸壁", MemberClass.ABUTMENT),
    "Aw": MemberCode("翼壁", MemberClass.ABUTMENT),
    "Ax": MemberCode("橋台その他", MemberClass.ABUTMENT),
    "Ww": MemberCode("袖擁壁", MemberClass.ABUTMENT),
    "Sw": MemberCode("側壁", MemberClass.ABUTMENT),
    "Pw": MemberCode("柱部・壁部", MemberClass.PIER),
    "Pb": MemberCode("梁部", MemberClass.PIER),
    "Pc": MemberCode("隅角部・接合部", MemberClass.PIER),
    "Px": MemberCode("橋脚その他", MemberClass.PIER),
    "Iw": MemberCode("隔壁", MemberClass.PIER),
    "Ff": MemberCode("フーチング", MemberClass.FOUNDATION),
    "Fx": MemberCode("基礎その他", MemberClass.FOUNDATION),
    "Cb": MemberCode("底版", MemberClass.FOUNDATION),
    "Ej": MemberCode("伸縮装置", MemberClass.JOINT),
    "Eg": MemberCode("目地部", MemberClass.JOINT),
    "Lj": MemberCode("縦断方向連結部(プレキャスト)", MemberClass.JOINT),
    "Jo": MemberCode("断面方向連結部(プレキャスト)", MemberClass.JOINT),
    "Gf": MemberCode("防護柵", MemberClass.ROADWAY),
    "Fg": MemberCode("地覆", MemberClass.ROADWAY),
    "Pm": MemberCode("舗装", MemberClass.ROADWAY),
    "Ra": MemberCode("高欄", MemberClass.ROADWAY),
    "Cu": MemberCode("縁石", MemberClass.ROADWAY),
    "Me": MemberCode("中央分離帯", MemberClass.ROADWAY),
    "Si": MemberCode("遮音施設", MemberClass.ROADWAY),
    "Rd": MemberCode("路上", MemberClass.ROADWAY),
    "Dp": MemberCode("排水管", MemberClass.DRAINAGE),
    "Dr": MemberCode("排水ます", MemberClass.DRAINAGE),
    "Dx": MemberCode("排水施設その他", MemberClass.DRAINAGE),
    "Ut": MemberCode("添架物", MemberClass.OTHER),
    "Ip": MemberCode("点検施設", MemberClass.OTHER),
    "Sx": MemberCode("上部構造その他", MemberClass.OTHER),
    "Cx": MemberCode("溝橋その他", MemberClass.OTHER),
}
"""部材種別Ｃ code -> canonical name and class."""


def member_code(code: str) -> MemberCode | None:
    """Return the canonical name and class of a 部材種別Ｃ code (None if blank or unknown)."""
    return MEMBER_CODES.get(normalize_text(code))
