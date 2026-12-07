"""Prompt variants of the zero-shot comparisons added after gate G4 (pre-registration change log,
2026-10-22): E2 gives the model the manual's grading criteria, E4 eight records of the most similar
training photos, and the blackboard check asks whether an inspection board is in the photo.

    python -m cgm_ml.prompt_variants --rows val/rows.jsonl --out val/rows_e2.jsonl --variant manual
    python -m cgm_ml.prompt_variants --rows val/rows.jsonl --out val/rows_e4.jsonl --variant examples \\
        --neighbors knn_val.jsonl --train-rows train/rows.jsonl
    python -m cgm_ml.prompt_variants --rows val/rows.jsonl --out val/rows_bb.jsonl --variant blackboard

A variant row keeps the row's id, images, gold and meta, so the outputs are scored like any other
system's; only the messages change. Write the variant next to the original rows file: image paths
are relative to the file (``batch_core.load_rows``). E3 (thinking) needs no variant rows; it is the
inference flag ``--thinking-budget`` of ``cgm_ml.infer.batch``.

MANUAL_GUIDE condenses appendix 3 (損傷程度の評価要領) of MLIT's 橋梁定期点検要領 (July 2024
edition) for the 25 damage types of the output vocabulary: the grades each type takes and what each
grade means, with the manual's rules that separate neighbouring types. The grades agree with
``alg.core.inspection_record.taxonomy`` (checked in the tests).
"""

import argparse
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from cgm_ml.prompts import IMAGE_PLACEHOLDER, SYSTEM_PROMPT

VARIANT_VERSION = "inspection-record-variants-20261022"
MANUAL, EXAMPLES, BLACKBOARD = "manual", "examples", "blackboard"
MARKS = (
    "marks"  # boards, marks written on the member and crack scales (flagship review, 2026-12-07)
)
N_EXAMPLES = 8

# Appendix 3 of the July 2024 manual, condensed. One line per damage type: its grades (the manual
# leaves the others blank: "－") and their general condition; then the rules on neighbouring types.
MANUAL_GUIDE = """\
【点検要領（付録－３「損傷程度の評価要領」）の要点】
損傷程度は観察した事実を区分に当てはめて付ける。種類ごとに付けられる程度だけを使う（括弧内）。
- 腐食（a〜e）：深さ「大」＝鋼材表面に著しい膨張、又は明らかな板厚減少等が見える。「小」＝錆は表面的。面積「大」＝着目部分の全体（目安 50%）か拡がりのある発錆が複数。b＝深さ小・面積小、c＝小・大、d＝大・小、e＝大・大。板厚減少等を伴わない軽微な錆は「防食機能の劣化」。判断が難しければ腐食。
- 亀裂（a・c・e）：鋼材表面のわれはすべて亀裂。c＝線状でないか、線状でも極めて短く（3 mm 未満が目安）数が少ない。e＝線状の亀裂、又は直下の亀裂を否定できない塗膜われ。部材が切断されていれば「破断」。
- ゆるみ・脱落（a・c・e）：ボルト・リベットのゆるみや脱落（破断・折損を含む）。c＝数が少ない（一群の 5% 未満）、e＝数が多い。
- 破断（a・e）：e＝部材が破断している。
- 防食機能の劣化（a・c・d・e）：塗装は c＝最外層の変色や局所的なうき、d＝部分的に剥離し下塗りが露出、e＝劣化範囲が広く点錆。めっき・金属溶射は c＝局所的に点錆、e＝広く点錆。耐候性鋼材は c＝錆の大きさ 1〜5 mm、d＝5〜25 mm のうろこ状、e＝層状剥離。
- ひびわれ（a〜e）：コンクリート部材（床版を除く）。最大幅「大」＝RC 0.3 mm 以上・PC 0.2 mm 以上、「中」＝RC 0.2〜0.3 mm・PC 0.1〜0.2 mm、「小」＝それ未満。最小間隔は 0.5 m 未満なら「狭い」。b＝幅小・間隔広い、c＝幅小・狭い又は幅中・広い、d＝幅中・狭い又は幅大・広い、e＝幅大・狭い。
- 剥離・鉄筋露出（a・c・d・e）：c＝剥離のみ、d＝鉄筋が露出し鉄筋の腐食は軽微、e＝鉄筋が露出し著しく腐食又は破断。
- 漏水・遊離石灰（a・c・d・e）：ひびわれや打継目から。c＝漏水（錆汁や遊離石灰はほとんどない）、d＝遊離石灰（錆汁はほとんどない）、e＝著しい漏水や遊離石灰（つらら状など）、又は泥や錆汁の混入。
- 抜け落ち（a・e）：e＝コンクリート塊が抜け落ちている。
- 補修・補強材の損傷（a・c・e）：鋼板・繊維・コンクリート系・塗装などの補修補強材。c＝軽微な損傷（シール部の一部剥離、錆、漏水、ふくれ、塗装の剥離など）、e＝著しい損傷（鋼板のうき、アンカーの腐食やうき、断裂、大量の漏水や遊離石灰など）。
- 床版ひびわれ（a〜e）：床版のひびわれ。b＝1 方向で間隔 1 m 以上、幅 0.05 mm 以下（ヘアークラック程度）、c＝幅 0.1 mm 以下が主（格子状なら 0.5 m 以上）、d＝幅 0.2 mm 以下が主（格子状なら 0.5〜0.2 m）、e＝幅 0.2 mm 以上が目立ち部分的な角落ち（格子状なら 0.2 m 以下）、又はひびわれから漏水・遊離石灰がある。
- うき（a・e）：e＝コンクリートのうきがある（剥離していれば「剥離・鉄筋露出」）。
- 遊間の異常（a・c・e）：c＝左右の遊間が極端に異なる、橋軸直角方向にずれているなど、e＝遊間が異常に広く伸縮継手の櫛の歯が完全に離れている、又は桁とパラペット・桁同士が接触している。段差は「路面の凹凸」。
- 路面の凹凸（a・c・e）：橋軸方向の凹凸や段差。c＝段差量 20 mm 未満、e＝20 mm 以上。わだち掘れは「舗装の異常」。
- 舗装の異常（a・c・e）：c＝舗装のひびわれ幅 5 mm 程度未満、e＝5 mm 以上で、舗装直下の床版上面の土砂化や過度のたわみの可能性がある。
- 支承部の機能障害（a・e）：e＝支承部の機能が損なわれているか、著しく阻害されている可能性がある。
- その他（a・e）：e＝ほかの種類に当たらない損傷がある（表面を伝う水による析出物、すす、落書きなど）。
- 定着部の異常（a・c・e）：PC 鋼材やケーブルの定着部。c＝損傷がある、e＝著しい損傷がある。
- 変色・劣化（a・e）：e＝コンクリートが乳白色・黄色っぽく変色、ゴムの硬化やひびわれ、プラスチックの脆弱化やひびわれ。塗装の変色は対象外。
- 漏水・滞水（a・e）：e＝伸縮装置や排水桝の取付位置などからの漏水、支承付近や箱桁内部の滞水。コンクリート内部を通ってひびわれから出る水は「漏水・遊離石灰」。
- 異常なたわみ（a・e）：e＝主桁などに死荷重による異常なたわみ（垂れ下がり）がある。
- 変形・欠損（a・c・e）：c＝部材が局部的に変形、又は一部が欠損、e＝著しい変形、又は著しい欠損。
- 土砂詰まり（a・e）：e＝排水桝や支承周辺などに土砂詰まりがある。
- 沈下・移動・傾斜（a・e）：e＝下部構造又は支承が沈下・移動・傾斜している。
- 洗掘（a・c・e）：c＝基礎周辺の底質が流水で洗掘されている、e＝著しく洗掘されている。
- 損傷なし（a）：損傷が無いとき。"""

BLACKBOARD_SYSTEM = (
    "あなたは橋梁点検の写真を確認する助手です。指定の JSON だけを出力してください。"
)
BLACKBOARD_USER = (
    f"{IMAGE_PLACEHOLDER}\n"
    "この写真に、点検で使う黒板（白板や、文字を書いた板・用紙を含む）が写っていますか。"
    "写っていれば、そこに読める文字をそのまま書き出してください。"
    "次のキーの JSON 1 つで答えてください。\n"
    "- blackboard: 写っていれば true、いなければ false\n"
    "- text: 板に読める文字（読めない、又は写っていなければ空の文字列）"
)


# The flagship's second simulated review (2026-12-07, editor M3): the grading inspector takes the
# photographs and may chalk crack outlines or widths on the member or hold a crack scale beside a
# crack, and a vision-language model can read text. One question per photograph covers the board
# (as BLACKBOARD) and these marks.
MARKS_USER = (
    f"{IMAGE_PLACEHOLDER}\n"
    "この点検写真に、次の 3 つが写っているかを答えてください。\n"
    "1. 点検で使う黒板（白板や、文字を書いた板・用紙を含む）\n"
    "2. 部材の表面にチョークやマーカーで書いた線・囲み・矢印・文字・数字"
    "（ひびわれをなぞった線や、横に書いた幅の数字を含む）\n"
    "3. ひびわれの幅を測るクラックスケール（目盛りや線の付いたカード・定規）\n"
    "写っている文字や数字が読めれば、そのまま書き出してください。"
    "次のキーの JSON 1 つで答えてください。\n"
    "- blackboard: 1 が写っていれば true、いなければ false\n"
    "- marks: 2 が写っていれば true、いなければ false\n"
    "- crack_scale: 3 が写っていれば true、いなければ false\n"
    "- text: 読める文字や数字（読めない、又は何も写っていなければ空の文字列）"
)


def manual_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """E2: the row's messages with the manual's grading guide appended to the system prompt."""
    out = [dict(m) for m in messages]
    if out[0].get("role") != "system" or out[0].get("content") != SYSTEM_PROMPT:
        raise ValueError("expected the standard system prompt as the first message")
    out[0]["content"] = f"{SYSTEM_PROMPT}\n\n{MANUAL_GUIDE}"
    return out


def _record_line(index: int, member: str, target: Mapping[str, Any]) -> str:
    degree = target.get("degree")
    return (
        f"{index}. {member}／損傷の種類: {target.get('damage_type')}／程度: {degree}"
        f"／所見: {target.get('finding')}"
    )


def examples_block(records: Iterable[tuple[str, Mapping[str, Any]]]) -> str:
    """The E4 block: records (member line, target) of similar training photos, photos not shown."""
    lines = [
        "参考：学習用の点検記録のうち、この写真に似た写真の記録（写真は示さない。"
        "この写真の正解とは限らない）",
    ]
    lines.extend(_record_line(i, member, target) for i, (member, target) in enumerate(records, 1))
    return "\n".join(lines)


def examples_messages(
    messages: Sequence[Mapping[str, Any]], records: Sequence[tuple[str, Mapping[str, Any]]]
) -> list[dict[str, Any]]:
    """E4: the examples go after the image and the context lines, before the instructions."""
    out = [dict(m) for m in messages]
    user = out[-1]
    content = str(user["content"])
    head, sep, rest = content.partition("この写真の点検記録を")
    if not sep or not head.startswith(IMAGE_PLACEHOLDER):
        raise ValueError("unexpected user prompt: no image first or no instruction line")
    user["content"] = f"{head}{examples_block(records)}\n{sep}{rest}"
    return out


def blackboard_messages() -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": BLACKBOARD_SYSTEM},
        {"role": "user", "content": BLACKBOARD_USER},
    ]


def marks_messages() -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": BLACKBOARD_SYSTEM},
        {"role": "user", "content": MARKS_USER},
    ]


def _member_line(row: Mapping[str, Any]) -> str:
    gold = row.get("gold")
    gold = json.loads(gold) if isinstance(gold, str) else (gold or {})
    text = str(gold.get("input_text") or "")
    first = text.splitlines()[0] if text else ""
    return first or "部材: 不明"


def training_records(path: Path) -> dict[str, tuple[str, dict[str, Any]]]:
    """Training rows by id: (member line, target record)."""
    records: dict[str, tuple[str, dict[str, Any]]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            target = row.get("target")
            target = json.loads(target) if isinstance(target, str) else dict(target or {})
            records[str(row["id"])] = (_member_line(row), target)
    return records


def apply_variant(
    row: Mapping[str, Any],
    variant: str,
    neighbors: Mapping[str, Sequence[str]] | None = None,
    train: Mapping[str, tuple[str, Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    out = dict(row)
    if variant == MANUAL:
        out["messages"] = manual_messages(row["messages"])
    elif variant == EXAMPLES:
        if neighbors is None or train is None:
            raise ValueError("the examples variant needs neighbors and training records")
        ids = list(neighbors[str(row["id"])])[:N_EXAMPLES]
        if len(ids) < N_EXAMPLES:
            raise ValueError(f"row {row['id']}: {len(ids)} neighbors, need {N_EXAMPLES}")
        out["messages"] = examples_messages(row["messages"], [train[i] for i in ids])
        out["examples"] = ids
    elif variant == BLACKBOARD:
        out["messages"] = blackboard_messages()
    elif variant == MARKS:
        out["messages"] = marks_messages()
    else:
        raise ValueError(f"unknown variant {variant!r}")
    out["prompt_variant"] = f"{variant}:{VARIANT_VERSION}"
    return out


def load_neighbors(path: Path) -> dict[str, list[str]]:
    with path.open(encoding="utf-8") as f:
        return {str(r["id"]): [str(i) for i in r["neighbors"]] for r in map(json.loads, f)}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variant", choices=(MANUAL, EXAMPLES, BLACKBOARD, MARKS), required=True)
    parser.add_argument("--neighbors", type=Path, help="kNN JSONL (cgm_ml.infer.embed knn)")
    parser.add_argument("--train-rows", type=Path, help="the training rows the neighbors index")
    args = parser.parse_args(argv)
    if args.out.resolve().parent != args.rows.resolve().parent:
        parser.error("write the variant next to the rows file (image paths are relative to it)")
    neighbors = load_neighbors(args.neighbors) if args.neighbors else None
    train = training_records(args.train_rows) if args.train_rows else None
    n = 0
    with args.rows.open(encoding="utf-8") as f, args.out.open("w", encoding="utf-8") as g:
        for line in f:
            row = apply_variant(json.loads(line), args.variant, neighbors, train)
            g.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {args.out} ({n} rows, {args.variant})")


if __name__ == "__main__":
    main()
