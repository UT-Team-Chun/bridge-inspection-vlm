"""The LLM fact extractor: parsing, the per-row tallies and the validation against the records."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from alg.core.inspection_record.facts import extract_facts
from alg.core.inspection_record.members import MEMBER_TERMS, MemberClass
from alg.core.inspection_record.schema import ParsedOutput, Progression, Setting, render_output
from alg.core.inspection_record.scoring import GoldRecord, gold_to_json
from alg.core.inspection_record.taxonomy import NO_DAMAGE
from cgm_ml.eval import facts_llm
from cgm_ml.eval.facts_llm import (
    GoldFinding,
    gold_findings,
    llm_tally,
    parse_facts,
    rule_tally,
    summarize,
    validate,
)
from cgm_ml.eval.judge import Judge, JudgeConfig, JudgeParseError

LOCAL = "http://facts.local-llm.svc:8000/v1"


def make_row(i: int, finding: str, damage_type: str, degree: str, **kw: Any) -> dict[str, Any]:
    setting = kw.pop("setting", Setting.PM)
    progression = kw.pop("progression", None)
    output = ParsedOutput(
        finding, damage_type, degree, kw.pop("secondary", ()), progression=progression
    )
    gold = GoldRecord(
        damage_type,
        degree,
        secondary=output.secondary,
        member_class=kw.pop("member", MemberClass.MAIN_GIRDER),
        progression=progression,
    )
    return {
        "id": f"r{i}",
        "setting": setting.value,
        "gold": gold_to_json(gold),
        "target": render_output(output, setting),
        "meta": {"progression_source": kw.pop("source", "memo")},
    }


ROWS = [
    make_row(0, "主桁に腐食が見られる。", "腐食", "c"),
    make_row(1, "床版にひびわれが見られる。", "床版ひびわれ", "c", member=MemberClass.DECK),
    make_row(2, "損傷なし。", NO_DAMAGE, "a"),
    make_row(
        3,
        "主桁に腐食が見られる。前回点検時より損傷の進行は見られない。",
        "腐食",
        "d",
        setting=Setting.PMR,
        progression=Progression.NO_CHANGE,
    ),
    {**make_row(4, "x", "腐食", "c"), "target": None},  # no finding: skipped
    {**make_row(5, "x", "腐食", "c"), "target": "{broken"},  # unreadable reference: skipped
]


def rule_oracle(finding: str) -> dict[str, Any]:
    """An extractor that answers what the rule-based facts read (a perfect copy of them)."""
    facts = extract_facts(finding)
    return {
        "members": [term for term in MEMBER_TERMS if term in finding],
        "damage_types": sorted(facts.damage_types),
        "progression": facts.progression.value if facts.progression else None,
        "numbers": sorted(facts.numbers),
    }


def transport_for(answer: Any) -> Any:  # noqa: ANN401
    def transport(
        url: str, headers: Mapping[str, str], body: Mapping[str, Any], timeout_s: float
    ) -> dict[str, Any]:
        finding = body["messages"][1]["content"].split("\n")[1]
        content = json.dumps(answer(finding), ensure_ascii=False)
        return {"choices": [{"message": {"content": content}}]}

    return transport


def test_parse_facts_maps_names_to_the_canonical_vocabularies() -> None:
    facts = parse_facts(
        json.dumps(
            {
                "members": ["主桁", "謎の部材"],
                "damage_types": ["腐食", "損傷なし", "未知の損傷"],
                "progression": "no_change",
                "numbers": ["3 mm", 5],
            }
        )
    )
    assert facts.damage_types == {"腐食"} and facts.member_classes == {MemberClass.MAIN_GIRDER}
    assert facts.progression is Progression.NO_CHANGE and facts.numbers == ("3 mm", "5")
    assert set(facts.unknown) == {"謎の部材", "損傷なし", "未知の損傷"}
    empty = parse_facts('{"members": null, "damage_types": [], "progression": null}')
    assert not empty.damage_types and empty.progression is None
    with pytest.raises(JudgeParseError, match="progression"):
        parse_facts('{"progression": "worse"}')
    with pytest.raises(JudgeParseError, match="damage_types"):
        parse_facts('{"damage_types": "腐食"}')


def test_gold_findings_take_the_labels_of_their_row() -> None:
    golds = gold_findings(ROWS)
    assert [g.id for g in golds] == ["r0", "r1", "r2", "r3"]
    assert golds[3].progression is Progression.NO_CHANGE
    derived = gold_findings(
        [
            make_row(
                9, "主桁に腐食。", "腐食", "c", progression=Progression.NEW, source="degree_change"
            )
        ]
    )
    assert derived[0].progression is None  # only the inspector's own words count


def test_tallies() -> None:
    gold = GoldFinding(
        "g", "主桁に腐食とひびわれが見られる。", "腐食", (), MemberClass.MAIN_GIRDER, None
    )
    llm = parse_facts('{"members": ["主桁", "床版"], "damage_types": ["腐食", "ひびわれ"]}')
    t = llm_tally(gold, llm)
    assert (t.types_extracted, t.types_correct, t.primary_found) == (2, 1, True)
    assert (t.members_extracted, t.members_correct, t.member_found) == (2, 1, True)
    assert t.progression_correct is None
    none = GoldFinding("n", "損傷なし。", NO_DAMAGE, (), MemberClass.DECK, None)
    assert llm_tally(none, parse_facts('{"damage_types": []}')).primary_found
    assert not llm_tally(none, parse_facts('{"damage_types": ["腐食"]}')).primary_found
    assert llm_tally(none, parse_facts("{}")).member_found is None  # names no member
    assert rule_tally(gold).types_correct == 1


def test_validate_scores_both_extractors_on_the_same_rows() -> None:
    judge = Judge(JudgeConfig(LOCAL, "m"), transport=transport_for(rule_oracle))
    report = validate(judge, ROWS, n=10, seed=0, workers=2)
    assert report["n"] == 4 and report["unparsed"] == 0
    for side in ("llm", "rule"):
        assert report[side]["type_recall"]["rate"] == 1.0
        assert report[side]["type_precision"]["rate"] == 1.0
        assert report[side]["member_recall"]["rate"] == 1.0
        assert report[side]["progression_accuracy"]["n"] == 1
        assert report[side]["passes"] == {"type": True, "member": True}
    always = transport_for(lambda f: {"members": ["主桁"], "damage_types": ["腐食"]})
    lazy = validate(
        Judge(JudgeConfig(LOCAL, "m"), transport=always), ROWS, n=10, seed=0, workers=1
    )
    assert lazy["llm"]["type_precision"]["rate"] == pytest.approx(2 / 4)
    assert lazy["llm"]["passes"]["type"] is False
    broken = transport_for(lambda f: "not a dict")
    failed = validate(
        Judge(JudgeConfig(LOCAL, "m"), transport=broken), ROWS, n=10, seed=0, workers=1
    )
    assert failed["unparsed"] == 4 and failed["llm"]["rows"] == 0


def test_summarize_with_nothing_to_measure() -> None:
    report = summarize([])
    assert report["rows"] == 0 and report["passes"] == {"type": False, "member": False}


def test_cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class OracleJudge(Judge):
        def __init__(self, config: JudgeConfig, **kwargs: Any) -> None:
            super().__init__(
                config, cache=kwargs.get("cache"), transport=transport_for(rule_oracle)
            )

    monkeypatch.setattr(facts_llm, "Judge", OracleJudge)
    items = tmp_path / "rows.jsonl"
    items.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ROWS) + "\n")
    out = tmp_path / "facts.json"
    argv = ["--items", str(items), "--base-url", LOCAL, "--model", "m"]
    facts_llm.main(
        [*argv, "--cache", str(tmp_path / "cache"), "--out", str(out), "--workers", "1"]
    )
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["n"] == 4 and report["requests_sent"] == 4 and report["cache_hits"] == 0
