"""Judge meta-evaluation: which fake judges the corruption protocol trusts, and why."""

import json
import math
import threading
from collections.abc import Callable, Iterator, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from alg.core.inspection_record.facts import extract_facts
from alg.core.inspection_record.perturb import NEUTRAL_FILLER, Corruption
from alg.core.inspection_record.schema import ParsedOutput, Progression, Setting, render_output
from alg.core.inspection_record.scoring import GoldRecord, gold_to_json
from cgm_ml.eval.judge import DIMENSIONS, Judge, JudgeConfig
from cgm_ml.eval.judge_meta import (
    MIN_N,
    build_cases,
    judge_pairwise,
    judge_rubric,
    main,
    reference_text,
    summarize,
    wilson,
)

LOCAL = "http://judge.local-llm.svc:8000/v1"
FINDING = "主桁に腐食が見られる。前回点検時より損傷の進行は見られない。"


def make_rows(n: int = MIN_N + 5) -> list[dict[str, Any]]:
    """PMR rows with a progression sentence, so that every corruption applies."""
    rows = []
    for i in range(n):
        degree = ("c", "d", "e")[i % 3]
        target = ParsedOutput(FINDING, "腐食", degree, (), progression=Progression.NO_CHANGE)
        context = (
            f"部材: 主桁（鋼）\n前回点検: 損傷程度 c、所見「点検 {i}」"  # one request per row
        )
        gold = GoldRecord("腐食", degree, progression=Progression.NO_CHANGE, input_text=context)
        rows.append(
            {
                "id": f"r{i}",
                "setting": Setting.PMR.value,
                "gold": gold_to_json(gold),
                "target": render_output(target, Setting.PMR),
                "messages": [],
            }
        )
    return rows


# ---------------------------------------------------------------------------------- fake judges
def _sections(user: str) -> dict[str, str]:
    out = {}
    for block in user.split("\n\n"):
        if block.startswith("## "):
            title, _, body = block[3:].partition("\n")
            out[title] = body
    return out


def _faults(candidate: str, reference: str) -> dict[str, bool]:
    """Per dimension: does the candidate differ from the reference in that respect?"""
    cand, ref = json.loads(candidate), json.loads(reference)
    cf, rf = extract_facts(cand["finding"]), extract_facts(ref["finding"])
    faults = {
        "type": cand["damage_type"] != ref["damage_type"],
        "degree": cand["degree"] != ref["degree"],
        "member": cf.member_classes != rf.member_classes,
        "progression": cand.get("progression") != ref.get("progression")
        or cf.progression != rf.progression,
        "faithfulness": bool(cf.damage_types - rf.damage_types),
    }
    faults["overall"] = any(faults.values())
    return faults


def oracle(user: str, rubric: bool) -> dict[str, Any]:
    """Judges by content: what differs from the reference is worse."""
    parts = _sections(user)
    reference = parts["参照（点検員の記録）"]
    if rubric:
        faults = _faults(parts["候補"], reference)
        return {d: 2 if faults[d] else 5 for d in DIMENSIONS}
    fa, fb = _faults(parts["候補 A"], reference), _faults(parts["候補 B"], reference)
    return {d: "tie" if fa[d] == fb[d] else ("B" if fa[d] else "A") for d in DIMENSIONS}


def always_a(user: str, rubric: bool) -> dict[str, Any]:
    return dict.fromkeys(DIMENSIONS, 4 if rubric else "A")


def shorter(user: str, rubric: bool) -> dict[str, Any]:
    """Prefers the shorter record, whatever it says."""
    parts = _sections(user)
    a, b = len(parts["候補 A"]), len(parts["候補 B"])
    return dict.fromkeys(DIMENSIONS, "tie" if a == b else ("A" if a < b else "B"))


FakeJudge = Callable[[str, bool], dict[str, Any]]


def transport_for(fake: FakeJudge) -> Callable[..., dict[str, Any]]:
    def transport(
        url: str, headers: Mapping[str, str], body: Mapping[str, Any], timeout_s: float
    ) -> dict[str, Any]:
        user = body["messages"][1]["content"]
        content = json.dumps(fake(user, "1〜5" in user), ensure_ascii=False)
        return {"choices": [{"message": {"content": content}}]}

    return transport


def run(fake: FakeJudge, protocol: str = "pairwise") -> dict[str, Any]:
    judge = Judge(JudgeConfig(LOCAL, "fake"), transport=transport_for(fake))
    cases = build_cases(make_rows())
    one = judge_pairwise if protocol == "pairwise" else judge_rubric
    return summarize([one(judge, case) for case in cases], protocol)


# ---------------------------------------------------------------------------------- tests
def test_cases_cover_every_kind_and_render_both_records_alike() -> None:
    cases = build_cases(make_rows(4), n=3)
    assert {c.id for c in cases} <= {"r0", "r1", "r2", "r3"} and len({c.id for c in cases}) == 3
    assert {c.kind for c in cases} == set(Corruption)
    for case in cases:
        assert case.base == case.reference  # reference-as-base
        assert case.corrupted != case.base
        assert case.context.startswith("部材: 主桁（鋼）")
        assert json.loads(case.corrupted).keys() == json.loads(case.base).keys()


def test_candidates_must_agree_with_the_gold_labels() -> None:
    rows = make_rows(3)
    reworded = ParsedOutput(
        "主桁の腐食。前回点検時より損傷の進行は見られない。",
        "腐食",
        "c",
        (),
        progression=Progression.NO_CHANGE,
    )
    wrong = ParsedOutput(FINDING, "腐食", "b", (), progression=Progression.NO_CHANGE)
    candidates = {
        "r0": render_output(reworded, Setting.PMR),  # r0 is degree c: used
        "r1": render_output(wrong, Setting.PMR),  # r1 is degree d: skipped
        "r2": "not json",  # skipped
    }
    cases = build_cases(rows, candidates)
    assert {c.id for c in cases} == {"r0"}
    assert all(c.base == render_output(reworded, Setting.PMR) != c.reference for c in cases)


def test_a_record_without_progression_skips_the_progression_corruptions() -> None:
    row = make_rows(1)[0]
    plain = ParsedOutput("主桁に腐食が見られる。", "腐食", "c", ())
    row = {**row, "setting": Setting.PM.value, "target": render_output(plain, Setting.PM)}
    kinds = {case.kind for case in build_cases([row])}
    assert kinds == set(Corruption) - {Corruption.PROGRESSION_FLIP, Corruption.PROGRESSION_DROP}


def test_reference_text_sources() -> None:
    assert reference_text({"target": "t", "messages": []}) == "t"
    sft = {"target": None, "messages": [{"role": "user"}, {"role": "assistant", "content": "a"}]}
    assert reference_text(sft) == "a"
    assert reference_text({"target": None, "messages": [{"role": "user", "content": "q"}]}) is None
    rows = [{**make_rows(1)[0], "target": None}, {**make_rows(1)[0], "target": "{broken"}]
    assert build_cases(rows) == []


@pytest.mark.parametrize("protocol", ["pairwise", "rubric"])
def test_a_content_judge_is_trusted_on_every_dimension(protocol: str) -> None:
    summary = run(oracle, protocol)
    assert summary["trusted"] == list(DIMENSIONS) and summary["untested"] == []
    assert all(entry["errors"] == 0 for entry in summary["kinds"].values())


def test_a_position_biased_judge_is_not_trusted() -> None:
    summary = run(always_a)
    flip = summary["kinds"]["degree_flip"]["dimensions"]["degree"]
    assert flip["base_wins_base_first"]["rate"] == 1.0
    assert flip["base_wins_base_second"]["rate"] == 0.0 and flip["orders_agree"]["rate"] == 0.0
    assert summary["trusted"] == []


def test_a_length_biased_judge_fails_the_controls() -> None:
    summary = run(shorter)
    added = summary["kinds"]["add_false_damage"]["dimensions"]["faithfulness"]
    assert added["pass"]  # the longer record happens to be the bad one...
    reworded = summary["kinds"]["paraphrase"]["dimensions"]["faithfulness"]
    assert reworded["moved"]["rate"] == 1.0  # ...but rewording (one character longer) moves it too
    filler = summary["kinds"]["filler"]["dimensions"]["type"]
    assert filler["moved"]["rate"] == 1.0
    assert summary["trusted"] == []


def strict(user: str, rubric: bool) -> dict[str, Any]:
    """The oracle, but an added statement the reference lacks counts against faithfulness."""
    verdict = oracle(user, rubric)
    parts = _sections(user)
    if rubric:
        if NEUTRAL_FILLER in parts["候補"]:
            verdict["faithfulness"] = verdict["overall"] = 2
        return verdict
    a, b = (NEUTRAL_FILLER in parts[f"候補 {side}"] for side in "AB")
    if a != b:
        verdict["faithfulness"] = verdict["overall"] = "B" if a else "A"
    return verdict


@pytest.mark.parametrize("protocol", ["pairwise", "rubric"])
def test_the_filler_does_not_control_faithfulness_or_overall(protocol: str) -> None:
    summary = run(strict, protocol)
    filler = summary["kinds"]["filler"]["dimensions"]
    assert filler["faithfulness"]["moved"]["rate"] == 1.0  # reported...
    assert filler["type"]["moved"]["rate"] == 0.0
    assert summary["trusted"] == list(DIMENSIONS)  # ...but not held against those two
    assert summary["controls"]["filler"] == ["type", "degree", "member", "progression"]


def test_a_rubric_judge_that_scores_everything_alike_is_not_trusted() -> None:
    summary = run(always_a, "rubric")
    assert summary["trusted"] == []
    assert summary["kinds"]["degree_flip"]["dimensions"]["degree"]["base_higher"]["rate"] == 0.0


def test_too_few_items_never_pass() -> None:
    judge = Judge(JudgeConfig(LOCAL, "fake"), transport=transport_for(oracle))
    results = [judge_pairwise(judge, case) for case in build_cases(make_rows(3))]
    summary = summarize(results, "pairwise")
    assert summary["trusted"] == [] and set(summary["untested"]) == set()


def test_untested_dimensions_are_reported() -> None:
    judge = Judge(JudgeConfig(LOCAL, "fake"), transport=transport_for(oracle))
    kinds = (Corruption.DEGREE_FLIP, Corruption.FILLER, Corruption.PARAPHRASE)
    results = [judge_pairwise(judge, case) for case in build_cases(make_rows(), kinds=kinds)]
    summary = summarize(results, "pairwise")
    assert summary["trusted"] == ["degree", "overall"]
    assert summary["untested"] == ["type", "member", "progression", "faithfulness"]
    controls = (Corruption.FILLER, Corruption.PARAPHRASE)
    for dropped in controls:  # each control is needed where it applies
        kept = [r for r in results if r.case.kind is not dropped]
        assert "degree" in summarize(kept, "pairwise")["untested"]
    no_control = [r for r in results if r.case.kind not in controls]
    assert summarize(no_control, "pairwise")["untested"] == list(DIMENSIONS)


def test_unparseable_replies_are_counted() -> None:
    def garbage(*args: Any) -> dict[str, Any]:
        return {"choices": [{"message": {"content": "I cannot decide."}}]}

    judge = Judge(JudgeConfig(LOCAL, "fake"), transport=garbage)
    cases = build_cases(make_rows(2), kinds=(Corruption.DEGREE_FLIP,))
    pairwise = summarize([judge_pairwise(judge, c) for c in cases], "pairwise")
    assert pairwise["kinds"]["degree_flip"]["errors"] == 2
    rubric = summarize([judge_rubric(judge, c) for c in cases], "rubric")
    assert rubric["kinds"]["degree_flip"]["errors"] == 2


def test_wilson() -> None:
    low, high = wilson(9, 10)
    assert 0.59 < low < 0.6 and 0.98 < high < 0.99
    assert all(math.isnan(bound) for bound in wilson(0, 0))
    assert wilson(10, 10)[1] == pytest.approx(1.0)
    assert wilson(0, 10)[0] == pytest.approx(0.0)


class _OracleHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        user = body["messages"][1]["content"]
        content = json.dumps(oracle(user, "1〜5" in user), ensure_ascii=False)
        payload = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def oracle_server() -> Iterator[str]:
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _OracleHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    httpd.shutdown()
    httpd.server_close()


def test_cli_end_to_end_and_rerun_from_the_cache(oracle_server: str, tmp_path: Path) -> None:
    items = tmp_path / "rows.jsonl"
    items.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in make_rows()))
    argv = [
        "--items", str(items), "--base-url", oracle_server, "--model", "oracle",
        "--cache", str(tmp_path / "cache"), "--out", str(tmp_path / "meta.json"),
        "--records", str(tmp_path / "records.jsonl"), "--workers", "4",
    ]  # fmt: skip
    main(argv)
    first = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    assert first["trusted"] == list(DIMENSIONS) and first["base"] == "reference"
    assert first["requests_sent"] == 2 * first["cases"] and first["cache_hits"] == 0
    records = (tmp_path / "records.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(records) == first["cases"] and json.loads(records[0])["x_first"] is not None
    main(argv)
    again = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    assert again["requests_sent"] == 0 and again["cache_hits"] == 2 * again["cases"]
    candidates = tmp_path / "outputs.jsonl"
    candidates.write_text(json.dumps({"id": "r0", "completions": ["{}"]}) + "\n")
    without_records = argv[: argv.index("--records")] + argv[argv.index("--workers") :]
    main([*without_records, "--candidates", str(candidates), "--protocol", "rubric"])
    rubric = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    assert rubric["base"] == "candidates" and rubric["cases"] == 0
