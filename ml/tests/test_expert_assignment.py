"""Expert study design: task choice, blinding, overlap, duplicates, attention checks, collection."""

from collections import Counter
from pathlib import Path

import pytest
from openpyxl import load_workbook
from PIL import Image

from alg.core.training.enums import Rating, ReasonTag
from cgm_ml.expert.assignment import (
    CORRUPTED,
    MIN_DUPLICATE_GAP,
    ORIGINAL,
    Candidate,
    choose_tasks,
    collect,
    plan_study,
    read_key,
    write_key,
)
from cgm_ml.expert.workbook import Answer, build_workbook, read_workbook

PAIRS = [("zero_shot", "sft"), ("sft", "inspector")]
RATERS = ["r1", "r2", "r3"]


@pytest.fixture
def photo(tmp_path: Path) -> Path:
    path = tmp_path / "photo.jpg"
    Image.new("RGB", (64, 48), (120, 120, 120)).save(path)
    return path


def candidates(photo: Path, n: int = 60) -> list[Candidate]:
    strata = ["腐食|high", "腐食|low", "ひびわれ|low", "損傷なし|none"]
    return [
        Candidate(
            item_id=f"i{i}",
            image=photo,
            context=f"部材: 主桁 {i}",
            stratum=strata[i % len(strata)],
            records={s: f"{s} の記録 {i}" for s in ("zero_shot", "sft", "inspector")},
        )
        for i in range(n)
    ]


def attention_pool(photo: Path, n: int = 10) -> list[Candidate]:
    return [
        Candidate(f"a{i}", photo, "部材: 床版", "check", {ORIGINAL: "原文", CORRUPTED: "崩した文"})
        for i in range(n)
    ]


def test_tasks_balance_strata_and_pairs_and_use_each_item_once(photo: Path) -> None:
    tasks = choose_tasks(candidates(photo), PAIRS, 40, seed=1)
    assert len(tasks) == 40 and len({c.item_id for c, _ in tasks}) == 40
    assert set(Counter(c.stratum for c, _ in tasks).values()) == {10}
    assert Counter(pair for _, pair in tasks) == {PAIRS[0]: 20, PAIRS[1]: 20}
    partial = [Candidate("p", photo, "", "s", {"sft": "x", "inspector": "y"})]
    assert choose_tasks(partial, PAIRS, 5, seed=0) == [(partial[0], PAIRS[1])]
    assert choose_tasks([], PAIRS, 5, seed=0) == []
    lonely = Candidate("u", photo, "", "s", {"zero_shot": "x"})  # no pair has both systems
    assert choose_tasks([lonely], PAIRS, 5, seed=0) == []


def test_tasks_skip_identical_records_and_keep_pairs_balanced(photo: Path) -> None:
    pairs = [("x", "y"), ("y", "z")]
    items = [  # x and y wrote the same record on three items in four
        Candidate(
            f"i{i}",
            photo,
            "",
            f"s{i % 2}",
            {
                "x": f"x{i}" if i % 4 == 0 else "same",
                "y": f"y{i}" if i % 4 == 0 else "same",
                "z": f"z{i}",
            },
        )
        for i in range(40)
    ]
    loose = choose_tasks(items, pairs, 16, seed=0)
    assert any(c.records["x"] == c.records["y"] for c, pair in loose if pair == pairs[0])
    tasks = choose_tasks(items, pairs, 16, seed=0, distinct=True)
    assert Counter(pair for _, pair in tasks) == {pairs[0]: 8, pairs[1]: 8}
    assert all(c.records[a] != c.records[b] for c, (a, b) in tasks)
    more = choose_tasks(items, pairs, 30, seed=0, distinct=True)  # x-y has 10 items only
    assert Counter(pair for _, pair in more) == {pairs[0]: 10, pairs[1]: 20}
    assert len({c.item_id for c, _ in more}) == 30  # noqa: PLR2004
    with pytest.raises(ValueError, match="named twice"):
        plan_study(candidates(photo), PAIRS, ["r1", "r1"], n_tasks=5)


def test_every_rater_gets_every_pair(photo: Path) -> None:
    # as many raters as pairs: dealing tasks in turn would give each rater a single pair
    three = [("zero_shot", "sft"), ("sft", "inspector"), ("zero_shot", "inspector")]
    for seed in range(5):
        plan = plan_study(candidates(photo), three, RATERS, n_tasks=60, seed=seed)
        mains = [k for k in plan.key if k.kind == "main"]
        cells = Counter((k.rater, frozenset((k.system_a, k.system_b))) for k in mains)
        assert len(cells) == len(RATERS) * len(three)  # every rater sees every pair
        assert max(cells.values()) - min(cells.values()) <= 2  # noqa: PLR2004
        assert set(Counter(k.rater for k in mains).values()) == {20}
        seconds = Counter(k.rater for k in plan.key if k.kind == "overlap")
        assert sum(seconds.values()) == 12 and min(seconds.values()) >= 3  # noqa: PLR2004


def test_plan_layout_and_key(photo: Path, tmp_path: Path) -> None:
    plan = plan_study(
        candidates(photo),
        PAIRS,
        RATERS,
        n_tasks=60,
        attention_pool=attention_pool(photo),
        per_file=15,
        seed=3,
    )
    kinds = Counter(k.kind for k in plan.key)
    assert kinds["main"] == 60 and kinds["overlap"] == 12
    assert kinds["attention"] == 3 * 2 and kinds["duplicate"] == 3 * 2
    assert all(len(rows) <= 15 for rows in plan.workbooks.values())
    assert sum(len(rows) for rows in plan.workbooks.values()) == len(plan.key)
    for x, y in PAIRS:  # each pair shows either system as A about half the time
        shown = [
            k.system_a == x
            for k in plan.key
            if k.kind == "main" and {k.system_a, k.system_b} == {x, y}
        ]
        assert len(shown) == 30 and 8 <= sum(shown) <= 22
    main_raters = {k.item_id: k.rater for k in plan.key if k.kind == "main"}
    assert all(main_raters[k.item_id] != k.rater for k in plan.key if k.kind == "overlap")
    order = {rater: [k for k in plan.key if k.rater == rater] for rater in RATERS}
    for rows in order.values():
        position = {(k.item_id, k.kind): i for i, k in enumerate(rows)}
        for i, k in enumerate(rows):
            if k.kind == "duplicate":
                first = rows[position[k.item_id, "main"]]
                assert (k.system_a, k.system_b) == (first.system_b, first.system_a)
                assert i - position[k.item_id, "main"] >= min(MIN_DUPLICATE_GAP, len(rows) // 2)
            if k.kind == "attention":
                assert k.expected == ("A" if k.system_a == ORIGINAL else "B")
    again = plan_study(
        candidates(photo),
        PAIRS,
        RATERS,
        n_tasks=60,
        attention_pool=attention_pool(photo),
        per_file=15,
        seed=3,
    )
    assert again.key == plan.key  # seeded
    key_path = tmp_path / "key.jsonl"
    write_key(plan.key, key_path)
    assert read_key(key_path) == plan.key
    with pytest.raises(ValueError, match="two raters"):
        plan_study(candidates(photo), PAIRS, ["solo"], n_tasks=5)
    bare = plan_study(candidates(photo), PAIRS, RATERS, n_tasks=9, duplicate=0, attention=0)
    assert Counter(k.kind for k in bare.key) == {"main": 9, "overlap": 2}


def test_collect_maps_answers_back_to_systems(photo: Path, tmp_path: Path) -> None:
    plan = plan_study(
        candidates(photo, 12),
        PAIRS,
        RATERS[:2],
        n_tasks=8,
        attention_pool=attention_pool(photo, 4),
        seed=5,
    )
    stem, rows = next(iter(plan.workbooks.items()))
    path = build_workbook(rows, tmp_path / f"{stem}.xlsx", title=stem)
    ws = load_workbook(path)["評価"]  # a rater picks A everywhere, judges A usable, B not
    for line in range(2, len(rows) + 2):
        ws.cell(line, 6, "A")
        ws.cell(line, 7, "そのまま使える")
        ws.cell(line, 8, "使えない")
        ws.cell(line, 10, "程度")
    filled = tmp_path / f"{stem}_filled.xlsx"
    ws.parent.save(filled)
    answers = {stem: read_workbook(filled)}
    own = [k for k in plan.key if k.workbook == stem]
    judged = collect(own, answers)
    assert len(judged) == len(own) and all(j.complete for j in judged)
    for k, j in zip(own, judged, strict=True):
        assert j.winner == k.system_a
        assert j.ratings == {k.system_a: Rating.ACCEPT, k.system_b: Rating.REJECT}
        assert j.problems[k.system_b] is ReasonTag.WRONG_SEVERITY
        if k.kind == "attention":
            assert j.attention_passed is (k.expected == "A")
        else:
            assert j.attention_passed is None
    blank = [Answer(str(k.row), "同程度", None, None, None, None, None, False) for k in own]
    tied = collect(own, {stem: blank})
    assert all(j.winner == "tie" and not j.complete for j in tied)
    with pytest.raises(ValueError, match="no answer row"):
        collect(own, {stem: blank[1:]})
