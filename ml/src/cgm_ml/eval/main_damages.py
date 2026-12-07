r"""The main damages one at a time, for the JSCE paper (after G4, at the co-author's request:
pre-registration change log 2026-10-25): deck-slab cracking, steel corrosion and steel cracking.

    cd ml && PYTHONPATH=src:../alg uv run --group dev \\
        python -m cgm_ml.eval.main_damages --config configs/main_damages_test_id.yaml \\
        --out ../docs/research/measurements/jsce/test_id/main_damages

For each damage type of the config (``types``), on the split's photographs recorded with it:

1. the records: photographs, sites, grades, members, and among those with a previous grade the ones
   whose grade changed;
2. every system (``systems``, scored as in the main table, ``score.score_rows``): recall of the type
   (its records answered with it) and precision (its answers whose record is it);
3. each fine-tuned model (``fine_tuned``): on the type's records it answers with the type, grade
   agreement (exact and QWK) and the shares answered milder and more severe than recorded; on all
   the type's records, the severe under-call rate (the main table's definition);
4. pooled over the fine-tuned models, the recorded grade by the answer (a grade of the type, another
   type of its group, another group, no damage, unreadable), per model;
5. recall of each fine-tuned model per member class with at least ``min_member`` of the photographs;
6. grade agreement with the record of copying the previous grade and of each fine-tuned model, where
   the previous grade is known and where the finding states no progression (``agreement``'s
   ``records_ceiling`` on the type's photographs);
7. the main wrong answers on the type's records and the main records behind the fine-tuned models'
   wrong answers of the type, per model.

Examples: in id order among the eval-core photographs recorded with a finding, without a blackboard
(the blackboard check's outputs, ``blackboard`` in the config), (i) the first that every fine-tuned
model answers with the recorded type and grade, (ii) the first that every one answers with the type
and none with the grade, (iii) the first that none answers within the type's group; taken from the
rest of the split when the eval core has none. Intervals: site-clustered bootstrap from per-site
counts (``meta.cluster``), as in ``agreement``. Writes ``main_damages.json`` and ``main_damages.md``.
"""

import argparse
import json
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from alg.core.inspection_record.schema import DEGREES
from alg.core.inspection_record.taxonomy import NO_DAMAGE, same_family
from cgm_ml.eval.agreement import (
    INVALID,
    _as_dict,
    _grade,
    _grade_agreement,
    _per_site,
    _ratio,
    predicted_type,
    records_ceiling,
)
from cgm_ml.eval.score import ScoredRow, read_outputs, score_rows
from cgm_ml.eval.statistics import bootstrap_metric

TOP = 5
SAME_GROUP, OTHER_GROUP, NO_ANSWER = "same group", "other group", "unreadable"


@dataclass(frozen=True)
class Config:
    """The damage types, the systems (id -> outputs) on one split's items and which are fine-tuned."""

    title: str
    items: Path
    types: tuple[str, ...]
    systems: dict[str, Path]
    labels: dict[str, str]
    fine_tuned: tuple[str, ...]
    n_boot: int = 2_000
    min_member: int = 30
    blackboard: Path | None = None


def load_config(path: Path) -> Config:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = (path.parent / raw.get("root", ".")).resolve()
    systems = {sid: root / out for sid, out in raw["systems"].items()}
    fine_tuned = tuple(raw["fine_tuned"])
    missing = [sid for sid in fine_tuned if sid not in systems]
    if missing:
        msg = f"fine-tuned systems without outputs: {missing}"
        raise ValueError(msg)
    return Config(
        title=raw["title"],
        items=root / raw["items"],
        types=tuple(raw["types"]),
        systems=systems,
        labels={sid: raw.get("labels", {}).get(sid, sid) for sid in systems},
        fine_tuned=fine_tuned,
        n_boot=int(raw.get("n_boot", 2_000)),
        min_member=int(raw.get("min_member", 30)),
        blackboard=root / raw["blackboard"] if raw.get("blackboard") else None,
    )


def _rate(
    hit: Sequence[bool], inside: Sequence[bool], clusters: Sequence[str], n_boot: int, seed: int
) -> dict[str, Any]:
    """The share of ``hit`` among ``inside``, with its site-bootstrap interval and count."""
    if not any(inside):
        return {"estimate": float("nan"), "low": float("nan"), "high": float("nan"), "n": 0}
    rows = [[float(h and i), float(i)] for h, i in zip(hit, inside, strict=True)]
    interval = bootstrap_metric(_per_site(rows, clusters), _ratio, n_boot=n_boot, seed=seed)
    return _as_dict(interval) | {"n": int(sum(inside))}


def answer_kind(row: ScoredRow, damage_type: str) -> str:
    """How an answer reads a record of ``damage_type``: its grade when it names the type, else
    another type of the type's group, another group, no damage or unreadable."""
    pred = predicted_type(row)
    if pred == damage_type:
        return row.score.pred_degree or NO_ANSWER
    if pred == INVALID:
        return NO_ANSWER
    if pred == NO_DAMAGE:
        return NO_DAMAGE
    return SAME_GROUP if same_family(pred, damage_type) else OTHER_GROUP


def member_of(item: Mapping[str, Any]) -> str:
    gold = json.loads(item["gold"])
    return str((item.get("meta") or {}).get("member") or gold.get("member_class") or "?")


def analyse_type(
    damage_type: str,
    items: Sequence[Mapping[str, Any]],
    scored: Mapping[str, Sequence[ScoredRow]],
    fine_tuned: Sequence[str],
    *,
    n_boot: int,
    min_member: int,
    seed: int = 0,
) -> dict[str, Any]:
    """Quantities 1-7 of the module's docstring for one damage type."""
    clusters = [str((it.get("meta") or {}).get("cluster", it["id"])) for it in items]
    first = next(iter(scored.values()))
    inside = [r.gold_type == damage_type for r in first]
    idx = [i for i, x in enumerate(inside) if x]
    sites = [clusters[i] for i in idx]
    metas = [items[i].get("meta") or {} for i in idx]
    previous = [m.get("previous_degree") for m in metas]
    with_previous = [i for i, p in zip(idx, previous, strict=True) if p in DEGREES]
    changed = sum(
        items[i]["meta"]["previous_degree"] != first[i].gold_degree for i in with_previous
    )
    biggest = Counter(sites).most_common(1)
    records = {
        "photos": len(idx), "sites": len(set(sites)),
        "largest_site_photos": biggest[0][1] if biggest else 0,
        "grades": dict(sorted(Counter(first[i].gold_degree for i in idx).items())),
        "members": Counter(member_of(items[i]) for i in idx).most_common(),
        "with_previous": len(with_previous), "grade_changed": changed,
    }  # fmt: skip
    # 2. recall and precision of every system
    systems = {}
    for sid, rows in scored.items():
        answered = [predicted_type(r) == damage_type for r in rows]
        systems[sid] = {
            "recall": _rate(answered, inside, clusters, n_boot, seed),
            "precision": _rate(inside, answered, clusters, n_boot, seed),
        }
    # 3. grades of the fine-tuned models
    grades = {}
    for sid in fine_tuned:
        rows = scored[sid]
        right = [i for i in idx if predicted_type(rows[i]) == damage_type]
        gold = [DEGREES.index(rows[i].gold_degree) for i in right]
        answer = [_grade(rows[i]) for i in right]
        right_sites = [clusters[i] for i in right]
        everyone = [True] * len(right)
        severe = [rows[i].score.severe_gold for i in idx]
        missed = [rows[i].score.undercall or (rows[i].score.severe_gold and not rows[i].score.format_ok)
                  for i in idx]  # fmt: skip
        grades[sid] = {
            "type_right": len(right),
            **(_grade_agreement(gold, answer, right_sites, n_boot, seed) if right else {}),
            "milder": _rate([a < g for a, g in zip(answer, gold, strict=True)], everyone,
                            right_sites, n_boot, seed),
            "more_severe": _rate([a > g for a, g in zip(answer, gold, strict=True)], everyone,
                                 right_sites, n_boot, seed),
            "severe_undercall": _rate(missed, severe, sites, n_boot, seed),
        }  # fmt: skip
    # 4. the recorded grade by the answer, per fine-tuned model
    table: Counter[tuple[str, str]] = Counter()
    for sid in fine_tuned:
        table.update((scored[sid][i].gold_degree, answer_kind(scored[sid][i], damage_type))
                     for i in idx)  # fmt: skip
    by_grade = {f"{g}|{k}": n / len(fine_tuned) for (g, k), n in sorted(table.items())}
    # 5. recall per member class
    members = [member_of(items[i]) for i in idx]
    by_member: dict[str, Any] = {}
    for member, n in Counter(members).most_common():
        if n < min_member:
            break
        keep = [m == member for m in members]
        by_member[member] = {
            sid: _rate([predicted_type(scored[sid][i]) == damage_type for i in idx], keep, sites,
                       n_boot, seed)
            for sid in fine_tuned
        }  # fmt: skip
    # 6. against copying the previous grade
    ceiling = records_ceiling({sid: [scored[sid][i] for i in idx] for sid in fine_tuned},
                              [items[i] for i in idx], sites, n_boot, seed)  # fmt: skip
    # 7. the main wrong answers and the records behind wrong answers of the type
    wrong: Counter[str] = Counter()
    false: Counter[str] = Counter()
    for sid in fine_tuned:
        rows = scored[sid]
        wrong.update(
            predicted_type(rows[i]) for i in idx if predicted_type(rows[i]) != damage_type
        )
        false.update(r.gold_type for r in rows
                     if predicted_type(r) == damage_type and r.gold_type != damage_type)  # fmt: skip
    k = len(fine_tuned)
    return {
        "records": records, "systems": systems, "grades": grades, "by_grade": by_grade,
        "by_member": by_member, "ceiling": ceiling,
        "wrong_answers": [{"answer": a, "per_model": n / k} for a, n in wrong.most_common(TOP)],
        "false_answers": [{"record": g, "per_model": n / k} for g, n in false.most_common(TOP)],
    }  # fmt: skip


Rule = Callable[[int], bool]


def choose_examples(
    damage_type: str,
    items: Sequence[Mapping[str, Any]],
    scored: Mapping[str, Sequence[ScoredRow]],
    fine_tuned: Sequence[str],
    skip: set[str],
) -> dict[str, Any]:
    """The three examples of the type (module docstring), each with its id, the eval-core flag and
    the fine-tuned models' answers (type, grade)."""
    candidates = [i for i, it in enumerate(items)
                  if scored[fine_tuned[0]][i].gold_type == damage_type and it.get("target")
                  and str(it["id"]) not in skip]  # fmt: skip
    core = sorted((i for i in candidates if (items[i].get("meta") or {}).get("eval_core")),
                  key=lambda i: str(items[i]["id"]))  # fmt: skip
    rest = sorted((i for i in candidates if not (items[i].get("meta") or {}).get("eval_core")),
                  key=lambda i: str(items[i]["id"]))  # fmt: skip

    def answers(i: int) -> list[tuple[str, str]]:
        return [(predicted_type(scored[s][i]), scored[s][i].score.pred_degree or "")
                for s in fine_tuned]  # fmt: skip

    def gold_grade(i: int) -> str:
        return scored[fine_tuned[0]][i].gold_degree

    rules: dict[str, Rule] = {
        "right": lambda i: all(t == damage_type and d == gold_grade(i) for t, d in answers(i)),
        "grade": lambda i: all(t == damage_type for t, _ in answers(i))
        and not any(d == gold_grade(i) for _, d in answers(i)),
        "group": lambda i: not any(t == damage_type or same_family(t, damage_type)
                                   for t, _ in answers(i)),
    }  # fmt: skip
    out: dict[str, Any] = {}
    for role, rule in rules.items():
        chosen = next((i for i in core if rule(i)), None)
        from_core = chosen is not None
        if chosen is None:
            chosen = next((i for i in rest if rule(i)), None)
        if chosen is None:
            out[role] = None
            continue
        out[role] = {"id": str(items[chosen]["id"]), "eval_core": from_core,
                     "grade": gold_grade(chosen), "answers": answers(chosen)}  # fmt: skip
    return out


def with_blackboard(path: Path) -> set[str]:
    """Ids the blackboard check answered "blackboard": true for (as ``make_jsce_examples``)."""
    out = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            if re.search(r'"blackboard"\s*:\s*true', (record.get("completions") or [""])[0]):
                out.add(str(record["id"]))
    return out


def evaluate(config: Config) -> dict[str, Any]:
    items = [json.loads(line) for line in config.items.read_text(encoding="utf-8").splitlines()
             if line.strip()]  # fmt: skip
    scored = {sid: score_rows(items, read_outputs(path)) for sid, path in config.systems.items()}
    skip = with_blackboard(config.blackboard) if config.blackboard else set()
    report: dict[str, Any] = {"title": config.title, "photos": len(items), "n_boot": config.n_boot,
                              "labels": config.labels, "fine_tuned": list(config.fine_tuned),
                              "blackboard_skipped": len(skip), "types": {}}  # fmt: skip
    for damage_type in config.types:
        result = analyse_type(damage_type, items, scored, config.fine_tuned,
                              n_boot=config.n_boot, min_member=config.min_member)  # fmt: skip
        result["examples"] = choose_examples(damage_type, items, scored, config.fine_tuned, skip)
        report["types"][damage_type] = result
    return report


def _pct(d: Mapping[str, Any] | None) -> str:
    if not d or d.get("n") == 0 or not np.isfinite(d["estimate"]):
        return "—"
    return f"{d['estimate'] * 100:.1f} ({d['low'] * 100:.1f}–{d['high'] * 100:.1f})"


def render(report: Mapping[str, Any]) -> str:
    labels = report["labels"]
    lines = [f"# {report['title']}", ""]
    for damage_type, r in report["types"].items():
        rec = r["records"]
        lines += [f"## {damage_type}", "",
                  f"- {rec['photos']} photographs, {rec['sites']} sites (largest {rec['largest_site_photos']}), "
                  f"grades {rec['grades']}, {rec['grade_changed']} of {rec['with_previous']} changed grade",
                  f"- members: {rec['members'][:6]}", "",
                  "| system | recall % | precision % |", "|---|---|---|"]  # fmt: skip
        for sid, s in r["systems"].items():
            lines.append(f"| {labels[sid]} | {_pct(s['recall'])} | {_pct(s['precision'])} |")
        lines += ["", "| fine-tuned | type right | grade exact % | QWK | milder % | more severe % "
                  "| severe under-call % |", "|---|---|---|---|---|---|---|"]  # fmt: skip
        for sid, g in r["grades"].items():
            qwk = g.get("qwk")
            q = f"{qwk['estimate']:.3f}" if qwk else "—"
            lines.append(f"| {labels[sid]} | {g['type_right']} | {_pct(g.get('exact'))} | {q} | "
                         f"{_pct(g['milder'])} | {_pct(g['more_severe'])} | "
                         f"{_pct(g['severe_undercall'])} |")  # fmt: skip
        lines += ["", f"- recorded grade by answer (per model): {r['by_grade']}",
                  f"- wrong answers: {r['wrong_answers']}",
                  f"- records behind wrong answers of the type: {r['false_answers']}",
                  f"- examples: {r['examples']}", ""]  # fmt: skip
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    report = evaluate(load_config(args.config))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "main_damages.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    (args.out / "main_damages.md").write_text(render(report), encoding="utf-8")
    print(f"wrote {args.out / 'main_damages.json'}")


if __name__ == "__main__":
    main()
