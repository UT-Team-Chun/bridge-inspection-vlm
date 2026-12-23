r"""The expert study's workbooks, key and manifest (docs/paper/oes2027_plan.md, section E).

    cd ml && PYTHONPATH=src:../alg uv run --offline python -m cgm_ml.expert.study \\
        build --config configs/expert_study.yaml --raters R1 R2 R3 --out-dir STUDY
    cd ml && PYTHONPATH=src:../alg uv run --offline python -m cgm_ml.expert.study \\
        pilot --config configs/expert_study.yaml --rater P1 --out-dir PILOT

- **Items** (``study``: eval-core's test-ID part; ``pilot``: val): the rows whose inspector's
  record (``target``) parses with a finding and that have a photograph. The context is the member
  line the models were given (the gold's ``input_text``); the stratum is the gold's damage type x
  degree (no damage is a stratum too).
- **Records**: what each system would hand over, parsed leniently (``parse_completion``) and
  rendered as the rater reads it (``workbook.render_record``): the greedy answer (E1, E7), the
  deployed selection from N samples at calib's k (E14: ``sample_select.selections``, as in H2 and
  H5), and ``inspector``, the row's own record. An answer that is missing or does not parse leaves
  its system out for that item, and with it every pair that needs it.
- **Design** (``assignment.plan_study``): tasks stratified, pairs balanced; with
  ``skip_identical`` a pair is not shown on an item where its two records read the same (the rater
  could only answer 同程度). Attention checks pair an inspector's record with a copy changed by
  the first of ``attention_corruptions`` that applies (``perturb``; by default the damage type
  moved to another family, a change that is plain from the photograph), on items not used as tasks.
- **Blinding**: a workbook shows row numbers, photographs, member lines and records A and B; which
  system wrote which record is only in the key.

``build`` writes ``STUDY/workbooks/<rater>_<nn>.xlsx`` (to hand out), ``STUDY/key.jsonl`` and
``STUDY/manifest.json`` (counts per kind and pair, seed, the SHA-256 of the config and the inputs):
the last two stay with the study owner. ``pilot`` writes one workbook of ``pilot.n_rows`` tasks
from the pilot's rows for one rater (``PILOT/workbooks/<rater>_pilot.xlsx``), with its key and
manifest. Neither overwrites an existing key unless ``--force``.
"""

import argparse
import datetime
import hashlib
import json
import random
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from alg.core.inspection_record.perturb import Corruption, corrupt
from alg.core.inspection_record.schema import FormatError, ParsedOutput, Setting, parse_completion
from alg.core.inspection_record.scoring import gold_from_json
from cgm_ml.eval.judge_meta import reference_text
from cgm_ml.eval.sample_select import read_samples, selections
from cgm_ml.eval.score import read_outputs
from cgm_ml.expert.assignment import (
    CORRUPTED,
    ORIGINAL,
    Candidate,
    KeyRow,
    StudyPlan,
    choose_tasks,
    plan_study,
    write_key,
)
from cgm_ml.expert.workbook import RatingItem, build_workbook, render_record
from cgm_ml.infer.batch_core import load_rows

INSPECTOR = "inspector"
WORKBOOK_TITLE = "専門家評価"
PILOT_TITLE = "専門家評価（試行）"


# ------------------------------------------------------------------------------------- config
@dataclass(frozen=True)
class Sources:
    """One run's rows and the outputs each system wrote on them."""

    items: Path
    subset: dict[str, Any]
    greedy: dict[str, Path]
    samples: dict[str, Path] = field(default_factory=dict)  # the deployed selection's N samples
    k: dict[str, int] = field(default_factory=dict)
    inputs: dict[str, Path] = field(default_factory=dict)  # every file read, for the manifest


@dataclass(frozen=True)
class Config:
    """The study's design and inputs (``configs/expert_study.yaml``)."""

    title: str
    path: Path
    root: Path
    pairs: list[tuple[str, str]]
    study: Sources
    pilot: Sources | None = None
    pilot_rows: int = 10
    n_tasks: int = 200
    overlap: float = 0.2
    duplicate: float = 0.05
    attention: float = 0.05
    per_file: int = 45
    seed: int = 0
    skip_identical: bool = True
    corruptions: tuple[Corruption, ...] = (Corruption.TYPE_OTHER_FAMILY,)


def _sources(raw: Mapping[str, Any], root: Path) -> Sources:
    greedy, samples, k = {}, {}, {}
    inputs = {"items": root / raw["items"]}
    for system, entry in raw["systems"].items():
        greedy[system] = inputs[system] = root / entry["greedy"]
        if "samples" in entry:
            if "k" not in entry:
                msg = f"{system}: samples need the k of the selection"
                raise ValueError(msg)
            samples[system] = inputs[f"{system} samples"] = root / entry["samples"]
            if isinstance(entry["k"], int):
                k[system] = entry["k"]
            else:  # calib's operating_point.json
                inputs[f"{system} k"] = root / entry["k"]
                k[system] = int(json.loads((root / entry["k"]).read_text(encoding="utf-8"))["k"])
    return Sources(root / raw["items"], dict(raw.get("subset") or {}), greedy, samples, k, inputs)


def load_config(path: Path) -> Config:
    """Paths are relative to ``root``, itself relative to the config file."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = (path.parent / raw.get("root", ".")).resolve()
    pairs = [(str(x), str(y)) for x, y in raw["pairs"]]
    if any(x == y for x, y in pairs) or len({frozenset(p) for p in pairs}) != len(pairs):
        msg = f"{path}: pairs must be two different systems, each pair once: {pairs}"
        raise ValueError(msg)
    study = _sources(raw["study"], root)
    trial = _sources(raw["pilot"], root) if raw.get("pilot") else None
    named = {system for pair in pairs for system in pair}
    for sources in (study, trial):
        unknown = named - {*sources.greedy, INSPECTOR} if sources is not None else set()
        if unknown:
            msg = f"{path}: the pairs name systems without outputs: {sorted(unknown)}"
            raise ValueError(msg)
    return Config(
        title=str(raw.get("title", WORKBOOK_TITLE)),
        path=path,
        root=root,
        pairs=pairs,
        study=study,
        pilot=trial,
        pilot_rows=int((raw.get("pilot") or {}).get("n_rows", 10)),
        n_tasks=int(raw.get("n_tasks", 200)),
        overlap=float(raw.get("overlap", 0.2)),
        duplicate=float(raw.get("duplicate", 0.05)),
        attention=float(raw.get("attention", 0.05)),
        per_file=int(raw.get("per_file", 45)),
        seed=int(raw.get("seed", 0)),
        skip_identical=bool(raw.get("skip_identical", True)),
        corruptions=tuple(
            Corruption(c) for c in raw.get("attention_corruptions", ["type_other_family"])
        ),
    )


# ------------------------------------------------------------------------------------ records
@dataclass
class Pool:
    """The items a study can show (with each inspector's record parsed), and what was left out."""

    candidates: list[Candidate] = field(default_factory=list)
    inspector: dict[str, ParsedOutput] = field(default_factory=dict)
    left_out: Counter[str] = field(default_factory=Counter)


def load_items(sources: Sources) -> list[dict[str, Any]]:
    """The subset's rows, image paths resolved against the rows file (``batch_core.load_rows``)."""
    return [
        row
        for row in load_rows(sources.items)
        if all((row.get("meta") or {}).get(k) == v for k, v in sources.subset.items())
    ]


def system_outputs(
    sources: Sources, rows: Sequence[Mapping[str, Any]]
) -> dict[str, dict[str, str]]:
    """Per system, item id -> the answer it hands over: greedy, or the deployed selection."""
    out = {}
    for system, path in sources.greedy.items():
        answers = read_outputs(path)
        if system in sources.samples:
            samples = read_samples(sources.samples[system])
            answers = selections(rows, answers, samples, sources.k[system])
        out[system] = answers
    return out


def inspector_record(row: Mapping[str, Any]) -> str | None:
    """The inspector's record as text: ``target`` (JSON text or an object), else an SFT row's
    assistant message (``judge_meta.reference_text``)."""
    target = row.get("target")
    if isinstance(target, Mapping):
        return json.dumps(target, ensure_ascii=False)
    return reference_text(row)


def rendered(output: ParsedOutput) -> str:
    return render_record(asdict(output))


def build_candidates(
    rows: Sequence[Mapping[str, Any]], outputs: Mapping[str, Mapping[str, str]]
) -> Pool:
    """One candidate per row with a photograph and an inspector's record that parses with a
    finding, holding the record of every system whose answer parses."""
    pool = Pool()
    for row in rows:
        item_id, setting = str(row["id"]), Setting(row["setting"])
        text = inspector_record(row)
        if not text:
            pool.left_out["no_reference"] += 1
            continue
        parsed = parse_completion(text, setting, strict=False)
        if parsed.output is None:
            empty = parsed.error is FormatError.EMPTY_FINDING
            pool.left_out["empty_finding" if empty else "unparsed_reference"] += 1
            continue
        if not row.get("images"):
            pool.left_out["no_image"] += 1
            continue
        records = {INSPECTOR: rendered(parsed.output)}
        for system, answers in outputs.items():
            if item_id not in answers:
                pool.left_out[f"missing_{system}"] += 1
                continue
            output = parse_completion(answers[item_id], setting, strict=False).output
            if output is None:
                pool.left_out[f"unparsed_{system}"] += 1
                continue
            records[system] = rendered(output)
        gold = gold_from_json(row["gold"])
        pool.candidates.append(
            Candidate(
                item_id=item_id,
                image=Path(row["images"][0]),
                context=gold.input_text,
                stratum=f"{gold.damage_type}|{gold.degree}",
                records=records,
            )
        )
        pool.inspector[item_id] = parsed.output
    return pool


def corrupted(
    output: ParsedOutput, corruptions: Sequence[Corruption], seed: int
) -> ParsedOutput | None:
    """The record changed by the first corruption that applies to it, else None."""
    for kind in corruptions:
        changed = corrupt(output, kind, seed)
        if changed is not None:
            return changed
    return None


def attention_pool(
    pool: Pool, used: set[str], corruptions: Sequence[Corruption], seed: int
) -> list[Candidate]:
    """Items not used as tasks, each holding its inspector's record (``original``) and a copy
    changed by the first corruption that applies (``corrupted``)."""
    out = []
    for c in pool.candidates:
        if c.item_id in used:
            continue
        changed = corrupted(pool.inspector[c.item_id], corruptions, seed)
        if changed is None or rendered(changed) == c.records[INSPECTOR]:
            continue
        records = {ORIGINAL: c.records[INSPECTOR], CORRUPTED: rendered(changed)}
        out.append(Candidate(c.item_id, c.image, c.context, c.stratum, records))
    return out


# ------------------------------------------------------------------------------------- plans
def plan_pilot(
    candidates: Sequence[Candidate],
    pairs: Sequence[tuple[str, str]],
    rater: str,
    *,
    n_rows: int,
    seed: int = 0,
    distinct: bool = True,
) -> StudyPlan:
    """One workbook of ``n_rows`` tasks for one rater (stratified, pairs balanced, sides and rows
    in a seeded order); no overlap, duplicates or attention checks."""
    rng = random.Random(f"{seed}|pilot|{rater}")
    tasks = choose_tasks(candidates, pairs, n_rows, seed, distinct=distinct)
    rng.shuffle(tasks)
    stem = f"{rater}_pilot"
    plan = StudyPlan()
    items = []
    for row, (c, (x, y)) in enumerate(tasks, start=1):
        first, second = (x, y) if rng.random() < 0.5 else (y, x)  # noqa: PLR2004 - a fair coin
        items.append(RatingItem(str(row), c.image, c.context, c.records[first], c.records[second]))
        plan.key.append(KeyRow(stem, row, rater, c.item_id, "main", first, second))
    plan.workbooks[stem] = items
    return plan


def pair_population(
    candidates: Sequence[Candidate], pairs: Sequence[tuple[str, str]]
) -> dict[str, dict[str, int]]:
    """Per pair: the items holding both records, and how many of them read the same."""
    out = {}
    for x, y in pairs:
        both = [c for c in candidates if x in c.records and y in c.records]
        identical = sum(c.records[x] == c.records[y] for c in both)
        out[f"{x} vs {y}"] = {"both": len(both), "identical": identical}
    return out


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative(path: Path, root: Path) -> str:
    return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)


def manifest(
    config: Config,
    sources: Sources,
    plan: StudyPlan,
    pool: Pool,
    *,
    mode: str,
    raters: Sequence[str],
    rows: int,
    attention_items: int = 0,
) -> dict[str, Any]:
    """What was built from what: counts per kind and pair, the design, the inputs' digests."""
    names = {frozenset(p): f"{p[0]} vs {p[1]}" for p in config.pairs}
    by_pair: dict[str, Counter[str]] = {name: Counter() for name in names.values()}
    for k in plan.key:
        name = names.get(frozenset((k.system_a, k.system_b)))
        if name is not None:
            by_pair[name][k.kind] += 1
    stratum = {c.item_id: c.stratum for c in pool.candidates}
    strata = Counter(stratum[k.item_id] for k in plan.key if k.kind == "main")
    return {
        "mode": mode,
        "title": config.title,
        "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "config": config.path.name,
        "config_sha256": _sha256(config.path),
        "inputs": {
            name: {"path": _relative(path, config.root), "sha256": _sha256(path)}
            for name, path in sources.inputs.items()
        },
        "seed": config.seed,
        "raters": list(raters),
        "pairs": [list(p) for p in config.pairs],
        "design": {
            "n_tasks": config.pilot_rows if mode == "pilot" else config.n_tasks,
            "overlap": config.overlap if mode == "build" else 0.0,
            "duplicate": config.duplicate if mode == "build" else 0.0,
            "attention": config.attention if mode == "build" else 0.0,
            "per_file": config.per_file,
            "skip_identical": config.skip_identical,
            "attention_corruptions": [c.value for c in config.corruptions],
        },
        "k": sources.k,
        "items": {
            "rows": rows,
            "candidates": len(pool.candidates),
            "left_out": dict(sorted(pool.left_out.items())),
        },
        "pair_population": pair_population(pool.candidates, config.pairs),
        "attention_pool": attention_items,
        "rows": len(plan.key),
        "kinds": dict(sorted(Counter(k.kind for k in plan.key).items())),
        "by_pair": {name: dict(sorted(c.items())) for name, c in by_pair.items()},
        "strata": dict(sorted(strata.items())),
        "workbooks": {stem: len(items) for stem, items in plan.workbooks.items()},
    }


def _check_out_dir(out_dir: Path, raters: Sequence[str], *, force: bool) -> None:
    for rater in raters:
        if not re.fullmatch(r"[\w-]+", rater):
            msg = f"rater {rater!r}: use letters, digits, - or _ (it names the files)"
            raise ValueError(msg)
    if len(set(raters)) != len(raters):
        msg = f"a rater is named twice: {list(raters)}"
        raise ValueError(msg)
    key = out_dir / "key.jsonl"
    if key.exists() and not force:
        msg = f"{key} exists (its workbooks may be out already); pass --force to rebuild"
        raise FileExistsError(msg)


def write_plan(
    plan: StudyPlan, out_dir: Path, *, title: str, summary: Mapping[str, Any]
) -> list[Path]:
    """The workbooks (``out_dir/workbooks``), the key and the manifest; returns the workbooks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = [
        build_workbook(items, out_dir / "workbooks" / f"{stem}.xlsx", title=f"{title} {stem}")
        for stem, items in plan.workbooks.items()
    ]
    write_key(plan.key, out_dir / "key.jsonl")
    (out_dir / "manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    stale = sorted(set((out_dir / "workbooks").glob("*.xlsx")) - set(written))
    if stale:
        print(f"not part of this build (do not hand out): {[p.name for p in stale]}")
    return written


def build(
    config: Config, raters: Sequence[str], out_dir: Path, *, force: bool = False
) -> dict[str, Any]:
    """The study: every rater's workbooks, the key and the manifest (returned)."""
    _check_out_dir(out_dir, raters, force=force)
    rows = load_items(config.study)
    pool = build_candidates(rows, system_outputs(config.study, rows))
    tasks = choose_tasks(
        pool.candidates, config.pairs, config.n_tasks, config.seed, distinct=config.skip_identical
    )
    used = {c.item_id for c, _ in tasks}
    checks = attention_pool(pool, used, config.corruptions, config.seed)
    plan = plan_study(
        pool.candidates,
        config.pairs,
        raters,
        n_tasks=config.n_tasks,
        attention_pool=checks,
        overlap=config.overlap,
        duplicate=config.duplicate,
        attention=config.attention,
        per_file=config.per_file,
        seed=config.seed,
        distinct=config.skip_identical,
    )
    if {k.item_id for k in plan.key if k.kind == "main"} != used:  # the same seeded choice
        msg = "the plan's tasks differ from the tasks the attention checks avoid"
        raise RuntimeError(msg)
    summary = manifest(
        config,
        config.study,
        plan,
        pool,
        mode="build",
        raters=raters,
        rows=len(rows),
        attention_items=len(checks),
    )
    write_plan(plan, out_dir, title=WORKBOOK_TITLE, summary=summary)
    return summary


def pilot(config: Config, rater: str, out_dir: Path, *, force: bool = False) -> dict[str, Any]:
    """The pilot: one workbook of the pilot's rows for one rater, its key and manifest."""
    if config.pilot is None:
        msg = f"{config.path} has no pilot section"
        raise ValueError(msg)
    _check_out_dir(out_dir, [rater], force=force)
    rows = load_items(config.pilot)
    pool = build_candidates(rows, system_outputs(config.pilot, rows))
    plan = plan_pilot(
        pool.candidates,
        config.pairs,
        rater,
        n_rows=config.pilot_rows,
        seed=config.seed,
        distinct=config.skip_identical,
    )
    summary = manifest(
        config, config.pilot, plan, pool, mode="pilot", raters=[rater], rows=len(rows)
    )
    write_plan(plan, out_dir, title=PILOT_TITLE, summary=summary)
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    study = commands.add_parser("build", help="every rater's workbooks, the key and the manifest")
    study.add_argument("--raters", nargs="+", required=True)
    trial = commands.add_parser("pilot", help="one workbook of the pilot's rows for one rater")
    trial.add_argument("--rater", required=True)
    for command in (study, trial):
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--out-dir", type=Path, required=True)
        command.add_argument("--force", action="store_true", help="rebuild over an existing key")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    try:
        if args.command == "build":
            summary = build(config, args.raters, args.out_dir, force=args.force)
        else:
            summary = pilot(config, args.rater, args.out_dir, force=args.force)
    except FileExistsError as exc:
        raise SystemExit(str(exc)) from None
    shown = {k: summary[k] for k in ("items", "rows", "kinds", "by_pair", "workbooks")}
    print(json.dumps(shown, ensure_ascii=False, indent=1))
    print(
        f"wrote {args.out_dir / 'workbooks'} (to hand out), key.jsonl and manifest.json "
        "(keep these two with the study owner)"
    )


if __name__ == "__main__":
    main()
