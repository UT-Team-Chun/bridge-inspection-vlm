r"""H5 on one evaluation set: do E14's records read better than E7's? (pre-registration §5, H5;
the procedure fixed in its change log of 2026-10-21, before any test result.)

    cd ml && PYTHONPATH=src:../alg uv run python -m cgm_ml.eval.h5 \\
        --config configs/h5_val.yaml --out ../docs/research/measurements/oes2027_h5/val

- **Records**: what each system would hand over, as in H2: E14's selection from 8 at calib's k
  and E7's greedy answer, both rendered in the canonical key order, as the judge saw records in
  its validation (``cgm_ml.eval.judge_meta``). A record that does not parse is left out (counted).
- **Judges**: every judge of the config, in both orders, against the inspector's record as the
  reference (``Judge.pairwise_both``); identical records are a tie without a call. Per dimension a
  photograph is a win for E14 or for E7 when both orders choose it, else undecided (a tie, the
  orders disagreeing, or an unreadable reply). Only the dimensions a judge was validated on are
  read (``trusted`` in its validation report on val).
- **Statistic**: E14's win rate among the photographs decided on that dimension, with a
  cluster-bootstrap interval over sites (``meta.cluster``) and a one-sided p: the share of
  replicates at or below 0.5.
- **The test** (secondary family, BH; given to ``cgm_ml.eval.hypotheses --h5``): the primary
  judge's win rate on ``overall`` if the judge is trusted there, else on ``faithfulness`` if
  trusted, else none (H5 then stays out of the family). The other dimensions and the second judge
  (a check that H5 does not hang on the choice of judge) are reported beside it.
- **Greedy against greedy** (descriptive, added after the val dry run of 2026-10-21 and before any
  test result): the primary judge on E14's greedy records against E7's, which separates what RL
  did to the writing from what the selection rule does (it takes the most severe of 8 answers).
- **Facts** (exploratory: the extractor missed its precision bar on val, §6): the damage types the
  LLM extractor reads in each finding; per system, the share of records naming a type outside the
  reference's families (a claim the record does not back) and the share whose finding does not
  name its own label's family; E14 - E7 paired, with intervals.

Writes ``h5.json`` and ``h5.md`` (counts and rates only) and, with ``--records``, the verdicts per
photograph. Test outputs stay sealed until G4: point the config at val until then.
"""

import argparse
import datetime
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

from alg.core.inspection_record.schema import (
    ParsedOutput,
    Setting,
    parse_completion,
    render_output,
)
from alg.core.inspection_record.scoring import GoldRecord, gold_from_json
from alg.core.inspection_record.taxonomy import NO_DAMAGE, family_of
from cgm_ml.eval.facts_llm import extract
from cgm_ml.eval.judge import (
    DIMENSIONS,
    BudgetReached,
    Judge,
    JudgeCache,
    JudgeConfig,
    JudgeParseError,
    QuotaExhausted,
    run_parallel,
    spend,
)
from cgm_ml.eval.judge_meta import reference_text
from cgm_ml.eval.sample_select import read_samples, selections
from cgm_ml.eval.score import read_outputs
from cgm_ml.eval.statistics import Interval, metric_replicates, paired_bootstrap

TEST_ORDER = ("overall", "faithfulness")  # the first the primary judge is trusted on is tested
OUTCOMES = ("E14", "E7", "undecided", "identical")
LEVEL = 0.5


@dataclass(frozen=True)
class JudgeSpec:
    """One judge of the analysis and where its validation report is."""

    name: str
    config: JudgeConfig
    cache: Path
    validation: Path
    primary: bool = False


@dataclass(frozen=True)
class Config:
    title: str
    items: Path
    subset: dict[str, Any]
    e14_greedy: Path
    e14_samples: Path
    e14_k: int
    e7_greedy: Path
    judges: list[JudgeSpec]
    facts: str | None = None
    greedy_too: bool = False  # also judge E14's greedy records against E7's (primary judge)
    n_boot: int = 10_000
    workers: int = 8
    note: str = ""


def _k(value: Any, root: Path) -> int:  # noqa: ANN401 - a number or a path from YAML
    if isinstance(value, int):
        return value
    return int(json.loads((root / value).read_text(encoding="utf-8"))["k"])


def load_config(path: Path) -> Config:
    """Paths are relative to ``root`` (itself relative to the file); a judge's ``validation`` is
    relative to the file."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = (path.parent / raw.get("root", ".")).resolve()
    judges = []
    for entry in raw["judges"]:
        config = JudgeConfig(
            base_url=entry["base_url"],
            model=entry["name"],
            max_tokens=int(entry.get("max_tokens", 8192)),
            allow_external=bool(entry.get("allow_external", False)),
            provider=entry["provider"],
            price_in=float(entry.get("price_in", 0.0)),
            price_out=float(entry.get("price_out", 0.0)),
            max_usd=entry.get("max_usd"),
            effort=entry.get("effort"),
        )
        judges.append(
            JudgeSpec(
                name=entry["name"],
                config=config,
                cache=root / entry["cache"],
                validation=(path.parent / entry["validation"]).resolve(),
                primary=bool(entry.get("primary", False)),
            )
        )
    if sum(j.primary for j in judges) != 1:
        msg = f"{path}: exactly one judge must be primary"
        raise ValueError(msg)
    names = [j.name for j in judges]
    if raw.get("facts") and raw["facts"] not in names:
        msg = f"{path}: the fact extractor {raw['facts']} is not one of the judges {names}"
        raise ValueError(msg)
    return Config(
        title=raw["title"],
        items=root / raw["items"],
        subset=dict(raw.get("subset") or {}),
        e14_greedy=root / raw["E14"]["greedy"],
        e14_samples=root / raw["E14"]["samples"],
        e14_k=_k(raw["E14"]["k"], root),
        e7_greedy=root / raw["E7"]["greedy"],
        judges=judges,
        facts=raw.get("facts"),
        greedy_too=bool(raw.get("greedy_too", False)),
        n_boot=int(raw.get("n_boot", 10_000)),
        workers=int(raw.get("workers", 8)),
        note=str(raw.get("note", "")),
    )


# ------------------------------------------------------------------------------------ records
@dataclass(frozen=True)
class Pair:
    """The two records of one photograph, as the judge sees them."""

    id: str
    cluster: str
    context: str
    reference: str
    gold: GoldRecord
    e14: str
    e7: str
    e14_output: ParsedOutput
    e7_output: ParsedOutput


@dataclass
class Pairs:
    pairs: list[Pair]
    left_out: dict[str, int] = field(default_factory=dict)


def _read_rows(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def build_pairs(
    items: Sequence[Mapping[str, Any]],
    e14: Mapping[str, str],
    e7: Mapping[str, str],
) -> Pairs:
    """One pair per photograph whose two records and reference all parse."""
    out = Pairs([], {"no_reference": 0, "unparsed_e14": 0, "unparsed_e7": 0})
    for item in items:
        setting = Setting(item["setting"])
        reference = reference_text(item)
        if reference is None:
            out.left_out["no_reference"] += 1
            continue
        parsed = {}
        for name, outputs in (("e14", e14), ("e7", e7)):
            completion = outputs.get(str(item["id"]), "")
            parsed[name] = parse_completion(completion, setting, strict=False).output
            if parsed[name] is None:
                out.left_out[f"unparsed_{name}"] += 1
        if parsed["e14"] is None or parsed["e7"] is None:
            continue
        gold = gold_from_json(item["gold"])
        out.pairs.append(
            Pair(
                id=str(item["id"]),
                cluster=str((item.get("meta") or {}).get("cluster", item["id"])),
                context=gold.input_text,
                reference=reference,
                gold=gold,
                e14=render_output(parsed["e14"], setting),
                e7=render_output(parsed["e7"], setting),
                e14_output=parsed["e14"],
                e7_output=parsed["e7"],
            )
        )
    return out


def load_pairs(config: Config, *, greedy: bool = False) -> Pairs:
    """E14's deployed records (or, with ``greedy``, its greedy ones) against E7's greedy ones."""
    items = [
        row
        for row in _read_rows(config.items)
        if all((row.get("meta") or {}).get(k) == v for k, v in config.subset.items())
    ]
    e14 = read_outputs(config.e14_greedy)
    if not greedy:
        e14 = selections(items, e14, read_samples(config.e14_samples), config.e14_k)
    return build_pairs(items, e14, read_outputs(config.e7_greedy))


# ------------------------------------------------------------------------------------- judging
def verdict(judge: Judge, pair: Pair) -> dict[str, str]:
    """Per dimension: ``E14`` or ``E7`` (both orders chose it), ``undecided`` or ``identical``."""
    if pair.e14 == pair.e7:
        return dict.fromkeys(DIMENSIONS, "identical")
    both = judge.pairwise_both(pair.context, pair.reference, pair.e14, pair.e7)
    return {d: {"x": "E14", "y": "E7"}.get(str(both.agreed(d)), "undecided") for d in DIMENSIONS}


def _per_site(rows: Sequence[Sequence[float]], clusters: Sequence[str]) -> NDArray[np.float64]:
    names = sorted(set(clusters))
    index = {c: i for i, c in enumerate(names)}
    out = np.zeros((len(names), 1, len(rows[0]) if rows else 0))
    for row, cluster in zip(rows, clusters, strict=True):
        out[index[cluster], 0] += row
    return out


def _win_rate(m: NDArray[np.float64]) -> float:
    wins, losses = float(m[0, 0]), float(m[0, 1])
    return wins / (wins + losses) if wins + losses else math.nan


def _as_dict(interval: Interval) -> dict[str, float]:
    return {"estimate": interval.estimate, "low": interval.low, "high": interval.high}


def win_rate(
    outcomes: Sequence[str], clusters: Sequence[str], *, n_boot: int, seed: int = 0
) -> dict[str, Any]:
    """Counts of each outcome and E14's win rate among the decided photographs, one-sided p."""
    counts = {o: sum(x == o for x in outcomes) for o in OUTCOMES}
    if not outcomes:
        return {"n": 0, **counts}
    per_site = _per_site([[float(x == o) for o in OUTCOMES] for x in outcomes], clusters)
    point, replicates = metric_replicates(per_site, _win_rate, n_boot=n_boot, seed=seed)
    finite = replicates[np.isfinite(replicates)]
    low, high = np.quantile(finite, [0.025, 0.975]) if finite.size else (math.nan, math.nan)
    return {
        "n": len(outcomes),
        **counts,
        "win_rate": {"estimate": point, "low": float(low), "high": float(high)},
        "p_one_sided": float((finite <= LEVEL).mean()) if finite.size else math.nan,
    }


def trusted_dimensions(validation: Path) -> list[str]:
    return list(json.loads(validation.read_text(encoding="utf-8"))["trusted"])


def judge_all(
    spec: JudgeSpec, pairs: Sequence[Pair], *, workers: int, judge: Judge | None = None
) -> tuple[list[dict[str, str]], Judge]:
    judge = judge or Judge(spec.config, cache=JudgeCache(spec.cache))
    return run_parallel(lambda pair: verdict(judge, pair), pairs, workers), judge


def summarize_judge(
    spec: JudgeSpec,
    verdicts: Sequence[Mapping[str, str]],
    pairs: Sequence[Pair],
    trusted: Sequence[str],
    *,
    n_boot: int,
) -> dict[str, Any]:
    clusters = [p.cluster for p in pairs]
    return {
        "primary": spec.primary,
        "trusted": list(trusted),
        "dimensions": {
            d: win_rate([v[d] for v in verdicts], clusters, n_boot=n_boot) for d in trusted
        },
    }


def h5_check(judges: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The H5 check: the primary judge's win rate on the first trusted of TEST_ORDER."""
    name, report = next((n, r) for n, r in judges.items() if r["primary"])
    dimension = next((d for d in TEST_ORDER if d in report["trusted"]), None)
    if dimension is None:
        return {"judge": name, "dimension": None, "decided": False,
                "why": f"the primary judge is trusted on none of {TEST_ORDER}"}  # fmt: skip
    stats = report["dimensions"][dimension]
    estimate = stats.get("win_rate", {}).get("estimate", math.nan)
    p = stats.get("p_one_sided", math.nan)
    decided = not (math.isnan(p) or math.isnan(estimate))
    return {
        "judge": name,
        "dimension": dimension,
        "decided": decided,
        "check": {
            "hypothesis": "H5",
            "name": f"judge_{dimension}_win_rate",
            "p": p,
            "direction": "higher",
            "estimate": estimate - LEVEL,  # win rate - 0.5
            "decided": decided,
        },
    }


# ------------------------------------------------------------------------------------- facts
def _families(types: Sequence[str] | frozenset[str]) -> set[Any]:
    return {family_of(t) for t in types if t != NO_DAMAGE} - {None}


def fact_flags(types: frozenset[str], output: ParsedOutput, gold: GoldRecord) -> tuple[bool, bool]:
    """(names a type outside the reference's families, does not name its own label's family)."""
    named = _families(types)
    backed = _families((gold.damage_type, *gold.secondary))
    unsupported = bool(named - backed)
    if output.damage_type == NO_DAMAGE:
        off_label = bool(named)
    else:
        off_label = family_of(output.damage_type) not in named
    return unsupported, off_label


def _rate(cm: NDArray[np.float64]) -> float:
    total = cm.sum()
    return float(cm[0, 1] / total) if total else math.nan


def facts_report(
    extractor: Judge, pairs: Sequence[Pair], *, workers: int, n_boot: int
) -> dict[str, Any]:
    """Exploratory: per system the two flags' rates, and E14 - E7 paired over sites."""

    def read(pair: Pair) -> dict[str, tuple[bool, bool] | None]:
        out: dict[str, tuple[bool, bool] | None] = {}
        for name, output in (("E14", pair.e14_output), ("E7", pair.e7_output)):
            try:
                facts = extract(extractor, output.finding)
            except JudgeParseError:
                out[name] = None
                continue
            out[name] = fact_flags(facts.damage_types, output, pair.gold)
        return out

    flags = run_parallel(read, pairs, workers)
    kept = [(p, f) for p, f in zip(pairs, flags, strict=True) if None not in f.values()]
    clusters = [p.cluster for p, _ in kept]
    report: dict[str, Any] = {"n": len(kept), "unreadable": len(pairs) - len(kept)}
    for index, measure in enumerate(("unsupported_type", "off_label")):
        per = {}
        for name in ("E7", "E14"):
            events = [float(f[name][index]) for _, f in kept]  # type: ignore[index]
            per[name] = _per_site([[1 - e, e] for e in events], clusters)
        cmp = paired_bootstrap(per["E7"], per["E14"], _rate, n_boot=n_boot)
        report[measure] = {
            "E7": _rate(per["E7"].sum(axis=0)) if kept else math.nan,
            "E14": _rate(per["E14"].sum(axis=0)) if kept else math.nan,
            "difference": _as_dict(cmp.difference),
            "p_two_sided": cmp.p_value,
        }
    return report


# ------------------------------------------------------------------------------------- report
def _fmt(x: float | None, digits: int = 3) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{digits}f}"


def render(config: Config, report: Mapping[str, Any]) -> str:
    lines = [f"# {config.title}", "", f"> {report['provenance']}", ""]
    if config.note:
        lines += [f"> {config.note}", ""]
    left = report["left_out"]
    lines += [f"写真 {report['photos']:,} 枚（除いた写真：参照なし {left['no_reference']}、"
              f"E14 の記録が読めない {left['unparsed_e14']}、E7 の記録が読めない {left['unparsed_e7']}）。"
              f"比べたのは E14 の配備の記録（calib の k = {report['e14_k']} での選択）と E7 の貪欲法の記録。", ""]  # fmt: skip
    test = report["test"]
    if test["decided"]:
        c = test["check"]
        lines += [f"**H5 の検定**：{test['judge']} の {test['dimension']} での E14 の勝率 − 0.5 = "
                  f"{c['estimate']:+.3f}、片側 p = {_fmt(c['p'], 4)}（副次の族で BH）。", ""]  # fmt: skip
    else:
        lines += [f"**H5 の検定**：判定しない（{test.get('why', '')}）。", ""]
    for name, j in report["judges"].items():
        role = "主の判定者" if j["primary"] else "2 人目の判定者（判定者の選び方への頑健さ）"
        lines += [f"## {name}（{role}）", "", "基準に通った項目だけを読む："
                  + "、".join(j["trusted"]), "",
                  "| 項目 | E14 の勝ち | E7 の勝ち | 決まらず | 同じ記録 | E14 の勝率（95% 区間） | 片側 p |",
                  "|---|---|---|---|---|---|---|"]  # fmt: skip
        for d, s in j["dimensions"].items():
            w = s.get("win_rate", {})
            lines.append(f"| {d} | {s['E14']} | {s['E7']} | {s['undecided']} | {s['identical']} | "
                         f"{_fmt(w.get('estimate'))} ({_fmt(w.get('low'))}–{_fmt(w.get('high'))}) | "
                         f"{_fmt(s.get('p_one_sided'), 4)} |")  # fmt: skip
        lines += ["", f"費用：{j['spend']}", ""]
    greedy = report.get("greedy")
    if greedy:
        lines += [f"## 貪欲法どうし（記述。{greedy['judge']}、E14 の貪欲法の記録と E7 の貪欲法の記録）", "",
                  "RL が所見の書き方に与えた効果を、選択の規則（8 本のうち最も重い答えを採る）の効果から切り分ける。", "",
                  "| 項目 | E14 の勝ち | E7 の勝ち | 決まらず | 同じ記録 | E14 の勝率（95% 区間） | 片側 p |",
                  "|---|---|---|---|---|---|---|"]  # fmt: skip
        for d, s in greedy["dimensions"].items():
            w = s.get("win_rate", {})
            lines.append(f"| {d} | {s['E14']} | {s['E7']} | {s['undecided']} | {s['identical']} | "
                         f"{_fmt(w.get('estimate'))} ({_fmt(w.get('low'))}–{_fmt(w.get('high'))}) | "
                         f"{_fmt(s.get('p_one_sided'), 4)} |")  # fmt: skip
        lines.append("")
    facts = report.get("facts")
    if facts:
        lines += [f"## 事実（探索的、{facts['extractor']}。読めた写真 {facts['n']:,} 枚）", "",
                  "| 指標 | E7 | E14 | E14 − E7（95% 区間） |", "|---|---|---|---|"]  # fmt: skip
        for measure, title in (("unsupported_type", "参照の族に無い種類を書いた記録"),
                               ("off_label", "自分のラベルの族を所見に書いていない記録")):  # fmt: skip
            m = facts[measure]
            d = m["difference"]
            lines.append(f"| {title} | {_fmt(m['E7'])} | {_fmt(m['E14'])} | "
                         f"{d['estimate']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}] |")  # fmt: skip
    return "\n".join(lines) + "\n"


def run(config: Config, judges: Mapping[str, Judge] | None = None) -> dict[str, Any]:
    pairs = load_pairs(config)
    report: dict[str, Any] = {
        "photos": len(pairs.pairs),
        "left_out": pairs.left_out,
        "e14_k": config.e14_k,
        "judges": {},
    }
    made: dict[str, Judge] = {}
    records: dict[str, dict[str, Any]] = {p.id: {} for p in pairs.pairs}
    for spec in config.judges:
        trusted = trusted_dimensions(spec.validation)
        verdicts, judge = judge_all(
            spec, pairs.pairs, workers=config.workers, judge=(judges or {}).get(spec.name)
        )
        made[spec.name] = judge
        summary = summarize_judge(spec, verdicts, pairs.pairs, trusted, n_boot=config.n_boot)
        report["judges"][spec.name] = summary
        for pair, v in zip(pairs.pairs, verdicts, strict=True):
            records[pair.id][spec.name] = v
    report["test"] = h5_check(report["judges"])
    if config.greedy_too:
        primary = next(s for s in config.judges if s.primary)
        greedy_pairs = load_pairs(config, greedy=True)
        verdicts, _ = judge_all(primary, greedy_pairs.pairs, workers=config.workers,
                                judge=made[primary.name])  # fmt: skip
        summary = summarize_judge(primary, verdicts, greedy_pairs.pairs,
                                  report["judges"][primary.name]["trusted"], n_boot=config.n_boot)  # fmt: skip
        report["greedy"] = {"judge": primary.name, "photos": len(greedy_pairs.pairs), **summary}
    if config.facts:
        facts = facts_report(made[config.facts], pairs.pairs, workers=config.workers,
                             n_boot=config.n_boot)  # fmt: skip
        report["facts"] = {"extractor": config.facts, **facts}
    for (
        name,
        judge,
    ) in made.items():  # after the greedy comparison and the facts, which it also paid
        report["judges"][name]["spend"] = spend(judge)
    report["records"] = records
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--records", type=Path, help="the verdicts per photograph (JSON)")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    try:
        report = run(config)
    except (BudgetReached, QuotaExhausted) as exc:
        print(f"stopped: {exc}; the cached replies are kept, so a rerun resumes")
        raise SystemExit(4 if isinstance(exc, BudgetReached) else 3) from None
    records = report.pop("records")
    when = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M")
    report = {"title": config.title, "provenance": f"{when} に `python -m cgm_ml.eval.h5`（設定 "
              f"`{args.config.name}`、B = {config.n_boot:,}）で作成。", **report}  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "h5.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8"
    )
    (args.out / "h5.md").write_text(render(config, report), encoding="utf-8")
    if args.records is not None:
        args.records.parent.mkdir(parents=True, exist_ok=True)
        args.records.write_text(json.dumps(records, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {args.out / 'h5.json'} and h5.md")


if __name__ == "__main__":
    main()
