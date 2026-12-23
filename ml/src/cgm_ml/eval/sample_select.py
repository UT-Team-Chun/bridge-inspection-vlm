"""Cost-aware answers from N samples per photo (plan E8, H3): call severe damage when enough do.

The N answers sampled per photo (batch inference with N=8, TEMPERATURE=1) estimate how likely the
model thinks the damage is severe. With a threshold k, a greedy answer that does not call severe
damage is replaced when at least k of the N samples do: by the first sample with the most frequent
severe (type, degree) among them. A severe greedy answer is always kept. Lowering k trades false
alarms for fewer severe misses; k = N + 1 never overrides the greedy answer. "Calls severe" is the
taxonomy's severity of the *predicted* type and degree (``is_severe``), so the rule never sees the
gold.

With ``keep_type`` (``--keep-type``; added after the test, pre-registration change log
2026-10-24), a greedy answer that names a damage type keeps it: only the severe samples of that type
count, so the grade can rise but the type never changes; a greedy answer of no damage, or one that
does not parse, is replaced as without it. Under H2 the plain rule cost type accuracy by replacing
greedy answers with samples of other damage types.

Because only non-severe answers are replaced, lowering k can fix a photo's miss but never cause
one, and can add a false alarm but never remove one: both rates move monotonically with k, photo
by photo (``cgm_ml.eval.matched`` relies on this). The operating point is the largest k whose miss
rate on the calibration split is at most a target (``choose_k``, pre-registration §5).

    python -m cgm_ml.eval.sample_select --items rows.jsonl --greedy greedy/outputs.jsonl \
        --samples n8/outputs.jsonl --out-dir DIR [--alpha 0.15]

writes ``DIR/k{k}/outputs.jsonl`` for each k (ready for ``cgm_ml.eval.compare``), ``DIR/curve.json``
(SUR, false alarm, type accuracy and QWK per k, point estimates), ``DIR/misses.json``: for each
severe photo the greedy answer misses, how many of the N samples avoid the miss (a photo where none
does is a confident miss that no rule over these samples, and no RL from them, can fix), and with
``--alpha`` ``DIR/operating_point.json``.
"""

import argparse
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from alg.core.inspection_record.schema import Setting, parse_completion
from alg.core.inspection_record.scoring import gold_from_json, score_record
from alg.core.inspection_record.taxonomy import NO_DAMAGE, is_severe
from cgm_ml.eval.score import LENIENT, metric_matrices, read_outputs, score_rows

CURVE_METRICS = ("severe_undercall_rate", "false_alarm_rate", "type_accuracy", "degree_qwk")


def severe_call(text: str, setting: Setting) -> tuple[str, str] | None:
    """The answer's own (type, degree) when it parses and is severe, else None."""
    out = parse_completion(text, setting, strict=False).output
    if out is None or not is_severe(out.damage_type, out.degree):
        return None
    return out.damage_type, out.degree


def calls_severe(text: str, setting: Setting) -> bool:
    """True when the answer parses and its own type and degree are severe."""
    return severe_call(text, setting) is not None


def select(
    greedy: str, samples: Sequence[str], setting: Setting, k: int, *, keep_type: bool = False
) -> str:
    """``greedy``, unless it is not severe and at least ``k`` samples are.

    Then the first sample with the most frequent severe (type, degree) among the samples; equal
    counts go to the (type, degree) sampled first. With ``keep_type``, a greedy answer that names a
    damage type counts only the severe samples of that type.
    """
    if calls_severe(greedy, setting):
        return greedy
    severe = [(call, s) for s in samples if (call := severe_call(s, setting)) is not None]
    if keep_type:
        named = parse_completion(greedy, setting, strict=False).output
        if named is not None and named.damage_type != NO_DAMAGE:
            severe = [(call, s) for call, s in severe if call[0] == named.damage_type]
    if len(severe) < k:
        return greedy
    counts = Counter(call for call, _ in severe)
    top = max(counts.values())
    return next(s for call, s in severe if counts[call] == top)


def choose_k(curve: Sequence[Mapping[str, Any]], alpha: float) -> int:
    """The largest k whose miss rate is at most ``alpha`` (fewest overrides), else the smallest k."""
    within = [int(p["k"]) for p in curve if p["severe_undercall_rate"] <= alpha]
    return max(within) if within else min(int(p["k"]) for p in curve)


def read_samples(path: Path) -> dict[str, list[str]]:
    """``id -> completions`` from a batch ``outputs.jsonl`` with N samples per item."""
    out: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            out[str(record["id"])] = list(record.get("completions") or [])
    return out


def selections(
    items: Sequence[Mapping[str, Any]],
    greedy: Mapping[str, str],
    samples: Mapping[str, Sequence[str]],
    k: int,
    *,
    keep_type: bool = False,
) -> dict[str, str]:
    return {
        str(item["id"]): select(
            greedy.get(str(item["id"]), ""),
            samples.get(str(item["id"]), []),
            Setting(item["setting"]),
            k,
            keep_type=keep_type,
        )
        for item in items
    }


def point_metrics(
    items: Sequence[Mapping[str, Any]], outputs: Mapping[str, str]
) -> dict[str, float]:
    matrices, _ = metric_matrices(score_rows([dict(i) for i in items], dict(outputs)))
    return {
        name: float(matrices[name][1](matrices[name][0].sum(axis=0))) for name in CURVE_METRICS
    }


def miss_profile(
    items: Sequence[Mapping[str, Any]],
    greedy: Mapping[str, str],
    samples: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """For severe photos the greedy answer misses: how many samples avoid the miss."""
    avoided: Counter[int] = Counter()
    n_samples = 0
    for item in items:
        gold, setting = gold_from_json(item["gold"]), Setting(item["setting"])
        g = score_record(greedy.get(str(item["id"]), ""), gold, setting, LENIENT)
        if not g.severe_gold or not (g.undercall or not g.format_ok):
            continue
        answers = samples.get(str(item["id"]), [])
        n_samples = max(n_samples, len(answers))
        good = 0
        for answer in answers:
            s = score_record(answer, gold, setting, LENIENT)
            good += s.format_ok and not s.undercall
        avoided[good] += 1
    total = sum(avoided.values())
    return {
        "greedy_misses": total,
        "samples_per_photo": n_samples,
        "by_samples_avoiding_the_miss": {str(n): avoided[n] for n in range(n_samples + 1)},
        "confident_share": avoided[0] / total if total else 0.0,
    }


def _write_outputs(path: Path, outputs: Mapping[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item_id, text in outputs.items():
            f.write(json.dumps({"id": item_id, "completions": [text]}, ensure_ascii=False) + "\n")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--greedy", type=Path, required=True, help="greedy outputs.jsonl")
    parser.add_argument("--samples", type=Path, required=True, help="N-sample outputs.jsonl")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--alpha", type=float, help="target miss rate: also write the operating point (choose_k)"
    )
    parser.add_argument(
        "--keep-type",
        action="store_true",
        help="never change the damage type a greedy answer names",
    )
    args = parser.parse_args(argv)
    items = [json.loads(x) for x in args.items.read_text(encoding="utf-8").splitlines() if x]
    greedy, samples = read_outputs(args.greedy), read_samples(args.samples)
    n = max((len(v) for v in samples.values()), default=0)
    curve = []
    for k in range(n + 1, 0, -1):
        chosen = selections(items, greedy, samples, k, keep_type=args.keep_type)
        _write_outputs(args.out_dir / f"k{k}" / "outputs.jsonl", chosen)
        changed = sum(chosen[i] != greedy.get(i, "") for i in chosen)
        curve.append({"k": k, "changed": changed, **point_metrics(items, chosen)})
        print(json.dumps(curve[-1]))
    profile = miss_profile(items, greedy, samples)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "curve.json").write_text(json.dumps(curve, indent=1) + "\n", "utf-8")
    (args.out_dir / "misses.json").write_text(json.dumps(profile, indent=1) + "\n", "utf-8")
    print(json.dumps(profile))
    if args.alpha is not None:
        k = choose_k(curve, args.alpha)
        point = {"alpha": args.alpha, **next(p for p in curve if p["k"] == k)}
        (args.out_dir / "operating_point.json").write_text(
            json.dumps(point, indent=1) + "\n", "utf-8"
        )
        print(json.dumps(point))


if __name__ == "__main__":
    main()
