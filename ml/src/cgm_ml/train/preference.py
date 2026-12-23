"""Offline preference data from sampled candidates (plan R-3, E11 DPO / E12 RFT).

The SFT model samples N answers per training prompt (``batch_infer.pbs`` with N=8, TEMPERATURE=1).
Each answer is scored with the GRPO reward (``cgm_ml.rewards``: reward = metric), and per prompt

- a DPO pair is the best and the worst answer, kept when their rewards differ by at least
  ``min_gap`` (plan: 0.3). It is written as an ms-swift row: ``messages`` ending with the chosen
  answer, plus ``rejected_response``;
- an RFT row is the best answer, kept when its reward is at least ``rft_threshold`` (plan: 0.8).
  It is written as an SFT row.

Ties keep the earlier answer, so the output depends only on the inputs. ``stats.json`` also counts
the *safety pairs*: the chosen answer passes the severe-damage check that the rejected one fails.
They are the pairs that can teach the model to stop under-calling severe damage (SUR).

    python -m cgm_ml.train.preference --rows rows.jsonl --outputs outputs.jsonl --out-dir DIR \
        [--preset full] [--min-gap 0.3] [--rft-threshold 0.8]
"""

import argparse
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from alg.core.inspection_record.schema import Setting
from alg.core.inspection_record.scoring import RewardConfig, gold_from_json, score_record
from cgm_ml.rewards import PRESETS, model_text, weighted_terms

MIN_GAP = 0.3
RFT_THRESHOLD = 0.8


@dataclass(frozen=True)
class Candidate:
    text: str
    reward: float
    format_ok: bool
    safe: float  # the weighted severe-damage term: 0 or negative


def read_candidates(path: Path) -> dict[str, list[str]]:
    """``id -> completions`` from a batch-inference ``outputs.jsonl``."""
    out: dict[str, list[str]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                out[str(record["id"])] = list(record["completions"])
    return out


def score_candidates(
    row: Mapping[str, Any], completions: Sequence[str], config: RewardConfig
) -> list[Candidate]:
    gold, setting = gold_from_json(row["gold"]), Setting(row["setting"])
    scored = []
    for completion in completions:
        text = model_text(completion)
        score = score_record(text, gold, setting, config)
        scored.append(
            Candidate(text, score.total, score.format_ok, weighted_terms(score, config)["safe"])
        )
    return scored


def _with_answer(row: Mapping[str, Any], answer: str) -> list[dict[str, Any]]:
    prompt = [m for m in row["messages"] if m["role"] != "assistant"]
    return [*prompt, {"role": "assistant", "content": answer}]


def _base(row: Mapping[str, Any]) -> dict[str, Any]:
    return {k: row[k] for k in ("id", "images", "gold", "setting") if k in row}


def build(
    rows: Iterable[Mapping[str, Any]],
    candidates: Mapping[str, Sequence[str]],
    config: RewardConfig,
    *,
    min_gap: float = MIN_GAP,
    rft_threshold: float = RFT_THRESHOLD,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """DPO rows, RFT rows and statistics for the rows that have candidates."""
    pairs: list[dict[str, Any]] = []
    rft: list[dict[str, Any]] = []
    prompts = answers = passed = safety_pairs = all_equal = 0
    reward_sum = 0.0
    for row in rows:
        completions = candidates.get(str(row["id"]))
        if not completions:
            continue
        scored = score_candidates(row, completions, config)
        prompts += 1
        answers += len(scored)
        passed += sum(c.format_ok for c in scored)
        reward_sum += sum(c.reward for c in scored)
        best = max(scored, key=lambda c: c.reward)  # max/min keep the first of equal rewards
        worst = min(scored, key=lambda c: c.reward)
        if best.reward == worst.reward:
            all_equal += 1
        if best.reward - worst.reward >= min_gap:
            safety = best.safe == 0.0 and worst.safe < 0.0
            safety_pairs += safety
            pairs.append({
                **_base(row),
                "messages": _with_answer(row, best.text),
                "rejected_response": worst.text,
                "meta": {"chosen_reward": best.reward, "rejected_reward": worst.reward, "safety_pair": safety},
            })  # fmt: skip
        if best.reward >= rft_threshold:
            rft.append({
                **_base(row),
                "messages": _with_answer(row, best.text),
                "meta": {"reward": best.reward},
            })  # fmt: skip
    stats = {
        "prompts": prompts,
        "answers": answers,
        "format_pass_rate": passed / answers if answers else 0.0,
        "mean_reward": reward_sum / answers if answers else 0.0,
        "prompts_with_equal_rewards": all_equal,
        "dpo_pairs": len(pairs),
        "dpo_safety_pairs": safety_pairs,
        "rft_rows": len(rft),
        "min_gap": min_gap,
        "rft_threshold": rft_threshold,
    }
    return pairs, rft, stats


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rows", type=Path, required=True, help="the prompts' rows (with gold)")
    parser.add_argument(
        "--outputs", type=Path, required=True, help="batch-inference outputs, N per row"
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--preset", choices=sorted(PRESETS), default="full")
    parser.add_argument("--min-gap", type=float, default=MIN_GAP)
    parser.add_argument("--rft-threshold", type=float, default=RFT_THRESHOLD)
    args = parser.parse_args(argv)
    candidates = read_candidates(args.outputs)
    with args.rows.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    pairs, rft, stats = build(
        rows,
        candidates,
        PRESETS[args.preset],
        min_gap=args.min_gap,
        rft_threshold=args.rft_threshold,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(args.out_dir / "dpo.jsonl", pairs)
    _write_jsonl(args.out_dir / "rft.jsonl", rft)
    stats = {"preset": args.preset, "rows": str(args.rows), "outputs": str(args.outputs), **stats}
    (args.out_dir / "stats.json").write_text(json.dumps(stats, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
