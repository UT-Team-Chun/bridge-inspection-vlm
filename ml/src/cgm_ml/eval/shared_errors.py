r"""Do the photographs all fine-tuned models get wrong also defeat models that never saw the records?

Exploratory, added after the JSCE co-author's review (pre-registration change log, 2026-10-24): the
simplest reading of errors shared by four models fine-tuned on the same records is the shared
training itself. Models that never saw the records tell it apart from photographs and records that
are hard in themselves.

    cd ml && PYTHONPATH=src:../alg uv run --group dev \\
        python -m cgm_ml.eval.shared_errors --config configs/shared_errors_val.yaml \\
        --out ../docs/research/measurements/jsce/val

The config names a reference group (the four models after SFT) and other systems that never saw
the training records (the same four before training, the commercial models). The reference group
splits the photographs: those every one of its systems gets wrong on the damage type (H), and those
every one gets right (E). For each other system: its type accuracy on H and on E and the difference
E - H, each with a cluster-bootstrap interval over the photographs' sites (``meta.cluster``). Read
as fixed in the change log: if the untrained systems also fail far more often on H, the shared
errors are not explained by the shared training alone, and the photographs and the records are hard
in themselves. Writes ``shared_errors.json`` and ``shared_errors.md``.
"""

import argparse
import dataclasses
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

from cgm_ml.eval.agreement import _as_dict, _per_site, type_correct
from cgm_ml.eval.score import read_outputs, score_rows
from cgm_ml.eval.statistics import bootstrap_metric


@dataclass(frozen=True)
class Config:
    """The reference group and the other systems (id -> outputs) on the same items."""

    title: str
    items: Path
    reference: dict[str, Path]
    others: dict[str, Path]
    labels: dict[str, str]
    n_boot: int = 10_000


def load_config(path: Path) -> Config:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = (path.parent / raw.get("root", ".")).resolve()
    reference = {sid: root / out for sid, out in raw["reference"].items()}
    others = {sid: root / out for sid, out in raw["others"].items()}
    if both := set(reference) & set(others):
        msg = f"a system is both in the reference group and among the others: {sorted(both)}"
        raise ValueError(msg)
    return Config(
        title=raw["title"],
        items=root / raw["items"],
        reference=reference,
        others=others,
        labels={sid: raw.get("labels", {}).get(sid, sid) for sid in (*reference, *others)},
        n_boot=int(raw.get("n_boot", 10_000)),
    )


def split_by_reference(correct: NDArray[np.bool_]) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """(H, E): the photographs every reference system gets wrong, and every one gets right.

    ``correct`` is (systems, photographs)."""
    return (~correct).all(axis=0), correct.all(axis=0)


def _share(column: int) -> Callable[[NDArray[np.float64]], float]:
    """Right answers over photographs, from the pooled [right on E, E, right on H, H] sums."""

    def metric(m: NDArray[np.float64]) -> float:
        c = m.reshape(-1)
        return float(c[column] / c[column + 1]) if c[column + 1] else float("nan")

    return metric


def accuracy_on_split(
    correct: NDArray[np.bool_],
    hard: NDArray[np.bool_],
    easy: NDArray[np.bool_],
    clusters: Sequence[str],
    n_boot: int,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """One system's type accuracy on E and on H, and E - H (same resampled sites for both)."""
    rows = [
        [float(c and e), float(e), float(c and h), float(h)]
        for c, h, e in zip(correct, hard, easy, strict=True)
    ]
    counts = _per_site(rows, clusters)
    on_easy, on_hard = _share(0), _share(2)

    def interval(metric: Callable[[NDArray[np.float64]], float]) -> dict[str, float]:
        return _as_dict(bootstrap_metric(counts, metric, n_boot=n_boot, seed=seed))

    return {
        "easy": interval(on_easy),
        "hard": interval(on_hard),
        "difference": interval(lambda m: on_easy(m) - on_hard(m)),
    }


def evaluate(config: Config, provenance: str = "") -> dict[str, Any]:
    items = [json.loads(line) for line in config.items.read_text(encoding="utf-8").splitlines()]
    clusters = [str(it.get("meta", {}).get("cluster", it["id"])) for it in items]

    def correct(path: Path) -> NDArray[np.bool_]:
        return type_correct(score_rows(items, read_outputs(path)))

    hard, easy = split_by_reference(np.stack([correct(p) for p in config.reference.values()]))
    return {
        "title": config.title,
        "provenance": provenance,
        "n": len(items),
        "reference": list(config.reference),
        "n_hard": int(hard.sum()),
        "n_easy": int(easy.sum()),
        "systems": {
            sid: accuracy_on_split(correct(path), hard, easy, clusters, config.n_boot)
            for sid, path in config.others.items()
        },
    }


def _fmt(d: Mapping[str, float]) -> str:
    return f"{d['estimate']:.3f} ({d['low']:.3f}–{d['high']:.3f})"


def render(config: Config, report: Mapping[str, Any]) -> str:
    lab = config.labels
    reference = "、".join(lab[s] for s in report["reference"])
    lines = [f"# {config.title}", "", f"> {report['provenance']}",
             "> 括弧は現場単位の cluster bootstrap の 95% 区間。正誤は損傷の種類が当たったかどうか。", "",
             f"基準の群（{reference}）が 4 つとも誤った写真 H：{report['n_hard']:,} 枚、"
             f"4 つとも当てた写真 E：{report['n_easy']:,} 枚（全 {report['n']:,} 枚）。", "",
             "| モデル | E での正答率 | H での正答率 | 差（E − H） |", "|---|---|---|---|"]  # fmt: skip
    for sid, v in report["systems"].items():
        lines.append(
            f"| {lab[sid]} | {_fmt(v['easy'])} | {_fmt(v['hard'])} | {_fmt(v['difference'])} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, help="overrides the config's n_boot")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.n_boot:
        config = dataclasses.replace(config, n_boot=args.n_boot)
    stamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M")
    provenance = f"{stamp} に `python -m cgm_ml.eval.shared_errors`（設定 `{args.config.name}`、B = {config.n_boot:,}）で作成。"
    report = evaluate(config, provenance)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "shared_errors.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    (args.out / "shared_errors.md").write_text(render(config, report), encoding="utf-8")
    print(f"wrote {args.out / 'shared_errors.md'}")


if __name__ == "__main__":
    main()
