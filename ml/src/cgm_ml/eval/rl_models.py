r"""RL against SFT on each base model, and a selection that keeps the damage type (exploratory).

Two checks for the OES paper, fixed in the pre-registration change log (2026-10-24) before they were
computed; neither changes H1-H8.

- **RL on each base model** (the base-model comparison registered on 2026-10-15): each model's SFT
  against its SFT+RL on the same test photographs: the greedy answers' type accuracy, QWK, severe
  under-call rate (SUR) and false-alarm rate, and the false alarms at SUR = ``alpha`` along the
  selection curve (H3's ``compare_at_sur``).
- **Type-keeping selection** (``sample_select.select(..., keep_type=True)``): k chosen on calib by the
  pre-registered rule (``choose_k``); on test, the selected answers against the same model's SFT
  greedy answers with H2's tool and margins (``compare``: SUR ratio below 0.8, type accuracy and QWK
  not below -0.01, false alarms not above +0.01). A description only: H2's decision stands. The
  plain rule at each system's registered k is given beside it.

    cd ml && PYTHONPATH=src:../alg uv run --group dev \\
        python -m cgm_ml.eval.rl_models --config configs/rl_models_test_id.yaml \\
        --out ../docs/research/measurements/oes2027_rl_models

Writes ``rl_models.json`` and ``rl_models.md``.
"""

import argparse
import dataclasses
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from cgm_ml.eval.compare import compare
from cgm_ml.eval.hypotheses import LEVEL, NI_LOWER, NI_UPPER, SUR_MARGIN, UNREACHABLE
from cgm_ml.eval.matched import compare_at_sur, curve_counts
from cgm_ml.eval.sample_select import choose_k, point_metrics, read_samples, selections
from cgm_ml.eval.score import read_outputs

METRICS = ("type_accuracy", "degree_qwk", "severe_undercall_rate", "false_alarm_rate")


@dataclass(frozen=True)
class System:
    greedy: dict[str, Path]
    samples: dict[str, Path]
    k: int | None = None  # the plain rule's registered k (calib's), if any


@dataclass(frozen=True)
class Model:
    label: str
    sft: str
    rl: list[str]


@dataclass(frozen=True)
class Config:
    title: str
    items: dict[str, Path]
    systems: dict[str, System]
    models: list[Model]
    n_boot: int = 10_000
    alpha: float = 0.15
    labels: dict[str, str] = field(default_factory=dict)


def load_config(path: Path) -> Config:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = (path.parent / raw.get("root", ".")).resolve()
    systems = {
        sid: System(
            greedy={split: root / p for split, p in s["greedy"].items()},
            samples={split: root / p for split, p in s.get("samples", {}).items()},
            k=s.get("k"),
        )
        for sid, s in raw["systems"].items()
    }
    models = [Model(m["label"], m["sft"], list(m["rl"])) for m in raw["models"]]
    for m in models:
        if unknown := [s for s in (m.sft, *m.rl) if s not in systems]:
            msg = f"{m.label}: unknown systems {unknown}"
            raise ValueError(msg)
    return Config(
        title=raw["title"],
        items={split: root / p for split, p in raw["items"].items()},
        systems=systems,
        models=models,
        n_boot=int(raw.get("n_boot", 10_000)),
        alpha=float(raw.get("alpha", 0.15)),
        labels=dict(raw.get("labels", {})),
    )


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _difference(entry: Mapping[str, Any]) -> dict[str, Any]:
    return {"a": entry["a"], "b": entry["b"], "difference": dict(entry["difference"]),
            "p": entry["p_value"]}  # fmt: skip


def against_h2(result: Mapping[str, Any]) -> dict[str, Any]:
    """A ``compare`` result read with H2's margins (a description; no correction)."""
    sur = result["severe_undercall_rate"]
    out: dict[str, Any] = {
        "sur": {
            "a": sur["a"],
            "b": sur["b"],
            "ratio": dict(sur["ratio"]),
            "p": sur["ratio_p_value"]["p"],
            "margin": SUR_MARGIN,
        },  # fmt: skip
        "non_inferiority": {},
    }
    for metric, bound in NI_LOWER.items():
        d = result[metric]["difference"]
        out["non_inferiority"][metric] = {"difference": dict(d), "lower_bound_above": bound,
                                          "holds": d["low"] > bound}  # fmt: skip
    for metric, bound in NI_UPPER.items():
        d = result[metric]["difference"]
        out["non_inferiority"][metric] = {"difference": dict(d), "upper_bound_below": bound,
                                          "holds": d["high"] < bound}  # fmt: skip
    out["meets_h2_conditions"] = out["sur"]["p"] < LEVEL and all(
        v["holds"] for v in out["non_inferiority"].values()
    )
    return out


class Data:
    """Greedy answers and samples per (system, split), read once."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.items = {split: _rows(path) for split, path in config.items.items()}
        self._greedy: dict[tuple[str, str], dict[str, str]] = {}
        self._samples: dict[tuple[str, str], dict[str, list[str]]] = {}

    def greedy(self, system: str, split: str) -> dict[str, str]:
        key = (system, split)
        if key not in self._greedy:
            self._greedy[key] = read_outputs(self.config.systems[system].greedy[split])
        return self._greedy[key]

    def samples(self, system: str, split: str) -> dict[str, list[str]]:
        key = (system, split)
        if key not in self._samples:
            self._samples[key] = read_samples(self.config.systems[system].samples[split])
        return self._samples[key]

    def has(self, system: str, split: str) -> bool:
        s = self.config.systems[system]
        return split in s.greedy and split in s.samples


def keep_type_k(data: Data, system: str) -> dict[str, Any]:
    """The calib curve of the type-keeping rule and its k by the pre-registered rule."""
    items = data.items["calib"]
    greedy, samples = data.greedy(system, "calib"), data.samples(system, "calib")
    n = max((len(v) for v in samples.values()), default=0)
    curve = []
    for k in range(n + 1, 0, -1):
        chosen = selections(items, greedy, samples, k, keep_type=True)
        curve.append({"k": k, **point_metrics(items, chosen)})
    return {"k": choose_k(curve, data.config.alpha), "curve": curve}


def evaluate(config: Config, provenance: str = "") -> dict[str, Any]:
    data = Data(config)
    test = data.items["test"]
    clusters = sorted({str(i["meta"]["cluster"]) for i in test})
    counts = {}

    def curve(system: str) -> Any:  # noqa: ANN401
        if system not in counts:
            counts[system] = curve_counts(test, data.greedy(system, "test"),
                                          data.samples(system, "test"), clusters)  # fmt: skip
        return counts[system]

    report: dict[str, Any] = {"title": config.title, "provenance": provenance,
                              "alpha": config.alpha, "n_boot": config.n_boot, "models": []}  # fmt: skip
    for model in config.models:
        sft_greedy = data.greedy(model.sft, "test")
        entry: dict[str, Any] = {"label": model.label, "sft": model.sft, "rl": [], "selection": {}}
        for rl in model.rl:
            greedy = compare(test, sft_greedy, data.greedy(rl, "test"), n_boot=config.n_boot)
            at = compare_at_sur(curve(model.sft), curve(rl), config.alpha, n_boot=config.n_boot)
            entry["rl"].append({
                "system": rl,
                "greedy": {m: _difference(greedy[m]) for m in METRICS},
                "fa_at_sur": {"a": at["a"]["fa_at_target"], "b": at["b"]["fa_at_target"],
                              "difference": dict(at["difference"]), "p": at["p_value"],
                              "unreachable_share": at["unreachable_share"],
                              "decided": at["unreachable_share"] <= UNREACHABLE
                              and not math.isnan(at["p_value"])},
            })  # fmt: skip
        for system in (model.sft, *model.rl):
            if not data.has(system, "calib"):
                continue
            rules: dict[str, Any] = {}
            chosen_k = keep_type_k(data, system)
            for rule, k, keep in (("keep_type", chosen_k["k"], True),
                                  ("plain", config.systems[system].k, False)):  # fmt: skip
                if k is None:
                    continue
                chosen = selections(test, data.greedy(system, "test"), data.samples(system, "test"),
                                    int(k), keep_type=keep)  # fmt: skip
                r = compare(
                    test, sft_greedy, chosen, n_boot=config.n_boot, ratio_margin=SUR_MARGIN
                )
                rules[rule] = {"k": int(k), "test": against_h2(r)}
            rules["keep_type"]["calib_curve"] = chosen_k["curve"]
            entry["selection"][system] = rules
        report["models"].append(entry)
        print(f"{model.label}: done", flush=True)
    return report


def _ci(d: Mapping[str, float], scale: float = 100, digits: int = 1) -> str:
    return (f"{scale * d['estimate']:+.{digits}f} "
            f"[{scale * d['low']:+.{digits}f}, {scale * d['high']:+.{digits}f}]")  # fmt: skip


def render(config: Config, report: Mapping[str, Any]) -> str:
    lab = lambda s: config.labels.get(s, s)  # noqa: E731
    lines = [f"# {config.title}", "", f"> {report['provenance']}",
             f"> 括弧は現場単位の cluster bootstrap の 95% 区間（B = {config.n_boot:,}）。差は ポイント（QWK は 100 倍）。", "",
             "## RL の効果（自分の SFT との差、貪欲法）と、SUR 0.15 での誤警報", "",
             "| モデル | RL | 種類の正答率 | QWK×100 | SUR | 誤警報 | 誤警報 @SUR 0.15（SFT → RL、差） |",
             "|---|---|---|---|---|---|---|"]  # fmt: skip
    for m in report["models"]:
        for r in m["rl"]:
            g, f = r["greedy"], r["fa_at_sur"]
            lines.append(
                f"| {m['label']} | {lab(r['system'])} | "
                + " | ".join(_ci(g[x]["difference"]) for x in METRICS)
                + f" | {100 * f['a']:.1f} → {100 * f['b']:.1f}、{_ci(f['difference'])} |"
            )
    lines += ["", "## 種類を保つ選択と元の規則（自分の SFT の貪欲法との差、H2 の物差し）", "",
              "| モデル | 系 | 規則 | k | SUR の比 | 種類の正答率 | QWK×100 | 誤警報 | H2 の 4 条件 |",
              "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for m in report["models"]:
        for system, rules in m["selection"].items():
            for rule, v in rules.items():
                if rule not in ("keep_type", "plain"):
                    continue
                t = v["test"]
                ni = t["non_inferiority"]
                ratio = t["sur"]["ratio"]
                lines.append(
                    f"| {m['label']} | {lab(system)} | {'種類を保つ' if rule == 'keep_type' else '元の規則'} | "
                    f"{v['k']} | {ratio['estimate']:.2f} [{ratio['low']:.2f}, {ratio['high']:.2f}] | "
                    f"{_ci(ni['type_accuracy']['difference'])} | {_ci(ni['degree_qwk']['difference'])} | "
                    f"{_ci(ni['false_alarm_rate']['difference'])} | {'満たす' if t['meets_h2_conditions'] else '満たさない'} |"
                )  # fmt: skip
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
    provenance = (f"{stamp} に `python -m cgm_ml.eval.rl_models`（設定 `{args.config.name}`、"
                  f"B = {config.n_boot:,}）で作成。事前登録の変更履歴 2026-10-24 の探索的な分析。")  # fmt: skip
    report = evaluate(config, provenance)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "rl_models.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    (args.out / "rl_models.md").write_text(render(config, report), encoding="utf-8")
    print(f"wrote {args.out / 'rl_models.md'}")


if __name__ == "__main__":
    main()
