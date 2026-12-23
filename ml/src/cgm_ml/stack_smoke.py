"""One-pod smoke of the training and inference stack on a new GPU type (onprem-k8s' Azure H100 NVL,
or both of gpu48-node's 48 GB cards with ``--gpus 2``).

    python -m cgm_ml.stack_smoke --model BASE_BF16 --inputs DIR --out OUT [--scratch DIR] \
        [--sft-steps 6] [--grpo-steps 2] [--infer-items 10] [--only sft,grpo,infer] [--gpus 1|2]

DIR holds rows.jsonl and sft.jsonl next to their images/ (render_jobs.py stack-smoke unpacks the
shards into @IN@/extracted). The steps run one after another, each in its own process, so the GPU
is empty between them; W&B is off:

1. sft    cgm_ml.train.sft, recipe lora-bf16 with the Miyabi batch (micro 2 x 32 = 64), profile mode;
2. grpo   cgm_ml.train.grpo with the production settings (16 prompts x 8, colocated vLLM, sleep
          level 2) from the base model, profile mode. The base model fences its JSON, so every
          reward is -1: dynamic sampling is turned off (it would resample every step three times)
          and so is the format alarm. Generation, scoring, the colocated swap and the update still
          all run, so memory and the time of a step without resampling are measured;
3. infer  cgm_ml.infer.batch on the first rows (bf16, greedy), checkpointed to the scratch
          directory so that outputs.jsonl is written.

``--gpus 2`` (default ``$CGM_GPUS``) is passed to the GRPO step: two ranks, ZeRO-3 and vLLM over
both cards. While a step runs, every GPU's used memory (nvidia-smi), the host's used memory
(MemTotal minus MemAvailable) and the pod's (cgroup memory.current) are sampled every second into
OUT/<step>_memory.csv; the peaks of the fullest GPU and of the host go to the summary. OUT/summary.json records each step's command, exit code,
wall time, those peaks and the trainer's last s/it; the logs are OUT/<step>.log. SIGTERM stops the
running step and skips the rest. Exit 0 only if every step succeeded.
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import Any

STEPS = ("sft", "grpo", "infer")
SPEED = re.compile(r"'train_speed\(s/it\)': '([0-9.]+)'")
GPU_QUERY = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]


@dataclass(frozen=True)
class Step:
    name: str
    argv: list[str]
    env: dict[str, str]


def _contract(name: str, work: int, kind: str, scratch: Path, *, profile: bool) -> list[str]:
    flags = [
        "--job-id", f"smoke-{name}", "--kind", kind, "--work-units", str(work),
        "--status-file", str(scratch / name / "status.json"),
        "--checkpoint-dir", str(scratch / name / "ckpt"), "--require-cuda",
    ]  # fmt: skip
    return [*flags, "--profile-mode"] if profile else flags


def plan(args: argparse.Namespace) -> list[Step]:
    """The commands of the selected steps, in order."""
    py, scratch, inputs = sys.executable, args.scratch, args.inputs
    steps: list[Step] = []
    if "sft" in args.only:
        argv = [
            py, "-m", "cgm_ml.train.sft", "--recipe", "lora-bf16", "--model", args.model,
            "--dataset", str(inputs / "sft.jsonl"),
            *_contract("sft", args.sft_steps, "training_step", scratch, profile=True),
            "--per_device_train_batch_size", "2", "--gradient_accumulation_steps", "32",
        ]  # fmt: skip
        steps.append(Step("sft", argv, {"CGM_OUT_DIR": str(scratch / "sft")}))
    if "grpo" in args.only:
        argv = [
            py, "-m", "cgm_ml.train.grpo", "--model", args.model,
            "--dataset", str(inputs / "rows.jsonl"),
            *_contract("grpo", args.grpo_steps, "training_step", scratch, profile=True),
            "--gpus", str(args.gpus), "--dynamic_sample", "false",
        ]  # fmt: skip
        env = {"CGM_OUT_DIR": str(scratch / "grpo"), "CGM_FORMAT_ALARM": "0"}
        steps.append(Step("grpo", argv, env))
    if "infer" in args.only:
        argv = [
            py, "-m", "cgm_ml.infer.batch", "--model", args.model,
            "--items", str(inputs / "rows.jsonl"), "--out-dir", str(args.out / "infer"),
            *_contract("infer", args.infer_items, "batch_item", scratch, profile=False),
        ]  # fmt: skip
        steps.append(Step("infer", argv, {}))
    return steps


def child_environment(base: Mapping[str, str], step: Step) -> dict[str, str]:
    """The step's environment: no outer contract arguments, W&B off, the step's own variables."""
    env = {k: v for k, v in base.items() if k != "CGM_CONTRACT_ARGS"}
    return {**env, "WANDB_MODE": "disabled", **step.env}


def last_speed(log: str) -> float | None:
    """The trainer's last reported seconds per optimizer step, if any."""
    found = SPEED.findall(log)
    return float(found[-1]) if found else None


def gpus_used_mib() -> list[int]:
    """The used memory of every visible GPU (empty if nvidia-smi fails)."""
    try:
        out = subprocess.run(GPU_QUERY, capture_output=True, text=True, timeout=10, check=False)
        return [int(v) for v in out.stdout.split()]
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def gpu_used_mib() -> int | None:
    """The used memory of the fullest visible GPU."""
    return max(gpus_used_mib(), default=None)


def cgroup_used_gib(path: Path = Path("/sys/fs/cgroup/memory.current")) -> float | None:
    try:
        return int(path.read_text()) / 2**30
    except (OSError, ValueError):
        return None


def host_used_gib(meminfo: Path = Path("/proc/meminfo")) -> float | None:
    try:
        fields = dict(line.split(":", 1) for line in meminfo.read_text().splitlines())
        total = int(fields["MemTotal"].split()[0])
        available = int(fields["MemAvailable"].split()[0])
    except (OSError, KeyError, ValueError):
        return None
    return (total - available) / 2**20


class Sampler:
    """Peaks of the GPU's and the host's used memory while a step runs (1 Hz), and, with
    ``timeline``, every sample as a CSV row: seconds, GPU MiB per card, host GiB, pod GiB."""

    def __init__(
        self,
        gpu: Callable[[], list[int]] = gpus_used_mib,
        host: Callable[[], float | None] = host_used_gib,
        interval_s: float = 1.0,
        timeline: Path | None = None,
        pod: Callable[[], float | None] = cgroup_used_gib,
    ) -> None:
        self._gpu, self._host, self._pod, self._interval = gpu, host, pod, interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._timeline = timeline
        self._t0 = time.monotonic()
        self.gpu_peak_mib: int | None = None
        self.host_peak_gib: float | None = None

    def _tick(self) -> None:
        gpus, host = self._gpu(), self._host()
        if gpus:
            self.gpu_peak_mib = max(max(gpus), self.gpu_peak_mib or 0)
        if host is not None:
            self.host_peak_gib = max(host, self.host_peak_gib or 0.0)
        if self._timeline is not None:
            pod = self._pod()
            row = [
                f"{time.monotonic() - self._t0:.0f}",
                ";".join(str(g) for g in gpus),
                "" if host is None else f"{host:.1f}",
                "" if pod is None else f"{pod:.1f}",
            ]
            with self._timeline.open("a", encoding="utf-8") as f:
                f.write(",".join(row) + "\n")

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._tick()
            self._stop.wait(self._interval)

    def __enter__(self) -> "Sampler":
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=15)
        self._tick()


class _Stop:
    """SIGTERM / SIGINT: terminate the running step and skip the rest."""

    def __init__(self) -> None:
        self.requested = False
        self.child: subprocess.Popen[bytes] | None = None

    def __call__(self, signum: int, _frame: FrameType | None) -> None:
        self.requested = True
        if self.child is not None and self.child.poll() is None:
            self.child.send_signal(signum)


def run_steps(
    steps: Sequence[Step],
    out: Path,
    *,
    environ: Mapping[str, str] | None = None,
    sampler: Callable[[Path], Sampler] = lambda timeline: Sampler(timeline=timeline),
    stop: _Stop | None = None,
) -> dict[str, Any]:
    """Run the steps in order; write OUT/summary.json and return it."""
    out.mkdir(parents=True, exist_ok=True)
    stop = stop or _Stop()
    base = dict(os.environ if environ is None else environ)
    results: list[dict[str, Any]] = []
    for step in steps:
        if stop.requested:
            results.append({"step": step.name, "skipped": "stopped"})
            continue
        log_path = out / f"{step.name}.log"
        t0 = time.monotonic()
        with sampler(out / f"{step.name}_memory.csv") as peaks, log_path.open("wb") as log:
            stop.child = subprocess.Popen(  # noqa: S603 - our own python -m commands
                step.argv, stdout=log, stderr=subprocess.STDOUT, env=child_environment(base, step)
            )
            code = stop.child.wait()
            stop.child = None
        seconds = time.monotonic() - t0
        text = log_path.read_text(encoding="utf-8", errors="replace")
        results.append({
            "step": step.name,
            "argv": step.argv,
            "exit": code,
            "seconds": round(seconds, 1),
            "gpu_peak_mib": peaks.gpu_peak_mib,
            "host_used_peak_gib": None if peaks.host_peak_gib is None else round(peaks.host_peak_gib, 1),
            "s_per_step": last_speed(text),
        })  # fmt: skip
        print(json.dumps(results[-1]), flush=True)
    summary = {
        "ok": bool(results) and all(r.get("exit") == 0 for r in results),
        "steps": results,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", default=os.environ.get("CGM_MODEL_DIR"), required=False)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(os.environ.get("CGM_OUT_DIR", "out")))
    parser.add_argument("--scratch", type=Path, default=None, help="default: OUT/../smoke-scratch")
    parser.add_argument("--sft-steps", type=int, default=6)
    parser.add_argument("--grpo-steps", type=int, default=2)
    parser.add_argument("--infer-items", type=int, default=10)
    parser.add_argument("--only", default=",".join(STEPS), help="comma-separated subset")
    parser.add_argument(
        "--gpus", type=int, choices=(1, 2), default=int(os.environ.get("CGM_GPUS", "1"))
    )
    args = parser.parse_args(argv)
    if not args.model:
        parser.error("no model: pass --model or set CGM_MODEL_DIR")
    args.only = {s.strip() for s in args.only.split(",") if s.strip()}
    if not args.only <= set(STEPS):
        parser.error(f"--only takes {','.join(STEPS)}")
    args.scratch = args.scratch or args.out.parent / "smoke-scratch"
    stop = _Stop()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    summary = run_steps(plan(args), args.out, stop=stop)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
