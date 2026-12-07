"""The supervisor: a child that saves on its own schedule, stopped at its next checkpoint."""

from __future__ import annotations

import json
import os
import signal
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import pytest

from cgm_ml.contract.checkpoint import find_resumable
from cgm_ml.contract.job_contract import ResumePoint
from cgm_ml.contract.supervisor import Supervisor, scan_hf_checkpoints

# A stand-in for `swift sft --save_steps K`: a step every STEP_S seconds, checkpoint-<step>/ every
# K steps (trainer_state.json last, as the HF Trainer writes it), the step count in progress.txt.
# Python's default SIGTERM disposition kills it, as it would kill an unprepared trainer.
CHILD = textwrap.dedent(
    """
    import json, os, sys, time
    from pathlib import Path

    out, steps = Path(sys.argv[1]), int(sys.argv[2])
    every, step_s = int(sys.argv[3]), float(sys.argv[4])
    start = 0
    if "--resume_from_checkpoint" in sys.argv:
        ckpt = Path(sys.argv[sys.argv.index("--resume_from_checkpoint") + 1])
        start = json.loads((ckpt / "trainer_state.json").read_text())["global_step"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "first_step.txt").write_text(str(start + 1))
    for step in range(start + 1, steps + 1):
        time.sleep(step_s)
        tmp = out / ".progress.tmp"
        tmp.write_text(str(step))
        os.replace(tmp, out / "progress.txt")
        if step % every == 0:
            d = out / f"checkpoint-{step}"
            d.mkdir(exist_ok=True)
            (d / "adapter_model.safetensors").write_bytes(os.urandom(2048))
            (d / "trainer_state.json").write_text(json.dumps({"global_step": step}))
    if os.environ.get("CHILD_FAILS"):
        sys.exit(7)
    """
)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


@pytest.fixture
def child(tmp_path: Path) -> Path:
    script = tmp_path / "child.py"
    script.write_text(CHILD)
    return script


def progress_of(out: Path) -> float | None:
    try:
        return float((out / "progress.txt").read_text())
    except (OSError, ValueError):
        return None


def test_a_stop_waits_for_the_next_checkpoint_then_terminates_the_child(
    make_config: Any, make_contract: Any, child: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    cfg = make_config(kind="training_step", work_units=1000.0, chunk_units=1.0, checkpoint_dir=out)
    contract = make_contract(cfg)
    asked: dict[str, float] = {}

    def progress() -> float | None:
        # SIGTERM to the supervisor (as k8s sends it to PID 1) once a first checkpoint is committed
        if "at" not in asked and contract.checkpointed_units >= 3:
            asked["at"] = contract.checkpointed_units
            os.kill(os.getpid(), signal.SIGTERM)
        return progress_of(out)

    supervisor = Supervisor(
        contract,
        [sys.executable, str(child), str(out), "1000", "3", "0.05"],
        progress=progress,
        poll_s=0.02,
        settle_s=0.1,
        term_timeout_s=10,
    )
    assert supervisor.run() == 0
    assert supervisor.child_returncode == -signal.SIGTERM  # it was stopped, it did not finish
    rec = read_json(cfg.status_file)
    assert rec["phase"] == "checkpointed" and rec["stop_reason"] == "signal:SIGTERM"
    units = rec["checkpointed_units"]
    assert asked["at"] < units < 1000 and units % 3 == 0  # the next checkpoint, not the last one
    assert rec["unit_definition"] == "optimizer_step"
    scan = find_resumable(out, config_digest="cfg-1")
    assert scan.chosen is not None and scan.chosen.units == units
    assert scan.chosen.path.name == f"checkpoint-{int(units)}"

    # the next attempt resumes the child from that checkpoint and completes the job
    cfg2 = cfg.replace(work_units=units + 3, resume_from=out, attempt="tz-job-a-a2")
    contract2 = make_contract(cfg2)

    def command(start: ResumePoint) -> list[str]:
        argv = [sys.executable, str(child), str(out), str(int(units) + 3), "3", "0.02"]
        return argv + (["--resume_from_checkpoint", str(start.path)] if start.path else [])

    resumed = Supervisor(contract2, command, poll_s=0.02, settle_s=0.05)
    assert resumed.run() == 0 and resumed.child_returncode == 0
    assert (out / "first_step.txt").read_text() == str(int(units) + 1)
    rec = read_json(cfg2.status_file)
    assert rec["phase"] == "completed" and rec["checkpointed_units"] == units + 3
    assert rec["resume"]["restored_step"] == units and rec["attempt"] == "tz-job-a-a2"


def test_a_child_killed_by_the_same_stop_is_checkpointed_not_failed(
    make_config: Any, make_contract: Any, child: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    cfg = make_config(kind="training_step", work_units=1000.0, chunk_units=1.0, checkpoint_dir=out)
    contract = make_contract(cfg)
    holder: dict[str, Any] = {}

    def progress() -> float | None:
        proc = holder["supervisor"].proc
        if "at" not in holder and contract.checkpointed_units >= 3:
            holder["at"] = contract.checkpointed_units
            os.killpg(proc.pid, signal.SIGTERM)  # qdel signals the whole job: the child dies...
            proc.wait(timeout=10)
            os.kill(os.getpid(), signal.SIGTERM)  # ...and the supervisor is told as well
            end = time.monotonic() + 5.0
            while not contract.stop.stop_requested and time.monotonic() < end:
                time.sleep(0.001)
        return progress_of(out)

    holder["supervisor"] = Supervisor(
        contract,
        [sys.executable, str(child), str(out), "1000", "3", "0.05"],
        progress=progress,
        poll_s=0.02,
        settle_s=0.1,
    )
    assert holder["supervisor"].run() == 0
    assert holder["supervisor"].child_returncode == -signal.SIGTERM
    rec = read_json(cfg.status_file)
    assert rec["phase"] == "checkpointed" and rec["stop_reason"] == "signal:SIGTERM"
    # what was complete when it died (a checkpoint it finished meanwhile counts too)
    units = rec["checkpointed_units"]
    assert units >= holder["at"] and units % 3 == 0
    scan = find_resumable(out, config_digest="cfg-1")
    assert scan.chosen is not None and scan.chosen.units == units


def test_a_child_that_finishes_completes_the_job(
    make_config: Any, make_contract: Any, child: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    cfg = make_config(kind="training_step", work_units=6.0, chunk_units=1.0, checkpoint_dir=out)
    contract = make_contract(cfg)
    supervisor = Supervisor(
        contract,
        [sys.executable, str(child), str(out), "6", "3", "0.01"],
        progress=lambda: progress_of(out),
        poll_s=0.02,
        settle_s=0.05,
    )
    assert supervisor.run() == 0 and supervisor.child_returncode == 0
    rec = read_json(cfg.status_file)
    assert rec["phase"] == "completed"
    assert rec["executed_units"] == rec["checkpointed_units"] == 6.0
    assert [u for u, _ in scan_hf_checkpoints(out)] == [3.0, 6.0]
    assert (out / "checkpoint-6" / "cgm_ckpt.json").exists()


def test_a_child_that_fails_fails_the_job(
    make_config: Any, make_contract: Any, child: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    cfg = make_config(kind="training_step", work_units=6.0, chunk_units=1.0, checkpoint_dir=out)
    contract = make_contract(cfg)
    supervisor = Supervisor(
        contract,
        [sys.executable, str(child), str(out), "3", "3", "0.01"],
        poll_s=0.02,
        settle_s=0.05,
        env={**os.environ, "CHILD_FAILS": "1"},
    )
    assert supervisor.run() == 1
    rec = read_json(cfg.status_file)
    assert rec["phase"] == "failed" and rec["failure"]["child_exit"] == 7
    assert rec["checkpointed_units"] == 3.0  # what it saved before failing stays durable


def test_profile_mode_stops_the_child_at_once(
    make_config: Any, make_contract: Any, child: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    cfg = make_config(
        kind="training_step",
        work_units=1000.0,
        chunk_units=1.0,
        checkpoint_dir=out,
        profile_mode=True,
    )
    contract = make_contract(cfg)
    asked: list[float] = []

    def progress() -> float | None:
        units = progress_of(out)
        if not asked and units is not None and units >= 3:
            asked.append(units)
            os.kill(os.getpid(), signal.SIGTERM)
        return units

    supervisor = Supervisor(
        contract,
        # never checkpoints; left alone it would run 50 s and complete
        [sys.executable, str(child), str(out), "1000", "1000", "0.05"],
        progress=progress,
        poll_s=0.02,
        settle_s=0.1,
        term_timeout_s=10,
    )
    assert supervisor.run() == 0
    assert supervisor.child_returncode == -signal.SIGTERM
    rec = read_json(cfg.status_file)
    assert rec["phase"] == "checkpointed" and rec["checkpointed_units"] == 0.0
