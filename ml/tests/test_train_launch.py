"""Tests for cgm_ml.train.launch: the trainer command, the rank environment, waiting, signals."""

import os
import signal
import sys
import threading
import time
from pathlib import Path

import pytest

from cgm_ml.train import launch


class FakeRank:
    """A rank that exits with ``code`` at ``exit_at`` (fake seconds), or when signalled."""

    def __init__(self, clock: list[float], exit_at: float | None, code: int = 0) -> None:
        self.clock, self.exit_at, self.code = clock, exit_at, code
        self.signals: list[int] = []
        self.killed = False
        self.returncode: int | None = None

    def poll(self) -> int | None:
        if self.returncode is None and self.exit_at is not None and self.clock[0] >= self.exit_at:
            self.returncode = self.code
        return self.returncode

    def send_signal(self, sig: int) -> None:
        self.signals.append(sig)

    def kill(self) -> None:
        self.killed = True
        self.returncode = -signal.SIGKILL


def _wait(ranks: list[FakeRank], clock: list[float]) -> int:
    def sleep(seconds: float) -> None:
        clock[0] += seconds

    return launch.wait_all(ranks, clock=lambda: clock[0], sleep=sleep)


def test_the_trainer_runs_without_the_swift_cli() -> None:
    command = ["swift", "rlhf", "--rlhf_type", "grpo", "--model", "/m"]
    assert launch.module_command(command, python="/py") == [
        "/py", "-m", "swift.cli.rlhf", "--rlhf_type", "grpo", "--model", "/m",
    ]  # fmt: skip
    assert launch.module_command(["swift", "sft", "--x"], python="/py")[:3] == [
        "/py", "-m", "swift.cli.sft",
    ]  # fmt: skip
    for bad in (["swift", "infer"], ["python", "sft"], ["swift"]):
        with pytest.raises(ValueError, match="not a swift"):
            launch.module_command(bad)


def test_each_rank_gets_what_torchrun_would_give_it() -> None:
    env = launch.rank_env({"NPROC_PER_NODE": "2", "PATH": "/bin"}, 1, 2, 29501)
    assert env == {
        "PATH": "/bin",
        "RANK": "1",
        "LOCAL_RANK": "1",
        "WORLD_SIZE": "2",
        "LOCAL_WORLD_SIZE": "2",
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": "29501",
        "OMP_NUM_THREADS": "1",
    }
    assert launch.rank_env({"OMP_NUM_THREADS": "8"}, 0, 2, 1)["OMP_NUM_THREADS"] == "8"


def test_all_ranks_are_waited_for() -> None:
    clock = [0.0]
    ranks = [FakeRank(clock, exit_at=3), FakeRank(clock, exit_at=10)]
    assert _wait(ranks, clock) == 0
    assert clock[0] >= 10  # noqa: PLR2004
    assert not any(r.signals or r.killed for r in ranks)


def test_a_failed_rank_stops_the_others() -> None:
    clock = [0.0]
    failed, stuck = FakeRank(clock, exit_at=2, code=1), FakeRank(clock, exit_at=None)
    assert _wait([failed, stuck], clock) == 1
    assert stuck.signals == [signal.SIGTERM]
    assert stuck.killed  # it did not leave within the grace period
    assert clock[0] >= 2 + launch.FAIL_GRACE_S


def test_death_by_signal_is_128_plus_the_signal() -> None:
    clock = [0.0]
    ranks = [FakeRank(clock, exit_at=1, code=-signal.SIGTERM), FakeRank(clock, exit_at=1)]
    assert _wait(ranks, clock) == 128 + signal.SIGTERM


CHILD = """
import os, signal, sys, time
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
mark = os.path.join(os.environ["MARKS"], os.environ["RANK"])
with open(mark + ".tmp", "w") as f:
    f.write(" ".join(os.environ[k] for k in ("WORLD_SIZE", "LOCAL_RANK", "MASTER_PORT")))
os.replace(mark + ".tmp", mark)
time.sleep(60)
sys.exit(5)
"""


def test_sigterm_reaches_every_rank(tmp_path: Path) -> None:
    def signal_when_both_started() -> None:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if all((tmp_path / str(r)).exists() for r in range(2)):
                os.kill(os.getpid(), signal.SIGTERM)  # the job script forwarding k8s' SIGTERM
                return
            time.sleep(0.05)

    before = signal.getsignal(signal.SIGTERM)
    trigger = threading.Thread(target=signal_when_both_started)
    trigger.start()
    environ = {**os.environ, "MARKS": str(tmp_path), "MASTER_PORT": "29999"}
    code = launch.run_ranks([sys.executable, "-c", CHILD], 2, environ)
    trigger.join()
    assert code == 0  # both ranks took the signal and exited cleanly
    assert (tmp_path / "0").read_text() == "2 0 29999"
    assert (tmp_path / "1").read_text() == "2 1 29999"
    assert signal.getsignal(signal.SIGTERM) is before  # the handler is put back
