"""Start ``swift sft`` / ``swift rlhf`` so that the job's SIGTERM reaches the trainer.

The ``swift`` command runs the trainer as its own child process (``subprocess.run``), or under
torchrun when NPROC_PER_NODE is set. Neither passes on the SIGTERM that the job script forwards to
its payload: ``swift`` itself just dies (the trainer is then killed with the pod, unsaved), and
torchrun SIGKILLs its workers 30 s after a SIGTERM, before a 27B checkpoint is written. So the
trainer is started here instead:

* one process: exec ``python -m swift.cli.<sub>``, so the trainer *is* the payload's process;
* N processes on this host: N ranks with the variables torchrun would give them (RANK, LOCAL_RANK,
  WORLD_SIZE, LOCAL_WORLD_SIZE, MASTER_ADDR, MASTER_PORT; OMP_NUM_THREADS=1 unless set, as
  torchrun does). SIGTERM and SIGINT are passed on to every rank and this process waits for all of
  them, so each rank's job-contract callback can finish its step and save. A rank that fails stops
  the others: SIGTERM at once, SIGKILL after ``FAIL_GRACE_S`` (they would otherwise wait in a
  collective). The exit code is the first failure's (death by signal ``s`` counts as ``128 + s``),
  else 0.
"""

import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Protocol

MODULES = {"sft": "swift.cli.sft", "rlhf": "swift.cli.rlhf"}
FAIL_GRACE_S = 30.0
POLL_S = 1.0
FORWARDED = (signal.SIGTERM, signal.SIGINT)


class Rank(Protocol):
    def poll(self) -> int | None: ...
    def send_signal(self, sig: int) -> None: ...
    def kill(self) -> None: ...


def module_command(command: Sequence[str], python: str = sys.executable) -> list[str]:
    """``swift <sub> ARGS`` as ``python -m swift.cli.<sub> ARGS``: the trainer without the CLI."""
    if len(command) < 2 or command[0] != "swift" or command[1] not in MODULES:  # noqa: PLR2004
        msg = f"not a swift sft/rlhf command: {list(command[:2])}"
        raise ValueError(msg)
    return [python, "-m", MODULES[command[1]], *command[2:]]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def rank_env(base: Mapping[str, str], rank: int, nproc: int, port: int) -> dict[str, str]:
    env = {key: value for key, value in base.items() if key != "NPROC_PER_NODE"}
    env.update(
        {
            "RANK": str(rank),
            "LOCAL_RANK": str(rank),
            "WORLD_SIZE": str(nproc),
            "LOCAL_WORLD_SIZE": str(nproc),
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(port),
        }
    )
    env.setdefault("OMP_NUM_THREADS", "1")
    return env


def exit_code(returncode: int) -> int:
    return 128 - returncode if returncode < 0 else returncode


def wait_all(
    ranks: Sequence[Rank],
    *,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Wait for every rank; the first failure stops the rest. Returns the exit code."""
    failure: int | None = None
    kill_at: float | None = None
    while True:
        codes = [rank.poll() for rank in ranks]
        if failure is None and (bad := next((c for c in codes if c not in (None, 0)), None)):
            failure = exit_code(bad)
            print(f"launch: a rank exited with {failure}; stopping the others", flush=True)
            for rank, code in zip(ranks, codes, strict=True):
                if code is None:
                    rank.send_signal(signal.SIGTERM)
            kill_at = clock() + FAIL_GRACE_S
        if all(code is not None for code in codes):
            return failure or 0
        if kill_at is not None and clock() >= kill_at:
            for rank, code in zip(ranks, codes, strict=True):
                if code is None:
                    rank.kill()
            kill_at = None
        sleep(POLL_S)


def run_ranks(
    command: Sequence[str],
    nproc: int,
    environ: Mapping[str, str],
    *,
    popen: Callable[..., Rank] = subprocess.Popen,
) -> int:
    """Run ``command`` as ``nproc`` ranks on this host, passing SIGTERM/SIGINT on to all."""
    port = int(environ.get("MASTER_PORT") or free_port())
    ranks: list[Rank] = []

    def forward(signum: int, _frame: object) -> None:
        print(f"launch: passing signal {signum} on to {len(ranks)} ranks", flush=True)
        for rank in ranks:
            if rank.poll() is None:
                rank.send_signal(signum)

    previous = {sig: signal.signal(sig, forward) for sig in FORWARDED}
    try:
        for r in range(nproc):
            ranks.append(popen(list(command), env=rank_env(environ, r, nproc, port)))
        return wait_all(ranks)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def start(command: Sequence[str], nproc: int, environ: Mapping[str, str] | None = None) -> int:
    """Start the trainer for ``swift sft|rlhf ...``; one process replaces this one (exec)."""
    env = dict(os.environ if environ is None else environ)
    trainer = module_command(command)
    if nproc == 1:
        os.execve(trainer[0], trainer, env)  # noqa: S606 - the trainer replaces this process
    return run_ranks(trainer, nproc, env)
