"""Run a training command we cannot put a callback into (``swift sft ... --save_steps K``) under
the job contract.

The child writes checkpoint directories on its own schedule. The supervisor commits each one once
it is complete (``scan`` says so) and has settled (no file changed for ``settle_s``); a stop request
(signal, deadline, test hook) makes it wait for the *next* complete checkpoint, then SIGTERM the
child, commit, publish ``checkpointed`` and exit 0. For the deadline, a "chunk" here is the time
between two checkpoints, so the stop is requested early enough for one more save interval. In
profile mode it does not wait: the child is stopped at once.

Prefer ``hf_callback.ContractCallback`` when the Trainer runs in-process: it can ask for a save at
any step instead of waiting for the next scheduled one.

The child runs in its own session and is signalled as a process group (torchrun and its workers
together). Under k8s, SIGTERM reaches only the container's PID 1 -- this supervisor -- so the child
is not killed before its checkpoint. Under PBS, ``qdel`` and the walltime signal the whole job; the
soft deadline (``CGM_DEADLINE_EPOCH``, well before the walltime) is what makes the stop graceful
there.

CLI (contract flags, then the child command after ``--``)::

    python -m cgm_ml.contract.supervisor --job-id J --work-units 1200 --status-file S \
        --checkpoint-dir OUT --resume-from OUT --resume-policy if-present -- \
        swift sft ... --output_dir OUT --add_version false --save_steps 50

On resume, ``--resume-arg`` (default ``--resume_from_checkpoint``) and the verified checkpoint
directory are appended to the child command.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

from cgm_ml.contract.config import build_arg_parser, config_from_namespace
from cgm_ml.contract.job_contract import EXIT_FAILURE, JobContract, ResumePoint, run_job

UNITS_EPS = 1e-9
_HF_CHECKPOINT = re.compile(r"checkpoint-(\d+)")

CheckpointScan = Callable[[Path], Iterable[tuple[float, Path]]]
Command = Sequence[str] | Callable[[ResumePoint], Sequence[str]]


def scan_hf_checkpoints(root: Path) -> list[tuple[float, Path]]:
    """``(global_step, dir)`` for every ``<root>/checkpoint-<step>/`` holding ``trainer_state.json``
    -- the file the HF Trainer (and ms-swift on top of it) writes last in a save."""
    found: list[tuple[float, Path]] = []
    try:
        entries = list(root.iterdir())
    except OSError:
        return []
    for d in entries:
        m = _HF_CHECKPOINT.fullmatch(d.name)
        if m and (d / "trainer_state.json").is_file():
            found.append((float(m.group(1)), d))
    return sorted(found)


def tree_signature(path: Path) -> tuple[tuple[str, int, int], ...]:
    """(relative path, size, mtime_ns) of every file under ``path``: equal twice = settled."""
    sig: list[tuple[str, int, int]] = []
    for dirpath, _dirnames, filenames in os.walk(path):
        for name in filenames:
            p = Path(dirpath) / name
            try:
                st = p.stat()
            except OSError:
                continue
            sig.append((p.relative_to(path).as_posix(), st.st_size, st.st_mtime_ns))
    return tuple(sorted(sig))


class Supervisor:
    def __init__(
        self,
        contract: JobContract,
        command: Command,
        *,
        scan: CheckpointScan = scan_hf_checkpoints,
        progress: Callable[[], float | None] | None = None,
        poll_s: float = 2.0,
        settle_s: float = 5.0,
        term_timeout_s: float = 60.0,
        max_stop_wait_s: float | None = None,
        env: Mapping[str, str] | None = None,
        cwd: Path | None = None,
        new_session: bool = True,
    ) -> None:
        """``command``: the child argv, or a function of the resume point returning it.
        ``progress``: the child's executed units (e.g. its global step), or None if unknown.
        ``max_stop_wait_s``: give up waiting for the next checkpoint after this long (the
        deadline, if set, also ends the wait) and stop at the last committed one."""
        self.contract = contract
        self.root = contract.config.checkpoint_dir
        self._command = command
        self._scan = scan
        self._progress = progress
        self._poll_s = poll_s
        self._settle_s = settle_s
        self._term_timeout_s = term_timeout_s
        self._max_stop_wait_s = max_stop_wait_s
        self._env = dict(env) if env is not None else None
        self._cwd = cwd
        self._new_session = new_session
        self.proc: subprocess.Popen[bytes] | None = None
        self.command_run: list[str] = []
        self._seen: dict[Path, tuple[tuple[tuple[str, int, int], ...], float]] = {}
        self._committed = 0.0
        self._last_commit_t = 0.0
        self._stop_since: float | None = None
        self._units_at_stop = 0.0
        self._progress_error: str | None = None

    @property
    def child_returncode(self) -> int | None:
        return None if self.proc is None else self.proc.returncode

    def run(self) -> int:
        try:
            return run_job(self.contract, self._body)
        finally:
            self._terminate()  # never leave the child behind

    # ------------------------------------------------------------------ the loop
    def _body(self, c: JobContract) -> None:
        start = c.begin()
        command = self._command(start) if callable(self._command) else self._command
        self.command_run = list(command)
        self._committed = start.units
        self._last_commit_t = time.monotonic()
        self.proc = subprocess.Popen(
            self.command_run,
            cwd=self._cwd,
            env=self._env,
            start_new_session=self._new_session,
        )
        c.set_phase("running")
        while True:
            self._poll_progress(c)
            rc = self.proc.poll()
            if rc is not None:
                self._child_exited(c, rc)
                return
            ready = self._settled_new_checkpoints()
            if self._stop_since is None:
                for units, path in ready:
                    self._commit(c, path, units)
                if c.should_stop():
                    if c.config.profile_mode:  # a sweep point keeps no state: nothing to wait for
                        self._terminate()
                        c.finish_checkpointed()
                        return
                    self._stop_since = time.monotonic()
                    self._units_at_stop = self._committed
                    c.set_phase("saving")
            elif any(units > self._units_at_stop + UNITS_EPS for units, _ in ready):
                self._terminate()
                for units, path in ready:
                    self._commit(c, path, units)
                c.finish_checkpointed()
                return
            elif self._stop_wait_over(c):
                print(
                    "[cgm-contract] no new checkpoint in time; stopping at the last committed one",
                    file=sys.stderr,
                )
                self._terminate()
                c.finish_checkpointed()
                return
            time.sleep(self._poll_s)

    def _child_exited(self, c: JobContract, rc: int) -> None:
        # Nothing under the root changes any more: every directory the scan calls complete is
        # final, settled or not.
        for units, path in sorted(self._scan(self.root)):
            if units > self._committed + UNITS_EPS:
                self._commit(c, path, units)
        if rc == 0:
            c.finish_completed(max(c.executed_units, self._committed))
        elif self._stop_since is not None or c.stop.stop_requested:
            c.finish_checkpointed()  # killed by the same stop (qdel signals the whole job)
        else:
            c.fail(
                failure={"child_exit": rc, "command": self.command_run[:1]},
                code=EXIT_FAILURE,
            )

    def _settled_new_checkpoints(self) -> list[tuple[float, Path]]:
        now = time.monotonic()
        ready: list[tuple[float, Path]] = []
        for units, path in sorted(self._scan(self.root)):
            if units <= self._committed + UNITS_EPS:
                continue
            sig = tree_signature(path)
            seen = self._seen.get(path)
            if seen is None or seen[0] != sig:
                self._seen[path] = (sig, now)
            elif now - seen[1] >= self._settle_s:
                ready.append((units, path))
        return ready

    def _commit(self, c: JobContract, path: Path, units: float) -> None:
        interval = time.monotonic() - self._last_commit_t
        info = c.commit_checkpoint(path, units)
        self._committed = max(self._committed, units)
        self._last_commit_t = time.monotonic()
        self._seen.pop(path, None)
        if info is not None:
            c.stop.observe_chunk(interval)  # the supervisor's chunk: one save interval

    def _poll_progress(self, c: JobContract) -> None:
        if self._progress is None:
            return
        try:
            value = self._progress()
        except Exception as exc:  # a broken probe costs the progress figure, not the job
            message = f"{type(exc).__name__}: {exc}"
            if message != self._progress_error:
                print(f"[cgm-contract] progress probe: {message}", file=sys.stderr)
            self._progress_error = message
            return
        if value is not None:
            c.set_executed(float(value))

    def _stop_wait_over(self, c: JobContract) -> bool:
        if self._stop_since is None:
            return False
        if (
            self._max_stop_wait_s is not None
            and time.monotonic() - self._stop_since >= self._max_stop_wait_s
        ):
            return True
        deadline = c.config.deadline_epoch
        return deadline is not None and c.clock() + c.stop.est_save_s >= deadline

    # ------------------------------------------------------------------ the child
    def _signal_child(self, signum: int) -> None:
        proc = self.proc
        if proc is None:
            return
        try:
            if self._new_session:
                os.killpg(proc.pid, signum)
            else:
                proc.send_signal(signum)
        except ProcessLookupError:
            pass

    def _terminate(self) -> None:
        proc = self.proc
        if proc is None or proc.poll() is not None:
            return
        self._signal_child(signal.SIGTERM)
        try:
            proc.wait(timeout=self._term_timeout_s)
        except subprocess.TimeoutExpired:
            self._signal_child(signal.SIGKILL)
            proc.wait()


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--" not in args or args.index("--") == len(args) - 1:
        print(
            "usage: python -m cgm_ml.contract.supervisor <contract flags> -- <command ...>",
            file=sys.stderr,
        )
        return 2
    split = args.index("--")
    own, child = args[:split], args[split + 1 :]
    parser = build_arg_parser(
        "Run a command under the job contract.", default_kind="training_step"
    )
    parser.add_argument("--resume-arg", default="--resume_from_checkpoint")
    parser.add_argument("--settle-s", type=float, default=5.0)
    parser.add_argument("--poll-s", type=float, default=2.0)
    parser.add_argument("--term-timeout-s", type=float, default=60.0)
    parser.add_argument("--max-stop-wait-s", type=float, default=None)
    ns = parser.parse_args(own)
    try:
        cfg = config_from_namespace(ns)
    except ValueError as exc:
        parser.error(str(exc))

    def command(start: ResumePoint) -> list[str]:
        if start.path is None:
            return list(child)
        return [*child, ns.resume_arg, str(start.path)]

    supervisor = Supervisor(
        JobContract(cfg),
        command,
        poll_s=ns.poll_s,
        settle_s=ns.settle_s,
        term_timeout_s=ns.term_timeout_s,
        max_stop_wait_s=ns.max_stop_wait_s,
    )
    return supervisor.run()


if __name__ == "__main__":
    raise SystemExit(main())
