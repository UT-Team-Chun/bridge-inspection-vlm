"""The job contract: one process-side protocol for Miyabi PBS jobs, onprem-k8s Jobs and Runner Site
managed Jobs.

Stop -- SIGTERM/SIGINT (k8s suspend, ``qdel``), the soft deadline (``CGM_DEADLINE_EPOCH``,
``--deadline-epoch``) or the test hook ``CGM_FORCE_STOP_AT`` -- means: finish the chunk in
progress, commit a verified checkpoint, publish ``checkpointed``, exit 0. Start means: resume from
the newest checkpoint that verifies, or refuse (exit 4) rather than redo work the scheduler
already counts as done. A cap-sweep point (``--profile-mode``) does neither: it only measures the
rate, so it always starts fresh and never saves (no timed, stop or final checkpoint).

The status record mirrors ``runner_research.workloads.train``: the same keys and phases (``saving`` only
while stopping, never for a periodic save), the same rule for a record whose progress is not known
(no ``executed_units``/``checkpointed_units`` at all: the Site and the research runner adopt those
fields from any record, and a 0 would erase the checkpoint they hold), the same exit codes::

    0  completed, or checkpointed and stopped
    1  any other failure
    3  --require-cuda and no CUDA device (the probe is injectable)
    4  resume requested and nothing verifies

Typical use (``loop.run_chunks`` and the adapters wrap exactly this)::

    contract = JobContract(parse_contract_args())
    start = contract.begin()                  # ContractExit(3|4) after publishing "failed"
    ...load state from start.path...
    contract.set_phase("running")
    while not done:
        if contract.should_stop():            # collective when reduce_max is
            contract.set_phase("saving")
            contract.commit_checkpoint(save(units), units)
            return contract.finish_checkpointed()
        ...one chunk...
        contract.chunk_done(units, seconds)
"""

from __future__ import annotations

import contextlib
import copy
import json
import os
import shutil
import socket
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

from cgm_ml.contract.checkpoint import (
    CheckpointInfo,
    checkpoint_name,
    commit_checkpoint_dir,
    find_resumable,
    list_checkpoint_files,
    prune_checkpoints,
    read_manifest,
)
from cgm_ml.contract.config import ContractConfig
from cgm_ml.contract.gpu import GpuTelemetry, Telemetry, cuda_available, empty_gpu_state
from cgm_ml.contract.status import StatusPublisher, read_status_records
from cgm_ml.contract.stop import StopController, StopDecision

EXIT_OK = 0
EXIT_FAILURE = 1
EXIT_CUDA_UNAVAILABLE = 3
EXIT_RESUME_REFUSED = 4

PHASES = frozenset({"loading", "running", "saving", "checkpointed", "completed", "failed"})
UNITS_EPS = 1e-9

# Keys the contract owns. annotate() refuses them, so a caller's extra field can never overwrite
# the progress the Site reads.
RESERVED_KEYS = frozenset(
    {
        "job_id",
        "phase",
        "attempt",
        "host",
        "node",
        "site",
        "workload_id",
        "unit_definition",
        "config_digest",
        "device",
        "resume",
        "failure",
        "executed_units",
        "checkpointed_units",
        "recorded_checkpointed_units",
        "work_units",
        "allocated_gpus",
        "gpu_state",
        "last_unit_s",
        "last_chunk_s",
        "last_checkpoint",
        "checkpoint_path",
        "checkpoint_error",
        "stop_reason",
        "deadline_epoch",
        "t",
    }
)

CheckpointTarget = Path | str | Iterable[Path | str]


class ContractExit(Exception):
    """``begin()`` refused to start the work; ``code`` is the process exit code (3 or 4)."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ResumePoint:
    """Where the work starts: ``units`` done, and the verified checkpoint to load (if any)."""

    units: float
    path: Path | None = None
    manifest: dict[str, Any] | None = None
    report: dict[str, Any] | None = None

    @property
    def resumed(self) -> bool:
        return self.path is not None


def _same_dir(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return a == b


class JobContract:
    """State, status publication, stop decisions and checkpoint commits for one job attempt.

    ``writer=False`` on every rank but one in a distributed run: those ranks take the same
    decisions (``reduce_max``) but publish nothing and write no manifest.
    """

    def __init__(
        self,
        config: ContractConfig,
        *,
        cuda_probe: Callable[[], bool] | None = None,
        telemetry: Telemetry | None = None,
        reduce_max: Callable[[bool], bool] | None = None,
        clock: Callable[[], float] = time.time,
        install_signals: bool = True,
        writer: bool = True,
        device: str | None = None,
    ) -> None:
        self.config = config
        self.writer = writer
        self.clock = clock
        self.device = device
        self._device_override = device
        self._cuda_probe = cuda_probe or cuda_available
        self._telemetry = telemetry
        self.stop = StopController(
            deadline_epoch=config.deadline_epoch,
            force_stop_at=config.force_stop_at,
            est_save_s=config.est_save_s,
            reduce_max=reduce_max,
            clock=clock,
        )
        self._lock = threading.RLock()
        self._host = socket.gethostname()
        self._node = os.environ.get("RUNNER_NODE") or os.environ.get("NODE_NAME")
        self._phase: str | None = None
        self._progress_known = False
        self._executed = 0.0
        self._checkpointed = 0.0
        self._prior_checkpointed = 0.0
        self._resume_report: dict[str, Any] | None = None
        self._failure: dict[str, Any] | None = None
        self._allocated: dict[str, Any] | None = None
        self._last_unit_s: float | None = None
        self._last_chunk_s: float | None = None
        self._last_checkpoint: dict[str, Any] | None = None
        self._checkpoint_path: str | None = None
        self._checkpoint_error: str | None = None
        self._extra: dict[str, Any] = {}
        self._lineage: list[CheckpointInfo] = []
        self._refused_integrity: set[Path] = set()
        self._last_save_t = clock()
        self._publisher: StatusPublisher | None = None
        self._begun = False
        self._resume_point: ResumePoint | None = None
        self._closed = False
        self._exit_code: int | None = None
        if install_signals:
            self.stop.install_signal_handlers()

    # ------------------------------------------------------------------ read-only views
    @property
    def executed_units(self) -> float:
        with self._lock:
            return self._executed

    @property
    def checkpointed_units(self) -> float:
        with self._lock:
            return self._checkpointed

    @property
    def phase(self) -> str | None:
        return self._phase

    @property
    def exit_code(self) -> int | None:
        return self._exit_code

    @property
    def lineage(self) -> tuple[CheckpointInfo, ...]:
        with self._lock:
            return tuple(self._lineage)

    @property
    def publisher(self) -> StatusPublisher | None:
        return self._publisher

    @property
    def begun(self) -> bool:
        return self._begun

    @property
    def resume_point(self) -> ResumePoint | None:
        """What ``begin()`` returned (``None`` before it succeeded)."""
        return self._resume_point

    @property
    def closed(self) -> bool:
        return self._closed

    # ------------------------------------------------------------------ start
    def begin(self) -> ResumePoint:
        """Check CUDA, resolve the resume, start publishing (phase ``loading``).

        Raises ``ContractExit`` (3: no CUDA under ``--require-cuda``; 4: resume refused) after
        publishing a ``failed`` record that carries no progress fields.
        """
        if self._begun:
            raise RuntimeError("JobContract.begin() was already called")
        self._begun = True
        cfg = self.config
        # every rank reads it, so that every rank takes the same resume decision
        self._prior_checkpointed = self._recorded_checkpointed_units()
        cuda_ok = bool(self._cuda_probe())
        self.device = self._device_override or ("cuda" if cuda_ok else "cpu")
        if self.writer:
            if self._telemetry is None:
                self._telemetry = GpuTelemetry()
            self._allocated = self._telemetry.allocated()
        if cfg.require_cuda and not cuda_ok:
            self._refuse(
                EXIT_CUDA_UNAVAILABLE,
                {"cuda_unavailable": "--require-cuda, and the CUDA probe found no device"},
                "CUDA required but unavailable",
            )
        point = self._resolve_resume()
        with self._lock:
            self._executed = self._checkpointed = point.units
            self._progress_known = True
            self._last_save_t = self.clock()
            self._phase = "loading"
            self._resume_point = point
        self._start_publisher()
        self._publish_now()
        return point

    def _recorded_checkpointed_units(self) -> float:
        """The most checkpointed work any earlier record of this job claims (0 if none).

        Read before this attempt writes anything. ``recorded_checkpointed_units`` is what a refused
        attempt carries forward, so a second attempt on the same broken mount refuses too.
        """
        best = 0.0
        for rec in read_status_records(self.config.status_file):
            if rec.get("job_id") not in (None, self.config.job_id):
                continue
            for key in ("checkpointed_units", "recorded_checkpointed_units"):
                with contextlib.suppress(TypeError, ValueError):
                    best = max(best, float(rec.get(key) or 0.0))
        return best

    def _resolve_resume(self) -> ResumePoint:
        cfg = self.config
        if cfg.resume_from is None:
            return ResumePoint(units=0.0)
        if cfg.profile_mode:  # every sweep point starts fresh, whatever the root holds
            report: dict[str, Any] = {
                "root": str(cfg.resume_from),
                "policy": cfg.resume_policy,
                "restored_step": None,
                "refused": [],
                "fresh_start": True,
                "skipped": "profile_mode",
            }
            with self._lock:
                self._resume_report = report
            return ResumePoint(units=0.0, report=report)
        scan = find_resumable(cfg.resume_from, config_digest=cfg.config_digest)
        report = scan.report(policy=cfg.resume_policy)
        chosen = scan.chosen
        if chosen is not None:
            with self._lock:
                self._resume_report = report
                self._refused_integrity = scan.integrity_refused()
                self._lineage = [chosen]
            return ResumePoint(chosen.units, chosen.path, chosen.manifest, report)
        if cfg.resume_policy == "if-present" and not scan.refused:
            recorded = self._prior_checkpointed
            if recorded <= UNITS_EPS:
                report = {**report, "fresh_start": True}
                with self._lock:
                    self._resume_report = report
                return ResumePoint(units=0.0, report=report)
            why = [
                {
                    "why": f"the status file records {recorded:g} checkpointed units, "
                    f"but no checkpoint exists under {cfg.resume_from}"
                }
            ]
        else:
            why = scan.refusals() or [{"why": f"no checkpoint under {cfg.resume_from}"}]
        with self._lock:
            self._resume_report = report
        self._refuse(
            EXIT_RESUME_REFUSED,
            {"resume_refused": why},
            f"resume refused: {json.dumps(why)[:400]}",
        )

    def _refuse(self, code: int, failure: dict[str, Any], message: str) -> NoReturn:
        with self._lock:
            self._phase = "failed"
            self._failure = failure
            self._exit_code = code
        print(f"[cgm-contract] {message}", file=sys.stderr)
        self._start_publisher()
        self._publish_now()
        self.close()
        raise ContractExit(code, message)

    # ------------------------------------------------------------------ progress
    def set_phase(self, phase: str) -> None:
        """Change the phase; a change is written at once (and waited for)."""
        if phase not in PHASES:
            raise ValueError(f"unknown phase {phase!r} (one of {sorted(PHASES)})")
        with self._lock:
            changed = phase != self._phase
            self._phase = phase
        if changed:
            self._publish_now()

    def set_executed(self, units: float) -> None:
        """Work done so far, in units. Never goes backwards."""
        with self._lock:
            self._executed = max(self._executed, float(units))

    def chunk_done(self, units: float, seconds: float | None = None) -> None:
        """A chunk ended at ``units`` after ``seconds``: progress, and the chunk-time average the
        deadline decision uses."""
        with self._lock:
            before = self._executed
            self._executed = max(before, float(units))
            delta = self._executed - before
            if seconds is not None:
                self._last_chunk_s = float(seconds)
                if delta > UNITS_EPS:
                    self._last_unit_s = float(seconds) / delta
        if seconds is not None:
            self.stop.observe_chunk(float(seconds))

    def annotate(self, **fields: Any) -> None:
        """Workload-specific fields for the status record (``train_loss``, ``val_loss``, ...)."""
        clash = RESERVED_KEYS.intersection(fields)
        if clash:
            raise ValueError(f"reserved status keys: {sorted(clash)}")
        with self._lock:
            self._extra.update(fields)

    def note_checkpoint_error(self, message: str) -> None:
        """A save that could not be made: reported, never fatal (work goes on; Runner)."""
        with self._lock:
            self._checkpoint_error = message[:500]
        print(f"[cgm-contract] checkpoint: {message}", file=sys.stderr)
        self._publish_now()

    # ------------------------------------------------------------------ decisions
    def should_stop(self) -> StopDecision:
        """Stop at this boundary? A collective when ``reduce_max`` is one. The caller then
        publishes ``saving`` (or finishes), which carries ``stop_reason``."""
        return self.stop.decide(self.executed_units)

    def any_rank(self, flag: bool) -> bool:
        """``flag`` OR-ed over the ranks (``reduce_max``); for decisions that gate collectives."""
        return bool(self.stop.reduce_max(bool(flag)))

    def periodic_save_due(self) -> bool:
        """A timed save is due (``--checkpoint-every-s``; never in profile mode). A collective
        when ``reduce_max`` is one, so every rank saves at the same boundary."""
        cfg = self.config
        if not cfg.periodic_saves:
            return False
        with self._lock:
            local = (
                self._executed > self._checkpointed + UNITS_EPS
                and self.clock() - self._last_save_t >= cfg.checkpoint_every_s
            )
        return self.any_rank(local)

    # ------------------------------------------------------------------ checkpoints
    def checkpoint_dir_for(self, units: float) -> Path:
        return self.config.checkpoint_dir / checkpoint_name(units)

    def new_checkpoint_dir(self, units: float) -> Path:
        """An empty directory for a save at ``units`` (``<root>/ckpt-<units>``).

        A leftover at that name that this run did not commit (an attempt that died mid-save, a
        checkpoint refused at resume) is removed first, so old and new files never mix. Another
        configuration's checkpoint is never removed: that is a shared root, and an error.
        """
        path = self.checkpoint_dir_for(units)
        if not self.writer:
            return path
        if path.exists():
            if any(_same_dir(path, info.path) for info in self.lineage):
                raise RuntimeError(f"{path} is a checkpoint this run committed")
            manifest, _ = read_manifest(path)
            if manifest is not None and manifest.get("config_digest") != self.config.config_digest:
                raise RuntimeError(
                    f"{path} holds a checkpoint of config {manifest.get('config_digest')}, "
                    f"not {self.config.config_digest}: two configurations share one checkpoint root"
                )
            shutil.rmtree(path)
        path.mkdir(parents=True)
        return path

    def commit_checkpoint(
        self,
        target: CheckpointTarget,
        units: float,
        *,
        save_s: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> CheckpointInfo | None:
        """Make the save at ``units`` a checkpoint: fsync + SHA-256 every file, write the manifest
        atomically, and only then advance ``checkpointed_units`` (forced status write), then prune
        to the newest ``keep_checkpoints``.

        ``target``: a checkpoint directory (every file in it), or files/directories that all lie
        in one directory directly under the checkpoint root. Returns ``None`` -- reported as
        ``checkpoint_error``, the work goes on -- if the files cannot be made durable.
        """
        units = float(units)
        if not self.writer:
            with self._lock:  # keep the ranks' state symmetric; rank 0 does the writing
                self._executed = max(self._executed, units)
                self._checkpointed = max(self._checkpointed, units)
                self._last_save_t = self.clock()
            return None
        if isinstance(target, (str, os.PathLike)) and not Path(target).exists():
            self.note_checkpoint_error(f"nothing to commit at {target}: it does not exist")
            return None
        ckpt_dir, files = self._resolve_target(target)
        cfg = self.config
        fields = {
            "job_id": cfg.job_id,
            "kind": cfg.kind,
            "unit_definition": cfg.unit_definition,
            "config_digest": cfg.config_digest,
            "workload_id": cfg.workload_id,
            "host": self._host,
            "node": self._node,
            "site": cfg.site,
            "device": self.device,
            "save_s": None if save_s is None else round(float(save_s), 4),
            "extra": dict(extra or {}),
        }
        t0 = time.perf_counter()
        try:
            info = commit_checkpoint_dir(
                ckpt_dir,
                units=units,
                files=files,
                attempt=cfg.attempt,
                fields=fields,
                now=self.clock(),
            )
        except OSError as exc:
            self.note_checkpoint_error(f"could not commit {ckpt_dir}: {exc}")
            return None
        commit_s = time.perf_counter() - t0
        with self._lock:
            self._checkpointed = max(self._checkpointed, units)
            self._executed = max(self._executed, units)
            self._last_save_t = self.clock()
            self._last_checkpoint = info.summary()
            self._checkpoint_path = str(info.path)
            self._checkpoint_error = None
            self._lineage = [i for i in self._lineage if not _same_dir(i.path, info.path)]
            self._lineage.append(info)
        self.stop.observe_save((save_s or 0.0) + commit_s)
        self._publish_now()
        self._prune()
        return info

    def _resolve_target(self, target: CheckpointTarget) -> tuple[Path, list[str] | None]:
        if isinstance(target, (str, os.PathLike)):
            single = Path(target)
            if single.is_dir():
                return single, None
            paths = [single]
        else:
            paths = [Path(p) for p in target]
        if not paths:
            raise ValueError("nothing to commit: no checkpoint files given")
        root = self.config.checkpoint_dir.resolve()
        tops: set[str] = set()
        for p in paths:
            try:
                rel = p.resolve().relative_to(root)
            except ValueError:
                raise ValueError(f"{p} is not under the checkpoint root {root}") from None
            if not rel.parts or (len(rel.parts) == 1 and not p.is_dir()):
                raise ValueError(f"{p}: checkpoint files must be inside a directory under {root}")
            tops.add(rel.parts[0])
        if len(tops) != 1:
            raise ValueError(f"checkpoint files span several directories: {sorted(tops)}")
        ckpt_dir = self.config.checkpoint_dir / tops.pop()
        base = ckpt_dir.resolve()
        files: set[str] = set()
        for p in paths:
            if p.is_dir():
                prefix = p.resolve().relative_to(base)
                files.update((prefix / f).as_posix() for f in list_checkpoint_files(p))
            else:
                files.add(p.resolve().relative_to(base).as_posix())
        return ckpt_dir, sorted(files)

    def _prune(self) -> None:
        with self._lock:
            ordered = sorted(self._lineage, key=lambda i: (i.units, i.t))
            keep = ordered[-self.config.keep_checkpoints :]
            self._lineage = keep
            refused = set(self._refused_integrity)
        try:
            prune_checkpoints(
                self.config.checkpoint_dir,
                keep,
                config_digest=self.config.config_digest,
                also_delete=refused,
            )
        except Exception as exc:  # pruning is housekeeping: never fatal
            print(f"[cgm-contract] pruning failed: {exc}", file=sys.stderr)

    # ------------------------------------------------------------------ the end
    def finish_checkpointed(self) -> int:
        """Stopped at a boundary with the work durable up to ``checkpointed_units``: exit 0."""
        return self._finish("checkpointed", EXIT_OK)

    def finish_completed(self, units: float | None = None) -> int:
        if units is not None:
            self.set_executed(units)
        return self._finish("completed", EXIT_OK)

    def fail(
        self,
        error: BaseException | str | None = None,
        *,
        code: int = EXIT_FAILURE,
        failure: dict[str, Any] | None = None,
    ) -> int:
        """Publish ``failed`` (with progress fields once progress is known) and return ``code``."""
        if isinstance(error, BaseException):
            traceback.print_exception(error, file=sys.stderr)
        if failure is None:
            if isinstance(error, BaseException):
                failure = {"error": f"{type(error).__name__}: {error}"[:500]}
            else:
                failure = {"error": str(error or "unspecified")[:500]}
        with self._lock:
            self._failure = failure
        return self._finish("failed", code)

    def _finish(self, phase: str, code: int) -> int:
        if self._closed:
            return self._exit_code if self._exit_code is not None else code
        with self._lock:
            self._phase = phase
            self._exit_code = code
        self._start_publisher()
        if not self._publish_now():
            print("[cgm-contract] the final status write timed out", file=sys.stderr)
        self.close()
        return code

    def close(self) -> None:
        """Stop publishing (one last write), restore signal handlers, release NVML."""
        if self._closed:
            return
        self._closed = True
        if self._publisher is not None:
            self._publisher.close()
        self.stop.restore_signal_handlers()
        if self._telemetry is not None:
            with contextlib.suppress(Exception):
                self._telemetry.close()

    def __enter__(self) -> JobContract:
        return self

    def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> None:
        if exc is not None and not isinstance(exc, ContractExit) and self._exit_code is None:
            self.fail(exc)
        self.close()

    # ------------------------------------------------------------------ the record
    def _start_publisher(self) -> None:
        if not self.writer or self._publisher is not None or self._closed:
            return
        self._publisher = StatusPublisher(
            self.config.status_file,
            attempt=self.config.attempt,
            snapshot=self.status_record,
            interval_s=self.config.status_interval_s,
        )
        self._publisher.start()

    def _publish_now(self) -> bool:
        if self._publisher is None or self._closed:
            return True
        return self._publisher.publish_now()

    def status_record(self) -> dict[str, Any] | None:
        """The record as it would be written now (``None`` before anything is known)."""
        cfg = self.config
        with self._lock:
            if self._phase is None:
                return None
            rec: dict[str, Any] = {
                "job_id": cfg.job_id,
                "phase": self._phase,
                "attempt": cfg.attempt,
                "host": self._host,
                "node": self._node,
                "site": cfg.site,
                "workload_id": cfg.workload_id,
                "unit_definition": cfg.unit_definition,
                "config_digest": cfg.config_digest,
                "device": self.device,
                "resume": copy.deepcopy(self._resume_report),
            }
            if self._failure is not None:
                rec["failure"] = copy.deepcopy(self._failure)
            if not self._progress_known:
                # Runner's rule: no progress fields at all rather than a 0 that would erase the
                # checkpoint the Site holds. What earlier records claimed is carried forward
                # under a key no scheduler reads, for the next attempt's resume check.
                if self._prior_checkpointed > UNITS_EPS:
                    rec["recorded_checkpointed_units"] = self._prior_checkpointed
                rec["t"] = self.clock()
                return rec
            rec.update(
                {
                    "executed_units": float(self._executed),
                    "checkpointed_units": float(self._checkpointed),
                    "work_units": float(cfg.work_units),
                    "allocated_gpus": copy.deepcopy(self._allocated),
                    "last_unit_s": self._last_unit_s,
                    "last_chunk_s": self._last_chunk_s,
                    "last_checkpoint": copy.deepcopy(self._last_checkpoint),
                    "checkpoint_path": self._checkpoint_path,
                    "checkpoint_error": self._checkpoint_error,
                    "stop_reason": self.stop.reason,
                    "deadline_epoch": cfg.deadline_epoch,
                }
            )
            extra = dict(self._extra)
        rec["gpu_state"] = empty_gpu_state()
        if self._telemetry is not None:
            with contextlib.suppress(Exception):  # NVML trouble must not block the record
                rec["gpu_state"] = self._telemetry.sample()
        for key, value in extra.items():
            rec.setdefault(key, value)
        rec["t"] = self.clock()
        return rec


def run_job(contract: JobContract, body: Callable[[JobContract], object]) -> int:
    """Run ``body`` under ``contract`` and return the process exit code.

    ``body`` calls ``begin()`` and ends with ``finish_checkpointed()``/``finish_completed()``.
    A ``ContractExit`` from ``begin()`` returns its code; any other exception publishes
    ``failed`` and returns 1; a body that returns without finishing is a failure too.
    """
    try:
        body(contract)
    except ContractExit as exc:
        contract.close()
        return exc.code
    except Exception as exc:
        return contract.fail(exc)
    except BaseException:
        contract.close()
        raise
    if contract.exit_code is None:
        return contract.fail(RuntimeError("the job returned without finishing the contract"))
    contract.close()
    return contract.exit_code
