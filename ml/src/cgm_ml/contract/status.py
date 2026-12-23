"""The status record: one JSON file, replaced atomically, written off the work loop.

It is the Runner Site's progress file (``runner.io/progress-file``; the Site reads only
``executed_units`` and ``checkpointed_units``), the research runner's status file, and what
``m5_profile_sweep.py`` (runner/grid-compute-research) samples for a cap sweep.

Behaviour mirrors ``runner.workloads.runtime.StatusPublisher``:

* one background thread writes; the work loop never waits on (network) storage, except for a
  forced write -- a phase change, a checkpoint, the end -- which must not be lost;
* when the canonical name refuses a replace (the EIO entries GlusterFS left after the 2026-09-12
  power loss), the attempt publishes to ``<stem>--<attempt>.json`` beside it from then on; readers
  take the newest record of either name by its own clock ``t`` (``read_status``).

Unlike Runner's publisher this one also rewrites the record every ``interval_s`` by itself, from
a snapshot of the job's current state, so a long chunk does not look like a stalled job.
"""

from __future__ import annotations

import glob
import json
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cgm_ml.contract.fsio import write_json_atomic

PUBLISH_TIMEOUT_S = 30.0


def alt_status_path(path: Path, attempt: str | None) -> Path:
    """The per-attempt fallback name (Runner: ``<stem>--<attempt><suffix>``, same directory)."""
    tag = (attempt or "attempt").replace("/", "_")
    return path.with_name(f"{path.stem}--{tag}{path.suffix}")


def status_paths(path: Path) -> list[Path]:
    """The canonical file and every per-attempt fallback beside it."""
    out = [path]
    pattern = f"{glob.escape(path.stem)}--*{glob.escape(path.suffix)}"
    try:
        out += sorted(p for p in path.parent.glob(pattern) if p != path)
    except OSError:
        pass
    return out


def _record_t(rec: dict[str, Any]) -> float:
    try:
        return float(rec.get("t", 0.0))
    except (TypeError, ValueError):
        return 0.0


def read_status_records(path: Path) -> list[dict[str, Any]]:
    """Every readable record under the canonical name and its fallbacks (junk is skipped)."""
    records: list[dict[str, Any]] = []
    for p in status_paths(path):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(rec, dict):
            records.append(rec)
    return records


def read_status(path: Path) -> dict[str, Any] | None:
    """The newest record by its own clock -- what Runner's ``read_status`` returns."""
    best: dict[str, Any] | None = None
    for rec in read_status_records(path):
        if best is None or _record_t(rec) > _record_t(best):
            best = rec
    return best


class StatusPublisher:
    """Writes ``snapshot()`` to the status file every ``interval_s`` and whenever asked.

    ``snapshot`` is called on the publisher thread and returns the record to write (``None``:
    nothing to write yet). ``publish_now`` asks for a write of a snapshot taken after the call and
    waits for it; ``close`` writes a last snapshot and stops the thread.
    """

    def __init__(
        self,
        path: Path,
        *,
        attempt: str | None,
        snapshot: Callable[[], dict[str, Any] | None],
        interval_s: float,
    ) -> None:
        self.path = Path(path)
        self.alt_path = alt_status_path(self.path, attempt)
        self._snapshot = snapshot
        self._interval_s = max(float(interval_s), 0.01)
        self._use_alt = False
        self._cond = threading.Condition()
        self._requested = 0  # tickets handed out by publish_now/close
        self._served = 0  # highest ticket whose snapshot has been written (or attempted)
        self._closing = False
        self._thread: threading.Thread | None = None
        self._write_lock = threading.Lock()
        self.writes = 0
        self.errors = 0
        self.last_error: str | None = None

    @property
    def using_fallback(self) -> bool:
        return self._use_alt

    @property
    def current_path(self) -> Path:
        return self.alt_path if self._use_alt else self.path

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._run, name="cgm-status-publisher", daemon=True
            )
            self._thread.start()

    def publish_now(self, timeout_s: float = PUBLISH_TIMEOUT_S) -> bool:
        """Write a fresh snapshot now; True once it has been written (or attempted)."""
        with self._cond:
            thread = self._thread
            threaded = thread is not None and thread.is_alive() and not self._closing
            if threaded:
                self._requested += 1
                ticket = self._requested
                self._cond.notify_all()
                end = time.monotonic() + timeout_s
                while self._served < ticket:
                    remaining = end - time.monotonic()
                    if remaining <= 0:
                        return False
                    self._cond.wait(remaining)
        if not threaded:
            self._write_once()  # not started, or closing: write in the caller's thread
        return True

    def close(self, timeout_s: float = PUBLISH_TIMEOUT_S) -> None:
        with self._cond:
            if self._closing:
                return
            self._closing = True
            self._requested += 1
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout_s)

    def _run(self) -> None:
        while True:
            with self._cond:
                if self._served >= self._requested and not self._closing:
                    self._cond.wait(self._interval_s)  # a request, or the heartbeat interval
                ticket = self._requested
                closing = self._closing
            self._write_once()
            with self._cond:
                self._served = max(self._served, ticket)
                self._cond.notify_all()
            if closing:
                return

    def _write_once(self) -> None:
        try:
            record = self._snapshot()
        except Exception as exc:  # a bug in the snapshot must not stop the heartbeat
            self._note_error(f"snapshot failed: {type(exc).__name__}: {exc}")
            return
        if record is None:
            return
        with self._write_lock:
            if not self._use_alt:
                try:
                    write_json_atomic(self.path, record)
                    self.writes += 1
                    return
                except OSError as exc:
                    # Sticky for this attempt: the refusal seen on GlusterFS was permanent, and
                    # the reader takes the newest record of either name by its own clock.
                    self._use_alt = True
                    self._note_error(f"{self.path} refused a write ({exc}); using {self.alt_path}")
            try:
                write_json_atomic(self.alt_path, record)
                self.writes += 1
            except OSError as exc:  # a NAS blip must not take the workload down
                self._note_error(f"{self.alt_path}: {exc}")

    def _note_error(self, message: str) -> None:
        self.errors += 1
        if message != self.last_error:
            print(f"[cgm-contract] status: {message}", file=sys.stderr)
        self.last_error = message
