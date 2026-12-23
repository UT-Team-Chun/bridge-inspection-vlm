"""When to stop: a signal, the soft deadline or the test hook -- decided at chunk boundaries only.

Signal handlers only set a flag. Work stops at the next chunk boundary, where the loop asks
``StopController.decide``; the answer there is

    stop_requested  OR  now + 1.5 * ema_chunk_seconds + est_save_seconds >= deadline

i.e. "starting one more chunk (with half a chunk of margin) and then saving would cross the
deadline". On Miyabi the deadline is the PBS walltime minus a margin (``CGM_DEADLINE_EPOCH``);
SIGTERM is k8s suspending the Job (the Site, Kueue) or ``qdel``.

In a distributed run every rank must reach the same decision at the same boundary, or one rank
saves while another starts the next chunk and the job hangs. ``decide`` therefore passes its local
answer through ``reduce_max`` (default: identity). With torch.distributed::

    def reduce_max(flag: bool) -> bool:
        t = torch.tensor([int(flag)], device=device)
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX)
        return bool(t.item())

``decide`` is then a collective: every rank calls it, at every boundary, the same number of times.
"""

from __future__ import annotations

import signal
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from types import FrameType
from typing import Any

DEADLINE_SAFETY = 1.5
EMA_ALPHA = 0.3
UNITS_EPS = 1e-9
STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT)


def deadline_stop_due(
    now: float,
    deadline: float | None,
    ema_chunk_s: float | None,
    est_save_s: float,
    safety: float = DEADLINE_SAFETY,
) -> bool:
    """True when one more chunk (with margin) plus a save would end at or past ``deadline``."""
    if deadline is None:
        return False
    chunk = max(ema_chunk_s or 0.0, 0.0)
    return now + safety * chunk + max(est_save_s, 0.0) >= deadline


def _identity(flag: bool) -> bool:
    return flag


class Ema:
    """Exponential moving average; the first observation is taken as is."""

    def __init__(self, alpha: float = EMA_ALPHA) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self.alpha = alpha
        self.value: float | None = None
        self.count = 0

    def update(self, x: float) -> float:
        x = float(x)
        self.value = x if self.value is None else self.alpha * x + (1.0 - self.alpha) * self.value
        self.count += 1
        return self.value


@dataclass(frozen=True)
class StopDecision:
    stop: bool
    reason: str | None = None  # "signal:SIGTERM", "deadline", "force_stop_at", "peer", ...

    def __bool__(self) -> bool:
        return self.stop


class StopController:
    def __init__(
        self,
        *,
        deadline_epoch: float | None = None,
        force_stop_at: float | None = None,
        est_save_s: float = 0.0,
        reduce_max: Callable[[bool], bool] | None = None,
        clock: Callable[[], float] = time.time,
        safety: float = DEADLINE_SAFETY,
        ema_alpha: float = EMA_ALPHA,
    ) -> None:
        self.deadline_epoch = deadline_epoch
        self.force_stop_at = force_stop_at
        self.safety = safety
        self.reduce_max: Callable[[bool], bool] = reduce_max or _identity
        self._clock = clock
        self._chunk = Ema(ema_alpha)
        self._save = Ema(ema_alpha)
        self._est_save_default = float(est_save_s)
        self._signal_reason: str | None = None
        self._manual_reason: str | None = None
        self._decided: StopDecision | None = None
        self._previous: dict[int, Any] = {}

    # ------------------------------------------------------------------ signals
    def install_signal_handlers(self, signums: Iterable[int] = STOP_SIGNALS) -> bool:
        """Route SIGTERM/SIGINT to a flag. Only the main thread can do this (False otherwise)."""
        if threading.current_thread() is not threading.main_thread():
            return False
        for signum in signums:
            if signum not in self._previous:
                self._previous[signum] = signal.getsignal(signum)
            signal.signal(signum, self._on_signal)
        return True

    def restore_signal_handlers(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        for signum, handler in self._previous.items():
            try:
                signal.signal(signum, handler if handler is not None else signal.SIG_DFL)
            except (TypeError, ValueError):
                signal.signal(signum, signal.SIG_DFL)
        self._previous.clear()

    def _on_signal(self, signum: int, frame: FrameType | None) -> None:
        # A flag and nothing else: the chunk in progress finishes, the boundary decides.
        if self._signal_reason is None:
            self._signal_reason = f"signal:{signal.Signals(signum).name}"

    def request_stop(self, reason: str = "requested") -> None:
        if self._manual_reason is None:
            self._manual_reason = reason

    @property
    def stop_requested(self) -> bool:
        return self._signal_reason is not None or self._manual_reason is not None

    @property
    def reason(self) -> str | None:
        """Why the job is stopping: the decision taken, else a request not yet acted on."""
        if self._decided is not None:
            return self._decided.reason
        return self._signal_reason or self._manual_reason

    # ------------------------------------------------------------------ timing
    def observe_chunk(self, seconds: float) -> None:
        if seconds >= 0:
            self._chunk.update(seconds)

    def observe_save(self, seconds: float) -> None:
        if seconds >= 0:
            self._save.update(seconds)

    @property
    def ema_chunk_s(self) -> float | None:
        return self._chunk.value

    @property
    def est_save_s(self) -> float:
        """The configured estimate until a save has been measured, then the measured average."""
        return self._save.value if self._save.value is not None else self._est_save_default

    def deadline_due(self, now: float | None = None) -> bool:
        return deadline_stop_due(
            self._clock() if now is None else now,
            self.deadline_epoch,
            self.ema_chunk_s,
            self.est_save_s,
            self.safety,
        )

    # ------------------------------------------------------------------ the decision
    def local_reason(self, executed_units: float | None = None) -> str | None:
        """This process's own reason to stop at this boundary (no collective)."""
        if self._signal_reason is not None:
            return self._signal_reason
        if self._manual_reason is not None:
            return self._manual_reason
        if (
            self.force_stop_at is not None
            and executed_units is not None
            and executed_units >= self.force_stop_at - UNITS_EPS
        ):
            return "force_stop_at"
        if self.deadline_due():
            return "deadline"
        return None

    def decide(self, executed_units: float | None = None) -> StopDecision:
        """Stop at this boundary? A collective when ``reduce_max`` is: call it on every rank.

        Once the answer is yes it stays yes, without another reduction (every rank latched the
        same answer, so the calls stay matched).
        """
        if self._decided is not None:
            return self._decided
        local = self.local_reason(executed_units)
        if not self.reduce_max(local is not None):
            return StopDecision(False)
        self._decided = StopDecision(True, local or "peer")
        return self._decided
