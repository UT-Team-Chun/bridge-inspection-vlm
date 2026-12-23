"""The stop decision: signals only set a flag; the deadline math; the distributed hook."""

from __future__ import annotations

import os
import signal
import time

import pytest

from cgm_ml.contract.stop import Ema, StopController, deadline_stop_due


class FakeClock:
    def __init__(self, now: float = 1_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


@pytest.mark.parametrize(
    ("now", "ema", "save", "expected"),
    [
        (1000.0, 40.0, 30.0, False),  # 1000 + 60 + 30 = 1090 < 1100
        (1000.0, 46.0, 30.0, False),  # 1000 + 69 + 30 = 1099 < 1100
        (1000.0, 50.0, 30.0, True),  # 1000 + 75 + 30 = 1105 >= 1100
        (1000.0, None, 99.0, False),  # no chunk measured yet: only the save counts
        (1000.0, None, 100.0, True),  # exactly at the deadline is too late
        (1100.0, 0.0, 0.0, True),
    ],
)
def test_deadline_stop_due(now: float, ema: float | None, save: float, expected: bool) -> None:
    assert deadline_stop_due(now, 1100.0, ema, save) is expected


def test_no_deadline_never_stops() -> None:
    assert deadline_stop_due(1e12, None, 1e9, 1e9) is False


def test_ema_takes_the_first_value_then_smooths() -> None:
    ema = Ema(alpha=0.5)
    assert ema.value is None
    assert ema.update(10.0) == 10.0
    assert ema.update(20.0) == 15.0
    assert ema.update(15.0) == 15.0


def test_controller_stops_for_the_deadline_from_measured_chunks() -> None:
    clock = FakeClock(1000.0)
    stop = StopController(deadline_epoch=1100.0, est_save_s=10.0, clock=clock)
    assert not stop.decide(0.0)  # no chunk measured: 1000 + 10 < 1100
    stop.observe_chunk(20.0)
    clock.now = 1050.0
    assert not stop.decide(4.0)  # 1050 + 30 + 10 = 1090
    stop.observe_chunk(20.0)
    clock.now = 1061.0
    decision = stop.decide(8.0)  # 1061 + 30 + 10 = 1101
    assert decision.stop and decision.reason == "deadline"
    clock.now = 0.0
    assert stop.decide(8.0).stop  # latched: stays a stop
    assert stop.reason == "deadline"


def test_a_measured_save_replaces_the_configured_estimate() -> None:
    stop = StopController(est_save_s=30.0)
    assert stop.est_save_s == 30.0
    stop.observe_save(2.0)
    assert stop.est_save_s == 2.0


def test_force_stop_hook_counts_units() -> None:
    stop = StopController(force_stop_at=8.0)
    assert not stop.decide(4.0)
    decision = stop.decide(8.0)
    assert decision.stop and decision.reason == "force_stop_at"


def test_reduce_max_makes_every_rank_stop_together() -> None:
    calls: list[bool] = []

    def peer_wants_to_stop(flag: bool) -> bool:  # another rank got SIGTERM
        calls.append(flag)
        return True

    stop = StopController(reduce_max=peer_wants_to_stop)
    decision = stop.decide(4.0)
    assert decision.stop and decision.reason == "peer"
    assert calls == [False]
    assert stop.decide(8.0).stop and calls == [False]  # latched: no second collective


def test_reduce_max_sees_the_local_request() -> None:
    calls: list[bool] = []

    def record(flag: bool) -> bool:
        calls.append(flag)
        return flag

    stop = StopController(reduce_max=record)
    assert not stop.decide(1.0)
    stop.request_stop("operator")
    decision = stop.decide(2.0)
    assert calls == [False, True]
    assert decision.reason == "operator"


def test_sigterm_only_sets_the_flag_and_handlers_are_restored() -> None:
    before = signal.getsignal(signal.SIGTERM)
    stop = StopController()
    assert stop.install_signal_handlers()
    try:
        assert not stop.stop_requested
        os.kill(os.getpid(), signal.SIGTERM)  # the process survives: only a flag is set
        end = time.monotonic() + 5.0
        while not stop.stop_requested and time.monotonic() < end:
            time.sleep(0.001)  # another thread may take the signal; the main thread runs it
        assert stop.stop_requested
        assert stop.reason == "signal:SIGTERM"
        decision = stop.decide(3.0)
        assert decision.stop and decision.reason == "signal:SIGTERM"
    finally:
        stop.restore_signal_handlers()
    assert signal.getsignal(signal.SIGTERM) == before
