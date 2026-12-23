"""Fixtures for the job-contract tests (CPU only; no torch, no CUDA)."""

from __future__ import annotations

import json
import os
import signal
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from cgm_ml.contract.config import ContractConfig
from cgm_ml.contract.job_contract import JobContract

FAKE_GPU_STATE = {
    "util_pct": 97,
    "mem_util_pct": 40,
    "clock_sm_mhz": 1755,
    "temp_c": 61,
    "power_w": 248.5,
    "throttle": ["sw_power_cap"],
}


class FakeTelemetry:
    """What NVML would report on a capped GPU."""

    def __init__(self) -> None:
        self.samples = 0
        self.closed = False

    def allocated(self) -> dict[str, Any]:
        return {
            "device_nodes": ["nvidia0"],
            "uuids": ["GPU-00000000-fake"],
            "nvml": "ok",
            "requested_gpu_id": None,
            "cuda_visible_devices": None,
        }

    def sample(self) -> dict[str, Any]:
        self.samples += 1
        return dict(FAKE_GPU_STATE)

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def make_config(tmp_path: Path) -> Callable[..., ContractConfig]:
    def make(**changes: Any) -> ContractConfig:
        base: dict[str, Any] = {
            "job_id": "job-a",
            "work_units": 20.0,
            "chunk_units": 4.0,
            "status_file": tmp_path / "status" / "job-a.json",
            "checkpoint_dir": tmp_path / "ckpt" / "job-a",
            "attempt": "tz-job-a-a1",
            "status_interval_s": 60.0,  # no heartbeat unless a test asks for one
            "checkpoint_every_s": 0.0,
            "est_save_s": 0.0,
            "config_digest": "cfg-1",
        }
        base.update(changes)
        return ContractConfig(**base)

    return make


@pytest.fixture
def make_contract() -> Iterator[Callable[..., JobContract]]:
    made: list[JobContract] = []
    sigterm = signal.getsignal(signal.SIGTERM)
    sigint = signal.getsignal(signal.SIGINT)

    def make(config: ContractConfig, **kwargs: Any) -> JobContract:
        kwargs.setdefault("cuda_probe", lambda: True)
        kwargs.setdefault("telemetry", FakeTelemetry())
        contract = JobContract(config, **kwargs)
        made.append(contract)
        return contract

    yield make
    for contract in made:
        contract.close()
    # every contract restores what it replaced; a test that leaks a handler fails here
    assert signal.getsignal(signal.SIGTERM) == sigterm
    assert signal.getsignal(signal.SIGINT) == sigint


@pytest.fixture
def state_saver() -> Callable[[JobContract], Callable[[float], list[Path]]]:
    """A ``save(units)`` that writes a small two-file checkpoint the way a job would."""

    def for_contract(contract: JobContract) -> Callable[[float], list[Path]]:
        def save(units: float) -> list[Path]:
            d = contract.new_checkpoint_dir(units)
            (d / "state.json").write_text(json.dumps({"units": units}))
            (d / "weights.bin").write_bytes(os.urandom(4096))
            return [d / "state.json", d / "weights.bin"]

        return save

    return for_contract
