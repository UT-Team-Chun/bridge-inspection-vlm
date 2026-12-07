"""GPU facts for the status record: the devices this process was given, and their state now.

NVML (``pynvml``, shipped by ``nvidia-ml-py``) is optional. Without it -- the Mac, a CPU node --
every ``gpu_state`` field is null and ``allocated_gpus.uuids`` is empty, so a reader always finds
the same keys. Keys and throttle-reason names mirror ``runner.workloads.runtime`` (``GpuProbe``,
``allocated_gpus``, ``THROTTLE_BITS``): ``m5_profile_sweep.py`` (``scripts/`` of
runner/grid-compute-research) reads ``gpu_state.throttle`` and ``allocated_gpus.uuids`` to decide
whether a cap was binding and on which GPU.
"""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import Any, Protocol

try:
    import pynvml
except ImportError:  # the Mac and CPU-only images
    pynvml = None

THROTTLE_BITS: dict[str, int] = {
    "gpu_idle": 0x1,
    "applications_clocks_setting": 0x2,
    "sw_power_cap": 0x4,
    "hw_slowdown": 0x8,
    "sync_boost": 0x10,
    "sw_thermal_slowdown": 0x20,
    "hw_thermal_slowdown": 0x40,
    "hw_power_brake_slowdown": 0x80,
    "display_clock_setting": 0x100,
}
GPU_STATE_KEYS = ("util_pct", "mem_util_pct", "clock_sm_mhz", "temp_c", "power_w", "throttle")
_NVML_CLOCK_SM = 1
_NVML_TEMPERATURE_GPU = 0
# NVML renamed the throttle-reason query in CUDA 12; try both, like Runner.
_THROTTLE_QUERIES = (
    "nvmlDeviceGetCurrentClocksThrottleReasons",
    "nvmlDeviceGetCurrentClocksEventReasons",
)


class Telemetry(Protocol):
    def allocated(self) -> dict[str, Any]: ...

    def sample(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


def empty_gpu_state() -> dict[str, Any]:
    return dict.fromkeys(GPU_STATE_KEYS)


def device_nodes() -> list[str]:
    """``/dev/nvidia<N>`` present in this container or node (Runner's allocation evidence)."""
    try:
        return sorted(p.name for p in Path("/dev").glob("nvidia[0-9]*"))
    except OSError:
        return []


def _text(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


class GpuTelemetry:
    """NVML on the first visible device (index 0), as Runner's ``GpuProbe`` does.

    With the nvidia RuntimeClass, NVML inside the container enumerates exactly the injected
    devices; on Miyabi-G a node has one GH200. ``sample`` is called from the status publisher
    thread, never from the work loop.
    """

    def __init__(self, index: int = 0) -> None:
        self._nvml: Any = None
        self._handle: Any = None
        self.status = "unavailable"
        if pynvml is None:
            return
        try:
            pynvml.nvmlInit()
        except Exception as exc:
            self.status = f"error: {exc}"
            return
        self._nvml = pynvml
        self.status = "ok"
        try:
            if pynvml.nvmlDeviceGetCount() > index:
                self._handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        except Exception as exc:
            self.status = f"error: {exc}"

    def device_count(self) -> int | None:
        if self._nvml is None:
            return None
        try:
            return int(self._nvml.nvmlDeviceGetCount())
        except Exception:
            return None

    def uuids(self) -> list[str]:
        out: list[str] = []
        count = self.device_count()
        for i in range(count or 0):
            try:
                handle = self._nvml.nvmlDeviceGetHandleByIndex(i)
                out.append(_text(self._nvml.nvmlDeviceGetUUID(handle)))
            except Exception:
                continue
        return out

    def allocated(self) -> dict[str, Any]:
        """What this process actually got, not what was requested (Runner's keys, plus
        ``cuda_visible_devices`` for PBS)."""
        return {
            "device_nodes": device_nodes(),
            "uuids": self.uuids(),
            "nvml": self.status,
            "requested_gpu_id": os.environ.get("RUNNER_GPU_ID"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }

    def sample(self) -> dict[str, Any]:
        out = empty_gpu_state()
        nvml, handle = self._nvml, self._handle
        if nvml is None or handle is None:
            return out
        with contextlib.suppress(Exception):
            rates = nvml.nvmlDeviceGetUtilizationRates(handle)
            out["util_pct"] = int(rates.gpu)
            out["mem_util_pct"] = int(rates.memory)
        with contextlib.suppress(Exception):
            out["clock_sm_mhz"] = int(nvml.nvmlDeviceGetClockInfo(handle, _NVML_CLOCK_SM))
        with contextlib.suppress(Exception):
            out["temp_c"] = int(nvml.nvmlDeviceGetTemperature(handle, _NVML_TEMPERATURE_GPU))
        with contextlib.suppress(Exception):
            out["power_w"] = nvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
        for name in _THROTTLE_QUERIES:
            try:
                bits = int(getattr(nvml, name)(handle))
            except Exception:
                continue
            out["throttle"] = sorted(n for n, b in THROTTLE_BITS.items() if bits & b)
            break
        return out

    def close(self) -> None:
        if self._nvml is not None:
            with contextlib.suppress(Exception):
                self._nvml.nvmlShutdown()
        self._nvml = None
        self._handle = None


def cuda_available() -> bool:
    """Whether a CUDA device is there, judged without importing torch.

    NVML's device count when NVML loads; otherwise whether ``/dev/nvidia<N>`` exists. An entry
    point that already imports torch should pass ``cuda_probe=torch.cuda.is_available`` to the
    contract instead: that is the check Runner's ``--require-cuda`` makes.
    """
    telemetry = GpuTelemetry()
    try:
        count = telemetry.device_count()
    finally:
        telemetry.close()
    if count is not None:
        return count > 0
    return bool(device_nodes())
