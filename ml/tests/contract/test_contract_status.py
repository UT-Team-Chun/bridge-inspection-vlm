"""The status file: atomic writes, the per-attempt fallback, the publisher thread, the keys."""

from __future__ import annotations

import errno
import json
import os
import stat
import time
from pathlib import Path
from typing import Any

import pytest

from cgm_ml.contract.fsio import write_json_atomic
from cgm_ml.contract.loop import run_chunks
from cgm_ml.contract.status import StatusPublisher, alt_status_path, read_status

# What runner_research.workloads.train publishes in every progress record, and what the Runner
# tools read from it (Site: the two units; m5_profile_sweep: t, attempt, phase, unit_definition,
# device, gpu_state.throttle, allocated_gpus.uuids; console: checkpoint_path/_error).
RUNNER_KEYS = {
    "job_id",
    "phase",
    "executed_units",
    "checkpointed_units",
    "host",
    "node",
    "site",
    "attempt",
    "allocated_gpus",
    "unit_definition",
    "config_digest",
    "device",
    "resume",
    "last_checkpoint",
    "gpu_state",
    "t",
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def wait_for(predicate: Any, timeout_s: float = 5.0) -> bool:
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def test_atomic_write_replaces_whole_and_leaves_no_temporary(tmp_path: Path) -> None:
    target = tmp_path / "status" / "job.json"
    write_json_atomic(target, {"executed_units": 1.0, "path": tmp_path})
    write_json_atomic(target, {"executed_units": 2.0})
    assert read_json(target) == {"executed_units": 2.0}
    assert sorted(p.name for p in target.parent.iterdir()) == ["job.json"]
    umask = os.umask(0)
    os.umask(umask)
    # created with the umask, not mkstemp's 0600: the Site reads it as another user
    assert stat.S_IMODE(target.stat().st_mode) == 0o666 & ~umask


def test_a_failed_replace_keeps_the_old_record_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "job.json"
    write_json_atomic(target, {"executed_units": 1.0})

    def refuse(src: Any, dst: Any) -> None:
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(os, "replace", refuse)
    with pytest.raises(OSError):
        write_json_atomic(target, {"executed_units": 2.0})
    assert read_json(target) == {"executed_units": 1.0}
    assert [p.name for p in tmp_path.iterdir()] == ["job.json"]


def test_publisher_falls_back_to_the_per_attempt_name_on_eio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    canonical = tmp_path / "status" / "job-a.json"
    real_replace = os.replace

    def eio_on_canonical(src: Any, dst: Any) -> None:
        if Path(dst) == canonical:
            raise OSError(errno.EIO, "Input/output error")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", eio_on_canonical)
    record = {"job_id": "job-a", "executed_units": 5.0, "t": 10.0}
    pub = StatusPublisher(
        canonical, attempt="tz/job-a-a1", snapshot=lambda: dict(record), interval_s=60
    )
    pub.start()
    assert pub.publish_now()
    alt = tmp_path / "status" / "job-a--tz_job-a-a1.json"
    assert pub.alt_path == alt == alt_status_path(canonical, "tz/job-a-a1")
    assert pub.using_fallback and read_json(alt)["executed_units"] == 5.0
    assert not canonical.exists()
    # sticky for the attempt, as in Runner: the canonical name is not tried again
    monkeypatch.setattr(os, "replace", real_replace)
    record.update(executed_units=6.0, t=11.0)
    assert pub.publish_now()
    pub.close()
    assert not canonical.exists() and read_json(alt)["executed_units"] == 6.0
    # the reader takes the newest record of either name by its own clock
    canonical.write_text(json.dumps({"job_id": "job-a", "executed_units": 1.0, "t": 5.0}))
    newest = read_status(canonical)
    assert newest is not None and newest["executed_units"] == 6.0


def test_publisher_writes_periodically_and_on_demand(tmp_path: Path) -> None:
    count = {"n": 0}

    def snapshot() -> dict[str, Any]:
        count["n"] += 1
        return {"seq": count["n"], "t": time.time()}

    pub = StatusPublisher(tmp_path / "s.json", attempt=None, snapshot=snapshot, interval_s=0.02)
    pub.start()
    assert wait_for(lambda: pub.writes >= 5), "no periodic heartbeat"
    pub.close()
    slow = StatusPublisher(tmp_path / "t.json", attempt=None, snapshot=snapshot, interval_s=60)
    slow.start()
    before = slow.writes
    assert slow.publish_now()  # waits for a snapshot taken after the request
    assert slow.writes == before + 1
    seq = read_json(tmp_path / "t.json")["seq"]
    assert seq == count["n"]
    slow.close()


def test_phase_changes_are_written_at_once(make_config: Any, make_contract: Any) -> None:
    cfg = make_config(status_interval_s=60.0)  # the heartbeat would not come for a minute
    contract = make_contract(cfg)
    contract.begin()
    assert read_json(cfg.status_file)["phase"] == "loading"
    contract.set_phase("running")
    assert read_json(cfg.status_file)["phase"] == "running"
    contract.chunk_done(4.0, seconds=1.0)
    assert read_json(cfg.status_file)["executed_units"] == 0.0  # progress alone: no forced write
    assert contract.finish_completed(4.0) == 0
    rec = read_json(cfg.status_file)
    assert rec["phase"] == "completed" and rec["executed_units"] == 4.0


def test_heartbeat_refreshes_the_record_during_a_long_chunk(
    make_config: Any, make_contract: Any
) -> None:
    cfg = make_config(status_interval_s=0.02)
    contract = make_contract(cfg)
    contract.begin()
    first = read_json(cfg.status_file)["t"]
    assert wait_for(lambda: read_json(cfg.status_file)["t"] > first)
    contract.finish_checkpointed()


def test_every_record_carries_the_progress_fields(
    make_config: Any, make_contract: Any, state_saver: Any
) -> None:
    cfg = make_config(status_interval_s=0.01, checkpoint_every_s=1e-6, workload_id="cgm-infer")
    contract = make_contract(cfg)
    seen: list[dict[str, Any]] = []

    def do_chunk(start: float, end: float) -> None:
        for _ in range(3):
            seen.append(read_json(cfg.status_file))
            time.sleep(0.01)

    rc = run_chunks(20.0, 4.0, do_chunk, state_saver(contract), contract=contract)
    assert rc == 0
    seen.append(read_json(cfg.status_file))
    for rec in seen:
        missing = RUNNER_KEYS - set(rec)
        assert not missing, missing
        assert isinstance(rec["executed_units"], float)
        assert isinstance(rec["checkpointed_units"], float)
        assert rec["checkpointed_units"] <= rec["executed_units"]
    final = seen[-1]
    assert final["phase"] == "completed"
    assert final["executed_units"] == final["checkpointed_units"] == 20.0
    assert final["unit_definition"] == "batch_item" and final["workload_id"] == "cgm-infer"
    assert final["attempt"] == "tz-job-a-a1" and final["device"] == "cuda"
    assert final["allocated_gpus"]["uuids"] == ["GPU-00000000-fake"]
    assert final["gpu_state"]["throttle"] == ["sw_power_cap"]
    assert final["last_checkpoint"]["units"] == 20.0
    assert final["checkpoint_path"].endswith("ckpt-000000000020")
    assert final["checkpoint_error"] is None
