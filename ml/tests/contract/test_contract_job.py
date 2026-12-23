"""The contract end to end through ``run_chunks``: stop, save, exit codes, resume."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import pytest

from cgm_ml.contract.checkpoint import checkpoint_name, find_resumable
from cgm_ml.contract.config import parse_contract_args
from cgm_ml.contract.job_contract import (
    EXIT_CUDA_UNAVAILABLE,
    EXIT_FAILURE,
    EXIT_RESUME_REFUSED,
    ContractExit,
    ResumePoint,
)
from cgm_ml.contract.loop import next_boundary, run_chunks

SRC = Path(__file__).resolve().parents[2] / "src"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


class FakeClock:
    def __init__(self, now: float = 1_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def ckpt_names(root: Path) -> list[str]:
    return sorted(p.name for p in root.iterdir() if p.is_dir())


def test_next_boundary_meets_the_same_boundaries_after_a_resume() -> None:
    assert next_boundary(0, 4, 20) == 4
    assert next_boundary(4, 4, 20) == 8
    assert next_boundary(5, 4, 20) == 8  # a resume between boundaries rejoins the grid
    assert next_boundary(18, 4, 20) == 20


def test_sigterm_mid_chunk_stops_at_the_boundary_with_a_verified_checkpoint(
    make_config: Any, make_contract: Any, state_saver: Any
) -> None:
    cfg = make_config()
    contract = make_contract(cfg)
    chunks: list[tuple[float, float]] = []

    def do_chunk(start: float, end: float) -> None:
        if start == 8:
            os.kill(os.getpid(), signal.SIGTERM)  # arrives in the middle of this chunk
            time.sleep(0.05)
        chunks.append((start, end))  # ...which still runs to its end

    rc = run_chunks(20, 4, do_chunk, state_saver(contract), contract=contract)
    assert rc == 0
    assert chunks == [(0, 4), (4, 8), (8, 12)]
    rec = read_json(cfg.status_file)
    assert rec["phase"] == "checkpointed"
    assert rec["executed_units"] == rec["checkpointed_units"] == 12.0
    assert rec["stop_reason"] == "signal:SIGTERM"
    scan = find_resumable(cfg.checkpoint_dir, config_digest="cfg-1")
    assert scan.chosen is not None and scan.chosen.units == 12.0 and not scan.refused
    assert ckpt_names(cfg.checkpoint_dir) == [checkpoint_name(12)]


def test_resume_continues_from_the_checkpointed_unit(
    make_config: Any, make_contract: Any, state_saver: Any
) -> None:
    first = make_contract(make_config(force_stop_at=12.0))
    assert run_chunks(20, 4, lambda s, e: None, state_saver(first), contract=first) == 0
    cfg = make_config(resume_from=make_config().checkpoint_dir, attempt="tz-job-a-a2")
    contract = make_contract(cfg)
    chunks: list[tuple[float, float]] = []
    starts: list[ResumePoint] = []

    def on_start(point: ResumePoint) -> None:
        starts.append(point)
        assert point.path is not None
        assert read_json(point.path / "state.json")["units"] == point.units

    rc = run_chunks(
        20,
        4,
        lambda s, e: chunks.append((s, e)),
        state_saver(contract),
        contract=contract,
        on_start=on_start,
    )
    assert rc == 0
    assert starts[0].units == 12.0 and starts[0].resumed
    assert chunks == [(12, 16), (16, 20)]  # nothing redone, nothing skipped
    rec = read_json(cfg.status_file)
    assert rec["phase"] == "completed" and rec["executed_units"] == 20.0
    assert rec["attempt"] == "tz-job-a-a2"
    assert rec["resume"]["restored_step"] == 12.0 and rec["resume"]["refused"] == []


def test_a_corrupted_newest_checkpoint_resumes_from_the_older_one(
    make_config: Any, make_contract: Any, state_saver: Any
) -> None:
    root = make_config().checkpoint_dir
    first = make_contract(make_config(force_stop_at=12.0, checkpoint_every_s=1e-9))
    assert run_chunks(20, 4, lambda s, e: None, state_saver(first), contract=first) == 0
    assert ckpt_names(root) == [checkpoint_name(8), checkpoint_name(12)]  # keep=2 pruned 4
    weights = root / checkpoint_name(12) / "weights.bin"
    raw = bytearray(weights.read_bytes())
    raw[0] ^= 0xFF
    weights.write_bytes(bytes(raw))

    cfg = make_config(resume_from=root, checkpoint_every_s=1e-9, attempt="tz-job-a-a2")
    contract = make_contract(cfg)
    chunks: list[tuple[float, float]] = []
    rc = run_chunks(
        20, 4, lambda s, e: chunks.append((s, e)), state_saver(contract), contract=contract
    )
    assert rc == 0
    assert chunks == [(8, 12), (12, 16), (16, 20)]
    rec = read_json(cfg.status_file)
    assert rec["resume"]["restored_step"] == 8.0
    assert rec["resume"]["refused"] == [
        {"path": checkpoint_name(12), "why": "sha256 does not match manifest: weights.bin"}
    ]
    assert rec["phase"] == "completed" and rec["checkpointed_units"] == 20.0
    # the corrupt save was replaced by a good one at 12, then pruned with the rest
    assert ckpt_names(root) == [checkpoint_name(16), checkpoint_name(20)]


def assert_failed_without_progress(rec: dict[str, Any]) -> None:
    """Runner's rule: a refused start must not publish progress the scheduler would adopt."""
    assert rec["phase"] == "failed"
    assert "executed_units" not in rec
    assert "checkpointed_units" not in rec


def test_resume_requested_with_nothing_there_exits_4(
    make_config: Any, make_contract: Any, state_saver: Any, tmp_path: Path
) -> None:
    empty = tmp_path / "nothing-here"
    cfg = make_config(resume_from=empty)
    contract = make_contract(cfg)
    ran: list[Any] = []
    rc = run_chunks(20, 4, ran.append, state_saver(contract), contract=contract)
    assert rc == EXIT_RESUME_REFUSED == 4
    assert ran == []
    rec = read_json(cfg.status_file)
    assert_failed_without_progress(rec)
    assert rec["failure"] == {"resume_refused": [{"why": f"no checkpoint under {empty}"}]}
    assert rec["resume"]["restored_step"] is None


def test_resume_with_only_a_corrupt_checkpoint_exits_4_and_keeps_the_sites_progress(
    make_config: Any, make_contract: Any, state_saver: Any
) -> None:
    first = make_contract(make_config(force_stop_at=8.0))
    assert run_chunks(20, 4, lambda s, e: None, state_saver(first), contract=first) == 0
    root = make_config().checkpoint_dir
    (root / checkpoint_name(8) / "state.json").write_text('{"units": 0, "x": 1}')  # new size
    cfg = make_config(resume_from=root, attempt="tz-job-a-a2")
    contract = make_contract(cfg)
    rc = run_chunks(20, 4, lambda s, e: None, state_saver(contract), contract=contract)
    assert rc == 4
    rec = read_json(cfg.status_file)
    assert_failed_without_progress(rec)
    refused = rec["failure"]["resume_refused"]
    assert refused[0]["path"] == checkpoint_name(8) and "size" in refused[0]["why"]
    assert rec["recorded_checkpointed_units"] == 8.0  # carried forward, under a key no one adopts
    assert rec["attempt"] == "tz-job-a-a2"


def test_if_present_policy_starts_fresh_on_an_empty_root(
    make_config: Any, make_contract: Any, state_saver: Any
) -> None:
    cfg = make_config(resume_from=make_config().checkpoint_dir, resume_policy="if-present")
    contract = make_contract(cfg)
    chunks: list[tuple[float, float]] = []
    rc = run_chunks(
        8, 4, lambda s, e: chunks.append((s, e)), state_saver(contract), contract=contract
    )
    assert rc == 0 and chunks == [(0, 4), (4, 8)]
    rec = read_json(cfg.status_file)
    assert rec["resume"]["fresh_start"] is True and rec["phase"] == "completed"


def test_if_present_policy_refuses_when_recorded_progress_has_vanished(
    make_config: Any, make_contract: Any, state_saver: Any
) -> None:
    cfg = make_config(resume_from=make_config().checkpoint_dir, resume_policy="if-present")
    cfg.status_file.parent.mkdir(parents=True)
    cfg.status_file.write_text(
        json.dumps({"job_id": "job-a", "checkpointed_units": 8.0, "executed_units": 9.0, "t": 1})
    )
    for attempt in ("tz-job-a-a2", "tz-job-a-a3"):  # the refusal survives its own record
        contract = make_contract(cfg.replace(attempt=attempt))
        rc = run_chunks(20, 4, lambda s, e: None, state_saver(contract), contract=contract)
        assert rc == 4
        rec = read_json(cfg.status_file)
        assert_failed_without_progress(rec)
        assert "records 8 checkpointed units" in rec["failure"]["resume_refused"][0]["why"]
        assert rec["recorded_checkpointed_units"] == 8.0


def test_require_cuda_without_a_device_exits_3(
    make_config: Any, make_contract: Any, state_saver: Any
) -> None:
    cfg = make_config(require_cuda=True)
    contract = make_contract(cfg, cuda_probe=lambda: False)
    ran: list[Any] = []
    rc = run_chunks(20, 4, ran.append, state_saver(contract), contract=contract)
    assert rc == EXIT_CUDA_UNAVAILABLE == 3 and ran == []
    rec = read_json(cfg.status_file)
    assert_failed_without_progress(rec)
    assert "cuda_unavailable" in rec["failure"] and rec["device"] == "cpu"


def test_begin_raises_contract_exit(make_config: Any, make_contract: Any) -> None:
    contract = make_contract(make_config(require_cuda=True), cuda_probe=lambda: False)
    with pytest.raises(ContractExit) as info:
        contract.begin()
    assert info.value.code == 3 and contract.exit_code == 3


def test_the_deadline_stops_at_a_boundary_before_it(
    make_config: Any, make_contract: Any, state_saver: Any
) -> None:
    clock = FakeClock(1_000.0)
    cfg = make_config(work_units=40.0, deadline_epoch=1_045.0, est_save_s=5.0)
    contract = make_contract(cfg, clock=clock)
    chunks: list[tuple[float, float]] = []

    def do_chunk(start: float, end: float) -> None:
        clock.now += 10.0  # every chunk takes 10 s
        chunks.append((start, end))

    rc = run_chunks(40, 4, do_chunk, state_saver(contract), contract=contract)
    assert rc == 0
    # at t=1030 another chunk (1.5 x 10 s) and the save (5 s) would end at 1050 >= 1045
    assert chunks == [(0, 4), (4, 8), (8, 12)]
    rec = read_json(cfg.status_file)
    assert rec["stop_reason"] == "deadline" and rec["phase"] == "checkpointed"
    assert rec["checkpointed_units"] == 12.0 and rec["deadline_epoch"] == 1_045.0


def test_the_force_stop_hook_comes_from_the_environment(
    make_config: Any, make_contract: Any, state_saver: Any
) -> None:
    base = make_config()
    cfg = parse_contract_args(
        [
            "--job-id=job-a",
            "--work-units=20",
            "--chunk-units=4",
            f"--status-file={base.status_file}",
            f"--checkpoint-dir={base.checkpoint_dir}",
            "--checkpoint-every-s=0",
        ],
        env={"CGM_FORCE_STOP_AT": "6"},
    )
    assert cfg.force_stop_at == 6.0
    contract = make_contract(cfg)
    chunks: list[tuple[float, float]] = []
    rc = run_chunks(
        20, 4, lambda s, e: chunks.append((s, e)), state_saver(contract), contract=contract
    )
    assert rc == 0 and chunks == [(0, 4), (4, 8)]  # the first boundary at or past 6
    rec = read_json(cfg.status_file)
    assert rec["stop_reason"] == "force_stop_at" and rec["checkpointed_units"] == 8.0


def test_a_failing_chunk_exits_1_and_keeps_the_progress_fields(
    make_config: Any, make_contract: Any, state_saver: Any
) -> None:
    cfg = make_config()
    contract = make_contract(cfg)

    def do_chunk(start: float, end: float) -> None:
        if start == 8:
            raise RuntimeError("boom")

    rc = run_chunks(20, 4, do_chunk, state_saver(contract), contract=contract)
    assert rc == EXIT_FAILURE == 1
    rec = read_json(cfg.status_file)
    assert rec["phase"] == "failed" and rec["failure"] == {"error": "RuntimeError: boom"}
    assert rec["executed_units"] == 8.0 and rec["checkpointed_units"] == 0.0  # known: published


def test_profile_mode_never_saves(make_config: Any, make_contract: Any, state_saver: Any) -> None:
    timed = make_contract(make_config(checkpoint_every_s=1e-9))
    assert run_chunks(20, 4, lambda s, e: None, state_saver(timed), contract=timed) == 0
    assert ckpt_names(timed.config.checkpoint_dir) == [checkpoint_name(16), checkpoint_name(20)]
    assert len(timed.lineage) == 2
    cfg = make_config(
        checkpoint_every_s=1e-9,
        profile_mode=True,
        checkpoint_dir=make_config().checkpoint_dir / "p",
    )
    profiled = make_contract(cfg)
    saves: list[float] = []
    save = state_saver(profiled)

    def counting_save(units: float) -> list[Path]:
        saves.append(units)
        return save(units)

    assert run_chunks(20, 4, lambda s, e: None, counting_save, contract=profiled) == 0
    assert saves == []  # not even the final one: a sweep point only measures the rate
    rec = read_json(cfg.status_file)
    assert rec["phase"] == "completed" and rec["executed_units"] == 20.0
    assert rec["checkpointed_units"] == 0.0
    stopped_cfg = cfg.replace(force_stop_at=12.0, status_file=cfg.status_file.with_name("b.json"))
    stopped = make_contract(stopped_cfg)
    assert run_chunks(20, 4, lambda s, e: None, counting_save, contract=stopped) == 0
    assert saves == []
    rec = read_json(stopped_cfg.status_file)
    assert rec["phase"] == "checkpointed" and rec["stop_reason"]
    assert rec["executed_units"] == 12.0 and rec["checkpointed_units"] == 0.0


def test_profile_mode_starts_fresh_whatever_the_root_holds(
    make_config: Any, make_contract: Any, state_saver: Any, tmp_path: Path
) -> None:
    first = make_contract(make_config(force_stop_at=12.0))
    assert run_chunks(20, 4, lambda s, e: None, state_saver(first), contract=first) == 0
    root = make_config().checkpoint_dir
    for resume_from in (root, tmp_path / "empty"):  # strict policy: no exit 4 either way
        cfg = make_config(
            resume_from=resume_from,
            profile_mode=True,
            status_file=tmp_path / "status" / f"{resume_from.name}.json",
        )
        contract = make_contract(cfg)
        chunks: list[tuple[float, float]] = []
        starts: list[ResumePoint] = []
        rc = run_chunks(
            20,
            4,
            lambda s, e: chunks.append((s, e)),
            state_saver(contract),
            contract=contract,
            on_start=starts.append,
        )
        assert rc == 0
        assert starts[0].units == 0.0 and not starts[0].resumed
        assert chunks == [(0, 4), (4, 8), (8, 12), (12, 16), (16, 20)]
        resume = read_json(cfg.status_file)["resume"]
        assert resume["skipped"] == "profile_mode" and resume["restored_step"] is None
    assert ckpt_names(root) == [checkpoint_name(12)]  # the sweep points left the root alone


def test_new_checkpoint_dir_never_overwrites_another_configuration(
    make_config: Any, make_contract: Any, state_saver: Any
) -> None:
    other = make_contract(make_config(config_digest="cfg-other", force_stop_at=4.0))
    assert run_chunks(20, 4, lambda s, e: None, state_saver(other), contract=other) == 0
    contract = make_contract(make_config())
    rc = run_chunks(20, 4, lambda s, e: None, state_saver(contract), contract=contract)
    assert rc == 0  # nothing collides yet: no periodic saves, the final save is at 20
    clash = make_contract(make_config(force_stop_at=4.0, attempt="tz-job-a-a9"))
    assert run_chunks(20, 4, lambda s, e: None, state_saver(clash), contract=clash) == 1
    assert (
        "two configurations share one checkpoint root"
        in read_json(clash.config.status_file)["failure"]["error"]
    )


SCRIPT = textwrap.dedent(
    """
    import json, sys, time
    from pathlib import Path
    from cgm_ml.contract.config import parse_contract_args
    from cgm_ml.contract.job_contract import JobContract
    from cgm_ml.contract.loop import run_chunks

    cfg = parse_contract_args(sys.argv[1:])
    out = cfg.checkpoint_dir.parent / "out"
    out.mkdir(parents=True, exist_ok=True)
    contract = JobContract(cfg, cuda_probe=lambda: False)

    def do_chunk(start, end):
        (out / f"started-{start:g}").touch()
        time.sleep(0.3)
        with open(out / "log.txt", "a") as fh:
            fh.write(f"{start:g}-{end:g}\\n")

    def save(units):
        d = contract.new_checkpoint_dir(units)
        (d / "state.json").write_text(json.dumps({"units": units}))
        return [d / "state.json"]

    def on_start(point):
        if point.path is not None:
            assert json.loads((point.path / "state.json").read_text())["units"] == point.units

    raise SystemExit(run_chunks(cfg.work_units, cfg.chunk_units, do_chunk, save,
                                contract=contract, on_start=on_start))
    """
)


def test_a_real_process_stops_on_sigterm_and_a_second_attempt_finishes(tmp_path: Path) -> None:
    script = tmp_path / "job.py"
    script.write_text(SCRIPT)
    status = tmp_path / "status" / "job-b.json"
    ckpt = tmp_path / "ckpt" / "job-b"
    out = tmp_path / "ckpt" / "out"
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    env.pop("CGM_DEADLINE_EPOCH", None)
    env.pop("CGM_FORCE_STOP_AT", None)

    def argv(attempt: str) -> list[str]:
        return [
            sys.executable,
            str(script),
            "--job-id=job-b",
            "--kind=batch_item",
            "--work-units=20",
            "--chunk-units=4",
            f"--status-file={status}",
            f"--checkpoint-dir={ckpt}",
            f"--resume-from={ckpt}",
            "--resume-policy=if-present",
            "--status-interval-s=0.1",
            "--checkpoint-every-s=0",
            f"--attempt={attempt}",
        ]

    proc = subprocess.Popen(argv("tz-job-b-a1"), env=env)
    try:
        end = time.monotonic() + 30
        while not (out / "started-8").exists():
            assert proc.poll() is None, "the job ended before its third chunk"
            assert time.monotonic() < end, "the job never reached its third chunk"
            time.sleep(0.01)
        proc.send_signal(signal.SIGTERM)  # mid-chunk: [8, 12) is sleeping
        assert proc.wait(timeout=30) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
    rec = read_json(status)
    assert rec["phase"] == "checkpointed" and rec["stop_reason"] == "signal:SIGTERM"
    assert rec["executed_units"] == rec["checkpointed_units"] == 12.0
    assert (out / "log.txt").read_text().split() == ["0-4", "4-8", "8-12"]

    second = subprocess.run(argv("tz-job-b-a2"), env=env, timeout=60, check=False)
    assert second.returncode == 0
    rec = read_json(status)
    assert rec["phase"] == "completed" and rec["executed_units"] == 20.0
    assert rec["attempt"] == "tz-job-b-a2" and rec["resume"]["restored_step"] == 12.0
    assert (out / "log.txt").read_text().split() == ["0-4", "4-8", "8-12", "12-16", "16-20"]
