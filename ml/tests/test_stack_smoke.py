"""Tests for the stack smoke driver (commands, environment, sampling, summary; no GPU)."""

import json
import sys
from pathlib import Path

import pytest

from cgm_ml.stack_smoke import (
    Sampler,
    Step,
    _Stop,
    child_environment,
    gpu_used_mib,
    gpus_used_mib,
    host_used_gib,
    last_speed,
    main,
    plan,
    run_steps,
)


def _args(tmp_path: Path, only: str = "sft,grpo,infer") -> list[str]:
    return [
        "--model", "/m", "--inputs", str(tmp_path / "in"), "--out", str(tmp_path / "out"),
        "--scratch", str(tmp_path / "scratch"), "--only", only,
    ]  # fmt: skip


def _plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[Step]:
    captured: list[list[Step]] = []

    def fake_run(steps: list[Step], out: Path, **_kwargs: object) -> dict[str, object]:
        captured.append(list(steps))
        return {"ok": True, "steps": []}

    monkeypatch.setattr("cgm_ml.stack_smoke.run_steps", fake_run)
    assert main(_args(tmp_path)) == 0
    return captured[0]


def test_plan_runs_the_production_settings_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sft, grpo, infer = _plan(tmp_path, monkeypatch)
    assert [s.name for s in (sft, grpo, infer)] == ["sft", "grpo", "infer"]
    assert sft.argv[1:3] == ["-m", "cgm_ml.train.sft"]
    assert sft.argv[sft.argv.index("--recipe") + 1] == "lora-bf16"
    assert sft.argv[-4:] == [
        "--per_device_train_batch_size", "2", "--gradient_accumulation_steps", "32",
    ]  # fmt: skip
    assert sft.argv[sft.argv.index("--work-units") + 1] == "6"
    assert sft.argv[sft.argv.index("--dataset") + 1] == str(tmp_path / "in" / "sft.jsonl")
    assert "--profile-mode" in sft.argv and "--profile-mode" in grpo.argv
    assert grpo.argv[1:3] == ["-m", "cgm_ml.train.grpo"]
    assert grpo.argv[-4:] == ["--gpus", "1", "--dynamic_sample", "false"]
    assert grpo.env["CGM_FORMAT_ALARM"] == "0"
    assert infer.argv[1:3] == ["-m", "cgm_ml.infer.batch"]
    assert "--profile-mode" not in infer.argv  # checkpointed, so outputs.jsonl is written
    assert infer.argv[infer.argv.index("--work-units") + 1] == "10"
    assert infer.argv[infer.argv.index("--checkpoint-dir") + 1].startswith(
        str(tmp_path / "scratch")
    )
    assert all(s.argv[0] == sys.executable for s in (sft, grpo, infer))


def test_only_and_missing_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = type("A", (), {})()
    args.model, args.inputs, args.out = "/m", tmp_path, tmp_path / "out"
    args.scratch, args.sft_steps, args.grpo_steps, args.infer_items = tmp_path, 1, 1, 1
    args.only = {"infer"}
    assert [s.name for s in plan(args)] == ["infer"]
    monkeypatch.delenv("CGM_MODEL_DIR", raising=False)
    with pytest.raises(SystemExit):
        main(["--inputs", str(tmp_path)])
    with pytest.raises(SystemExit):
        main([*_args(tmp_path, only="sft,dpo")])


def test_child_environment_drops_the_outer_contract() -> None:
    step = Step("grpo", ["x"], {"CGM_FORMAT_ALARM": "0"})
    base = {"CGM_CONTRACT_ARGS": "--job-id outer", "WANDB_MODE": "online", "PATH": "/bin"}
    env = child_environment(base, step)
    assert "CGM_CONTRACT_ARGS" not in env
    assert env["WANDB_MODE"] == "disabled" and env["CGM_FORMAT_ALARM"] == "0"
    assert env["PATH"] == "/bin"


def test_speed_and_host_memory_parsing(tmp_path: Path) -> None:
    log = "{'loss': '0.2', 'train_speed(s/it)': '61.2'}\n{'train_speed(s/it)': '58.75'}\n"
    assert last_speed(log) == 58.75
    assert last_speed("no trainer here") is None
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal: 335544320 kB\nMemFree: 1 kB\nMemAvailable: 230686720 kB\n")
    assert host_used_gib(meminfo) == pytest.approx(100.0)
    assert host_used_gib(tmp_path / "missing") is None


def test_run_steps_records_each_step(tmp_path: Path) -> None:
    readings = iter([1000, 52000, 30000, 12, 7, 9, 3, 3, 3, 3, 3, 3])

    def sampler(timeline: Path) -> Sampler:
        return Sampler(
            gpu=lambda: [next(readings, 0), 5],
            host=lambda: 42.0,
            interval_s=0.01,
            timeline=timeline,
            pod=lambda: 40.5,
        )

    ok = Step("sft", [sys.executable, "-c", "print(\"{'train_speed(s/it)': '1.5'}\")"], {})
    bad = Step("grpo", [sys.executable, "-c", "raise SystemExit(3)"], {})
    summary = run_steps([ok, bad], tmp_path / "out", environ={}, sampler=sampler)
    first, second = summary["steps"]
    assert first["exit"] == 0 and first["s_per_step"] == 1.5
    assert first["gpu_peak_mib"] >= 1000 and first["host_used_peak_gib"] == 42.0
    assert second["exit"] == 3 and second["s_per_step"] is None
    assert summary["ok"] is False
    saved = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert saved == summary
    assert (tmp_path / "out" / "sft.log").read_text().strip() == "{'train_speed(s/it)': '1.5'}"
    rows = (tmp_path / "out" / "sft_memory.csv").read_text().splitlines()
    assert rows and rows[0].split(",")[1:] == ["1000;5", "42.0", "40.5"]


def test_a_stop_skips_the_remaining_steps(tmp_path: Path) -> None:
    stop = _Stop()
    stop.requested = True
    step = Step("sft", [sys.executable, "-c", "pass"], {})
    summary = run_steps([step], tmp_path / "out", environ={}, stop=stop)
    assert summary == {"ok": False, "steps": [{"step": "sft", "skipped": "stopped"}]}


def test_two_gpus_reach_the_grpo_step_and_the_fuller_card_is_sampled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CGM_GPUS", "2")
    _, grpo, _ = _plan(tmp_path, monkeypatch)
    assert grpo.argv[grpo.argv.index("--gpus") + 1] == "2"

    class Done:
        stdout = "31000\n40960\n"

    monkeypatch.setattr("cgm_ml.stack_smoke.subprocess.run", lambda *_a, **_k: Done())
    assert gpu_used_mib() == 40960  # noqa: PLR2004
    assert gpus_used_mib() == [31000, 40960]
    Done.stdout = ""
    assert gpu_used_mib() is None
