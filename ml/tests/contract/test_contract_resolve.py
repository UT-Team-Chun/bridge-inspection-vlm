"""``python -m cgm_ml.contract.resolve``: the launcher's resume decision for ms-swift runs."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any

import pytest

from cgm_ml.contract.checkpoint import commit_checkpoint_dir
from cgm_ml.contract.resolve import main


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def flags(tmp_path: Path, policy: str) -> list[str]:
    out = tmp_path / "out"
    return [
        "--job-id=ft-1",
        "--work-units=6",
        f"--status-file={tmp_path / 'status.json'}",
        f"--checkpoint-dir={out}",
        f"--resume-from={out}",
        f"--resume-policy={policy}",
        "--require-cuda",  # left to the trainer: resolving needs no GPU
    ]


def test_prints_nothing_for_a_fresh_start(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(flags(tmp_path, "if-present")) == 0
    assert capsys.readouterr().out == "\n"
    rec = read_json(tmp_path / "status.json")
    assert rec["phase"] == "loading" and rec["checkpointed_units"] == 0.0


def test_prints_the_verified_checkpoint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = tmp_path / "out" / "checkpoint-4"
    ckpt.mkdir(parents=True)
    (ckpt / "trainer_state.json").write_text('{"global_step": 4}')
    commit_checkpoint_dir(ckpt, units=4, attempt="a1")
    monkeypatch.setenv("CGM_CONTRACT_ARGS", shlex.join(flags(tmp_path, "strict")))
    assert main([]) == 0  # flags from the environment
    assert capsys.readouterr().out.strip() == str(ckpt)
    assert read_json(tmp_path / "status.json")["checkpointed_units"] == 4.0


def test_exits_4_and_publishes_the_refusal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(flags(tmp_path, "strict")) == 4
    assert capsys.readouterr().out == ""
    rec = read_json(tmp_path / "status.json")
    assert rec["phase"] == "failed" and "resume_refused" in rec["failure"]
    assert "checkpointed_units" not in rec
