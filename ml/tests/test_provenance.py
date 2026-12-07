"""Tests for the provenance record every job writes before it uses the GPU."""

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from cgm_ml.provenance import (
    ALWAYS,
    capture,
    code_state,
    describe_input,
    environment,
    main,
    normalize,
    parameters,
    sha256_file,
)


def _git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.txt").write_text("one\n", encoding="utf-8")
    for argv in (
        ["git", "init", "-q"],
        ["git", "add", "a.txt"],
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "a"],
    ):
        subprocess.run(argv, cwd=repo, check=True)
    return repo


def test_sha256_file_reads_the_whole_file(tmp_path: Path) -> None:
    path = tmp_path / "x.bin"
    data = b"abc" * 1_000_000  # more than one chunk
    path.write_bytes(data)
    assert sha256_file(path) == hashlib.sha256(data).hexdigest()


def test_a_hugging_face_snapshot_is_named_by_its_revision(tmp_path: Path) -> None:
    snapshot = tmp_path / "models--llm-jp--llm-jp-4-vl-9b" / "snapshots" / "c96a6b1"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text('{"model_type": "llmjpvl"}', encoding="utf-8")
    (snapshot / "model-00001.safetensors").write_bytes(b"weights are not read")
    out = describe_input(snapshot)
    assert out["hf_repo"] == "llm-jp/llm-jp-4-vl-9b" and out["hf_revision"] == "c96a6b1"
    assert set(out["sha256"]) == {"config.json"}


def test_a_merged_model_carries_its_merge_record(tmp_path: Path) -> None:
    merged = tmp_path / "merged-300"
    merged.mkdir()
    record = {"adapter": "/x/checkpoint-300", "base": "/x/merged-1358", "weights": 4}
    (merged / "MERGED.json").write_text(json.dumps(record), encoding="utf-8")
    (merged / "adapter_model.safetensors").write_bytes(b"lora")
    out = describe_input(merged)
    assert out["kind"] == "dir" and out["merged"] == record
    assert out["sha256"]["adapter_model.safetensors"] == hashlib.sha256(b"lora").hexdigest()
    assert describe_input(tmp_path / "nowhere") == {
        "path": str(tmp_path / "nowhere"),
        "exists": False,
    }
    rows = tmp_path / "rows.jsonl"
    rows.write_text('{"id": 1}\n', encoding="utf-8")
    assert describe_input(rows)["sha256"] == sha256_file(rows)


def test_environment_fingerprint_is_stable(tmp_path: Path) -> None:
    lock = tmp_path / "lock.txt"
    lock.write_text("torch==2.13.0\n", encoding="utf-8")
    first, second = environment(lock), environment()
    assert first["distributions_sha256"] == second["distributions_sha256"]
    assert first["lock"]["sha256"] == sha256_file(lock)
    assert "pytest" in first["distributions"] and set(first["key_packages"]) >= {"torch", "peft"}


def test_parameters_always_include_the_behaviour_variables() -> None:
    out = parameters(["MODEL", "EXP"], {"MODEL": "/m", "CGM_FORCE_STOP_AT": "300"})
    assert out["MODEL"] == "/m" and out["EXP"] is None and out["CGM_FORCE_STOP_AT"] == "300"
    assert set(ALWAYS) <= set(out)


def test_code_state_sees_a_changed_tracked_file(tmp_path: Path) -> None:
    repo = _git_repo(tmp_path)
    clean = code_state(repo)
    assert clean["dirty"] is False and len(clean["commit"]) == 40
    (repo / "a.txt").write_text("two\n", encoding="utf-8")
    (repo / "untracked.txt").write_text("ignored\n", encoding="utf-8")
    dirty = code_state(repo)
    assert dirty["dirty"] is True and dirty["changed"] == [" M a.txt"]


def test_main_writes_the_record_and_refuses_missing_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _git_repo(tmp_path)
    data = tmp_path / "rows.jsonl"
    data.write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("EXP", "runs/x")
    out = tmp_path / "run" / "provenance.json"
    argv = ["--out", str(out), "--repo", str(repo), "--params", "EXP", "--input", f"data={data}"]
    assert main(argv) == 0
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["parameters"]["EXP"] == "runs/x"
    assert record["inputs"]["data"]["sha256"] == sha256_file(data)
    assert capture(repo=repo, params=["EXP"])["code"]["commit"] == record["code"]["commit"]
    assert main([*argv[:-2], "--input", f"model={tmp_path / 'missing'}"]) == 1


def test_distribution_names_are_compared_as_pep_503_does() -> None:
    assert normalize("ms_swift") == normalize("MS-Swift") == normalize("ms.swift") == "ms-swift"
