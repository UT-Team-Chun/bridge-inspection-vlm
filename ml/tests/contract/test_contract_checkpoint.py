"""The checkpoint commit protocol: manifest, verification, refusal reasons, pruning."""

from __future__ import annotations

import errno
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

from cgm_ml.contract.checkpoint import (
    MANIFEST_NAME,
    CheckpointInfo,
    checkpoint_name,
    commit_checkpoint_dir,
    find_resumable,
    prune_checkpoints,
    read_manifest,
)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def write_ckpt(root: Path, units: float, digest: str = "cfg-1", **kw: Any) -> Path:
    d = root / checkpoint_name(units)
    (d / "sub").mkdir(parents=True)
    (d / "state.json").write_text(json.dumps({"units": units}))
    (d / "sub" / "weights.bin").write_bytes(os.urandom(1000))
    commit_checkpoint_dir(
        d, units=units, attempt="a1", fields={"config_digest": digest, **kw}, now=units
    )
    return d


def flip_a_byte(path: Path) -> None:
    raw = bytearray(path.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    path.write_bytes(bytes(raw))  # same size: only the hash can tell


def test_commit_writes_hashes_and_sizes_of_every_file(tmp_path: Path) -> None:
    d = write_ckpt(tmp_path, 8)
    manifest = read_json(d / MANIFEST_NAME)
    assert manifest["units"] == 8.0 and manifest["executed_units"] == 8.0
    assert manifest["config_digest"] == "cfg-1" and manifest["attempt"] == "a1"
    assert set(manifest["files"]) == {"state.json", "sub/weights.bin"}  # not the manifest
    for rel, meta in manifest["files"].items():
        raw = (d / rel).read_bytes()
        assert meta == {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    assert manifest["bytes"] == sum(m["bytes"] for m in manifest["files"].values())
    assert [p.name for p in d.iterdir() if p.name.startswith(".")] == []  # no temporaries


def test_checkpoint_names_sort_by_units() -> None:
    names = [checkpoint_name(u) for u in (8, 64, 1024, 12.5)]
    assert names[0] == "ckpt-000000000008"
    assert sorted(names[:3]) == names[:3]
    assert checkpoint_name(12.5) == "ckpt-000000000012.500"


def test_resume_takes_the_newest_that_verifies(tmp_path: Path) -> None:
    for units in (4, 8, 12):
        write_ckpt(tmp_path, units)
    scan = find_resumable(tmp_path, config_digest="cfg-1")
    assert scan.chosen is not None and scan.chosen.units == 12.0 and not scan.refused


def test_a_corrupted_newest_checkpoint_falls_back_to_the_older_one(tmp_path: Path) -> None:
    write_ckpt(tmp_path, 4)
    newest = write_ckpt(tmp_path, 8)
    flip_a_byte(newest / "sub" / "weights.bin")
    scan = find_resumable(tmp_path, config_digest="cfg-1")
    assert scan.chosen is not None and scan.chosen.units == 4.0
    assert scan.refusals() == [
        {"path": newest.name, "why": "sha256 does not match manifest: sub/weights.bin"}
    ]
    report = scan.report("strict")
    assert report["restored_step"] == 4.0 and report["path"] == "ckpt-000000000004"


@pytest.mark.parametrize(
    ("damage", "why"),
    [
        (lambda d: (d / "state.json").unlink(), "missing file: state.json"),
        (lambda d: (d / "state.json").write_text("{}"), "size"),
        (lambda d: (d / MANIFEST_NAME).write_text("{not json"), "manifest unreadable"),
    ],
)
def test_refusal_reasons(tmp_path: Path, damage: Any, why: str) -> None:
    d = write_ckpt(tmp_path, 4)
    damage(d)
    scan = find_resumable(tmp_path, config_digest="cfg-1")
    assert scan.chosen is None
    assert len(scan.refused) == 1 and why in scan.refused[0].why


def test_another_configurations_checkpoint_is_refused(tmp_path: Path) -> None:
    write_ckpt(tmp_path, 4)
    write_ckpt(tmp_path, 8, digest="cfg-2")
    scan = find_resumable(tmp_path, config_digest="cfg-1")
    assert scan.chosen is not None and scan.chosen.units == 4.0
    assert scan.refused[0].why == "config_digest cfg-2 != cfg-1"
    assert scan.integrity_refused() == set()  # never offered to pruning


def test_directories_without_a_manifest_are_not_checkpoints(tmp_path: Path) -> None:
    (tmp_path / "checkpoint-30").mkdir()  # a save in progress, or a dead attempt's leftover
    (tmp_path / "checkpoint-30" / "model.bin").write_bytes(b"x")
    scan = find_resumable(tmp_path, config_digest="cfg-1")
    assert scan.chosen is None and scan.refused == [] and scan.ignored == ["checkpoint-30"]
    assert find_resumable(tmp_path / "absent", config_digest="cfg-1").candidates == 0


def test_manifest_falls_back_to_the_per_attempt_name_on_eio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_replace = os.replace

    def eio_on_manifest(src: Any, dst: Any) -> None:
        if Path(dst).name == MANIFEST_NAME:
            raise OSError(errno.EIO, "Input/output error")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", eio_on_manifest)
    d = tmp_path / "ckpt-000000000004"
    d.mkdir()
    (d / "state.json").write_text("{}")
    info = commit_checkpoint_dir(d, units=4, attempt="pod/a1", fields={"config_digest": "c"})
    assert info.manifest_path == d / "cgm_ckpt--pod_a1.json"
    manifest, why = read_manifest(d)
    assert why is None and manifest is not None and manifest["units"] == 4.0
    scan = find_resumable(tmp_path, config_digest="c")
    assert scan.chosen is not None and scan.chosen.units == 4.0


def info_of(d: Path) -> CheckpointInfo:
    manifest, why = read_manifest(d)
    assert manifest is not None, why
    return CheckpointInfo(path=d, units=manifest["units"], t=manifest["t"], manifest=manifest)


def test_pruning_keeps_the_newest_and_never_touches_what_is_not_ours(tmp_path: Path) -> None:
    for units in (4, 8, 12, 16, 24):
        write_ckpt(tmp_path, units)
    other = write_ckpt(tmp_path, 2, digest="cfg-2")  # another configuration, older
    in_progress = tmp_path / "ckpt-000000000020"  # no manifest yet: a save being written
    in_progress.mkdir()
    (in_progress / "part.bin").write_bytes(b"x")
    refused = write_ckpt(tmp_path, 1)  # its manifest became unreadable; refused at resume
    (refused / MANIFEST_NAME).write_text("{not json")
    unknown = write_ckpt(tmp_path, 3)  # unreadable too, but nobody refused it in this run
    (unknown / MANIFEST_NAME).write_text("{not json")
    keep = [info_of(tmp_path / checkpoint_name(12)), info_of(tmp_path / checkpoint_name(16))]
    deleted = prune_checkpoints(tmp_path, keep, config_digest="cfg-1", also_delete=[refused])
    assert sorted(p.name for p in deleted) == [
        checkpoint_name(1),
        checkpoint_name(4),
        checkpoint_name(8),
    ]
    left = sorted(p.name for p in tmp_path.iterdir())
    assert left == sorted(
        [
            other.name,  # another configuration's
            unknown.name,  # unreadable, but not known to be refused
            checkpoint_name(12),
            checkpoint_name(16),
            in_progress.name,  # no manifest: maybe being written
            checkpoint_name(24),  # newer than the newest kept
        ]
    )
