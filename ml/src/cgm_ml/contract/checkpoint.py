"""Checkpoint commit protocol: files first, then the manifest; the manifest is the commit.

A checkpoint is a directory directly under the checkpoint root. Whoever saves (our chunk loop, the
HF Trainer, a supervised child process) writes its files there; ``commit_checkpoint_dir`` then
fsyncs every file, hashes it (SHA-256), and writes ``cgm_ckpt.json`` atomically:

    {"format": 1, "units": 512.0, "files": {"<relpath>": {"sha256": ..., "bytes": ...}},
     "config_digest": ..., "attempt": ..., "t": ..., ...}

Only after that does the job's ``checkpointed_units`` advance. A directory without a readable
manifest is not a checkpoint (it may be a save in progress); one whose files no longer match their
hashes, or whose ``config_digest`` is another configuration's, is refused at resume and the next
older one is tried -- never trained over silently (Runner ``train.load_checkpoint``).

If the canonical manifest name refuses a replace, the manifest goes to ``cgm_ckpt--<attempt>.json``
in the same directory (Runner ``write_checkpoint_manifest``); readers take the newest by ``t``.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from cgm_ml.contract.fsio import fsync_dir, hash_file, write_json_atomic

MANIFEST_STEM = "cgm_ckpt"
MANIFEST_NAME = f"{MANIFEST_STEM}.json"
MANIFEST_FORMAT = 1
CHECKPOINT_PREFIX = "ckpt-"
REFUSED_INTEGRITY = "integrity"  # unreadable manifest, missing/short/changed file
REFUSED_CONFIG = "config"  # another configuration's checkpoint: never deleted by pruning


def checkpoint_name(units: float) -> str:
    """Directory name for a save at ``units``; zero-padded so names sort by units."""
    units = float(units)
    if units < 0:
        raise ValueError(f"units must be >= 0, got {units}")
    if units.is_integer():
        return f"{CHECKPOINT_PREFIX}{int(units):012d}"
    return f"{CHECKPOINT_PREFIX}{units:016.3f}"


def is_contract_file(name: str) -> bool:
    """The manifest, its per-attempt fallbacks and their temporary files."""
    if name == MANIFEST_NAME:
        return True
    if name.startswith(f"{MANIFEST_STEM}--") and name.endswith(".json"):
        return True
    return name.startswith(f".{MANIFEST_STEM}") and name.endswith(".tmp")


def manifest_files(ckpt_dir: Path) -> list[Path]:
    """The canonical manifest and any per-attempt fallbacks present in ``ckpt_dir``."""
    out: list[Path] = []
    canonical = ckpt_dir / MANIFEST_NAME
    if canonical.is_file():
        out.append(canonical)
    with contextlib.suppress(OSError):
        out += sorted(p for p in ckpt_dir.glob(f"{MANIFEST_STEM}--*.json") if p.is_file())
    return out


def _safe_relpath(rel: str) -> bool:
    p = PurePosixPath(rel)
    return bool(rel) and not p.is_absolute() and ".." not in p.parts


def read_manifest(ckpt_dir: Path) -> tuple[dict[str, Any] | None, str | None]:
    """``(manifest, None)`` for the newest parseable manifest by its own clock, or
    ``(None, why)``."""
    files = manifest_files(ckpt_dir)
    if not files:
        return None, "no manifest"
    best: dict[str, Any] | None = None
    errors: list[str] = []
    for path in files:
        try:
            m = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            errors.append(f"{path.name}: {type(exc).__name__}")
            continue
        try:
            if not isinstance(m, dict) or not isinstance(m.get("files"), dict):
                raise TypeError("not a manifest")
            float(m["units"])
            float(m.get("t", 0.0))
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"{path.name}: {exc}")
            continue
        if best is None or float(m.get("t", 0.0)) > float(best.get("t", 0.0)):
            best = m
    if best is None:
        return None, "manifest unreadable (" + "; ".join(errors) + ")"
    return best, None


def list_checkpoint_files(ckpt_dir: Path) -> list[str]:
    """Every regular file under ``ckpt_dir`` as a relative POSIX path, the contract's own files
    excluded."""
    out: list[str] = []
    for dirpath, dirnames, filenames in os.walk(ckpt_dir):
        dirnames.sort()
        here = Path(dirpath)
        for name in sorted(filenames):
            if here == ckpt_dir and is_contract_file(name):
                continue
            path = here / name
            if path.is_file():
                out.append(path.relative_to(ckpt_dir).as_posix())
    return out


@dataclass(frozen=True)
class CheckpointInfo:
    """A committed checkpoint (by this process) or a verified one (at resume)."""

    path: Path
    units: float
    t: float
    manifest: dict[str, Any] = field(repr=False)
    manifest_path: Path | None = None

    @property
    def bytes(self) -> int:
        return int(self.manifest.get("bytes") or 0)

    def summary(self) -> dict[str, Any]:
        """What the status record's ``last_checkpoint`` carries (no per-file hashes)."""
        return {
            "path": str(self.path),
            "name": self.path.name,
            "units": self.units,
            "files": len(self.manifest.get("files") or {}),
            "bytes": self.bytes,
            "t": self.t,
            "save_s": self.manifest.get("save_s"),
            "hash_s": self.manifest.get("hash_s"),
            "manifest": self.manifest_path.name if self.manifest_path else None,
        }


def write_manifest(ckpt_dir: Path, manifest: Mapping[str, Any], attempt: str | None) -> Path:
    """Write the manifest durably; fall back to the per-attempt name if the canonical one
    refuses. Raises ``OSError`` when both fail."""
    canonical = ckpt_dir / MANIFEST_NAME
    try:
        write_json_atomic(canonical, manifest, strict_dir_sync=True)
        return canonical
    except OSError as first:
        alt = ckpt_dir / f"{MANIFEST_STEM}--{(attempt or 'attempt').replace('/', '_')}.json"
        try:
            write_json_atomic(alt, manifest, strict_dir_sync=True)
        except OSError:
            raise first from None
        return alt


def commit_checkpoint_dir(
    ckpt_dir: Path,
    *,
    units: float,
    files: Sequence[str] | None = None,
    attempt: str | None = None,
    fields: Mapping[str, Any] | None = None,
    now: float | None = None,
) -> CheckpointInfo:
    """fsync and hash the checkpoint's files, then write its manifest. Raises ``OSError``.

    ``files``: relative paths to cover; ``None`` covers every file in the directory.
    """
    t0 = time.perf_counter()
    rels = sorted(set(files)) if files is not None else list_checkpoint_files(ckpt_dir)
    for rel in rels:
        if not _safe_relpath(rel):
            raise ValueError(f"checkpoint file outside {ckpt_dir}: {rel!r}")
    entries: dict[str, dict[str, Any]] = {}
    for rel in rels:
        digest, size = hash_file(ckpt_dir / rel, fsync=True)
        entries[rel] = {"sha256": digest, "bytes": size}
    # the files' directory entries (deepest first), then the checkpoint's own entry in the root
    for d in sorted({(ckpt_dir / rel).parent for rel in rels} | {ckpt_dir}, reverse=True):
        fsync_dir(d, strict=True)
    fsync_dir(ckpt_dir.parent, strict=True)
    manifest: dict[str, Any] = {
        **dict(fields or {}),
        "format": MANIFEST_FORMAT,
        "units": float(units),
        "executed_units": float(units),  # the key Runner's checkpoint manifest uses
        "attempt": attempt,
        "files": entries,
        "bytes": sum(e["bytes"] for e in entries.values()),
        "hash_s": round(time.perf_counter() - t0, 4),
        "t": time.time() if now is None else now,
    }
    path = write_manifest(ckpt_dir, manifest, attempt)
    return CheckpointInfo(
        path=ckpt_dir,
        units=float(units),
        t=float(manifest["t"]),
        manifest=manifest,
        manifest_path=path,
    )


def verify_files(ckpt_dir: Path, files: Mapping[str, Any]) -> str | None:
    """Why the files do not match the manifest, or ``None``. Sizes first (cheap), then hashes."""
    for rel, meta in sorted(files.items()):
        if not _safe_relpath(rel) or not isinstance(meta, Mapping):
            return f"bad manifest entry: {rel!r}"
        try:
            size = (ckpt_dir / rel).stat().st_size
        except FileNotFoundError:
            return f"missing file: {rel}"
        except OSError as exc:
            return f"unreadable: {rel}: {exc}"
        if size != meta.get("bytes"):
            return f"size {size} != manifest {meta.get('bytes')}: {rel}"
    for rel, meta in sorted(files.items()):
        try:
            digest, _ = hash_file(ckpt_dir / rel)
        except OSError as exc:
            return f"unreadable: {rel}: {exc}"
        if digest != meta.get("sha256"):
            return f"sha256 does not match manifest: {rel}"
    return None


@dataclass(frozen=True)
class Refusal:
    path: Path
    why: str
    kind: str  # REFUSED_INTEGRITY | REFUSED_CONFIG

    def as_dict(self) -> dict[str, str]:
        return {"path": self.path.name, "why": self.why}


@dataclass
class ResumeScan:
    """What a resume found under a checkpoint root."""

    root: Path
    chosen: CheckpointInfo | None
    refused: list[Refusal]
    ignored: list[str]  # directories without a manifest: not checkpoints
    candidates: int
    verify_s: float

    def refusals(self) -> list[dict[str, str]]:
        return [r.as_dict() for r in self.refused]

    def integrity_refused(self) -> set[Path]:
        return {r.path.resolve() for r in self.refused if r.kind == REFUSED_INTEGRITY}

    def report(self, policy: str | None = None) -> dict[str, Any]:
        """The status record's ``resume`` value. ``restored_step`` and ``refused`` are the keys
        Runner's tools read (``h2b_check.py``); ``restored_step`` holds units of any kind."""
        chosen = self.chosen
        return {
            "root": str(self.root),
            "policy": policy,
            "restored_step": chosen.units if chosen else None,
            "path": chosen.path.name if chosen else None,
            "bytes": chosen.bytes if chosen else None,
            "load_s": round(self.verify_s, 4),
            "refused": self.refusals(),
            "ignored": self.ignored[:20],
            "candidates": self.candidates,
        }


def find_resumable(root: Path, *, config_digest: str | None) -> ResumeScan:
    """The newest checkpoint under ``root`` whose manifest reads, whose ``config_digest`` matches
    and whose files verify; every newer candidate refused says why.

    Candidates are ordered by the manifest's ``units`` then ``t``, newest first, and only the
    first that passes is hashed in full. With ``config_digest=None`` the digest is not checked.
    """
    t0 = time.perf_counter()
    refused: list[Refusal] = []
    ignored: list[str] = []
    candidates: list[tuple[float, float, Path, dict[str, Any]]] = []
    try:
        entries = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    except FileNotFoundError:
        entries = []
    except OSError as exc:  # an unreadable root is not an empty one
        entries = []
        refused.append(Refusal(root, f"unreadable checkpoint root: {exc}", REFUSED_INTEGRITY))
    for d in entries:
        if not manifest_files(d):
            ignored.append(d.name)
            continue
        manifest, why = read_manifest(d)
        if manifest is None:
            refused.append(Refusal(d, why or "manifest unreadable", REFUSED_INTEGRITY))
            continue
        candidates.append((float(manifest["units"]), float(manifest.get("t", 0.0)), d, manifest))
    candidates.sort(key=lambda c: (c[0], c[1]), reverse=True)
    chosen: CheckpointInfo | None = None
    for units, t, d, manifest in candidates:
        theirs = manifest.get("config_digest")
        if config_digest is not None and theirs != config_digest:
            refused.append(
                Refusal(d, f"config_digest {theirs} != {config_digest}", REFUSED_CONFIG)
            )
            continue
        why = verify_files(d, manifest["files"])
        if why is not None:
            refused.append(Refusal(d, why, REFUSED_INTEGRITY))
            continue
        chosen = CheckpointInfo(path=d, units=units, t=t, manifest=manifest)
        break
    return ResumeScan(
        root=root,
        chosen=chosen,
        refused=refused,
        ignored=ignored,
        candidates=len(candidates),
        verify_s=time.perf_counter() - t0,
    )


def delete_checkpoint(ckpt_dir: Path) -> bool:
    """Remove a checkpoint so that no reader ever takes a half-deleted one for valid: the manifest
    goes first (made durable), then the files. False if the manifest could not be removed."""
    for manifest in manifest_files(ckpt_dir):
        try:
            manifest.unlink()
        except FileNotFoundError:
            continue
        except OSError:
            return False
    fsync_dir(ckpt_dir)
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    fsync_dir(ckpt_dir.parent)
    return True


def prune_checkpoints(
    root: Path,
    keep: Sequence[CheckpointInfo],
    *,
    config_digest: str | None,
    also_delete: Iterable[Path] = (),
) -> list[Path]:
    """Delete the checkpoints under ``root`` that are older than the newest kept one.

    Deleted: directories directly under ``root`` that carry a manifest, are not in ``keep``, have
    ``units`` at or below the newest kept, and are this configuration's (same ``config_digest``)
    or were refused for integrity at resume (``also_delete``). Never deleted: directories without
    a manifest (a save may be in progress), another configuration's checkpoints, anything newer
    than the newest kept, anything outside ``root``.
    """
    if not keep:
        return []
    keep_paths = {k.path.resolve() for k in keep}
    newest = max(k.units for k in keep)
    refused = {Path(p).resolve() for p in also_delete}
    try:
        entries = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    except OSError:
        return []
    deleted: list[Path] = []
    for d in entries:
        resolved = d.resolve()
        if resolved in keep_paths or not manifest_files(d):
            continue
        manifest, _ = read_manifest(d)
        if manifest is None:
            if resolved not in refused:
                continue
        else:
            if float(manifest["units"]) > newest:
                continue
            if manifest.get("config_digest") != config_digest and resolved not in refused:
                continue
        if delete_checkpoint(d):
            deleted.append(d)
    return deleted
