"""Durable file primitives shared by the status file and the checkpoint manifest.

Every JSON publication is written to a temporary name in the same directory, fsynced, and renamed
over the target (``os.replace``), so a reader -- the Runner Site polling a progress file, a resume
scanning checkpoints -- sees the old record or the new one, never half of one.

The temporary file is created with the process umask, not ``mkstemp``'s 0600: the Site's
coordinator reads the progress file through a read-only mount, as another user.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import secrets
from pathlib import Path
from typing import Any

HASH_BLOCK_BYTES = 4 * 1024 * 1024
# What fsync answers when there is nothing it can flush (a directory on some network filesystems,
# a special file). These are not write errors; EIO and friends are.
_NOTHING_TO_SYNC = frozenset({errno.EINVAL, errno.ENOTSUP, errno.EBADF})


def fsync_fd(fd: int) -> None:
    try:
        os.fsync(fd)
    except OSError as exc:
        if exc.errno not in _NOTHING_TO_SYNC:
            raise


def fsync_dir(path: Path, *, strict: bool = False) -> None:
    """Make the entries of ``path`` (a create, a rename, an unlink) durable.

    ``strict`` raises real I/O errors -- the checkpoint manifest is a commit and must not be
    reported durable when it is not. Otherwise best effort (the status file is rewritten every
    few seconds anyway).
    """
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        if strict:
            raise
        return
    try:
        fsync_fd(fd)
    except OSError:
        if strict:
            raise
    finally:
        os.close(fd)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, os.PathLike):
        return os.fspath(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(obj, key=str)
    item = getattr(obj, "item", None)  # numpy / torch scalars in a caller's extra fields
    if callable(item):
        with contextlib.suppress(Exception):
            return item()
    return str(obj)


def dumps(data: Any) -> str:
    return json.dumps(data, sort_keys=True, default=_json_default)


def temp_path_for(path: Path) -> Path:
    """A unique hidden sibling: never matches a reader's ``*.json`` or ``<stem>--*.json`` glob."""
    return path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")


def write_json_atomic(path: Path, data: Any, *, strict_dir_sync: bool = False) -> None:
    """Write ``data`` as JSON to ``path``: temporary sibling, fsync, ``os.replace``, fsync dir.

    Raises ``OSError`` if any step up to the replace fails; the temporary file is removed and the
    previous content of ``path`` is untouched.
    """
    payload = dumps(data).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = temp_path_for(path)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            fsync_fd(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    fsync_dir(path.parent, strict=strict_dir_sync)


def hash_file(path: Path, *, fsync: bool = False) -> tuple[str, int]:
    """SHA-256 hex digest and size in bytes of ``path``, streamed; fsync it first if asked.

    fsync on a read-only descriptor flushes the file's dirty pages whoever wrote them (the caller,
    the HF Trainer, a child process), which is what makes a checkpoint durable before its manifest.
    """
    digest = hashlib.sha256()
    size = 0
    buf = bytearray(HASH_BLOCK_BYTES)
    view = memoryview(buf)
    with open(path, "rb", buffering=0) as fh:
        if fsync:
            fsync_fd(fh.fileno())
        while True:
            n = fh.readinto(buf)
            if not n:
                break
            digest.update(view[:n])
            size += n
    return digest.hexdigest(), size
