from contextlib import contextmanager
import errno
import hashlib
import os
import stat
from pathlib import Path
from collections.abc import Callable

_PATH_CHANGED = {errno.ELOOP, errno.ENOENT, errno.ENOTDIR, getattr(errno, "ESTALE", -1)}
_DIR_FD = os.open in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW")
CHUNK_SIZE = 1024 * 1024


def file_signature(stat_result: os.stat_result) -> str:
    """Return a deterministic signature from identity, size, and nanosecond times."""
    return (
        f"{stat_result.st_dev}:{stat_result.st_ino}:{stat_result.st_size}:"
        f"{stat_result.st_mtime_ns}:{stat_result.st_ctime_ns}"
    )


@contextmanager
def _parent(path: Path):
    """Walk the already authorized canonical path without re-following links."""
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("Expected an absolute canonical path")
    if not _DIR_FD:
        if path.parent.resolve(strict=True) != path.parent:
            raise ValueError("Parent path changed")
        yield None, path
        return

    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    parent = os.open(path.anchor, flags)
    try:
        for component in path.parts[1:-1]:
            child = os.open(component, flags, dir_fd=parent)
            os.close(parent)
            parent = child
        yield parent, path.name
    finally:
        os.close(parent)


def current_signature(path: Path) -> str:
    with _parent(path) as (parent, name):
        info = os.lstat(name, dir_fd=parent)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Not a regular model file")
        return file_signature(info)


def _open_regular_nofollow(path: Path) -> tuple[int, os.stat_result]:
    with _parent(path) as (parent, name):
        before = os.lstat(name, dir_fd=parent)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("Not a regular model file")
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        try:
            fd = os.open(name, flags, dir_fd=parent)
        except OSError as error:
            if error.errno in _PATH_CHANGED:
                raise ValueError("Could not reopen model safely") from error
            raise
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode) or file_signature(opened) != file_signature(before):
            raise ValueError("Model changed before open")
        return fd, opened
    except BaseException:
        os.close(fd)
        raise


def hash_model_file(
    path: Path, *, expected_signature: str | None = None,
    on_chunk: Callable[[bytes], None] | None = None,
) -> tuple[str, str]:
    """Stream-hash a regular, non-symlink file and verify it did not change."""
    fd, opened = _open_regular_nofollow(path)
    opened_signature = file_signature(opened)
    digest = hashlib.sha256()
    total = 0
    try:
        if expected_signature is not None and opened_signature != expected_signature:
            raise ValueError("Model changed before snapshot copy")
        while True:
            chunk = os.read(fd, CHUNK_SIZE)
            if not chunk:
                break
            total += len(chunk)
            if total > opened.st_size:
                raise ValueError("model grew during hashing")
            if on_chunk is not None:
                on_chunk(chunk)
            digest.update(chunk)
        final_fd = os.fstat(fd)
        if not stat.S_ISREG(final_fd.st_mode):
            raise ValueError(f"model path is not a regular file: {path}")
        if total != opened.st_size or file_signature(final_fd) != opened_signature:
            raise ValueError(f"model file changed during read: {path}")
        try:
            if current_signature(path) != opened_signature:
                raise ValueError("Model changed after read")
        except OSError as error:
            if error.errno in _PATH_CHANGED:
                raise ValueError("Model disappeared after read") from error
            raise
    finally:
        os.close(fd)

    return digest.hexdigest(), opened_signature
