import errno
import hashlib
import os
import stat
from pathlib import Path

CHUNK_SIZE = 1024 * 1024


def file_signature(stat_result: os.stat_result) -> str:
    """Return a deterministic signature from identity, size, and nanosecond times."""
    return (
        f"{stat_result.st_dev}:{stat_result.st_ino}:{stat_result.st_size}:"
        f"{stat_result.st_mtime_ns}:{stat_result.st_ctime_ns}"
    )


def _open_regular_nofollow(path: Path) -> tuple[int, os.stat_result]:
    before = os.lstat(path)
    if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
        raise ValueError(f"model path is not a regular file: {path}")
    before_signature = file_signature(before)

    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno in {errno.ELOOP, errno.ENOENT, errno.ENOTDIR, getattr(errno, "ESTALE", None)}:
            raise ValueError(f"model file changed before open: {path}") from exc
        raise

    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode):
            raise ValueError(f"model path is not a regular file: {path}")
        if file_signature(opened) != before_signature:
            raise ValueError(f"model file changed before open: {path}")
    except BaseException:
        os.close(fd)
        raise
    return fd, opened


def hash_model_file(path: Path) -> tuple[str, str]:
    """Stream-hash a regular, non-symlink file and verify it did not change."""
    fd, opened = _open_regular_nofollow(path)
    opened_signature = file_signature(opened)
    digest = hashlib.sha256()
    total = 0
    try:
        while True:
            chunk = os.read(fd, CHUNK_SIZE)
            if not chunk:
                break
            total += len(chunk)
            if total > opened.st_size:
                raise ValueError("model grew during hashing")
            digest.update(chunk)
        final_fd = os.fstat(fd)
        if not stat.S_ISREG(final_fd.st_mode):
            raise ValueError(f"model path is not a regular file: {path}")
        if total != opened.st_size or file_signature(final_fd) != opened_signature:
            raise ValueError(f"model file changed during read: {path}")
        final_path = os.lstat(path)
        if stat.S_ISLNK(final_path.st_mode) or not stat.S_ISREG(final_path.st_mode):
            raise ValueError(f"model path is not a regular file: {path}")
        if file_signature(final_path) != opened_signature:
            raise ValueError(f"model file changed after read: {path}")
    finally:
        os.close(fd)

    return digest.hexdigest(), opened_signature
