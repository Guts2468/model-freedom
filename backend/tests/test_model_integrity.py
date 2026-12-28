import errno
import hashlib
import os
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from app import model_integrity
from app.model_integrity import file_signature, hash_model_file
from app.store import Store


def test_file_signature_is_deterministic_and_covers_fields() -> None:
    base = SimpleNamespace(
        st_dev=1, st_ino=2, st_size=3, st_mtime_ns=4, st_ctime_ns=5
    )
    signature = file_signature(base)  # type: ignore[arg-type]

    assert signature == file_signature(base)  # type: ignore[arg-type]
    assert signature != file_signature(SimpleNamespace(**{**base.__dict__, "st_dev": 9}))  # type: ignore[arg-type]
    assert signature != file_signature(SimpleNamespace(**{**base.__dict__, "st_ino": 9}))  # type: ignore[arg-type]
    assert signature != file_signature(SimpleNamespace(**{**base.__dict__, "st_size": 9}))  # type: ignore[arg-type]
    assert signature != file_signature(SimpleNamespace(**{**base.__dict__, "st_mtime_ns": 9}))  # type: ignore[arg-type]
    assert signature != file_signature(SimpleNamespace(**{**base.__dict__, "st_ctime_ns": 9}))  # type: ignore[arg-type]


def test_hash_model_file_matches_sha256_and_signature(tmp_path: Path) -> None:
    path = tmp_path / "model.gguf"
    data = b"GGUF" + bytes(range(256)) * 4
    path.write_bytes(data)

    digest, signature = hash_model_file(path)

    assert digest == hashlib.sha256(data).hexdigest()
    assert signature == file_signature(os.stat(path))
    assert hash_model_file(path) == (digest, signature)


def test_hash_model_file_streams_in_one_mib_chunks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "large.gguf"
    data = b"0123456789abcdef" * (128 * 1024 + 3)
    path.write_bytes(data)
    sizes: list[int] = []
    real_read = os.read

    def spy_read(fd: int, size: int) -> bytes:
        sizes.append(size)
        return real_read(fd, size)

    monkeypatch.setattr(model_integrity.os, "read", spy_read)
    digest, _ = hash_model_file(path)

    assert digest == hashlib.sha256(data).hexdigest()
    assert sizes and set(sizes) == {1024 * 1024}
    assert len(sizes) >= 3


def test_hash_model_file_rejects_nonregular_and_symlink(tmp_path: Path) -> None:
    target = tmp_path / "target.gguf"
    target.write_bytes(b"data")
    link = tmp_path / "link.gguf"
    link.symlink_to(target)

    with pytest.raises(ValueError):
        hash_model_file(link)
    with pytest.raises(ValueError):
        hash_model_file(tmp_path)
    with pytest.raises(OSError):
        hash_model_file(tmp_path / "missing.gguf")


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFO support required")
def test_hash_model_file_rejects_fifo_without_blocking(tmp_path: Path) -> None:
    fifo = tmp_path / "pipe.gguf"
    os.mkfifo(fifo)

    with pytest.raises(ValueError):
        hash_model_file(fifo)


def test_hash_model_file_rejects_replacement_before_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "model.gguf"
    path.write_bytes(b"original")
    replacement = tmp_path / "replacement.gguf"
    replacement.write_bytes(b"original")
    real_open = os.open

    def swapping_open(p: object, flags: int, *args: object, **kwargs: object) -> int:
        if flags & getattr(os, "O_DIRECTORY", 0):
            return real_open(p, flags, *args, **kwargs)
        os.replace(replacement, path)
        return real_open(p, flags, *args, **kwargs)

    monkeypatch.setattr(model_integrity.os, "open", swapping_open)
    with pytest.raises(ValueError):
        hash_model_file(path)


def test_hash_model_file_rejects_symlink_swap_before_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "model.gguf"
    path.write_bytes(b"original")
    target = tmp_path / "target.gguf"
    target.write_bytes(b"original")
    real_open = os.open

    def symlink_swap_open(p: object, flags: int, *args: object, **kwargs: object) -> int:
        if flags & getattr(os, "O_DIRECTORY", 0):
            return real_open(p, flags, *args, **kwargs)
        os.unlink(path)
        os.symlink(target, path)
        return real_open(p, flags, *args, **kwargs)

    monkeypatch.setattr(model_integrity.os, "open", symlink_swap_open)
    with pytest.raises(ValueError):
        hash_model_file(path)


def test_hash_model_file_rejects_replacement_during_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "model.gguf"
    path.write_bytes(b"original")
    replacement = tmp_path / "replacement.gguf"
    replacement.write_bytes(b"original")
    real_read = os.read
    swapped = False

    def swapping_read(fd: int, size: int) -> bytes:
        nonlocal swapped
        data = real_read(fd, size)
        if not swapped:
            swapped = True
            os.replace(replacement, path)
        return data

    monkeypatch.setattr(model_integrity.os, "read", swapping_read)
    with pytest.raises(ValueError):
        hash_model_file(path)


def test_hash_model_file_rejects_removal_after_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "model.gguf"
    path.write_bytes(b"original")
    real_read = os.read
    removed = False

    def removing_read(fd: int, size: int) -> bytes:
        nonlocal removed
        data = real_read(fd, size)
        if data and not removed:
            removed = True
            os.unlink(path)
        return data

    monkeypatch.setattr(model_integrity.os, "read", removing_read)
    with pytest.raises(ValueError):
        hash_model_file(path)


def test_hash_model_file_rejects_in_place_change_after_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "model.gguf"
    path.write_bytes(b"original")
    real_read = os.read
    changed = False

    def mutating_read(fd: int, size: int) -> bytes:
        nonlocal changed
        data = real_read(fd, size)
        if not changed:
            changed = True
            with path.open("ab") as handle:
                handle.write(b"!")
        return data

    monkeypatch.setattr(model_integrity.os, "read", mutating_read)
    with pytest.raises(ValueError):
        hash_model_file(path)


def test_hash_model_file_propagates_io_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "model.gguf"
    path.write_bytes(b"data")

    def failing_read(fd: int, size: int) -> bytes:
        raise OSError(errno.EIO, "read failed")

    monkeypatch.setattr(model_integrity.os, "read", failing_read)
    with pytest.raises(OSError):
        hash_model_file(path)


def _legacy_checksums_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "legacy.db"
    connection = sqlite3.connect(db_path)
    connection.execute(
        """
        CREATE TABLE checksums (
            path TEXT NOT NULL,
            algorithm TEXT NOT NULL,
            value TEXT NOT NULL,
            PRIMARY KEY (path, algorithm)
        )
        """
    )
    connection.execute(
        "INSERT INTO checksums (path, algorithm, value) VALUES ('/models/old.gguf', 'sha256', 'deadbeef')"
    )
    connection.commit()
    connection.close()
    return db_path


def test_store_migrates_legacy_checksums_without_losing_rows(tmp_path: Path) -> None:
    db_path = _legacy_checksums_db(tmp_path)

    store = Store(db_path)

    assert store.get_checksum("/models/old.gguf", "sha256") == "deadbeef"
    assert store.model_checksums() == {"/models/old.gguf": ("deadbeef", None)}
    connection = sqlite3.connect(db_path)
    columns = {row[1]: row for row in connection.execute("PRAGMA table_info(checksums)")}
    connection.close()
    assert columns["file_signature"][3] == 0
    assert columns["file_signature"][4] is None

    store.set_checksum("/models/old.gguf", "sha256", "cafebabe", file_signature="sig-new")
    reopened = Store(db_path)
    assert reopened.get_checksum("/models/old.gguf", "sha256") == "cafebabe"
    assert reopened.model_checksums() == {"/models/old.gguf": ("cafebabe", "sig-new")}


def test_store_set_checksum_without_signature_clears_old_signature(tmp_path: Path) -> None:
    store = Store(tmp_path / "model-freedom.db")
    store.set_checksum("/models/a.gguf", "sha256", "aaa", "sig-1")
    assert store.model_checksums() == {"/models/a.gguf": ("aaa", "sig-1")}

    store.set_checksum("/models/a.gguf", "sha256", "bbb", file_signature="sig-2")
    assert store.get_checksum("/models/a.gguf", "sha256") == "bbb"
    assert store.model_checksums() == {"/models/a.gguf": ("bbb", "sig-2")}

    store.set_checksum("/models/a.gguf", "sha256", "ccc")
    assert store.get_checksum("/models/a.gguf", "sha256") == "ccc"
    assert store.model_checksums() == {"/models/a.gguf": ("ccc", None)}


def test_store_model_checksums_returns_only_sha256_and_deletes_with_model(tmp_path: Path) -> None:
    store = Store(tmp_path / "model-freedom.db")
    store.set_checksum("/models/a.gguf", "sha256", "aaa", "sig-a")
    store.set_checksum("/models/a.gguf", "md5", "mmm", "sig-md5")
    store.set_checksum("/models/b.gguf", "sha256", "bbb", "sig-b")
    store.set_checksum("/models/c.gguf", "md5", "ccc", "sig-c")

    assert store.model_checksums() == {
        "/models/a.gguf": ("aaa", "sig-a"),
        "/models/b.gguf": ("bbb", "sig-b"),
    }

    store.delete_model("/models/a.gguf")
    assert store.get_checksum("/models/a.gguf", "sha256") is None
    assert store.get_checksum("/models/a.gguf", "md5") is None
    assert store.model_checksums() == {"/models/b.gguf": ("bbb", "sig-b")}


@pytest.mark.parametrize("code", [errno.EACCES, errno.EIO, errno.EMFILE])
def test_model_open_preserves_read_errors(tmp_path, monkeypatch, code):
    path = tmp_path / "file.gguf"
    path.write_bytes(b"data")
    real_open = os.open

    def denied(name, flags, **kwargs):
        if Path(name).name == path.name:
            raise OSError(code, "cannot open")
        return real_open(name, flags, **kwargs)

    monkeypatch.setattr(os, "open", denied)
    with pytest.raises(OSError) as exc:
        hash_model_file(path)
    assert exc.value.errno == code
