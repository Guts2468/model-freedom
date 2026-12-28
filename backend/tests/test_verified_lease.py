import hashlib
import os
import threading
import time
from pathlib import Path

import pytest

from app.hub import DownloadManager


class FakeResponse:
    status_code = 200

    def __init__(self, chunks, *, headers=None, release=None, entered=None):
        self._chunks = list(chunks)
        self.headers = {} if headers is None else headers
        self._release = release
        self._entered = entered

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return None

    def iter_bytes(self, chunk_size: int = 1024 * 1024):
        if self._release is not None:
            self._entered.set()
            self._release.wait()
        for chunk in self._chunks:
            yield chunk


def stream_factory(response):
    def factory(method, url, **kwargs):
        return response

    return factory


def wait_job(manager, job_id, statuses=("complete", "error", "cancelled"), timeout=2.0):
    deadline = time.monotonic() + timeout
    snapshot = manager.snapshot(job_id)
    while snapshot is not None and snapshot["status"] not in statuses:
        if time.monotonic() >= deadline:
            break
        time.sleep(0.01)
        snapshot = manager.snapshot(job_id)
    return snapshot


def completed_download(manager, target, payload=b"GGUFdata", *, verify=True):
    expected = hashlib.sha256(payload).hexdigest() if verify else None
    job = manager.start(
        repo_id="org/model",
        filename=target.name,
        target=target,
        expected_sha256=expected,
        stream_factory=stream_factory(
            FakeResponse([payload], headers={"content-length": str(len(payload))})
        ),
    )
    final = wait_job(manager, job["job_id"])
    assert final is not None and final["status"] == "complete"
    return job["job_id"]


def test_verified_load_accepts_completed_checksum_verified_job(tmp_path: Path) -> None:
    manager = DownloadManager()
    target = tmp_path / "tiny.gguf"
    job_id = completed_download(manager, target)

    with manager.verified_load(job_id, str(target)) as loaded:
        assert Path(loaded) != target and Path(loaded).read_bytes() == b"GGUFdata"
        target.write_bytes(b"tampered")
        assert Path(loaded).read_bytes() == b"GGUFdata"
    assert not Path(loaded).exists()
    assert not manager._reservations


@pytest.mark.parametrize("verify", [False, "pending", "missing"])
def test_verified_load_refuses_unverified_pending_or_missing_job(
    tmp_path: Path, verify
) -> None:
    manager = DownloadManager()
    target = tmp_path / "tiny.gguf"

    if verify == "missing":
        with pytest.raises(RuntimeError):
            with manager.verified_load("no-such-job", str(target)):
                pass
        return

    if verify == "pending":
        release, entered = threading.Event(), threading.Event()
        job = manager.start(
            repo_id="org/model",
            filename=target.name,
            target=target,
            stream_factory=stream_factory(
                FakeResponse([b"GGUFdata"], headers={"content-length": "8"}, release=release, entered=entered)
            ),
        )
        try:
            assert entered.wait(5)
            with pytest.raises(RuntimeError, match="not complete"):
                with manager.verified_load(job["job_id"], str(target)):
                    pass
        finally:
            release.set()
        wait_job(manager, job["job_id"])
        return

    job_id = completed_download(manager, target, verify=False)
    with pytest.raises(RuntimeError):
        with manager.verified_load(job_id, str(target)):
            pass


def test_verified_load_requires_exact_target_path(tmp_path: Path) -> None:
    manager = DownloadManager()
    target = tmp_path / "tiny.gguf"
    other = tmp_path / "other.gguf"
    job_id = completed_download(manager, target)
    other.write_bytes(target.read_bytes())

    for wrong in (str(other), f"{target}.", str(target) + "/."):
        with pytest.raises(RuntimeError):
            with manager.verified_load(job_id, wrong):
                pass


def test_verified_load_rejects_same_size_replacement(tmp_path: Path) -> None:
    manager = DownloadManager()
    target = tmp_path / "tiny.gguf"
    job_id = completed_download(manager, target)
    replacement = tmp_path / "replacement.gguf"
    replacement.write_bytes(b"OTHERDAT")

    os.replace(replacement, target)

    assert target.stat().st_size == 8
    with pytest.raises(RuntimeError):
        with manager.verified_load(job_id, str(target)):
            pass


def test_verified_load_rejects_missing_file(tmp_path: Path) -> None:
    manager = DownloadManager()
    target = tmp_path / "tiny.gguf"
    job_id = completed_download(manager, target)

    target.unlink()

    with pytest.raises(RuntimeError):
        with manager.verified_load(job_id, str(target)):
            pass


def test_verified_load_rejects_pending_same_target_download(tmp_path: Path) -> None:
    manager = DownloadManager()
    target = tmp_path / "tiny.gguf"
    job_id = completed_download(manager, target)
    release, entered = threading.Event(), threading.Event()
    pending = manager.start(
        repo_id="org/model",
        filename=target.name,
        target=target,
        stream_factory=stream_factory(
            FakeResponse([b"NEXT"], headers={"content-length": "4"}, release=release, entered=entered)
        ),
    )

    try:
        assert entered.wait(5)
        with pytest.raises(RuntimeError, match="pending"):
            with manager.verified_load(job_id, str(target)):
                pass
    finally:
        manager.cancel(pending["job_id"])
        release.set()
    final = wait_job(manager, pending["job_id"])
    assert final is not None and final["status"] == "cancelled"
    with manager.verified_load(job_id, str(target)) as loaded:
        assert Path(loaded) != target and Path(loaded).read_bytes() == b"GGUFdata"


def test_verified_load_reserves_destination_without_global_lock(tmp_path: Path) -> None:
    manager = DownloadManager()
    target = tmp_path / "tiny.gguf"
    job_id = completed_download(manager, target)
    unrelated = tmp_path / "unrelated.gguf"

    with manager.verified_load(job_id, str(target)):
        blocked = []

        def attempt_start():
            try:
                manager.start(
                    repo_id="org/model",
                    filename=target.name,
                    target=target,
                    stream_factory=stream_factory(
                        FakeResponse([b"NEW"], headers={"content-length": "3"})
                    ),
                )
            except RuntimeError as error:
                blocked.append(str(error))

        worker = threading.Thread(target=attempt_start)
        worker.start()
        worker.join(timeout=2)
        assert not worker.is_alive()
        assert blocked

        other_job = manager.start(
            repo_id="org/model",
            filename=unrelated.name,
            target=unrelated,
            stream_factory=stream_factory(
                FakeResponse([b"OK"], headers={"content-length": "2"})
            ),
        )
        final = wait_job(manager, other_job["job_id"])
        assert final is not None and final["status"] == "complete"
        assert unrelated.read_bytes() == b"OK"

    restarted = manager.start(
        repo_id="org/model",
        filename=target.name,
        target=target,
        stream_factory=stream_factory(
            FakeResponse([b"NEW"], headers={"content-length": "3"})
        ),
    )
    final = wait_job(manager, restarted["job_id"])
    assert final is not None and final["status"] == "complete"


def test_verified_load_releases_reservation_on_exception(tmp_path: Path) -> None:
    manager = DownloadManager()
    target = tmp_path / "tiny.gguf"
    job_id = completed_download(manager, target)

    with pytest.raises(ValueError, match="boom"):
        with manager.verified_load(job_id, str(target)):
            raise ValueError("boom")
    assert not list(tmp_path.glob(".verified-*"))
    assert not manager._reservations

    restarted = manager.start(
        repo_id="org/model",
        filename=target.name,
        target=target,
        stream_factory=stream_factory(
            FakeResponse([b"NEW"], headers={"content-length": "3"})
        ),
    )
    final = wait_job(manager, restarted["job_id"])
    assert final is not None and final["status"] == "complete"

def test_verified_load_refuses_unavailable_snapshot_space(tmp_path, monkeypatch):
    manager = DownloadManager()
    target = tmp_path / "tiny.gguf"
    job_id = completed_download(manager, target)
    monkeypatch.setattr("app.hub.disk_free_bytes", lambda directory: 0)
    with pytest.raises(RuntimeError, match="Insufficient disk space"):
        with manager.verified_load(job_id, str(target)):
            pytest.fail("insufficient space must block startup")
    assert not manager._verified_loads
    assert not list(tmp_path.glob(".verified-*"))


def test_snapshot_replacement_rejected_before_copy(tmp_path, monkeypatch):
    from app import hub

    manager = DownloadManager()
    target = tmp_path / "tiny.gguf"
    job = completed_download(manager, target)
    original = hub.hash_model_file

    def swap(source, **kwargs):
        source.write_bytes(b"larger replacement")
        return original(source, **kwargs)

    monkeypatch.setattr(hub, "hash_model_file", swap)
    monkeypatch.setattr(manager, "_write_chunk", lambda *args: pytest.fail("copied stale data"))
    with pytest.raises(RuntimeError, match="before snapshot copy"):
        with manager.verified_load(job, str(target)):
            pytest.fail("unexpected load")
    assert not manager._reservations


def test_snapshot_hidden_and_reservation_tracks_remaining_bytes(tmp_path, monkeypatch):
    from app.discovery import detect_format
    from app.model_integrity import CHUNK_SIZE

    manager = DownloadManager()
    target = tmp_path / "tiny.gguf"
    job = completed_download(manager, target, b"x" * (CHUNK_SIZE + 3))
    write = manager._write_chunk
    remaining = []

    def observe(job_id, output, chunk):
        write(job_id, output, chunk)
        remaining.append(manager._reservations[job_id][1])

    monkeypatch.setattr(manager, "_write_chunk", observe)
    with manager.verified_load(job, str(target)) as snapshot:
        assert detect_format(Path(snapshot)) is None
        assert remaining == [3, 0]


def test_snapshot_rejects_split_metadata(tmp_path):
    import struct

    data = (b"GGUF" + struct.pack("<IQQQ", 3, 0, 1, 11)
            + b"split.count" + struct.pack("<II", 4, 2))
    manager = DownloadManager()
    target = tmp_path / "renamed.gguf"
    job = completed_download(manager, target, data)
    with pytest.raises(RuntimeError, match="single GGUF"):
        with manager.verified_load(job, str(target)):
            pytest.fail("unexpected load")
