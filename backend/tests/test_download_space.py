import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import hub
from app.hub import DownloadManager
from app.main import create_app


class GatedStream:
    status_code = 200

    def __init__(self, chunks, headers, *, started=None, release=None, error=None):
        self._chunks = list(chunks)
        self.headers = headers
        self._started = started
        self._release = release
        self._error = error

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def iter_bytes(self, chunk_size=1024 * 1024):
        if self._started is not None:
            self._started.set()
        if self._release is not None:
            self._release.wait(timeout=2)
        if self._error is not None:
            raise self._error
        yield from self._chunks


def wait_job(manager, job_id, timeout=2.0):
    deadline = time.monotonic() + timeout
    job = manager.snapshot(job_id)
    while job is not None and job["status"] in {"queued", "running"} and time.monotonic() < deadline:
        time.sleep(0.01)
        job = manager.snapshot(job_id)
    return job


def start_job(manager, target, stream):
    return manager.start(
        repo_id="org/model",
        filename=target.name,
        target=target,
        stream_factory=lambda *a, **kw: stream,
    )


def test_variant_disk_snapshot_requires_opt_in(tmp_path, monkeypatch):
    probes = []
    def usage(path):
        probes.append(path)
        if len(probes) == 1:
            return SimpleNamespace(free=0)
        raise OSError("unavailable")

    client = TestClient(create_app(tmp_path / "test.db", serve_frontend=False))
    monkeypatch.setattr("app.routers.core.fetch_repo_variants", lambda repo: {"repo_id": repo, "variants": []})
    monkeypatch.setattr(shutil, "disk_usage", usage)
    url = "/api/hub/repo/org/model/variants"
    assert client.get(url).status_code == 403
    assert not probes
    client.post("/api/settings", json={"hf_opt_in": True})
    assert client.get(url).json()["managed_free_bytes"] == 0
    assert client.get(url).json()["managed_free_bytes"] is None
    assert probes == [tmp_path / "models"] * 2


@pytest.mark.parametrize("free,length,success", [(7, True, False), (0, True, False),
                                                 (8, True, True), (None, True, True), (0, False, False)])
def test_destination_space_before_write(tmp_path: Path, monkeypatch, free, length, success):
    target = tmp_path / "custom" / "model.gguf"
    target.parent.mkdir()
    target.write_bytes(b"original")
    paths, published, reads = [], [], []

    def usage(path):
        paths.append(path)
        if free is None:
            raise OSError("unavailable")
        return SimpleNamespace(free=free)

    class Stream:
        status_code = 200
        headers = {"content-length": "8"} if length else {}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def iter_bytes(self, chunk_size):
            reads.append(True)
            yield b"GGUFdata"

    monkeypatch.setattr(shutil, "disk_usage", usage)
    manager = DownloadManager()
    job = manager.start(repo_id="org/model", filename=target.name, target=target,
                        stream_factory=lambda *a, **kw: Stream(), on_complete=published.append)
    deadline = time.monotonic() + 3
    while job["status"] in {"queued", "running"} and time.monotonic() < deadline:
        time.sleep(.01)
        job = manager.snapshot(job["job_id"])
    assert paths and set(paths) == {target.parent}
    assert not list(target.parent.glob("*.part"))
    if success:
        assert job["status"] == "complete"
        assert published == [target] and target.read_bytes() == b"GGUFdata"
    else:
        assert job["status"] == "error" and "disk space" in job["error"].lower()
        assert not published and target.read_bytes() == b"original"
        assert not length or not reads


def test_concurrent_downloads_across_directories_reject_overcommit(tmp_path, monkeypatch):
    free = 10
    monkeypatch.setattr(hub, "disk_free_bytes", lambda path: free)
    first_dir, second_dir = tmp_path / "first", tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()
    started, release = threading.Event(), threading.Event()
    manager = DownloadManager()
    first = start_job(
        manager,
        first_dir / "first.gguf",
        GatedStream([b"12345678"], {"content-length": "8"}, started=started, release=release),
    )
    assert started.wait(timeout=2)
    second = start_job(
        manager,
        second_dir / "second.gguf",
        GatedStream([b"12345"], {"content-length": "5"}),
    )
    rejected = wait_job(manager, second["job_id"])
    assert rejected["status"] == "error"
    assert "disk space" in rejected["error"].lower()
    release.set()
    assert wait_job(manager, first["job_id"])["status"] == "complete"


def test_unknown_length_chunks_respect_outstanding_reservations(tmp_path, monkeypatch):
    free = 10
    monkeypatch.setattr(hub, "disk_free_bytes", lambda path: free)
    first_dir, second_dir = tmp_path / "first", tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()
    started, release = threading.Event(), threading.Event()
    manager = DownloadManager()
    first = start_job(
        manager,
        first_dir / "first.gguf",
        GatedStream([b"12345678"], {"content-length": "8"}, started=started, release=release),
    )
    assert started.wait(timeout=2)
    second = start_job(
        manager,
        second_dir / "second.gguf",
        GatedStream([b"12345"], {}),
    )
    rejected = wait_job(manager, second["job_id"])
    assert rejected["status"] == "error"
    assert "disk space" in rejected["error"].lower()
    assert rejected["bytes_downloaded"] == 0
    release.set()
    assert wait_job(manager, first["job_id"])["status"] == "complete"


def test_failed_download_releases_reservation_across_directories(tmp_path, monkeypatch):
    free = 8
    monkeypatch.setattr(hub, "disk_free_bytes", lambda path: free)
    first_dir, second_dir = tmp_path / "first", tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()
    started, release = threading.Event(), threading.Event()
    manager = DownloadManager()
    first = start_job(
        manager,
        first_dir / "first.gguf",
        GatedStream([], {"content-length": "8"}, started=started, release=release,
                     error=RuntimeError("stream failed")),
    )
    assert started.wait(timeout=2)
    blocked = start_job(manager, second_dir / "blocked.gguf",
                        GatedStream([b"x"], {"content-length": "1"}))
    assert wait_job(manager, blocked["job_id"])["status"] == "error"
    release.set()
    failed = wait_job(manager, first["job_id"])
    assert failed["status"] == "error"
    assert not list(first_dir.glob("*.part"))
    third = start_job(manager, second_dir / "third.gguf",
                      GatedStream([b"12345678"], {"content-length": "8"}))
    assert wait_job(manager, third["job_id"])["status"] == "complete"


def test_cancellation_releases_reservation_before_terminal_status(tmp_path, monkeypatch):
    free = 8
    monkeypatch.setattr(hub, "disk_free_bytes", lambda path: free)
    first_dir, second_dir = tmp_path / "first", tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()
    started, release = threading.Event(), threading.Event()
    manager = DownloadManager()
    first = start_job(
        manager,
        first_dir / "first.gguf",
        GatedStream([b"12345678"], {"content-length": "8"}, started=started, release=release),
    )
    assert started.wait(timeout=2)
    blocked = start_job(manager, second_dir / "blocked.gguf",
                        GatedStream([b"x"], {"content-length": "1"}))
    assert wait_job(manager, blocked["job_id"])["status"] == "error"
    cancelled = manager.cancel(first["job_id"])
    assert cancelled["status"] == "cancelled"
    second = start_job(manager, second_dir / "second.gguf",
                       GatedStream([b"12345678"], {"content-length": "8"}))
    assert wait_job(manager, second["job_id"])["status"] == "complete"
    release.set()
    final = wait_job(manager, first["job_id"])
    assert final["status"] == "cancelled"
    deadline = time.monotonic() + 2
    while list(first_dir.glob("*.part")) and time.monotonic() < deadline:
        time.sleep(.01)
    assert not list(first_dir.glob("*.part"))


def test_concurrent_downloads_across_directories_share_remaining_space(tmp_path, monkeypatch):
    free = 10
    monkeypatch.setattr(hub, "disk_free_bytes", lambda path: free)
    first_dir, second_dir = tmp_path / "first", tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()
    first_started, second_started = threading.Event(), threading.Event()
    release = threading.Event()
    manager = DownloadManager()
    first = start_job(
        manager,
        first_dir / "first.gguf",
        GatedStream([b"12345"], {"content-length": "5"}, started=first_started, release=release),
    )
    assert first_started.wait(timeout=2)
    second = start_job(
        manager,
        second_dir / "second.gguf",
        GatedStream([b"67890"], {"content-length": "5"}, started=second_started, release=release),
    )
    assert second_started.wait(timeout=2)
    third = start_job(manager, first_dir / "third.gguf",
                      GatedStream([b"x"], {"content-length": "1"}))
    assert wait_job(manager, third["job_id"])["status"] == "error"
    release.set()
    assert wait_job(manager, first["job_id"])["status"] == "complete"
    assert wait_job(manager, second["job_id"])["status"] == "complete"


def test_cancellation_during_write_holds_space_until_cleanup(tmp_path, monkeypatch):
    manager = DownloadManager()
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    monkeypatch.setattr(hub, "disk_free_bytes", lambda path: 8)
    original = Path.open

    class HeldWriter:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.handle.close()

        def write(self, chunk):
            self.handle.write(chunk)
            entered.set()
            assert release.wait(3)

        def flush(self):
            self.handle.flush()

    def gated_open(path, *args, **kwargs):
        if path.name.startswith("first.gguf."):
            return HeldWriter(original(path, *args, **kwargs))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", gated_open)
    run = manager._run

    def observe(*args):
        try:
            run(*args)
        finally:
            if args[2] == "first.gguf":
                finished.set()

    monkeypatch.setattr(manager, "_run", observe)
    def start(name):
        return start_job(manager, tmp_path / name, GatedStream([b"12345678"], {"content-length": "8"}))

    first = start("first.gguf")
    try:
        assert entered.wait(2)
        assert list(tmp_path.glob("*.part"))
        assert manager.cancel(first["job_id"])["status"] == "cancelled"
        blocked = start("second.gguf")
        assert "disk space" in wait_job(manager, blocked["job_id"])["error"]
    finally:
        release.set()
    assert finished.wait(2)
    assert not list(tmp_path.glob("*.part"))
    retry = start("second.gguf")
    assert wait_job(manager, retry["job_id"])["status"] == "complete"
