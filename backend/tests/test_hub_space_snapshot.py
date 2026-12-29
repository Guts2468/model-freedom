import hashlib
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import hub
from app.hub import DownloadManager
from app.main import create_app


class PausedStream:
    status_code = 200

    def __init__(self, chunks, headers, started, release):
        self._chunks = list(chunks)
        self.headers = headers
        self._started = started
        self._release = release

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def iter_bytes(self, chunk_size=1024 * 1024):
        for index, chunk in enumerate(self._chunks):
            if index == 1:
                self._started.set()
                self._release.wait()
            yield chunk


def wait_job(manager, job_id, timeout=2.0):
    deadline = time.monotonic() + timeout
    job = manager.snapshot(job_id)
    while job is not None and job["status"] in {"queued", "running"} and time.monotonic() < deadline:
        time.sleep(0.01)
        job = manager.snapshot(job_id)
    return job


def test_space_snapshot_subtracts_partial_reservation(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(hub, "DOWNLOAD_BATCH_BYTES", 4)
    started, release = threading.Event(), threading.Event()
    manager = DownloadManager()
    job = manager.start(
        repo_id="org/model",
        filename="model.gguf",
        target=tmp_path / "model.gguf",
        stream_factory=lambda *a, **kw: PausedStream(
            [b"1234", b"567890"], {"content-length": "10"}, started, release
        ),
    )
    try:
        assert started.wait(timeout=2)
        raw, available = manager.space_snapshot(tmp_path, lambda directory: 10)
        assert raw == 10
        assert available == 4
    finally:
        release.set()
    assert wait_job(manager, job["job_id"])["status"] == "complete"


def test_space_snapshot_ignores_reservations_on_other_device(tmp_path: Path):
    manager = DownloadManager()
    device = tmp_path.stat().st_dev
    manager._reservations["other"] = (device + 1, 7)
    assert manager.space_snapshot(tmp_path, lambda directory: 10) == (10, 10)


def test_space_snapshot_clamps_to_zero(tmp_path: Path):
    manager = DownloadManager()
    manager._reservations["reserved"] = (tmp_path.stat().st_dev, 8)
    assert manager.space_snapshot(tmp_path, lambda directory: 5) == (5, 0)


@pytest.mark.parametrize("value", [None, -1, "invalid", True, float("nan")])
def test_space_snapshot_invalid_free_is_unknown(tmp_path: Path, value):
    manager = DownloadManager()
    assert manager.space_snapshot(tmp_path, lambda directory: value) == (None, None)


def test_space_snapshot_unavailable_probe_or_path_is_unknown(tmp_path: Path):
    manager = DownloadManager()

    def unavailable(directory):
        raise OSError("unavailable")

    assert manager.space_snapshot(tmp_path, unavailable) == (None, None)
    assert manager.space_snapshot(tmp_path / "missing", lambda directory: 10) == (10, None)


def test_space_snapshot_recovers_after_clean_release(tmp_path: Path):
    manager = DownloadManager()
    job = manager.start(
        repo_id="org/model",
        filename="model.gguf",
        target=tmp_path / "model.gguf",
        stream_factory=lambda *a, **kw: PausedStream(
            [b"1234567890"], {"content-length": "10"}, threading.Event(), threading.Event()
        ),
    )
    assert wait_job(manager, job["job_id"])["status"] == "complete"
    assert manager.space_snapshot(tmp_path, lambda directory: 10) == (10, 10)


def test_space_snapshot_includes_verified_snapshot_copy(tmp_path: Path, monkeypatch):
    payload = b"GGUFdata"
    manager = DownloadManager()
    target = tmp_path / "tiny.gguf"
    job = manager.start(
        repo_id="org/model",
        filename=target.name,
        target=target,
        expected_sha256=hashlib.sha256(payload).hexdigest(),
        stream_factory=lambda *a, **kw: PausedStream(
            [payload], {"content-length": str(len(payload))},
            threading.Event(), threading.Event(),
        ),
    )
    assert wait_job(manager, job["job_id"])["status"] == "complete"
    entered, release = threading.Event(), threading.Event()
    original = hub.hash_model_file

    def gated_hash(*args, **kwargs):
        entered.set()
        release.wait()
        return original(*args, **kwargs)

    monkeypatch.setattr(hub, "hash_model_file", gated_hash)
    errors = []

    def run_load():
        try:
            with manager.verified_load(job["job_id"], str(target)):
                pass
        except Exception as error:
            errors.append(error)

    worker = threading.Thread(target=run_load)
    worker.start()
    try:
        assert entered.wait(timeout=2)
        raw, available = manager.space_snapshot(target.parent, lambda directory: 100)
        assert (raw, available) == (100, 100 - len(payload))
    finally:
        release.set()
        worker.join(timeout=2)
    assert not worker.is_alive()
    assert not errors
    assert manager.space_snapshot(target.parent, lambda directory: 100) == (100, 100)


def test_variants_endpoint_keeps_raw_and_reports_available(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(hub, "DOWNLOAD_BATCH_BYTES", 4)
    client = TestClient(create_app(tmp_path / "test.db", serve_frontend=False))
    monkeypatch.setattr(
        "app.routers.core.fetch_repo_variants",
        lambda repo: {"repo_id": repo, "variants": []},
    )
    client.post("/api/settings", json={"hf_opt_in": True})
    models = tmp_path / "models"
    started, release, exited = threading.Event(), threading.Event(), threading.Event()

    class Transfer(PausedStream):
        def __exit__(self, *args):
            exited.set()

    stream = Transfer([b"1234", b"567890"], {"content-length": "10"}, started, release)
    monkeypatch.setattr(hub.httpx, "stream", lambda *a, **kw: stream)
    probes = []

    def probe(directory):
        probes.append(directory)
        return 10

    monkeypatch.setattr("app.routers.core.disk_free_bytes", probe)
    url = "/api/hub/repo/org/model/variants"
    response = client.post("/api/hub/download", json={"repo_id": "org/model", "filename": "model.gguf"})
    try:
        assert response.status_code == 200
        assert started.wait(5)
        body = client.get(url).json()
        assert probes == [models]
        assert body["managed_free_bytes"] == 10
        assert body["managed_available_bytes"] == 4
        job_id = response.json()["job_id"]
        assert client.post(f"/api/hub/downloads/{job_id}/cancel").json()["status"] == "cancelled"
        assert client.get(url).json()["managed_available_bytes"] == 10
    finally:
        release.set()
    assert exited.wait(5)


class GatedWriter:
    def __init__(self, handle, entered, release):
        self._handle = handle
        self._entered = entered
        self._release = release

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self._handle.close()

    def write(self, chunk):
        written = self._handle.write(chunk)
        self._entered.set()
        self._release.wait(timeout=5)
        return written

    def flush(self):
        self._handle.flush()


def gate_part_writes(monkeypatch, entered, release):
    original_open = Path.open

    def gated_open(path, *args, **kwargs):
        handle = original_open(path, *args, **kwargs)
        if path.name.endswith(".part"):
            return GatedWriter(handle, entered, release)
        return handle

    monkeypatch.setattr(Path, "open", gated_open)


def test_slow_probe_does_not_block_status_or_cancellation(tmp_path: Path):
    started, release = threading.Event(), threading.Event()
    manager = DownloadManager()
    job = manager.start(
        repo_id="org/model",
        filename="model.gguf",
        target=tmp_path / "model.gguf",
        stream_factory=lambda *a, **kw: PausedStream(
            [b"1234", b"567890"], {"content-length": "10"}, started, release
        ),
    )
    probe_entered, probe_release = threading.Event(), threading.Event()
    results = []

    def slow_probe(directory):
        probe_entered.set()
        probe_release.wait(timeout=5)
        return 10

    worker = threading.Thread(
        target=lambda: results.append(manager.space_snapshot(tmp_path, slow_probe))
    )
    status, cancelled = [], []
    try:
        assert started.wait(timeout=2)
        worker.start()
        assert probe_entered.wait(timeout=2)
        status_worker = threading.Thread(
            target=lambda: status.append(manager.snapshot(job["job_id"]))
        )
        status_worker.start()
        status_worker.join(timeout=1)
        assert not status_worker.is_alive()
        assert status[0]["status"] == "running"
        cancel_worker = threading.Thread(
            target=lambda: cancelled.append(manager.cancel(job["job_id"]))
        )
        cancel_worker.start()
        cancel_worker.join(timeout=1)
        assert not cancel_worker.is_alive()
        assert cancelled[0]["status"] == "cancelled"
        probe_release.set()
        worker.join(timeout=2)
        assert not worker.is_alive()
        assert results == [(10, None)]
    finally:
        probe_release.set()
        release.set()
        worker.join(timeout=2)
    assert wait_job(manager, job["job_id"])["status"] == "cancelled"


def test_space_snapshot_is_unknown_mid_write(tmp_path: Path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    gate_part_writes(monkeypatch, entered, release)
    manager = DownloadManager()
    job = manager.start(
        repo_id="org/model",
        filename="model.gguf",
        target=tmp_path / "model.gguf",
        stream_factory=lambda *a, **kw: PausedStream(
            [b"12345678"], {"content-length": "8"}, threading.Event(), threading.Event()
        ),
    )
    try:
        assert entered.wait(timeout=2)
        assert manager.space_snapshot(tmp_path, lambda directory: 4) == (4, None)
    finally:
        release.set()
    assert wait_job(manager, job["job_id"])["status"] == "complete"
    assert manager.space_snapshot(tmp_path, lambda directory: 4) == (4, 4)


def test_space_snapshot_is_unknown_when_write_overlaps_probe(tmp_path: Path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    gate_part_writes(monkeypatch, entered, release)
    manager = DownloadManager()
    job = manager.start(
        repo_id="org/model",
        filename="model.gguf",
        target=tmp_path / "model.gguf",
        stream_factory=lambda *a, **kw: PausedStream(
            [b"12345678"], {"content-length": "8"}, threading.Event(), threading.Event()
        ),
    )
    probe_entered, probe_release = threading.Event(), threading.Event()
    results = []

    def slow_probe(directory):
        probe_entered.set()
        probe_release.wait(timeout=5)
        return 10

    worker = threading.Thread(
        target=lambda: results.append(manager.space_snapshot(tmp_path, slow_probe))
    )
    try:
        assert entered.wait(timeout=2)
        worker.start()
        assert probe_entered.wait(timeout=2)
        release.set()
        assert wait_job(manager, job["job_id"])["status"] == "complete"
        probe_release.set()
        worker.join(timeout=2)
        assert not worker.is_alive()
        assert results == [(10, None)]
    finally:
        release.set()
        probe_release.set()
        worker.join(timeout=2)
    assert manager.space_snapshot(tmp_path, lambda directory: 10) == (10, 10)


def test_space_snapshot_ignores_other_device_write_and_revision(tmp_path: Path):
    manager = DownloadManager()
    other_dev = tmp_path.stat().st_dev + 1
    manager._reservations["other"] = (other_dev, 7)
    manager._writing.add("other")
    probe_entered, probe_release = threading.Event(), threading.Event()
    results = []

    def slow_probe(directory):
        probe_entered.set()
        probe_release.wait(timeout=5)
        return 10

    worker = threading.Thread(
        target=lambda: results.append(manager.space_snapshot(tmp_path, slow_probe))
    )
    try:
        worker.start()
        assert probe_entered.wait(timeout=2)
        with manager._lock:
            manager._bump_revision_locked(other_dev)
        probe_release.set()
        worker.join(timeout=2)
        assert not worker.is_alive()
        assert results == [(10, 10)]
    finally:
        probe_release.set()
        worker.join(timeout=2)
