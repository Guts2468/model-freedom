"""Deterministic, offline shutdown tests for DownloadManager workers."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from app.hub import DownloadManager

TIMEOUT = 3.0


class GatedStream:
    status_code = 200
    headers = {"content-length": "8"}

    def __init__(self, started: threading.Event, release: threading.Event) -> None:
        self.started = started
        self.release = release

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def iter_bytes(self, chunk_size: int = 1024 * 1024):
        self.started.set()
        assert self.release.wait(timeout=TIMEOUT), "gated stream was never released"
        yield b"GGUF"
        yield b"data"


def _start_job(manager: DownloadManager, target: Path, stream: GatedStream) -> dict:
    return manager.start(
        repo_id="org/model",
        filename=target.name,
        target=target,
        stream_factory=lambda *args, **kwargs: stream,
    )


def _wait_status(manager: DownloadManager, job_id: str, status: str) -> dict:
    deadline = time.monotonic() + TIMEOUT
    job = manager.snapshot(job_id)
    while time.monotonic() < deadline:
        job = manager.snapshot(job_id)
        if job is not None and job["status"] == status:
            return job
        time.sleep(0.01)
    raise AssertionError(f"job never reached {status}: {job}")


def test_shutdown_cancels_and_joins_workers_without_holding_lock(tmp_path: Path) -> None:
    manager = DownloadManager()
    targets = [tmp_path / "a.gguf", tmp_path / "b.gguf"]
    gates = []
    jobs = []
    for target in targets:
        started = threading.Event()
        release = threading.Event()
        stream = GatedStream(started, release)
        job = _start_job(manager, target, stream)
        assert started.wait(timeout=TIMEOUT)
        gates.append((started, release))
        jobs.append(job)

    workers = [manager._threads[job["job_id"]] for job in jobs]
    done = threading.Event()
    errors: list[BaseException] = []

    def _shutdown() -> None:
        try:
            manager.shutdown()
        except BaseException as error:  # noqa: BLE001
            errors.append(error)
        finally:
            done.set()

    closer = threading.Thread(target=_shutdown)
    closer.start()
    for job in jobs:
        assert _wait_status(manager, job["job_id"], "cancelled")["cancel_requested"] is True

    # Workers still unwind under the lock; shutdown must be join()ing outside it.
    assert manager._lock.acquire(timeout=0.5), "shutdown held the manager lock while joining"
    manager._lock.release()
    assert not done.is_set()
    assert all(worker.is_alive() for worker in workers)

    for _started, release in gates:
        release.set()
    assert done.wait(timeout=TIMEOUT)
    closer.join(timeout=TIMEOUT)
    assert not errors
    assert all(not worker.is_alive() for worker in workers)
    assert all(manager.snapshot(job["job_id"])["status"] == "cancelled" for job in jobs)
    assert not list(tmp_path.glob("*.part"))

    with pytest.raises(RuntimeError, match="shut"):
        _start_job(manager, tmp_path / "c.gguf", GatedStream(threading.Event(), threading.Event()))
    # Idempotent second shutdown and no leaked live threads.
    done.clear()
    manager.shutdown()
    assert manager._threads == {}


def test_start_racing_with_shutdown_is_cancelled_and_joined(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = DownloadManager()
    target = tmp_path / "model.gguf"
    stream = GatedStream(threading.Event(), threading.Event())
    worker_entered = threading.Event()
    release_worker = threading.Event()
    real_run = manager._run

    def gated_run(*args, **kwargs):
        worker_entered.set()
        assert release_worker.wait(timeout=TIMEOUT), "worker gate was never released"
        return real_run(*args, **kwargs)

    monkeypatch.setattr(manager, "_run", gated_run)
    start_entered = threading.Event()
    release_start = threading.Event()
    real_start = threading.Thread.start

    def gated_start(thread: threading.Thread) -> None:
        if getattr(thread, "_target", None) == manager._run:
            real_start(thread)
            start_entered.set()
            assert release_start.wait(timeout=TIMEOUT), "thread start gate was never released"
            return
        return real_start(thread)

    monkeypatch.setattr(threading.Thread, "start", gated_start)
    start_result: list[dict] = []
    start_errors: list[BaseException] = []

    def _start() -> None:
        try:
            start_result.append(_start_job(manager, target, stream))
        except BaseException as error:  # noqa: BLE001
            start_errors.append(error)

    shutdown_done = threading.Event()
    shutdown_errors: list[BaseException] = []

    def _shutdown() -> None:
        try:
            manager.shutdown()
        except BaseException as error:  # noqa: BLE001
            shutdown_errors.append(error)
        finally:
            shutdown_done.set()

    starter = threading.Thread(target=_start)
    starter.start()
    assert start_entered.wait(timeout=TIMEOUT)
    assert worker_entered.wait(timeout=TIMEOUT)

    closer = threading.Thread(target=_shutdown)
    closer.start()
    assert manager._lock.locked()
    assert not shutdown_done.is_set()
    release_start.set()

    starter.join(timeout=TIMEOUT)
    assert not start_errors and start_result
    job_id = start_result[0]["job_id"]
    try:
        cancelled = _wait_status(manager, job_id, "cancelled")
        assert cancelled["cancel_requested"] is True
        worker = manager._threads[job_id]
        assert worker.is_alive()
        assert not shutdown_done.is_set()
    finally:
        release_worker.set()
    assert shutdown_done.wait(timeout=TIMEOUT)
    closer.join(timeout=TIMEOUT)
    assert not start_errors
    assert not shutdown_errors
    assert len(start_result) == 1
    job = manager.snapshot(job_id)
    assert job is not None
    assert job["status"] == "cancelled"
    assert job["cancel_requested"] is True
    # The worker spawned under the lock was joined before shutdown returned.
    assert manager._threads == {}
    assert not list(tmp_path.glob("*.part"))

    with pytest.raises(RuntimeError, match="shut"):
        manager.start(repo_id="org/model", filename="other.gguf", target=tmp_path / "other.gguf")
