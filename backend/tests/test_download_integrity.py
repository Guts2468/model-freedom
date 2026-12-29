import threading
import time
from pathlib import Path

import pytest

from app import hub
from app.hub import DownloadManager


class FakeResponse:
    status_code = 200

    def __init__(
        self,
        chunks,
        *,
        headers=None,
        started=None,
        release=None,
        iterated=None,
    ):
        self._chunks = list(chunks)
        self.headers = {} if headers is None else headers
        self._started = started
        self._release = release
        self._iterated = iterated

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return None

    def iter_bytes(self, chunk_size: int = 1024 * 1024):
        if self._iterated is not None:
            self._iterated.set()
        if self._started is not None:
            self._started.set()
        if self._release is not None:
            self._release.wait(timeout=2)
        for chunk in self._chunks:
            yield chunk


def stream_factory(response, calls=None):
    def factory(method, url, **kwargs):
        if calls is not None:
            calls.append((method, url, kwargs))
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


def test_duplicate_reservation_is_atomic(monkeypatch, tmp_path: Path) -> None:
    manager = DownloadManager()
    target = tmp_path / "tiny.gguf"
    first_uuid_entered = threading.Event()
    release_uuid = threading.Event()
    worker_gate = threading.Event()
    real_uuid4 = hub.uuid.uuid4
    count_lock = threading.Lock()
    calls = {"count": 0}

    def gated_uuid4():
        with count_lock:
            calls["count"] += 1
            call_number = calls["count"]
        if call_number == 1:
            first_uuid_entered.set()
            assert release_uuid.wait(timeout=2)
        return real_uuid4()

    monkeypatch.setattr(hub.uuid, "uuid4", gated_uuid4)

    def factory(*args, **kwargs):
        return FakeResponse([b"x"], headers={"content-length": "1"}, release=worker_gate)

    results = []

    def start_download():
        try:
            job = manager.start(
                repo_id="org/model",
                filename="tiny.gguf",
                target=target,
                stream_factory=factory,
            )
            results.append(("ok", job["job_id"]))
        except RuntimeError as error:
            results.append(("error", str(error)))

    first = threading.Thread(target=start_download)
    first.start()
    assert first_uuid_entered.wait(timeout=2)

    second = threading.Thread(target=start_download)
    second.start()
    second.join(timeout=0.2)
    release_uuid.set()
    first.join(timeout=2)
    second.join(timeout=2)
    worker_gate.set()

    assert len(results) == 2
    assert sorted(result[0] for result in results) == ["error", "ok"]
    for result in results:
        if result[0] == "ok":
            manager.cancel(result[1])


def test_requests_identity_encoding_and_supports_missing_length(tmp_path: Path) -> None:
    manager = DownloadManager()
    target = tmp_path / "tiny.gguf"
    calls = []
    callback_paths = []

    job = manager.start(
        repo_id="org/model",
        filename="tiny.gguf",
        target=target,
        stream_factory=stream_factory(FakeResponse([b"abc", b"de"], headers={}), calls),
        on_complete=callback_paths.append,
    )
    final = wait_job(manager, job["job_id"])

    assert final is not None
    assert final["status"] == "complete"
    assert target.read_bytes() == b"abcde"
    assert final["bytes_downloaded"] == 5
    assert final["total_bytes"] == 5
    assert callback_paths == [target]
    method, url, kwargs = calls[0]
    assert method == "GET"
    assert url.endswith("/org/model/resolve/main/tiny.gguf")
    request_headers = {key.lower(): value for key, value in kwargs["headers"].items()}
    assert request_headers["accept-encoding"] == "identity"


def test_callback_runs_only_after_successful_publish(tmp_path: Path) -> None:
    manager = DownloadManager()
    target = tmp_path / "tiny.gguf"
    target.write_bytes(b"OLD")
    observed = []

    def on_complete(path: Path) -> None:
        observed.append(path.read_bytes())

    job = manager.start(
        repo_id="org/model",
        filename="tiny.gguf",
        target=target,
        stream_factory=stream_factory(
            FakeResponse([b"NEW"], headers={"content-length": "3"})
        ),
        on_complete=on_complete,
    )
    final = wait_job(manager, job["job_id"])

    assert final is not None
    assert final["status"] == "complete"
    assert observed == [b"NEW"]
    assert target.read_bytes() == b"NEW"


@pytest.mark.parametrize(
    "headers,chunks",
    [
        ({"content-length": "8"}, [b"1234"]),
        ({"content-length": "3"}, [b"12345"]),
        ({"content-length": "8, 8"}, [b"12345678"]),
        ({"content-length": "-1"}, [b"x"]),
        ({"content-length": "abc"}, [b"x"]),
        ({"content-length": ""}, [b"x"]),
        ({"content-length": "0"}, []),
        ({}, []),
    ],
)
def test_rejects_bad_content_length_and_empty_downloads(
    tmp_path: Path, headers, chunks
) -> None:
    manager = DownloadManager()
    target = tmp_path / "tiny.gguf"
    target.write_bytes(b"OLD")
    callback_paths = []

    job = manager.start(
        repo_id="org/model",
        filename="tiny.gguf",
        target=target,
        stream_factory=stream_factory(FakeResponse(chunks, headers=headers)),
        on_complete=callback_paths.append,
    )
    final = wait_job(manager, job["job_id"])

    assert final is not None
    assert final["status"] == "error"
    assert final["error"]
    assert callback_paths == []
    assert target.read_bytes() == b"OLD"
    assert list(tmp_path.glob("*.part")) == []


def test_cap_is_checked_before_writes(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(hub, "DOWNLOAD_BATCH_BYTES", 5)
    monkeypatch.setattr(hub, "MAX_DOWNLOAD_BYTES", 8)
    manager = DownloadManager()
    target = tmp_path / "tiny.gguf"
    target.write_bytes(b"OLD")
    iterated = threading.Event()
    response = FakeResponse(
        [b"12345", b"6789"],
        headers={},
        iterated=iterated,
    )

    job = manager.start(
        repo_id="org/model",
        filename="tiny.gguf",
        target=target,
        stream_factory=stream_factory(response),
    )
    final = wait_job(manager, job["job_id"])

    assert final is not None
    assert final["status"] == "error"
    assert "maximum" in (final["error"] or "")
    assert final["bytes_downloaded"] == 5
    assert target.read_bytes() == b"OLD"
    assert list(tmp_path.glob("*.part")) == []
    assert iterated.is_set()


def test_declared_oversized_download_rejected_before_streaming(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(hub, "MAX_DOWNLOAD_BYTES", 8)
    manager = DownloadManager()
    target = tmp_path / "tiny.gguf"
    target.write_bytes(b"OLD")
    iterated = threading.Event()
    response = FakeResponse(
        [b"123456789"],
        headers={"content-length": "9"},
        iterated=iterated,
    )

    job = manager.start(
        repo_id="org/model",
        filename="tiny.gguf",
        target=target,
        stream_factory=stream_factory(response),
    )
    final = wait_job(manager, job["job_id"])

    assert final is not None
    assert final["status"] == "error"
    assert "maximum" in (final["error"] or "")
    assert not iterated.is_set()
    assert target.read_bytes() == b"OLD"
    assert list(tmp_path.glob("*.part")) == []


def test_accepted_cancel_during_stream_preserves_target_and_cleans_partial(
    tmp_path: Path,
) -> None:
    finished = threading.Event()

    class ObservedDownload(DownloadManager):
        def _run(self, *args):
            try:
                super()._run(*args)
            finally:
                finished.set()

    manager = ObservedDownload()
    target = tmp_path / "tiny.gguf"
    target.write_bytes(b"OLD")
    started = threading.Event()
    release = threading.Event()
    response = FakeResponse(
        [b"NEW"],
        headers={"content-length": "3"},
        started=started,
        release=release,
    )

    job = manager.start(
        repo_id="org/model",
        filename="tiny.gguf",
        target=target,
        stream_factory=stream_factory(response),
    )
    assert started.wait(timeout=2)
    cancelled = manager.cancel(job["job_id"])
    assert cancelled is not None
    assert cancelled["status"] == "cancelled"
    release.set()
    assert finished.wait(timeout=2)
    final = wait_job(manager, job["job_id"])

    assert final is not None
    assert final["status"] == "cancelled"
    assert final["error"] is None
    assert target.read_bytes() == b"OLD"
    assert list(tmp_path.glob("*.part")) == []


def test_late_cancel_after_publish_cannot_delete_target_or_mark_cancelled(
    tmp_path: Path,
) -> None:
    manager = DownloadManager()
    target = tmp_path / "tiny.gguf"
    target.write_bytes(b"OLD")
    callback_started = threading.Event()
    callback_release = threading.Event()

    def on_complete(path: Path) -> None:
        callback_started.set()
        assert callback_release.wait(timeout=2)

    job = manager.start(
        repo_id="org/model",
        filename="tiny.gguf",
        target=target,
        stream_factory=stream_factory(
            FakeResponse([b"NEW"], headers={"content-length": "3"})
        ),
        on_complete=on_complete,
    )
    assert callback_started.wait(timeout=2)
    assert target.read_bytes() == b"NEW"

    cancelled = manager.cancel(job["job_id"])
    assert cancelled is not None
    assert cancelled["status"] == "running"
    assert not cancelled["cancel_requested"]
    with pytest.raises(RuntimeError, match="already running"):
        manager.start(repo_id="org/model", filename=target.name, target=target,
                      stream_factory=stream_factory(FakeResponse([b"SECOND"])))
    callback_release.set()
    final = wait_job(manager, job["job_id"])

    assert final is not None
    assert final["status"] == "complete"
    assert target.read_bytes() == b"NEW"
    assert list(tmp_path.glob("*.part")) == []


def test_cancellation_and_replace_are_linearized(monkeypatch, tmp_path: Path) -> None:
    manager = DownloadManager()
    target = tmp_path / "tiny.gguf"
    target.write_bytes(b"OLD")
    replace_entered = threading.Event()
    allow_replace = threading.Event()
    real_replace = Path.replace

    def hooked_replace(self, destination):
        if Path(destination) == target and self.name.endswith(".part"):
            replace_entered.set()
            assert allow_replace.wait(timeout=2)
        return real_replace(self, destination)

    monkeypatch.setattr(Path, "replace", hooked_replace)

    job = manager.start(
        repo_id="org/model",
        filename="tiny.gguf",
        target=target,
        stream_factory=stream_factory(
            FakeResponse([b"NEW"], headers={"content-length": "3"})
        ),
    )
    assert replace_entered.wait(timeout=2)

    cancel_result = {}
    cancel_done = threading.Event()

    def do_cancel():
        cancel_result["job"] = manager.cancel(job["job_id"])
        cancel_done.set()

    cancel_thread = threading.Thread(target=do_cancel)
    cancel_thread.start()
    accepted_before_replace = cancel_done.wait(timeout=0.2)
    allow_replace.set()
    cancel_thread.join(timeout=2)
    final = wait_job(manager, job["job_id"])

    assert final is not None
    assert cancel_result["job"] is not None
    if accepted_before_replace:
        assert target.read_bytes() == b"OLD"
        assert final["status"] == "cancelled"
    else:
        assert target.read_bytes() == b"NEW"
        assert final["status"] == "complete"
        assert cancel_result["job"]["status"] in {"running", "complete"}
    assert list(tmp_path.glob("*.part")) == []


def test_index_failure_never_signals_completion(tmp_path):
    manager = DownloadManager()
    target = tmp_path / "tiny.gguf"
    observed = []

    def fail_index(path):
        observed.append(manager.snapshot(job_id)["status"])
        raise RuntimeError("index failed")

    ready = threading.Event()
    job = manager.start(repo_id="org/model", filename=target.name, target=target,
                        stream_factory=stream_factory(FakeResponse([b"NEW"], release=ready)),
                        on_complete=fail_index)
    job_id = job["job_id"]
    ready.set()
    final = wait_job(manager, job_id)
    assert observed == ["running"]
    assert final["status"] == "error" and "index failed" in final["error"]
    assert target.read_bytes() == b"NEW"


def test_unknown_length_rechecks_disk_before_each_chunk(tmp_path, monkeypatch):
    monkeypatch.setattr(hub, "DOWNLOAD_BATCH_BYTES", 4)
    manager = DownloadManager()
    target = tmp_path / "tiny.gguf"
    target.write_bytes(b"OLD")
    free = iter([8, 1])
    monkeypatch.setattr(hub, "disk_free_bytes", lambda path: next(free))
    job = manager.start(repo_id="org/model", filename=target.name, target=target,
                        stream_factory=stream_factory(FakeResponse([b"GGUF", b"data"])))
    final = wait_job(manager, job["job_id"])
    assert final["status"] == "error" and "disk space" in final["error"]
    assert final["bytes_downloaded"] == 4
    assert target.read_bytes() == b"OLD" and not list(tmp_path.glob("*.part"))


def test_cancel_observed_between_small_http_reads(tmp_path: Path) -> None:
    from contextlib import closing, contextmanager

    manager = DownloadManager()
    ready = threading.Event()
    overread = threading.Event()

    def trickle():
        assert ready.wait(3)
        manager.cancel(job["job_id"])
        yield b"x"
        overread.set()
        yield b"y"

    @contextmanager
    def stream(*args, **kwargs):
        with closing(hub.httpx.Response(200, content=trickle())) as response:
            yield response

    job = manager.start(repo_id="org/model", filename="tiny.gguf",
                        target=tmp_path / "tiny.gguf", stream_factory=stream)
    worker = manager._threads[job["job_id"]]
    ready.set()
    worker.join(3)
    assert not worker.is_alive()
    assert manager.snapshot(job["job_id"])["status"] == "cancelled"
    assert not overread.is_set()
    assert not list(tmp_path.glob("tiny.gguf*"))


def test_small_frames_are_batched_and_large_frames_split(tmp_path, monkeypatch):
    manager = DownloadManager()
    target = tmp_path / "tiny.gguf"
    writes = []
    write = manager._write_chunk

    def record(job_id, handle, chunk):
        writes.append(len(chunk))
        write(job_id, handle, chunk)

    monkeypatch.setattr(manager, "_write_chunk", record)
    frames = [b"x" * 1024] * 1024 + [b"y" * (1024 * 1024 + 3)]
    job = manager.start(repo_id="org/model", filename=target.name, target=target,
                        stream_factory=stream_factory(FakeResponse(frames)))
    assert wait_job(manager, job["job_id"])["status"] == "complete"
    assert writes == [1024 * 1024, 1024 * 1024, 3]
    assert target.read_bytes() == b"".join(frames)
