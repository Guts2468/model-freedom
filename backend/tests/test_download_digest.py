import hashlib
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.hub import DownloadManager
from app.main import create_app


class FakeResponse:
    status_code = 200

    def __init__(self, chunks, *, headers=None):
        self._chunks = list(chunks)
        self.headers = {} if headers is None else headers

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return None

    def iter_bytes(self, chunk_size: int = 1024 * 1024):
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


def test_matching_expected_sha256_marks_job_verified(tmp_path: Path) -> None:
    manager = DownloadManager()
    target = tmp_path / "tiny.gguf"
    target.write_bytes(b"OLD")
    payload = b"abcde"
    digest = hashlib.sha256(payload).hexdigest()
    callback_paths = []

    job = manager.start(
        repo_id="org/model",
        filename="tiny.gguf",
        target=target,
        expected_sha256=digest.upper(),
        stream_factory=stream_factory(
            FakeResponse([b"abc", b"de"], headers={"content-length": "5"})
        ),
        on_complete=callback_paths.append,
    )
    final = wait_job(manager, job["job_id"])

    assert final is not None
    assert final["status"] == "complete"
    assert final["sha256"] == digest
    assert final["checksum_verified"] is True
    assert target.read_bytes() == payload
    assert callback_paths == [target]
    assert list(tmp_path.glob("*.part")) == []
    assert manager._reservations == {}


def test_absent_expected_sha256_still_reports_actual_digest(tmp_path: Path) -> None:
    manager = DownloadManager()
    target = tmp_path / "tiny.gguf"
    payload = b"abcde"
    digest = hashlib.sha256(payload).hexdigest()

    job = manager.start(
        repo_id="org/model",
        filename="tiny.gguf",
        target=target,
        stream_factory=stream_factory(
            FakeResponse([b"abc", b"de"], headers={"content-length": "5"})
        ),
    )
    final = wait_job(manager, job["job_id"])

    assert final is not None
    assert final["status"] == "complete"
    assert final["sha256"] == digest
    assert final["checksum_verified"] is False
    assert target.read_bytes() == payload
    assert list(tmp_path.glob("*.part")) == []


def test_mismatched_expected_sha256_preserves_target_and_cleans_partial(
    tmp_path: Path,
) -> None:
    manager = DownloadManager()
    target = tmp_path / "tiny.gguf"
    target.write_bytes(b"OLD")
    callback_paths = []
    expected = hashlib.sha256(b"something else").hexdigest()

    job = manager.start(
        repo_id="org/model",
        filename="tiny.gguf",
        target=target,
        expected_sha256=expected,
        stream_factory=stream_factory(
            FakeResponse([b"NEW"], headers={"content-length": "3"})
        ),
        on_complete=callback_paths.append,
    )
    final = wait_job(manager, job["job_id"])

    assert final is not None
    assert final["status"] == "error"
    assert final["error"]
    assert "sha-256" in final["error"].lower() or "checksum" in final["error"].lower()
    assert final["sha256"] is None
    assert final["checksum_verified"] is False
    assert target.read_bytes() == b"OLD"
    assert callback_paths == []
    assert list(tmp_path.glob("*.part")) == []
    assert manager._reservations == {}
    assert manager._writing == set()
    assert manager._indexing == set()


def test_mismatched_expected_sha256_removes_new_target_and_partial(
    tmp_path: Path,
) -> None:
    manager = DownloadManager()
    target = tmp_path / "tiny.gguf"
    expected = hashlib.sha256(b"different").hexdigest()

    job = manager.start(
        repo_id="org/model",
        filename="tiny.gguf",
        target=target,
        expected_sha256=expected,
        stream_factory=stream_factory(
            FakeResponse([b"NEW"], headers={"content-length": "3"})
        ),
    )
    final = wait_job(manager, job["job_id"])

    assert final is not None
    assert final["status"] == "error"
    assert not target.exists()
    assert list(tmp_path.glob("*.part")) == []
    assert manager._reservations == {}


@pytest.mark.parametrize(
    "value",
    [
        "",
        "a" * 63,
        "a" * 65,
        "g" * 64,
        " " * 64,
        "a" * 64 + "\n",
        "\u00e9" * 64,
        "0x" + "a" * 62,
        123,
        True,
        [],
        {},
    ],
)
def test_download_endpoint_rejects_invalid_expected_sha256(
    tmp_path: Path, value
) -> None:
    client = TestClient(create_app(tmp_path / "model-freedom.db", serve_frontend=False))
    client.post("/api/settings", json={"hf_opt_in": True})

    response = client.post(
        "/api/hub/download",
        json={
            "repo_id": "org/model",
            "filename": "tiny.gguf",
            "expected_sha256": value,
        },
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "extra,verified",
    [
        ({}, False),
        ({"expected_sha256": None}, False),
        ({"expected_sha256": hashlib.sha256(b"GGUFdata").hexdigest().upper()}, True),
    ],
)
def test_download_endpoint_accepts_absent_null_or_matching_digest(
    monkeypatch, tmp_path: Path, extra, verified
) -> None:
    client = TestClient(create_app(tmp_path / "model-freedom.db", serve_frontend=False))
    client.post("/api/settings", json={"hf_opt_in": True})
    monkeypatch.setattr(
        "app.hub.httpx.stream",
        lambda *args, **kwargs: FakeResponse(
            [b"GGUF", b"data"], headers={"content-length": "8"}
        ),
    )

    started = client.post(
        "/api/hub/download/verified" if verified else "/api/hub/download",
        json={
            "repo_id": "org/model",
            "filename": "tiny.gguf",
            **extra,
        },
    )

    assert started.status_code == 200
    job_id = started.json()["job_id"]
    status = started.json()
    for _ in range(40):
        status = client.get(f"/api/hub/downloads/{job_id}").json()
        if status["status"] in {"complete", "error"}:
            break
        time.sleep(0.05)
    assert status["status"] == "complete"
    assert status["sha256"] == hashlib.sha256(b"GGUFdata").hexdigest()
    assert status["checksum_verified"] is verified


@pytest.mark.parametrize("extra", [{}, {"expected_sha256": None}, {"expected_sha256": "bad"}])
def test_verified_route_requires_digest(tmp_path, extra):
    client = TestClient(create_app(tmp_path / "test.db", serve_frontend=False))
    response = client.post("/api/hub/download/verified", json={
        "repo_id": "org/test", "filename": "tiny.gguf", **extra,
    })
    assert response.status_code == 422


def test_download_endpoint_mismatch_keeps_previous_file(monkeypatch, tmp_path):
    from app.routers.core import managed_models_dir

    database = tmp_path / "model-freedom.db"
    client = TestClient(create_app(database, serve_frontend=False))
    client.post("/api/settings", json={"hf_opt_in": True})
    target = managed_models_dir(database) / "tiny.gguf"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"original")
    monkeypatch.setattr("app.hub.httpx.stream", lambda *a, **kw: FakeResponse([b"re", b"placement"]))
    response = client.post("/api/hub/download/verified", json={
        "repo_id": "org/test", "filename": target.name, "expected_sha256": "0" * 64,
    })
    assert response.status_code == 200
    job = wait_job(client.app.state.downloads, response.json()["job_id"])
    assert job["status"] == "error" and "mismatch" in job["error"]
    assert target.read_bytes() == b"original"
    assert list(target.parent.iterdir()) == [target]


def test_verified_load_binds_job_and_rejects_replaced_file(tmp_path, monkeypatch):
    app = create_app(tmp_path / "test.db", serve_frontend=False)
    client = TestClient(app)
    target = tmp_path / "tiny.gguf"
    app.state.store.add_scan_root(str(tmp_path))
    downloads = app.state.downloads
    calls = []

    class Provider:
        def start(self, profile):
            snapshot = Path(profile["base_model"])
            assert snapshot != target
            target.write_bytes(b"external replacement")
            calls.append(snapshot.read_bytes())
            with pytest.raises(RuntimeError, match="reserved"):
                downloads.start(repo_id="org/race", filename=target.name, target=target)

        def health(self):
            return {"ok": True}

        def stop(self):
            pass

    monkeypatch.setattr(app.state.inference, "_make_provider", lambda backend: Provider())

    def publish(repo, data, verified=True):
        job = downloads.start(
            repo_id=repo, filename=target.name, target=target,
            expected_sha256=hashlib.sha256(data).hexdigest() if verified else None,
            stream_factory=stream_factory(FakeResponse([data])),
        )
        assert wait_job(downloads, job["job_id"])["status"] == "complete"
        return {"job_id": job["job_id"]}

    endpoint = "/api/inference/load/verified"
    first = publish("org/first", b"first")
    assert client.post(endpoint, json=first).status_code == 200
    assert calls == [b"first"]
    second = publish("org/second", b"other")
    assert client.post(endpoint, json=first).status_code == 409
    assert client.post(endpoint, json=second).status_code == 200
    unchecked = publish("org/third", b"third", verified=False)
    assert client.post(endpoint, json=unchecked).status_code == 409
    assert client.post(endpoint, json={"job_id": "missing"}).status_code == 409
    assert calls == [b"first", b"other"]
    digest = hashlib.sha256(b"other").hexdigest()
    status = client.get("/api/inference/status").json()
    assert status["verified_sha256"] == digest
    assert status["verified_size_bytes"] == 5
    monkeypatch.setattr(app.state.inference, "stream", lambda *a, **kw: iter(["Hello"]))
    assert client.post("/api/evals/bench", json={"prompt": "Hi"}).status_code == 200
    report = client.post("/api/evals/export").json()["markdown"]
    assert digest in report and "model_size_bytes: 5" in report
    assert client.get("/api/evals/refusals?limit=1").json()["model_hash"] == f"sha256-{digest}"
    target = tmp_path / "family-00001-of-00002.gguf"
    shard = publish("org/split", b"shard")
    assert client.post(endpoint, json=shard).status_code == 409
    assert client.get("/api/inference/status").json()["verified_sha256"] == digest
    assert client.post("/api/inference/unload").json()["verified_sha256"] is None


@pytest.mark.parametrize("valid", [False, True])
def test_download_reports_exact_file_index_result(tmp_path, monkeypatch, valid):
    import struct

    app = create_app(tmp_path / "test.db", serve_frontend=False)
    client = TestClient(app)
    assert client.get("/api/hub/space").status_code == 403
    client.post("/api/settings", json={"hf_opt_in": True})
    header = b"GGUF" + struct.pack("<IQQ", 3, 0, 0)
    models = tmp_path / "models"
    (models / "sibling.gguf").write_bytes(header)
    monkeypatch.setattr("app.hub.httpx.stream", lambda *a, **kw: FakeResponse(
        [header if valid else b"invalid header"]))
    job = client.post("/api/hub/download", json={
        "repo_id": "org/model", "filename": "target.gguf",
    }).json()
    result = wait_job(app.state.downloads, job["job_id"])
    assert result["status"] == "complete" and result["indexed"] is valid
    assert (models / "target.gguf").exists()
    names = {item["name"] for item in app.state.store.list_models()}
    assert ("target.gguf" in names) is valid
    assert "sibling.gguf" not in names
    monkeypatch.setattr("app.routers.core.disk_free_bytes", lambda directory: 90)
    assert client.get("/api/hub/space").json() == {
        "managed_free_bytes": 90, "managed_available_bytes": 90,
    }
