import time
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app


def make_client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(tmp_path / "model-freedom.db", serve_frontend=False))


class FakeHFResponse:
    status_code = 200

    def json(self):
        return {
            "id": "org/model",
            "siblings": [
                {"rfilename": "tiny-Q4_K_M.gguf", "size": 2048},
                {"rfilename": "notes.txt", "size": 10},
            ],
        }


class FakeStreamResponse:
    status_code = 200
    headers = {"content-length": "8"}

    def __init__(self, chunks: list[bytes], gate=None) -> None:
        self._chunks = chunks
        self._gate = gate

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def iter_bytes(self, chunk_size: int = 1024):
        if self._gate is not None:
            self._gate["started"].set()
            self._gate["release"].wait(timeout=2)
        for chunk in self._chunks:
            yield chunk


def test_hub_endpoints_require_opt_in(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    assert client.get("/api/hub/search", params={"query": "tiny"}).status_code == 403
    assert client.get("/api/hub/repo/org/model/variants").status_code == 403
    blocked = client.post(
        "/api/hub/download",
        json={"repo_id": "org/model", "filename": "tiny-Q4_K_M.gguf"},
    )
    assert blocked.status_code == 403


def test_hub_variants_reject_invalid_repo_id(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    client.post("/api/settings", json={"hf_opt_in": True})
    response = client.get("/api/hub/repo/not--a-repo/variants")
    assert response.status_code == 400


def test_hub_variants_parse_mocked_hf_payload(monkeypatch, tmp_path: Path) -> None:
    client = make_client(tmp_path)
    client.post("/api/settings", json={"hf_opt_in": True})
    monkeypatch.setattr("app.hub.httpx.get", lambda *args, **kwargs: FakeHFResponse())

    monkeypatch.setattr("app.hub.device_status", lambda: {
        "vram": {"available": True, "free_bytes": None, "total_bytes": 2**30},
        "ram": {"available_bytes": 2**30},
    })
    response = client.get("/api/hub/repo/org/model/variants")
    assert response.status_code == 200
    variants = response.json()["variants"]
    assert len(variants) == 1
    assert variants[0]["filename"] == "tiny-Q4_K_M.gguf"
    assert variants[0]["quantization"] == "Q4_K_M"
    assert variants[0]["fit"] == "unknown"


def test_recommended_catalog_does_not_require_opt_in(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    response = client.get("/api/hub/recommended")
    assert response.status_code == 200
    models = response.json()["models"]
    assert models
    assert "repo_id" in models[0]


def test_download_job_transitions_to_complete(monkeypatch, tmp_path: Path) -> None:
    client = make_client(tmp_path)
    client.post("/api/settings", json={"hf_opt_in": True})

    def fake_stream(*args, **kwargs):
        return FakeStreamResponse([b"GGUF", b"data"])

    monkeypatch.setattr("app.hub.httpx.stream", fake_stream)
    started = client.post(
        "/api/hub/download",
        json={"repo_id": "org/model", "filename": "tiny-Q4_K_M.gguf"},
    )
    assert started.status_code == 200
    job_id = started.json()["job_id"]
    assert started.json()["status"] in {"queued", "running", "complete"}

    status = started.json()
    for _ in range(40):
        status = client.get(f"/api/hub/downloads/{job_id}").json()
        if status["status"] in {"complete", "error"}:
            break
        time.sleep(0.05)
    assert status["status"] == "complete"
    assert status["bytes_downloaded"] == 8
    managed = Path(client.get("/api/health").json()["managed_models_dir"])
    assert (managed / "tiny-Q4_K_M.gguf").is_file()
    assert not (managed / "tiny-Q4_K_M.gguf.part").exists()


def test_download_job_can_be_cancelled(monkeypatch, tmp_path: Path) -> None:
    import threading

    client = make_client(tmp_path)
    client.post("/api/settings", json={"hf_opt_in": True})
    gate = {"started": threading.Event(), "release": threading.Event()}

    def fake_stream(*args, **kwargs):
        return FakeStreamResponse([b"GGUFDATA"], gate=gate)

    monkeypatch.setattr("app.hub.httpx.stream", fake_stream)
    started = client.post(
        "/api/hub/download",
        json={"repo_id": "org/model", "filename": "tiny-Q4_K_M.gguf"},
    )
    job_id = started.json()["job_id"]
    assert gate["started"].wait(timeout=2)
    cancelled = client.post(f"/api/hub/downloads/{job_id}/cancel")
    assert cancelled.status_code == 200
    gate["release"].set()
    status = cancelled.json()
    for _ in range(40):
        status = client.get(f"/api/hub/downloads/{job_id}").json()
        if status["status"] in {"cancelled", "complete", "error"}:
            break
        time.sleep(0.05)
    assert status["status"] == "cancelled"


def test_health_includes_ram_fields(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    data = client.get("/api/health").json()
    assert "ram" in data
    assert "total_bytes" in data["ram"]
    assert "vram" in data
    device = client.get("/api/device").json()
    assert "ram" in device
