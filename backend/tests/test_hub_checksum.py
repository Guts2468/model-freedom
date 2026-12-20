import hashlib
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app


def make_client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(tmp_path / "model-freedom.db", serve_frontend=False))


def test_hub_search_requires_opt_in(tmp_path: Path) -> None:
    client = make_client(tmp_path)

    blocked = client.get("/api/hub/search", params={"query": "tiny llama"})
    assert blocked.status_code == 403


class FakeResponse:
    status_code = 200

    @staticmethod
    def json():
        return [{"id": "org/model", "downloads": 10}]


def test_hub_search_returns_ids_only_after_opt_in(monkeypatch, tmp_path: Path) -> None:
    client = make_client(tmp_path)
    client.post("/api/settings", json={"hf_opt_in": True})

    from app.routers import core

    monkeypatch.setattr(core.httpx, "get", lambda *args, **kwargs: FakeResponse())
    response = client.get("/api/hub/search", params={"query": "tiny llama"})

    assert response.status_code == 200
    assert response.json()["models"][0]["id"] == "org/model"


def test_checksum_endpoint_computes_sha256(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    client.post("/api/scan-roots", json={"path": str(tmp_path)})
    model = tmp_path / "tiny.gguf"
    model.write_bytes(b"abc")

    response = client.post("/api/models/verify", json={"path": str(model)})

    assert response.status_code == 200
    assert response.json()["sha256"] == hashlib.sha256(b"abc").hexdigest()
