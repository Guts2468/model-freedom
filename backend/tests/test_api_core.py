import json
import struct
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app


def write_safetensors(path: Path) -> None:
    payload = {"format": "pt", "metadata": {"architecture": "llama"}}
    encoded = json.dumps(payload).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"weights")


def make_client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(tmp_path / "model-freedom.db", serve_frontend=False))


def test_health_reports_local_mode(tmp_path: Path) -> None:
    client = make_client(tmp_path)

    response = client.get("/api/health")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["local_only"] is True
    assert data["database"] == "ok"


def test_settings_default_to_local_and_opt_in_disabled(tmp_path: Path) -> None:
    client = make_client(tmp_path)

    settings = client.get("/api/settings").json()
    assert settings["hf_opt_in"] is False
    assert settings["file_tools_enabled"] is False

    response = client.post("/api/settings", json={"file_tools_enabled": True})
    assert response.status_code == 200
    assert client.get("/api/settings").json()["file_tools_enabled"] is True


def test_scan_endpoint_indexes_models_and_delete_removes_one(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    models_dir = tmp_path / "models"
    models_dir.mkdir(exist_ok=True)
    write_safetensors(models_dir / "tiny.safetensors")

    added = client.post("/api/scan-roots", json={"path": str(models_dir)})
    assert added.status_code == 200
    assert added.json()["roots"] == [str(models_dir)]

    scanned = client.post("/api/scan")
    assert scanned.status_code == 200
    assert scanned.json()["found"] == 1

    models = client.get("/api/models").json()
    assert len(models) == 1
    assert models[0]["name"] == "tiny.safetensors"
    assert models[0]["metadata"]["architecture"] == "llama"

    path = models[0]["path"]
    deleted = client.request("DELETE", "/api/models", json={"path": path})
    assert deleted.status_code == 200
    assert client.get("/api/models").json() == []
    assert (models_dir / "tiny.safetensors").exists()
