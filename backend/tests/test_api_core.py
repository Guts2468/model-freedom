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



def test_register_folder_resolves_single_gguf_and_skips_helpers(tmp_path: Path) -> None:
    folder = tmp_path / "ModelDir"
    folder.mkdir()
    (folder / "model-Q5_K_M.gguf").write_bytes(b"gguf-data")
    (folder / "mmproj-model-f16.gguf").write_bytes(b"proj")
    (folder / "lora-adapter.gguf").write_bytes(b"lora")
    client = make_client(tmp_path)

    response = client.post("/api/models/register", json={"path": str(folder)})

    assert response.status_code == 200
    assert response.json()["model"]["name"] == "model-Q5_K_M.gguf"


def test_register_folder_accepts_split_gguf_first_shard(tmp_path: Path) -> None:
    folder = tmp_path / "Split"
    folder.mkdir()
    (folder / "big-00001-of-00002.gguf").write_bytes(b"a")
    (folder / "big-00002-of-00002.gguf").write_bytes(b"b")
    client = make_client(tmp_path)

    response = client.post("/api/models/register", json={"path": str(folder)})

    assert response.status_code == 200
    assert response.json()["model"]["name"] == "big-00001-of-00002.gguf"


def test_register_folder_rejects_multiple_models(tmp_path: Path) -> None:
    folder = tmp_path / "Two"
    folder.mkdir()
    (folder / "a.gguf").write_bytes(b"a")
    (folder / "b.gguf").write_bytes(b"b")
    client = make_client(tmp_path)

    response = client.post("/api/models/register", json={"path": str(folder)})

    assert response.status_code == 422
    assert "2 GGUF models" in response.json()["detail"]


def test_register_folder_explains_safetensors_needs_conversion(tmp_path: Path) -> None:
    folder = tmp_path / "HF"
    folder.mkdir()
    write_safetensors(folder / "model-00001-of-00002.safetensors")
    (folder / "config.json").write_text("{}")
    client = make_client(tmp_path)

    response = client.post("/api/models/register", json={"path": str(folder)})

    assert response.status_code == 422
    assert "GGUF" in response.json()["detail"]


def test_models_list_annotates_fit_and_existence(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("app.routers.core.device_status", lambda: {
        "vram": {"available": True, "free_bytes": 0, "total_bytes": 2**30},
    })
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    write_safetensors(models_dir / "tiny.safetensors")
    client = make_client(tmp_path)
    client.post("/api/scan-roots", json={"path": str(models_dir)})
    client.post("/api/scan")

    models = client.get("/api/models").json()

    assert len(models) == 1
    assert models[0]["exists"] is True
    assert models[0]["fit"] == "too-large"


def test_scan_prunes_missing_model_records(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    model = models_dir / "gone.safetensors"
    write_safetensors(model)
    client = make_client(tmp_path)
    client.post("/api/scan-roots", json={"path": str(models_dir)})
    client.post("/api/scan")
    model.unlink()

    scanned = client.post("/api/scan")

    assert scanned.status_code == 200
    assert scanned.json()["removed"] == 1
    assert client.get("/api/models").json() == []


def test_load_rejects_safetensors_for_llama_server(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    model = models_dir / "tiny.safetensors"
    write_safetensors(model)
    client = make_client(tmp_path)

    response = client.post(
        "/api/inference/load",
        json={"model_path": str(model), "backend": "llama_server", "port": 18099},
    )

    assert response.status_code == 400
    assert "GGUF" in response.json()["detail"]
