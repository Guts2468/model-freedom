import struct
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app


def write_gguf(path: Path) -> None:
    key = "general.architecture"
    value = "llama"
    header = bytearray()
    header += b"GGUF"
    header += struct.pack("<I", 3)
    header += struct.pack("<Q", 1)
    header += struct.pack("<Q", 1)
    header += struct.pack("<Q", len(key) + 1) + key.encode() + b"\x00"
    header += struct.pack("<I", 8)
    header += struct.pack("<Q", len(value) + 1) + value.encode() + b"\x00"
    path.write_bytes(header)


def test_auto_discovery_indexes_home_models_without_scan_roots(tmp_path: Path) -> None:
    home_models = Path.home() / "models"
    home_models.mkdir()
    write_gguf(home_models / "local-Q4_K_M.gguf")

    client = TestClient(create_app(tmp_path / "model-freedom.db", serve_frontend=False))
    health = client.get("/api/health").json()
    models = client.get("/api/models").json()

    assert health["scan_roots"] == []
    assert str(home_models) in health["auto_model_dirs"]
    assert any(item["name"] == "local-Q4_K_M.gguf" for item in models)
    discovered = next(item for item in models if item["name"] == "local-Q4_K_M.gguf")
    assert discovered["metadata"]["quantization"] == "Q4_K_M"


def test_auto_discovery_does_not_grant_file_tool_access(tmp_path: Path) -> None:
    home_models = Path.home() / "models"
    home_models.mkdir()
    model_path = home_models / "secret.gguf"
    write_gguf(model_path)

    client = TestClient(create_app(tmp_path / "model-freedom.db", serve_frontend=False))
    client.post("/api/settings", json={"file_tools_enabled": True})
    listed = client.get("/api/files", params={"path": str(home_models)})
    assert listed.status_code == 400
    assert client.get("/api/scan-roots").json()["roots"] == []
