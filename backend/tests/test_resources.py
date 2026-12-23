from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app
from app.resources import migrate_legacy_db, prepare_database


def test_prepare_database_honors_explicit_path(tmp_path: Path) -> None:
    db_path = tmp_path / "explicit.db"
    resolved = prepare_database(db_path)
    assert resolved == db_path


def test_migrate_legacy_db_copies_when_destination_missing(tmp_path: Path, monkeypatch) -> None:
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    legacy = legacy_dir / "model-freedom.db"
    legacy.write_bytes(b"legacy-db")
    destination = tmp_path / "user" / "model-freedom.db"

    monkeypatch.setattr("app.resources.repo_data_dir", lambda: legacy_dir)
    copied = migrate_legacy_db(destination)

    assert copied is True
    assert destination.read_bytes() == b"legacy-db"
    assert legacy.read_bytes() == b"legacy-db"


def test_health_reports_setup_and_runtime_fields(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path / "model-freedom.db", serve_frontend=False))
    data = client.get("/api/health").json()
    assert data["status"] == "ok"
    assert "llama_server" in data
    assert "gpu" in data
    assert data["scan_roots"] == []
    assert data["model_count"] == 0
    assert data["setup_complete"] is False


def test_register_model_adds_parent_scan_root(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path / "model-freedom.db", serve_frontend=False))
    models_dir = tmp_path / "picked"
    models_dir.mkdir()
    model_path = models_dir / "heretic-base.gguf"
    model_path.write_bytes(b"GGUF" + b"\x00" * 32)

    response = client.post("/api/models/register", json={"path": str(model_path)})
    assert response.status_code == 200
    payload = response.json()
    assert payload["model"]["name"] == "heretic-base.gguf"
    assert str(models_dir.resolve()) in payload["roots"]
