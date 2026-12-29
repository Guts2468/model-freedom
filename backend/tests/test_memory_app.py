"""In-memory database mode: persistence, isolation, sidecars, and cleanup."""

from __future__ import annotations

import struct
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import main as main_module
from app import resources
from app.main import create_app
from app.resources import DB_FILENAME


@pytest.fixture(autouse=True)
def isolated_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep any accidental relative-path writes out of the repository."""
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    return cwd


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


def memory_root(app) -> Path:
    return Path(app.state.database_path).parent


def profile_payload(name: str = "Memory profile") -> dict:
    return {"name": name, "model_path": "/models/ephemeral.gguf"}


@pytest.mark.parametrize("argument", [":memory:", Path(":memory:")])
def test_explicit_memory_wins_and_uses_temp_sidecars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, argument: str | Path
) -> None:
    disk_from_env = tmp_path / "env-disk.db"
    monkeypatch.setenv("MODEL_FREEDOM_DB", str(disk_from_env))

    app = create_app(argument, serve_frontend=False)
    root = memory_root(app)

    with TestClient(app) as client:
        assert app.state.store.path == Path(":memory:")
        assert app.state.database_path == root / DB_FILENAME
        assert root.is_dir()
        assert root != Path.cwd() and Path.cwd() not in root.parents
        assert not Path(app.state.database_path).exists()
        assert app.state.skills_dir == root / "skills"
        assert app.state.inference.log_dir == root / "logs"
        assert not disk_from_env.exists()
        assert client.get("/api/health").status_code == 200

    assert not root.exists()


def test_env_memory_selects_memory_store(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL_FREEDOM_DB", ":memory:")

    app = create_app(serve_frontend=False)
    root = memory_root(app)

    with TestClient(app) as client:
        assert app.state.store.path == Path(":memory:")
        assert app.state.database_path == root / DB_FILENAME
        assert not Path(app.state.database_path).exists()
        assert not (Path.cwd() / ":memory:").exists()
        client.post("/api/settings", json={"setup_complete": True})
        assert client.get("/api/settings").json()["setup_complete"] is True

    assert not root.exists()


def test_explicit_disk_path_wins_over_env_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MODEL_FREEDOM_DB", ":memory:")
    disk = tmp_path / "explicit.db"

    app = create_app(disk, serve_frontend=False)
    assert app.state.database_path == disk
    with TestClient(app) as client:
        client.post("/api/settings", json={"setup_complete": True})
        assert disk.exists()

    reopened = create_app(disk, serve_frontend=False)
    with TestClient(reopened) as client:
        assert client.get("/api/settings").json()["setup_complete"] is True
    assert disk.exists()


def test_memory_store_persists_across_api_requests() -> None:
    app = create_app(":memory:", serve_frontend=False)

    with TestClient(app) as client:
        created = client.post("/api/profiles", json=profile_payload())
        assert created.status_code == 201
        profile_id = created.json()["id"]

        listed = client.get("/api/profiles").json()
        assert [item["id"] for item in listed] == [profile_id]

        patched = client.patch(
            f"/api/profiles/{profile_id}", json={"description": "kept in memory"}
        )
        assert patched.status_code == 200
        fetched = client.get(f"/api/profiles/{profile_id}").json()
        assert fetched["name"] == "Memory profile"
        assert fetched["description"] == "kept in memory"


def test_memory_apps_are_isolated_and_clean_up_independently() -> None:
    first = create_app(":memory:", serve_frontend=False)
    second = create_app(Path(":memory:"), serve_frontend=False)
    first_root = memory_root(first)
    second_root = memory_root(second)
    assert first_root != second_root

    with TestClient(first) as one:
        assert one.post("/api/profiles", json=profile_payload("First")).status_code == 201
        assert one.post("/api/settings", json={"setup_complete": True}).status_code == 200

        with TestClient(second) as two:
            assert two.get("/api/profiles").json() == []
            assert two.get("/api/settings").json()["setup_complete"] is False

        assert first_root.is_dir()
        assert not second_root.exists()
        assert [item["name"] for item in one.get("/api/profiles").json()] == ["First"]

    assert not first_root.exists()


def test_memory_discovery_uses_only_managed_models_dir(tmp_path: Path) -> None:
    home = Path.home()
    home_models = home / "models"
    home_models.mkdir(parents=True, exist_ok=True)
    write_gguf(home_models / "home-model.gguf")
    hf_hub = home / ".cache" / "huggingface" / "hub"
    hf_hub.mkdir(parents=True, exist_ok=True)
    write_gguf(hf_hub / "hub-model.gguf")
    repo_models = resources.repo_data_dir() / "models"
    repo_models.mkdir(parents=True, exist_ok=True)
    write_gguf(repo_models / "repo-model.gguf")

    app = create_app(":memory:", serve_frontend=False)
    root = memory_root(app)
    managed = str((root / "models").resolve())

    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["auto_model_dirs"] == [managed]
        assert health["managed_models_dir"] == managed
        assert client.get("/api/models").json() == []

        scanned = client.post("/api/scan")
        assert scanned.status_code == 200
        assert client.get("/api/health").json()["auto_model_dirs"] == [managed]
        assert client.get("/api/models").json() == []

    assert not root.exists()


def test_memory_mode_writes_nothing_to_cwd(isolated_cwd: Path) -> None:
    before = sorted(isolated_cwd.rglob("*"))
    app = create_app(":memory:", serve_frontend=False)
    root = memory_root(app)

    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/settings").status_code == 200
        assert client.get("/api/skills").status_code == 200
        assert client.post("/api/chats", json={"title": "Ephemeral"}).status_code == 201
        assert not (isolated_cwd / ":memory:").exists()
        assert not Path(app.state.database_path).exists()
        assert root.is_dir() and isolated_cwd not in root.parents

    assert sorted(isolated_cwd.rglob("*")) == before
    assert not root.exists()


def test_memory_shutdown_closes_store_and_removes_temp_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(":memory:", serve_frontend=False)
    root = memory_root(app)
    store = app.state.store
    close_calls: list[int] = []

    with TestClient(app) as client:
        original_close = getattr(store, "close", None)
        assert callable(original_close), "in-memory Store must provide close()"

        def tracked_close() -> None:
            close_calls.append(1)
            original_close()

        monkeypatch.setattr(store, "close", tracked_close)
        assert client.get("/api/health").status_code == 200
        assert root.is_dir()

    assert close_calls == [1]
    assert not root.exists()


def test_memory_cleanup_runs_when_inference_shutdown_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(":memory:", serve_frontend=False)
    root = memory_root(app)
    store = app.state.store
    close_calls: list[int] = []
    original_close = getattr(store, "close", None)
    if callable(original_close):
        def tracked_close() -> None:
            close_calls.append(1)
            original_close()

        monkeypatch.setattr(store, "close", tracked_close)

    downloads = app.state.downloads
    shutdown_downloads = downloads.shutdown

    def drain_downloads():
        assert root.is_dir() and not close_calls
        shutdown_downloads()

    monkeypatch.setattr(downloads, "shutdown", drain_downloads)

    def broken_shutdown(timeout: float | None = None) -> None:
        raise RuntimeError("shutdown boom")

    with pytest.raises(RuntimeError, match="shutdown boom"):
        with TestClient(app) as client:
            assert client.get("/api/health").status_code == 200
            assert root.is_dir()
            monkeypatch.setattr(app.state.inference, "shutdown", broken_shutdown)

    assert not root.exists()
    with pytest.raises(RuntimeError, match="shutting down"):
        downloads.start(repo_id="org/model", filename="test.gguf", target=root / "test.gguf",
                        stream_factory=lambda *args, **kwargs: pytest.fail("unexpected download"))
    if callable(original_close):
        assert close_calls == [1]


def test_memory_cleanup_runs_when_lifespan_body_raises() -> None:
    app = create_app(":memory:", serve_frontend=False)
    root = memory_root(app)

    with pytest.raises(RuntimeError, match="body boom"):
        with TestClient(app):
            raise RuntimeError("body boom")

    assert not root.exists()


def test_memory_cleanup_when_app_construction_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_roots: list[Path] = []
    real_temporary_directory = tempfile.TemporaryDirectory

    def tracking_temporary_directory(*args, **kwargs):
        directory = real_temporary_directory(*args, **kwargs)
        created_roots.append(Path(directory.name))
        return directory

    def boom(*args, **kwargs):
        raise RuntimeError("seed boom")

    monkeypatch.setattr(main_module.tempfile, "TemporaryDirectory", tracking_temporary_directory)
    monkeypatch.setattr(main_module, "seed_builtin_skills", boom)

    with pytest.raises(RuntimeError, match="seed boom"):
        create_app(":memory:", serve_frontend=False)

    assert len(created_roots) == 1
    assert not created_roots[0].exists()
