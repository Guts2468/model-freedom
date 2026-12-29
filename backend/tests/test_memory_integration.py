"""Exercise isolated database sessions through the same API and FTS paths as the desktop."""
import os
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.retrieval import _search_messages, ensure_indexed


def test_memory_scan_never_reintroduces_host_roots(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    host = Path.home() / "models"
    host.mkdir(exist_ok=True)
    header = b"GGUF" + struct.pack("<IQQ", 3, 0, 0)
    (host / "outside.gguf").write_bytes(header)
    app = create_app(":memory:", serve_frontend=False)
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        managed = Path(health["managed_models_dir"])
        assert health["database_path"] == ":memory:"
        assert managed.parent != tmp_path
        assert app.state.store.list_models() == []
        (managed / "inside.gguf").write_bytes(header)
        app.state.store.add_scan_root(str(managed / ".." / managed.name))
        result = client.post("/api/scan").json()
        assert result["total"] == result["found"] == 1
        assert app.state.store.get_setting("auto_model_dirs") == [str(managed.resolve())]
        assert [item["name"] for item in app.state.store.list_models()] == ["inside.gguf"]
    assert not managed.exists()
    assert (host / "outside.gguf").read_bytes() == header


def test_memory_chat_concurrent_requests_and_search(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = create_app(":memory:", serve_frontend=False)
    with TestClient(app) as client:
        created = client.post("/api/chats", json={"title": "Concurrent chat"})
        assert created.status_code == 201
        chat_id = created.json()["id"]
        gate = Barrier(6, timeout=10)

        def append(index):
            gate.wait()
            return client.post(f"/api/chats/{chat_id}/messages", json={
                "role": "user", "content": f"memorymarker entry {index}",
            }).status_code

        with ThreadPoolExecutor(max_workers=6) as pool:
            assert list(pool.map(append, range(6))) == [201] * 6
        chat = client.get(f"/api/chats/{chat_id}").json()
        assert chat["transcript_version"] == created.json()["transcript_version"] + 6
        ensure_indexed(app.state.store, chat_id)
        hits = _search_messages(app.state.store, chat_id, "memorymarker", 10, [])
        assert {hit["content"] for hit in hits} == {f"memorymarker entry {i}" for i in range(6)}


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX symlinks")
def test_memory_scan_skips_unusable_roots_and_symlink_loops(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    header = b"GGUF" + struct.pack("<IQQ", 3, 0, 0)
    valid = tmp_path / "valid"
    valid.mkdir()
    (valid / "good.gguf").write_bytes(header)
    loop_a = tmp_path / "loop_a"
    loop_b = tmp_path / "loop_b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    app = create_app(":memory:", serve_frontend=False)
    with TestClient(app) as client:
        managed = Path(client.get("/api/health").json()["managed_models_dir"])
        (managed / "inside.gguf").write_bytes(header)
        (managed / "self_loop").symlink_to(managed, target_is_directory=True)
        app.state.store.add_scan_root(str(tmp_path / "bad\0root"))
        app.state.store.add_scan_root(str(loop_a))
        app.state.store.add_scan_root(str(valid))
        result = client.post("/api/scan").json()
        assert result["found"] == result["total"] == 2
        assert sorted(item["name"] for item in app.state.store.list_models()) == [
            "good.gguf",
            "inside.gguf",
        ]


def test_memory_scan_dedupes_overlapping_roots(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    header = b"GGUF" + struct.pack("<IQQ", 3, 0, 0)
    app = create_app(":memory:", serve_frontend=False)
    with TestClient(app) as client:
        managed = Path(client.get("/api/health").json()["managed_models_dir"])
        (managed / "root.gguf").write_bytes(header)
        (managed / "child").mkdir()
        (managed / "child" / "child.gguf").write_bytes(header)
        for root in (managed.parent, managed / "child"):
            assert client.post("/api/scan-roots", json={"path": str(root)}).status_code == 200
        result = client.post("/api/scan").json()
        assert result["found"] == result["total"] == 2
        assert sorted(item["name"] for item in app.state.store.list_models()) == [
            "child.gguf",
            "root.gguf",
        ]


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX symlinks")
def test_memory_scan_scans_explicit_symlinked_root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    header = b"GGUF" + struct.pack("<IQQ", 3, 0, 0)
    target = tmp_path / "outside"
    target.mkdir()
    (target / "linked.gguf").write_bytes(header)
    app = create_app(":memory:", serve_frontend=False)
    with TestClient(app) as client:
        managed = Path(client.get("/api/health").json()["managed_models_dir"])
        link = managed / "linked"
        link.symlink_to(target, target_is_directory=True)
        assert client.post("/api/scan-roots", json={"path": str(link)}).status_code == 200
        result = client.post("/api/scan").json()
        assert result["found"] == result["total"] == 1
        assert [item["name"] for item in app.state.store.list_models()] == ["linked.gguf"]


def test_memory_startup_indexes_managed_models(monkeypatch):
    from app import main

    original = main.managed_models_dir

    def populated(path):
        folder = original(path)
        (folder / "ready.gguf").write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
        return folder

    monkeypatch.setattr(main, "managed_models_dir", populated)
    with TestClient(create_app(":memory:", serve_frontend=False)) as client:
        assert [row["name"] for row in client.get("/api/models").json()] == ["ready.gguf"]
