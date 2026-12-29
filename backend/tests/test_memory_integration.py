"""Exercise isolated database sessions through the same API and FTS paths as the desktop."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import struct
from threading import Barrier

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
