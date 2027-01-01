import hashlib
import os
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture
def library(tmp_path, monkeypatch):
    root = tmp_path / "library"
    root.mkdir()
    app = create_app(tmp_path / "models.db", serve_frontend=False)
    app.state.store.add_scan_root(str(root))
    monkeypatch.setattr("app.routers.core.device_status", lambda: {"ram": {"available_bytes": 10000}})
    return TestClient(app), root


def register(client, path, content=b"abc"):
    path.write_bytes(content)
    assert client.post("/api/models/register", json={"path": str(path)}).status_code == 200
    return str(path)


def inventory(client):
    response = client.get("/api/models")
    assert response.status_code == 200
    return {item["path"]: item for item in response.json()}


def verify(client, path):
    return client.post("/api/models/verify", json={"path": str(path)})


def test_list_models_does_not_probe_device_without_eligible_models(library, monkeypatch):
    from app.routers import core

    client, root = library
    probe = Mock(side_effect=AssertionError("unexpected device probe"))
    monkeypatch.setattr(core, "device_status", probe)
    assert inventory(client) == {}

    missing = register(client, root / "missing.gguf")
    os.unlink(missing)
    changed = register(client, root / "changed.gguf")
    (root / "changed.gguf").write_bytes(b"changed")
    split = register(client, root / "split-00001-of-00002.gguf")
    rows = inventory(client)
    assert rows[missing]["inventory_status"] == "missing"
    assert rows[changed]["inventory_status"] == "changed"
    assert rows[split]["inventory_status"] == "present"
    assert all(row["fit"] == "unknown" for row in rows.values())
    probe.assert_not_called()


def test_list_models_probes_device_once_per_request_for_multiple_models(library, monkeypatch):
    from app.routers import core

    client, root = library
    probe = Mock(side_effect=[{"ram": {"available_bytes": n}} for n in (10000, 0)])
    monkeypatch.setattr(core, "device_status", probe)
    paths = [register(client, root / f"model-{index}.gguf") for index in range(3)]
    for count, fit in enumerate(("fits", "too-large"), start=1):
        rows = inventory(client)
        assert probe.call_count == count
        assert all(rows[path]["fit"] == fit for path in paths)


def test_matching_paths_require_current_checksums(library, monkeypatch):
    client, root = library
    a, b, c = [register(client, root / (name + ".gguf"), data)
               for name, data in [("a", b"abc"), ("b", b"abc"), ("c", b"xyz")]]
    client.app.state.store.set_checksum(c, "sha256", hashlib.sha256(b"abc").hexdigest())
    for path in [a, b]:
        assert verify(client, path).json()["sha256"] == hashlib.sha256(b"abc").hexdigest()
    with monkeypatch.context() as patch:
        patch.setattr("app.routers.core.hash_model_file", lambda _: pytest.fail("list hashed model"))
        rows = inventory(client)
    assert rows[a]["inventory_status"] == "present"
    assert rows[a]["current_size_bytes"] == 3
    assert rows[a]["duplicate_count"] == rows[b]["duplicate_count"] == 1
    assert rows[c]["sha256"] is None and rows[c]["duplicate_count"] == 0
    assert verify(client, c).status_code == 200
    assert inventory(client)[c]["duplicate_count"] == 0

    original = os.stat(b)
    replacement = root / "new"
    replacement.write_bytes(b"xyz")
    os.utime(replacement, ns=(original.st_atime_ns, original.st_mtime_ns))
    replacement.replace(b)
    rows = inventory(client)
    assert rows[b]["sha256"] is None and rows[a]["duplicate_count"] == 0
    assert rows[b]["inventory_status"] == "changed" and rows[b]["fit"] == "unknown"
    assert client.post("/api/models/register", json={"path": b}).status_code == 200
    assert inventory(client)[b]["inventory_status"] == "present"
    assert verify(client, b).status_code == 200
    assert inventory(client)[c]["duplicate_count"] == 1


def test_refresh_preserves_missing_and_changed_entries(library):
    client, root = library
    path = root / "tiny.gguf"
    key = register(client, path)
    assert verify(client, key).status_code == 200
    path.write_bytes(b"changed")
    row = inventory(client)[key]
    assert row["inventory_status"] == "changed" and row["current_size_bytes"] == 7
    assert row["fit"] == "unknown" and row["sha256"] is None
    path.unlink()
    row = inventory(client)[key]
    assert row["inventory_status"] == "missing" and row["exists"] is False
    assert row["current_size_bytes"] is None and row["fit"] == "unknown"
    assert verify(client, key).status_code == 404
    path.mkdir()
    assert inventory(client)[key]["inventory_status"] == "unavailable"


def test_snapshot_link_respects_scan_root(library):
    client, root = library
    blob = root / "blob"
    blob.write_bytes(b"abc")
    link = root / "snapshot.gguf"
    link.symlink_to(blob)
    client.app.state.store.upsert_model(dict(path=str(link), name=link.name, format="gguf",
                                             size_bytes=3, modified_at=blob.stat().st_mtime))
    digest = verify(client, link).json()["sha256"]
    assert inventory(client)[str(link)]["sha256"] == digest
    outside = root.parent / "outside"
    outside.write_bytes(b"abc")
    link.unlink()
    link.symlink_to(outside)
    assert verify(client, link).status_code == 400
    row = inventory(client)[str(link)]
    assert row["inventory_status"] == "unavailable" and row["sha256"] is None
    assert row["current_size_bytes"] is None


def test_changed_during_hash_is_conflict(library, monkeypatch):
    client, root = library
    key = register(client, root / "test.gguf")
    def changed(_):
        raise ValueError("Changed while reading")
    monkeypatch.setattr("app.routers.core.hash_model_file", changed)
    assert verify(client, key).status_code == 409
    assert client.app.state.store.get_checksum(key, "sha256") is None


def test_swapped_parent_after_authorization_never_reads_outside(library, monkeypatch):
    from app.routers import core

    client, root = library
    folder = root / "folder"
    folder.mkdir()
    path = folder / "model.gguf"
    path.write_bytes(b"old")
    outside = root.parent / "outside"
    outside.mkdir()
    (outside / path.name).write_bytes(b"external")
    original = core.hash_model_file

    def swap(authorized):
        folder.rename(root / "former")
        folder.symlink_to(outside, target_is_directory=True)
        return original(authorized)

    monkeypatch.setattr(core, "hash_model_file", swap)
    assert verify(client, path).status_code in (400, 409)
    assert client.app.state.store.get_checksum(str(path), "sha256") is None


def test_superseded_verification_cannot_replace_newer_hash(library, monkeypatch):
    from app.routers import core

    client, root = library
    path = root / "model.gguf"
    key = register(client, path)
    original = core.hash_model_file

    def paused(authorized):
        result = original(authorized)
        monkeypatch.setattr(core, "hash_model_file", original)
        register(client, path, b"new")
        assert verify(client, path).status_code == 200
        return result

    monkeypatch.setattr(core, "hash_model_file", paused)
    assert verify(client, path).status_code == 409
    assert inventory(client)[key]["sha256"] == hashlib.sha256(b"new").hexdigest()
