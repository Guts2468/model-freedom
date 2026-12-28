import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.hub import DownloadManager
from app.main import create_app


def test_variant_disk_snapshot_requires_opt_in(tmp_path, monkeypatch):
    probes = []
    def usage(path):
        probes.append(path)
        if len(probes) == 1:
            return SimpleNamespace(free=0)
        raise OSError("unavailable")

    client = TestClient(create_app(tmp_path / "test.db", serve_frontend=False))
    monkeypatch.setattr("app.routers.core.fetch_repo_variants", lambda repo: {"repo_id": repo, "variants": []})
    monkeypatch.setattr(shutil, "disk_usage", usage)
    url = "/api/hub/repo/org/model/variants"
    assert client.get(url).status_code == 403
    assert not probes
    client.post("/api/settings", json={"hf_opt_in": True})
    assert client.get(url).json()["managed_free_bytes"] == 0
    assert client.get(url).json()["managed_free_bytes"] is None
    assert probes == [tmp_path / "models"] * 2


@pytest.mark.parametrize("free,length,success", [(7, True, False), (0, True, False),
                                                 (8, True, True), (None, True, True), (0, False, False)])
def test_destination_space_before_write(tmp_path: Path, monkeypatch, free, length, success):
    target = tmp_path / "custom" / "model.gguf"
    target.parent.mkdir()
    target.write_bytes(b"original")
    paths, published, reads = [], [], []

    def usage(path):
        paths.append(path)
        if free is None:
            raise OSError("unavailable")
        return SimpleNamespace(free=free)

    class Stream:
        status_code = 200
        headers = {"content-length": "8"} if length else {}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def iter_bytes(self, chunk_size):
            reads.append(True)
            yield b"GGUFdata"

    monkeypatch.setattr(shutil, "disk_usage", usage)
    manager = DownloadManager()
    job = manager.start(repo_id="org/model", filename=target.name, target=target,
                        stream_factory=lambda *a, **kw: Stream(), on_complete=published.append)
    deadline = time.monotonic() + 3
    while job["status"] in {"queued", "running"} and time.monotonic() < deadline:
        time.sleep(.01)
        job = manager.snapshot(job["job_id"])
    assert paths and set(paths) == {target.parent}
    assert not list(target.parent.glob("*.part"))
    if success:
        assert job["status"] == "complete"
        assert published == [target] and target.read_bytes() == b"GGUFdata"
    else:
        assert job["status"] == "error" and "disk space" in job["error"].lower()
        assert not published and target.read_bytes() == b"original"
        assert not length or not reads
