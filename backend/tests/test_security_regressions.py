import os

import pytest
from fastapi.testclient import TestClient

from app import attachments, retrieval
from app.main import create_app
from app.skills import discover_skill_files


def test_missing_project_cannot_grant_scan_root(tmp_path):
    app = create_app(tmp_path / "db", serve_frontend=False)
    before = app.state.store.list_scan_roots()
    response = TestClient(app).patch("/api/projects/999", json={"path": str(tmp_path)})
    assert response.status_code == 404
    assert app.state.store.list_scan_roots() == before


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory links and FIFO")
def test_unsafe_skills_are_skipped(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    outside = tmp_path / "secret"
    outside.write_text("---\nname: Private\n---")
    (source / "linked.md").symlink_to(outside)
    os.mkfifo(source / "SKILL.md")
    assert discover_skill_files(source) == []


@pytest.mark.parametrize("reader", [attachments._read_text, retrieval._read_text_file])
@pytest.mark.skipif(os.name != "posix", reason="POSIX directory link swap")
def test_replaced_parent_rejected_before_read(tmp_path, monkeypatch, reader):
    folder = tmp_path / "project"
    folder.mkdir()
    note = folder / "note"
    note.write_text("original")
    other = tmp_path / "other"
    other.mkdir()
    (other / "note").write_text("private")
    original = attachments._open_attachment

    def swapped(path):
        folder.rename(tmp_path / "old")
        folder.symlink_to(other, target_is_directory=True)
        return original(path)

    monkeypatch.setattr(attachments, "_open_attachment", swapped)
    assert reader(note, folder) is None


def test_project_links_cannot_expand_file_access(tmp_path):
    app = create_app(tmp_path / "db", serve_frontend=False)
    client = TestClient(app)
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    app.state.store.add_scan_root(str(allowed))
    before = app.state.store.list_scan_roots()
    assert client.post("/api/projects", json={"name": "blocked", "path": str(tmp_path)}).status_code == 403
    project = client.post("/api/projects", json={"name": "ok", "path": str(allowed)}).json()
    url = f"/api/projects/{project['id']}"
    assert client.patch(url, json={"path": str(tmp_path)}).status_code == 403
    assert app.state.store.get_project(project["id"])["path"] == str(allowed.resolve())
    assert client.delete(url).status_code == 204
    assert app.state.store.list_scan_roots() == before
