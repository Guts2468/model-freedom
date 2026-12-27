import os
from pathlib import Path

import app.attachments as attachments
from app.attachments import build_context_block
from app.retrieval import _read_text_file, ensure_indexed, retrieve
from app.store import Store


def _fail_rglob(*args, **kwargs):
    raise AssertionError("eager rglob traversal is not allowed")


def test_folder_context_skips_external_file_and_directory_links(tmp_path: Path):
    folder = tmp_path / "repo"
    folder.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    marker = "FOLDER_SCOPE_EXTERNAL_7f3ab9c2"
    (outside / "secret.txt").write_text(marker, encoding="utf-8")
    (folder / "notes.txt").symlink_to(outside / "secret.txt")
    (folder / "linked-outside").symlink_to(outside, target_is_directory=True)
    (folder / "safe.txt").write_text("safe folder content", encoding="utf-8")

    block = build_context_block(
        [{"path": str(folder), "name": "repo", "kind": "folder"}]
    )

    assert marker not in block
    assert "safe folder content" in block


def test_folder_root_symlink_is_not_followed(tmp_path: Path):
    outside = tmp_path / "outside"
    outside.mkdir()
    marker = "rootdirectorylinkquokkabird"
    (outside / "secret.txt").write_text(marker, encoding="utf-8")
    link = tmp_path / "linked-folder"
    link.symlink_to(outside, target_is_directory=True)
    attachment = {"path": str(link), "name": "linked", "kind": "folder"}
    store = Store(tmp_path / "mf.db")
    chat_id = store.create_chat({"title": "Root link"})
    store.add_attachment(chat_id, str(link), "folder", "linked")

    block = build_context_block([attachment])
    ensure_indexed(store, chat_id)

    assert marker not in block
    assert retrieve(store, chat_id, marker, {"chunks": 4})["chunks"] == []


def test_retrieval_reader_rejects_symlinks(tmp_path: Path):
    outside = tmp_path / "outside.txt"
    outside.write_text("retrieval secret", encoding="utf-8")
    link = tmp_path / "notes.txt"
    link.symlink_to(outside)

    assert _read_text_file(link) is None


def test_folder_context_rechecks_containment_at_read_time(tmp_path: Path, monkeypatch):
    folder = tmp_path / "repo"
    folder.mkdir()
    outside = tmp_path / "outside.txt"
    marker = "CONTEXT_READ_TIME_ESCAPE_51c9e"
    outside.write_text(marker, encoding="utf-8")
    monkeypatch.setattr("app.attachments._folder_files", lambda root: [outside])

    block = build_context_block(
        [{"path": str(folder), "name": "repo", "kind": "folder"}]
    )

    assert marker not in block


def test_folder_index_rechecks_containment_at_read_time(tmp_path: Path, monkeypatch):
    folder = tmp_path / "repo"
    folder.mkdir()
    outside = tmp_path / "outside.txt"
    marker = "FTS_READ_TIME_ESCAPE_51c9e"
    outside.write_text(marker, encoding="utf-8")
    store = Store(tmp_path / "mf.db")
    chat_id = store.create_chat({"title": "Folder scope"})
    store.add_attachment(chat_id, str(folder), "folder", folder.name)
    monkeypatch.setattr("app.retrieval._folder_files", lambda root: [outside])

    ensure_indexed(store, chat_id)

    assert retrieve(store, chat_id, marker, {"chunks": 4})["chunks"] == []


def test_folder_traversal_prunes_hidden_and_skip_dirs_before_descent(
    tmp_path: Path, monkeypatch
):
    folder = tmp_path / "repo"
    folder.mkdir()
    skipped = [folder / ".hidden", folder / "node_modules", folder / "build"]
    for directory in skipped:
        directory.mkdir()
        (directory / "secret.txt").write_text("must not be scanned", encoding="utf-8")
    (folder / "visible.txt").write_text("visible", encoding="utf-8")
    visited = []
    real_scandir = attachments.os.scandir

    def tracking_scandir(path):
        visited.append(Path(path))
        return real_scandir(path)

    monkeypatch.setattr(attachments.os, "scandir", tracking_scandir)
    monkeypatch.setattr(Path, "rglob", _fail_rglob)

    files = attachments._folder_files(folder)

    assert [path.relative_to(folder).as_posix() for path in files] == ["visible.txt"]
    assert all(directory not in visited for directory in skipped)


def test_folder_traversal_stops_before_descending_after_file_cap(
    tmp_path: Path, monkeypatch
):
    folder = tmp_path / "repo"
    folder.mkdir()
    (folder / "a.txt").write_text("first", encoding="utf-8")
    later = folder / "z-later"
    later.mkdir()
    (later / "late.txt").write_text("late", encoding="utf-8")
    visited = []
    real_scandir = attachments.os.scandir

    def tracking_scandir(path):
        visited.append(Path(path))
        return real_scandir(path)

    monkeypatch.setattr(attachments, "MAX_FOLDER_FILES", 1)
    monkeypatch.setattr(attachments.os, "scandir", tracking_scandir)
    monkeypatch.setattr(Path, "rglob", _fail_rglob)

    files = attachments._folder_files(folder)

    assert [path.relative_to(folder).as_posix() for path in files] == ["a.txt"]
    assert later not in visited


def test_folder_fts_excludes_external_links_but_indexes_safe_files(tmp_path: Path):
    folder = tmp_path / "repo"
    folder.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    marker = "externalquokkabird"
    (outside / "secret.txt").write_text(marker, encoding="utf-8")
    (folder / "notes.txt").symlink_to(outside / "secret.txt")
    (folder / "linked-outside").symlink_to(outside, target_is_directory=True)
    safe = folder / "safe.txt"
    safe.write_text("safefoldermarker", encoding="utf-8")
    store = Store(tmp_path / "mf.db")
    chat_id = store.create_chat({"title": "Folder FTS"})
    store.add_attachment(chat_id, str(folder), "folder", folder.name)

    ensure_indexed(store, chat_id)

    assert retrieve(store, chat_id, marker, {"chunks": 4})["chunks"] == []
    safe_results = retrieve(store, chat_id, "safefoldermarker", {"chunks": 4})["chunks"]
    assert [item["path"] for item in safe_results] == [str(safe)]


def test_refresh_prunes_previously_indexed_file_that_becomes_a_symlink(tmp_path: Path):
    folder = tmp_path / "repo"
    folder.mkdir()
    marker = "stalefolderquokkabird"
    notes = folder / "notes.txt"
    notes.write_text(marker, encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text(marker, encoding="utf-8")
    store = Store(tmp_path / "mf.db")
    chat_id = store.create_chat({"title": "Stale chunks"})
    store.add_attachment(chat_id, str(folder), "folder", folder.name)
    ensure_indexed(store, chat_id)
    assert len(retrieve(store, chat_id, marker, {"chunks": 4})["chunks"]) == 1

    notes.unlink()
    notes.symlink_to(outside)
    ensure_indexed(store, chat_id)

    assert retrieve(store, chat_id, marker, {"chunks": 4})["chunks"] == []
    assert store.list_attachment_chunks(chat_id) == []


def test_broken_links_and_special_files_are_skipped(tmp_path: Path):
    folder = tmp_path / "repo"
    folder.mkdir()
    (folder / "broken.txt").symlink_to(tmp_path / "missing.txt")
    if hasattr(os, "mkfifo"):
        os.mkfifo(folder / "pipe.fifo")
    safe = folder / "safe.txt"
    safe.write_text("brokenlinksafe", encoding="utf-8")
    store = Store(tmp_path / "mf.db")
    chat_id = store.create_chat({"title": "Broken links"})
    store.add_attachment(chat_id, str(folder), "folder", folder.name)

    block = build_context_block(
        [{"path": str(folder), "name": "repo", "kind": "folder"}]
    )
    ensure_indexed(store, chat_id)

    assert "brokenlinksafe" in block
    assert "pipe.fifo" not in block
    assert [item["path"] for item in store.list_attachment_chunks(chat_id)] == [str(safe)]


def test_explicit_file_selection_is_not_confined_to_a_folder(tmp_path: Path):
    folder = tmp_path / "repo"
    folder.mkdir()
    (folder / "inside.txt").write_text("insidefolder", encoding="utf-8")
    selected = tmp_path / "selected.txt"
    selected.write_text("explicitfileselection", encoding="utf-8")
    folder_attachment = {"path": str(folder), "name": "repo", "kind": "folder"}
    attachment = {"path": str(selected), "name": "selected.txt", "kind": "file"}

    block = build_context_block([folder_attachment, attachment])
    store = Store(tmp_path / "mf.db")
    chat_id = store.create_chat({"title": "Explicit file"})
    store.add_attachment(chat_id, str(folder), "folder", folder.name)
    store.add_attachment(chat_id, str(selected), "file", selected.name)
    ensure_indexed(store, chat_id)

    assert "explicitfileselection" in block
    results = retrieve(store, chat_id, "explicitfileselection", {"chunks": 4})["chunks"]
    assert [item["path"] for item in results] == [str(selected)]
