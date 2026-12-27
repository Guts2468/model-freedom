from __future__ import annotations

import os
from pathlib import Path

import pytest

from app.skills import (
    discover_skill_files,
    import_skills_from_dir,
    list_skills,
    load_skill,
)


def _write_skill(path: Path, *, name: str, description: str, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\n{body}\n",
        encoding="utf-8",
    )


def test_discover_frontmatter_probe_does_not_read_entire_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "huge.md").write_text(
        "---\nname: Huge\ndescription: Bounded probe.\n---\n\n" + ("x" * 2_000_000),
        encoding="utf-8",
    )

    def fail_read_text(self: Path, *args: object, **kwargs: object) -> str:
        raise AssertionError("unbounded Path.read_text used during discovery")

    monkeypatch.setattr(Path, "read_text", fail_read_text)
    found = discover_skill_files(source)
    assert [path.name for path in found] == ["huge.md"]


def test_import_rejects_oversize_skill_without_decoding_or_writing(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    huge = source / "huge.md"
    huge.write_bytes(
        b"---\nname: Huge\ndescription: Oversize.\n---\n\n" + (b"a" * 2_000_000)
    )
    normal = source / "normal.md"
    _write_skill(normal, name="Normal", description="Fits.", body="Normal body.")

    library = tmp_path / "library"
    result = import_skills_from_dir(library, source)

    assert result["imported"] == ["normal"]
    assert result["imported_count"] == 1
    assert result["error_count"] == 1
    assert any(str(huge) in error for error in result["errors"])
    assert not (library / "huge.md").exists()


def test_import_rejects_oversize_directory_skill(tmp_path: Path) -> None:
    source = tmp_path / "source"
    huge = source / "huge-bundle" / "SKILL.md"
    huge.parent.mkdir(parents=True)
    huge.write_bytes(
        b"---\nname: Huge Bundle\ndescription: Oversize.\n---\n\n" + (b"b" * 2_000_000)
    )
    library = tmp_path / "library"

    result = import_skills_from_dir(library, source)

    assert result["imported_count"] == 0
    assert result["error_count"] == 1
    assert not (library / "huge-bundle").exists()
    assert not (library / "huge-bundle.md").exists()


def test_import_uses_bounded_reader_not_unbounded_read_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source"
    _write_skill(
        source / "demo" / "SKILL.md",
        name="Demo",
        description="Demo description.",
        body="Demo body.",
    )
    library = tmp_path / "library"

    def fail_read_text(self: Path, *args: object, **kwargs: object) -> str:
        raise AssertionError("unbounded Path.read_text used during import")

    monkeypatch.setattr(Path, "read_text", fail_read_text)
    result = import_skills_from_dir(library, source)
    assert result["imported"] == ["demo"]


@pytest.mark.skipif(os.name != "posix", reason="POSIX FIFO and symlinks")
def test_import_rejects_nonregular_candidate_without_blocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    fifo = source / "pipe.md"
    os.mkfifo(fifo)
    import app.skills as skills_module

    # Simulate a race where discovery observed a regular file, and make the
    # old bounded-read path fail fast instead of blocking on the FIFO.
    monkeypatch.setattr(skills_module, "discover_skill_files", lambda path: [fifo])
    monkeypatch.setattr(Path, "is_file", lambda self: self == fifo)

    def fail_read_text(self: Path, *args: object, **kwargs: object) -> str:
        raise AssertionError("unbounded Path.read_text used on nonregular file")

    monkeypatch.setattr(Path, "read_text", fail_read_text)
    result = import_skills_from_dir(tmp_path / "library", tmp_path / "source")
    assert result["imported_count"] == 0
    assert result["error_count"] == 1
    assert skills_module.load_skill(tmp_path / "library", "pipe") is None


def test_overwrite_directory_form_skill_updates_record_without_duplicate(tmp_path: Path) -> None:
    library = tmp_path / "library"
    existing = library / "demo"
    _write_skill(
        existing / "SKILL.md",
        name="Demo",
        description="Old description.",
        body="Old body.",
    )
    unrelated = existing / "notes.txt"
    unrelated.write_text("keep me", encoding="utf-8")
    source = tmp_path / "source"
    _write_skill(
        source / "demo" / "SKILL.md",
        name="Demo",
        description="New description.",
        body="New body.",
    )

    result = import_skills_from_dir(library, source, overwrite=True)

    assert result["imported"] == ["demo"]
    assert not (library / "demo.md").exists()
    listed = list_skills(library)
    assert [skill["id"] for skill in listed] == ["demo"]
    loaded = load_skill(library, "demo")
    assert loaded is not None
    assert loaded["description"] == "New description."
    assert loaded["path"] == str(existing / "SKILL.md")
    assert unrelated.read_text(encoding="utf-8") == "keep me"


def test_overwrite_flat_skill_does_not_follow_destination_symlink(tmp_path: Path) -> None:
    library = tmp_path / "library"
    library.mkdir()
    outside = tmp_path / "outside.md"
    outside.write_text("do not touch", encoding="utf-8")
    (library / "demo.md").symlink_to(outside)
    source = tmp_path / "source"
    _write_skill(
        source / "demo.md",
        name="Demo",
        description="New description.",
        body="New body.",
    )

    result = import_skills_from_dir(library, source, overwrite=True)

    assert result["imported"] == ["demo"]
    assert outside.read_text(encoding="utf-8") == "do not touch"
    assert not (library / "demo.md").is_symlink()
    loaded = load_skill(library, "demo")
    assert loaded is not None and loaded["content"].startswith("New body.")


def test_overwrite_directory_skill_does_not_follow_skill_file_symlink(
    tmp_path: Path,
) -> None:
    library = tmp_path / "library"
    existing = library / "demo"
    existing.mkdir(parents=True)
    unrelated = existing / "notes.txt"
    unrelated.write_text("keep me", encoding="utf-8")
    outside = tmp_path / "outside.md"
    outside.write_text("do not touch", encoding="utf-8")
    (existing / "SKILL.md").symlink_to(outside)
    source = tmp_path / "source"
    _write_skill(
        source / "demo" / "SKILL.md",
        name="Demo",
        description="New description.",
        body="New body.",
    )

    result = import_skills_from_dir(library, source, overwrite=True)

    assert result["imported"] == ["demo"]
    assert outside.read_text(encoding="utf-8") == "do not touch"
    assert not (library / "demo.md").exists()
    assert not (existing / "SKILL.md").is_symlink()
    assert unrelated.read_text(encoding="utf-8") == "keep me"
    loaded = load_skill(library, "demo")
    assert loaded is not None and loaded["description"] == "New description."


@pytest.mark.skipif(os.name != "posix", reason="POSIX symlinks")
def test_overwrite_refuses_symlinked_skill_directory(tmp_path: Path) -> None:
    library = tmp_path / "library"
    library.mkdir()
    outside_dir = tmp_path / "outside"
    _write_skill(
        outside_dir / "SKILL.md",
        name="Outside",
        description="Outside description.",
        body="Outside body.",
    )
    (library / "demo").symlink_to(outside_dir, target_is_directory=True)
    source = tmp_path / "source"
    _write_skill(
        source / "demo" / "SKILL.md",
        name="Demo",
        description="New description.",
        body="New body.",
    )

    result = import_skills_from_dir(library, source, overwrite=True)

    assert result["imported_count"] == 0
    assert result["error_count"] == 1
    assert (outside_dir / "SKILL.md").read_text(encoding="utf-8").startswith(
        "---\nname: Outside"
    )
    assert not (library / "demo.md").exists()


def test_linked_skill_folder_is_not_read_or_deleted(tmp_path: Path) -> None:
    from app.skills import delete_skill

    outside = tmp_path / "outside" / "SKILL.md"
    _write_skill(outside, name="Private", description="", body="private")
    library = tmp_path / "library"
    library.mkdir()
    try:
        (library / "demo").symlink_to(outside.parent, target_is_directory=True)
    except OSError:
        pytest.skip("Directory symlinks unavailable")
    assert load_skill(library, "demo") is None
    assert not delete_skill(library, "demo")
    assert outside.exists()


def test_duplicate_skill_save_updates_visible_record(tmp_path: Path) -> None:
    from app.skills import save_skill

    flat = tmp_path / "demo.md"
    nested = tmp_path / "demo" / "SKILL.md"
    for path in (flat, nested):
        _write_skill(path, name="Demo", description="", body="old")
    saved = save_skill(tmp_path, "demo", "Demo", "", "updated")
    assert saved == load_skill(tmp_path, "demo")
    assert list_skills(tmp_path) == [saved]
    assert nested.exists() and flat.exists()


def test_encoded_size_limit_preserves_previous_record(tmp_path: Path, monkeypatch) -> None:
    from app import skills

    saved = skills.save_skill(tmp_path, "demo", "Demo", "", "original")
    monkeypatch.setattr(skills, "MAX_SKILL_BYTES", 64)
    with pytest.raises(ValueError):
        skills.save_skill(tmp_path, "demo", "Demo", "", "é" * 28)
    assert load_skill(tmp_path, "demo") == saved


def test_seed_does_not_follow_dangling_link(tmp_path: Path) -> None:
    from app.skills import seed_builtin_skills

    builtin = tmp_path / "builtin"
    _write_skill(builtin / "demo.md", name="Demo", description="", body="builtin")
    outside = tmp_path / "outside"
    try:
        (tmp_path / "demo.md").symlink_to(outside)
    except OSError:
        pytest.skip("Symlinks unavailable")
    seed_builtin_skills(tmp_path, builtin)
    assert not outside.exists()


def test_seed_builtin_despite_unrelated_skill_directory(tmp_path: Path) -> None:
    from app.skills import seed_builtin_skills

    builtin = tmp_path / "builtin"
    _write_skill(builtin / "demo.md", name="Demo", description="", body="builtin body")
    library = tmp_path / "library"
    library.mkdir()
    (library / "demo").mkdir()
    (library / "demo" / "notes.txt").write_text("unrelated", encoding="utf-8")

    seed_builtin_skills(library, builtin)

    loaded = load_skill(library, "demo")
    assert loaded is not None
    assert loaded["content"] == "builtin body"


def test_save_honors_flat_record_before_bad_folder_layout(tmp_path: Path) -> None:
    from app.skills import save_skill

    flat = tmp_path / "demo.md"
    _write_skill(flat, name="Demo", description="", body="flat wins")
    bad = tmp_path / "demo" / "SKILL.md"
    bad.parent.mkdir()
    bad.mkdir()
    saved = save_skill(tmp_path, "demo", "Demo", "desc", "updated flat")
    assert saved["content"] == "updated flat"
    assert load_skill(tmp_path, "demo")["path"] == str(flat)



def test_read_bounded_os_read_tripwire(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import app.skills as skills

    path = tmp_path / "probe.md"
    path.write_bytes(b"x" * 200_000)
    reads: list[int] = []
    original_read = os.read

    def tracked_read(fd: int, size: int) -> bytes:
        chunk = original_read(fd, size)
        reads.append(len(chunk))
        return chunk

    monkeypatch.setattr(os, "read", tracked_read)
    skills._read_bounded(path, skills.FRONTMATTER_PROBE_BYTES, reject_oversize=False)
    assert sum(reads) <= skills.FRONTMATTER_PROBE_BYTES


def test_import_os_read_tripwire(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import app.skills as skills

    source = tmp_path / "source"
    source.mkdir()
    huge = source / "huge.md"
    huge.write_bytes(b"---\nname: Huge\ndescription: x\n---\n\n" + (b"y" * 2_000_000))
    reads: list[int] = []
    original_read = os.read

    def tracked_read(fd: int, size: int) -> bytes:
        chunk = original_read(fd, size)
        reads.append(len(chunk))
        return chunk

    monkeypatch.setattr(os, "read", tracked_read)
    result = import_skills_from_dir(tmp_path / "library", source)
    assert result["imported_count"] == 0
    assert result["error_count"] == 1
    assert sum(reads) <= skills.MAX_SKILL_BYTES + 65536


def test_save_rejects_oversize_before_strip_or_format(tmp_path: Path) -> None:
    from app import skills

    oversize = "x" * (skills.MAX_SKILL_BYTES + 1)
    padded = (" " * (skills.MAX_SKILL_BYTES + 1)) + "tail"
    with pytest.raises(ValueError):
        skills.save_skill(tmp_path, "demo", "Demo", "", oversize)
    with pytest.raises(ValueError):
        skills.save_skill(tmp_path, "demo", oversize, "", "body")
    with pytest.raises(ValueError):
        skills.save_skill(tmp_path, "demo", "Demo", "", padded)
    assert not list(tmp_path.glob("*.md"))


def test_seed_skips_unreadable_flat_skill(tmp_path: Path) -> None:
    from app.skills import seed_builtin_skills

    builtin = tmp_path / "builtin"
    _write_skill(builtin / "demo.md", name="Demo", description="", body="builtin body")
    library = tmp_path / "library"
    library.mkdir()
    (library / "demo.md").write_bytes(b"\xff\xfe")

    seed_builtin_skills(library, builtin)

    assert (library / "demo.md").read_bytes() == b"\xff\xfe"


def test_import_isolates_oserror_per_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.skills as skills_module

    source = tmp_path / "source"
    source.mkdir()
    ok = source / "ok.md"
    _write_skill(ok, name="Ok", description="", body="ok body")
    bad = source / "bad.md"
    bad.write_text("---\nname: Bad\ndescription: x\n---\n\nbody", encoding="utf-8")

    original = skills_module._import_candidate

    def selective_import(path: Path) -> tuple[str, str, str, str] | None:
        if path.name == "bad.md":
            raise OSError("simulated read failure")
        return original(path)

    monkeypatch.setattr(skills_module, "_import_candidate", selective_import)
    result = import_skills_from_dir(tmp_path / "library", source)
    assert result["imported"] == ["ok"]
    assert result["error_count"] == 1
    assert any("simulated read failure" in error for error in result["errors"])
