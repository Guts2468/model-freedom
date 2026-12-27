"""Markdown skill library (SKILL.md style) that can be injected into the system prompt."""

from __future__ import annotations

import os
import re
import shutil
import stat
import tempfile
from pathlib import Path
from typing import Any

VALID_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
FRONTMATTER_PROBE_BYTES = 4096
MAX_SKILL_BYTES = 1_000_000


def _read_bounded(
    path: Path, max_bytes: int, *, reject_oversize: bool, propagate_oserror: bool = False
) -> bytes | None:
    """Read a regular, non-symlink file without consuming more than the bound.

    The size and file type are checked on an open descriptor (and matched
    against the lstat result) so a nonregular or swapped file is rejected
    before decoding.
    """
    try:
        expected = os.lstat(path)
    except OSError:
        if propagate_oserror:
            raise
        return None
    if not stat.S_ISREG(expected.st_mode):
        return None
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    if os.name == "posix":
        flags |= getattr(os, "O_NOFOLLOW", 0)
    fd: int | None = None
    try:
        fd = os.open(path, flags)
        actual = os.fstat(fd)
        if not stat.S_ISREG(actual.st_mode) or not os.path.samestat(expected, actual):
            return None
        if reject_oversize and actual.st_size > max_bytes:
            return None
        remaining = max_bytes + 1 if reject_oversize else max_bytes
        chunks: list[bytes] = []
        while remaining > 0:
            chunk = os.read(fd, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
        if reject_oversize and len(data) > max_bytes:
            return None
        return data
    except OSError:
        if propagate_oserror:
            raise
        return None
    finally:
        if fd is not None:
            os.close(fd)


def _atomic_write_text(path: Path, text: str) -> None:
    """Write via a fresh sibling temp file and rename over the final entry.

    os.replace swaps the directory entry, so a destination symlink is
    replaced rather than followed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(text.encode("utf-8"))
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _split_frontmatter(text: str) -> tuple[dict[str, str], str]:
    meta: dict[str, str] = {}
    body = text
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            header, body = parts[1], parts[2]
            for line in header.splitlines():
                if ":" in line:
                    key, value = line.split(":", 1)
                    meta[key.strip().lower()] = value.strip().strip('"').strip("'")
    return meta, body.strip("\n")


def _skill_from_file(path: Path, skill_id: str) -> dict[str, Any] | None:
    data = _read_bounded(path, MAX_SKILL_BYTES, reject_oversize=True)
    if data is None:
        return None
    text = data.decode("utf-8", errors="replace")
    meta, body = _split_frontmatter(text)
    return {
        "id": skill_id,
        "name": meta.get("name") or skill_id,
        "description": meta.get("description", ""),
        "content": body,
        "path": str(path),
    }


def list_skills(skills_dir: Path) -> list[dict[str, Any]]:
    skills_dir.mkdir(parents=True, exist_ok=True)
    ids = {
        entry.stem if entry.is_file() else entry.name
        for entry in skills_dir.iterdir()
        if not entry.is_symlink() and (entry.is_dir() or entry.suffix == ".md")
    }
    return [skill for key in sorted(ids) if (skill := load_skill(skills_dir, key)) is not None]


def load_skill(skills_dir: Path, skill_id: str) -> dict[str, Any] | None:
    if not VALID_ID.match(skill_id):
        return None
    flat = skills_dir / f"{skill_id}.md"
    if not flat.is_symlink() and flat.is_file():
        return _skill_from_file(flat, skill_id)
    folder = skills_dir / skill_id
    if folder.is_symlink():
        return None
    return _skill_from_file(folder / "SKILL.md", skill_id)


def save_skill(
    skills_dir: Path,
    skill_id: str,
    name: str,
    description: str,
    content: str,
) -> dict[str, Any]:
    if not VALID_ID.match(skill_id):
        raise ValueError("Skill id must be letters, digits, dot, dash or underscore")
    skills_dir.mkdir(parents=True, exist_ok=True)
    flat_path = skills_dir / f"{skill_id}.md"
    folder = skills_dir / skill_id
    folder_skill = folder / "SKILL.md"
    if any(len(field) > MAX_SKILL_BYTES for field in (content, name, description)):
        raise ValueError(f"Skill exceeds {MAX_SKILL_BYTES} bytes including metadata")
    body = content.strip() + "\n"
    frontmatter = f"---\nname: {name}\ndescription: {description}\n---\n\n"
    if len(frontmatter.encode("utf-8")) + len(body.encode("utf-8")) > MAX_SKILL_BYTES:
        raise ValueError(f"Skill exceeds {MAX_SKILL_BYTES} bytes including metadata")
    target = flat_path
    if not flat_path.is_symlink() and flat_path.is_file():
        pass
    else:
        try:
            folder_info = os.lstat(folder)
        except FileNotFoundError:
            folder_info = None
        if folder_info is not None and stat.S_ISLNK(folder_info.st_mode):
            raise ValueError(f"Skill directory is a symlink: {folder}")
        if folder_info is not None and stat.S_ISDIR(folder_info.st_mode):
            try:
                skill_info = os.lstat(folder_skill)
            except FileNotFoundError:
                skill_info = None
            if skill_info is not None:
                if stat.S_ISDIR(skill_info.st_mode):
                    raise ValueError(f"Skill file path is a directory: {folder_skill}")
                target = folder_skill
    text = frontmatter + body
    _atomic_write_text(target, text)
    return _skill_from_file(target, skill_id) or {"id": skill_id, "name": name, "description": description}


def delete_skill(skills_dir: Path, skill_id: str) -> bool:
    if not VALID_ID.match(skill_id):
        return False
    path = skills_dir / f"{skill_id}.md"
    if path.is_file():
        path.unlink()
        return True
    folder = skills_dir / skill_id
    if not folder.is_symlink() and folder.is_dir() and (folder / "SKILL.md").is_file():
        shutil.rmtree(folder)
        return True
    return False


def seed_builtin_skills(skills_dir: Path, builtin_dir: Path) -> None:
    """Copy bundled skills into the user's skill directory when missing."""
    if not builtin_dir.is_dir():
        return
    skills_dir.mkdir(parents=True, exist_ok=True)
    for source in sorted(builtin_dir.glob("*.md")):
        skill_id = source.stem
        if load_skill(skills_dir, skill_id) is not None:
            continue
        target = skills_dir / source.name
        folder_skill = skills_dir / skill_id / "SKILL.md"
        if os.path.lexists(target) or os.path.lexists(folder_skill):
            continue
        data = _read_bounded(source, MAX_SKILL_BYTES, reject_oversize=True)
        if data is not None:
            try:
                with target.open("xb") as handle:
                    handle.write(data)
            except FileExistsError:
                continue


def _sanitize_id(raw: str) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "-", raw.strip().lower()).strip("-.")
    return text[:64]


def discover_skill_files(source_dir: Path, *, max_files: int = 2000, max_depth: int = 8) -> list[Path]:
    """Find SKILL.md bundles and frontmatter-marked markdown files under a folder."""
    found: list[Path] = []
    if not source_dir.is_dir():
        return found
    skip_dirs = {".git", "node_modules", "__pycache__", ".venv", "venv", ".cache"}
    base = source_dir.resolve()
    for current, dirs, files in os.walk(base):
        depth = len(Path(current).relative_to(base).parts)
        if depth >= max_depth:
            dirs[:] = []
        dirs[:] = sorted(d for d in dirs if d not in skip_dirs and not d.startswith("."))
        for filename in sorted(files):
            if len(found) >= max_files:
                return found
            path = Path(current) / filename
            if path.is_symlink() or not path.is_file():
                continue
            if filename == "SKILL.md":
                found.append(path)
            elif filename.lower().endswith(".md") and filename.lower() not in {"readme.md", "description.md"}:
                data = _read_bounded(path, FRONTMATTER_PROBE_BYTES, reject_oversize=False)
                if data is None:
                    continue
                head = data.decode("utf-8", errors="replace")
                meta, _body = _split_frontmatter(head)
                if meta.get("name") or meta.get("description"):
                    found.append(path)
    return found


def count_source_skills(source_dir: Path) -> int:
    return len(discover_skill_files(source_dir))


def _import_candidate(path: Path) -> tuple[str, str, str, str] | None:
    """Return (skill_id, name, description, content) for a candidate file."""
    if path.is_symlink() or not path.is_file():
        return None
    data = _read_bounded(
        path, MAX_SKILL_BYTES, reject_oversize=True, propagate_oserror=True
    )
    if data is None:
        return None
    text = data.decode("utf-8", errors="replace")
    meta, body = _split_frontmatter(text)
    if path.name == "SKILL.md":
        fallback_id = path.parent.name
        skill_id = _sanitize_id(meta.get("id") or fallback_id)
    else:
        fallback_id = path.stem
        skill_id = _sanitize_id(meta.get("id") or meta.get("name") or fallback_id)
    if not skill_id or not VALID_ID.match(skill_id):
        return None
    name = (meta.get("name") or fallback_id.replace("-", " ").replace("_", " ").strip().title() or skill_id)[:200]
    description = (meta.get("description") or "").strip()
    if not description:
        for line in body.splitlines():
            stripped = line.strip().lstrip("#").strip()
            if stripped:
                description = stripped[:200]
                break
    # Strip leading H1 duplicate of the name from bodies copied out of Hermes.
    lines = body.splitlines()
    if lines and lines[0].strip().casefold() == f"# {name}".casefold():
        lines = lines[1:]
        while lines and not lines[0].strip():
            lines = lines[1:]
    content = "\n".join(lines).strip()
    if not content:
        return None
    return skill_id, name, description[:500], content


def import_skills_from_dir(
    skills_dir: Path,
    source_dir: Path,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Copy SKILL.md-style skills from `source_dir` into the local skill library."""
    source = Path(source_dir).expanduser().resolve()
    if not source.exists() or not source.is_dir():
        raise ValueError(f"Skill folder not found: {source}")
    skills_dir.mkdir(parents=True, exist_ok=True)
    imported: list[str] = []
    skipped: list[str] = []
    errors: list[str] = []
    seen: set[str] = set()
    for path in discover_skill_files(source):
        try:
            candidate = _import_candidate(path)
        except OSError as exc:
            errors.append(f"{path}: {exc}")
            continue
        if candidate is None:
            errors.append(str(path))
            continue
        skill_id, name, description, content = candidate
        if skill_id in seen or (not overwrite and any(p.exists() for p in (skills_dir / f"{skill_id}.md", skills_dir / skill_id / "SKILL.md"))):
            skipped.append(skill_id)
            continue
        seen.add(skill_id)
        try:
            save_skill(skills_dir, skill_id, name, description, content)
            imported.append(skill_id)
        except Exception as exc:  # noqa: BLE001 - report per-file failure
            errors.append(f"{path}: {exc}")
    return {
        "source": str(source),
        "imported": imported,
        "skipped": skipped,
        "errors": errors,
        "imported_count": len(imported),
        "skipped_count": len(skipped),
        "error_count": len(errors),
    }


def build_skills_prompt(skills_dir: Path, skill_ids: list[str]) -> str:
    if not skill_ids:
        return ""
    blocks: list[str] = []
    for skill_id in skill_ids:
        skill = load_skill(skills_dir, str(skill_id))
        if not skill:
            continue
        blocks.append(
            f"## Skill: {skill['name']}\n"
            + (f"_{skill['description']}_\n\n" if skill.get("description") else "")
            + skill.get("content", "")
        )
    if not blocks:
        return ""
    return (
        "# Skills\n"
        "You have been given the following skills. Apply them when relevant to the user's request.\n\n"
        + "\n\n".join(blocks)
    )
