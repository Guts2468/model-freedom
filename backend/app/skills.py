"""Markdown skill library (SKILL.md style) that can be injected into the system prompt."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Any

VALID_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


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
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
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
    skills: list[dict[str, Any]] = []
    for entry in sorted(skills_dir.iterdir()):
        if entry.is_file() and entry.suffix == ".md":
            skill = _skill_from_file(entry, entry.stem)
            if skill:
                skills.append(skill)
        elif entry.is_dir() and (entry / "SKILL.md").is_file():
            skill = _skill_from_file(entry / "SKILL.md", entry.name)
            if skill:
                skills.append(skill)
    return skills


def load_skill(skills_dir: Path, skill_id: str) -> dict[str, Any] | None:
    if not VALID_ID.match(skill_id):
        return None
    for candidate in (skills_dir / f"{skill_id}.md", skills_dir / skill_id / "SKILL.md"):
        if candidate.is_file():
            return _skill_from_file(candidate, skill_id)
    return None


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
    frontmatter = f"---\nname: {name}\ndescription: {description}\n---\n\n"
    path = skills_dir / f"{skill_id}.md"
    path.write_text(frontmatter + content.strip() + "\n", encoding="utf-8")
    return _skill_from_file(path, skill_id) or {"id": skill_id, "name": name, "description": description}


def delete_skill(skills_dir: Path, skill_id: str) -> bool:
    if not VALID_ID.match(skill_id):
        return False
    path = skills_dir / f"{skill_id}.md"
    if path.is_file():
        path.unlink()
        return True
    folder = skills_dir / skill_id
    if folder.is_dir() and (folder / "SKILL.md").is_file():
        shutil.rmtree(folder)
        return True
    return False


def seed_builtin_skills(skills_dir: Path, builtin_dir: Path) -> None:
    """Copy bundled skills into the user's skill directory when missing."""
    if not builtin_dir.is_dir():
        return
    skills_dir.mkdir(parents=True, exist_ok=True)
    for source in sorted(builtin_dir.glob("*.md")):
        target = skills_dir / source.name
        if not target.exists():
            shutil.copyfile(source, target)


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
                try:
                    head = path.read_text(encoding="utf-8", errors="replace")[:800]
                except OSError:
                    continue
                meta, _body = _split_frontmatter(head)
                if meta.get("name") or meta.get("description"):
                    found.append(path)
    return found


def count_source_skills(source_dir: Path) -> int:
    return len(discover_skill_files(source_dir))


def _import_candidate(path: Path) -> tuple[str, str, str, str] | None:
    """Return (skill_id, name, description, content) for a candidate file."""
    try:
        if path.is_symlink() or not path.is_file():
            return None
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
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
        candidate = _import_candidate(path)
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
