"""Markdown skill library (SKILL.md style) that can be injected into the system prompt."""

from __future__ import annotations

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
