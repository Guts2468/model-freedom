"""Turn user-attached local files/folders into bounded prompt context."""

from __future__ import annotations

from pathlib import Path
from typing import Any

MAX_FILE_BYTES = 512_000
MAX_FILE_CHARS = 20_000
MAX_TOTAL_CHARS = 80_000
MAX_FOLDER_FILES = 60
SKIP_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "dist",
    "build",
    ".idea",
    ".cache",
    ".mypy_cache",
    ".pytest_cache",
}


def _read_text(path: Path) -> str | None:
    try:
        with path.open("rb") as handle:
            data = handle.read(MAX_FILE_BYTES)
    except OSError:
        return None
    if not data or b"\x00" in data[:4096]:
        return None
    text = data.decode("utf-8", errors="replace")
    if len(text) > MAX_FILE_CHARS:
        text = text[:MAX_FILE_CHARS] + "\n…[truncated]"
    return text


def _fence(content: str) -> str:
    return "````" if "```" in content else "```"


def _format_file(name: str, path: str, content: str) -> str:
    marker = _fence(content)
    return f"### File: {name} — {path}\n{marker}text\n{content}\n{marker}\n"


def _folder_files(root: Path) -> list[Path]:
    collected: list[Path] = []
    for candidate in sorted(root.rglob("*")):
        if len(collected) >= MAX_FOLDER_FILES:
            break
        if any(part in SKIP_DIRS or part.startswith(".") for part in candidate.relative_to(root).parts):
            continue
        if candidate.is_file():
            collected.append(candidate)
    return collected


def build_context_block(attachments: list[dict[str, Any]]) -> str:
    """Build a prompt block covering every attached file/folder within budget."""
    sections: list[str] = []
    used = 0
    for attachment in attachments:
        if used >= MAX_TOTAL_CHARS:
            sections.append(f"…context budget reached; remaining attachments omitted.")
            break
        path = Path(str(attachment.get("path", ""))).expanduser()
        name = str(attachment.get("name") or path.name)
        kind = str(attachment.get("kind") or ("folder" if path.is_dir() else "file"))
        if not path.exists():
            sections.append(f"### {name} — {path}\n[attachment not found on disk]\n")
            continue
        if kind == "folder" and path.is_dir():
            parts = [f"### Folder: {name} — {path}"]
            for child in _folder_files(path):
                if used >= MAX_TOTAL_CHARS:
                    parts.append("…folder truncated at context budget")
                    break
                content = _read_text(child)
                if content is None:
                    continue
                relative = child.relative_to(path).as_posix()
                block = _format_file(relative, str(child), content)
                remaining = MAX_TOTAL_CHARS - used
                if len(block) > remaining:
                    block = block[: max(0, remaining)] + "\n…[truncated]\n"
                parts.append(block)
                used += len(block)
            sections.append("\n".join(parts))
        else:
            content = _read_text(path)
            if content is None:
                sections.append(f"### File: {name} — {path}\n[binary, unreadable, or empty file — not included]\n")
                continue
            block = _format_file(name, str(path), content)
            remaining = MAX_TOTAL_CHARS - used
            if len(block) > remaining:
                block = block[: max(0, remaining)] + "\n…[truncated]\n"
            sections.append(block)
            used += len(block)
    if not sections:
        return ""
    return (
        "## Attached local files\n"
        "The user explicitly attached the following files/folders to this conversation. "
        "Use them as primary context when answering; cite file paths when you reference them.\n\n"
        + "\n".join(sections)
    )
