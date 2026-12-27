"""Turn user-attached local files/folders into bounded prompt context."""

from __future__ import annotations

import os
import stat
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


def _readable_file(path: Path, root: Path | None = None) -> bool:
    """Return whether path is a regular file, confined to root when supplied."""
    try:
        if path.is_symlink() or (root is not None and root.is_symlink()):
            return False
        if not stat.S_ISREG(path.stat().st_mode):
            return False
        if root is not None:
            root_absolute = Path(os.path.abspath(root))
            path_absolute = Path(os.path.abspath(path))
            relative = path_absolute.relative_to(root_absolute)
            current = root_absolute
            for part in relative.parts:
                current = current / part
                if current.is_symlink():
                    return False
            path.resolve(strict=True).relative_to(root.resolve(strict=True))
        return True
    except (OSError, RuntimeError, ValueError):
        return False


def _open_attachment(path: Path) -> int:
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    if os.name != "posix":
        return os.open(path, flags)
    absolute = path.absolute()
    directory = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    parent = os.open(absolute.anchor, directory)
    try:
        for part in absolute.parts[1:-1]:
            child = os.open(part, directory, dir_fd=parent)
            os.close(parent)
            parent = child
        return os.open(absolute.name, flags | os.O_NOFOLLOW, dir_fd=parent)
    finally:
        os.close(parent)


def _read_attachment(path: Path, root: Path | None, *, truncate: bool = False) -> tuple[bytes, os.stat_result] | None:
    """Read the verified object once, without reopening a checked pathname."""
    try:
        expected = path.lstat()
        if not _readable_file(path, root):
            return None
        fd = _open_attachment(path)
        try:
            actual = os.fstat(fd)
            if not stat.S_ISREG(actual.st_mode) or not os.path.samestat(expected, actual):
                return None
            if not truncate and actual.st_size > MAX_FILE_BYTES:
                return None
            with os.fdopen(fd, "rb", closefd=False) as handle:
                data = handle.read(MAX_FILE_BYTES if truncate else MAX_FILE_BYTES + 1)
            return (data, actual) if len(data) <= MAX_FILE_BYTES else None
        finally:
            os.close(fd)
    except OSError:
        return None


def _read_text(path: Path, root: Path | None = None) -> str | None:
    loaded = _read_attachment(path, root, truncate=True)
    if loaded is None:
        return None
    data, _ = loaded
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
    if root.is_symlink():
        return collected

    def visit(directory: Path) -> None:
        if len(collected) >= MAX_FOLDER_FILES:
            return
        try:
            with os.scandir(directory) as entries:
                ordered = sorted(entries, key=lambda entry: entry.name)
        except OSError:
            return
        for entry in ordered:
            if len(collected) >= MAX_FOLDER_FILES:
                return
            if entry.name.startswith(".") or entry.name in SKIP_DIRS:
                continue
            try:
                if entry.is_symlink():
                    continue
                candidate = Path(entry.path)
                if entry.is_dir(follow_symlinks=False):
                    visit(candidate)
                elif entry.is_file(follow_symlinks=False):
                    collected.append(candidate)
            except OSError:
                continue

    visit(root)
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
                content = _read_text(child, path)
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
