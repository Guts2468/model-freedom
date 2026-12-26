"""Local file tools exposed to the model through llama-server function calling."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from app import file_tools

MAX_TOOL_CHARS = 12_000
MAX_SEARCH_RESULTS = 25
MAX_SEARCH_FILE_BYTES = 1_000_000

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_directory",
            "description": "List files and folders inside a directory the user has granted access to.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Absolute directory path"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file inside the granted directories. Content may be truncated.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Absolute file path"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search text files under a directory for a substring or regular expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute directory to search"},
                    "pattern": {"type": "string", "description": "Plain text or regular expression"},
                    "max_results": {"type": "integer", "description": "Maximum matching lines (1-25)"},
                },
                "required": ["path", "pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a text file inside the granted directories.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute file path"},
                    "content": {"type": "string", "description": "Full file content"},
                },
                "required": ["path", "content"],
            },
        },
    },
]

TOOLS_PROMPT = (
    "# Tools\n"
    "You can call the provided file tools to inspect or edit files the user has granted access to. "
    "Use them instead of guessing file contents. Paths must be absolute. After gathering what you "
    "need, finish with a direct answer and mention the file paths you used."
)


def build_tools_prompt(roots: list[str], platform_name: str | None = None) -> str:
    """Tools prompt that names the folders the model is actually allowed to touch."""
    import platform as _platform

    system_name = platform_name or _platform.system() or "Linux"
    allowed = "\n".join(f"- {root}" for root in roots) if roots else "- (none configured)"
    return (
        "# Tools\n"
        f"You are running on {system_name}. You can call the provided file tools to inspect or edit "
        "files the user has granted access to. Use them instead of guessing file contents.\n"
        "Every path you pass MUST be absolute and MUST live inside one of these allowed folders:\n"
        f"{allowed}\n"
        "Start from one of those roots (or the attached files / project folder) and never invent "
        "paths for another operating system or drive. If the user asks about a location outside "
        "these folders, say it is outside the folders you were granted instead of calling a tool. "
        "After gathering what you need, finish with a direct answer and mention the paths you used."
    )


def _truncate(text: str, limit: int = MAX_TOOL_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n…[truncated by Model Freedom tool limit]"


def _list_directory(arguments: dict[str, Any], roots: list[str]) -> str:
    path = str(arguments.get("path") or "").strip()
    if not path:
        return "Error: path is required"
    entries = file_tools.list_directory(Path(path), roots)
    lines = [
        f"{entry['name']}/" if entry["is_dir"] else f"{entry['name']} ({entry['size_bytes']} B)"
        for entry in entries
    ]
    return _truncate("\n".join(lines) or "(empty directory)")


def _read_file(arguments: dict[str, Any], roots: list[str]) -> str:
    path = str(arguments.get("path") or "").strip()
    if not path:
        return "Error: path is required"
    return _truncate(file_tools.read_file(Path(path), roots))


def _search_files(arguments: dict[str, Any], roots: list[str]) -> str:
    raw_path = str(arguments.get("path") or "").strip()
    pattern = str(arguments.get("pattern") or "")
    if not raw_path or not pattern:
        return "Error: path and pattern are required"
    base = file_tools.ensure_within_roots(Path(raw_path), roots)
    if not base.is_dir():
        return "Error: path is not a directory"
    try:
        regex = re.compile(pattern)
    except re.error:
        regex = re.compile(re.escape(pattern))
    try:
        requested = int(arguments.get("max_results") or 10)
    except (TypeError, ValueError):
        requested = 10
    limit = max(1, min(MAX_SEARCH_RESULTS, requested))
    matches: list[str] = []
    for candidate in sorted(base.rglob("*")):
        if len(matches) >= limit:
            break
        if not candidate.is_file() or any(part.startswith(".") for part in candidate.relative_to(base).parts):
            continue
        try:
            if candidate.stat().st_size > MAX_SEARCH_FILE_BYTES:
                continue
            data = candidate.read_bytes()
        except OSError:
            continue
        if b"\x00" in data[:4096]:
            continue
        for number, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), start=1):
            if regex.search(line):
                matches.append(f"{candidate}:{number}: {line.strip()[:300]}")
                if len(matches) >= limit:
                    break
    return _truncate("\n".join(matches) or "No matches")


def _write_file(arguments: dict[str, Any], roots: list[str]) -> str:
    path = str(arguments.get("path") or "").strip()
    content = arguments.get("content")
    if not path or content is None:
        return "Error: path and content are required"
    result = file_tools.write_file(Path(path), str(content), roots)
    return f"Wrote {result['size_bytes']} bytes to {result['path']}"


def execute_tool(name: str, arguments: dict[str, Any], roots: list[str]) -> str:
    handlers = {
        "list_directory": _list_directory,
        "read_file": _read_file,
        "search_files": _search_files,
        "write_file": _write_file,
    }
    handler = handlers.get(name)
    if handler is None:
        return f"Error: unknown tool {name}"
    try:
        return handler(arguments, roots)
    except ValueError as error:
        if "outside configured roots" in str(error):
            allowed = ", ".join(roots) if roots else "(none configured)"
            return f"Error: {error}. Allowed roots: {allowed}. Use an absolute path inside one of these folders."
        return f"Error: {error}"
    except OSError as error:
        return f"Error: {error}"
